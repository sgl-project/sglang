"""CPU-only LoRA routing contracts: DP-attention layouts and the all-base fast path."""

import sys
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.layers.layer_boundary import (
    NORM_QUANT_READOUT,
    PLAIN_ADD,
    Layout,
    StageKind,
    TokenAxis,
)
from sglang.srt.layers.layer_boundary.contracts import BatchVariant, EntryPath
from sglang.srt.layers.layer_boundary.prepare import _run_entry, _update_read
from sglang.srt.lora.backend.base_backend import BaseLoRABackend
from sglang.srt.lora.backend.triton_backend import (
    TritonLoRABackend,
    gather_dp_attention_lora_batch_info,
)
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.lora_registry import LoRARef
from sglang.srt.lora.mem_pool import LoRAMemoryPool
from sglang.srt.lora.utils import LoRABatchInfo
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import (
    LoRABatchLayout,
    get_context,
    get_forward,
    get_parallel,
)
from sglang.test.boundary_fixtures import prepare_input, stub_plan, stub_stage
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.communicator_patch import COMMUNICATOR_MODULES
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def global_lm_head(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "sglang.srt.lora.backend.triton_backend.get_parallel",
        lambda: SimpleNamespace(enable_dp_lm_head=False),
    )
    # These tests route as DP rank 0.
    monkeypatch.setattr(
        "sglang.srt.lora.backend.triton_backend.dp_slot_in", lambda per_rank: 0
    )


def _batch_info(weight_indices: list[int], seg_lens: list[int]) -> LoRABatchInfo:
    seg_lens_tensor = torch.tensor(seg_lens, dtype=torch.int32)
    seg_indptr = torch.zeros(len(seg_lens) + 1, dtype=torch.int32)
    seg_indptr[1:] = torch.cumsum(seg_lens_tensor, dim=0)
    return LoRABatchInfo(
        bs=len(weight_indices),
        use_cuda_graph=False,
        num_segments=len(weight_indices),
        seg_lens=seg_lens_tensor,
        seg_indptr=seg_indptr,
        max_len=max(seg_lens, default=0),
        weight_indices=torch.tensor(weight_indices, dtype=torch.int32),
        lora_ranks=torch.tensor([0, 8, 4], dtype=torch.int32),
        scalings=torch.tensor([0.0, 2.0, 1.0]),
        permutation=None,
        expected_tokens=sum(seg_lens),
    )


def _routes(batch_info: LoRABatchInfo) -> list[int]:
    routes = torch.repeat_interleave(
        batch_info.weight_indices[: batch_info.num_segments],
        batch_info.seg_lens[: batch_info.num_segments],
    )
    if batch_info.permutation is None:
        return routes.tolist()
    unsorted_routes = torch.empty_like(routes)
    unsorted_routes[batch_info.permutation.long()] = routes
    return unsorted_routes.tolist()


class _LocalOnlyLoRABackend(BaseLoRABackend):
    supports_dp_attention = True

    def prepare_lora_batch(
        self,
        forward_batch,
        weight_indices,
        lora_ranks,
        scalings,
        use_cuda_graph,
        use_prefill_cuda_graph=False,
    ):
        self.batch_info = _batch_info(weight_indices, [1] * forward_batch.batch_size)
        self.batch_info.lora_ranks = torch.tensor(lora_ranks, dtype=torch.int32)
        self.batch_info.scalings = torch.tensor(scalings, dtype=torch.float32)


class TestDPAttentionBackendContract(CustomTestCase):
    def test_manager_requires_global_routing_only_for_dp_attention(self):
        """DPA must not proceed with local-only routing; non-DPA remains supported."""
        for attn_dp_enabled in (False, True):
            with self.subTest(attn_dp_enabled=attn_dp_enabled):
                backend = _LocalOnlyLoRABackend(
                    max_loras_per_batch=3, device=torch.device("cpu")
                )
                pool = LoRAMemoryPool.__new__(LoRAMemoryPool)
                pool.max_loras_per_batch = 3
                pool.uid_to_buffer_id = {None: 0, "adapter": 1}
                pool.invalid_uids = set()
                manager = LoRAManager.__new__(LoRAManager)
                manager.attn_dp_enabled = attn_dp_enabled
                manager.max_loras_per_batch = 3
                manager.num_pinned_loras = 1
                manager.lora_backend = backend
                manager.memory_pool = pool
                manager.loras = {
                    "adapter": SimpleNamespace(config=SimpleNamespace(r=8), scaling=2.0)
                }
                manager.lora_refs = {"adapter": LoRARef(lora_id="adapter", pinned=True)}
                manager.lora_modules = []
                manager.embed_tokens_module = None
                manager.lm_head_module = None
                tokens = torch.zeros(2, dtype=torch.int64)
                forward_batch = ForwardBatch(
                    forward_mode=ForwardMode.DECODE,
                    batch_size=2,
                    input_ids=tokens,
                    req_pool_indices=tokens,
                    seq_lens=tokens,
                    out_cache_loc=tokens,
                    seq_lens_sum=0,
                    lora_ids=[None, "adapter"],
                )
                tp_group = SimpleNamespace(
                    all_gather_object=lambda ids: [ids, ["adapter"]]
                )
                expectation = (
                    self.assertRaisesRegex(
                        NotImplementedError,
                        "_LocalOnlyLoRABackend.*prepare_global_lora_batch",
                    )
                    if attn_dp_enabled
                    else nullcontext()
                )
                with (
                    get_parallel().override(tp_group=tp_group),
                    patch.object(pool, "prepare_lora_batch"),
                    expectation,
                ):
                    manager.prepare_lora_batch(forward_batch)

                self.assertEqual(_routes(backend.batch_info), [0, 1])
                self.assertEqual(backend.batch_info.lora_ranks.tolist(), [0, 8, 0])
                self.assertEqual(backend.batch_info.scalings.tolist(), [0.0, 2.0, 0.0])
                self.assertTrue(backend.batch_info.has_active_lora)


def test_layout_selects_routing_without_shape_inference():
    backend = TritonLoRABackend(3, torch.device("cpu"))
    backend.batch_info = _batch_info([1, 0], [1, 1])
    backend.global_batch_info = _batch_info([2, 1], [1, 1])
    backend.sgemm_batch_info = backend._build_sgemm_routing(backend.batch_info)
    backend.global_sgemm_batch_info = backend._build_sgemm_routing(
        backend.global_batch_info
    )

    assert _routes(backend._sgemm_info()) == [1, 0]
    with get_forward().scoped(lora_batch_layout=LoRABatchLayout.TP_GLOBAL):
        assert _routes(backend._sgemm_info()) == [2, 1]
    assert _routes(backend._sgemm_info()) == [1, 0]


class _InactiveSkippingBackend:
    skip_inactive_lora_batches = True

    def __init__(self):
        self.batch_info = object()
        self.prepare_called = False

    def reset_batch_state(self):
        self.batch_info = None

    def prepare_lora_batch(self, *args, **kwargs):
        self.prepare_called = True


def test_all_base_batch_clears_stale_routing_before_graph_metadata():
    """UNO's base-only fast path: an all-base batch must drop the previous
    adapted forward's routing before graph metadata is read, or that adapter
    would be applied again silently."""
    backend = _InactiveSkippingBackend()
    pool = LoRAMemoryPool.__new__(LoRAMemoryPool)
    pool.invalid_uids = set()
    manager = LoRAManager.__new__(LoRAManager)
    manager.lora_backend = backend
    manager.memory_pool = pool

    manager.prepare_lora_batch(SimpleNamespace(lora_ids=[None], batch_size=1))

    assert backend.batch_info is None
    assert not backend.prepare_called


def _base_model(inputs_whole):
    """A base model that declares, or not (None), whether its LoRA inputs stay
    whole under attention TP."""
    model = torch.nn.Linear(2, 2)
    if inputs_whole is not None:
        model.lora_inputs_whole_under_attn_tp = lambda: inputs_whole
    return model


def _make_manager(*, base_model, attention_widths):
    with (
        get_context().override_server_args(
            tp_size=4, attn_dp_size=2, enable_lora_overlap_loading=False
        ) as args,
        get_parallel().override(
            tp_size=4, attn_dp_size=2, moe_tp_size=4, **attention_widths
        ),
    ):
        return LoRAManager(
            base_model=base_model,
            base_hf_config=SimpleNamespace(),
            max_loras_per_batch=2,
            load_config=None,
            dtype=torch.float32,
            server_args=args,
            lora_backend="triton",
        )


@pytest.mark.parametrize(
    "attention_widths, inputs_whole",
    [
        ({"attn_tp_size": 2, "attn_cp_size": 1}, None),
        ({"attn_tp_size": 2, "attn_cp_size": 1}, False),
        ({"attn_tp_size": 1, "attn_cp_size": 2}, True),
    ],
    ids=["attn-tp", "attn-tp-inputs-split", "attn-cp"],
)
def test_manager_rejects_dp_attention_with_multi_rank_attention_groups(
    attention_widths, inputs_whole
):
    with pytest.raises(ValueError, match="requires --attn-dp-size equal to --tp-size"):
        _make_manager(
            base_model=_base_model(inputs_whole), attention_widths=attention_widths
        )


def test_manager_accepts_attention_tp_when_lora_inputs_stay_whole(monkeypatch):
    monkeypatch.setattr(LoRAManager, "init_state", lambda self, **kwargs: None)
    manager = _make_manager(
        base_model=_base_model(True),
        attention_widths={"attn_tp_size": 2, "attn_cp_size": 1},
    )
    assert manager.attn_dp_enabled and manager.attn_tp_size == 2


@pytest.mark.parametrize("gathered_over_dp", [True, False])
@pytest.mark.parametrize("publish_lora_layout", [False, True])
def test_communicator_publishes_layout_at_each_transition(
    monkeypatch, gathered_over_dp, publish_lora_layout
):
    for module in COMMUNICATOR_MODULES:
        if hasattr(module, "get_parallel"):
            monkeypatch.setattr(
                module,
                "get_parallel",
                lambda: SimpleNamespace(attn_dp_enabled=publish_lora_layout),
            )
    # Start from TP_GLOBAL so an unpublished transition is distinguishable.
    initial = LoRABatchLayout.TP_GLOBAL
    expected_mlp = (
        LoRABatchLayout.TP_GLOBAL if gathered_over_dp else LoRABatchLayout.DP_LOCAL
    )
    expected_attn = LoRABatchLayout.DP_LOCAL
    if not publish_lora_layout:
        # Without LoRA under DP attention, the communicator leaves the flag alone.
        expected_mlp = expected_attn = initial
    communicator = stub_plan()
    communicator._publish_lora_layout = publish_lora_layout
    communicator.enters_stack = False
    communicator.paths[BatchVariant.SEQUENCE_PARALLEL] = None
    communicator.norm = lambda x: x
    communicator.qkv_latent_func = None
    gathered, local = Layout(frozenset()), Layout(frozenset({TokenAxis.ATTN_DP}))
    # The rows of the steps the batch runs decide, not the ordinary steps'.
    communicator.paths[BatchVariant.ORDINARY] = SimpleNamespace(
        entry=SimpleNamespace(input_rows=local if gathered_over_dp else gathered)
    )
    attention_entry = EntryPath(
        input_rows=local,
        prepare=partial(
            _run_entry,
            step=partial(
                _update_read,
                pre_move=None,
                enters_stack=False,
                read=NORM_QUANT_READOUT,
                update=PLAIN_ADD,
            ),
            carried_fusions=(),
            is_plain_add=True,
        ),
        input_move=lambda hidden_states, **kwargs: hidden_states,
        attn_input_adapter=lambda hidden_states, *args: hidden_states,
    )
    ffn_entry = EntryPath(
        prepare=lambda hidden_states, residual, *args, **kwargs: (
            hidden_states,
            residual,
        ),
        input_rows=gathered if gathered_over_dp else local,
        input_move=None,
        attn_input_adapter=None,
    )
    selected = SimpleNamespace(entry=ffn_entry)
    communicator.path_for = lambda forward_batch: selected
    hidden = torch.zeros(2, 4)
    with get_forward().scoped(lora_batch_layout=initial):
        for _ in range(2):
            selected.entry = ffn_entry
            prepare_input(stub_stage(communicator, StageKind.FFN), hidden, hidden, None)
            assert get_forward().lora_batch_layout is expected_mlp
            selected.entry = attention_entry
            prepare_input(
                stub_stage(communicator, StageKind.ATTENTION), hidden, None, None
            )
            assert get_forward().lora_batch_layout is expected_attn


@pytest.mark.parametrize("can_run_decode_cuda_graph", [False, True])
def test_manager_uses_current_dp_cuda_graph_eligibility(can_run_decode_cuda_graph):
    manager = LoRAManager.__new__(LoRAManager)
    manager.attn_dp_enabled = True
    manager.max_bs_in_decode_cuda_graph = 4
    tokens = torch.zeros(2, dtype=torch.int64)
    forward_batch = ForwardBatch(
        forward_mode=ForwardMode.DECODE,
        batch_size=2,
        input_ids=tokens,
        req_pool_indices=tokens,
        seq_lens=tokens,
        out_cache_loc=tokens,
        seq_lens_sum=0,
        can_run_decode_cuda_graph=can_run_decode_cuda_graph,
    )

    assert manager._use_cuda_graph_batch(forward_batch) is can_run_decode_cuda_graph


def test_dp_cuda_graph_global_routing_does_not_require_logprob_metadata(
    monkeypatch: pytest.MonkeyPatch,
):
    local_batch_info = _batch_info([1, 2], [1, 1])
    local_batch_info.use_cuda_graph = True
    graph_batch_info = _batch_info([0, 0, 0, 0], [1, 1, 1, 1])
    graph_batch_info.use_cuda_graph = True

    def gather(output, local, forward_batch):
        assert local.tolist() == [1, 2]
        output.copy_(torch.tensor([1, 2, 0, 0], dtype=torch.int32))

    monkeypatch.setattr(
        "sglang.srt.lora.backend.triton_backend.dp_gather_replicate", gather
    )
    _, global_batch_info, lm_head_batch_infos = gather_dp_attention_lora_batch_info(
        SimpleNamespace(global_num_tokens_cpu=[2, 2], is_extend_in_batch=False),
        local_batch_info,
        graph_batch_info,
        True,
        0,
        None,
    )

    assert global_batch_info is graph_batch_info
    assert _routes(global_batch_info) == [1, 2, 0, 0]
    assert lm_head_batch_infos is None


def test_local_lm_head_keeps_local_pruned_routing(
    monkeypatch: pytest.MonkeyPatch,
):
    backend = TritonLoRABackend(3, torch.device("cpu"))
    backend.batch_info = _batch_info([1, 2], [3, 1])
    local_lm_head = backend.lm_head_batch_info = _batch_info([1, 2], [1, 1])
    backend.has_global_active_lora = True
    monkeypatch.setattr(
        "sglang.srt.lora.backend.triton_backend.get_parallel",
        lambda: SimpleNamespace(enable_dp_lm_head=True),
    )

    gather_count = 0

    def gather(output, local, forward_batch):
        nonlocal gather_count
        assert local.tolist() == [1, 1, 1, 2]
        output.copy_(torch.tensor([1, 1, 1, 2, 0, 0, 0, 0], dtype=torch.int32))
        gather_count += 1

    monkeypatch.setattr(
        "sglang.srt.lora.backend.triton_backend.dp_gather_replicate", gather
    )
    forward_batch = SimpleNamespace(
        global_num_tokens_cpu=[4, 4],
        is_extend_in_batch=True,
        dp_padding_mode=DpPaddingMode.MAX_LEN,
        dp_local_start_pos=None,
        dp_local_num_tokens=None,
    )

    backend.prepare_global_lora_batch(forward_batch)
    assert gather_count == 1
    assert backend.lm_head_batch_info is local_lm_head
    assert _routes(backend.lm_head_batch_info) == [1, 2]


def test_prepare_global_routing_gathers_pruned_lm_head_routes(
    monkeypatch: pytest.MonkeyPatch,
):
    backend = TritonLoRABackend(3, torch.device("cpu"))
    backend.batch_info = _batch_info([1, 2], [1, 1])
    backend.lm_head_batch_info = _batch_info([1, 2], [1, 1])
    backend.has_global_active_lora = True

    gather_count = 0

    def gather(
        output: torch.Tensor,
        local: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> None:
        nonlocal gather_count
        if gather_count == 0:
            assert local.tolist() == [1, 2, 0]
            output.copy_(torch.tensor([1, 2, 0, 0], dtype=torch.int32))
        else:
            assert local.tolist() == [1, 2]
            assert forward_batch.dp_padding_mode is DpPaddingMode.SUM_LEN
            output.copy_(torch.tensor([1, 2, 0, 2, 2], dtype=torch.int32))
        gather_count += 1

    monkeypatch.setattr(
        "sglang.srt.lora.backend.triton_backend.dp_gather_replicate", gather
    )
    forward_batch = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=2,
        input_ids=torch.zeros(3, dtype=torch.int64),
        req_pool_indices=torch.zeros(2, dtype=torch.int64),
        seq_lens=torch.zeros(2, dtype=torch.int64),
        out_cache_loc=torch.zeros(3, dtype=torch.int64),
        seq_lens_sum=0,
        global_num_tokens_cpu=[3, 1],
        global_num_tokens_gpu=torch.tensor([3, 1]),
        global_num_tokens_for_logprob_cpu=[2, 3],
        global_num_tokens_for_logprob_gpu=torch.tensor([2, 3]),
        is_extend_in_batch=True,
    )

    backend.prepare_global_lora_batch(forward_batch)

    assert gather_count == 2
    assert backend.batch_info.num_segments == 3
    assert _routes(backend.batch_info) == [1, 2, 0]
    assert backend.lm_head_batch_info is not None
    assert _routes(backend.lm_head_batch_info) == [1, 2, 0, 2, 2]


def test_prepare_global_routing_gathers_unpadded_decode_lm_head_routes(
    monkeypatch: pytest.MonkeyPatch,
):
    backend = TritonLoRABackend(3, torch.device("cpu"))
    backend.batch_info = _batch_info([1, 2, 0], [1, 1, 1])
    backend.has_global_active_lora = True

    gather_count = 0

    def gather(
        output: torch.Tensor,
        local: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> None:
        nonlocal gather_count
        if gather_count == 0:
            assert local.tolist() == [1, 2, 0]
            output.copy_(torch.tensor([1, 2, 0, 2, 0, 0], dtype=torch.int32))
        else:
            assert local.tolist() == [1, 2]
            assert forward_batch.dp_padding_mode is DpPaddingMode.SUM_LEN
            output.copy_(torch.tensor([1, 2, 2], dtype=torch.int32))
        gather_count += 1

    monkeypatch.setattr(
        "sglang.srt.lora.backend.triton_backend.dp_gather_replicate", gather
    )
    forward_batch = ForwardBatch(
        forward_mode=ForwardMode.DECODE,
        batch_size=3,
        input_ids=torch.zeros(3, dtype=torch.int64),
        req_pool_indices=torch.zeros(3, dtype=torch.int64),
        seq_lens=torch.zeros(3, dtype=torch.int64),
        out_cache_loc=torch.zeros(3, dtype=torch.int64),
        seq_lens_sum=0,
        global_num_tokens_cpu=[3, 3],
        global_num_tokens_gpu=torch.tensor([3, 3]),
        global_num_tokens_for_logprob_cpu=[2, 1],
        global_num_tokens_for_logprob_gpu=torch.tensor([2, 1]),
        is_extend_in_batch=False,
    )

    backend.prepare_global_lora_batch(forward_batch)

    assert gather_count == 2
    assert backend.global_batch_info is not None
    assert _routes(backend.global_batch_info) == [1, 2, 0, 2, 0, 0]
    assert backend.lm_head_batch_info is not None
    assert _routes(backend.lm_head_batch_info) == [1, 2, 2]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
