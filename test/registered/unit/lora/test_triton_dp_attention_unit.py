"""CPU-only LoRA routing contracts: DP-attention layouts and the all-base fast path."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.beam_search.batch_tail import append_beam_tail
from sglang.srt.beam_search.beam_group import BeamGroup
from sglang.srt.lora.backend.base_backend import BaseLoRABackend
from sglang.srt.lora.backend.chunked_backend import ChunkedSgmvLoRABackend
from sglang.srt.lora.backend.triton_backend import (
    TritonLoRABackend,
    gather_dp_attention_lora_batch_info,
)
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.lora_registry import LoRARef
from sglang.srt.lora.mem_pool import LoRAMemoryPool
from sglang.srt.lora.utils import LoRABatchInfo
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    build_forward_lora_ids,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import LoRABatchLayout, get_forward, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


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
                    max_device_loras=3, device=torch.device("cpu")
                )
                pool = LoRAMemoryPool.__new__(LoRAMemoryPool)
                pool.max_device_loras = 3
                pool.uid_to_buffer_id = {None: 0, "adapter": 1}
                manager = LoRAManager.__new__(LoRAManager)
                manager.attn_dp_enabled = attn_dp_enabled
                manager.max_device_loras = 3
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
    manager = LoRAManager.__new__(LoRAManager)
    manager.lora_backend = backend

    manager.prepare_lora_batch(SimpleNamespace(lora_ids=[None], batch_size=1))

    assert backend.batch_info is None
    assert not backend.prepare_called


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


def test_beam_tail_decode_pads_lora_ids_for_member_rows():
    """Beam member rows appended after batch.reqs decode unadapted and must
    receive None entries in ForwardBatch.lora_ids so per-row LoRA segmentation
    matches ForwardBatch.batch_size."""
    group = BeamGroup(
        beam_width=4, max_new_tokens=3, device="cpu", device_history=True
    )
    group.member_rows_cpu = torch.tensor([2, 3, 4], dtype=torch.int64)
    group.member_rows = group.member_rows_cpu
    reqs = [
        SimpleNamespace(lora_id="adapter", beam_group=None),
        SimpleNamespace(lora_id=None, beam_group=group),
    ]
    batch = SimpleNamespace(
        reqs=reqs,
        forward_mode=ForwardMode.DECODE,
        device=torch.device("cpu"),
        beam_tail=None,
        req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
        req_pool_indices_cpu=torch.tensor([0, 1], dtype=torch.int64),
        seq_lens=torch.tensor([6, 5], dtype=torch.int64),
        seq_lens_cpu=torch.tensor([6, 5], dtype=torch.int64),
        orig_seq_lens=torch.tensor([6, 5], dtype=torch.int64),
        seq_lens_sum=None,
    )
    append_beam_tail(batch)

    lora_ids = build_forward_lora_ids(batch)
    assert lora_ids == ["adapter", None, None, None, None]

    tokens = torch.zeros(len(batch.seq_lens), dtype=torch.int64)
    forward_batch = ForwardBatch(
        forward_mode=ForwardMode.DECODE,
        batch_size=len(batch.seq_lens),
        input_ids=tokens,
        req_pool_indices=batch.req_pool_indices,
        seq_lens=batch.seq_lens,
        out_cache_loc=tokens,
        seq_lens_sum=int(batch.seq_lens.sum()),
        lora_ids=lora_ids,
    )
    weight_indices = [1 if uid is not None else 0 for uid in forward_batch.lora_ids]
    permutation, weights_reordered = ChunkedSgmvLoRABackend._get_permutation(
        seq_weight_indices=weight_indices,
        forward_batch=forward_batch,
    )
    assert permutation.tolist() == [1, 2, 3, 4, 0]
    assert weights_reordered.tolist() == [0, 0, 0, 0, 1]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
