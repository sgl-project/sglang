import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.triton_backend import (
    ForwardMetadata,
    TritonAttnBackend,
    WindowRail,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.spec_info import SpecInput, SpecInputType
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class _BonusTokenVerifyInput(SpecInput):
    def __init__(self):
        super().__init__(SpecInputType.EAGLE_VERIFY)
        self.draft_token_num = 6
        self.num_tokens_per_req = 7


class _RunnerIds:
    is_translating = False

    def pack_read_stream(
        self,
        plan,
        *,
        req_pool_indices,
        seq_lens,
        indptr,
        out,
        kv_start_idx=None,
        kind=IdSpaceKind.FULL,
        num_token_blocks=1,
    ):
        out.zero_()
        return False


class _RecordingTritonBackend(TritonAttnBackend):
    def build_unified_kv_indices(
        self,
        _prefix_kv_indptr,
        _prefix_kv_indices,
        extend_start_loc,
        extend_seq_lens,
        _extend_kv_indices,
        batch_size,
    ):
        self.recorded_extend_start_loc = extend_start_loc.clone()
        self.recorded_extend_seq_lens = extend_seq_lens.clone()
        return (
            torch.zeros(batch_size + 1, dtype=torch.int32),
            torch.zeros(batch_size * 7, dtype=torch.int64),
            torch.zeros(batch_size, dtype=torch.int32),
        )

    def extend_attention_fwd_unified(self, *_args, **_kwargs):
        self.recorded_window_start_pos = _kwargs["window_start_pos"].clone()
        return None


def _make_backend(batch_size, capture_width=7):
    backend = TritonAttnBackend.__new__(TritonAttnBackend)
    backend.device = torch.device("cpu")
    backend.num_draft_tokens = 9
    backend.target_verify_num_tokens_per_req = capture_width
    backend.max_kv_len = 128
    backend.qo_indptr = torch.zeros(batch_size + 1, dtype=torch.int32)
    backend.kv_indptr = torch.zeros(batch_size + 1, dtype=torch.int32)
    backend.window_lengths = {}
    backend.window_write_sub_pools = ()
    backend.window_kv_indptr = {}
    backend.mask_indptr = torch.zeros(batch_size + 1, dtype=torch.int64)
    backend.cuda_graph_kv_indices = torch.zeros(256, dtype=torch.int64)
    backend.runner_ids = _RunnerIds()
    backend.sliding_window_size = None
    backend.verify_reads_window_kv_only = False
    backend.use_sliding_window_kv_pool = False
    backend._verify_mask = None
    return backend


def _make_forward_batch(batch_size, spec_info):
    seq_lens = torch.arange(32, 32 + batch_size, dtype=torch.int64)
    return SimpleNamespace(
        batch_size=batch_size,
        input_ids=torch.zeros(batch_size * 7, dtype=torch.int64),
        req_pool_indices=torch.arange(batch_size, dtype=torch.int64),
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens,
        seq_lens_sum=int(seq_lens.sum()),
        encoder_lens=None,
        spec_info=spec_info,
        forward_mode=ForwardMode.TARGET_VERIFY,
        out_cache_loc=torch.zeros(batch_size * 7, dtype=torch.int64),
        # A static pool's reads never touch the plan.
        iteration_ids=None,
    )


def _assert_verify_width(backend, batch_size):
    assert torch.equal(
        backend.forward_metadata.qo_indptr,
        torch.arange(0, (batch_size + 1) * 7, 7, dtype=torch.int32),
    )
    assert backend.forward_metadata.max_extend_len == 7


def test_eager_target_verify_uses_bonus_token_width():
    batch_size = 2
    backend = _make_backend(batch_size, capture_width=9)
    spec_info = _BonusTokenVerifyInput()

    backend.init_forward_metadata(_make_forward_batch(batch_size, spec_info))

    assert spec_info.draft_token_num == 6
    assert spec_info.num_tokens_per_req == 7
    _assert_verify_width(backend, batch_size)
    assert torch.equal(
        backend.forward_metadata.mask_indptr,
        torch.tensor([0, 273, 553], dtype=torch.int64),
    )


@pytest.mark.parametrize(
    ("batch_size", "raw_batch_size"),
    ((2, 2), (4, 3)),
)
@pytest.mark.parametrize("unset_width", (None, -1, 0))
def test_graph_capture_and_padded_replay_use_bonus_token_width(
    batch_size, raw_batch_size, unset_width
):
    backend = _make_backend(batch_size)
    capture_spec = None
    if unset_width is not None:
        capture_spec = SpecInput(SpecInputType.EAGLE_VERIFY)
        capture_spec.num_tokens_per_req = unset_width
    capture_batch = _make_forward_batch(batch_size, capture_spec)

    backend.init_forward_metadata_out_graph(
        capture_batch,
        in_capture=True,
    )
    _assert_verify_width(backend, batch_size)

    spec_info = _BonusTokenVerifyInput()
    replay_batch = _make_forward_batch(batch_size, spec_info)
    replay_batch.seq_lens[raw_batch_size:] = 1

    backend.init_forward_metadata_out_graph(
        replay_batch,
        in_capture=False,
    )

    _assert_verify_width(backend, batch_size)


def _make_extend_backend(batch_size, *, deterministic, backend_cls=TritonAttnBackend):
    backend = backend_cls.__new__(backend_cls)
    backend.device = torch.device("cpu")
    backend.dcp_size = 1
    backend.enable_deterministic = deterministic
    backend.use_dense_fp8_chunked_prefill = False
    backend.allow_bidirectional_attention_in_extend = False
    backend.page_size = 1
    backend.use_sliding_window_kv_pool = False
    backend.window_write_sub_pools = ()
    layer_kv = SimpleNamespace(
        key=lambda: torch.zeros((1, 1, 4)), value=lambda: torch.zeros((1, 1, 4))
    )
    # The window layer's KV lives in the full sub-pool; its one rail reads it.
    backend.token_to_kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(
            read=lambda _layer_id: layer_kv,
            route=lambda _layer_id: SimpleNamespace(sub_pool="full"),
        )
    )
    backend.forward_metadata = ForwardMetadata(
        attn_logits=None,
        attn_lse=None,
        max_extend_len=7,
        num_kv_splits=None,
        kv_indptr=torch.zeros(batch_size + 1, dtype=torch.int32),
        kv_indices=torch.zeros(1, dtype=torch.int64),
        qo_indptr=torch.arange(batch_size + 1, dtype=torch.int32) * 7,
        custom_mask=None,
        mask_indptr=None,
        windows={
            "full": WindowRail(
                kv_indptr=torch.zeros(batch_size + 1, dtype=torch.int32),
                kv_indices=torch.zeros(batch_size * 10, dtype=torch.int64),
            )
        },
    )
    backend.dllm_attention = None
    backend.draft_bf16_dot = False
    backend.use_verify_gfx115 = False
    backend.verify_mla_draft_fwd = None
    backend.use_verify_shared_kv = False
    backend.use_verify_splitkv = False
    backend.use_cuda_verify = False
    return backend


def _make_layer(sliding_window_size):
    return SimpleNamespace(
        layer_id=0,
        qk_head_dim=4,
        v_head_dim=4,
        tp_q_head_num=1,
        k_scale=None,
        v_scale=None,
        logit_capping_method="tanh",
        logit_cap=0.0,
        is_cross_attention=False,
        attn_type=AttentionType.DECODER,
        sliding_window_size=sliding_window_size,
        scaling=0.5,
        xai_temperature_len=None,
    )


@pytest.mark.parametrize("with_spec_info", (False, True))
def test_unified_target_verify_uses_resolved_metadata(with_spec_info):
    batch_size = 2
    backend = _make_extend_backend(
        batch_size, deterministic=True, backend_cls=_RecordingTritonBackend
    )
    backend.forward_metadata.windows["full"].kv_indptr = torch.tensor(
        [0, 8, 20], dtype=torch.int32
    )
    layer = _make_layer(sliding_window_size=16)
    forward_batch = SimpleNamespace(
        batch_size=batch_size,
        forward_mode=ForwardMode.TARGET_VERIFY,
        mha_one_shot=False,
        out_cache_loc=torch.zeros(batch_size * 7, dtype=torch.int64),
        extend_seq_lens=None,
        extend_start_loc=None,
        extend_prefix_lens=None,
        seq_lens=torch.tensor([32, 64], dtype=torch.int64),
        spec_info=_BonusTokenVerifyInput() if with_spec_info else None,
    )
    q = torch.zeros((batch_size * 7, 4))

    output = backend.forward_extend(
        q,
        q,
        q,
        layer,
        forward_batch,
        save_kv_cache=False,
    )

    assert output.shape == q.shape
    assert torch.equal(
        backend.recorded_extend_seq_lens,
        torch.tensor([7, 7], dtype=torch.int32),
    )
    assert torch.equal(
        backend.recorded_extend_start_loc,
        torch.tensor([0, 7], dtype=torch.int32),
    )
    assert torch.equal(
        backend.recorded_window_start_pos,
        torch.tensor([24, 52], dtype=torch.int64),
    )


@pytest.mark.parametrize("deterministic", (False, True))
@pytest.mark.parametrize("sliding_layers_only", (False, True))
def test_gemma4_image_mask_layer_scope(deterministic, sliding_layers_only):
    """Full layers stay causal; image bidirectionality survives interleaved layers.

    DiffusionGemma explicitly opts out of the sliding-only restriction.
    Exercise the real model mask producer and both backend dispatch paths.
    """
    from unittest.mock import patch

    from sglang.srt.models import gemma4_mm

    recorded = []

    def record_two_stage(*args, **kwargs):
        recorded.append((args[9], args[11]))

    def record_unified(*args, **kwargs):
        recorded.append((kwargs["custom_mask"], kwargs["mask_indptr"]))

    batch_size = 2
    backend = _make_extend_backend(batch_size, deterministic=deterministic)
    backend.extend_attention_fwd = record_two_stage
    backend.extend_attention_fwd_unified = record_unified
    backend.build_unified_kv_indices = lambda *args: (
        torch.tensor([0, 7, 14], dtype=torch.int32),
        torch.arange(14),
        torch.zeros(2, dtype=torch.int32),
    )
    layer = _make_layer(sliding_window_size=16)
    forward_batch = SimpleNamespace(
        batch_size=batch_size,
        forward_mode=ForwardMode.EXTEND,
        mha_one_shot=False,
        out_cache_loc=torch.zeros(batch_size * 7, dtype=torch.int64),
        extend_seq_lens_cpu=[7, 7],
        extend_seq_lens=torch.tensor([7, 7], dtype=torch.int32),
        extend_start_loc=torch.tensor([0, 7], dtype=torch.int32),
        extend_prefix_lens=torch.tensor([0, 0], dtype=torch.int32),
        seq_lens=torch.tensor([32, 64], dtype=torch.int64),
        mm_inputs=[
            SimpleNamespace(
                mm_items=[SimpleNamespace(is_image=lambda: True, offsets=[(0, 6)])]
            )
        ]
        * 2,
    )

    model = SimpleNamespace(
        config=SimpleNamespace(
            text_config=SimpleNamespace(use_bidirectional_attention="vision")
        )
    )
    with patch.object(gemma4_mm, "get_attn_backend", return_value=backend):
        gemma4_mm.Gemma4ForConditionalGeneration.prepare_attn_masks(
            model,
            forward_batch,
            torch.arange(14),
            torch.bool,
            sliding_layers_only=sliding_layers_only,
        )
    image_mask = backend.forward_metadata.custom_mask
    image_indptr = backend.forward_metadata.mask_indptr
    q = torch.zeros((14, 4))
    for window in (16, None, -1, 16):
        layer.sliding_window_size = window
        backend.forward_extend(q, q, q, layer, forward_batch, save_kv_cache=False)
        mask, indptr = recorded[-1]
        expected_image = not sliding_layers_only or window == 16
        if expected_image:
            torch.testing.assert_close(
                mask.view(2, 7, 7), torch.ones(2, 7, 7, dtype=torch.bool)
            )
            assert indptr is image_indptr
        else:
            assert mask is None
            assert indptr is None
        assert backend.forward_metadata.custom_mask is image_mask


def test_replicated_draft_metadata_and_writes_share_physical_ids():
    """Replicated draft metadata must read the relocated rows written by attention."""
    from sglang.srt.configs.attention_execution import attention_dcp_size
    from sglang.srt.mem_cache.kv.alloc.id_space import ReplicatedTokenIds, UnitIds
    from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc

    owner = UnitIds(
        num_virtual_ids=4,
        num_physical_units=4,
        unit_tokens=4,
        shards_under_dcp=True,
        device="cpu",
    )
    owner.reset()
    owner.bind(torch.tensor([1]), torch.tensor([3]))
    replicated = ReplicatedTokenIds(owner, factor=2)
    virtual = torch.arange(8, 16)
    runner_ids = RunnerIds.__new__(RunnerIds)
    runner_ids.req_to_token = virtual.view(1, -1)
    runner_ids.page_size = 4
    runner_ids.device = "cpu"
    runner_ids._spaces = {IdSpaceKind.FULL: replicated.space(IdSpaceKind.FULL)}
    runner_ids._role_sub_pools = {}
    runner_ids.is_translating = True
    runner_ids.defer_read_translate = False
    plan = runner_ids.plan(
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([8]),
        seq_lens_cpu=torch.tensor([8]),
        write_virtual=virtual,
    )
    batch = SimpleNamespace(positions=torch.arange(8))
    plan.bind(batch, runner_ids)
    backend = TritonAttnBackend.__new__(TritonAttnBackend)
    backend.runner_ids = runner_ids
    backend.kv_indptr = torch.zeros(2, dtype=torch.int32)
    backend.dcp_size = attention_dcp_size(
        backend="triton",
        model_config=None,
        dcp_size=2,
        is_draft_worker=True,
        is_dspark=True,
        is_hip=True,
    )
    backend.dcp_rank = 0
    stored = torch.full((40,), -1, dtype=torch.int64)

    def store(layer, loc, k, v, **kwargs):
        assert loc.physical
        assert not kwargs
        stored[loc.loc] = k

    from sglang.srt.mem_cache.kv.router import PlainPoolRouter

    pool = SimpleNamespace(start_layer=0, set_kv_buffer=store)
    pool.layer_router = PlainPoolRouter(pool, IdSpaceKind.FULL)
    backend.token_to_kv_pool = pool
    values = torch.arange(100, 108)
    backend._set_kv_buffer(
        batch,
        SimpleNamespace(layer_id=0),
        KVWriteLoc(batch.out_cache_loc, physical=True),
        values,
        values,
    )
    torch.testing.assert_close(batch.out_cache_loc, torch.arange(24, 32))
    # The same entry point fills eager and address-stable graph index buffers.
    indices = torch.empty(8, dtype=torch.int64)
    address = indices.data_ptr()
    for physical_page in (3, 2):
        owner.bind(torch.tensor([1]), torch.tensor([physical_page]))
        plan = runner_ids.plan(
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([8]),
            seq_lens_cpu=torch.tensor([8]),
            write_virtual=virtual,
        )
        plan.bind(batch, runner_ids)
        backend._set_kv_buffer(
            batch,
            SimpleNamespace(layer_id=0),
            KVWriteLoc(batch.out_cache_loc, physical=True),
            values,
            values,
        )
        backend._fill_kv_indptr_and_indices(
            plan, 1, torch.tensor([8]), torch.tensor([0]), indices
        )
        assert indices.data_ptr() == address
        torch.testing.assert_close(indices, batch.out_cache_loc)
        torch.testing.assert_close(stored[indices], values)


@pytest.mark.parametrize("arch", [(8, 9), (9, 0)])
def test_cuda_verify_tile_coverage(arch):
    from sglang.kernels.ops.attention.verify_mla import cuda_shared_kv_tile
    from sglang.kernels.ops.attention.verify_splitkv import cuda_splitkv_tile

    for width in range(1, 5):
        assert cuda_shared_kv_tile(16, 512, width, arch) == (16, 16, 8)
    for width in range(1, 6):
        assert cuda_splitkv_tile(16, 8, 256, width, arch) is not None
    for width in (None, 0, -1, 6, 7, 8, 9):
        assert cuda_shared_kv_tile(16, 512, width, arch) is None
        assert cuda_splitkv_tile(16, 8, 256, width, arch) is None
    assert cuda_shared_kv_tile(16, 512, 5, arch) is None
    # TP2/group-8 and other unvalidated shapes remain opt-out.
    assert cuda_shared_kv_tile(8, 512, 3, arch) is None
    assert cuda_shared_kv_tile(16, 256, 3, arch) is None
    assert cuda_splitkv_tile(8, 4, 256, 3, arch) is None
    assert cuda_splitkv_tile(16, 8, 128, 3, arch) is None


@pytest.mark.parametrize("arch", [(8, 0), (8, 6), (10, 0), (12, 0)])
def test_cuda_verify_untuned_architecture(arch):
    from sglang.kernels.ops.attention.verify_mla import cuda_shared_kv_tile
    from sglang.kernels.ops.attention.verify_splitkv import cuda_splitkv_tile

    assert cuda_shared_kv_tile(16, 512, 3, arch) is None
    assert cuda_splitkv_tile(16, 8, 256, 3, arch) is None


def test_cuda_verify_backend_routing_and_fallback():
    from torch._subclasses.fake_tensor import FakeTensorMode

    for sliding_window, h_kv, dim in ((-1, 1, 512), (1023, 8, 256)):
        with FakeTensorMode():
            q = torch.empty(3, 16, dim, dtype=torch.bfloat16, device="cuda:0")
            k = torch.empty(3, h_kv, dim, dtype=q.dtype, device=q.device)
            pool = torch.empty(32, h_kv, dim, dtype=q.dtype, device=q.device)
            backend = TritonAttnBackend.__new__(TritonAttnBackend)
            backend._can_run_dense_fp8_chunked_mha = lambda *args: False
            backend.dcp_size = 1
            backend.enable_deterministic = False
            backend.use_cuda_verify = True
            backend.cuda_verify_arch = (9, 0)
            backend.use_verify_gfx115 = False
            backend.verify_mla_draft_fwd = None
            backend.use_verify_shared_kv = False
            backend.use_verify_splitkv = True
            backend.token_to_kv_pool = SimpleNamespace(
                layer_router=SimpleNamespace(
                    route=lambda _: SimpleNamespace(sub_pool="window"),
                    read=lambda _: SimpleNamespace(
                        key=lambda: pool, value=lambda: pool
                    ),
                )
            )
            backend.req_to_token_pool = SimpleNamespace(size=1)
            backend.dllm_attention = None
            backend.page_size = 1
            backend.forward_metadata = SimpleNamespace(
                kv_indptr=None,
                kv_indices=None,
                windows={
                    "window": WindowRail(
                        kv_indptr=None, kv_indices=object(), kv_offsets=object()
                    )
                },
                qo_indptr=None,
                custom_mask=None,
                custom_mask_sliding_layers_only=False,
                mask_indptr=None,
                max_extend_len=3,
            )
            layer = SimpleNamespace(
                layer_id=0,
                tp_q_head_num=16,
                qk_head_dim=dim,
                v_head_dim=dim,
                k_scale=None,
                v_scale=None,
                logit_capping_method="tanh",
                logit_cap=0.0,
                is_cross_attention=False,
                attn_type=AttentionType.DECODER,
                sliding_window_size=sliding_window,
                scaling=dim**-0.5,
                xai_temperature_len=-1,
            )
            batch = SimpleNamespace(
                forward_mode=ForwardMode.TARGET_VERIFY,
                mha_one_shot=False,
                extend_seq_lens_cpu=None,
            )
            calls = []

            def record(name):
                def run(*args, **kwargs):
                    calls.append(name)
                    return True

                return run

            backend.verify_shared_kv_fwd = record("shared")
            backend.verify_splitkv_fwd = record("split")
            backend._forward_extend_kernel = record("extend")

            def invoke(expected, **kwargs):
                calls.clear()
                backend.forward_extend(
                    q, k, k, layer, batch, save_kv_cache=False, **kwargs
                )
                assert calls == [expected]

            expected = "split" if sliding_window > 0 else "shared"
            # Record the backend dispatch. The ordinary per-head kernel checks
            # its own feature contract before launching on full attention.
            ordinary = "extend" if sliding_window > 0 else "split"
            invoke(expected)
            backend.use_cuda_verify = False
            invoke(ordinary)
            backend.use_cuda_verify = True
            # Even a unit-valued scale is outside the CUDA BF16 contract.
            layer.k_scale = 1.0
            invoke(ordinary)
            layer.k_scale = None
            invoke(ordinary, sinks=q.new_empty(16))
            invoke("extend", score_mod=lambda *args: None)
            layer.is_cross_attention = True
            invoke(ordinary)
            layer.is_cross_attention = False
            batch.forward_mode = ForwardMode.EXTEND
            invoke("extend")
            batch.forward_mode = ForwardMode.TARGET_VERIFY
            backend.forward_metadata.max_extend_len = 6
            invoke(ordinary)
            backend.forward_metadata.max_extend_len = 3
            backend.cuda_verify_arch = (10, 0)
            invoke(ordinary)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
