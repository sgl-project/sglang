import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.triton_backend import (
    ForwardMetadata,
    TritonAttnBackend,
    TritonMultiStepDraftBackend,
    WindowRail,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.spec_info import SpecInput, SpecInputType
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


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
    backend._use_dflash_draft_verify = False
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
        bidir_blocks=None,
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


class _DraftExtendInput(SpecInput):
    def __init__(self, num_tokens_per_req):
        super().__init__(SpecInputType.EAGLE_DRAFT_EXTEND)
        self.num_tokens_per_req = num_tokens_per_req
        self.extend_seq_lens_tensor = None


@pytest.mark.parametrize(
    ("stamped_width", "width"), ((9, 9), (None, 4), (-1, 4), (0, 4))
)
def test_graph_draft_extend_uses_the_runner_width(stamped_width, width):
    """BUG REGRESSION. A captured Triton draft extend strides by the width the
    runner stamps on spec_info (draft tokens plus boundary-KV front rows), not by
    num_draft_tokens; an unset width keeps num_draft_tokens."""
    batch_size = 2
    backend = _make_backend(batch_size)
    backend.num_draft_tokens = 4
    # Differs from num_draft_tokens, as under topk > 1: V2's fallback must not use it.
    backend.speculative_num_steps = 2
    spec_info = None if stamped_width is None else _DraftExtendInput(stamped_width)
    expected = torch.arange(0, (batch_size + 1) * width, width, dtype=torch.int32)
    for in_capture in (True, False):
        forward_batch = _make_forward_batch(batch_size, spec_info)
        forward_batch.forward_mode = ForwardMode.DRAFT_EXTEND_V2
        backend.init_forward_metadata_out_graph(forward_batch, in_capture=in_capture)
        assert torch.equal(backend.qo_indptr[: batch_size + 1], expected)
        if in_capture:
            assert backend.forward_metadata.max_extend_len == width


def _make_extend_backend(batch_size, *, deterministic, backend_cls=TritonAttnBackend):
    backend = backend_cls.__new__(backend_cls)
    backend.device = torch.device("cpu")
    backend.dcp_size = 1
    backend.enable_deterministic = deterministic
    backend.use_dense_fp8_chunked_prefill = False
    backend.allow_bidirectional_attention_in_extend = False
    backend.page_size = 1
    backend.use_sliding_window_kv_pool = False
    backend._use_dflash_draft_verify = False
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


def test_bidir_triton_guards_non_causal_swa_fp8_hip_and_one_shot(monkeypatch):
    from sglang.srt.layers.attention import triton_backend as tb_mod
    from sglang.srt.layers.attention import triton_backend_hip as hip_mod
    from sglang.srt.models.deepseek_common import attention_backend_handler as abh

    backend = _make_extend_backend(batch_size=1, deterministic=False)
    backend.forward_metadata.block_boundaries = torch.tensor(
        [[2, 4]], dtype=torch.int32
    )
    backend.use_dense_fp8_chunked_prefill = True
    q = torch.zeros((4, 1, 4))
    fwd = SimpleNamespace(
        batch_size=1,
        forward_mode=ForwardMode.EXTEND,
        mha_one_shot=False,
        attn_attend_prefix_cache=True,
        out_cache_loc=torch.zeros(4, dtype=torch.int64),
        extend_seq_lens=torch.tensor([4], dtype=torch.int32),
        extend_seq_lens_cpu=[4],
        seq_lens=torch.tensor([4], dtype=torch.int64),
        bidir_blocks=[(2, 4)],
    )

    # Non-causal, SWA, and HIP anchored window layers fail closed under bidir.
    layer_enc = _make_layer(sliding_window_size=-1)
    layer_enc.attn_type = AttentionType.ENCODER_ONLY
    layer_enc.window_anchor_at_start = False
    with pytest.raises(NotImplementedError):
        backend.forward_extend(
            q=q, k=q, v=q, layer=layer_enc, forward_batch=fwd, save_kv_cache=False
        )

    layer_swa = _make_layer(sliding_window_size=16)
    layer_swa.window_anchor_at_start = False
    with pytest.raises(NotImplementedError):
        backend.forward_extend(
            q=q, k=q, v=q, layer=layer_swa, forward_batch=fwd, save_kv_cache=False
        )

    layer_anchor = _make_layer(sliding_window_size=-1)
    layer_anchor.window_anchor_at_start = True
    monkeypatch.setattr(target=tb_mod, name="_is_hip", value=True)
    monkeypatch.setattr(target=tb_mod, name="_hip", value=hip_mod, raising=False)
    monkeypatch.setattr(
        target=hip_mod,
        name="anchored_window_kv",
        value=lambda _b, _l, _f: (
            torch.zeros(2, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int64),
        ),
    )
    monkeypatch.setattr(target=hip_mod, name="check_extend", value=lambda *_a: None)
    with pytest.raises(NotImplementedError):
        backend.forward_extend(
            q=q, k=q, v=q, layer=layer_anchor, forward_batch=fwd, save_kv_cache=False
        )

    # Dense FP8 chunked MHA, dense one-shot, DeepSeek FP8 prefill, and HIP shortcuts reject bidir.
    fp8_layer = SimpleNamespace(
        tp_q_head_num=12,
        tp_k_head_num=12,
        qk_head_dim=192,
        v_head_dim=128,
        sliding_window_size=-1,
        logit_cap=0.0,
    )
    fp8_q = torch.zeros((4, 12, 192), dtype=torch.float8_e4m3fn)
    fp8_v = torch.zeros((4, 12, 128), dtype=torch.float8_e4m3fn)
    assert not backend._can_run_dense_fp8_chunked_mha(
        q=fp8_q, k=fp8_q, v=fp8_v, layer=fp8_layer, forward_batch=fwd
    )
    with pytest.raises(NotImplementedError):
        backend._forward_extend_dense_one_shot(
            q=q,
            k=q,
            v=q,
            o=q,
            layer=layer_enc,
            forward_batch=fwd,
            causal=True,
            logits_soft_cap=0.0,
        )

    hip_be = SimpleNamespace(
        forward_metadata=SimpleNamespace(
            custom_mask=None,
            block_boundaries=torch.tensor([[2, 4]], dtype=torch.int32),
            max_extend_len=4,
        ),
        dllm_attention=None,
        is_hip_dspark_draft=True,
    )
    hip_layer = SimpleNamespace(
        k_scale=None,
        window_anchor_at_start=False,
        xai_temperature_len=None,
        qk_head_dim=64,
        v_head_dim=64,
    )
    assert not hip_mod.takes_rel_extend(
        backend=hip_be, rel_bias=torch.zeros(1), sinks=None, layer=hip_layer
    )
    assert not hip_mod.takes_draft_block(
        backend=hip_be,
        layer=hip_layer,
        rel_bias=None,
        score_mod=None,
        sinks=None,
        logits_soft_cap=0.0,
        sliding_window_size=-1,
    )

    monkeypatch.setattr(target=abh, name="_is_hip", value=True)
    monkeypatch.setattr(target=abh, name="is_gfx95_supported", value=lambda: True)
    monkeypatch.setattr(
        target=abh.envs.SGLANG_TRITON_FP8_PREFILL_ATTN, name="get", value=lambda: True
    )
    monkeypatch.setattr(
        target=abh,
        name="get_parallel",
        value=lambda: SimpleNamespace(dcp_enabled=False),
    )
    ds_attn = SimpleNamespace(
        kv_cache_dtype="fp8_e4m3",
        num_local_heads=12,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        kv_lora_rank=512,
    )
    ds_fwd = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        extend_prefix_lens_cpu=[4],
        bidir_blocks=[(2, 4)],
    )
    assert not abh._can_use_triton_dense_fp8_prefill(attn=ds_attn, forward_batch=ds_fwd)
    ds_fwd.bidir_blocks = None
    assert abh._can_use_triton_dense_fp8_prefill(attn=ds_attn, forward_batch=ds_fwd)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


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


def _make_multistep_step_backend(**overrides):
    backend = TritonAttnBackend.__new__(TritonAttnBackend)
    defaults = {
        "dllm_attention": None,
        "runs_decode": True,
        "num_head": 4,
        "max_kv_splits": 4,
        "v_head_dim": 64,
        "extra_v_head_dims": (32,),
        "lean_total_programs": 8,
        "lean_block_m": 16,
        "lean_v_head_dim": 64,
        "device": "cpu",
        "skip_prefill": True,
        "is_draft_runner": False,
        "max_kv_len": 128,
        "num_draft_tokens": 1,
        "mla_dcp_window_verify": None,
        "window_lengths": {},
        "window_write_sub_pools": {},
    }
    defaults.update(overrides)
    for k, v in defaults.items():
        setattr(backend, k, v)
    return backend


def _make_multistep_backend(backends, steps=4):
    multi = TritonMultiStepDraftBackend.__new__(TritonMultiStepDraftBackend)
    multi.attn_backends = backends
    multi.speculative_num_steps = steps
    multi.device = "cpu"
    multi.topk = 1
    multi.max_kv_len = 128
    multi.window_rail = False
    multi.sliding_window_size = None
    return multi


def _decode_scratch_ptrs(backend):
    tensors = [
        backend.cuda_graph_attn_logits,
        backend.cuda_graph_attn_lse,
        backend.cuda_graph_lean_Mp,
        backend.cuda_graph_lean_Lp,
        backend.cuda_graph_lean_Op,
        backend.cuda_graph_lean_locks,
        *(
            backend.cuda_graph_extra_attn_logits[w]
            for w in sorted(backend.cuda_graph_extra_attn_logits)
        ),
    ]
    return [t.data_ptr() for t in tensors]


def test_multistep_draft_shares_decode_scratch_and_rebinds_on_recapture():
    backends = [_make_multistep_step_backend() for _ in range(3)]
    multi = _make_multistep_backend(backends, steps=4)

    multi.init_cuda_graph_state(2, 8)
    first_ptrs = _decode_scratch_ptrs(backends[0])
    for step, backend in enumerate(backends):
        assert _decode_scratch_ptrs(backend) == first_ptrs
        assert (
            backend.cuda_graph_kv_indices.data_ptr()
            == multi.cuda_graph_kv_indices[step].data_ptr()
        )
    assert len({id(b.cuda_graph_extra_attn_logits) for b in backends}) == len(backends)
    assert len({b.cuda_graph_kv_indices.data_ptr() for b in backends}) == len(backends)

    # Recapturing at a larger token budget reallocates once and rebinds every step.
    multi.init_cuda_graph_state(2, 16)
    second_ptrs = _decode_scratch_ptrs(backends[0])
    assert backends[0].cuda_graph_attn_logits.shape[0] == 16
    assert all(a != b for a, b in zip(first_ptrs, second_ptrs))
    for backend in backends:
        assert _decode_scratch_ptrs(backend) == second_ptrs


@pytest.mark.parametrize(
    ("field", "value"), [("runs_decode", False), ("max_kv_splits", 8)]
)
def test_multistep_draft_rejects_mismatched_scratch_geometry(field, value):
    backends = [_make_multistep_step_backend() for _ in range(3)]
    setattr(backends[-1], field, value)
    multi = _make_multistep_backend(backends, steps=4)
    with pytest.raises(AssertionError, match="decode scratch mismatch"):
        multi.init_cuda_graph_state(2, 8)
