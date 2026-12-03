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


def test_dspark_gqa_draft_binding_and_skip_proposal_kv_save_contract():
    import functools
    from unittest.mock import patch

    import sglang.srt.layers.attention.triton_backend as triton_backend_mod
    from sglang.srt.layers.attention.triton_backend_hip import (
        init_m31_draft,
        should_skip_proposal_kv_save,
    )
    from sglang.srt.layers.attention.triton_draft_hip import init_draft_backend
    from sglang.srt.mem_cache.kv.router import PlainPoolRouter

    def _make_runner(arch):
        alg = SimpleNamespace(
            is_dflash_family=lambda: True,
            is_dflash=lambda: False,
            is_dspark=lambda: True,
        )
        hf = SimpleNamespace(
            architectures=[arch],
            speculators_config={"algorithm": "dspark"},
        )
        return SimpleNamespace(
            spec_algorithm=alg,
            model_config=SimpleNamespace(hf_config=hf),
        )

    with (
        patch(
            "sglang.srt.layers.attention.triton_backend_hip.is_gfx95_supported",
            return_value=True,
        ),
        patch(
            "sglang.srt.layers.attention.triton_draft_hip.is_gfx95_supported",
            return_value=True,
        ),
        patch(
            "sglang.srt.layers.attention.triton_backend_hip.get_model",
            return_value=SimpleNamespace(quantization="quark"),
        ),
        patch(
            "sglang.srt.layers.attention.triton_draft_hip.get_parallel",
            return_value=SimpleNamespace(attn_dcp_size=1),
        ),
        patch(
            "sglang.srt.layers.attention.triton_draft_hip.get_exec",
            return_value=SimpleNamespace(
                deterministic=SimpleNamespace(enable_deterministic_inference=False)
            ),
        ),
    ):
        k31_backend = SimpleNamespace(
            sliding_window_size=2047,
            use_mla=False,
            use_verify_shared_kv=True,
            topk=1,
            dcp_size=1,
            skip_proposal_kv_save=False,
        )
        k31_runner = _make_runner("DSparkDraftModel")
        init_m31_draft(k31_backend, k31_runner.model_config.hf_config)
        init_draft_backend(k31_backend, k31_runner)
        k31_fn = k31_backend.verify_shared_kv_fwd.__wrapped__
        assert isinstance(k31_fn, functools.partial)
        assert k31_fn.keywords.get("allow_sliding_window") is True
        assert k31_fn.keywords.get("bf16_dot") is True
        assert k31_backend.skip_proposal_kv_save is True

        m31_backend = SimpleNamespace(
            sliding_window_size=4095,
            use_mla=False,
            use_verify_shared_kv=True,
            topk=1,
            dcp_size=1,
            skip_proposal_kv_save=False,
        )
        m31_runner = _make_runner("DSparkMiniMaxDraftModel")
        init_m31_draft(m31_backend, m31_runner.model_config.hf_config)
        init_draft_backend(m31_backend, m31_runner)
        m31_fn = m31_backend.verify_shared_kv_fwd.__wrapped__
        assert isinstance(m31_fn, functools.partial)
        assert m31_fn.keywords.get("allow_sliding_window") is True
        assert "bf16_dot" not in m31_fn.keywords
        assert m31_backend.skip_proposal_kv_save is False

        with patch(
            "sglang.srt.layers.attention.triton_draft_hip.get_parallel",
            return_value=SimpleNamespace(attn_dcp_size=8),
        ):
            dcp_backend = SimpleNamespace(
                sliding_window_size=2047,
                use_mla=False,
                use_verify_shared_kv=True,
                topk=1,
                dcp_size=1,
                skip_proposal_kv_save=False,
            )
            init_m31_draft(dcp_backend, k31_runner.model_config.hf_config)
            init_draft_backend(dcp_backend, k31_runner)
            assert dcp_backend.skip_proposal_kv_save is False

    with (
        patch(
            "sglang.srt.layers.attention.triton_backend_hip.is_gfx95_supported",
            return_value=True,
        ),
        patch(
            "sglang.srt.layers.attention.triton_draft_hip.is_gfx95_supported",
            return_value=True,
        ),
        patch(
            "sglang.srt.layers.attention.triton_backend_hip.get_model",
            return_value=SimpleNamespace(quantization="quark"),
        ),
        patch(
            "sglang.srt.layers.attention.triton_draft_hip.get_parallel",
            return_value=SimpleNamespace(attn_dcp_size=1),
        ),
        patch(
            "sglang.srt.layers.attention.triton_draft_hip.get_exec",
            return_value=SimpleNamespace(
                deterministic=SimpleNamespace(enable_deterministic_inference=True)
            ),
        ),
    ):
        det_backend = SimpleNamespace(
            sliding_window_size=2047,
            use_mla=False,
            use_verify_shared_kv=True,
            topk=1,
            dcp_size=1,
            skip_proposal_kv_save=False,
        )
        init_m31_draft(det_backend, k31_runner.model_config.hf_config)
        init_draft_backend(det_backend, k31_runner)
        assert det_backend.skip_proposal_kv_save is False

    # Exercise the real TritonAttnBackend.forward_extend write and verify_fwd branches.
    k_cache = torch.full((8, 2, 4), -7.0)
    v_cache = torch.full((8, 2, 4), -9.0)
    write_calls = []

    def _store(layer, loc_info, k, v, *_args):
        write_calls.append(loc_info.loc.clone())
        k_cache[loc_info.loc] = k.view(-1, 2, 4)
        v_cache[loc_info.loc] = v.view(-1, 2, 4)

    pool = SimpleNamespace(
        start_layer=0,
        layer_transfer_counter=None,
        set_kv_buffer=_store,
        get_key_buffer=lambda _lid: k_cache,
        get_value_buffer=lambda _lid: v_cache,
        get_kv_buffer=lambda _lid: (k_cache, v_cache),
    )
    pool.layer_router = PlainPoolRouter(pool, IdSpaceKind.FULL)

    backend = object.__new__(TritonAttnBackend)
    backend.dcp_size = 1
    backend.enable_deterministic = False
    backend.use_mla = False
    backend.use_dense_fp8_chunked_prefill = False
    backend.use_verify_gfx115 = False
    backend.use_verify_shared_kv = True
    backend.use_verify_splitkv = True
    backend.verify_mla_draft_fwd = None
    backend.skip_proposal_kv_save = True
    backend.page_size = 1
    backend.dllm_attention = None
    backend.allow_bidirectional_attention_in_extend = False
    backend.is_gfx950_m31_draft = False
    backend.token_to_kv_pool = pool
    backend.req_to_token_pool = SimpleNamespace(size=4)
    backend.window_write_sub_pools = frozenset()
    backend.forward_metadata = ForwardMetadata(
        attn_logits=None,
        attn_lse=None,
        max_extend_len=2,
        num_kv_splits=None,
        kv_indptr=torch.tensor([0, 2], dtype=torch.int32),
        kv_indices=torch.tensor([0, 1], dtype=torch.int64),
        qo_indptr=torch.tensor([0, 2], dtype=torch.int32),
        custom_mask=None,
        mask_indptr=None,
    )

    seen_prefix = []
    fallback_calls = []

    def _fake_verify_fwd(q, k, v, o, kb, vb, *_args, **_kwargs):
        seen_prefix.append(kb[:2].clone())
        o.fill_(1.0)
        return True

    def _fake_extend_kernel(_layer, _q, _k, _v, o, *_args, **_kwargs):
        fallback_calls.append(True)
        o.fill_(2.0)

    backend.verify_shared_kv_fwd = _fake_verify_fwd
    backend._forward_extend_kernel = _fake_extend_kernel

    layer = SimpleNamespace(
        layer_id=0,
        qk_head_dim=4,
        v_head_dim=4,
        tp_q_head_num=4,
        tp_k_head_num=2,
        tp_v_head_num=2,
        k_scale=None,
        v_scale=None,
        k_scale_float=1.0,
        v_scale_float=1.0,
        logit_capping_method="tanh",
        logit_cap=0.0,
        is_cross_attention=False,
        attn_type=AttentionType.DECODER,
        sliding_window_size=-1,
        scaling=0.5,
        xai_temperature_len=-1,
        window_anchor_at_start=False,
    )

    hip_stub = SimpleNamespace(
        check_extend=lambda *_args, **_kwargs: None,
        should_skip_proposal_kv_save=should_skip_proposal_kv_save,
        takes_rel_extend=lambda *_args, **_kwargs: False,
        takes_draft_block=lambda *_args, **_kwargs: False,
    )

    q = torch.zeros((2, 4 * 4))
    k_prop = torch.full((2, 2 * 4), 5.0)
    v_prop = torch.full((2, 2 * 4), 6.0)
    k_commit = torch.full((2, 2 * 4), 3.0)
    v_commit = torch.full((2, 2 * 4), 4.0)

    def _make_batch(mode, locs, *, mha_one_shot=False, attend_prefix=False):
        return SimpleNamespace(
            forward_mode=mode,
            out_cache_loc=torch.tensor(locs, dtype=torch.int64),
            out_cache_loc_is_physical=True,
            mha_one_shot=mha_one_shot,
            attn_attend_prefix_cache=attend_prefix,
            spec_info=None,
            extend_seq_lens_cpu=None,
        )

    with (
        patch.object(triton_backend_mod, "_is_hip", True),
        patch.object(triton_backend_mod, "_hip", hip_stub, create=True),
    ):
        # 1. Target-verify proposal skips writing sentinel proposal slots [4, 5].
        backend.forward_extend(
            q,
            k_prop,
            v_prop,
            layer,
            _make_batch(ForwardMode.TARGET_VERIFY, [4, 5]),
            save_kv_cache=True,
        )
        assert len(write_calls) == 0
        assert torch.equal(k_cache[4:6], torch.full((2, 2, 4), -7.0))
        assert torch.equal(v_cache[4:6], torch.full((2, 2, 4), -9.0))

        # 2. Ordinary EXTEND writes committed prefix slots [0, 1].
        backend.forward_extend(
            q,
            k_commit,
            v_commit,
            layer,
            _make_batch(ForwardMode.EXTEND, [0, 1]),
            save_kv_cache=True,
        )
        assert len(write_calls) == 1
        assert torch.equal(k_cache[:2], torch.full((2, 2, 4), 3.0))

        # 3. Next TARGET_VERIFY sees the committed prefix rows without overwriting [4, 5].
        backend.forward_extend(
            q,
            k_prop,
            v_prop,
            layer,
            _make_batch(ForwardMode.TARGET_VERIFY, [4, 5]),
            save_kv_cache=True,
        )
        assert len(write_calls) == 1
        assert torch.equal(seen_prefix[-1], torch.full((2, 2, 4), 3.0))
        assert torch.equal(k_cache[4:6], torch.full((2, 2, 4), -7.0))

        # 4. return_lse=True declines verify_fwd and falls back to extend kernel.
        out_lse = backend.forward_extend(
            q,
            k_prop,
            v_prop,
            layer,
            _make_batch(ForwardMode.TARGET_VERIFY, [4, 5]),
            save_kv_cache=True,
            return_lse=True,
        )
        assert isinstance(out_lse, tuple) and len(out_lse) == 2
        assert len(fallback_calls) == 2
