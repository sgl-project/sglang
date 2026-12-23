"""MegaMoE capacity selection must keep one cross-rank wire protocol.

Exercises the real host dispatch and instance cache in ``mega_moe_flydsl`` with
CPU tensors, and the startup capacity check in ``mega_moe_hook``. Only the
AITER constructor/kernel and the per-forward DP context are replaced; GPU
collectives and graph replay are out of scope.
"""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import sglang.srt.arg_groups.mega_moe_hook as hook
import sglang.srt.layers.moe.mega_moe_flydsl as mega
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

LARGE = 16384
DECODE = 512
EXPERTS = 384
TOPK = 6
HIDDEN = 8


def _layer(value=0):
    return SimpleNamespace(
        num_experts=EXPERTS,
        should_fuse_routed_scaling_factor_in_topk=True,
        uses_expert_location=False,
        **{
            name: torch.full((48, 4), value, dtype=torch.uint8)
            for name in ("_mega_w1", "_mega_w1_scale", "_mega_w2", "_mega_w2_scale")
        },
    )


@pytest.fixture
def runtime(monkeypatch):
    state = SimpleNamespace(
        rank=0,
        capture=False,
        extend=False,
        global_tokens=None,
        events=[],
        instances={},
    )
    monkeypatch.setenv("SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR", str(LARGE))
    monkeypatch.setenv("SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR", str(DECODE))
    monkeypatch.setenv("SGLANG_AITER_MEGA_RANK_SYNC", "1")
    monkeypatch.setenv("SGLANG_AMD_FLYDSL_MEGA_QUANT", "a8w4")
    monkeypatch.setattr(mega, "_MEGA_MOE_INSTANCE", {})
    mega._warn_decode_mtpr_merged.cache_clear()
    # CPU-only PyTorch raises from the real query.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mega, "get_is_capture_mode", lambda: state.capture)
    monkeypatch.setattr(mega, "get_is_extend_in_batch", lambda: state.extend)
    monkeypatch.setattr(mega, "get_dp_global_num_tokens", lambda: state.global_tokens)
    monkeypatch.setattr(mega, "_ensure_mori_shmem", lambda: None)
    monkeypatch.setattr(mega, "_ep_rank_world", lambda: (state.rank, 8))

    class FakeMegaMoEV2:
        def __init__(self, **kwargs):
            assert not torch.cuda.is_current_stream_capturing()
            self.rank = kwargs["rank"]
            self.capacity = kwargs["max_tok_per_rank"]
            state.events.append(("build", self.rank, self.capacity))
            state.instances[self.rank, self.capacity] = self

        def forward(self, x, weights, ids, slice_output=False):
            state.events.append(("forward", self.rank, self.capacity))
            return torch.full_like(x, self.capacity)

    monkeypatch.setattr(
        mega, "_import_aiter_megamoe", lambda: SimpleNamespace(op=FakeMegaMoEV2)
    )

    def run(
        local_rows,
        global_tokens=None,
        *,
        rank=0,
        mode=ForwardMode.DECODE,
        extend=False,
        capture=False,
        layer=None,
    ):
        state.rank = rank
        state.extend = extend
        state.capture = capture
        state.global_tokens = global_tokens
        topk = Mock(
            return_value=SimpleNamespace(
                topk_ids=torch.zeros(local_rows, TOPK, dtype=torch.int64),
                topk_weights=torch.ones(local_rows, TOPK),
            )
        )
        topk.routing_inputs.return_value = (None, None)
        moe = SimpleNamespace(
            config=SimpleNamespace(
                hidden_size=HIDDEN,
                num_experts_per_tok=TOPK,
                moe_intermediate_size=HIDDEN,
                swiglu_limit=0.0,
            ),
            num_fused_shared_experts=0,
            experts=state.layer if layer is None else layer,
            gate=lambda h, forward_batch=None: torch.zeros(h.shape[0], EXPERTS),
            topk=topk,
            is_hash=False,
            layer_id=0,
            routed_scaling_factor=1.0,
            routed_scaling_factor_fused_in_topk=True,
        )
        forward_batch = (
            None
            if mode is None
            else SimpleNamespace(forward_mode=mode, num_token_non_padded=None)
        )
        hidden = torch.zeros(local_rows, HIDDEN, dtype=torch.float32)
        return mega._run_mega_routed(moe, hidden, forward_batch, None)

    state.layer = _layer()
    state.run = run
    return state


def _built(runtime, rank=0):
    return [c for event, pe, c in runtime.events if event == "build" and pe == rank]


def _forwarded(runtime):
    return [c for event, _, c in runtime.events if event == "forward"]


def _run_step(runtime, ranks):
    for rank, kwargs in enumerate(ranks):
        runtime.run(rank=rank, **kwargs)
    return _forwarded(runtime)


@pytest.mark.parametrize("capture", [False, True])
def test_rank_local_rows_across_the_decode_capacity_fail_instead_of_splitting(
    runtime, capture
):
    # EP8 / DP8 with dense TP1 and the DP LM head gathers neither DP token
    # counts nor a DP-max graph bucket, so one rank can decode 128 rows while
    # another decodes 1024. Startup rejects such configs; if one slips through,
    # the overflowing rank must fail rather than run the large capacity alone.
    mode = ForwardMode.TARGET_VERIFY
    runtime.run(128, [128], rank=0, mode=mode, capture=capture)
    with pytest.raises(AssertionError, match=f"exceed MTPR {DECODE}"):
        runtime.run(1024, [1024], rank=1, mode=mode, capture=capture)
    assert _forwarded(runtime) == [DECODE]


def test_decode_step_ignores_rank_local_counts_and_graph_buckets(runtime):
    # Within the decode capacity: each rank sees only its own count, replays
    # the bucket of its own batch, or runs eager beside the graph replays.
    step = [
        dict(local_rows=7, global_tokens=[7]),
        dict(local_rows=480, global_tokens=[480]),
        dict(local_rows=56, mode=ForwardMode.TARGET_VERIFY, capture=True),
        dict(local_rows=448, mode=ForwardMode.TARGET_VERIFY, capture=True),
        dict(local_rows=448, global_tokens=[448], mode=ForwardMode.TARGET_VERIFY),
        dict(local_rows=0, global_tokens=[0], mode=ForwardMode.IDLE),
        dict(local_rows=0, mode=ForwardMode.IDLE, capture=True),
        dict(local_rows=7, global_tokens=[7, 480, 56, 448, 448, 0, 0, 7]),
    ]
    assert _run_step(runtime, step) == [DECODE] * len(step)


def test_draft_extend_and_idle_ranks_share_the_decode_capacity(runtime):
    # The draft extend after a verify runs DRAFT_EXTEND_V2 on ranks with
    # requests, eager or from its graph, and IDLE on the rest.
    step = [
        dict(local_rows=56, mode=ForwardMode.DRAFT_EXTEND_V2, capture=True),
        dict(local_rows=448, global_tokens=[448], mode=ForwardMode.DRAFT_EXTEND_V2),
        dict(local_rows=0, global_tokens=[0], mode=ForwardMode.IDLE),
    ]
    assert _run_step(runtime, step) == [DECODE] * len(step)


def test_an_extend_on_any_rank_moves_the_step_to_the_large_capacity(runtime):
    # is_extend_in_batch is max-reduced, and decode graphs do not replay in
    # this step; a prefill graph does, captured with the flag cleared.
    prefill_graph = dict(mode=ForwardMode.EXTEND, capture=True)
    step = [
        dict(local_rows=128, global_tokens=[128] * 8, **prefill_graph),
        dict(local_rows=4096, global_tokens=[4096], mode=ForwardMode.EXTEND),
        dict(local_rows=7, global_tokens=[7]),
        dict(local_rows=448, global_tokens=[448], mode=ForwardMode.TARGET_VERIFY),
        dict(local_rows=448, global_tokens=[448], mode=ForwardMode.DRAFT_EXTEND_V2),
        dict(local_rows=0, global_tokens=[0], mode=ForwardMode.IDLE),
    ]
    for kwargs in step[1:]:
        kwargs["extend"] = True
    assert _run_step(runtime, step) == [LARGE] * len(step)


@pytest.mark.parametrize("mode", [ForwardMode.DECODE, ForwardMode.EXTEND])
def test_first_call_builds_every_capacity_in_one_order(runtime, mode):
    for rank in range(2):
        runtime.run(1, [1], rank=rank, mode=mode, extend=mode.is_extend())
    assert _built(runtime, 0) == _built(runtime, 1) == [DECODE, LARGE]

    runtime.run(1, capture=True)
    runtime.run(1, [1], mode=ForwardMode.EXTEND, extend=True)
    assert _built(runtime, 0) == [DECODE, LARGE]


def _cfg(**overrides):
    # Recipe c128 EP8 arm: DP8, DSpark with 7 draft tokens.
    cfg = dict(
        disaggregation_mode="null",
        attn_cp_size=1,
        attn_dp_size=8,
        ep_join_mode=None,
        max_running_requests=256,
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=7,
        speculative_eagle_topk=1,
    )
    cfg.update(overrides)
    return SimpleNamespace(**cfg)


@pytest.fixture
def startup(monkeypatch):
    monkeypatch.setenv("SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR", str(LARGE))
    monkeypatch.setenv("SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR", str(DECODE))
    monkeypatch.setattr(hook, "get_platform", lambda: SimpleNamespace(is_hip=True))
    monkeypatch.setattr(hook, "resolving_view", lambda server_args: server_args)
    return hook.validate_flydsl_decode_capacity


def test_startup_rejects_a_decode_capacity_one_rank_can_overflow(startup):
    # One rank may then decode 1024 rows beside another's 128.
    with pytest.raises(ValueError, match="at least 1024"):
        startup(_cfg(max_running_requests=8 * 1024, speculative_algorithm=None))


def test_ep_fp8_block_dp_sync_agreement(monkeypatch):
    import sglang.srt.layers.moe.mega_moe as mega_cuda

    def _pad(bs, buckets):
        return next(b for b in buckets if b >= bs)

    buckets_small = [1, 2, 4, 8]
    buckets_large = [1, 2, 4, 8, 12, 16, 24, 32, 64]

    # When max_bs=8 and ranks hold [4, 16] under dense_tp=1, all ranks must fall back to eager.
    for rank_bs in (4, 16):
        assert not mega_cuda.ep_fp8_block_dp_can_run_graph(
            require_mlp_sync=True,
            require_mlp_tp_gather=False,
            ep_max_tokens=32,
            captured_req_width=4,
            max_bs=8,
            capture_bs=buckets_small,
            disable_padding=False,
            global_num_tokens_cpu=[4, 16],
        )

    # When max_bs=64 and ranks hold [1, 6] (all <= ep_max_bs=8), ranks stay local in ep_fp8_block buckets.
    assert (
        mega_cuda.ep_fp8_block_dp_replay_bs(
            raw_bs=1,
            pad_to_bucket=_pad,
            capture_bs=buckets_large,
            require_mlp_sync=True,
            require_mlp_tp_gather=False,
            ep_max_tokens=32,
            captured_req_width=4,
            global_num_tokens_cpu=[1, 6],
        )
        == 1
    )
    assert (
        mega_cuda.ep_fp8_block_dp_replay_bs(
            raw_bs=6,
            pad_to_bucket=_pad,
            capture_bs=buckets_large,
            require_mlp_sync=True,
            require_mlp_tp_gather=False,
            ep_max_tokens=32,
            captured_req_width=4,
            global_num_tokens_cpu=[1, 6],
        )
        == 8
    )

    # When max_bs=64 and ranks hold [4, 16], rank 0 pads above ep_max_bs=8 so all ranks run MegaMoE graphs.
    assert mega_cuda.ep_fp8_block_dp_can_run_graph(
        require_mlp_sync=True,
        require_mlp_tp_gather=False,
        ep_max_tokens=32,
        captured_req_width=4,
        max_bs=64,
        capture_bs=buckets_large,
        disable_padding=False,
        global_num_tokens_cpu=[4, 16],
    )
    assert (
        mega_cuda.ep_fp8_block_dp_replay_bs(
            raw_bs=4,
            pad_to_bucket=_pad,
            capture_bs=buckets_large,
            require_mlp_sync=True,
            require_mlp_tp_gather=False,
            ep_max_tokens=32,
            captured_req_width=4,
            global_num_tokens_cpu=[4, 16],
        )
        == 12
    )
    assert (
        mega_cuda.ep_fp8_block_dp_replay_bs(
            raw_bs=16,
            pad_to_bucket=_pad,
            capture_bs=buckets_large,
            require_mlp_sync=True,
            require_mlp_tp_gather=False,
            ep_max_tokens=32,
            captured_req_width=4,
            global_num_tokens_cpu=[4, 16],
        )
        == 16
    )

    # _use_ep_fp8_block cleanly gates on num_tokens <= tokens_per_rank during capture without raising.
    moe_stub = SimpleNamespace(
        experts=SimpleNamespace(_ep_fp8_block_bufs=SimpleNamespace(tokens_per_rank=32))
    )
    monkeypatch.setattr(mega_cuda, "get_is_capture_mode", lambda: True)
    assert mega_cuda._use_ep_fp8_block(moe_stub, 32) is True
    assert mega_cuda._use_ep_fp8_block(moe_stub, 48) is False
    monkeypatch.setattr(mega_cuda, "get_is_capture_mode", lambda: False)
    assert mega_cuda._use_ep_fp8_block(moe_stub, 4) is False

    from sglang.srt.managers.scheduler_components.dp_attn import _update_gather_batch

    sync_info = SimpleNamespace(
        num_tokens=4,
        num_tokens_for_logprob=4,
        global_num_tokens=[4, 16],
        global_num_tokens_for_logprob=[4, 16],
        is_extend_in_batch=False,
        tbo_split_seq_index=None,
        global_forward_mode=ForwardMode.DECODE,
        can_run_decode_cuda_graph=True,
        can_run_draft_cuda_graph=True,
        can_run_prefill_cuda_graph=False,
        prefill_cuda_graph_max_prefix_len=0,
    )
    batch_stub = SimpleNamespace()
    _update_gather_batch(
        batch_stub,
        sync_info,
        require_mlp_tp_gather=False,
        draft_require_mlp_tp_gather=None,
    )
    assert batch_stub.global_num_tokens == [4]
    assert batch_stub.dp_all_num_tokens == [4, 16]

    from sglang.srt.managers.schedule_batch import ScheduleBatch

    sb = ScheduleBatch(reqs=[])
    sb.global_num_tokens = [4]
    sb.global_num_tokens_for_logprob = [4]
    sb.dp_all_num_tokens = [4, 16]
    sb_copy = sb.copy()
    assert sb_copy.dp_all_num_tokens == [4, 16]

    assert not mega_cuda.ep_fp8_block_dp_can_run_graph(
        require_mlp_sync=True,
        require_mlp_tp_gather=False,
        ep_max_tokens=32,
        captured_req_width=4,
        max_bs=8,
        capture_bs=buckets_small,
        disable_padding=False,
        global_num_tokens_cpu=batch_stub.dp_all_num_tokens,
    )


def test_ep_fp8_block_disable_padding_requires_all_dp_ranks_captured():
    import sglang.srt.layers.moe.mega_moe as mega_cuda

    buckets = [1, 2, 4, 8, 12, 16]
    base_kw = dict(
        require_mlp_sync=True,
        require_mlp_tp_gather=False,
        ep_max_tokens=32,
        max_bs=16,
        capture_bs=buckets,
        disable_padding=True,
    )

    # Uncaptured local counts or idle rank (0) must reject uniformly across DP ranks.
    for counts in ([3, 4], [0, 4], [0, 0], [2, 33], [4, 16], [8, 12]):
        assert not mega_cuda.ep_fp8_block_dp_can_run_graph(
            captured_req_width=4,
            global_num_tokens_cpu=counts,
            **base_kw,
        )
    assert not mega_cuda.ep_fp8_block_dp_can_run_graph(
        captured_req_width=1,
        global_num_tokens_cpu=[3, 4],
        **base_kw,
    )
    assert not mega_cuda.ep_fp8_block_dp_can_run_graph(
        captured_req_width=1,
        global_num_tokens_cpu=[0, 4],
        **base_kw,
    )
    assert not mega_cuda.ep_fp8_block_dp_can_run_graph(
        captured_req_width=1,
        global_num_tokens_cpu=None,
        **base_kw,
    )

    # Uniformly captured ranks on the same side of ep_max_bs are admitted.
    for counts in ([2, 4], [1, 8], [12, 16]):
        assert mega_cuda.ep_fp8_block_dp_can_run_graph(
            captured_req_width=4,
            global_num_tokens_cpu=counts,
            **base_kw,
        )

    # Inactive when dp_size=1 (no MLP sync) or when MLP TP gather already synchronizes buckets.
    assert mega_cuda.ep_fp8_block_dp_can_run_graph(
        require_mlp_sync=False,
        require_mlp_tp_gather=False,
        ep_max_tokens=32,
        captured_req_width=1,
        max_bs=8,
        capture_bs=[1, 2, 4, 8],
        disable_padding=True,
        global_num_tokens_cpu=[3, 4],
    )
    assert mega_cuda.ep_fp8_block_dp_can_run_graph(
        require_mlp_sync=True,
        require_mlp_tp_gather=True,
        ep_max_tokens=32,
        captured_req_width=1,
        max_bs=8,
        capture_bs=[1, 2, 4, 8],
        disable_padding=True,
        global_num_tokens_cpu=[3, 4],
    )


def test_ep_fp8_block_excludes_breakable_piecewise_and_extend_capture(monkeypatch):
    import sglang.srt.layers.moe.mega_moe as mega_cuda

    moe_stub = SimpleNamespace(
        experts=SimpleNamespace(_ep_fp8_block_bufs=SimpleNamespace(tokens_per_rank=32))
    )
    monkeypatch.setattr(mega_cuda, "get_is_capture_mode", lambda: True)
    monkeypatch.setattr(mega_cuda, "is_in_breakable_cuda_graph", lambda: True)
    monkeypatch.setattr(mega_cuda, "is_in_tc_piecewise_cuda_graph", lambda: False)
    assert mega_cuda._use_ep_fp8_block(moe_stub, 16) is False
    assert mega_cuda._use_ep_fp8_block(moe_stub, 64) is False

    monkeypatch.setattr(mega_cuda, "is_in_breakable_cuda_graph", lambda: False)
    monkeypatch.setattr(mega_cuda, "is_in_tc_piecewise_cuda_graph", lambda: True)
    assert mega_cuda._use_ep_fp8_block(moe_stub, 16) is False

    monkeypatch.setattr(mega_cuda, "is_in_tc_piecewise_cuda_graph", lambda: False)
    for blocked_mode in (
        ForwardMode.EXTEND,
        ForwardMode.MIXED,
        ForwardMode.DLLM_EXTEND,
    ):
        fb = SimpleNamespace(forward_mode=blocked_mode)
        assert mega_cuda._use_ep_fp8_block(moe_stub, 16, fb) is False
    for allowed_mode in (
        ForwardMode.DECODE,
        ForwardMode.TARGET_VERIFY,
        ForwardMode.DRAFT_EXTEND_V2,
        ForwardMode.IDLE,
    ):
        fb = SimpleNamespace(forward_mode=allowed_mode)
        assert mega_cuda._use_ep_fp8_block(moe_stub, 16, fb) is True
        assert mega_cuda._use_ep_fp8_block(moe_stub, 64, fb) is False


def test_all_four_graph_runners_unpadded_dp_agreement(monkeypatch):
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )
    from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
        EAGLEDraftCudaGraphRunner,
    )
    from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import (
        EAGLEDraftExtendCudaGraphRunner,
    )
    from sglang.srt.speculative.multi_layer_eagle_draft_extend_cuda_graph_runner import (
        MultiLayerEagleDraftExtendCudaGraphRunner,
    )

    monkeypatch.setattr(
        "sglang.srt.model_executor.runner.decode_cuda_graph_runner.megakernel_can_run_graph",
        lambda model, fb: True,
    )

    capture_bs = [1, 2, 4, 8]
    backend = SimpleNamespace(can_run=lambda fb, key: key.size in capture_bs)

    def _make_fb(local_bs, dp_counts):
        return SimpleNamespace(
            batch_size=local_bs,
            seq_lens=torch.zeros(local_bs, dtype=torch.int32),
            replace_embeds=None,
            ragged_verify_layout=None,
            spec_info=None,
            beam=None,
            forward_mode=ForwardMode.DECODE,
            can_run_decode_cuda_graph=True,
            can_run_dp_draft_cuda_graph=True,
            dp_all_num_tokens_cpu=dp_counts,
            original_global_num_tokens_cpu=[local_bs],
            capture_hidden_mode=0,
        )

    decode_runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
    decode_runner.model_runner = SimpleNamespace(
        model=None,
        spec_algorithm=SimpleNamespace(is_ngram=lambda: False),
    )
    decode_runner.ragged_verify_mode = False
    decode_runner.require_mlp_tp_gather = False
    decode_runner.require_mlp_sync = True
    decode_runner.disable_padding = True
    decode_runner.backend = backend
    decode_runner.ep_fp8_block_max_tokens = 32
    decode_runner.captured_req_width = 4
    decode_runner.max_bs = 8
    decode_runner.capture_bs = capture_bs
    decode_runner.is_encoder_decoder = False
    decode_runner.enable_two_batch_overlap = False
    decode_runner.capture_hidden_mode = 0
    decode_runner._resolve_lora_variant = lambda fb: None
    decode_runner._resolve_attention_variant = lambda fb, bs: None
    decode_runner._resolve_logits_variant = lambda fb: None

    draft_runner = EAGLEDraftCudaGraphRunner.__new__(EAGLEDraftCudaGraphRunner)
    draft_runner.require_mlp_tp_gather = False
    draft_runner.require_mlp_sync = True
    draft_runner.disable_padding = True
    draft_runner.backend = backend
    draft_runner.ep_fp8_block_max_tokens = 32
    draft_runner.captured_req_width = 1
    draft_runner.max_bs = 8
    draft_runner.capture_bs = capture_bs
    draft_runner._sampling_variant = lambda fb: None
    draft_runner._resolve_attention_variant = lambda fb, bs: None

    extend_runner = EAGLEDraftExtendCudaGraphRunner.__new__(
        EAGLEDraftExtendCudaGraphRunner
    )
    extend_runner.require_mlp_tp_gather = False
    extend_runner.require_mlp_sync = True
    extend_runner.disable_padding = True
    extend_runner.backend = backend
    extend_runner.ep_fp8_block_max_tokens = 32
    extend_runner.captured_req_width = 4
    extend_runner.max_bs = 8
    extend_runner.capture_bs = capture_bs
    extend_runner._resolve_attention_variant = lambda fb, bs: None

    ml_extend_runner = MultiLayerEagleDraftExtendCudaGraphRunner.__new__(
        MultiLayerEagleDraftExtendCudaGraphRunner
    )
    ml_extend_runner.require_mlp_tp_gather = False
    ml_extend_runner.require_mlp_sync = True
    ml_extend_runner.disable_padding = True
    ml_extend_runner.backend = backend
    ml_extend_runner.ep_fp8_block_max_tokens = 32
    ml_extend_runner.captured_req_width = 4
    ml_extend_runner.max_bs = 8
    ml_extend_runner.capture_bs = capture_bs

    for runner in (decode_runner, draft_runner, extend_runner, ml_extend_runner):
        for bad_counts in ([3, 4], [0, 4]):
            results = [
                runner.can_run_graph(_make_fb(bs, bad_counts)) for bs in bad_counts
            ]
            assert results == [False, False]
        good_results = [runner.can_run_graph(_make_fb(bs, [2, 4])) for bs in (2, 4)]
        assert good_results == [True, True]

    # Standard MegaMoE (ep_fp8_block_max_tokens=None): asymmetric overflow
    # above max_bs (or unpadded bucket miss) must fall back uniformly on every
    # DP rank only for MegaMoE, leaving DeepEP/Mooncake/MoRI/etc. untouched.
    from sglang.srt.layers.dp_attention import require_uniform_dp_decode_graph
    from sglang.srt.speculative.frozen_kv_mtp_cuda_graph_runner import (
        FrozenKVMTPCudaGraphRunner,
    )

    assert require_uniform_dp_decode_graph(moe_a2a_backend="megamoe") is True
    for other_backend in ("deepep", "deepep_v2", "mooncake", "mori", "pplx", "none"):
        assert require_uniform_dp_decode_graph(moe_a2a_backend=other_backend) is False

    frozen_runner = FrozenKVMTPCudaGraphRunner.__new__(FrozenKVMTPCudaGraphRunner)
    frozen_runner.require_mlp_tp_gather = False
    frozen_runner.require_mlp_sync = True
    frozen_runner.disable_padding = False
    frozen_runner.backend = backend
    frozen_runner.captured_req_width = 2
    frozen_runner.topk = 2
    frozen_runner.max_bs = 8
    frozen_runner.capture_bs = capture_bs

    all_five = (
        (decode_runner, 1),
        (draft_runner, 1),
        (extend_runner, 1),
        (ml_extend_runner, 1),
        (frozen_runner, 2),
    )

    for runner, _ in all_five:
        runner.ep_fp8_block_max_tokens = None

    for runner, topk in all_five:
        # MegaMoE (require_uniform_dp_decode_graph=True): padded & unpadded
        runner.require_uniform_dp_decode_graph = True
        runner.disable_padding = False
        assert [
            runner.can_run_graph(
                SimpleNamespace(
                    **{**_make_fb(bs, [4, 12]).__dict__, "batch_size": bs * topk}
                )
            )
            for bs in (4, 12)
        ] == [False, False]
        # DP-local drafts (e.g. DFlash, dense DSpark) omit cross-DP counts and
        # must remain eligible when their local batch fits.
        assert runner.can_run_graph(
            SimpleNamespace(
                **{
                    **_make_fb(4, None).__dict__,
                    "batch_size": 4 * topk,
                    "original_global_num_tokens_cpu": None,
                }
            )
        )
        assert [
            runner.can_run_graph(
                SimpleNamespace(
                    **{**_make_fb(bs, [0, 8]).__dict__, "batch_size": bs * topk}
                )
            )
            for bs in (0, 8)
        ] == [True, True]

        runner.disable_padding = True
        for bad_counts in ([3, 4], [0, 4]):
            assert [
                runner.can_run_graph(
                    SimpleNamespace(
                        **{
                            **_make_fb(bs, bad_counts).__dict__,
                            "batch_size": bs * topk,
                        }
                    )
                )
                for bs in bad_counts
            ] == [False, False]

        # Non-MegaMoE (e.g. DeepEP / Mooncake / MoRI): fitting DP ranks keep
        # independent CUDA graph replay on both padded overflow and unpadded miss.
        runner.require_uniform_dp_decode_graph = False
        runner.disable_padding = False
        assert [
            runner.can_run_graph(
                SimpleNamespace(
                    **{**_make_fb(bs, [4, 12]).__dict__, "batch_size": bs * topk}
                )
            )
            for bs in (4, 12)
        ] == [True, False]

        runner.disable_padding = True
        assert [
            runner.can_run_graph(
                SimpleNamespace(
                    **{**_make_fb(bs, [0, 4]).__dict__, "batch_size": bs * topk}
                )
            )
            for bs in (0, 4)
        ] == [False, True]

    # Ragged verify graph must also be rejected uniformly across both busy and
    # idle DP ranks for MegaMoE without MLP TP gather, while remaining allowed
    # for non-MegaMoE backends.
    decode_runner.attn_backend = SimpleNamespace(supports_ragged_verify_graph=True)
    decode_runner.capture_num_tokens = [4, 8]
    decode_runner._ragged_capture_slots = lambda n: n
    decode_runner.disable_padding = False
    decode_runner.ragged_verify_mode = True
    ragged_layout = SimpleNamespace(graph_num_tokens=4)
    busy_ragged_fb = SimpleNamespace(
        **{
            **_make_fb(4, [4, 0]).__dict__,
            "forward_mode": ForwardMode.TARGET_VERIFY,
            "ragged_verify_layout": ragged_layout,
        }
    )
    idle_ragged_fb = SimpleNamespace(
        **{
            **_make_fb(0, [4, 0]).__dict__,
            "forward_mode": ForwardMode.IDLE,
            "ragged_verify_layout": None,
        }
    )
    decode_runner.require_uniform_dp_decode_graph = True
    assert (
        decode_runner._can_run_ragged_verify_graph(busy_ragged_fb, ragged_layout)
        is False
    )
    assert [
        decode_runner.can_run_graph(fb) for fb in (busy_ragged_fb, idle_ragged_fb)
    ] == [False, False]
    decode_runner.require_uniform_dp_decode_graph = False
    assert (
        decode_runner._can_run_ragged_verify_graph(busy_ragged_fb, ragged_layout)
        is True
    )
    assert [
        decode_runner.can_run_graph(fb) for fb in (busy_ragged_fb, idle_ragged_fb)
    ] == [True, True]


def test_forward_mega_moe_reserves_sms_only_during_capture(monkeypatch):
    import sglang.srt.layers.moe.mega_moe as mega_cuda

    class _DummyStream:
        def wait_stream(self, _other):
            pass

    class _DummyTensor:
        def __init__(self, n):
            self.shape = (n, 8)

        def record_stream(self, _stream):
            pass

        def add_(self, _other):
            return self

    seen = []
    monkeypatch.setattr(mega_cuda, "_use_amd_flydsl_mega_moe", lambda _: False)
    monkeypatch.setattr(mega_cuda, "_use_ep_fp8_block", lambda *a, **kw: False)
    monkeypatch.setattr(mega_cuda, "is_in_breakable_cuda_graph", lambda: False)
    monkeypatch.setattr(mega_cuda, "is_in_tc_piecewise_cuda_graph", lambda: False)
    monkeypatch.setattr(mega_cuda, "_local_eplb_load_row", lambda _moe: None)
    monkeypatch.setattr(
        mega_cuda, "get_forward", lambda: SimpleNamespace(defer_moe_finalize=False)
    )
    monkeypatch.setattr(mega_cuda.torch.cuda, "current_stream", lambda: _DummyStream())
    monkeypatch.setattr(
        mega_cuda.torch.cuda, "stream", lambda _s: mega_cuda.nullcontext()
    )
    monkeypatch.setattr(
        mega_cuda, "_deep_gemm_num_sms", lambda _n: mega_cuda.nullcontext()
    )

    def _fake_routed(_moe, hidden, *_a, reserved_num_sms=0, **_kw):
        seen.append(reserved_num_sms)
        return _DummyTensor(hidden.shape[0])

    monkeypatch.setattr(mega_cuda, "_run_mega_routed", _fake_routed)

    moe = SimpleNamespace(
        moe_a2a_backend=MoeA2ABackend.MEGAMOE,
        mega_shared_l1_weights=None,
        num_fused_shared_experts=0,
        alt_stream=_DummyStream(),
        mega_moe_decode_reserved_sms=16,
        _forward_shared_experts=lambda x: x,
    )

    monkeypatch.setattr(mega_cuda, "get_is_capture_mode", lambda: False)
    mega_cuda.forward_mega_moe(
        moe, _DummyTensor(4), SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
    )
    mega_cuda.forward_mega_moe(
        moe, _DummyTensor(0), SimpleNamespace(forward_mode=ForwardMode.IDLE)
    )
    monkeypatch.setattr(mega_cuda, "get_is_capture_mode", lambda: True)
    mega_cuda.forward_mega_moe(
        moe, _DummyTensor(4), SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
    )

    assert seen == [0, 0, 16]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
