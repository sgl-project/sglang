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
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=3, stage="base-b", runner_config="1-gpu-small-amd")

LARGE = 16384
DECODE = 512
EXPERTS = 384
TOPK = 6
HIDDEN = 8
NUM_LAYERS = 43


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
        source_shapes=[],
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
    # The DP counts a test publishes hold one entry per DP rank of the group.
    monkeypatch.setattr(
        mega, "dp_gather_width", lambda: len(state.global_tokens or [0])
    )
    monkeypatch.setattr(mega, "is_dsa_enable_prefill_cp", lambda: False)
    # The ROCm split-K router reads a real MoEGate; the gate here is a stand-in.
    monkeypatch.setattr(
        mega,
        "forward_gate",
        lambda moe, hidden_states, allocator, *, fused_gate: (
            moe.gate(hidden_states),
            None,
        ),
    )

    class FakeMegaMoEV2:
        """The surface of aiter's MegaMoEV2 that mega_moe_flydsl drives."""

        small_m_mtpr = 512

        def __init__(self, **kwargs):
            assert not torch.cuda.is_current_stream_capturing()
            self.rank = kwargs["rank"]
            self.capacity = kwargs["max_tok_per_rank"]
            self.state_slots = kwargs.get("large_m_state_slots", 1)
            self.large_m_available = (
                bool(kwargs.get("routed")) and self.capacity > self.small_m_mtpr
            )
            state.events.append(("build", self.rank, self.capacity))
            state.instances[self.rank, self.capacity] = self

        def preload_aot_bundles(self):
            pass

        def select_layer_state(self, slot):
            assert 0 <= slot < self.state_slots

        def forward(self, x, weights, ids, *, slice_output=True, max_tokens=None):
            # aiter raises on a bound its own rows or its capacity do not fit.
            assert max_tokens is None or x.shape[0] <= max_tokens <= self.capacity
            state.events.append(("forward", self.rank, self.capacity))
            state.source_shapes.append((x.shape, weights.shape, ids.shape))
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
                num_hidden_layers=NUM_LAYERS,
            ),
            num_fused_shared_experts=0,
            experts=state.layer if layer is None else layer,
            gate=Mock(
                side_effect=lambda h: torch.zeros(h.shape[0], EXPERTS),
                e_score_correction_bias_vl=None,
            ),
            topk=topk,
            is_hash=False,
            # The last layer: its large-input slot exists only if the build sized them.
            layer_id=NUM_LAYERS - 1,
            is_nextn=False,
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


@pytest.mark.parametrize("rank_sync", ["0", "1"])
def test_idle_rank_enters_with_zero_source_rows(runtime, monkeypatch, rank_sync):
    # A fabricated row would be counted only by this rank, while DP
    # collectives outside the MoE size their buffers from the synced counts.
    monkeypatch.setenv("SGLANG_AITER_MEGA_RANK_SYNC", rank_sync)
    runtime.run(0, [4096, 0], rank=1, mode=ForwardMode.IDLE, extend=True)

    assert _forwarded(runtime) == [LARGE]
    assert runtime.source_shapes == [
        ((0, HIDDEN), (0, TOPK), (0, TOPK)),
    ]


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


def test_uniform_dp_decode_graph_sync():
    from sglang.srt.layers.dp_attention import (
        dp_ranks_can_run_decode_graph,
        require_uniform_dp_decode_graph,
    )

    def eligible(counts, *, padded, backend="megamoe"):
        return dp_ranks_can_run_decode_graph(
            require_mlp_sync=True,
            require_mlp_tp_gather=False,
            require_uniform_dp_decode_graph=require_uniform_dp_decode_graph(
                moe_a2a_backend=backend
            ),
            max_bs=8,
            capture_bs=[1, 2, 4, 8],
            disable_padding=not padded,
            dp_num_tokens_cpu=counts,
        )

    assert eligible([0, 8], padded=True) and not eligible([4, 12], padded=True)
    assert eligible([2, 4], padded=False) and not eligible([0, 4], padded=False)
    assert eligible([4, 12], padded=True, backend="deepep")


def test_draft_auto_fallback_and_unbuilt_ep_fail_fast(tmp_path, monkeypatch):
    import json

    import sglang.srt.layers.moe.mega_moe as mega_cuda
    from sglang.srt.layers.moe.utils import MoeA2ABackend

    def _view(qcfg=None, **kw):
        hf = SimpleNamespace(
            model_type="glm_loop",
            num_hidden_layers=106,
            loop_prelude_layers=20,
            loop_layers=28,
            loop_cycles=2,
            loop_coda_layers=30,
            quantization_config=qcfg,
        )
        v = SimpleNamespace(
            model_path="/tmp/m",
            moe_a2a_backend="megamoe",
            ep_size=8,
            _model_config=SimpleNamespace(hf_config=hf, hf_quant_config={}),
            speculative_algorithm="EAGLE",
            speculative_moe_a2a_backend=None,
            quantization="modelopt_mixed",
        )
        v.__dict__.update(kw)
        return v

    none_override = {"speculative_moe_a2a_backend": "none"}
    ql = {"model.language_model.layers.10.mlp.experts.0": {}}
    qf = tmp_path / "hf_quant_config.json"
    qf.write_text(
        json.dumps(
            {"quantization": {"quant_algo": "MIXED_PRECISION", "quantized_layers": ql}}
        )
    )
    iq = {"quant_method": "modelopt_mixed", "ignore": ["lm_head"]}
    assert (
        hook.resolve_mega_moe_speculative_draft(_view(iq, model_path=str(tmp_path)))
        == none_override
    )

    monkeypatch.setenv("SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE", "1")
    v = _view(
        {"quant_method": "modelopt_fp4", "ignore": ["model.layers.78.*"]},
        quantization="modelopt_fp4",
    )
    v.speculative_moe_runner_backend = "flashinfer_trtllm"
    assert hook.resolve_mega_moe_speculative_draft(v) == none_override
    v.speculative_moe_runner_backend = "deep_gemm"
    assert hook.resolve_mega_moe_speculative_draft(v) == {}

    for excl_cfg in (
        {"quant_method": "fp8", "ignore": ["model.layers.106.*"]},
        {"quant_method": "quark", "exclude": ["model.layers.106.mlp.experts"]},
    ):
        assert (
            hook.resolve_mega_moe_speculative_draft(
                _view(excl_cfg, quantization=excl_cfg["quant_method"])
            )
            == none_override
        )

    exp_stub = SimpleNamespace(
        _mega_moe_weights_built=False, moe_ep_size=8, moe_ep_rank=3
    )
    moe_stub = SimpleNamespace(
        layer_id=78,
        moe_a2a_backend=MoeA2ABackend.MEGAMOE,
        moe_ep_size=8,
        experts=exp_stub,
    )
    with pytest.raises(RuntimeError, match="ep_rank=3.*ep_size=8"):
        mega_cuda.should_use_mega_moe(moe_stub, torch.empty((2, 4)))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
