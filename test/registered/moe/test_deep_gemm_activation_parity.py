# SPDX-License-Identifier: Apache-2.0
"""Activation parity and 0-token safety for DeepGEMM FP8 and BF16 MoE runners."""

from types import SimpleNamespace as NS

import pytest
import torch
import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.moe.moe_runner import MoeRunner, MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner import deep_gemm as dg
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode
from sglang.srt.runtime_context import get_flags, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b", runner_config="1-gpu-large")
pytestmark = pytest.mark.skipif(
    not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM, reason="DeepGEMM JIT requires SM90+ CUDA"
)
E, TOP_K, H, INTER = 4, 2, 512, 512
OAI_SWIGLU = {"gemm1_alpha": 1.702, "gemm1_beta": 1.0, "gemm1_clamp_limit": 7.0}


@pytest.fixture(autouse=True)
def _single_rank_runtime(monkeypatch):
    p_kw = dict.fromkeys(("tp_size", "moe_ep_size", "moe_tp_size"), 1)
    p_kw |= dict.fromkeys(("tp_rank", "moe_ep_rank", "moe_tp_rank"), 0)
    det = NS(deterministic=NS(enable_deterministic_inference=False))
    moe_ov = get_flags().moe.override(
        a2a_backend=MoeA2ABackend.NONE, runner_backend=MoeRunnerBackend.DEEP_GEMM
    )
    with get_parallel().override(**p_kw, tp_group=NS(world_size=1)), moe_ov:
        monkeypatch.setattr(dg, "get_exec", lambda: det)
        monkeypatch.setattr(dg, "is_allocation_symmetric", lambda: False)
        monkeypatch.setattr(dg, "_masked_standard_layout_memory_budget_bytes", None)
        monkeypatch.setattr(dg, "_masked_standard_layout_budget_is_all_rank", False)
        yield


def _cfg(num_experts=E, **act_kw) -> MoeRunnerConfig:
    kw = dict(num_experts=num_experts, num_local_experts=E, hidden_size=H, top_k=TOP_K)
    kw |= dict(intermediate_size_per_partition=INTER, activation="silu", is_gated=True)
    return MoeRunnerConfig(**kw, inplace=False, **act_kw)


def _disp(x, tw, ti):
    return StandardDispatchOutput(x, None, StandardTopKOutput(tw, ti, None))


def _quant_block128_fp8(w_bf16: torch.Tensor):
    if deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
        wq, sc = fp8_utils.quant_weight_ue8m0(w_bf16, [128, 128])
        sc_t = fp8_utils.transform_scale_ue8m0(sc, mn=wq.shape[-2])
    else:
        e, n, k = w_bf16.shape
        wb = w_bf16.float().view(e, n // 128, 128, k // 128, 128)
        sc = (wb.abs().amax(dim=(2, 4), keepdim=True).clamp(min=1e-6) / 448.0).float()
        wq = (wb / sc).clamp(-448.0, 448.0).view(e, n, k).to(torch.float8_e4m3fn)
        sc = sc_t = sc.squeeze(-1).squeeze(2).contiguous()
    return wq, sc_t, wq.float() * sc.repeat_interleave(128, 1).repeat_interleave(128, 2)


def _ref_moe(x, w13, w2, tw, ti, **act_kw) -> torch.Tensor:
    alpha, beta = act_kw.get("gemm1_alpha"), act_kw.get("gemm1_beta", 1.0)
    clamp, swiglu = act_kw.get("gemm1_clamp_limit"), act_kw.get("swiglu_limit")
    lim = clamp if clamp is not None else swiglu
    out, x_f = torch.zeros_like(x, dtype=torch.float32), x.float()
    for t in range(x.shape[0]):
        for k_idx in range(ti.shape[1]):
            eid = int(ti[t, k_idx].item())
            if eid >= 0:
                g, u = F.linear(x_f[t : t + 1], w13[eid].float()).chunk(2, dim=-1)
                if alpha is not None:
                    if lim is not None:
                        g, u = g.clamp(max=lim), u.clamp(min=-lim, max=lim)
                    act = g * torch.sigmoid(alpha * g) * (u + beta)
                else:
                    u = u.clamp(-lim, lim) if lim is not None else u
                    ga = (
                        F.silu(g.clamp(max=swiglu)) if swiglu is not None else F.silu(g)
                    )
                    act = (ga.clamp(max=clamp) if clamp is not None else ga) * u
                out[t] += tw[t, k_idx].float() * F.linear(act, w2[eid].float())[0]
    return out.to(torch.bfloat16)


def _make_inputs(num_tokens: int, seed: int):
    torch.manual_seed(seed)
    bf16 = {"device": "cuda", "dtype": torch.bfloat16}
    x = torch.randn((num_tokens, H), **bf16)
    w13 = torch.randn((E, 2 * INTER, H), **bf16) * (15.0 / H**0.5)
    w2 = torch.randn((E, H, INTER), **bf16) * (0.05 / INTER**0.5)
    logits = torch.randn((num_tokens, E), device="cuda").softmax(-1)
    tw, ti = torch.topk(logits, TOP_K, -1)
    return x, w13, w2, (tw / tw.sum(-1, keepdim=True)).float(), ti.to(torch.int32)


def _check_parity(qinfo, x, w13_ref, w2_ref, tw, ti, act_kw, tol, fp8=False):
    rtol, atol = tol
    runner = MoeRunner(MoeRunnerBackend.DEEP_GEMM, _cfg(**act_kw))
    disp, layout = _disp(x, tw, ti), envs.SGLANG_DEEPGEMM_STANDARD_LAYOUT
    x_st = x.clone()
    cg_disp = _disp(x_st, tw, ti)
    with layout.override("masked"):
        out_m = runner.run(cg_disp, qinfo).hidden_states.clone()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with model_capture_mode(), torch.cuda.graph(graph):
            out_st = runner.run(cg_disp, qinfo).hidden_states
    with layout.override("compact"):
        out_c = runner.run(disp, qinfo).hidden_states
    x_new = torch.randn_like(x_st)
    x_st.copy_(x_new)
    graph.replay()
    torch.cuda.synchronize()
    ref = _ref_moe(x, w13_ref, w2_ref, tw, ti, **act_kw)
    ref_g = _ref_moe(x_new, w13_ref, w2_ref, tw, ti, **act_kw)
    pairs = [(out_m, ref), (out_c, ref), (out_st.clone(), ref_g)]
    if fp8:
        dg.set_masked_standard_layout_memory_budget(1)
        with layout.override("auto"):
            out_a = runner.run(disp, qinfo).hidden_states
        pairs.append((out_a, ref))
        for out in (out_c, out_a):
            torch.testing.assert_close(out, out_m, rtol=5e-2, atol=5e-2)
    else:
        torch.testing.assert_close(out_c, out_m, rtol=rtol, atol=atol)
    for out, tgt in pairs:
        if fp8:
            cos = F.cosine_similarity(out.float().flatten(), tgt.float().flatten(), 0)
            assert cos.item() > 0.995
        torch.testing.assert_close(out, tgt, rtol=rtol, atol=atol)


def test_fp8_oai_swiglu_masked_vs_compact_and_cuda_graph():
    x, w13_bf16, w2_bf16, tw, ti = _make_inputs(16, seed=101)
    w13_q, w13_s, w13_ref = _quant_block128_fp8(w13_bf16)
    w2_q, w2_s, w2_ref = _quant_block128_fp8(w2_bf16)
    qinfo = dg.DeepGemmMoeQuantInfo(w13_q, w2_q, True, w13_s, w2_s, [128, 128])
    _check_parity(qinfo, x, w13_ref, w2_ref, tw, ti, OAI_SWIGLU, (1e-1, 3e-1), fp8=True)


@pytest.mark.parametrize(
    "act_kw",
    [{"swiglu_limit": 10.0}, OAI_SWIGLU, {"gemm1_clamp_limit": 7.0}],
    ids=["swiglu_limit", "oai_swiglu", "post_silu_clamp"],
)
def test_bf16_activation_parity_masked_compact_and_cuda_graph(act_kw):
    x, w13, w2, tw, ti = _make_inputs(16, seed=202)
    qinfo = dg.DeepGemmMoeQuantInfo(w13, w2, use_fp8=False)
    _check_parity(qinfo, x, w13, w2, tw, ti, act_kw, (2e-2, 2e-2))


def test_bf16_compact_zero_token_rank_safety():
    x, w13, w2, tw, ti = _make_inputs(8, seed=303)
    qinfo = dg.DeepGemmMoeQuantInfo(w13, w2, use_fp8=False)
    cfg = _cfg(num_experts=2 * E, swiglu_limit=10.0)
    core, post = dg.DeepGemmRunnerCore(cfg), dg.post_permute_deep_gemm_to_standard
    ex = torch.empty((0, H), device="cuda", dtype=torch.bfloat16)
    ef = torch.empty((0, TOP_K), device="cuda")
    cases = (
        (_disp(ex, ef, ef.to(torch.int32)), {}, 0),
        (_disp(x, tw, ti), {"expert_start": E}, 8),
    )
    with envs.SGLANG_DEEPGEMM_STANDARD_LAYOUT.override("compact"):
        for disp, kw, n_tok in cases:
            st = {}
            inp = dg.pre_permute_standard_to_deep_gemm(disp, qinfo, cfg, st, **kw)
            assert not inp.use_masked_gemm
            out = post(core.run(inp, qinfo, st), qinfo, cfg, st).hidden_states
            assert out.shape == (n_tok, H) and out.dtype == torch.bfloat16
            assert (st["all_tokens"] if n_tok == 0 else torch.count_nonzero(out)) == 0
    m0 = torch.empty((0,), device="cuda", dtype=torch.int32)
    inp0 = dg.DeepGemmRunnerInput(ex, None, False, m_indices=m0)
    st0 = {
        "all_tokens": 0,
        "hidden_states_device": x.device,
        "hidden_states_shape": (0, H),
    }
    direct = core.run(inp0, qinfo, st0).hidden_states
    assert direct.shape == (0, H) and direct.dtype == torch.bfloat16
