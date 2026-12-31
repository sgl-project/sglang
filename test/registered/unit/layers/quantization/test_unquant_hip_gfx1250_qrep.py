"""Which DCP q-replicate BF16 GEMMs take AITER's gfx1250 Gluon kernels, on CPU.

No runner has a gfx1250 GPU, so the platform flags are patched on and AITER's two
entry points are replaced by torch stand-ins that record their calls. Checked:
``a16w16_linear`` / ``a16w16_bmm`` hand decode-sized bf16 batches to AITER with the
operands the kernels expect and keep torch for everything else (prefill rows,
piecewise CUDA graphs, other dtypes and strides, other platforms), and
``_prepare_replicated_q_proj`` stores the replicated absorb weights transposed on
gfx1250 only.
"""

import sys
import types
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from sglang.srt.layers.quantization import unquant_hip
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_executor import model_runner
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    enable_tc_piecewise_cuda_graph,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

H, K, N = 4, 16, 32
MAX_M = unquant_hip._GFX1250_GLUON_MAX_M


def _bf16(*shape: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed + sum(shape))
    return (torch.randn(*shape, generator=g) * 0.1).bfloat16()


def _set_platform(monkeypatch, *, use_aiter: bool, is_gfx1250: bool) -> None:
    monkeypatch.setattr(unquant_hip, "_use_aiter", use_aiter)
    monkeypatch.setattr(unquant_hip, "_is_gfx1250", is_gfx1250)


@pytest.fixture
def gluon(monkeypatch):
    """gfx1250 under AITER; returns the names of the AITER GEMMs called."""
    calls = []

    def gemm_a16w16(x, w, dtype=torch.bfloat16):
        calls.append("gemm_a16w16")
        return F.linear(x, w).to(dtype)

    def batched_gemm_bf16(XQ, WQ, dtype=torch.bfloat16, YQ=None):
        # AITER's contract: XQ [B, M, K], WQ [B, N, K], Y[i] = X[i] @ W[i]^T into YQ.
        calls.append("batched_gemm_bf16")
        y = torch.bmm(XQ, WQ.transpose(1, 2)).to(dtype)
        if YQ is None:
            return y
        YQ.copy_(y)
        return YQ

    for name, fn in (
        ("aiter.ops.triton.gemm_a16w16", gemm_a16w16),
        ("aiter.ops.triton.gemm.batched.batched_gemm_bf16", batched_gemm_bf16),
    ):
        module = types.ModuleType(name)
        setattr(module, fn.__name__, fn)
        monkeypatch.setitem(sys.modules, name, module)
    _set_platform(monkeypatch, use_aiter=True, is_gfx1250=True)
    return calls


def _bmm_operands(m: int, *, transposed_weight: bool = True):
    # Token-major activation viewed head-major, as the MLA absorbs pass it.
    x = _bf16(m, H, K).transpose(0, 1)
    if transposed_weight:
        # model_runner's gfx1250 storage: [H, N, K] row-major viewed as [H, K, N].
        weight = _bf16(H, N, K, seed=1).transpose(1, 2)
    else:
        weight = _bf16(H, K, N, seed=1)
    return x, weight


@pytest.mark.parametrize("m", [1, 8, MAX_M])
@pytest.mark.parametrize("transposed_weight", [True, False])
@pytest.mark.parametrize("out_mode", ["none", "token_major", "padded_slice"])
def test_bmm_decode_rows_take_gluon(gluon, m, transposed_weight, out_mode):
    x, weight = _bmm_operands(m, transposed_weight=transposed_weight)
    ref = torch.bmm(x, weight)

    if out_mode == "none":
        out = unquant_hip.a16w16_bmm(x, weight)
    else:
        # The out= views of _dcp_project_partials and _absorb_q.
        pad = 0 if out_mode == "token_major" else 8
        buf = torch.zeros(m, H, N + pad, dtype=torch.bfloat16)
        out = unquant_hip.a16w16_bmm(x, weight, out=buf.transpose(0, 1)[..., :N])
        assert torch.equal(buf[..., :N].transpose(0, 1), ref)
        assert not buf[..., N:].any()

    assert gluon == ["batched_gemm_bf16"]
    assert out.shape == (H, m, N)
    assert torch.equal(out, ref)


def test_bmm_prefill_rows_keep_torch(gluon):
    x, weight = _bmm_operands(MAX_M + 1)
    assert torch.equal(unquant_hip.a16w16_bmm(x, weight), torch.bmm(x, weight))
    assert gluon == []


def test_bmm_piecewise_cuda_graph_keeps_torch(gluon):
    x, weight = _bmm_operands(8)
    with enable_tc_piecewise_cuda_graph():
        out = unquant_hip.a16w16_bmm(x, weight)
    assert torch.equal(out, torch.bmm(x, weight))
    assert gluon == []
    # The scope is over: the same call takes AITER again.
    unquant_hip.a16w16_bmm(x, weight)
    assert gluon == ["batched_gemm_bf16"]


@pytest.mark.parametrize(
    "case", ["fp16", "x_strided", "weight_strided", "out_strided", "out_fp32"]
)
def test_bmm_unsupported_operands_keep_torch(gluon, case):
    x, weight = _bmm_operands(8)
    out = None
    if case == "fp16":
        x, weight = x.half(), weight.half()
    elif case == "x_strided":
        x = _bf16(8, H, 2 * K).transpose(0, 1)[..., ::2]
    elif case == "weight_strided":
        weight = _bf16(H, 2 * K, 2 * N, seed=1)[:, ::2, ::2]
    elif case == "out_strided":
        out = torch.zeros(H, 8, 2 * N, dtype=torch.bfloat16)[..., ::2]
    else:
        out = torch.zeros(H, 8, N, dtype=torch.float32)
    ref = torch.bmm(x, weight)

    if case == "out_fp32":
        # torch.bmm rejects the dtype itself; the call must reach it, not AITER.
        with pytest.raises(RuntimeError):
            unquant_hip.a16w16_bmm(x, weight, out=out)
    else:
        assert torch.equal(unquant_hip.a16w16_bmm(x, weight, out=out), ref)
    assert gluon == []


@pytest.mark.parametrize("m", [1, 8, MAX_M])
def test_linear_decode_rows_take_gluon(gluon, m):
    x, weight = _bf16(m, K), _bf16(N, K, seed=1)
    out = unquant_hip.a16w16_linear(x, weight)
    assert gluon == ["gemm_a16w16"]
    assert torch.equal(out, F.linear(x, weight))


@pytest.mark.parametrize("case", ["prefill_rows", "fp16", "weight_strided", "x_3d"])
def test_linear_other_calls_keep_torch(gluon, case):
    x, weight = _bf16(8, K), _bf16(N, K, seed=1)
    if case == "prefill_rows":
        x = _bf16(MAX_M + 1, K)
    elif case == "fp16":
        x, weight = x.half(), weight.half()
    elif case == "weight_strided":
        weight = _bf16(N, 2 * K, seed=1)[:, ::2]
    else:
        x = _bf16(2, 8, K)
    assert torch.equal(unquant_hip.a16w16_linear(x, weight), F.linear(x, weight))
    assert gluon == []


@pytest.mark.parametrize(
    "use_aiter,is_gfx1250", [(False, True), (True, False), (False, False)]
)
def test_other_platforms_keep_torch(gluon, monkeypatch, use_aiter, is_gfx1250):
    _set_platform(monkeypatch, use_aiter=use_aiter, is_gfx1250=is_gfx1250)
    assert not unquant_hip.a16w16_bmm_uses_gluon()
    x, weight = _bmm_operands(8)
    assert torch.equal(unquant_hip.a16w16_bmm(x, weight), torch.bmm(x, weight))
    q, q_b = _bf16(8, K), _bf16(N, K, seed=1)
    assert torch.equal(unquant_hip.a16w16_linear(q, q_b), F.linear(q, q_b))
    assert gluon == []


class _DcpGroup:
    """Two DCP ranks; all_gather returns this rank's shard then a marked peer shard."""

    world_size = 2
    rank_in_group = 0

    def all_gather(self, t: torch.Tensor, dim: int) -> torch.Tensor:
        return torch.cat([t, t + 1], dim=dim)


def _replicate(monkeypatch):
    """Run ModelRunner._prepare_replicated_q_proj on one stub MLA layer."""
    heads = H // 2
    q_b_proj = SimpleNamespace(
        quant_method=UnquantizedLinearMethod(),
        weight=SimpleNamespace(data=_bf16(heads * 6, K, seed=2)),
    )
    layer = SimpleNamespace(
        supports_dcp_replicated_q_proj=True,
        has_q_b_proj=True,
        q_b_proj=q_b_proj,
        w_kc=_bf16(heads, K, N, seed=3),
        w_vc=_bf16(heads, N, K, seed=4),
        w_scale=1.0,
        w_kc_qrep=None,
        w_vc_qrep=None,
        q_b_proj_qrep_weight=None,
    )
    group = _DcpGroup()
    parallel = SimpleNamespace(
        dcp_group=group, pp_group=SimpleNamespace(all_gather_object=lambda n: [n])
    )
    monkeypatch.setattr(model_runner, "get_parallel", lambda: parallel)
    runner = SimpleNamespace(
        model=SimpleNamespace(modules=lambda: [layer]), is_draft_worker=False
    )
    model_runner.ModelRunner._prepare_replicated_q_proj(runner)
    return layer, group


@pytest.mark.parametrize("on_gfx1250", [False, True])
def test_replicated_absorb_weight_layout(monkeypatch, on_gfx1250):
    _set_platform(monkeypatch, use_aiter=on_gfx1250, is_gfx1250=on_gfx1250)
    layer, group = _replicate(monkeypatch)

    for qrep, local in ((layer.w_kc_qrep, layer.w_kc), (layer.w_vc_qrep, layer.w_vc)):
        # The same logical [heads, K, N] weight on every platform ...
        assert torch.equal(qrep, group.all_gather(local, dim=0))
        # ... stored [heads, N, K] row-major on gfx1250 only.
        assert qrep.is_contiguous() == (not on_gfx1250)
        assert qrep.transpose(1, 2).is_contiguous() == on_gfx1250


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
