"""Unit tests for HunyuanImage-3.0 Hopper SM90 & general fast-path optimizations."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
from sglang.multimodal_gen.runtime.models.dits import hunyuan_image3
from sglang.multimodal_gen.runtime.models.dits.hunyuan_image3_utils import (
    HunYuanRotary2DEmbedder,
    can_fuse_qkv_rope2d_qk_rmsnorm,
    fused_qkv_rope2d_qk_rmsnorm,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.hunyuan_image3 import (
    ar_stage,
)


def _is_sm90_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


def test_auto_flash_segments_respects_quality_tier(monkeypatch):
    """auto_flash_segments enables FA3 segments for lossless/high but disables for exact."""
    captured = {}

    class _FakeAR(ar_stage.HunyuanImage3AR):
        def __init__(self, use_flash_segments: bool, auto_flash_segments: bool):
            self._use_flash_segments = use_flash_segments
            self._auto_flash_segments = auto_flash_segments

    def _check(use_flash: bool, auto_flash: bool, qualities: list[str]) -> bool:
        stage = _FakeAR(use_flash, auto_flash)
        reqs = [
            SimpleNamespace(sampling_params=SimpleNamespace(quality=q))
            for q in qualities
        ]
        return stage._use_flash_segments or (
            stage._auto_flash_segments
            and all(
                ar_stage.quality_allows(req.sampling_params.quality, "lossless")
                for req in reqs
            )
        )

    assert _check(False, True, ["lossless"]) is True
    assert _check(False, True, ["high"]) is True
    assert _check(False, True, ["exact"]) is False
    assert _check(False, True, ["lossless", "exact"]) is False
    assert _check(True, False, ["exact"]) is True
    assert _check(False, False, ["lossless"]) is False
    assert captured == {}


def test_sparse_moe_single_tp_allreduce_parity(monkeypatch):
    """Fusing shared_mlp + routed experts into one TP all-reduce produces identical
    results while issuing half as many collectives."""
    torch.manual_seed(7)
    x = torch.randn(16, 32)
    shared_partial = torch.randn(16, 32)
    routed_partial = torch.randn(16, 32)

    ar_calls = {"count": 0}

    def _fake_all_reduce(t: torch.Tensor) -> torch.Tensor:
        ar_calls["count"] += 1
        return t * 4.0

    monkeypatch.setattr(
        hunyuan_image3, "tensor_model_parallel_all_reduce", _fake_all_reduce
    )

    block = hunyuan_image3.HunYuanSparseMoeBlock.__new__(
        hunyuan_image3.HunYuanSparseMoeBlock
    )
    nn.Module.__init__(block)
    block._fuse_tp_allreduce = True
    block.shared_mlp = lambda h: shared_partial
    block.gate = lambda h: (h, None)
    block.topk = lambda h, logits: None
    block.experts = lambda h, topk_out: routed_partial

    out = block.forward(x)
    assert ar_calls["count"] == 1
    expected = (routed_partial + shared_partial) * 4.0
    assert torch.allclose(out, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_decoder_layer_deferred_residual_fused_rmsnorm_parity():
    """Chaining layers with defer_mlp_residual=True matches standalone layer calls
    and achieves equal or lower error against the FP32 oracle."""
    torch.manual_seed(11)
    hidden = 128

    class _DummyLayer(nn.Module):
        def __init__(self, scale: float):
            super().__init__()
            self.input_layernorm = RMSNorm(hidden, eps=1e-5).cuda().bfloat16()
            self.post_attention_layernorm = RMSNorm(hidden, eps=1e-5).cuda().bfloat16()
            self.input_layernorm.weight.data.normal_(1.0, 0.1)
            self.post_attention_layernorm.weight.data.normal_(1.0, 0.1)
            self._scale = scale
            self.self_attn = lambda **kw: (kw["hidden_states"] * self._scale, None)
            self.mlp = lambda h: h * (self._scale * 0.5)

        forward = hunyuan_image3.HunyuanImage3DecoderLayer.forward

    layers = [_DummyLayer(0.3), _DummyLayer(0.25), _DummyLayer(0.2)]
    x0 = torch.randn(32, hidden, device="cuda", dtype=torch.bfloat16)
    mask = torch.ones(1, 1, 32, 32, device="cuda", dtype=torch.bool)

    def _rms_fp32(t: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        return t * torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()

    # FP32 oracle
    h_oracle = x0.float()
    for layer in layers:
        res = h_oracle
        h_n = _rms_fp32(h_oracle, layer.input_layernorm.weight)
        h_oracle = res + h_n * layer._scale
        res = h_oracle
        h_n = _rms_fp32(h_oracle, layer.post_attention_layernorm.weight)
        h_oracle = res + h_n * (layer._scale * 0.5)

    # Standalone (defer_mlp_residual=False, as used by _Hi3CacheBlock)
    h_ref = x0.clone()
    for layer in layers:
        h_ref, res_ref, _ = layer(
            None, h_ref, None, None, None, None, mask, None, defer_mlp_residual=False
        )
        assert res_ref is None

    # Chained fused cross-layer residual+RMSNorm (as used by _run_layers)
    h_fused = x0.clone()
    residual = None
    for layer in layers:
        h_fused, residual, _ = layer(
            None,
            h_fused,
            None,
            residual,
            None,
            None,
            mask,
            None,
            defer_mlp_residual=True,
        )
    assert residual is not None
    h_fused = residual + h_fused

    rms_ref = (h_ref.float() - h_oracle).pow(2).mean().sqrt().item()
    rms_fused = (h_fused.float() - h_oracle).pow(2).mean().sqrt().item()
    assert rms_fused <= rms_ref * 1.05
    assert (h_fused.float() - h_ref.float()).abs().mean().item() < 1e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("bs,cos_ndim", [(1, 3), (2, 3), (2, 2), (2, 1)])
@pytest.mark.parametrize("use_qk_norm", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_fused_qkv_rope2d_qk_rmsnorm_oracle_parity(bs, cos_ndim, use_qk_norm, dtype):
    """Fused QKV-split + FP32 2D RoPE + optional QK RMSNorm matches eager and beats
    eager against the FP32 oracle across 2D/3D cos/sin, batch sizes, and dtypes."""
    torch.manual_seed(42)
    seq, h_q, h_kv, dim = 65, 8, 2, 128
    n_tokens = bs * seq
    qkv = torch.randn(n_tokens, (h_q + 2 * h_kv) * dim, device="cuda", dtype=dtype)
    hs = torch.empty(n_tokens, 256, device="cuda", dtype=dtype)
    if cos_ndim == 2:
        cos = torch.randn(seq, dim, device="cuda", dtype=torch.float32)
        sin = torch.randn(seq, dim, device="cuda", dtype=torch.float32)
    elif cos_ndim == 1:
        # 3D with batch=1 broadcast over bs>1
        cos = torch.randn(1, seq, dim, device="cuda", dtype=torch.float32)
        sin = torch.randn(1, seq, dim, device="cuda", dtype=torch.float32)
    else:
        cos = torch.randn(bs, seq, dim, device="cuda", dtype=torch.float32)
        sin = torch.randn(bs, seq, dim, device="cuda", dtype=torch.float32)

    assert can_fuse_qkv_rope2d_qk_rmsnorm(qkv, (cos, sin), dim)

    q_ln = RMSNorm(dim, eps=1e-5).cuda().to(dtype)
    k_ln = RMSNorm(dim, eps=1e-5).cuda().to(dtype)
    q_ln.weight.data.normal_(1.0, 0.1)
    k_ln.weight.data.normal_(1.0, 0.1)

    # FP32 oracle
    q0, k0, _ = qkv.float().split([h_q * dim, h_kv * dim, h_kv * dim], dim=-1)
    q0 = q0.reshape(bs, seq, h_q, dim)
    k0 = k0.reshape(bs, seq, h_kv, dim)
    c_ref = (cos.unsqueeze(0) if cos.ndim == 2 else cos).unsqueeze(2)
    s_ref = (sin.unsqueeze(0) if sin.ndim == 2 else sin).unsqueeze(2)

    def _rot(x):
        x1, x2 = x.chunk(2, dim=-1)
        return x * c_ref + torch.cat((-x2, x1), dim=-1) * s_ref

    def _rms(x, w):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w.float()

    q_oracle = _rot(q0)
    k_oracle = _rot(k0)
    if use_qk_norm:
        q_oracle = _rms(q_oracle, q_ln.weight)
        k_oracle = _rms(k_oracle, k_ln.weight)
    q_oracle = q_oracle.reshape(n_tokens, h_q, dim)
    k_oracle = k_oracle.reshape(n_tokens, h_kv, dim)

    # Fused Triton kernel
    q_f, k_f = fused_qkv_rope2d_qk_rmsnorm(
        qkv,
        cos,
        sin,
        h_q,
        h_kv,
        dim,
        q_norm_weight=q_ln.weight if use_qk_norm else None,
        k_norm_weight=k_ln.weight if use_qk_norm else None,
        eps=1e-5,
    )
    assert q_f.shape == (n_tokens, h_q, dim) and q_f.dtype == dtype
    assert k_f.shape == (n_tokens, h_kv, dim) and k_f.dtype == dtype

    rms_f_q = (q_f.float() - q_oracle).pow(2).mean().sqrt().item()
    rms_f_k = (k_f.float() - k_oracle).pow(2).mean().sqrt().item()

    # Compare against eager when shape matches HunYuanRotary2DEmbedder contract
    if cos.ndim == 3 and cos.shape[0] == bs and dtype == torch.bfloat16:
        rope = HunYuanRotary2DEmbedder(h_q, h_kv, dim)
        q_e, k_e, _ = qkv.split([h_q * dim, h_kv * dim, h_kv * dim], dim=-1)
        q_e, k_e = rope(q_e, k_e, hs, (cos, sin))
        if use_qk_norm:
            q_e = q_ln(q_e.view(-1, h_q, dim).contiguous())
            k_e = k_ln(k_e.view(-1, h_kv, dim).contiguous())
        else:
            q_e = q_e.view(-1, h_q, dim)
            k_e = k_e.view(-1, h_kv, dim)
        rms_e_q = (q_e.float() - q_oracle).pow(2).mean().sqrt().item()
        rms_e_k = (k_e.float() - k_oracle).pow(2).mean().sqrt().item()
        assert rms_f_q <= rms_e_q * 1.02
        assert rms_f_k <= rms_e_k * 1.02
        assert (q_f == q_e).float().mean().item() >= 0.999
        assert (k_f == k_e).float().mean().item() >= 0.999

    tol = 5e-3 if dtype == torch.bfloat16 else 1e-3
    assert rms_f_q < tol and rms_f_k < tol


def test_h200_moe_triton_configs_schema():
    """H200 Triton 3.9.0 E=64,N=768 up & down MoE configs must exist,
    contain valid keys, and share matching BLOCK_SIZE_M per M bucket."""
    cfg_dir = (
        Path(hunyuan_image3.__file__).resolve().parents[4]
        / "srt/layers/moe/moe_runner/triton_utils/configs/triton_3_9_0"
    )
    up_path = cfg_dir / "E=64,N=768,device_name=NVIDIA_H200.json"
    dn_path = cfg_dir / "E=64,N=768,device_name=NVIDIA_H200_down.json"
    assert up_path.is_file() and dn_path.is_file()

    up_cfg = json.loads(up_path.read_text())
    dn_cfg = json.loads(dn_path.read_text())
    assert set(up_cfg.keys()) == set(dn_cfg.keys())
    required = {
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_N",
        "BLOCK_SIZE_K",
        "GROUP_SIZE_M",
        "num_warps",
        "num_stages",
        "USE_TMA",
    }
    for m_key in up_cfg:
        assert required.issubset(up_cfg[m_key].keys())
        assert required.issubset(dn_cfg[m_key].keys())
        assert up_cfg[m_key]["BLOCK_SIZE_M"] == dn_cfg[m_key]["BLOCK_SIZE_M"]
    assert up_cfg["4096"]["USE_TMA"] is True
    assert dn_cfg["4096"]["USE_TMA"] is True


@pytest.mark.skipif(not _is_sm90_cuda(), reason="requires Hopper SM90 CUDA")
@torch.inference_mode()
def test_h200_tma_moe_config_numerical_parity():
    """Tuned SM90 TMA config (c_sorted + a_use_tma + b_use_tma) matches the
    non-TMA baseline config accurately on E=64, N=768, K=4096, topk=8."""
    import triton.language as tl

    from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
        invoke_fused_moe_kernel,
    )
    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
        moe_align_block_size,
    )

    torch.manual_seed(123)
    m, e, k, n, topk = 256, 64, 4096, 768, 8
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.1
    w1 = torch.randn(e, 2 * n, k, device="cuda", dtype=torch.bfloat16) * 0.02
    w2 = torch.randn(e, k, n, device="cuda", dtype=torch.bfloat16) * 0.02
    tw, ti = torch.topk(
        F.softmax(torch.randn(m, e, device="cuda"), dim=-1), topk, dim=-1
    )
    tw, ti = tw.to(torch.float32), ti.to(torch.int32)

    cfg_base = {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 32,
        "GROUP_SIZE_M": 8,
        "num_warps": 4,
        "num_stages": 2,
    }
    st_b, ei_b, ntp_b = moe_align_block_size(ti, 64, e)
    c1_b = torch.empty((m * topk, 2 * n), device="cuda", dtype=torch.bfloat16)
    invoke_fused_moe_kernel(
        x,
        w1,
        None,
        c1_b,
        None,
        None,
        None,
        tw,
        ti,
        st_b,
        ei_b,
        ntp_b,
        False,
        topk,
        cfg_base,
        tl.bfloat16,
        False,
        False,
        False,
        False,
        False,
    )
    c2i_b = F.silu(c1_b[:, :n].float()).to(torch.bfloat16) * c1_b[:, n:]
    c2_b = torch.empty((m, topk, k), device="cuda", dtype=torch.bfloat16)
    invoke_fused_moe_kernel(
        c2i_b,
        w2,
        None,
        c2_b,
        None,
        None,
        None,
        tw,
        ti,
        st_b,
        ei_b,
        ntp_b,
        True,
        1,
        cfg_base,
        tl.bfloat16,
        False,
        False,
        False,
        False,
        False,
    )
    out_base = c2_b.sum(dim=1)

    cfg_up = {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 256,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 1,
        "num_warps": 8,
        "num_stages": 4,
    }
    cfg_dn = {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 256,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8,
        "num_warps": 8,
        "num_stages": 4,
    }
    st_t, ei_t, ntp_t = moe_align_block_size(ti, 128, e)
    c1_t = torch.empty((st_t.numel(), 2 * n), device="cuda", dtype=torch.bfloat16)
    invoke_fused_moe_kernel(
        x,
        w1,
        None,
        c1_t,
        None,
        None,
        None,
        tw,
        ti,
        st_t,
        ei_t,
        ntp_t,
        False,
        topk,
        cfg_up,
        tl.bfloat16,
        False,
        False,
        False,
        False,
        False,
        c_sorted=True,
        b_use_tma=True,
    )
    c2i_t = F.silu(c1_t[:, :n].float()).to(torch.bfloat16) * c1_t[:, n:]
    c2_t = torch.empty((m, topk, k), device="cuda", dtype=torch.bfloat16)
    invoke_fused_moe_kernel(
        c2i_t,
        w2,
        None,
        c2_t,
        None,
        None,
        None,
        tw,
        ti,
        st_t,
        ei_t,
        ntp_t,
        True,
        1,
        cfg_dn,
        tl.bfloat16,
        False,
        False,
        False,
        False,
        False,
        a_use_tma=True,
        b_use_tma=True,
    )
    out_tma = c2_t.sum(dim=1)
    assert (out_base.float() - out_tma.float()).abs().max().item() < 1e-3
