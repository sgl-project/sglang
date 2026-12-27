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


def _is_sm90_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


def test_sparse_moe_reduces_shared_and_routed_outputs_together(monkeypatch):
    from unittest.mock import Mock

    config = SimpleNamespace(
        num_experts=8,
        moe_topk=2,
        hidden_size=32,
        intermediate_size=64,
        use_mixed_mlp_moe=1,
        num_shared_expert=1,
        hidden_act="silu",
    )
    # The routed kernel can overwrite its input. The shared MLP needs the original.
    shared = Mock(return_value=lambda x: x * 2)
    routed = Mock(return_value=Mock(side_effect=lambda x, _: x.add_(1)))
    reduce = Mock(side_effect=lambda partial: partial * 4)
    monkeypatch.setattr(hunyuan_image3, "get_tp_world_size", lambda: 4)
    monkeypatch.setattr(hunyuan_image3, "HunYuanMLP", shared)
    monkeypatch.setattr(hunyuan_image3, "FusedMoE", routed)
    monkeypatch.setattr(
        hunyuan_image3, "ReplicatedLinear", lambda *args, **kwargs: lambda x: (x, None)
    )
    monkeypatch.setattr(hunyuan_image3, "TopK", Mock())
    monkeypatch.setattr(hunyuan_image3, "tensor_model_parallel_all_reduce", reduce)
    block = hunyuan_image3.HunYuanSparseMoeBlock(config, layer_id=0)
    x = torch.arange(2 * 8 * 32, dtype=torch.float32).view(2, 8, 32)
    expected = (x * 2 + (x + 1)) * 4
    torch.testing.assert_close(block(x), expected)
    assert not shared.call_args.kwargs["reduce_results"]
    assert not routed.call_args.kwargs["reduce_results"]
    reduce.assert_called_once()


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


def _h200_configs():
    cfg_dir = (
        Path(hunyuan_image3.__file__).resolve().parents[4]
        / "srt/layers/moe/moe_runner/triton_utils/configs/triton_3_9_0"
    )
    up_path = cfg_dir / "E=64,N=768,device_name=NVIDIA_H200.json"
    dn_path = cfg_dir / "E=64,N=768,device_name=NVIDIA_H200_down.json"
    return json.loads(up_path.read_text()), json.loads(dn_path.read_text())


def test_h200_moe_triton_configs_schema():
    up_cfg, dn_cfg = _h200_configs()
    assert up_cfg.keys() == dn_cfg.keys()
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
        assert required <= up_cfg[m_key].keys()
        assert required <= dn_cfg[m_key].keys()
        assert up_cfg[m_key]["BLOCK_SIZE_M"] == dn_cfg[m_key]["BLOCK_SIZE_M"]
    assert up_cfg["4096"]["USE_TMA"] is True
    assert dn_cfg["4096"]["USE_TMA"] is True


@pytest.mark.skipif(not _is_sm90_cuda(), reason="requires Hopper SM90 CUDA")
@torch.inference_mode()
def test_h200_tma_moe_config_numerical_parity():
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

    def run(up, down, *, tma):
        routing = moe_align_block_size(ti, up["BLOCK_SIZE_M"], e)
        rows = routing[0].numel() if tma else m * topk
        intermediate = x.new_empty((rows, 2 * n))
        out = x.new_empty((m, topk, k))

        def project(inputs, weights, output, config, *, routed):
            invoke_fused_moe_kernel(
                inputs,
                weights,
                None,
                output,
                None,
                None,
                None,
                tw,
                ti,
                *routing,
                mul_routed_weight=routed,
                top_k=1 if routed else topk,
                config=config,
                compute_type=tl.bfloat16,
                use_fp8_w8a8=False,
                use_int8_w8a8=False,
                use_int8_w8a16=False,
                use_int4_w4a16=False,
                per_channel_quant=False,
                c_sorted=tma and not routed,
                a_use_tma=tma and routed,
                b_use_tma=tma,
            )

        project(x, w1, intermediate, up, routed=False)
        gate, value = intermediate.chunk(2, dim=-1)
        hidden = F.silu(gate.float()).to(x.dtype) * value
        project(hidden, w2, out, down, routed=True)
        return out.sum(dim=1)

    baseline = run(cfg_base, cfg_base, tma=False)
    # Exercise the tuned large-batch layout on a smaller allocation.
    up, down = (configs["4096"].copy() for configs in _h200_configs())
    up_tma = up.pop("USE_TMA")
    down_tma = down.pop("USE_TMA")
    assert up_tma and down_tma
    actual = run(up, down, tma=True)
    assert (baseline.float() - actual.float()).abs().max().item() < 1e-3
