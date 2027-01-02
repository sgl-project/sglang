# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU tests for Hy-Nomas DiT QKV/QK-RoPE and PixelUMM VAE residual+RMSNorm."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

try:
    import torch_npu
except ImportError:
    torch_npu = None

from sglang.kernels.ops.diffusion import (
    can_use_nomas_img_qk_norm_rope_npu,
    can_use_nomas_qkv_norm_rope_pack_npu,
    can_use_nomas_txt_qk_norm_npu,
    can_use_residual_add_rmsnorm_4096_npu,
    nomas_img_qk_norm_rope_npu,
    nomas_qkv_norm_rope_pack_npu,
    nomas_txt_qk_norm_npu,
    residual_add_rmsnorm_4096_npu,
)
from sglang.kernels.ops.diffusion.norm import rmsnorm_4096_npu_triton as rms4k_npu
from sglang.kernels.ops.diffusion.rope import (
    nomas_dit_qk_norm_rope_npu_triton as dit_npu,
)

_HAS_NPU = bool(
    torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()
)


def _eager_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).type_as(
        x
    ) * weight


def _eager_rotate(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    x_f = x.float()
    x_real, x_imag = x_f.reshape(*x.shape[:-1], -1, 2).unbind(-1)
    rot = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
    c4 = cos.view(1, x.shape[1], 1, x.shape[-1]).float()
    s4 = sin.view(1, x.shape[1], 1, x.shape[-1]).float()
    return (x_f * c4 + rot * s4).type_as(x)


def _make_nomas_rope(tokens: int, device: torch.device, dtype=torch.float32):
    ang = torch.randn(tokens, 64, device=device, dtype=torch.float32)
    cos = ang.cos().repeat_interleave(2, dim=1).to(dtype).contiguous()
    sin = ang.sin().repeat_interleave(2, dim=1).to(dtype).contiguous()
    return cos, sin


def test_nomas_npu_registry_and_non_npu_guards():
    from sglang.kernels.registry import registry
    from sglang.kernels.spec import CapabilityRequirement, KernelBackend

    for op_name in (
        "diffusion.nomas_qkv_norm_rope_pack_npu",
        "diffusion.nomas_img_qk_norm_rope_npu",
        "diffusion.nomas_txt_qk_norm_npu",
        "diffusion.residual_add_rmsnorm_4096_npu",
    ):
        impl = registry.get_backend(op_name, KernelBackend.TRITON)
        assert impl is not None, f"Missing registry entry {op_name}"
        assert impl.backend == KernelBackend.TRITON
        assert CapabilityRequirement.NPU in impl.capabilities

    q = torch.randn(1, 32, 4, 128, dtype=torch.bfloat16)
    w = torch.ones(128, dtype=torch.bfloat16)
    c = torch.ones(32, 128, dtype=torch.float32)
    assert not can_use_nomas_qkv_norm_rope_pack_npu(q, q, q, q, q, q, w, w, w, w, c, c)
    assert not can_use_nomas_img_qk_norm_rope_npu(q, q, w, w, c, c)
    assert not can_use_nomas_txt_qk_norm_npu(q, q, w, w)

    x4 = torch.randn(1, 16, 4096, dtype=torch.bfloat16)
    w4 = torch.ones(4096, dtype=torch.bfloat16)
    assert not can_use_residual_add_rmsnorm_4096_npu(x4, x4, w4)


def test_nomas_stage_context_propagation():
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        request_allows_lossless,
    )
    from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
        VaeFastPathGate,
        register_vae_fast_path_gate,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.nomas.stages import (
        NomasDecodingStage,
        NomasDenoisingStage,
    )

    observed = {}

    class _FakeSession:
        cache = SimpleNamespace(valid_length=0, capacity=0, segment_lengths=[])

        def generate_segment(self, *args, **kwargs):
            observed["dit_lossless"] = request_allows_lossless()
            return torch.zeros(1, 32, 2, 2, 2)

    class _FakeStage(NomasDenoisingStage):
        def use_declared_component(self, **kwargs):
            from contextlib import nullcontext

            return nullcontext(
                SimpleNamespace(
                    parallel=SimpleNamespace(head_shards=1),
                    quant_config=None,
                    attention_backend="sdpa",
                )
            )

        def _new_session(self, *args, **kwargs):
            return _FakeSession()

    stage = _FakeStage(transformer=None)
    batch = SimpleNamespace(
        session=None,
        latents=torch.zeros(1, 32, 2, 2, 2),
        extra={
            "nomas_segments": [SimpleNamespace(start=0, end=2)],
            "nomas_conditions": [
                SimpleNamespace(text_mask=torch.ones(1, 4, dtype=torch.bool))
            ],
        },
        norm_extrinsics=None,
        generator=None,
        sampling_params=SimpleNamespace(quality="lossless", enable_cache_dit=False),
        is_warmup=False,
    )
    server_args = SimpleNamespace(
        pipeline_config=SimpleNamespace(
            kv_cache_max_tokens=1024,
            kv_cache_max_memory_fraction=0.5,
            flow_shift=1.0,
            cache_noise_sigma=0.0,
        ),
        enable_breakable_cuda_graph=False,
    )
    stage.forward(batch, server_args)
    assert observed["dit_lossless"] is True

    # Verify NomasDecodingStage._decode_raw activates VaeFastPathGate for realtime decode.
    gate = VaeFastPathGate()

    class _FakeVae(torch.nn.Module):
        def timeline_offset(self, offset):
            from contextlib import nullcontext

            return nullcontext()

    fake_vae = _FakeVae()
    register_vae_fast_path_gate(fake_vae, gate)

    class _FakeDecodeStage(NomasDecodingStage):
        component_name = "vae"

        def __init__(self):
            self.vae = fake_vae

        def load_model(self):
            pass

        def use_declared_component(self, **kwargs):
            from contextlib import nullcontext

            return nullcontext(fake_vae)

        def decode_raw(self, latents, server_args, vae_dtype=None):
            observed["vae_gate_enabled"] = gate.enabled
            return latents

    dstage = _FakeDecodeStage()
    dbatch = SimpleNamespace(sampling_params=SimpleNamespace(quality="lossless"))
    dserver = SimpleNamespace(vae_precision="bf16")
    with patch(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.nomas.stages.resolve_decode_precision",
        return_value=torch.bfloat16,
    ):
        dstage._decode_raw(torch.zeros(1), 0, dbatch, dserver)
    assert observed["vae_gate_enabled"] is True
    assert gate.enabled is False


@pytest.mark.skipif(not _HAS_NPU, reason="Requires Ascend NPU")
@pytest.mark.parametrize(
    "batch,heads,v_tok,t_tok,dtype,strided",
    [
        (1, 1, 32, 16, torch.bfloat16, False),
        (1, 2, 64, 32, torch.bfloat16, False),
        (1, 4, 128, 64, torch.bfloat16, True),
        (1, 8, 256, 64, torch.float16, False),
        (1, 16, 512, 128, torch.bfloat16, True),
        (2, 16, 128, 32, torch.bfloat16, False),
    ],
)
@torch.inference_mode()
def test_nomas_dit_kernels_npu_parity(batch, heads, v_tok, t_tok, dtype, strided):
    torch.manual_seed(42 + heads + v_tok + batch)
    device = torch.device("npu")

    if strided:
        iqkv = torch.randn(batch, v_tok, 3 * heads * 128, device=device, dtype=dtype)
        tqkv = torch.randn(batch, t_tok, 3 * heads * 128, device=device, dtype=dtype)
        qi, ki, vi = [t.view(batch, v_tok, heads, 128) for t in iqkv.chunk(3, dim=-1)]
        qt, kt, vt = [t.view(batch, t_tok, heads, 128) for t in tqkv.chunk(3, dim=-1)]
    else:
        qi = torch.randn(batch, v_tok, heads, 128, device=device, dtype=dtype)
        ki = torch.randn(batch, v_tok, heads, 128, device=device, dtype=dtype)
        vi = torch.randn(batch, v_tok, heads, 128, device=device, dtype=dtype)
        qt = torch.randn(batch, t_tok, heads, 128, device=device, dtype=dtype)
        kt = torch.randn(batch, t_tok, heads, 128, device=device, dtype=dtype)
        vt = torch.randn(batch, t_tok, heads, 128, device=device, dtype=dtype)

    w_qi = torch.nn.Parameter(torch.randn(128, device=device, dtype=dtype))
    w_ki = torch.nn.Parameter(torch.randn(128, device=device, dtype=dtype))
    w_qt = torch.nn.Parameter(torch.randn(128, device=device, dtype=dtype))
    w_kt = torch.nn.Parameter(torch.randn(128, device=device, dtype=dtype))
    cos, sin = _make_nomas_rope(v_tok, device)

    qi_ref = _eager_rotate(_eager_rmsnorm(qi, w_qi, 1e-6), cos, sin)
    ki_ref = _eager_rotate(_eager_rmsnorm(ki, w_ki, 1e-6), cos, sin)
    qt_ref = _eager_rmsnorm(qt, w_qt, 1e-6)
    kt_ref = _eager_rmsnorm(kt, w_kt, 1e-6)
    q_ref = torch.cat((qi_ref, qt_ref), dim=1)
    k_ref = torch.cat((ki_ref, kt_ref), dim=1)
    v_ref = torch.cat((vi, vt), dim=1)

    assert can_use_nomas_qkv_norm_rope_pack_npu(
        qi, ki, vi, qt, kt, vt, w_qi, w_ki, w_qt, w_kt, cos, sin
    )
    q_out, k_out, v_out = nomas_qkv_norm_rope_pack_npu(
        qi, ki, vi, qt, kt, vt, w_qi, w_ki, w_qt, w_kt, cos, sin
    )
    assert torch.equal(v_out.cpu(), v_ref.cpu())
    atol = 3e-2 if dtype == torch.bfloat16 else 5e-3
    rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(q_out.cpu(), q_ref.cpu(), atol=atol, rtol=rtol)
    torch.testing.assert_close(k_out.cpu(), k_ref.cpu(), atol=atol, rtol=rtol)

    assert can_use_nomas_img_qk_norm_rope_npu(qi, ki, w_qi, w_ki, cos, sin)
    qi_out, ki_out = nomas_img_qk_norm_rope_npu(qi, ki, w_qi, w_ki, cos, sin)
    torch.testing.assert_close(qi_out.cpu(), qi_ref.cpu(), atol=atol, rtol=rtol)
    torch.testing.assert_close(ki_out.cpu(), ki_ref.cpu(), atol=atol, rtol=rtol)

    assert can_use_nomas_txt_qk_norm_npu(qt, kt, w_qt, w_kt)
    qt_out, kt_out = nomas_txt_qk_norm_npu(qt, kt, w_qt, w_kt)
    torch.testing.assert_close(qt_out.cpu(), qt_ref.cpu(), atol=atol, rtol=rtol)
    torch.testing.assert_close(kt_out.cpu(), kt_ref.cpu(), atol=atol, rtol=rtol)


@pytest.mark.skipif(not _HAS_NPU, reason="Requires Ascend NPU")
@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((1, 16, 4096), torch.bfloat16),
        ((2, 128, 4096), torch.bfloat16),
        ((1, 256, 4096), torch.float16),
        ((64, 4096), torch.bfloat16),
    ],
)
@torch.inference_mode()
def test_residual_add_rmsnorm_4096_npu_parity(shape, dtype):
    torch.manual_seed(101 + shape[-2])
    device = torch.device("npu")
    x = torch.randn(*shape, device=device, dtype=dtype)
    delta = torch.randn(*shape, device=device, dtype=dtype)
    weight = torch.nn.Parameter(torch.randn(4096, device=device, dtype=dtype))

    res_ref = x + delta
    norm_ref = _eager_rmsnorm(res_ref, weight, 1e-6)

    assert can_use_residual_add_rmsnorm_4096_npu(x, delta, weight, 1e-6)
    res_out, norm_out = residual_add_rmsnorm_4096_npu(x, delta, weight, 1e-6)

    assert torch.equal(res_out.cpu(), res_ref.cpu())
    atol = 3e-2 if dtype == torch.bfloat16 else 5e-3
    rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(norm_out.cpu(), norm_ref.cpu(), atol=atol, rtol=rtol)


@pytest.mark.skipif(not _HAS_NPU, reason="Requires Ascend NPU")
def test_nomas_npu_guards_hooks_and_capture_isolation():
    device = torch.device("npu")
    q = torch.randn(1, 32, 8, 128, device=device, dtype=torch.bfloat16)
    w = torch.randn(128, device=device, dtype=torch.bfloat16)
    cos, sin = _make_nomas_rope(32, device)
    x4 = torch.randn(1, 32, 4096, device=device, dtype=torch.bfloat16)
    w4 = torch.randn(4096, device=device, dtype=torch.bfloat16)

    # Reject lazy-negative view
    assert not can_use_nomas_qkv_norm_rope_pack_npu(
        torch._neg_view(q), q, q, q, q, q, w, w, w, w, cos, sin
    )
    assert not can_use_nomas_img_qk_norm_rope_npu(torch._neg_view(q), q, w, w, cos, sin)
    assert not can_use_nomas_txt_qk_norm_npu(q, torch._neg_view(q), w, w)
    assert not can_use_residual_add_rmsnorm_4096_npu(torch._neg_view(x4), x4, w4)

    # Reject autograd when grad is enabled
    q_g = q.clone().requires_grad_(True)
    x4_g = x4.clone().requires_grad_(True)
    with torch.enable_grad():
        assert not can_use_nomas_img_qk_norm_rope_npu(q_g, q, w, w, cos, sin)
        assert not can_use_residual_add_rmsnorm_4096_npu(x4_g, x4, w4)

    # Reject FRACTAL_NZ (format 29)
    with patch.object(torch_npu, "get_npu_format", return_value=29):
        assert not can_use_nomas_qkv_norm_rope_pack_npu(
            q, q, q, q, q, q, w, w, w, w, cos, sin
        )
        assert not can_use_residual_add_rmsnorm_4096_npu(x4, x4, w4)

    # Cross-device ACLGraph capture isolation (safe on 1-NPU hosts)
    dit_npu._WARMED_SPECS.clear()
    rms4k_npu._WARMED_SPECS.clear()
    with torch.inference_mode():
        nomas_qkv_norm_rope_pack_npu(q, q, q, q, q, q, w, w, w, w, cos, sin)
        residual_add_rmsnorm_4096_npu(x4, x4, w4)
        dit_key = next(iter(dit_npu._WARMED_SPECS))
        vae_key = next(iter(rms4k_npu._WARMED_SPECS))
        with patch.object(torch.npu, "is_current_stream_capturing", return_value=True):
            assert can_use_nomas_qkv_norm_rope_pack_npu(
                q, q, q, q, q, q, w, w, w, w, cos, sin
            )
            assert can_use_residual_add_rmsnorm_4096_npu(x4, x4, w4)
            dit_npu._WARMED_SPECS.clear()
            dit_npu._WARMED_SPECS.add((dit_key[0], dit_key[1] + 1, *dit_key[2:]))
            rms4k_npu._WARMED_SPECS.clear()
            rms4k_npu._WARMED_SPECS.add((vae_key[0] + 1, *vae_key[1:]))
            assert not can_use_nomas_qkv_norm_rope_pack_npu(
                q, q, q, q, q, q, w, w, w, w, cos, sin
            )
            assert not can_use_residual_add_rmsnorm_4096_npu(x4, x4, w4)


@pytest.mark.skipif(not _HAS_NPU, reason="Requires Ascend NPU")
@torch.inference_mode()
def test_nomas_vae_residual_add_norm_gate_and_deterministic_env():
    from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
        VaeFastPathGate,
    )
    from sglang.multimodal_gen.runtime.models.vaes.nomas import (
        RMSNorm,
        _nomas_vae_npu_lossless_enabled,
        _residual_add_norm,
    )

    device = torch.device("npu")
    gate = VaeFastPathGate()
    assert not _nomas_vae_npu_lossless_enabled(gate)
    gate.enabled = True
    assert _nomas_vae_npu_lossless_enabled(gate)
    with patch.dict(os.environ, {"SGLANG_ENABLE_DETERMINISTIC_INFERENCE": "1"}):
        assert not _nomas_vae_npu_lossless_enabled(gate)

    norm = RMSNorm(4096, 1e-6).to(device=device, dtype=torch.bfloat16)
    norm.weight.data.normal_(1.0, 0.1)
    x = torch.randn(1, 32, 4096, device=device, dtype=torch.bfloat16)
    d = torch.randn(1, 32, 4096, device=device, dtype=torch.bfloat16)

    called = {"n": 0}
    orig = residual_add_rmsnorm_4096_npu

    def _spy(*args, **kwargs):
        called["n"] += 1
        return orig(*args, **kwargs)

    with patch(
        "sglang.multimodal_gen.runtime.models.vaes.nomas.residual_add_rmsnorm_4096_npu",
        side_effect=_spy,
    ):
        res_exact, norm_exact = _residual_add_norm(x, d, norm, allow_npu_lossless=False)
        assert called["n"] == 0
        res_fast, norm_fast = _residual_add_norm(x, d, norm, allow_npu_lossless=True)
        assert called["n"] == 1
        assert torch.equal(res_fast.cpu(), res_exact.cpu())
        torch.testing.assert_close(
            norm_fast.cpu(), norm_exact.cpu(), atol=3e-2, rtol=2e-2
        )

        # Global forward hook must bypass fused NPU path.
        handle = torch.nn.modules.module.register_module_forward_hook(lambda *a: None)
        try:
            _residual_add_norm(x, d, norm, allow_npu_lossless=True)
            assert called["n"] == 1
        finally:
            handle.remove()


@pytest.mark.skipif(not _HAS_NPU, reason="Requires Ascend NPU")
@torch.inference_mode()
def test_nomas_dit_double_stream_block_npu_dispatch():
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )
    from sglang.multimodal_gen.runtime.models.dits import nomas as nomas_dit
    from sglang.multimodal_gen.runtime.models.dits.nomas import (
        NomasDoubleStreamBlock,
        _nomas_npu_lossless_fusions_enabled,
    )
    from sglang.multimodal_gen.runtime.models.dits.nomas_layers import (
        ParallelInfo,
        RMSNorm,
    )

    device = torch.device("npu")
    dtype = torch.bfloat16
    heads, v_tok, t_tok = 4, 32, 16
    dim = heads * 128

    def _lin(out_val):
        return lambda _x: (out_val,)

    qi = torch.randn(1, v_tok, dim, device=device, dtype=dtype)
    ki = torch.randn(1, v_tok, dim, device=device, dtype=dtype)
    vi = torch.randn(1, v_tok, dim, device=device, dtype=dtype)
    qt = torch.randn(1, t_tok, dim, device=device, dtype=dtype)
    kt = torch.randn(1, t_tok, dim, device=device, dtype=dtype)
    vt = torch.randn(1, t_tok, dim, device=device, dtype=dtype)
    rope = _make_nomas_rope(v_tok, device)

    captured_qkv = []

    def _attn(q, k, v, layer_cache, valid_length):
        captured_qkv.append((q.clone(), k.clone(), v.clone()))
        return v

    def _make_block(sp_size: int):
        zeros_mod = tuple(
            torch.zeros(1, dim, device=device, dtype=dtype) for _ in range(6)
        )
        block = SimpleNamespace(
            info=ParallelInfo(tp_size=1, sp_size=sp_size, sp_rank=0),
            heads=heads,
            attn_heads=heads // sp_size,
            img_mod=None,
            txt_mod=None,
            _compute_mod=lambda *a, **kw: zeros_mod,
            img_norm1=torch.nn.LayerNorm(dim, elementwise_affine=False).to(
                device=device, dtype=dtype
            ),
            txt_norm1=torch.nn.LayerNorm(dim, elementwise_affine=False).to(
                device=device, dtype=dtype
            ),
            img_norm2=torch.nn.LayerNorm(dim, elementwise_affine=False).to(
                device=device, dtype=dtype
            ),
            txt_norm2=torch.nn.LayerNorm(dim, elementwise_affine=False).to(
                device=device, dtype=dtype
            ),
            img_attn_q=_lin(qi),
            img_attn_k=_lin(ki),
            img_attn_v=_lin(vi),
            txt_attn_q=_lin(qt),
            txt_attn_k=_lin(kt),
            txt_attn_v=_lin(vt),
            img_attn_q_norm=RMSNorm(128).to(device=device, dtype=dtype),
            img_attn_k_norm=RMSNorm(128).to(device=device, dtype=dtype),
            txt_attn_q_norm=RMSNorm(128).to(device=device, dtype=dtype),
            txt_attn_k_norm=RMSNorm(128).to(device=device, dtype=dtype),
            img_attn_proj=lambda x: (x,),
            txt_attn_proj=lambda x: (x,),
            img_mlp=lambda x: x,
            txt_mlp=lambda x: x,
        )
        block._prepare_qkv_reference = lambda *a, _b=block: (
            NomasDoubleStreamBlock._prepare_qkv_reference(_b, *a)
        )
        return block

    blk = _make_block(sp_size=1)
    img = torch.randn(1, v_tok, dim, device=device, dtype=dtype)
    txt = torch.randn(1, t_tok, dim, device=device, dtype=dtype)
    vec = torch.zeros(1, dim, device=device, dtype=dtype)
    exact_batch = SimpleNamespace(sampling_params=SimpleNamespace(quality="exact"))
    lossless_batch = SimpleNamespace(
        sampling_params=SimpleNamespace(quality="lossless")
    )

    hits = {"pack": 0, "img": 0, "txt": 0}
    orig_pack = nomas_dit.nomas_qkv_norm_rope_pack_npu
    orig_img = nomas_dit.nomas_img_qk_norm_rope_npu
    orig_txt = nomas_dit.nomas_txt_qk_norm_npu

    def _spy_pack(*a, **kw):
        hits["pack"] += 1
        return orig_pack(*a, **kw)

    def _spy_img(*a, **kw):
        hits["img"] += 1
        return orig_img(*a, **kw)

    def _spy_txt(*a, **kw):
        hits["txt"] += 1
        return orig_txt(*a, **kw)

    with (
        patch.object(nomas_dit, "nomas_qkv_norm_rope_pack_npu", side_effect=_spy_pack),
        patch.object(nomas_dit, "nomas_img_qk_norm_rope_npu", side_effect=_spy_img),
        patch.object(nomas_dit, "nomas_txt_qk_norm_npu", side_effect=_spy_txt),
    ):
        # Default (exact) must NOT hit NPU lossless kernel
        with set_forward_context(0, None, forward_batch=exact_batch):
            assert not _nomas_npu_lossless_fusions_enabled()
            NomasDoubleStreamBlock.forward(
                blk, img, txt, vec, rope, None, 0, _attn, False
            )
            assert hits["pack"] == 0

        # Deterministic env must NOT hit NPU lossless kernel even under quality="lossless"
        with (
            patch.dict(os.environ, {"SGLANG_ENABLE_DETERMINISTIC_INFERENCE": "1"}),
            set_forward_context(0, None, forward_batch=lossless_batch),
        ):
            assert not _nomas_npu_lossless_fusions_enabled()
            NomasDoubleStreamBlock.forward(
                blk, img, txt, vec, rope, None, 0, _attn, False
            )
            assert hits["pack"] == 0

        # Lossless must hit fused NPU pack kernel and match reference
        with set_forward_context(0, None, forward_batch=lossless_batch):
            assert _nomas_npu_lossless_fusions_enabled()
            NomasDoubleStreamBlock.forward(
                blk, img, txt, vec, rope, None, 0, _attn, False
            )
            assert hits["pack"] == 1

        # Verify sp_size > 1 path hits img + txt NPU kernels when lossless is enabled
        blk_sp = _make_block(sp_size=2)
        with (
            patch.object(
                nomas_dit,
                "ulysses_input_qkv",
                side_effect=lambda q, k, v, _i: (
                    q[:, :, :2],
                    k[:, :, :2],
                    v[:, :, :2],
                ),
            ),
            patch.object(
                nomas_dit,
                "ulysses_all_to_all",
                side_effect=lambda x, *a: torch.cat([x, x], dim=2),
            ),
            patch.object(
                nomas_dit,
                "sp_all_gather",
                side_effect=lambda x, *a: torch.cat([x, x], dim=2),
            ),
            set_forward_context(0, None, forward_batch=lossless_batch),
        ):
            NomasDoubleStreamBlock.forward(
                blk_sp, img, txt, vec, rope, None, 0, _attn, False
            )
            assert hits["img"] == 1
            assert hits["txt"] == 1

    q_ref, k_ref, v_ref = captured_qkv[0]
    q_npu, k_npu, v_npu = captured_qkv[2]
    assert torch.equal(v_npu.cpu(), v_ref.cpu())
    torch.testing.assert_close(q_npu.cpu(), q_ref.cpu(), atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(k_npu.cpu(), k_ref.cpu(), atol=3e-2, rtol=2e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
