# SPDX-License-Identifier: Apache-2.0
"""Unit tests for LongCat-Image Hopper SM90 bit-exact fusions and step precomputation."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

import sglang.multimodal_gen.runtime.models.dits.longcat_image as longcat_mod
from sglang.kernels.ops.diffusion import (
    can_use_longcat_gated_resnorm,
    longcat_gated_resnorm_raw,
    residual_gate_add,
    warmup_longcat_gated_resnorm,
)
from sglang.multimodal_gen.configs.models.dits.longcat_image import (
    LongCatImageDitConfig,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    maybe_init_distributed_environment_and_model_parallel,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.longcat_image import (
    LongCatImageTransformer2DModel,
    _longcat_gated_norm_modulate,
    _longcat_norm_modulate,
    _SingleTransformerBlock,
    _TransformerBlock,
)
from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
    ensure_distributed_env_defaults,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 9,
    reason="Requires SM90+ CUDA GPU",
)


def _ensure_single_gpu_dist():
    if not model_parallel_is_initialized():
        ensure_distributed_env_defaults()
        maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=1)


def _init_weights(module: nn.Module) -> None:
    for param in module.parameters():
        nn.init.normal_(param, std=0.02)


def _mock_server_args():
    return SimpleNamespace(
        sp_degree=1,
        enable_cfg_parallel=False,
        enable_breakable_cuda_graph=True,
        attention_backend=None,
        enable_attention_backend_autotune=False,
        attention_backend_config={},
        component_attention_backends={},
        component_attention_backend_roles={},
    )


@pytest.mark.parametrize("seq_len", [17, 512, 4096, 4608])
@pytest.mark.parametrize("write_residual", [True, False])
def test_longcat_gated_resnorm_bitexact(seq_len: int, write_residual: bool):
    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    dim = 3072
    eps = 1e-6

    warmup_longcat_gated_resnorm(dim)

    residual = torch.randn((1, seq_len, dim), device=device, dtype=dtype)
    update = torch.randn((1, seq_len, dim), device=device, dtype=dtype)
    gate = torch.randn((1, dim), device=device, dtype=dtype)
    scale = torch.randn((1, dim), device=device, dtype=dtype)
    shift = torch.randn((1, dim), device=device, dtype=dtype)

    assert can_use_longcat_gated_resnorm(residual, update, gate, scale, shift)

    out, res_out = longcat_gated_resnorm_raw(
        residual,
        update,
        gate,
        scale,
        shift,
        eps,
        write_residual=write_residual,
    )

    norm = nn.LayerNorm(dim, elementwise_affine=False, eps=eps).to(device)
    res_ref = residual_gate_add(residual, update, gate.unsqueeze(1))
    out_ref = _longcat_norm_modulate(norm, res_ref, scale, shift)

    assert torch.equal(out, out_ref)
    if write_residual:
        assert res_out is not None
        assert torch.equal(res_out, res_ref)
    else:
        assert res_out is None


def test_longcat_gated_norm_modulate_gate_and_cuda_graph():
    torch.manual_seed(1)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    dim = 3072
    norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6).to(device)

    warmup_longcat_gated_resnorm(dim)

    residual = torch.randn((1, 64, dim), device=device, dtype=dtype)
    update = torch.randn((1, 64, dim), device=device, dtype=dtype)
    gate = torch.randn((1, dim), device=device, dtype=dtype)
    scale = torch.randn((1, dim), device=device, dtype=dtype)
    shift = torch.randn((1, dim), device=device, dtype=dtype)

    out_w, res_w = _longcat_gated_norm_modulate(
        norm, residual, update, gate, scale, shift, write_residual=True
    )
    out_nw, res_nw = _longcat_gated_norm_modulate(
        norm, residual, update, gate, scale, shift, write_residual=False
    )
    assert torch.equal(out_w, out_nw)
    assert res_w is not None and res_nw is None

    s_res = residual.clone()
    s_upd = update.clone()
    s_gate = gate.clone()
    s_scale = scale.clone()
    s_shift = shift.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_out, g_res = _longcat_gated_norm_modulate(
            norm, s_res, s_upd, s_gate, s_scale, s_shift, write_residual=True
        )
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_out, out_w)
    assert torch.equal(g_res, res_w)


def test_longcat_gated_resnorm_rejects_unsupported_shapes():
    device = torch.device("cuda")
    r = torch.randn((1, 32, 2048), device=device, dtype=torch.bfloat16)
    u = torch.randn_like(r)
    g = torch.randn((1, 2048), device=device, dtype=torch.bfloat16)
    assert not can_use_longcat_gated_resnorm(r, u, g, g, g)

    r_fp16 = torch.randn((1, 32, 3072), device=device, dtype=torch.float16)
    u_fp16 = torch.randn_like(r_fp16)
    g_fp16 = torch.randn((1, 3072), device=device, dtype=torch.float16)
    assert not can_use_longcat_gated_resnorm(r_fp16, u_fp16, g_fp16, g_fp16, g_fp16)


def test_longcat_single_block_output_slice_start_bitexact():
    """Last single-stream block dead-text-token pruning must be bit-identical on image tokens."""
    _ensure_single_gpu_dist()
    torch.manual_seed(2)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    dim = 256
    heads = 4
    head_dim = 64
    txt_len = 16
    img_len = 32
    seq_len = txt_len + img_len

    block = _SingleTransformerBlock(
        dim=dim,
        num_attention_heads=heads,
        attention_head_dim=head_dim,
        mlp_ratio=4.0,
    ).to(device=device, dtype=dtype)
    _init_weights(block)
    block.eval()

    x = torch.randn((1, seq_len, dim), device=device, dtype=dtype)
    temb = torch.randn((1, dim), device=device, dtype=dtype)
    cos = torch.ones((seq_len, head_dim), device=device, dtype=torch.float32)
    sin = torch.zeros((seq_len, head_dim), device=device, dtype=torch.float32)

    with torch.no_grad(), set_forward_context(0, None):
        full_out = block(
            x,
            temb=temb,
            image_rotary_emb=(cos, sin),
            text_seq_len=txt_len,
        )
        sliced_res, sliced_upd, sliced_gate = block(
            x,
            temb=temb,
            image_rotary_emb=(cos, sin),
            text_seq_len=txt_len,
            defer_residual=True,
            output_slice_start=txt_len,
        )
        reconstructed = residual_gate_add(
            sliced_res, sliced_upd, sliced_gate.unsqueeze(1)
        )
    assert torch.equal(full_out[:, txt_len:], reconstructed)


def test_longcat_double_block_zerocopy_qkv_and_deferred_residual_bitexact():
    """Double-stream zero-copy QKV + deferred residual must match reference bit-for-bit."""
    _ensure_single_gpu_dist()
    torch.manual_seed(3)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    dim = 256
    heads = 4
    head_dim = 64
    txt_len = 16
    img_len = 32
    seq_len = txt_len + img_len

    block = _TransformerBlock(
        dim=dim,
        num_attention_heads=heads,
        attention_head_dim=head_dim,
    ).to(device=device, dtype=dtype)
    _init_weights(block)
    block.eval()

    hidden_states = torch.randn((1, img_len, dim), device=device, dtype=dtype)
    encoder_hidden_states = torch.randn((1, txt_len, dim), device=device, dtype=dtype)
    temb = torch.randn((1, dim), device=device, dtype=dtype)
    cos = torch.ones((seq_len, head_dim), device=device, dtype=torch.float32)
    sin = torch.zeros((seq_len, head_dim), device=device, dtype=torch.float32)

    with torch.no_grad(), set_forward_context(0, None):
        enc_ref, hid_ref = block(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            temb=temb,
            image_rotary_emb=(cos, sin),
        )
        _, _, enc_def, hid_def = block(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            temb=temb,
            image_rotary_emb=(cos, sin),
            defer_residual=True,
        )
        enc_out = residual_gate_add(enc_def[0], enc_def[1], enc_def[2].unsqueeze(1))
        hid_out = residual_gate_add(hid_def[0], hid_def[1], hid_def[2].unsqueeze(1))

    assert torch.equal(enc_out, enc_ref)
    assert torch.equal(hid_out, hid_ref)


def test_longcat_precomputed_step_modulations_bitexact():
    """Precomputed 1-row step_modulations + deferred cross-block residuals match eager forward."""
    _ensure_single_gpu_dist()
    torch.manual_seed(4)
    device = torch.device("cuda")
    dtype = torch.bfloat16

    cfg = LongCatImageDitConfig()
    cfg.arch_config.num_layers = 2
    cfg.arch_config.num_single_layers = 2
    cfg.arch_config.num_attention_heads = 4
    cfg.arch_config.attention_head_dim = 64
    cfg.arch_config.in_channels = 64
    cfg.arch_config.out_channels = 64
    cfg.arch_config.joint_attention_dim = 128
    cfg.arch_config.axes_dims_rope = (16, 24, 24)

    with patch.object(
        longcat_mod, "get_global_server_args", return_value=_mock_server_args()
    ):
        model = LongCatImageTransformer2DModel(cfg).to(device=device, dtype=dtype)
        _init_weights(model)
        model.eval()

        img_len = 16
        txt_len = 8
        hidden_states = torch.randn((1, img_len, 64), device=device, dtype=dtype)
        encoder_hidden_states = torch.randn(
            (1, txt_len, 128), device=device, dtype=dtype
        )
        timestep = torch.tensor([0.5], device=device, dtype=torch.float32)
        img_ids = torch.zeros((img_len, 3), device=device, dtype=torch.float32)
        img_ids[:, 1] = torch.arange(img_len, device=device, dtype=torch.float32)
        txt_ids = torch.zeros((txt_len, 3), device=device, dtype=torch.float32)

        call_kwargs = {
            "hidden_states": hidden_states,
            "encoder_hidden_states": encoder_hidden_states,
            "timestep": timestep,
            "img_ids": img_ids,
            "txt_ids": txt_ids,
        }

        with torch.no_grad(), set_forward_context(0, None):
            ref_out = model(**call_kwargs)
            pre_kwargs = model.prepare_step_kwargs(call_kwargs)
            assert "step_modulations" in pre_kwargs
            assert "precomputed_cos_sin_cache" in pre_kwargs
            opt_out = model(**pre_kwargs)

    assert torch.equal(opt_out, ref_out)
