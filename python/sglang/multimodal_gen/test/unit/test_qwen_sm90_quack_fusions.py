# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Qwen-Image Hopper SM90 QuACK WGMMA and cross-block fusions."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion.sites.qwen_sm90_quack_site import (
    QWEN_SM90_QUACK_FUSIONS,
    _is_sm90_cuda,
    _load_quack_sm90,
    can_use_qwen_sm90_quack_linear_gelu,
    qwen_sm90_quack_linear_gelu,
)

requires_sm90_quack = pytest.mark.skipif(
    not (_is_sm90_cuda() and _load_quack_sm90() is not None),
    reason="Requires Hopper SM90 CUDA GPU with quack-kernels installed",
)


@requires_sm90_quack
@pytest.mark.parametrize("seq_len", [4096, 6889])
def test_qwen_sm90_quack_linear_gelu_matches_fp32_oracle(seq_len: int) -> None:
    torch.manual_seed(0)
    x = torch.randn(1, seq_len, 3072, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(12288, 3072, device="cuda", dtype=torch.bfloat16) * 0.02
    b = torch.randn(12288, device="cuda", dtype=torch.bfloat16) * 0.02

    ref_fp32 = F.gelu(F.linear(x.float(), w.float(), b.float()), approximate="tanh")
    cublas_out = torch._addmm_activation(
        b, x.reshape(seq_len, 3072), w.t(), use_gelu=True
    ).view(1, seq_len, 12288)
    quack_out = qwen_sm90_quack_linear_gelu(x, w, b)

    assert quack_out.shape == (1, seq_len, 12288)
    assert quack_out.dtype == torch.bfloat16

    quack_err = (quack_out.float() - ref_fp32).abs()
    cublas_err = (cublas_out.float() - ref_fp32).abs()
    assert quack_err.max().item() <= max(cublas_err.max().item() * 1.5, 0.02)
    assert quack_err.mean().item() <= max(cublas_err.mean().item() * 1.5, 2e-3)


@requires_sm90_quack
def test_qwen_sm90_quack_cuda_graph_capture_and_replay() -> None:
    torch.manual_seed(2)
    x_up = torch.randn(1, 4096, 3072, device="cuda", dtype=torch.bfloat16) * 0.5
    w_up = torch.randn(12288, 3072, device="cuda", dtype=torch.bfloat16) * 0.02
    b_up = torch.randn(12288, device="cuda", dtype=torch.bfloat16) * 0.02
    eager_out = qwen_sm90_quack_linear_gelu(x_up, w_up, b_up)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = qwen_sm90_quack_linear_gelu(x_up, w_up, b_up)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager_out)


@requires_sm90_quack
def test_qwen_sm90_quack_shape_and_dtype_guards() -> None:
    lin_up = torch.nn.Linear(
        3072, 12288, bias=True, device="cuda", dtype=torch.bfloat16
    )

    assert can_use_qwen_sm90_quack_linear_gelu(
        lin_up, torch.empty(1, 4096, 3072, device="cuda", dtype=torch.bfloat16)
    )
    assert can_use_qwen_sm90_quack_linear_gelu(
        lin_up, torch.empty(1, 6889, 3072, device="cuda", dtype=torch.bfloat16)
    )
    # Small text stream must fall back.
    assert not can_use_qwen_sm90_quack_linear_gelu(
        lin_up, torch.empty(1, 64, 3072, device="cuda", dtype=torch.bfloat16)
    )
    assert not can_use_qwen_sm90_quack_linear_gelu(
        lin_up, torch.empty(1, 4096, 3072, device="cuda", dtype=torch.float16)
    )


@requires_sm90_quack
def test_qwen_sm90_quack_two_block_parity_and_exact_gate() -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29567")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    from sglang.multimodal_gen.configs.models.dits.qwenimage import QwenImageDitConfig
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        maybe_init_distributed_environment_and_model_parallel,
    )
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )
    from sglang.multimodal_gen.runtime.models.dits.qwen_image import (
        QwenImageTransformer2DModel,
    )
    from sglang.multimodal_gen.runtime.server_args import (
        ServerArgs,
        set_global_server_args,
    )

    maybe_init_distributed_environment_and_model_parallel(1, 1)
    try:
        from sglang.multimodal_gen.runtime.server_args import get_global_server_args

        get_global_server_args()
    except ValueError:
        set_global_server_args(ServerArgs(model_path="Qwen/Qwen-Image"))

    cfg = QwenImageDitConfig()
    cfg.arch_config.num_layers = 2
    cfg.arch_config.num_attention_heads = 24
    cfg.arch_config.attention_head_dim = 128
    cfg.arch_config.joint_attention_dim = 3584

    torch.manual_seed(42)
    with torch.device("cuda"):
        model = (
            QwenImageTransformer2DModel(config=cfg, hf_config={})
            .to(dtype=torch.bfloat16)
            .eval()
        )
    for name, p in model.named_parameters():
        with torch.no_grad():
            if "norm" in name and p.ndim == 1:
                p.fill_(1.0)
            else:
                p.normal_(0.0, 0.02)

    hs = torch.randn(1, 4096, 64, device="cuda", dtype=torch.bfloat16) * 0.25
    ehs = [torch.randn(1, 64, 3584, device="cuda", dtype=torch.bfloat16) * 0.25]
    mask = torch.ones(1, 64, device="cuda", dtype=torch.bool)
    mask[:, 48:] = False
    ts = torch.tensor([500.0], device="cuda", dtype=torch.float32)
    img_shapes = [[(1, 64, 64)]]

    with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
        QWEN_SM90_QUACK_FUSIONS.unmount(model)
        out_exact_before = model(
            hidden_states=hs,
            encoder_hidden_states=ehs,
            encoder_hidden_states_mask=mask,
            timestep=ts,
            img_shapes=img_shapes,
        )

        assert QWEN_SM90_QUACK_FUSIONS.mount(model)
        out_lossless = model(
            hidden_states=hs,
            encoder_hidden_states=ehs,
            encoder_hidden_states_mask=mask,
            timestep=ts,
            img_shapes=img_shapes,
        )

        QWEN_SM90_QUACK_FUSIONS.unmount(model)
        out_exact_after = model(
            hidden_states=hs,
            encoder_hidden_states=ehs,
            encoder_hidden_states_mask=mask,
            timestep=ts,
            img_shapes=img_shapes,
        )

    assert torch.equal(out_exact_before, out_exact_after)
    diff = (out_lossless.float() - out_exact_before.float()).abs()
    assert diff.max().item() <= 0.1
    assert diff.mean().item() < 0.02
    assert (
        F.cosine_similarity(
            out_lossless.float().flatten(), out_exact_before.float().flatten(), dim=0
        ).item()
        > 0.9999
    )
