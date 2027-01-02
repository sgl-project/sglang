# SPDX-License-Identifier: Apache-2.0
"""CUDA-registered model test for CausalWanTransformer3DModel shared forward path."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.multimodal_gen.configs.models.dits.longlive2 import (
    LongLive2ArchConfig,
    LongLive2VideoConfig,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    cleanup_dist_env_and_memory,
    maybe_init_distributed_environment_and_model_parallel,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.layers.kvcache.causal_attention_cache import (
    CausalSelfAttentionKVCache,
)
from sglang.multimodal_gen.runtime.layers.layernorm import FP32LayerNorm
from sglang.multimodal_gen.runtime.layers.visual_embedding import PatchEmbed
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.causal_wanvideo import (
    CausalWanTransformer3DModel,
)
from sglang.multimodal_gen.runtime.models.dits.longlive2 import (
    LongLive2Transformer3DModel,
)
from sglang.multimodal_gen.runtime.server_args import server_args as server_args_module
from sglang.srt.utils.network import get_free_port_below_ephemeral
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=15, stage="base-b-diffusion-unit", runner_config="1-gpu-large"
)

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module")
def single_process_model_parallel():
    initialized_here = False
    previous_server_args = server_args_module._global_server_args
    if previous_server_args is None:
        dit_config = SimpleNamespace(
            hidden_size=256,
            num_attention_heads=2,
            boundary_ratio=None,
            arch_config=SimpleNamespace(in_channels=4, patch_size=(1, 2, 2)),
        )
        vae_config = SimpleNamespace(
            vae_tiling=False,
            arch_config=SimpleNamespace(
                vae_scale_factor=8,
                spatial_compression_ratio=8,
                z_dim=4,
                scale_factor_spatial=8,
            ),
            get_vae_scale_factor=lambda: 8,
        )
        pipeline_config = SimpleNamespace(
            dit_config=dit_config,
            vae_config=vae_config,
            dit_precision="bfloat16",
            vae_precision="bfloat16",
            get_latent_dtype=lambda dtype: dtype,
        )
        server_args_module.set_global_server_args(
            SimpleNamespace(
                attention_backend=None,
                attention_backend_config=None,
                comfyui_mode=False,
                disable_autocast=False,
                enable_cfg_parallel=False,
                enable_attention_backend_autotune=False,
                enable_breakable_cuda_graph=False,
                enable_layerwise_nvtx_marker=False,
                enable_torch_compile=False,
                kv_gather_degree=1,
                sp_split_auto=False,
                model_loaded={},
                model_paths={},
                pipeline_config=pipeline_config,
            )
        )
    try:
        with pytest.MonkeyPatch.context() as mp:
            if not model_parallel_is_initialized():
                for key, value in dict(
                    MASTER_ADDR="127.0.0.1",
                    MASTER_PORT=str(get_free_port_below_ephemeral()),
                    RANK="0",
                    LOCAL_RANK="0",
                    WORLD_SIZE="1",
                ).items():
                    mp.setenv(key, value)
                maybe_init_distributed_environment_and_model_parallel(
                    tp_size=1, sp_size=1
                )
                initialized_here = True
            yield
    finally:
        if initialized_here:
            cleanup_dist_env_and_memory()
        server_args_module._global_server_args = previous_server_args


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(1, 4, 2, 4, 4), (1, 4, 2, 5, 5)])
@torch.inference_mode()
def test_patch_embed_tokens_true_matches_5d_roundtrip(dtype, shape):
    torch.manual_seed(0)
    pe = PatchEmbed(
        patch_size=(1, 2, 2),
        in_chans=4,
        embed_dim=256,
        flatten=False,
    ).to(device=_DEVICE, dtype=dtype)
    latents = torch.randn(shape, device=_DEVICE, dtype=dtype)

    actual = pe(latents, tokens=True).contiguous()
    legacy = pe(latents).flatten(2).transpose(1, 2).contiguous()

    assert actual.is_contiguous()
    assert actual.shape == legacy.shape
    assert torch.equal(actual, legacy)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_causal_wan_shared_forward_path(dtype, single_process_model_parallel):
    assert LongLive2Transformer3DModel.forward is CausalWanTransformer3DModel.forward

    torch.manual_seed(0)
    batch_size = 1
    num_frames = 2
    height = 4
    width = 4
    num_heads = 2
    head_dim = 128
    hidden_size = num_heads * head_dim
    num_tokens = num_frames * (height // 2) * (width // 2)

    arch = LongLive2ArchConfig(
        num_attention_heads=num_heads,
        attention_head_dim=head_dim,
        in_channels=4,
        out_channels=4,
        text_dim=16,
        freq_dim=16,
        ffn_dim=32,
        num_layers=1,
    )
    model = LongLive2Transformer3DModel(
        LongLive2VideoConfig(arch_config=arch), hf_config={}
    ).to(device=_DEVICE, dtype=dtype)
    for module in model.modules():
        if isinstance(module, FP32LayerNorm):
            module.to(dtype=torch.float32)
    for name, param in model.named_parameters():
        if "norm" in name and name.endswith("weight"):
            param.fill_(1.0)
        elif name.endswith("bias"):
            param.zero_()
        else:
            param.normal_(std=0.02)
    model.eval()

    latents = torch.randn(
        batch_size, 4, num_frames, height, width, device=_DEVICE, dtype=dtype
    )
    encoder_hidden_states = [
        torch.randn(batch_size, 5, 16, device=_DEVICE, dtype=dtype)
    ]
    timestep = torch.full((batch_size, num_frames), 500, device=_DEVICE, dtype=dtype)

    def _make_kv_cache():
        return [
            CausalSelfAttentionKVCache(
                k=torch.zeros(
                    batch_size,
                    num_tokens * 2,
                    num_heads,
                    head_dim,
                    device=_DEVICE,
                    dtype=dtype,
                ),
                v=torch.zeros(
                    batch_size,
                    num_tokens * 2,
                    num_heads,
                    head_dim,
                    device=_DEVICE,
                    dtype=dtype,
                ),
                global_end_index=torch.zeros(1, dtype=torch.long, device=_DEVICE),
                local_end_index=torch.zeros(1, dtype=torch.long, device=_DEVICE),
            )
        ]

    block_inputs = []

    def _record_block_input(_module, args):
        block_inputs.append(args[0])

    handle = model.blocks[0].register_forward_pre_hook(_record_block_input)
    try:
        with set_forward_context(current_timestep=0, attn_metadata=None):
            actual = model(
                hidden_states=latents,
                encoder_hidden_states=encoder_hidden_states,
                timestep=timestep,
                kv_cache=_make_kv_cache(),
                crossattn_cache=[None],
                current_start=0,
            )
    finally:
        handle.remove()

    assert len(block_inputs) == 1
    assert block_inputs[0].is_contiguous()
    assert block_inputs[0].shape == (batch_size, num_tokens, hidden_size)
    assert actual.shape == latents.shape
    assert actual.dtype == dtype
    assert torch.isfinite(actual).all()

    orig_patch_forward = model.patch_embedding.forward

    def _legacy_patch_forward(x, tokens=False):
        del tokens
        return orig_patch_forward(x).flatten(2).transpose(1, 2)

    with (
        patch.object(
            model.patch_embedding, "forward", side_effect=_legacy_patch_forward
        ),
        set_forward_context(current_timestep=0, attn_metadata=None),
    ):
        legacy = model(
            hidden_states=latents,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timestep,
            kv_cache=_make_kv_cache(),
            crossattn_cache=[None],
            current_start=0,
        )

    torch.testing.assert_close(actual, legacy, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
