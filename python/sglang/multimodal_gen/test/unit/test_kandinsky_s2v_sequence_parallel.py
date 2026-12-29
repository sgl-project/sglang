# SPDX-License-Identifier: Apache-2.0
"""Compare native Ulysses and TP Kandinsky S2V forwards with a single GPU, and
check that a forward does not synchronize the host with the device."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.multimodal_gen.configs.models.dits.kandinsky_s2v import KandinskyS2VConfig
from sglang.multimodal_gen.configs.pipeline_configs.kandinsky_s2v import (
    KandinskyS2VPipelineConfig,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    maybe_init_distributed_environment_and_model_parallel,
)
from sglang.multimodal_gen.runtime.layers.attention.selector import (
    global_force_attn_backend,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.kandinsky_s2v import (
    KandinskyS2VTransformer3DModel,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.kandinsky_s2v.helpers import (
    audio_rope_pos,
    memory_rope_pos,
    roll_memory,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.server_args import set_global_server_args
from sglang.multimodal_gen.runtime.utils.precision import set_mixed_precision_policy
from sglang.multimodal_gen.test.unit.host_sync_guard import assert_no_cuda_sync
from sglang.srt.utils.network import get_free_port_below_ephemeral

# 4 heads of 64; two text blocks, one audio block, speech injected in blocks 0 and 2
_ARCH = dict(
    in_text_dim=48,
    in_text_dim2=24,
    in_audio_dim=40,
    out_visual_dim=80,
    time_dim=32,
    frame_buckets=(2, 4, 8),
    model_dim=256,
    ff_dim=512,
    num_text_blocks=2,
    num_audio_blocks=1,
    num_visual_blocks=3,
    audio_inject_layers=(0, 2),
    text_rope_max_pos=64,
)
_FRAMES = 16
# (latent height, latent width, speech tokens): 1884 packed tokens split evenly;
# 1929 need tail padding and put shard boundaries mid-frame
_CASES = ((16, 24, 61), (18, 22, 64))
# In bf16 the rounding moves by a ULP: SDPA picks its kernel by the per-rank head
# count, and the TP all-reduce changes the summation order. In fp32 a sharding bug
# cannot hide in that noise, so SDPA runs in fp32 against a tight tolerance and FA
# in bf16 against a relative L2 error, which a misplaced head or shard drives to ~1.
_BACKENDS = {
    "torch_sdpa": (AttentionBackendEnum.TORCH_SDPA, torch.float32),
    "fa": (AttentionBackendEnum.FA, torch.bfloat16),
}
_FP32_TOLERANCE = 1e-5
_BF16_MAX_RELATIVE_L2 = 0.01


def _model(rank, dtype, weights_path, save_weights):
    config = KandinskyS2VConfig()
    config.update_model_arch(dict(_ARCH))
    # bf16 by default, fp32 kept where the checkpoint is fp32, as the loader builds
    # it; on the CPU, since materializing a meta build replaces the parameters
    # and drops their TP weight loaders
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = KandinskyS2VTransformer3DModel(config, {})
    finally:
        torch.set_default_dtype(default_dtype)
    if save_weights:
        generator = torch.Generator().manual_seed(7)
        weights = {
            name: torch.randn(parameter.shape, generator=generator) * 0.05
            for name, parameter in model.named_parameters()
        }
        torch.save(weights, weights_path)
    else:
        weights = torch.load(weights_path, weights_only=True)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            weight = weights[name].to(parameter.dtype)
            # TP-sharded parameters take their slice through the loader
            weight_loader = parameter.__dict__.get("weight_loader")
            if weight_loader is None:
                parameter.copy_(weight)
            else:
                weight_loader(parameter, weight)
    if dtype == torch.float32:
        model = model.float()
    return model.to(rank).eval()


def _inputs(config, height, width, num_audio, rank, dtype):
    generator = torch.Generator().manual_seed(height * 1000 + width)

    def randn(*shape):
        return torch.randn(*shape, generator=generator).to(dtype)

    memory = roll_memory(config, randn(_FRAMES, height, width, 16))
    cpu = torch.device("cpu")
    inputs = dict(
        hidden_states=randn(_FRAMES, height, width, 16),
        encoder_hidden_states=randn(7, 48),
        audio_hidden_states=randn(num_audio, 40),
        reference_hidden_states=randn(1, height, width, 16),
        memory_hidden_states=tuple(reversed(memory)),
        timestep=torch.tensor([937.5]),
        pooled_projections=randn(1, 24),
        visual_rope_pos=[
            torch.arange(_FRAMES),
            torch.arange(height // 2),
            torch.arange(width // 2),
        ],
        reference_rope_pos=[
            torch.tensor([config.index_rope_ref_image]),
            torch.arange(height // 2),
            torch.arange(width // 2),
        ],
        memory_rope_pos=tuple(reversed(memory_rope_pos(config, memory, cpu))),
        text_rope_pos=torch.arange(7),
        audio_rope_pos=audio_rope_pos(num_audio, _FRAMES, cpu),
        scale_factor=(1.0, 2.0, 2.0),
    )

    def to_device(value):
        if isinstance(value, torch.Tensor):
            return value.to(rank)
        if (
            isinstance(value, (list, tuple))
            and value
            and not isinstance(value[0], float)
        ):
            return type(value)(to_device(v) for v in value)
        return value

    return {key: to_device(value) for key, value in inputs.items()}


def _set_backend(backend, backend_enum):
    global_force_attn_backend(backend_enum)
    set_global_server_args(
        SimpleNamespace(
            attention_backend=backend,
            attention_backend_config=None,
            kv_gather_degree=1,
            sp_split_auto=False,
            pipeline_config=KandinskyS2VPipelineConfig(),
        )
    )


def _forward(rank, world_size, tp_size, port, output_dir):
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world_size),
    )
    torch.cuda.set_device(rank)
    set_mixed_precision_policy(torch.bfloat16, torch.float32)
    maybe_init_distributed_environment_and_model_parallel(
        tp_size=tp_size,
        sp_size=world_size // tp_size,
        ulysses_degree=world_size // tp_size,
        ring_degree=1,
    )
    weights_path = Path(output_dir) / "weights.pt"
    for backend, (backend_enum, dtype) in _BACKENDS.items():
        _set_backend(backend, backend_enum)
        model = _model(rank, dtype, weights_path, save_weights=world_size == 1)
        for height, width, num_audio in _CASES:
            inputs = _inputs(model.config, height, width, num_audio, rank, dtype)
            with (
                torch.no_grad(),
                set_forward_context(current_timestep=0, attn_metadata=None),
            ):
                out = model(**inputs)
            assert out.shape == (_FRAMES, height, width, 80)
            assert torch.isfinite(out).all()
            path = Path(output_dir) / f"{backend}-{height}x{width}.pt"
            if world_size == 1:
                torch.save(out.cpu(), path)
            else:
                expected = torch.load(path, weights_only=True).to(out.device)
                if dtype == torch.float32:
                    torch.testing.assert_close(
                        out, expected, rtol=_FP32_TOLERANCE, atol=_FP32_TOLERANCE
                    )
                else:
                    error = (
                        out.float() - expected.float()
                    ).norm() / expected.float().norm()
                    assert error < _BF16_MAX_RELATIVE_L2, (backend, tp_size, error)
    dist.destroy_process_group()


def _launch(world_size, output_dir, tp_size=1):
    port = get_free_port_below_ephemeral()
    mp.spawn(_forward, args=(world_size, tp_size, port, output_dir), nprocs=world_size)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA GPUs")
def test_two_gpus_match_one_gpu(tmp_path):
    _launch(1, str(tmp_path))
    _launch(2, str(tmp_path))
    _launch(2, str(tmp_path), tp_size=2)


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="requires four CUDA GPUs")
def test_four_gpus_match_one_gpu(tmp_path):
    _launch(1, str(tmp_path))
    for tp_size in (1, 2, 4):
        _launch(4, str(tmp_path), tp_size=tp_size)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")
@pytest.mark.usefixtures("single_process_model_parallel")
def test_forward_does_not_sync_the_host(tmp_path):
    torch.cuda.set_device(0)
    set_mixed_precision_policy(torch.bfloat16, torch.float32)
    _set_backend("torch_sdpa", AttentionBackendEnum.TORCH_SDPA)
    model = _model(0, torch.bfloat16, tmp_path / "weights.pt", save_weights=True)
    inputs = _inputs(model.config, *_CASES[1], 0, torch.bfloat16)

    def forward():
        with (
            torch.no_grad(),
            set_forward_context(current_timestep=0, attn_metadata=None),
        ):
            return model(**inputs)

    forward()  # first use moves the RoPE and time tables to the device
    assert_no_cuda_sync(forward)
