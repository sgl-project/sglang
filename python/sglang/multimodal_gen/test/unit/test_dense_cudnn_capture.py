# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.runtime.models.dits.anima import AnimaAttention
from sglang.multimodal_gen.runtime.models.dits.flux_2 import (
    Flux2Attention,
    Flux2ParallelSelfAttention,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.platforms.interface import DeviceCapability
from sglang.multimodal_gen.runtime.server_args import get_global_server_args


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "sm, offload, flux_mode, anima_mode",
    [
        ((10, 0), False, "cudnn", False),
        ((10, 3), False, "cudnn", "cudnn"),
        ((10, 3), True, False, False),
        ((12, 0), False, False, False),
    ],
)
def test_dense_cudnn_capture(
    single_process_model_parallel, monkeypatch, sm, offload, flux_mode, anima_mode
):
    args = get_global_server_args()
    monkeypatch.setattr(args, "enable_breakable_cuda_graph", True)
    monkeypatch.setattr(args, "dit_layerwise_offload", offload)
    monkeypatch.setattr(args, "dit_cpu_offload", False)
    monkeypatch.setattr(args, "lora_path", None)
    monkeypatch.setattr(args, "attention_backend", "torch_sdpa")
    monkeypatch.setattr(
        current_platform, "get_device_capability", lambda: DeviceCapability(*sm)
    )
    for cls in (Flux2Attention, Flux2ParallelSelfAttention):
        module = cls(query_dim=128, num_heads=2, dim_head=64)
        assert module.attn.capture_dense_attention == flux_mode

    config = SimpleNamespace(
        hidden_size=128, num_attention_heads=2, attention_head_dim=64, text_embed_dim=64
    )
    for cross in (False, True):
        module = AnimaAttention(config, cross, quant_config=None, prefix="attn")
        assert module.attn.capture_dense_attention == anima_mode
