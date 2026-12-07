"""Z-Image LoRAs saved with the native (ComfyUI) layer names reach the DiT.

Native Z-Image checkpoints, and the LoRAs ComfyUI and several trainers save for
them, name the attention projections ``attention.qkv`` (Q, K and V stacked) and
``attention.out`` instead of diffusers' ``attention.to_q/k/v`` and
``attention.to_out.0``. Without a mapping these layers match nothing in the DiT
and the loader skips them, so the LoRA applies only in part.
"""

import torch

from sglang.multimodal_gen.configs.pipeline_configs.zimage import (
    ZImagePipelineConfig,
)
from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping
from sglang.multimodal_gen.runtime.pipelines_core.lora.format_adapter import (
    normalize_lora_state_dict,
)
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import (
    map_lora_state_dict_to_dit,
)

DIM = 3840
RANK = 4


def _map(state_dict):
    arch = ZImagePipelineConfig().dit_config.arch_config
    return map_lora_state_dict_to_dit(
        normalize_lora_state_dict(state_dict, adapter_config={}),
        get_param_names_mapping(arch.param_names_mapping),
        get_param_names_mapping(arch.lora_param_names_mapping),
        lora_alpha=None,
        device="cpu",
    )


def _native_lora(module, out_dim):
    return {
        f"diffusion_model.{module}.lora_A.weight": torch.randn(RANK, DIM),
        f"diffusion_model.{module}.lora_B.weight": torch.randn(out_dim, RANK),
        f"diffusion_model.{module}.alpha": torch.tensor(float(RANK)),
    }


def test_native_attention_names_map_to_the_dit_layers():
    torch.manual_seed(0)
    sd = {}
    for block in ("layers.0", "noise_refiner.1", "context_refiner.0"):
        sd |= _native_lora(f"{block}.attention.qkv", 3 * DIM)
        sd |= _native_lora(f"{block}.attention.out", DIM)

    adapter = _map(sd)

    for block in ("layers.0", "noise_refiner.1", "context_refiner.0"):
        for native, target in (("qkv", "to_qkv"), ("out", "to_out.0")):
            src = f"diffusion_model.{block}.attention.{native}"
            dst = f"{block}.attention.{target}"
            # Q, K, V are stacked in the same order as the fused to_qkv weight,
            # so the factors carry over unchanged.
            torch.testing.assert_close(
                adapter[f"{dst}.lora_A"], sd[f"{src}.lora_A.weight"]
            )
            torch.testing.assert_close(
                adapter[f"{dst}.lora_B"], sd[f"{src}.lora_B.weight"]
            )
            assert adapter[f"{dst}.alpha"].item() == RANK
    assert not any(".attention.qkv." in k or ".attention.out." in k for k in adapter)


def test_diffusers_split_qkv_still_fuses_into_to_qkv():
    torch.manual_seed(0)
    sd = {}
    for proj in ("to_q", "to_k", "to_v"):
        sd |= _native_lora(f"layers.0.attention.{proj}", DIM)

    adapter = _map(sd)

    assert "layers.0.attention.to_qkv.lora_A" in adapter
    assert "layers.0.attention.to_qkv.lora_B" in adapter
