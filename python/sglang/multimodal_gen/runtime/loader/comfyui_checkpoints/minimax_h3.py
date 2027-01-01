# SPDX-License-Identifier: Apache-2.0
"""ComfyUI MiniMax-H3 checkpoint spec.

The Comfy-Org BF16 FL2VA file uses ComfyUI parameter names and already stores
fused QKV as ``[q_all, k_all, v_all]``. Identity name mapping is enough, but
the DiT's default HF weight loader must not run the grouped→concat reorder.
"""

import os
from collections.abc import Sequence

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import MiniMaxH3DiTConfig
from sglang.multimodal_gen.runtime.loader.comfyui_checkpoints.spec import (
    ComfyUICheckpointSpec,
    is_comfyui_single_file,
    register_comfyui_checkpoint,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs


def _build_dit_config(server_args: ServerArgs) -> MiniMaxH3DiTConfig:
    dit_config = getattr(server_args.pipeline_config, "dit_config", None)
    if not isinstance(dit_config, MiniMaxH3DiTConfig):
        dit_config = MiniMaxH3DiTConfig()
        server_args.pipeline_config.dit_config = dit_config
    # ComfyUI / Comfy-Org files match the runtime QKV layout. Native
    # ``sglang serve`` keeps the default grouped HF reorder.
    dit_config.arch_config.qkv_checkpoint_grouped = False
    # FastH3 single files (FastVideo's Comfy release) are the base layout plus
    # the VSA compression gate on every block's attention. Quantized exports can
    # drop those gates (the Comfy int8 convrot video file has none), so probe the
    # single file actually loaded instead of the pipeline default; the dense
    # backends never read `to_gate_compress` (see `_attend`).
    weights_path = (
        server_args.component_weights_paths.get("transformer") or server_args.model_path
    )
    if has_vsa_gate(weights_path):
        dit_config.arch_config.has_gate_compress = True
    return dit_config


def use_comfyui_qkv_layout_for_override(
    arch_config, override_files: Sequence[str]
) -> None:
    """A single-file transformer override is a ComfyUI release in runtime QKV order.

    ``--component-weights-paths.transformer`` keeps the HF pipeline, whose arch
    config defaults to the grouped reorder; applying it to a ComfyUI file
    scrambles every attention layer. ``override_files`` is the resolved weight
    set, so Hub references and ``~`` paths are checked as the local files they
    download or expand to.
    """
    if len(override_files) == 1 and is_comfyui_single_file(override_files[0]):
        arch_config.qkv_checkpoint_grouped = False


def has_vsa_gate(path: str | None) -> bool:
    if not path or not path.endswith(".safetensors") or not os.path.isfile(path):
        return False
    from safetensors import safe_open

    with safe_open(path, framework="pt") as f:
        return any(".attn.to_gate_compress." in key for key in f.keys())


def is_reference_checkpoint(path: str) -> bool:
    """Whether a single file holds the Ref2VA (reference) transformer.

    FastVideo's Comfy exports record the source component in the header
    (``source: transformer_ref`` for OmniRef); the file name is the fallback.
    """
    name = os.path.basename(path).lower()
    if "ref2va" in name or "omniref" in name:
        return True
    if not path.endswith(".safetensors") or not os.path.isfile(path):
        return False
    from safetensors import safe_open

    with safe_open(path, framework="pt") as f:
        metadata = f.metadata() or {}
    return metadata.get("source") == "transformer_ref"


register_comfyui_checkpoint(
    "MiniMaxH3Pipeline",
    ComfyUICheckpointSpec(
        dit_cls_name="MiniMaxH3DiTModel",
        build_dit_config=_build_dit_config,
        inherit_config_mapping=True,
    ),
)
