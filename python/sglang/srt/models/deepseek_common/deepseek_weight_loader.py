# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import concurrent.futures
import logging
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import tqdm
from transformers import PretrainedConfig

from sglang.kernels.arch import current_arch
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsLinearMethod,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsW8A8Fp8,
    CompressedTensorsWNA16,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_mxfp8 import (
    MXFP8_GROUP_SIZE,
    dequant_mxfp8_weight,
)
from sglang.srt.layers.quantization.fp8_utils import (
    block_quant_dequant,
    block_quant_to_tensor_quant,
    channel_quant_to_tensor_quant,
    input_to_float8,
    inverse_transform_scale_ue8m0,
    normalize_e4m3fn_to_e4m3fnuz,
    quant_weight_ue8m0,
)
from sglang.srt.layers.quantization.int8_utils import (
    block_dequant as int8_block_dequant,
)
from sglang.srt.layers.utils import get_layer_id
from sglang.srt.layers.utils.common import bind_or_assign
from sglang.srt.model_loader.utils import (
    maybe_executor_submit,
    should_async_load,
    should_deepgemm_weight_requant_ue8m0,
)
from sglang.srt.model_loader.weight_utils import (
    RUNAI_STREAMER_TENSOR_ATTR,
    default_weight_loader,
    maybe_remap_kv_scale_name,
    resolve_expert_param_name,
)
from sglang.srt.models.deepseek_common.utils import (
    _is_cuda,
    _is_fp8_fnuz,
    _is_hip,
    _is_musa,
    _is_npu,
    _is_sail,
    _is_xpu,
    awq_dequantize_func,
    enable_nextn_moe_bf16_cast_to_fp8,
    fuse_qkv_a_proj_tensors,
    is_wint4afp8_or_wint4a16_config,
)
from sglang.srt.utils import is_gfx942_supported, log_info_on_rank0
from sglang.srt.utils.aiter import use_aiter_gfx95

_use_aiter_gfx95 = use_aiter_gfx95()
_is_gfx942_supported = is_gfx942_supported()
if _use_aiter_gfx95:
    from sglang.srt.layers.quantization.quark.utils import quark_post_load_weights

logger = logging.getLogger(__name__)

_EXPERT_INPUT_SCALE_RE = re.compile(r"(?:^|\.)experts\.\d+\.w[123]\.input_scale$")


def has_expert_input_scale_checkpoint(
    quant_config: Optional[QuantizationConfig],
) -> bool:
    if is_wint4afp8_or_wint4a16_config(quant_config):
        return True

    from sglang.srt.layers.quantization.humming import HummingConfig

    # Humming preserves the checkpoint quantization in full_config.
    return (
        isinstance(quant_config, HummingConfig)
        and quant_config.full_config.get("quant_method") == "w4afp8"
    )


def expert_input_scale_has_destination(
    quant_config: Optional[QuantizationConfig],
    params_dict: Dict[str, torch.nn.Parameter],
) -> bool:
    """Load expert activation scales only when the quant method registered them."""
    if not has_expert_input_scale_checkpoint(quant_config):
        return False
    return any(
        name.endswith(("w13_input_scale", "w2_input_scale")) for name in params_dict
    )


# Optional quantization for DeepSeek nvfp4 checkpoint
NVFP4_CKPT_FP8_ATTN_QUANT_MODULES = ["q_b_proj"]


def _clone_if_runai_streamed_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if getattr(tensor, RUNAI_STREAMER_TENSOR_ATTR, False):
        return tensor.clone().detach()
    return tensor


_FLOAT8_E8M0FNU = getattr(torch, "float8_e8m0fnu", None)


def _get_indexer_weight_block_size(
    quant_config: Optional[QuantizationConfig],
) -> List[int]:
    weight_block_size = getattr(quant_config, "weight_block_size", None)
    if weight_block_size is not None:
        return list(weight_block_size)
    return [128, 128]


def _decode_indexer_block_scale(scale: torch.Tensor) -> torch.Tensor:
    """Decode UE8M0 (uint8 / float8_e8m0fnu) block scales to float32."""
    if _FLOAT8_E8M0FNU is not None and scale.dtype == _FLOAT8_E8M0FNU:
        if not _is_npu:
            return scale.to(torch.float32)
        scale = scale.view(torch.uint8)
    if scale.dtype == torch.uint8:
        if _FLOAT8_E8M0FNU is not None and not _is_npu:
            return scale.view(_FLOAT8_E8M0FNU).to(torch.float32)
        exps = scale.to(torch.int32)
        return (
            (exps << 23)
            .view(torch.float32)
            .masked_fill(exps == 0, 2.0**-127)
            .masked_fill(exps == 255, float("nan"))
        )
    return scale


def _resolve_indexer_block_size(
    weight: torch.Tensor,
    scale: torch.Tensor,
    quant_config: Optional[QuantizationConfig],
) -> List[int]:
    weight_block_size = getattr(quant_config, "weight_block_size", None)
    if weight_block_size is not None:
        block_size = list(weight_block_size)
    elif (
        weight.ndim == 2
        and scale.ndim == 2
        and scale.shape[0] == weight.shape[0]
        and scale.shape[1] > 0
        and weight.shape[1] >= scale.shape[1]
        and weight.shape[1] % scale.shape[1] == 0
    ):
        block_size = [1, weight.shape[1] // scale.shape[1]]
    else:
        block_size = _get_indexer_weight_block_size(quant_config)

    if weight.ndim == 2 and scale.ndim == 2:
        expected = (
            -(-weight.shape[0] // block_size[0]),
            -(-weight.shape[1] // block_size[1]),
        )
        if tuple(scale.shape) != expected:
            raise ValueError(
                f"Indexer block-FP8 scale shape {tuple(scale.shape)} does not "
                f"match weight shape {tuple(weight.shape)} for block_size "
                f"{block_size} (expected {expected})."
            )
    return block_size


def _resolve_quark_fp8_block_scale_name(
    name: str, params_dict: Dict[str, torch.Tensor]
) -> str:
    """Map Quark block-FP8 scale names to the shared FP8 parameter name."""
    if name.endswith("weight_scale") and name not in params_dict:
        candidate = name.removesuffix("weight_scale") + "weight_scale_inv"
        if candidate in params_dict:
            return candidate
    return name


def _mxfp8_weight_scale(
    layer: torch.nn.Module, weight: torch.Tensor
) -> Optional[torch.Tensor]:
    """The group-32 e8m0 scale of an MXFP8 weight, or None if not MXFP8.

    Block-scaled fp8 stores its scale under weight_scale_inv instead, and an
    unquantized layer has no scale at all, so the attribute may be absent.

    This runs before process_weights_after_loading, so the scale is still the
    raw uint8 the checkpoint stores rather than float8_e8m0fnu.
    """
    if weight.dtype != torch.float8_e4m3fn:
        return None

    scale = layer.weight_scale if hasattr(layer, "weight_scale") else None
    if scale is None or scale.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        return None
    if scale.dim() != 2 or scale.shape[-1] != weight.shape[-1] // MXFP8_GROUP_SIZE:
        return None

    return scale.view(torch.float8_e8m0fnu)


def _resolve_layer_weight_block_size(
    layer: nn.Module,
    quant_config: Optional[QuantizationConfig],
) -> Optional[List[int]]:
    """Return the resolved layer's block size, with legacy config fallback."""
    quant_method = getattr(layer, "quant_method", None)
    if quant_method is not None and hasattr(quant_method, "weight_block_size"):
        return quant_method.weight_block_size
    if isinstance(quant_method, CompressedTensorsLinearMethod):
        # The layer's own scheme decides; other config groups may use blocks.
        scheme = layer.scheme
        return (
            scheme.weight_block_size
            if isinstance(scheme, CompressedTensorsW8A8Fp8)
            else None
        )

    selected_quant_config = getattr(quant_config, "linear_fp8_config", None)
    if selected_quant_config is None:
        selected_quant_config = quant_config
    return getattr(selected_quant_config, "weight_block_size", None)


def _load_fused_indexer_wk(
    name: str,
    loaded_weight: torch.Tensor,
    params_dict: Dict[str, torch.Tensor],
    pending: Dict[str, Dict[str, torch.Tensor]],
    quant_config: Optional[QuantizationConfig],
) -> Optional[str]:
    """Load an indexer wk / weights_proj shard into the fused bf16 wk_weights_proj
    param: wk fills the top head_dim rows (dequantized from block-fp8 if needed),
    weights_proj the bottom n_heads rows. A block-fp8 weight and its scale wait
    in ``pending`` by module name and name suffix until both arrive, as clones:
    the caller may reuse its buffer meanwhile.

    Returns the fused param name, or None when there is no fused param
    (SGLANG_DISABLE_DSA_INDEXER_FUSION set, or a platform that keeps wk and
    weights_proj separate) so the caller falls through to per-tensor loading.
    """
    fused_name = name.rsplit(".indexer.", 1)[0] + ".indexer.wk_weights_proj.weight"
    fused_param = params_dict.get(fused_name)
    if fused_param is None or fused_param.dtype != torch.bfloat16:
        return None

    # A bf16 checkpoint copies straight in; block-fp8 needs weight + scale.
    is_scale = name.endswith((".weight_scale_inv", ".weight_scale"))
    if not is_scale and loaded_weight.dtype != torch.float8_e4m3fn:
        rows = _clone_if_runai_streamed_tensor(loaded_weight)
    else:
        rows = _pair_block_fp8_half(name, loaded_weight, pending, quant_config)
        if rows is None:
            return fused_name
    if ".indexer.weights_proj." in name:
        fused_param.data[-rows.shape[0] :].copy_(rows)
    else:
        fused_param.data[: rows.shape[0]].copy_(rows)
    return fused_name


def _pair_block_fp8_half(
    name: str,
    loaded_weight: torch.Tensor,
    pending: Dict[str, Dict[str, torch.Tensor]],
    quant_config: Optional[QuantizationConfig],
) -> Optional[torch.Tensor]:
    """Hold one half of a block-fp8 weight and scale pair until the other
    arrives, then return the dequantized bf16 weight."""
    module_name, suffix = name.rsplit(".", 1)
    entry = pending.setdefault(module_name, {})
    if suffix != "weight":
        for existing in [k for k in entry if k != "weight"]:
            del entry[existing]
    entry[suffix] = loaded_weight.clone()
    if "weight" not in entry or len(entry) < 2:
        return None
    del pending[module_name]
    weight = entry.pop("weight")
    (scale,) = entry.values()
    scale = _decode_indexer_block_scale(scale)
    block_size = _resolve_indexer_block_size(weight, scale, quant_config)
    return block_quant_dequant(weight, scale, block_size, torch.bfloat16)


def _load_fused_expert_tensor(
    name: str,
    loaded_weight: torch.Tensor,
    params_dict: Dict[str, torch.Tensor],
) -> Optional[str]:
    mappings = (
        (".experts.gate_up_proj_packed", (".experts.w13_weight_packed",), "w13"),
        (".experts.down_proj_packed", (".experts.w2_weight_packed",), "w2"),
        (
            ".experts.gate_up_proj_scale",
            (".experts.w13_weight_scale", ".experts.w13_weight_scale_inv"),
            "w13",
        ),
        (
            ".experts.down_proj_scale",
            (".experts.w2_weight_scale", ".experts.w2_weight_scale_inv"),
            "w2",
        ),
        (".experts.gate_up_proj", (".experts.w13_weight",), "w13"),
        (".experts.down_proj", (".experts.w2_weight",), "w2"),
    )
    for source, targets, shard_id in mappings:
        if not name.endswith(source):
            continue
        prefix = name[: -len(source)]
        param_name = next(
            (prefix + target for target in targets if prefix + target in params_dict),
            None,
        )
        if param_name is None:
            return None
        param = params_dict[param_name]
        weight_loader = param.weight_loader
        for expert_id, expert_weight in enumerate(loaded_weight):
            if shard_id == "w13":
                gate, up = expert_weight.chunk(2, dim=0)
                weight_loader(
                    param, gate, param_name, shard_id="w1", expert_id=expert_id
                )
                weight_loader(param, up, param_name, shard_id="w3", expert_id=expert_id)
            else:
                weight_loader(
                    param,
                    expert_weight,
                    param_name,
                    shard_id="w2",
                    expert_id=expert_id,
                )
        return param_name
    return None


def _refresh_indexer_x_projections(model: torch.nn.Module, is_nextn: bool) -> None:
    """Rebuild every k-pool indexer's stacked x projection, whichever weights were
    loaded: a partial update may touch only the indexer, with no kv_b_proj name.

    A module function, not a mixin method: models such as Glm5NextForConditionalGeneration
    call DeepseekV2WeightLoaderMixin.post_load_weights unbound, without the mixin."""
    if is_nextn:
        layers = [model.decoder]
    else:
        layers = [model.layers[i] for i in range(model.start_layer, model.end_layer)]
    for layer in layers:
        indexer = getattr(getattr(layer, "self_attn", None), "indexer", None)
        if hasattr(indexer, "fuse_x_projections"):
            indexer.fuse_x_projections()


@dataclass
class _PendingWeightHalves:
    """Halves of fused params held until the other half arrives. The model keeps
    them across load_weights calls: a chunked online update can split a pair."""

    # q_a_proj / kv_a_proj_with_mqa tensors by name, fused into fused_qkv_a_proj_with_mqa
    qkv_a_proj: Dict[str, torch.Tensor] = field(default_factory=dict)
    # fp8 indexer wk / weights_proj weights and block scales, fused into
    # wk_weights_proj: {checkpoint module name: {name suffix: tensor}}
    indexer_wk_weights_proj: Dict[str, Dict[str, torch.Tensor]] = field(
        default_factory=dict
    )


@dataclass(frozen=True)
class NextNEnabledConfig:
    num_nextn_layers: int
    nextn_layer_id: int
    nextn_layer_prefix: str
    nextn_spec_weight_names: List[str]


@dataclass(frozen=True)
class NextNDisabledConfig:
    pass


"""Union type for NextN configuration, including enabled and disabled configurations."""
NextNConfig = NextNEnabledConfig | NextNDisabledConfig


class DeepseekV2WeightLoaderMixin:
    """Mixin for loading weights in DeepSeek V2/V3 models."""

    model: nn.Module
    config: PretrainedConfig
    quant_config: Optional[QuantizationConfig]
    pp_group: GroupCoordinator
    num_fused_shared_experts: int

    def do_load_weights(
        self,
        weights: Iterable[Tuple[str, torch.Tensor]],
        is_nextn: bool = False,
    ):
        """Load model weights from checkpoint.

        Args:
            weights: Iterable of (weight_name, weight_tensor) pairs
            is_nextn: Whether loading NextN speculative decoding weights
        """
        nextn_conf = self._initialize_nextn_conf(is_nextn)

        weights = self._maybe_quant_weights_to_fp8_ue8m0(
            weights, NVFP4_CKPT_FP8_ATTN_QUANT_MODULES, nextn_conf
        )

        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts + self.num_fused_shared_experts,
        )
        # Fuse q_a_proj and kv_a_proj_with_mqa along output dimension when q_lora_rank is not None
        fuse_qkv_a_proj = hasattr(self.config, "q_lora_rank") and (
            self.config.q_lora_rank is not None
        )
        pending_halves = self._get_pending_weight_halves()
        pending_qkv_a_proj = pending_halves.qkv_a_proj
        pending_indexer_wk = pending_halves.indexer_wk_weights_proj
        loaded_params: Set[str] = set()

        if self.num_fused_shared_experts > 0:
            assert self.num_fused_shared_experts == 1
            log_info_on_rank0(logger, "Shared experts fusion optimization enabled.")

        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = []
            params_dict = dict(self.named_parameters())
            if expert_input_scale_has_destination(self.quant_config, params_dict):
                expert_params_mapping += (
                    FusedMoE.make_expert_input_scale_params_mapping(
                        num_experts=self.config.n_routed_experts
                    )
                )
                expert_input_scale_unused = False
            else:
                expert_input_scale_unused = has_expert_input_scale_checkpoint(
                    self.quant_config
                )
            indexer_present_prefixes = {
                n.rsplit(".indexer.", 1)[0] for n in params_dict if ".indexer." in n
            }
            weight_names = []

            num_unused_expert_input_scale = 0
            for name, loaded_weight in weights:
                if expert_input_scale_unused and _EXPERT_INPUT_SCALE_RE.search(name):
                    num_unused_expert_input_scale += 1
                    continue
                use_async_loading = should_async_load(loaded_weight)
                layer_id = get_layer_id(name)
                if (
                    layer_id is not None
                    and hasattr(self.model, "start_layer")
                    and (
                        layer_id < self.model.start_layer
                        or layer_id >= self.model.end_layer
                    )
                ):
                    continue
                if self.num_fused_shared_experts > 0 and "mlp.shared_experts" in name:
                    name = name.replace(
                        "mlp.shared_experts",
                        f"mlp.experts.{self.config.n_routed_experts}",
                    )

                weight_names.append(name)

                match nextn_conf:
                    case NextNEnabledConfig(
                        nextn_layer_prefix=layer_prefix,
                        nextn_spec_weight_names=spec_weight_names,
                    ):
                        if not name.startswith(layer_prefix):
                            continue

                        # Use shared head and embed weights from target model
                        if "shared_head.head" in name or "embed_tokens" in name:
                            continue

                        # Transform name: NextN-specific → "model.*", decoder → "model.decoder.*"
                        if any(s in name for s in spec_weight_names):
                            name = name.replace(layer_prefix, "model")
                        else:
                            name = name.replace(layer_prefix, "model.decoder")
                    case NextNDisabledConfig():
                        if hasattr(self.config, "num_nextn_predict_layers"):
                            num_nextn_layers = self.config.num_nextn_predict_layers
                            if num_nextn_layers > 0 and name.startswith("model.layers"):
                                name_list = name.split(".")
                                if (
                                    len(name_list) >= 3
                                    and int(name_list[2])
                                    >= self.config.num_hidden_layers
                                ):
                                    continue

                if (
                    _is_npu
                    and self.quant_config is not None
                    and self.quant_config.get_name() == "modelslim"
                    and name.endswith((".scale", ".offset"))
                ):
                    name = maybe_remap_kv_scale_name(name, params_dict)
                    if name is None:
                        continue

                fused_expert_param = _load_fused_expert_tensor(
                    name, loaded_weight, params_dict
                )
                if fused_expert_param is not None:
                    loaded_params.add(fused_expert_param)
                    if fused_expert_param.endswith("_weight_packed"):
                        # Fused packed compressed-tensors checkpoints do not store
                        # unused per-expert weight_shape metadata tensors.
                        shape_param = (
                            fused_expert_param.removesuffix("_packed") + "_shape"
                        )
                        if shape_param in params_dict:
                            loaded_params.add(shape_param)
                    continue

                if "rotary_emb.inv_freq" in name:
                    continue

                if ".indexer." in name and (
                    name.rsplit(".indexer.", 1)[0] not in indexer_present_prefixes
                ):
                    continue

                # Fusion folds wk + weights_proj into one bf16 wk_weights_proj;
                # the helper returns the fused param name once it has consumed the shard.
                if (".indexer.wk." in name or ".indexer.weights_proj." in name) and (
                    fused_indexer_param := _load_fused_indexer_wk(
                        name,
                        loaded_weight,
                        params_dict,
                        pending_indexer_wk,
                        self.quant_config,
                    )
                ):
                    loaded_params.add(fused_indexer_param)
                    continue

                for param_name, weight_name, shard_id in stacked_params_mapping:
                    # Skip non-stacked layers and experts (experts handled below).
                    if weight_name not in name:
                        continue
                    if _is_npu:
                        name = name.replace("weight_packed", "weight")
                    # We have mlp.experts[0].gate_proj in the checkpoint.
                    # Since we handle the experts below in expert_params_mapping,
                    # we need to skip here BEFORE we update the name, otherwise
                    # name will be updated to mlp.experts[0].gate_up_proj, which
                    # will then be updated below in expert_params_mapping
                    # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                    if ("mlp.experts." in name) and name not in params_dict:
                        continue
                    name = name.replace(weight_name, param_name)
                    name = _resolve_quark_fp8_block_scale_name(name, params_dict)
                    # Skip loading extra bias for GPTQ models.
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    maybe_executor_submit(
                        executor=executor,
                        futures=futures,
                        use_async=use_async_loading,
                        func=weight_loader,
                        func_args=(param, loaded_weight, shard_id),
                    )
                    loaded_params.add(name)
                    break
                else:
                    for mapping in expert_params_mapping:
                        param_name, weight_name, expert_id, shard_id = mapping
                        if weight_name not in name:
                            continue
                        name = name.replace(weight_name, param_name)
                        resolved = resolve_expert_param_name(name, params_dict)
                        if resolved is None:
                            continue
                        name = resolved
                        param = params_dict[name]
                        weight_loader = param.weight_loader
                        maybe_executor_submit(
                            executor=executor,
                            futures=futures,
                            use_async=use_async_loading,
                            func=weight_loader,
                            func_args=(
                                param,
                                loaded_weight,
                                name,
                            ),
                            func_kwargs={
                                "shard_id": shard_id,
                                "expert_id": expert_id,
                            },
                        )
                        loaded_params.add(name)
                        break
                    else:
                        # Skip loading extra bias for GPTQ models.
                        if name.endswith(".bias") and name not in params_dict:
                            continue
                        # The last PP stage also owns an embedding for its NextN draft.
                        if ".embed_tokens." in name and name not in params_dict:
                            continue
                        # Skip loading norm if not last rank in pipeline parallelism
                        if ".norm." in name and not self.pp_group.is_last_rank:
                            continue
                        if fuse_qkv_a_proj and (
                            "q_a_proj" in name or "kv_a_proj_with_mqa" in name
                        ):
                            # The caller may reuse its buffer while the half waits.
                            pending_qkv_a_proj[name] = loaded_weight.clone()
                            q_a_proj_name = (
                                name
                                if "q_a_proj" in name
                                else name.replace("kv_a_proj_with_mqa", "q_a_proj")
                            )
                            kv_a_proj_name = (
                                name
                                if "kv_a_proj_with_mqa" in name
                                else name.replace("q_a_proj", "kv_a_proj_with_mqa")
                            )

                            # When both q_a_proj and kv_a_proj_with_mqa has been cached, load the fused weight to parameter
                            if (
                                q_a_proj_name in pending_qkv_a_proj
                                and kv_a_proj_name in pending_qkv_a_proj
                            ):
                                q_a_proj_weight = pending_qkv_a_proj[q_a_proj_name]
                                kv_a_proj_weight = pending_qkv_a_proj[kv_a_proj_name]

                                fused_weight = fuse_qkv_a_proj_tensors(
                                    name,
                                    q_a=q_a_proj_weight,
                                    kv_a=kv_a_proj_weight,
                                    quant_config=self.quant_config,
                                )

                                param_name = (
                                    name.replace(
                                        "q_a_proj", "fused_qkv_a_proj_with_mqa"
                                    )
                                    if "q_a_proj" in name
                                    else name.replace(
                                        "kv_a_proj_with_mqa",
                                        "fused_qkv_a_proj_with_mqa",
                                    )
                                )
                                param_name = _resolve_quark_fp8_block_scale_name(
                                    param_name, params_dict
                                )
                                if param_name not in params_dict:
                                    logger.warning(
                                        f"{param_name} not found in params_dict."
                                    )
                                    pending_qkv_a_proj.pop(q_a_proj_name, None)
                                    pending_qkv_a_proj.pop(kv_a_proj_name, None)
                                    continue
                                param = params_dict[param_name]

                                weight_loader = getattr(
                                    param, "weight_loader", default_weight_loader
                                )
                                maybe_executor_submit(
                                    executor=executor,
                                    futures=futures,
                                    use_async=use_async_loading,
                                    func=weight_loader,
                                    func_args=(param, fused_weight),
                                )
                                loaded_params.add(param_name)
                                pending_qkv_a_proj.pop(q_a_proj_name)
                                pending_qkv_a_proj.pop(kv_a_proj_name)
                        else:
                            if (
                                "k_scale" in name or "v_scale" in name
                            ) and name not in params_dict:
                                # modelopt attn kv scale is named differently
                                for scale in ["k_scale", "v_scale"]:
                                    if scale in name:
                                        name = name.replace(
                                            f"{scale[0]}_proj", "attn_mqa"
                                        )
                                        break
                            name = _resolve_quark_fp8_block_scale_name(
                                name, params_dict
                            )
                            if name not in params_dict:
                                # modelopt ckpt contains not needed weights for MTP module:
                                # model.decoder.self_attn.attn_mqa.v_scale and
                                # model.decoder.self_attn.attn_mqa.k_scale
                                logger.warning(f"{name} not found in params_dict.")
                                continue
                            param = params_dict[name]
                            weight_loader = getattr(
                                param, "weight_loader", default_weight_loader
                            )
                            maybe_executor_submit(
                                executor=executor,
                                futures=futures,
                                use_async=use_async_loading,
                                func=weight_loader,
                                func_args=(param, loaded_weight),
                            )
                            loaded_params.add(name)

            if num_unused_expert_input_scale:
                log_info_on_rank0(
                    logger,
                    f"Skipped {num_unused_expert_input_scale} expert input_scale "
                    "tensors with no registered destination.",
                )

            # Wait for all tasks to complete and raise any exceptions.
            for future in concurrent.futures.as_completed(futures):
                future.result()

        self._check_loaded_weights(
            unloaded_params=set(params_dict) - loaded_params,
            unresolved_indexer_pairs=set(pending_indexer_wk),
        )
        self.post_load_weights(is_nextn=is_nextn, weight_names=weight_names)

    def _check_loaded_weights(
        self, unloaded_params: Set[str], unresolved_indexer_pairs: Set[str]
    ) -> None:
        """Inspect parameters that received no checkpoint tensor once loading ends.

        A parameter counts as loaded when any of its shards does. Models whose
        checkpoints must provide these tensors override this to raise.
        """
        if unresolved_indexer_pairs:
            logger.warning(
                "FP8 indexer weight/scale pairs never completed; these fused "
                "indexer projections were not loaded: %s",
                ", ".join(sorted(unresolved_indexer_pairs)),
            )

    def _get_pending_weight_halves(self) -> _PendingWeightHalves:
        # The mixin has no __init__ of its own, so the first load creates it.
        if not hasattr(self, "_pending_weight_halves"):
            self._pending_weight_halves = _PendingWeightHalves()
        return self._pending_weight_halves

    def discard_pending_weight_halves(self) -> List[str]:
        """Drop the halves still waiting for their pair and return their names.
        A weight update calls it before it loads, and when its session ends."""
        halves = self._get_pending_weight_halves()
        self._pending_weight_halves = _PendingWeightHalves()
        return sorted(
            [
                *halves.qkv_a_proj,
                *(
                    f"{module_name}.{suffix}"
                    for module_name, entry in halves.indexer_wk_weights_proj.items()
                    for suffix in entry
                ),
            ]
        )

    def _initialize_nextn_conf(self, is_nextn: bool) -> NextNConfig:
        """
        Initialize the nextn configuration.

        Raises:
            ValueError: If num_nextn_predict_layers is not in the config.
            AssertionError: If num_nextn_predict_layers is not equal to 1.
        """
        if not is_nextn:
            return NextNDisabledConfig()

        if not hasattr(self.config, "num_nextn_predict_layers"):
            raise ValueError("num_nextn_predict_layers is not in the config")

        num_nextn_layers = self.config.num_nextn_predict_layers
        assert num_nextn_layers == 1, "Only 1 nextn layer is supported"

        # compatible with old design
        nextn_layer_id = (
            0 if self.config.num_hidden_layers == 1 else self.config.num_hidden_layers
        )

        return NextNEnabledConfig(
            num_nextn_layers=num_nextn_layers,
            nextn_layer_id=nextn_layer_id,
            nextn_layer_prefix=f"model.layers.{nextn_layer_id}",
            nextn_spec_weight_names=[
                "shared_head.norm",
                "eh_proj",
                "enorm",
                "hnorm",
            ],
        )

    def post_load_weights(
        self,
        is_nextn: bool = False,
        weight_names: Optional[Iterable[str]] = None,
    ) -> None:
        """Post-process weights after loading.

        Handles kv_b_proj weight processing including:
        - AWQ dequantization
        - FP8/INT8 requantization and block-wise to tensor-wise conversion
        - Splitting weights into w_kc and w_vc components for MLA

        Args:
            is_nextn: Whether processing NextN weights
            weight_names: Optional list of loaded weight names to determine which layers to process
        """
        _refresh_indexer_x_projections(self.model, is_nextn)

        if is_nextn:
            layer_ids = [self.config.num_hidden_layers]
        else:
            if weight_names is None:
                layer_ids = range(self.model.start_layer, self.model.end_layer)
            else:
                layer_ids = set()
                for name in weight_names:
                    if "kv_b_proj" in name:
                        layer_id = int(name.split(".")[2])
                        if self.model.start_layer <= layer_id < self.model.end_layer:
                            layer_ids.add(layer_id)

        for layer_id in layer_ids:
            self_attn = (
                self.model.layers[layer_id].self_attn
                if not is_nextn
                else self.model.decoder.self_attn
            )

            if not hasattr(self_attn, "kv_b_proj"):
                continue

            if hasattr(self_attn.kv_b_proj, "qweight"):
                # awq compatible, dequantize the weight if supported
                awq_dequantize_f = awq_dequantize_func()
                if awq_dequantize_f is not None:
                    w = awq_dequantize_f(
                        self_attn.kv_b_proj.qweight,
                        self_attn.kv_b_proj.scales,
                        self_attn.kv_b_proj.qzeros,
                    ).T
                else:
                    raise ValueError(
                        "AWQ dequantize function is not supported for the current device"
                    )
            elif isinstance(
                self_attn.kv_b_proj.quant_method, CompressedTensorsLinearMethod
            ) and isinstance(self_attn.kv_b_proj.scheme, CompressedTensorsWNA16):
                # Still in the checkpoint layout: the kernel repack runs after
                # load_weights.
                w = self_attn.kv_b_proj.scheme.dequantize_weight(self_attn.kv_b_proj)
                # Once repacked it cannot be read back, so an online update's
                # post_load_weights could not rebuild w_kc/w_vc. Refuse updates
                # before they write any weight.
                self_attn.kv_b_proj._derived_weight_cache_error = (
                    "Online weight updates are not supported for compressed-"
                    "tensors WNA16 MLA checkpoints: the absorbed w_kc/w_vc "
                    "weights are built from kv_b_proj before its kernel repack "
                    "and cannot be rebuilt afterwards."
                )
            else:
                w = self_attn.kv_b_proj.weight

            # NOTE(HandH1998): Since `bmm_fp8` only supports per-tensor scale, we have to requantize `self_attn.kv_b_proj`.
            # This may affect the accuracy of fp8 model.
            # Fix deepseek v3 blockwise bmm by using deep_gemm
            use_deep_gemm_bmm = False

            # MXFP8 carries one e8m0 power-of-two scale per 32 input elements.
            # MLA absorption has no block-scaled bmm, so dequantize to bf16 up
            # front; the fp8 branches below then see an unquantized weight.
            mxfp8_scale = _mxfp8_weight_scale(self_attn.kv_b_proj, w)
            if mxfp8_scale is not None:
                w = dequant_mxfp8_weight(w, mxfp8_scale)

            if w.dtype in (
                torch.float8_e4m3fn,
                torch.float8_e4m3fnuz,
            ):
                weight_block_size = _resolve_layer_weight_block_size(
                    self_attn.kv_b_proj,
                    self.quant_config,
                )
                if weight_block_size is not None:
                    assert hasattr(self_attn.kv_b_proj, "weight_scale_inv") or hasattr(
                        self_attn.kv_b_proj, "weight_scale"
                    )
                    weight_scale = (
                        self_attn.kv_b_proj.weight_scale
                        if hasattr(self_attn.kv_b_proj, "weight_scale")
                        else self_attn.kv_b_proj.weight_scale_inv
                    )
                    format_ue8m0 = getattr(weight_scale, "format_ue8m0", False)
                    is_ue8m0_uint8 = format_ue8m0 and weight_scale.dtype == torch.uint8
                    if _is_fp8_fnuz and not is_ue8m0_uint8:
                        weight, weight_scale, _ = normalize_e4m3fn_to_e4m3fnuz(
                            weight=w,
                            weight_scale=weight_scale,
                            input_scale=None,
                        )
                    else:
                        weight = w

                    # In multiple weight loading scenarios (e.g. RL), we need to inverse the scale of the weights after the requantization happened at the first loading.
                    if is_ue8m0_uint8:
                        weight_scale = (weight_scale.to(torch.int32) << 23).view(
                            torch.float32
                        )
                    elif (
                        should_deepgemm_weight_requant_ue8m0(
                            weight_block_size=weight_block_size
                        )
                        and format_ue8m0
                    ):
                        weight_scale = inverse_transform_scale_ue8m0(
                            weight_scale, mn=weight.shape[-2]
                        )

                    if (
                        (_is_cuda or _is_musa or _is_xpu)
                        and weight_block_size[0] == 128
                        and weight_block_size[1] == 128
                    ):
                        if (
                            deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
                            and (_is_musa or current_arch().is_sm(9))
                            and envs.SGLANG_USE_DEEPGEMM_BMM.get()
                        ):
                            block_scale = weight_scale
                            use_deep_gemm_bmm = True
                        else:
                            w = block_quant_dequant(
                                weight,
                                weight_scale,
                                weight_block_size,
                                torch.bfloat16,
                            )
                    else:
                        w, scale = block_quant_to_tensor_quant(
                            weight, weight_scale, weight_block_size
                        )
                        self_attn.w_scale = scale
                else:
                    if _is_fp8_fnuz:
                        weight, weight_scale, _ = normalize_e4m3fn_to_e4m3fnuz(
                            weight=w,
                            weight_scale=self_attn.kv_b_proj.weight_scale,
                            input_scale=None,
                        )
                    else:
                        weight = w
                        weight_scale = self_attn.kv_b_proj.weight_scale
                        # Per-channel scale is 1D [out]; reshape to [out, 1] so it
                        # broadcasts correctly against weight [out, in].
                        if weight_scale.dim() == 1:
                            weight_scale = weight_scale.view(-1, 1)

                    if _is_sail:
                        # dequant channel-wise fp8 to bf16
                        w = w.to(torch.bfloat16) * weight_scale.to(torch.bfloat16)
                    else:
                        w, scale = channel_quant_to_tensor_quant(weight, weight_scale)
                        self_attn.w_scale = scale

            if w.dtype == torch.int8:
                weight_block_size = (
                    self.quant_config.weight_block_size
                    if self.quant_config is not None
                    else None
                )
                if weight_block_size is not None:
                    # block-wise int8 need it
                    assert hasattr(self_attn.kv_b_proj, "weight_scale_inv")
                    weight = w
                    weight_scale = self_attn.kv_b_proj.weight_scale_inv
                    w = int8_block_dequant(weight, weight_scale, weight_block_size).to(
                        torch.bfloat16
                    )
                else:
                    # channel-wise int8 need it
                    w = w.to(torch.bfloat16) * self_attn.kv_b_proj.weight_scale.to(
                        torch.bfloat16
                    )

            # GLM ships kv_b_proj as bf16, which falls back to torch.bmm. Quantize to
            # per-tensor e4m3fn (not fnuz) to match forward_mla_rocm's dtype gate.
            if (
                _use_aiter_gfx95
                and self.config.architectures
                and self.config.architectures[0] == "GlmMoeDsaForCausalLM"
                and w.dtype == torch.bfloat16
            ):
                w, self_attn.w_scale = input_to_float8(w, dtype=torch.float8_e4m3fn)

            w_kc, w_vc = w.unflatten(
                0, (-1, self_attn.qk_nope_head_dim + self_attn.v_head_dim)
            ).split([self_attn.qk_nope_head_dim, self_attn.v_head_dim], dim=1)

            if (
                _use_aiter_gfx95
                and self.quant_config is not None
                and self.quant_config.get_name() == "quark"
                and self.config.architectures
                and self.config.architectures[0]
                == "DeepseekV3ForCausalLM"  # Avoid processing other models like GlmMoeDsaForCausalLM
                and w.dtype not in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
            ):
                w_kc, self_attn.w_scale_k, w_vc, self_attn.w_scale_v = (
                    quark_post_load_weights(self_attn, w, "mxfp4")
                )

            if not use_deep_gemm_bmm:
                self_attn.w_kc = bind_or_assign(
                    self_attn.w_kc, w_kc.transpose(1, 2).contiguous().transpose(1, 2)
                )
                w_vc = w_vc.contiguous().transpose(1, 2)
                if _is_npu:
                    w_vc = w_vc.contiguous()
                self_attn.w_vc = bind_or_assign(self_attn.w_vc, w_vc)
                if (
                    hasattr(self_attn.kv_b_proj, "weight_scale")
                    and self_attn.w_scale is None
                ):
                    self_attn.w_scale = bind_or_assign(
                        self_attn.w_scale, self_attn.kv_b_proj.weight_scale
                    )
                    if _is_hip:
                        self_attn.w_scale *= 2.0
                # XXX (MUSA): Remove this after adding FP8 support in bmm kernel on MUSA
                if _is_musa and w.dtype == torch.float8_e4m3fn:
                    self_attn.w_kc = (
                        self_attn.w_kc.to(torch.bfloat16) * self_attn.w_scale
                    )
                    self_attn.w_vc = (
                        self_attn.w_vc.to(torch.bfloat16) * self_attn.w_scale
                    )
                # gfx942 absorbs V with torch.bmm, which needs bf16: keep the
                # dequantized FP8 w_vc instead of rebuilding it on every call.
                if (
                    _is_gfx942_supported
                    and self_attn.w_vc.dtype == torch.float8_e4m3fnuz
                ):
                    self_attn.w_vc_bf16 = bind_or_assign(
                        self_attn.w_vc_bf16,
                        self_attn.w_vc.to(torch.bfloat16) * self_attn.w_scale,
                    )
            else:
                num_tiles_k = self_attn.qk_nope_head_dim // weight_block_size[1]
                num_tiles_n = self_attn.v_head_dim // weight_block_size[0]
                ws_kc, ws_vc = block_scale.unflatten(
                    0, (-1, (num_tiles_k + num_tiles_n))
                ).split([num_tiles_k, num_tiles_n], dim=1)
                self_attn.w_scale_k = bind_or_assign(
                    self_attn.w_scale_k, ws_kc.transpose(1, 2).contiguous()
                )
                self_attn.w_scale_v = bind_or_assign(
                    self_attn.w_scale_v, ws_vc.contiguous()
                )
                self_attn.w_kc = bind_or_assign(
                    self_attn.w_kc, w_kc.transpose(1, 2).contiguous()
                )
                self_attn.w_vc = bind_or_assign(self_attn.w_vc, w_vc.contiguous())
                self_attn.use_deep_gemm_bmm = True

    @classmethod
    def generate_weight_name_filter(cls, logical_experts_map: Dict[int, List[int]]):
        """
        Generates a filter function that tests whether the (layer_id, expert_id)
        indicated by a param name lies in the `logical_experts` map
        Args:
            logical_experts_map: a map of layer_id to expert_ids, specifying a list of expert_ids by a specific layer_id.

        Returns:
            A function (name: str) -> bool
        """
        import re

        # Regex pattern to extract layer_id and expert_id from weight name
        pattern = re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.")

        def weight_name_filter(name: str) -> bool:
            match = pattern.search(name)
            if match:
                layer_id, expert = int(match.group(1)), int(match.group(2))
                # First check if layer_id exists, then check if expert is in the list
                return (
                    layer_id in logical_experts_map
                    and expert in logical_experts_map[layer_id]
                )
            return False

        return weight_name_filter

    def _maybe_quant_weights_to_fp8_ue8m0(
        self,
        weights,
        attn_quant_modules,
        nextn_conf: NextNConfig,
    ):
        """Optionally quantize weights to FP8 UE8M0 format for DeepSeek nvfp4 checkpoints.

        Args:
            weights: Iterable of (name, tensor) weight pairs
            attn_quant_modules: List of attention module names to quantize
            nextn_conf: NextN configuration

        Returns:
            Original weights iterator if no quantization needed,
            otherwise list of (name, tensor) pairs with quantized weights
        """
        weight_block_size = [128, 128]
        partial_names = []

        match nextn_conf:
            case NextNEnabledConfig(nextn_layer_id=layer_id):
                if envs.SGLANG_NVFP4_CKPT_FP8_GEMM_IN_ATTN.get():
                    for stem in attn_quant_modules:
                        partial_names.append(
                            f"model.layers.{layer_id}.self_attn.{stem}"
                        )

                if enable_nextn_moe_bf16_cast_to_fp8(self.quant_config):
                    expert_sub_names = ["shared_experts"] + [
                        f"experts.{i}" for i in range(self.config.n_routed_experts)
                    ]
                    for expert_sub_name in expert_sub_names:
                        for stem in ["gate_proj", "up_proj", "down_proj"]:
                            partial_names.append(
                                f"model.layers.{layer_id}.mlp.{expert_sub_name}.{stem}"
                            )

            case NextNDisabledConfig():
                if envs.SGLANG_NVFP4_CKPT_FP8_GEMM_IN_ATTN.get():
                    for layer_id in range(self.config.num_hidden_layers):
                        for stem in attn_quant_modules:
                            partial_names.append(
                                f"model.layers.{layer_id}.self_attn.{stem}"
                            )

        # Early return if no quantization needed - avoid materializing all weights into memory
        if not partial_names:
            return weights

        # Only materialize weights dict when quantization is actually needed
        weights_dict = dict(weights)

        for partial_name in tqdm.tqdm(partial_names, desc="quant weights to fp8 ue8m0"):
            original_weight = weights_dict[f"{partial_name}.weight"]
            out_w, out_s = quant_weight_ue8m0(
                original_weight, weight_block_size=weight_block_size
            )
            weights_dict[f"{partial_name}.weight"] = out_w
            weights_dict[f"{partial_name}.weight_scale_inv"] = out_s

        if isinstance(
            nextn_conf, NextNEnabledConfig
        ) and enable_nextn_moe_bf16_cast_to_fp8(self.quant_config):
            self._mark_nextn_moe_weights_as_ue8m0()

        return list(weights_dict.items())

    def _mark_nextn_moe_weights_as_ue8m0(self):
        """Mark NextN MoE weight scales as UE8M0 format to avoid requantization."""
        experts = self.model.decoder.mlp.experts
        w13_scale = (
            experts.w13_weight_scale_inv
            if hasattr(experts, "w13_weight_scale_inv")
            else experts.w13_weight_scale
        )
        w2_scale = (
            experts.w2_weight_scale_inv
            if hasattr(experts, "w2_weight_scale_inv")
            else experts.w2_weight_scale
        )
        w13_scale.format_ue8m0 = True
        w2_scale.format_ue8m0 = True
