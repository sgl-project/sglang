# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
import os
from collections import defaultdict
from collections.abc import Callable, Hashable, Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from typing import Any, ClassVar

import msgspec
import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import load_file
from torch.distributed.tensor import DTensor

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.sample.lora import (
    LoRAAdapterRequest,
    parse_lora_paths,
)
from sglang.multimodal_gen.runtime.breakable_cuda_graph.replay_token import (
    set_request_lora_graph_key,
)
from sglang.multimodal_gen.runtime.cache.conditioning import (
    invalidate_conditioning_caches,
)
from sglang.multimodal_gen.runtime.distributed import (
    get_local_torch_device,
    get_replica_group,
)
from sglang.multimodal_gen.runtime.layers.lora.linear import (
    BaseLayerWithLoRA,
    replace_submodule,
    wrap_with_lora_layer,
)
from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping
from sglang.multimodal_gen.runtime.loader.weights.hub import maybe_download_lora
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    is_layerwise_offloaded_module,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.writeback import (
    bind_layerwise_lora_views,
    refresh_layerwise_targets,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.weight_snapshot import (
    restore_weight_snapshot,
    weight_snapshot,
)
from sglang.multimodal_gen.runtime.models.dits.base import BaseDiT
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.lora.format_adapter import (
    normalize_lora_state_dict,
)
from sglang.multimodal_gen.runtime.pipelines_core.lora.lora_merge_cache import (
    LoraMergeCache,
    lora_merge_cache_key,
)
from sglang.multimodal_gen.runtime.pipelines_core.lora.peft_adapter import (
    get_peft_lora_alpha,
    load_peft_config,
    scale_fused_sections,
)
from sglang.multimodal_gen.runtime.pipelines_core.lora.request_adapters import (
    RequestLoRARegistry,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import LORA_MERGE_MODES, ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

# to avoid deadlocks when forking
os.environ["TOKENIZERS_PARALLELISM"] = "false"

logger = init_logger(__name__)

# Request LoRA state after a failed switch: the next batch re-applies its own.
_REQUEST_LORA_UNKNOWN = object()


class _ModuleLoRAUpdate(msgspec.Struct, frozen=True):
    module_name: str
    lora_layers: dict[str, BaseLayerWithLoRA]
    nicknames: list[str]
    paths: list[str | None]
    strengths: list[float]
    merge_weights: bool
    adapter_updated: bool
    adapter_identities: tuple[tuple[str, int | None, int | None], ...]


# merge_mode "auto" keeps an adapter unmerged when merging it into the base
# weights would round away more than this share of its update (by norm), i.e.
# when the merge would destroy most of it. Distilled LoRAs sit below a BF16 ulp
# of the weights (MiniMax-H3 Turbo loses 75%); style LoRAs keep most of theirs
# (Wan Arcane-Jinx loses 14%, a Z-Image anime LoRA 31%) and would pay the
# dynamic path's cost, up to +50% per step on small models, for little
AUTO_MERGE_MAX_ROUNDING_LOSS = 0.5


def _has_lora_pair(adapter: dict[str, torch.Tensor], name: str) -> bool:
    return name + ".lora_A" in adapter and name + ".lora_B" in adapter


def _same_tensor_view(
    installed: torch.Tensor | None, expected: torch.Tensor | None
) -> bool:
    if installed is None or expected is None:
        return installed is expected
    installed_data = installed.data
    expected_data = expected.data
    if type(installed_data) is not type(expected_data):
        return False
    if (
        installed_data.shape != expected_data.shape
        or installed_data.dtype != expected_data.dtype
        or installed_data.device != expected_data.device
    ):
        return False
    if isinstance(expected_data, DTensor):
        return installed_data is expected_data
    return (
        installed_data.stride() == expected_data.stride()
        and installed_data.data_ptr() == expected_data.data_ptr()
    )


def _read_adapter_metadata(path: str) -> dict[str, str]:
    """Short safetensors metadata entries (e.g. IC-LoRA `reference_downscale_factor`)."""
    try:
        with safe_open(path, framework="pt") as f:
            metadata = f.metadata() or {}
    except Exception:
        return {}
    return {k: v for k, v in metadata.items() if len(v) <= 256}  # drops license text


def merge_rounding_loss(lora_layers: dict) -> float | None:
    """Share of the attached LoRA update (by norm) that merging it into the
    layers' weight dtype would round away; None when nothing can be measured."""
    lost = total = 0.0
    for layer in lora_layers.values():
        norms = layer.merge_rounding_norms()
        if norms is not None:
            lost += norms[0]
            total += norms[1]
    if dist.is_initialized():
        group = get_replica_group()
        if group.world_size > 1:
            totals = torch.tensor([lost, total], dtype=torch.float64, device="cpu")
            dist.all_reduce(totals, op=dist.ReduceOp.SUM, group=group.cpu_group)
            lost, total = float(totals[0].item()), float(totals[1].item())
    return (lost / total) ** 0.5 if total > 0 else None


def _swap_peft_swiglu_fc1_lora_b(
    source_name: str, target_name: str, weight: torch.Tensor
) -> torch.Tensor:
    # Only the PEFT -> native H3 FFN rewrite: ff.net.0.proj [value; gate]
    # onto mlp.fc1 [gate; value]. Native fused mlp.fc1 and other models'
    # ff.net.0.proj (e.g. Flux) must not match.
    if (
        weight.dim() != 2
        or ".ff.net.0.proj.lora_B" not in source_name
        or not target_name.endswith(".mlp.fc1.lora_B")
    ):
        return weight
    value, gate = weight.chunk(2, dim=0)
    return torch.cat([gate, value], dim=0)


def _swap_diffusers_flux3_norm_out_lora_b(
    source_name: str, target_name: str, weight: torch.Tensor
) -> torch.Tensor:
    # diffusers' FLUX.3 norm_out emits [scale; shift], the native final-layer
    # adaLN [shift; scale] (convert_flux3_transformer_checkpoint_to_diffusers).
    if (
        weight.dim() != 2
        or not source_name.endswith("norm_out.linear.lora_B")
        or not target_name.endswith("final_layer.image.adaLN_modulation.1.lora_B")
    ):
        return weight
    scale, shift = weight.chunk(2, dim=0)
    return torch.cat([shift, scale], dim=0)


def resolve_lora_target_name(
    param_names_mapping_fn, name: str, lora_target_names: set[str] | None
) -> tuple[str, Any, Any]:
    """Map a LoRA weight name onto a layer this DiT has.

    A mapping may end on an alias the DiT lacks, e.g. split to_q/to_k/to_v
    weights routed to a fused QKV layer that only quantized builds create; keep
    the incoming name when that layer exists instead.
    """
    target = param_names_mapping_fn(name)
    if (
        lora_target_names
        and target[0] not in lora_target_names
        and name in lora_target_names
    ):
        return name, None, None
    return target


def stack_or_compose_fused_lora(
    a_list: list[torch.Tensor],
    b_list: list[torch.Tensor],
    adapter_alpha: int | None,
) -> tuple[torch.Tensor, torch.Tensor, int | None]:
    """Equal sections stay 3D-stacked; GQA sections become one 2D pair."""
    if len({t.shape for t in a_list}) == 1 and len({t.shape for t in b_list}) == 1:
        return torch.stack(a_list), torch.stack(b_list), None
    ranks = [a.shape[0] for a in a_list]
    outs = [b.shape[0] for b in b_list]
    a_2d = torch.cat(a_list, dim=0)
    b_2d = b_list[0].new_zeros(sum(outs), sum(ranks))
    row = col = 0
    for a, b, rank, out in zip(a_list, b_list, ranks, outs):
        scale = 1.0 if adapter_alpha is None else adapter_alpha / rank
        b_2d[row : row + out, col : col + rank] = (
            b if scale == 1.0 else (b.float() * scale).to(dtype=b.dtype)
        )
        row += out
        col += rank
    return a_2d, b_2d, a_2d.shape[0]


def _store_fused_lora_groups(
    adapter: dict[str, torch.Tensor],
    to_merge_params: dict[Hashable, dict[Any, Any]],
    adapter_alpha: int | None,
    device: torch.device | str,
    fused_num_sections: Mapping[str, int] | None = None,
    section_out_sizes: Callable[[str], list[int] | None] | None = None,
) -> None:
    """Write deferred fused lora_A/B groups into the adapter dict.

    A LoRA that trains only some sections of a fused layer (e.g. only `to_q` of
    a fused QKV) gets zero A/B for the rest, so those sections keep their base
    weights.
    """
    for a_key, a_parts in list(to_merge_params.items()):
        if not str(a_key).endswith(".lora_A"):
            continue
        base = str(a_key)[: -len(".lora_A")]
        b_key = f"{base}.lora_B"
        b_parts = to_merge_params.get(b_key)
        if b_parts is None or set(a_parts) != set(b_parts):
            continue
        n = (fused_num_sections or {}).get(base, max(a_parts) + 1)
        missing = [i for i in range(n) if i not in a_parts]
        if missing:
            out_sizes = section_out_sizes(base) if section_out_sizes else None
            if out_sizes is None or len(out_sizes) != n:
                logger.warning(
                    "Skipping LoRA for fused layer %s: it covers sections %s of %d "
                    "and the missing sections' sizes are unknown",
                    base,
                    sorted(a_parts),
                    n,
                )
                continue
            ref_a = next(iter(a_parts.values()))
            ref_b = next(iter(b_parts.values()))
            a_parts, b_parts = dict(a_parts), dict(b_parts)
            for i in missing:
                a_parts[i] = ref_a.new_zeros(ref_a.shape)
                b_parts[i] = ref_b.new_zeros(out_sizes[i], ref_a.shape[0])
        a_list = [a_parts[i] for i in range(n)]
        b_list = [b_parts[i] for i in range(n)]
        scaled_b = scale_fused_sections(
            a_parts,
            b_parts,
            to_merge_params.get(f"{base}.alpha", {}),
            adapter_alpha,
        )
        a, b, fused_alpha = stack_or_compose_fused_lora(
            a_list, scaled_b or b_list, None if scaled_b else adapter_alpha
        )
        if scaled_b:
            fused_alpha = a.shape[-2]
        adapter[str(a_key)] = a.to(device)
        adapter[b_key] = b.to(device)
        if fused_alpha is not None:
            adapter[f"{base}.alpha"] = torch.tensor(float(fused_alpha), device=device)


def map_lora_state_dict_to_dit(
    lora_state_dict: dict[str, torch.Tensor],
    param_names_mapping_fn,
    lora_param_names_mapping_fn,
    lora_alpha: float | None,
    device: torch.device | str,
    *,
    section_out_sizes: Callable[[str], list[int] | None] | None = None,
    lora_target_names: set[str] | None = None,
) -> dict[str, torch.Tensor]:
    """Rename a normalized LoRA state dict to the DiT's LoRA layer names.

    Returns ``{"<layer>.lora_A": A, "<layer>.lora_B": B, ...}``; a layer gets
    the adapter only when both of its keys are present. Shared by
    ``load_lora_adapter`` and the Hub LoRA coverage test.
    """
    new_adapter: dict[str, torch.Tensor] = {}
    to_merge_params: defaultdict[Hashable, dict[Any, Any]] = defaultdict(dict)
    fused_num_sections: dict[str, int] = {}
    for name, weight in lora_state_dict.items():
        name = name.replace("diffusion_model.", "")
        name = name.removesuffix(".weight")
        source_name = name
        # misc-format -> HF-format
        name, _, _ = lora_param_names_mapping_fn(name)
        # HF-format (LoRA) -> SGLang-dit-format
        target_name, merge_index, num_params_to_merge = resolve_lora_target_name(
            param_names_mapping_fn, name, lora_target_names
        )
        # for fuse B(out_dim, r) @ A(r, in_dim) -> (N, out_dim, r) @ (N, r, in_dim)
        # see param mapping in HunyuanVideoArchConfig
        if merge_index is not None:
            to_merge_params[target_name][merge_index] = weight
            # A/B/alpha of one fused layer are laid out together (GQA B cannot stack).
            if target_name.endswith((".lora_A", ".lora_B", ".alpha")):
                fused_num_sections[target_name.rsplit(".", 1)[0]] = num_params_to_merge
                continue
            if len(to_merge_params[target_name]) == num_params_to_merge:
                sorted_tensors = [
                    to_merge_params[target_name][i] for i in range(num_params_to_merge)
                ]
                # Use stack instead of cat because it needs to be compatible with TP.
                weight = torch.stack(sorted_tensors, dim=0)
                del to_merge_params[target_name]
            else:
                continue

        weight = _swap_peft_swiglu_fc1_lora_b(name, target_name, weight)
        weight = _swap_diffusers_flux3_norm_out_lora_b(source_name, target_name, weight)
        if target_name in new_adapter:
            raise ValueError(
                f"Dit target weight name {target_name} already exists in the adapter"
            )
        new_adapter[target_name] = weight.to(device)

    _store_fused_lora_groups(
        new_adapter,
        to_merge_params,
        lora_alpha,
        device,
        fused_num_sections=fused_num_sections,
        section_out_sizes=section_out_sizes,
    )
    return new_adapter


def strip_diffusers_transformer_prefix(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Drop the ``transformer.`` that diffusers ``save_lora_weights`` puts on every
    DiT key. Mixed-component files keep their keys."""
    prefix = "transformer."
    if state_dict and all(key.startswith(prefix) for key in state_dict):
        return {key[len(prefix) :]: value for key, value in state_dict.items()}
    return state_dict


class LoRAPipeline(ComposedPipelineBase):
    """
    Pipeline that supports injecting LoRA adapters into the diffusion transformer.
    """

    # Type annotations for instance attributes (initialized in __init__)
    # [lora_nickname][target_LoRA_weight_name_in_SGLang_dit] = weight
    # e.g., [jinx][transformer_blocks.0.attn.to_v.lora_A]
    lora_adapters: dict[str, dict[str, torch.Tensor]]
    loaded_adapter_paths: dict[str, str]  # nickname -> lora_path
    loaded_adapter_files: dict[str, str]  # nickname -> resolved local file
    loaded_adapter_configs: dict[str, dict]  # nickname -> PEFT config at load
    # nickname -> (size, mtime_ns) of the file at load
    loaded_adapter_fingerprints: dict[str, tuple[int, int]]
    loaded_adapter_alphas: dict[str, int | None]
    # nickname -> adapter_config lora_alpha
    # Track current adapter per module: {"transformer": "high_lora", "transformer_2": "low_lora"}
    cur_adapter_name: dict[str, str]
    cur_adapter_path: dict[str, str]
    cur_adapter_strength: dict[str, float]  # Track current strength per module
    cur_adapter_config: dict[str, tuple[list[str], list[float]]]
    # [dit_layer_name] = wrapped_lora_layer
    lora_layers: dict[str, BaseLayerWithLoRA]
    lora_layers_critic: dict[str, BaseLayerWithLoRA]
    lora_layers_transformer_2: dict[str, BaseLayerWithLoRA]
    server_args: ServerArgs
    exclude_lora_layers: list[str]
    device: torch.device
    lora_target_modules: list[str] | None
    lora_path: str | None
    lora_nickname: str
    lora_rank: int | None
    lora_alpha: int | None
    lora_initialized: bool
    # Track merge status per module: {"transformer": True, "transformer_2": False}
    is_lora_merged: dict[str, bool]
    # nickname -> short safetensors metadata (e.g. IC-LoRA reference_downscale_factor);
    # replaced, never mutated in place, so the class default stays empty
    loaded_adapter_metadata: dict[str, dict[str, str]] = {}
    # Valid target values for set_lora (class constant, immutable)
    VALID_TARGETS: list[str] = ["all", "transformer", "transformer_2", "critic"]
    # False for pipelines that switch adapters between their own stages.
    supports_request_lora: ClassVar[bool] = True
    # Adapters the layers carry for the current batch; None is the server's own.
    _request_lora: tuple[LoRAAdapterRequest, ...] | None = None
    _request_nicknames: tuple[str, ...] = ()
    # module -> the request adapters' nicknames; replaced, never mutated in place
    _request_module_nicknames: dict[str, tuple[str, ...]] = {}

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # Initialize all mutable instance attributes to avoid sharing across instances
        self.lora_adapters = defaultdict(dict)
        self.loaded_adapter_paths = {}
        self.loaded_adapter_files = {}
        self.loaded_adapter_configs = {}
        self.loaded_adapter_fingerprints = {}
        self.loaded_adapter_alphas = {}
        self.cur_adapter_name = {}
        self.cur_adapter_path = {}
        self.cur_adapter_strength = {}
        # Track full LoRA config: {module_name: (nickname_list, strength_list)}
        self.cur_adapter_config = {}
        self._applied_adapter_identity_store: dict[
            str, tuple[tuple[str, int | None, int | None], ...]
        ] = {}
        self.lora_layers = {}
        self.lora_layers_critic = {}
        self.lora_layers_transformer_2 = {}
        self.is_lora_merged = {}
        # merge_mode "auto": rounding loss per (module, paths, strengths, alphas)
        self.auto_merge_rounding_loss = {}
        self.lora_initialized = False
        self.lora_rank = None
        self.lora_alpha = None
        self.lora_path = None
        self.lora_nickname = "default"

        self.device = get_local_torch_device()
        self.exclude_lora_layers = (
            self.server_args.pipeline_config.dit_config.arch_config.exclude_lora_layers
        )
        self.lora_target_modules = self.server_args.lora_target_modules
        self.lora_path = self.server_args.lora_path
        self.lora_nickname = self.server_args.lora_nickname
        self._request_registry = RequestLoRARegistry(
            parse_lora_paths(self.server_args.lora_paths),
            self.server_args.max_device_loras,
            allow_unregistered_paths=self.server_args.allow_request_lora_paths,
        )
        # Each LoRA layer's own state, recorded while request adapters replace it.
        self._server_lora_state: list[tuple[BaseLayerWithLoRA, tuple]] = []
        if self.lora_path is not None:
            self.convert_to_lora_layers()
            self.set_lora(
                self.lora_nickname,
                self.lora_path,
                strength=self.server_args.lora_scale,  # type: ignore
                lora_alpha=self.server_args.lora_alpha,
                cache_merged=True,
            )  # type: ignore

    def is_target_layer(self, module_name: str) -> bool:
        if getattr(self, "lora_target_modules", None) is None:
            return True
        return any(
            target_name in module_name for target_name in self.lora_target_modules
        )

    def _get_target_lora_layers(
        self, target: str
    ) -> tuple[list[tuple[str, dict[str, BaseLayerWithLoRA]]], str | None]:
        """
        Return a list of (module_name, lora_layers_dict) based on the target.

        Args:
            target: One of "all", "transformer", "transformer_2", "critic".

        Returns:
            A tuple of (result, error_message):
            - result: List of tuples (module_name, lora_layers_dict) to operate on.
            - error_message: Error description if target is invalid or module doesn't exist, None otherwise.
        """
        if target == "all":
            result: list[tuple[str, dict[str, BaseLayerWithLoRA]]] = [
                ("transformer", self.lora_layers)
            ]
            if self.lora_layers_transformer_2:
                result.append(("transformer_2", self.lora_layers_transformer_2))
            if self.lora_layers_critic:
                result.append(("critic", self.lora_layers_critic))
            return result, None
        elif target == "transformer":
            return [("transformer", self.lora_layers)], None
        elif target == "transformer_2":
            if not self.lora_layers_transformer_2:
                return [], "transformer_2 does not exist in this pipeline"
            return [("transformer_2", self.lora_layers_transformer_2)], None
        elif target == "critic":
            if not self.lora_layers_critic:
                return (
                    [],
                    "critic (fake_score_transformer) does not exist in this pipeline",
                )
            return [("critic", self.lora_layers_critic)], None
        else:
            return [], f"Invalid target: {target}. Valid targets: {self.VALID_TARGETS}"

    def _lora_module(self, name: str):
        """Look up a module by LoRA target name ("critic" is fake_score_transformer)."""
        if name == "critic":
            name = "fake_score_transformer"
        return self.modules.get(name)

    def _fused_section_out_sizes(self, base: str) -> list[int] | None:
        """Full (unsharded) output size of each section of a fused DiT layer."""
        try:
            layer = self.modules["transformer"].get_submodule(base)
        except AttributeError:
            return None
        sizes = getattr(getattr(layer, "base_layer", layer), "output_sizes", None)
        return list(sizes) if sizes else None

    def _weight_update_context(
        self,
        target_modules: list[tuple[str, dict[str, BaseLayerWithLoRA]]],
    ):
        """Skip disable_offload for layerwise modules while still restoring snapshots."""
        non_layerwise = [
            (module_name, layers)
            for module_name, layers in target_modules
            if not is_layerwise_offloaded_module(self._lora_module(module_name))
        ]
        if not non_layerwise:
            return nullcontext()
        return self._temporarily_disable_offload(target_modules=non_layerwise)

    @contextmanager
    def _temporarily_disable_offload(
        self,
        target_modules: list[tuple[str, dict[str, BaseLayerWithLoRA]]] | None = None,
        target: str | None = None,
        use_module_names_only: bool = False,
    ):
        """
        Context manager to temporarily disable layerwise offload for the given modules.

        Args:
            target_modules: List of (module_name, lora_layers_dict) tuples. If None, will be determined from target.
            target: Target string ("all", "transformer", etc.). Used if target_modules is None.
            use_module_names_only: If True, determine module names directly from target without requiring
                                   LoRA initialization. Used for convert_to_lora_layers scenario.

        Yields:
            List of modules that had offload disabled.
        """
        module_names = []
        if target_modules is not None:
            # Extract module names from target_modules
            module_names = [module_name for module_name, _ in target_modules]
        elif target is not None:
            if use_module_names_only:
                if target == "all":
                    module_names = ["transformer", "transformer_2", "critic"]
                elif target in ["transformer", "transformer_2", "critic"]:
                    module_names = [target]
            else:
                target_modules, _ = self._get_target_lora_layers(target)
                if target_modules:
                    module_names = [module_name for module_name, _ in target_modules]
        else:
            yield []
            return

        if not module_names:
            yield []
            return

        # Record every target, including coarse component offload, so the
        # planner preserves full-weight materialization if it picks layerwise.
        residency_manager = (
            self.component_residency_manager
            if isinstance(self, ComposedPipelineBase)
            else None
        )
        residency_transition = (
            residency_manager.full_weight_transition(module_names)
            if residency_manager is not None
            else nullcontext()
        )
        with residency_transition:
            current_platform.synchronize()
            current_platform.empty_cache()

            offload_disabled_modules = []
            try:
                for module_name in module_names:
                    module = self._lora_module(module_name)
                    if isinstance(module, torch.nn.Module):
                        restore_weight_snapshot(module)
                    if module is not None and is_layerwise_offloaded_module(module):
                        module.disable_offload()
                        offload_disabled_modules.append(module)
                yield offload_disabled_modules
            finally:
                # Re-enable layerwise offload: sync weights to CPU and restore hooks
                for module in offload_disabled_modules:
                    module.enable_offload()

    def _needs_lora_weight_update_context(
        self,
        target_modules: list[tuple[str, dict[str, BaseLayerWithLoRA]]],
        merge_weights_by_module: dict[str, bool],
    ) -> bool:
        for module_name, lora_layers_dict in target_modules:
            module = self._lora_module(module_name)
            if module is not None and is_layerwise_offloaded_module(module):
                continue
            if merge_weights_by_module[module_name]:
                return True
            if any(layer.merged for layer in lora_layers_dict.values()):
                return True
            if (
                isinstance(module, torch.nn.Module)
                and weight_snapshot(module) is not None
            ):
                return True
        return False

    def convert_module_lora_layers(
        self,
        module: torch.nn.Module,
        module_name: str,
        target_lora_layers: dict[str, BaseLayerWithLoRA],
        check_exclude: bool = True,
    ) -> int:
        """
        Convert layers in a module to LoRA layers.

        Args:
            module: The module to convert.
            module_name: The name of the module (for replace_submodule).
            target_lora_layers: The dictionary to store the converted LoRA layers.
            check_exclude: Whether to check the exclude_lora_layers list.

        Returns:
            The number of layers converted.
        """
        # Wrapping renames `proj.weight` -> `proj.base_layer.weight`; restore any
        # live component snapshot first so its parameter keys still match, without
        # disabling layerwise offload managers.
        if isinstance(module, torch.nn.Module):
            restore_weight_snapshot(module)
        converted_count = 0
        for name, layer in module.named_modules():
            if not self.is_target_layer(name):
                continue

            if check_exclude:
                excluded = any(
                    exclude_layer in name for exclude_layer in self.exclude_lora_layers
                )
                if excluded:
                    continue

            lora_layer = wrap_with_lora_layer(
                layer,
                lora_rank=self.lora_rank,
                lora_alpha=self.lora_alpha,
            )
            if lora_layer is not None:
                target_lora_layers[name] = lora_layer
                replace_submodule(self.modules[module_name], name, lora_layer)
                converted_count += 1

        if converted_count and is_layerwise_offloaded_module(module):
            refresh_layerwise_targets(module)
            bound = bind_layerwise_lora_views(module)
            logger.info(
                "Layerwise LoRA bind: %d/%d layers have a CPU view after wrap",
                bound,
                converted_count,
            )

        return converted_count

    def _reject_lora_on_packed_weights(self) -> None:
        """Fail before any layer is replaced if a target has no plain weight.

        ``BaseLayerWithLoRA`` reads ``base_layer.weight``, which a
        weight-packing quantization (GGUF) does not expose -- it registers
        ``qweight``. Checking up front keeps a rejected request from leaving the
        model half converted, and covers the dynamic ``set_lora`` API as well as
        a startup ``--lora-path``.
        """
        for module_name in ("transformer", "transformer_2", "fake_score_transformer"):
            module = self.modules.get(module_name)
            if module is None:
                continue
            for name, layer in module.named_modules():
                if not self.is_target_layer(name):
                    continue
                params = dict(layer.named_parameters(recurse=False))
                if "weight" not in params and "qweight" in params:
                    raise ValueError(
                        f"LoRA is not supported on {module_name}.{name}: its "
                        "weights are stored packed (GGUF), which an adapter "
                        "cannot be merged into or applied alongside. Serve the "
                        "unquantized checkpoint to use LoRA."
                    )

    def convert_to_lora_layers(self) -> None:
        """Wrap target layers without copying or retaining their base weights."""
        if self.lora_initialized:
            return
        self._reject_lora_on_packed_weights()
        self.lora_initialized = True

        # Convert transformer
        converted_count = self.convert_module_lora_layers(
            self.modules["transformer"],
            "transformer",
            self.lora_layers,
            check_exclude=True,
        )
        logger.info("Converted %d layers to LoRA layers", converted_count)

        # Convert transformer_2 if exists (e.g., Wan2.2 A14B dual-transformer)
        if (
            "transformer_2" in self.modules
            and self.modules["transformer_2"] is not None
        ):
            converted_count_2 = self.convert_module_lora_layers(
                self.modules["transformer_2"],
                "transformer_2",
                self.lora_layers_transformer_2,
                check_exclude=True,
            )
            logger.info(
                "Converted %d layers to LoRA layers in transformer_2", converted_count_2
            )

        # Convert fake_score_transformer if exists
        if "fake_score_transformer" in self.modules:
            converted_count_critic = self.convert_module_lora_layers(
                self.modules["fake_score_transformer"],
                "fake_score_transformer",
                self.lora_layers_critic,
                check_exclude=False,
            )
            logger.info(
                "Converted %d layers to LoRA layers in the critic model",
                converted_count_critic,
            )

        # The wrappers replaced quantized linears; FP8 fused fast paths decided
        # against the raw modules are stale and would read quant attributes
        # (input_scale/quant_method) off the wrappers. Let each DiT recheck.
        for module_name in ("transformer", "transformer_2"):
            module = self.modules.get(module_name)
            revalidate = getattr(module, "revalidate_fp8_fast_paths", None)
            if callable(revalidate):
                revalidate()

    def _normalize_lora_params(
        self,
        lora_nickname: str | list[str],
        lora_path: str | None | list[str | None],
        strength: float | list[float],
        target: str | list[str],
        lora_alpha: int | None | list[int | None],
    ) -> tuple[list[str], list[str | None], list[float], list[str], list[int | None]]:
        """
        Normalize LoRA parameters to lists for multi-LoRA support.

        Requirements:
        - each nickname must have a corresponding lora_path (no implicit repeat)
        - strength / target if scalar broadcast, else length must match nickname
        """
        # nickname
        if isinstance(lora_nickname, str):
            lora_nicknames = [lora_nickname]
        else:
            lora_nicknames = lora_nickname

        # lora_path: require 1:1 mapping with nickname (no implicit repeat)
        if isinstance(lora_path, list):
            lora_paths = lora_path
        else:
            lora_paths = [lora_path]
        if len(lora_paths) != len(lora_nicknames):
            raise ValueError(
                f"Length mismatch: lora_nickname has {len(lora_nicknames)} items, "
                f"but lora_path has {len(lora_paths)} items. "
                "Provide one path per nickname."
            )

        # strength and target: allow scalar broadcast, else length must match
        if isinstance(strength, (int, float)):
            strengths = [float(strength)] * len(lora_nicknames)
        else:
            strengths = [float(s) for s in strength]
        if len(strengths) != len(lora_nicknames):
            raise ValueError(
                f"Length mismatch: lora_nickname has {len(lora_nicknames)} items, "
                f"but strength has {len(strengths)} items"
            )

        if isinstance(target, str):
            targets = [target] * len(lora_nicknames)
        else:
            targets = target
        if len(targets) != len(lora_nicknames):
            raise ValueError(
                f"Length mismatch: lora_nickname has {len(lora_nicknames)} items, "
                f"but target has {len(targets)} items"
            )

        lora_alphas = (
            lora_alpha
            if isinstance(lora_alpha, list)
            else [lora_alpha] * len(lora_nicknames)
        )
        if len(lora_alphas) != len(lora_nicknames):
            raise ValueError(
                f"Length mismatch: lora_nickname has {len(lora_nicknames)} items, "
                f"but lora_alpha has {len(lora_alphas)} items"
            )
        if any(alpha is not None and alpha <= 0 for alpha in lora_alphas):
            raise ValueError("lora_alpha values must be positive integers or null")
        return lora_nicknames, lora_paths, strengths, targets, lora_alphas

    @property
    def _applied_adapter_identities(
        self,
    ) -> dict[str, tuple[tuple[str, int | None, int | None], ...]]:
        store = self.__dict__.get("_applied_adapter_identity_store")
        if store is None:
            store = {}
            self.__dict__["_applied_adapter_identity_store"] = store
        return store

    def _adapter_identities(
        self,
        nicknames: list[str],
        paths: list[str | None],
    ) -> tuple[tuple[str, int | None, int | None], ...]:
        return tuple(
            (
                str(path or self.loaded_adapter_paths.get(nickname, "")),
                self.loaded_adapter_alphas.get(nickname),
                (
                    id(adapter)
                    if (adapter := self.lora_adapters.get(nickname)) is not None
                    else None
                ),
            )
            for nickname, path in zip(nicknames, paths)
        )

    def _check_lora_config_matches(
        self,
        module_name: str,
        target_nicknames: list[str],
        target_strengths: list[float],
        target_merge_weights: bool,
        adapter_updated: bool,
        target_identities: tuple[tuple[str, int | None, int | None], ...] | None = None,
    ) -> bool:
        """
        Check if current LoRA configuration matches the target configuration.

        Args:
            module_name: The name of the module to check.
            target_nicknames: List of LoRA nicknames to apply.
            target_strengths: List of LoRA strengths to apply.
            adapter_updated: Whether any adapter was updated/loaded.

        Returns:
            True if the configuration matches exactly (including order and strength), False otherwise.
        """
        if adapter_updated:
            return False  # Adapter was updated, need to reapply

        if self.is_lora_merged.get(module_name, False) != target_merge_weights:
            return False

        stored_config = self.cur_adapter_config.get(module_name)
        if stored_config is None:
            return False

        if (
            target_identities is not None
            and self._applied_adapter_identities.get(module_name) != target_identities
        ):
            return False

        stored_nicknames, stored_strengths = stored_config
        # Compare: nickname list and strength list must match exactly (including order)
        return (
            stored_nicknames == target_nicknames
            and stored_strengths == target_strengths
        )

    @staticmethod
    def _uses_dtensor_weights(lora_layers: dict[str, BaseLayerWithLoRA]) -> bool:
        return any(isinstance(layer.weight, DTensor) for layer in lora_layers.values())

    @staticmethod
    def _has_active_unmerged_lora(
        lora_layers: dict[str, BaseLayerWithLoRA],
    ) -> bool:
        return any(
            not layer.merged and not layer.disable_lora
            for layer in lora_layers.values()
        )

    def _is_lora_effective_for_module(
        self,
        module_name: str,
        lora_layers: dict[str, BaseLayerWithLoRA],
    ) -> bool:
        return self.is_lora_merged.get(
            module_name, False
        ) or self._has_active_unmerged_lora(lora_layers)

    def _resolve_lora_merge_mode(
        self,
        merge_weights: bool | None,
        merge_mode: str | None,
    ) -> str:
        if merge_mode is None:
            if merge_weights is not None:
                merge_mode = "merge" if merge_weights else "dynamic"
            else:
                merge_mode = self.server_args.lora_merge_mode
        if merge_mode not in LORA_MERGE_MODES:
            raise ValueError(
                f"Invalid LoRA merge mode: {merge_mode}. Valid modes: {LORA_MERGE_MODES}"
            )
        return merge_mode

    def _should_merge_lora_for_layers(
        self,
        module_name: str,
        lora_layers: dict[str, BaseLayerWithLoRA],
        merge_mode: str,
    ) -> bool:
        if merge_mode == "dynamic":
            return False
        uses_dtensor_weights = self._uses_dtensor_weights(lora_layers)
        has_unmergeable_weights = any(
            not layer.can_merge_base_weight for layer in lora_layers.values()
        )
        if merge_mode == "auto":
            if uses_dtensor_weights:
                logger.info(
                    "Using dynamic LoRA for %s because FSDP-sharded weights would require a full-gather merge.",
                    module_name,
                )
                return False
            if has_unmergeable_weights:
                logger.info(
                    "Using dynamic LoRA for %s because its quantized or AMX-packed weights cannot be merged in place.",
                    module_name,
                )
                return False
            return True
        if has_unmergeable_weights:
            raise ValueError(
                f"LoRA merge mode is unavailable for {module_name} because its "
                "quantized or AMX-packed weights cannot be updated in place; use merge mode 'dynamic'"
            )
        if uses_dtensor_weights:
            logger.warning(
                "Merging LoRA for %s with FSDP-sharded weights may require full-gather and can OOM.",
                module_name,
            )
        return True

    def _resolve_layer_lora_scale(
        self,
        adapter: dict[str, torch.Tensor],
        nickname: str,
        layer_name: str,
    ) -> tuple[int, float | int]:
        inferred_rank = int(adapter[layer_name + ".lora_A"].shape[-2])
        alpha_key = layer_name + ".alpha"
        adapter_lora_alpha = self.loaded_adapter_alphas.get(nickname)
        if alpha_key in adapter:
            inferred_alpha: float | int = float(adapter[alpha_key].item())
        elif adapter_lora_alpha is not None:
            inferred_alpha = adapter_lora_alpha
        else:
            # Distilled LoRAs may omit per-layer alpha; default scale is alpha == rank.
            inferred_alpha = inferred_rank
        return inferred_rank, inferred_alpha

    def _apply_lora_to_layers(
        self,
        lora_layers: dict[str, BaseLayerWithLoRA],
        lora_nicknames: list[str],
        lora_paths: list[str | None],
        rank: int,
        strengths: list[float],
        clear_existing: bool = False,
        merge_weights: bool = True,
        merge_cache: LoraMergeCache | None = None,
        report_coverage: bool = True,
    ) -> int:
        """
        Apply LoRA weights to the given lora_layers. Supports multiple LoRA adapters.

        Args:
            lora_layers: The dictionary of LoRA layers to apply weights to.
            lora_nicknames: The list of nicknames of the LoRA adapters.
            lora_paths: The list of paths to the LoRA adapters. Must match length of lora_nicknames.
            rank: The distributed rank (for logging).
            strengths: The list of LoRA strengths for merge. Must match length of lora_nicknames.
            clear_existing: If True, clear existing LoRA weights before adding new ones.

        Returns:
            The number of layers that had LoRA weights applied.
        """
        if len(lora_paths) != len(lora_nicknames):
            raise ValueError(
                f"Length mismatch: lora_nicknames has {len(lora_nicknames)} items, "
                f"but lora_paths has {len(lora_paths)} items"
            )
        if len(strengths) != len(lora_nicknames):
            raise ValueError(
                f"Length mismatch: lora_nicknames has {len(lora_nicknames)} items, "
                f"but strengths has {len(strengths)} items"
            )

        adapted_count = 0
        missing_layers_by_adapter = [[] for _ in lora_nicknames]
        applied_count_by_adapter = [0 for _ in lora_nicknames]
        use_cache = merge_cache is not None and merge_weights
        for name, layer in lora_layers.items():
            adapted_before = adapted_count
            # Apply all LoRA adapters in order
            for idx, (nickname, path, lora_strength) in enumerate(
                zip(lora_nicknames, lora_paths, strengths)
            ):
                lora_A_name = name + ".lora_A"
                lora_B_name = name + ".lora_B"
                if _has_lora_pair(self.lora_adapters[nickname], name):
                    inferred_rank, inferred_alpha = self._resolve_layer_lora_scale(
                        self.lora_adapters[nickname], nickname, name
                    )

                    layer.lora_rank = inferred_rank
                    layer.lora_alpha = inferred_alpha

                    layer.set_lora_weights(
                        self.lora_adapters[nickname][lora_A_name],
                        self.lora_adapters[nickname][lora_B_name],
                        output_offset=self.lora_adapters[nickname].get(
                            name + ".lora_output_offset"
                        ),
                        lora_path=path,
                        strength=lora_strength,
                        merge_weights=merge_weights and not use_cache,
                        # Clear on the first adapter that covers this layer
                        clear_existing=clear_existing
                        and adapted_count == adapted_before,
                    )
                    adapted_count += 1
                    applied_count_by_adapter[idx] += 1
                else:
                    missing_layers_by_adapter[idx].append(name)
                    # Only disable if no LoRA was applied at all
                    if idx == len(lora_nicknames) - 1:
                        has_any_lora = any(
                            _has_lora_pair(self.lora_adapters[n], name)
                            for n in lora_nicknames
                        )
                        if not has_any_lora:
                            # A previous adapter may still be merged here.
                            if clear_existing:
                                if layer.merged:
                                    layer.unmerge_lora_weights()
                                layer.clear_lora_weights()
                            layer.disable_lora = True
            # Merge once every adapter is set, even if the last one skips this layer.
            if use_cache and adapted_count > adapted_before:
                self._merge_via_cache(name, layer, merge_cache)

        if rank == 0 and report_coverage:
            total_layers = len(lora_layers)
            example_limit = 8
            for idx, path in enumerate(lora_paths):
                missing_layers = missing_layers_by_adapter[idx]
                if not missing_layers:
                    continue
                missing_count = len(missing_layers)
                applied_count = applied_count_by_adapter[idx]
                examples = ", ".join(missing_layers[:example_limit])
                if missing_count > example_limit:
                    examples += ", ..."
                if applied_count == 0:
                    logger.warning(
                        "LoRA adapter %s did not match any LoRA layer. "
                        "Checked %d layers; examples: %s",
                        path,
                        total_layers,
                        examples,
                    )
                else:
                    logger.info(
                        "LoRA adapter %s covers %d/%d LoRA layers; "
                        "%d layers use base weights. Examples: %s",
                        path,
                        applied_count,
                        total_layers,
                        missing_count,
                        examples,
                    )
        return adapted_count

    def _layer_matches_single_dynamic_adapter(
        self,
        layer: BaseLayerWithLoRA,
        adapter: dict[str, torch.Tensor],
        nickname: str,
        layer_name: str,
        path: str,
    ) -> bool:
        if len(layer.lora_weights_list) != 1:
            return False
        (
            entry_a,
            entry_b,
            entry_path,
            _entry_strength,
            entry_rank,
            entry_alpha,
            entry_offset,
        ) = layer.lora_weights_list[0]
        expected_rank, expected_alpha = self._resolve_layer_lora_scale(
            adapter, nickname, layer_name
        )
        expected_offset = adapter.get(layer_name + ".lora_output_offset")
        return (
            layer.lora_A is not None
            and layer.lora_B is not None
            and entry_a is layer.lora_A
            and entry_b is layer.lora_B
            and entry_offset is layer.lora_output_offset
            and layer.has_lora_output_offset == (expected_offset is not None)
            and layer.lora_path == path
            and entry_path == path
            and layer.lora_rank == expected_rank
            and entry_rank == expected_rank
            and layer.lora_alpha == expected_alpha
            and entry_alpha == expected_alpha
            and _same_tensor_view(layer.lora_A, adapter[layer_name + ".lora_A"])
            and _same_tensor_view(layer.lora_B, adapter[layer_name + ".lora_B"])
            and _same_tensor_view(layer.lora_output_offset, expected_offset)
        )

    def _reactivate_cached_dynamic_lora_layers(
        self,
        module_name: str,
        lora_layers: dict[str, BaseLayerWithLoRA],
        lora_nicknames: list[str],
        lora_paths: list[str | None],
        strengths: list[float],
    ) -> int | None:
        if len(lora_nicknames) != 1:
            return None

        nickname = lora_nicknames[0]
        if self.cur_adapter_name.get(module_name) != nickname:
            return None

        strength = strengths[0]
        adapter = self.lora_adapters.get(nickname)
        if adapter is None:
            return None
        path = lora_paths[0] or self.loaded_adapter_paths.get(nickname)
        if path is None:
            return None

        active_count = 0
        for name, layer in lora_layers.items():
            if layer.merged:
                return None
            if not _has_lora_pair(adapter, name):
                continue
            if not self._layer_matches_single_dynamic_adapter(
                layer, adapter, nickname, name, path
            ):
                return None
            active_count += 1

        if active_count == 0:
            return None

        for name, layer in lora_layers.items():
            active = _has_lora_pair(adapter, name)
            if active and layer.strength != strength:
                layer.set_dynamic_strength(strength)
            layer.disable_lora = not active

        return active_count

    def is_lora_effective(self, target: str = "all") -> bool:
        """
        Check if LoRA is currently effective for the specified target.

        Args:
            target: Which transformer to check. "all" returns True if any is effective.
        """
        target_modules, error = self._get_target_lora_layers(target)
        if error:
            logger.warning("is_lora_effective: %s", error)
        return any(
            self._is_lora_effective_for_module(module_name, lora_layers_dict)
            for module_name, lora_layers_dict in target_modules
        )

    def is_lora_set(self, target: str = "all") -> bool:
        """
        Check if LoRA has been set for the specified target.

        Args:
            target: Which transformer to check. "all" returns True if any is set.
        """
        if not self.lora_initialized:
            return False
        if target == "all":
            return bool(self.cur_adapter_name)
        return target in self.cur_adapter_name

    def _lora_target_param_names(self) -> set[str] | None:
        """LoRA weight names (`<layer>.lora_A/lora_B/alpha`) of the converted layers."""
        layer_names = [
            name
            for attr in (
                "lora_layers",
                "lora_layers_transformer_2",
                "lora_layers_critic",
            )
            for name in getattr(self, attr, None) or ()
        ]
        if not layer_names:
            return None
        return {
            f"{layer}.{suffix}"
            for layer in layer_names
            for suffix in ("lora_A", "lora_B", "alpha")
        }

    def load_lora_adapter(
        self,
        lora_path: str,
        lora_nickname: str,
        rank: int,
        weight_name: str | None = None,
        lora_alpha: int | None = None,
    ):
        """
        Load the LoRA, and setup the lora_adapters for later weight replacement
        """
        assert lora_path is not None

        if weight_name is None and lora_path == self.server_args.lora_path:
            weight_name = self.server_args.lora_weight_name

        # Only rank 0 downloads to avoid race conditions where other ranks
        # try to load incomplete downloads
        download_error = None
        if rank == 0:
            try:
                lora_local_path = maybe_download_lora(
                    lora_path, weight_name=weight_name
                )
            except Exception as e:
                download_error = e
        else:
            lora_local_path = None

        # Each replica loads independently. Its leader shares download errors
        # before peers try to read the cached adapter.
        if dist.is_initialized():
            error = get_replica_group().broadcast_object(
                repr(download_error) if download_error is not None else None, src=0
            )
            if rank != 0 and error is not None:
                raise RuntimeError(
                    f"Failed to download LoRA {lora_path} on rank 0: {error}"
                )
        if download_error is not None:
            raise download_error

        # Non-rank-0 workers now download (will hit cache since rank 0 completed)
        if rank != 0:
            lora_local_path = maybe_download_lora(lora_path, weight_name=weight_name)

        stat = os.stat(os.path.realpath(lora_local_path))
        adapter_fingerprint = (stat.st_size, stat.st_mtime_ns)
        raw_state_dict = load_file(lora_local_path)
        adapter_config = load_peft_config(lora_local_path)
        lora_state_dict = strip_diffusers_transformer_prefix(
            normalize_lora_state_dict(
                raw_state_dict,
                logger=logger,
                adapter_config=adapter_config,
                dit_class_name=type(self.modules["transformer"]).__name__,
                lora_alpha=lora_alpha,
            )
        )
        adapter_lora_alpha = lora_alpha
        if adapter_lora_alpha is None:
            adapter_lora_alpha = get_peft_lora_alpha(adapter_config)

        config = self.server_args.pipeline_config.dit_config.arch_config

        # Map onto the layers this DiT actually has: e.g. split Q/K/V LoRA
        # weights stay split on a bf16 DiT but stack into a fused QKV layer.
        lora_target_names = self._lora_target_param_names()
        param_names_mapping_fn = get_param_names_mapping(
            config.param_names_mapping
            or self.modules["transformer"].param_names_mapping,
            valid_target_names=lora_target_names,
        )
        lora_param_names_mapping_fn = get_param_names_mapping(
            config.lora_param_names_mapping
            or self.modules["transformer"].lora_param_names_mapping
        )

        # Swapped in at the end so a failed load keeps the previous adapter.
        new_adapter = map_lora_state_dict_to_dit(
            lora_state_dict,
            param_names_mapping_fn,
            lora_param_names_mapping_fn,
            adapter_lora_alpha,
            self.device,
            section_out_sizes=self._fused_section_out_sizes,
            lora_target_names=lora_target_names,
        )
        transformer = self.modules["transformer"]
        if isinstance(transformer, BaseDiT):
            new_adapter = transformer.prepare_lora_adapter(new_adapter)
        self.lora_adapters[lora_nickname] = new_adapter

        self.loaded_adapter_metadata = {
            **self.loaded_adapter_metadata,
            lora_nickname: _read_adapter_metadata(lora_local_path),
        }
        self.loaded_adapter_paths[lora_nickname] = lora_path
        self.loaded_adapter_files[lora_nickname] = lora_local_path
        self.loaded_adapter_configs[lora_nickname] = adapter_config
        self.loaded_adapter_fingerprints[lora_nickname] = adapter_fingerprint
        self.loaded_adapter_alphas[lora_nickname] = adapter_lora_alpha
        logger.debug("Rank %d: read LoRA adapter %s", rank, lora_path)

    def _resolve_adapter_target_modules(
        self,
        nickname: str,
        target: str,
        candidate_modules: list[tuple[str, dict[str, BaseLayerWithLoRA]]],
    ) -> list[tuple[str, dict[str, BaseLayerWithLoRA]]]:
        """Resolve which candidate modules should receive ``nickname`` for ``target``."""
        del nickname, target
        return candidate_modules

    def _check_adapter_matches_lora_layers(
        self,
        nickname: str,
        target: str,
        target_modules: list[tuple[str, dict[str, BaseLayerWithLoRA]]],
        *,
        report_unused: bool,
    ) -> None:
        adapter = self.lora_adapters[nickname]
        matched = any(
            _has_lora_pair(adapter, name)
            for _, layers in target_modules
            for name in layers
        )
        if matched and not report_unused:
            return
        suffixes = (".lora_A", ".lora_B", ".lora_output_offset")
        adapter_layers = {
            key.rsplit(".", 1)[0] for key in adapter if key.endswith(suffixes)
        }
        if not matched:
            raise ValueError(
                f"LoRA adapter {nickname!r} ({self.loaded_adapter_paths[nickname]}) "
                f"has no matching A/B pair on target {target!r}. "
                f"Adapter layers: {', '.join(sorted(adapter_layers)[:8]) or '(none)'}"
            )
        unmatched = sorted(
            name
            for name in adapter_layers
            if not _has_lora_pair(adapter, name)
            or not any(name in layers for _, layers in target_modules)
        )
        if unmatched:
            logger.info(
                "LoRA adapter %s: ignoring %d/%d layers on target %s. Examples: %s",
                nickname,
                len(unmatched),
                len(adapter_layers),
                target,
                ", ".join(unmatched[:8]),
            )

    def get_active_adapter_metadata(
        self, module_name: str = "transformer"
    ) -> list[dict[str, str]]:
        """Short safetensors metadata of each adapter active on `module_name`, in order.

        Returns copies, so callers can modify them without touching the cache.
        """
        if self._request_lora is not None:
            nicknames = self._request_module_nicknames.get(module_name, ())
        else:
            nicknames, _ = self.cur_adapter_config.get(module_name, ([], []))
        return [dict(self.loaded_adapter_metadata.get(n, {})) for n in nicknames]

    def _invalidate_lora_conditioning(self):
        # LoRA targets DiTs; unrelated text and VAE weights remain unchanged
        invalidate_conditioning_caches(
            module
            for name in ("transformer", "transformer_2", "fake_score_transformer")
            if (module := self.modules.get(name)) is not None
        )

    def _module_has_lora_state(
        self,
        module_name: str,
        lora_layers: dict[str, BaseLayerWithLoRA],
    ) -> bool:
        return (
            self.is_lora_merged.get(module_name, False)
            or module_name in self.cur_adapter_name
            or module_name in self.cur_adapter_config
            or any(
                layer.merged
                or not layer.disable_lora
                or layer.lora_A is not None
                or bool(layer.lora_weights_list)
                for layer in lora_layers.values()
            )
        )

    def _clear_module_lora_state(
        self,
        module_name: str,
        lora_layers: dict[str, BaseLayerWithLoRA],
    ) -> None:
        for layer in lora_layers.values():
            if layer.merged:
                layer.unmerge_lora_weights()
            layer.clear_lora_weights()
            layer.disable_lora = True
        self.is_lora_merged[module_name] = False
        for state in (
            self.cur_adapter_name,
            self.cur_adapter_path,
            self.cur_adapter_strength,
            self.cur_adapter_config,
            self._applied_adapter_identities,
        ):
            state.pop(module_name, None)

    def _plan_set_lora_updates(
        self,
        selected_modules: dict[str, dict[str, BaseLayerWithLoRA]],
        module_to_indices: dict[str, list[int]],
        lora_nicknames: list[str],
        lora_paths: list[str | None],
        strengths: list[float],
        merge_mode: str,
        rank: int,
        updated: set[str],
    ) -> tuple[
        list[tuple[str, dict[str, BaseLayerWithLoRA]]],
        list[_ModuleLoRAUpdate],
        dict[str, bool],
    ]:
        modules_to_clear: list[tuple[str, dict[str, BaseLayerWithLoRA]]] = []
        modules_to_apply: list[_ModuleLoRAUpdate] = []
        merge_weights_by_module: dict[str, bool] = {}

        for module_name, lora_layers_dict in selected_modules.items():
            idx_list = module_to_indices[module_name]
            if not idx_list:
                if self._module_has_lora_state(module_name, lora_layers_dict):
                    modules_to_clear.append((module_name, lora_layers_dict))
                    merge_weights_by_module[module_name] = False
                continue

            tgt_nicknames = [lora_nicknames[i] for i in idx_list]
            tgt_paths = [
                lora_paths[i] or self.loaded_adapter_paths.get(lora_nicknames[i])
                for i in idx_list
            ]
            tgt_strengths = [strengths[i] for i in idx_list]
            effective_merge = self._should_merge_lora_for_layers(
                module_name, lora_layers_dict, merge_mode
            )
            module_updated = any(n in updated for n in tgt_nicknames)
            target_identities = self._adapter_identities(tgt_nicknames, tgt_paths)
            if self._check_lora_config_matches(
                module_name,
                tgt_nicknames,
                tgt_strengths,
                effective_merge
                # auto already kept this adapter unmerged; that state matches
                and not (
                    merge_mode == "auto"
                    and self._auto_merge_rounds_away(
                        module_name,
                        lora_layers_dict,
                        tgt_nicknames,
                        tgt_paths,
                        rank,
                        tgt_strengths,
                        measure=False,
                    )
                ),
                module_updated,
                target_identities=target_identities,
            ):
                continue

            modules_to_apply.append(
                _ModuleLoRAUpdate(
                    module_name=module_name,
                    lora_layers=lora_layers_dict,
                    nicknames=tgt_nicknames,
                    paths=tgt_paths,
                    strengths=tgt_strengths,
                    merge_weights=effective_merge,
                    adapter_updated=module_updated,
                    adapter_identities=target_identities,
                )
            )
            merge_weights_by_module[module_name] = effective_merge

        return modules_to_clear, modules_to_apply, merge_weights_by_module

    def set_lora(
        self,
        lora_nickname: str | list[str],
        lora_path: str | None | list[str | None] = None,
        target: str | list[str] = "all",
        strength: float | list[float] = 1.0,
        merge_weights: bool | None = None,
        merge_mode: str | None = None,
        lora_alpha: int | None | list[int | None] = None,
        cache_merged: bool = False,
    ):  # type: ignore
        """
        Load LoRA adapter(s) into the pipeline and apply them to the specified transformer(s).
        Supports both single LoRA (backward compatible) and multiple LoRA adapters.

        cache_merged re-homes merged weights to a file-backed store so they
        stop costing anonymous host memory; pass it only for the startup
        (static) adapter, where the merged combination is stable.
        """
        merge_mode = self._resolve_lora_merge_mode(merge_weights, merge_mode)

        # Normalize inputs to lists for multi-LoRA support
        lora_nicknames, lora_paths, strengths, targets, lora_alphas = (
            self._normalize_lora_params(
                lora_nickname, lora_path, strength, target, lora_alpha
            )
        )

        # Validate targets
        invalid_targets = [t for t in targets if t not in self.VALID_TARGETS]
        if invalid_targets:
            raise ValueError(
                f"Invalid target(s): {invalid_targets}. Valid targets: {self.VALID_TARGETS}"
            )

        # Checked before disabling offload, which materializes every layer: on a
        # memory-constrained deployment that would OOM instead of returning the
        # unsupported-LoRA error. Offloaded placeholders still carry the name.
        self._reject_lora_on_packed_weights()

        # Layerwise keeps manager views; do not load_all.
        if not self.lora_initialized:
            self.convert_to_lora_layers()

        modules_by_target = {}
        selected_modules: dict[str, dict[str, BaseLayerWithLoRA]] = {}
        for tgt in targets:
            if tgt not in modules_by_target:
                modules_by_target[tgt], error = self._get_target_lora_layers(tgt)
                if error:
                    raise ValueError(error)
            for module_name, layers in modules_by_target[tgt]:
                selected_modules.setdefault(module_name, layers)

        rank = get_replica_group().rank_in_group if dist.is_initialized() else 0
        updated = set()
        module_to_indices: dict[str, list[int]] = {
            module_name: [] for module_name in selected_modules
        }
        # loaders replace cache entries; keep their old references (not tensor copies)
        # until every adapter in the request has been validated for its selected target
        with ExitStack() as rollback:
            for nickname, path, alpha in zip(lora_nicknames, lora_paths, lora_alphas):
                cached_path = self.loaded_adapter_paths.get(nickname)
                if path is None and nickname not in self.lora_adapters:
                    raise ValueError(
                        f"Adapter {nickname} not found in the pipeline. Please provide lora_path to load it."
                    )
                if (path is not None and path != cached_path) or (
                    alpha is not None
                    and self.loaded_adapter_alphas.get(nickname) != alpha
                ):
                    for cache in (
                        self.lora_adapters,
                        self.loaded_adapter_paths,
                        self.loaded_adapter_files,
                        self.loaded_adapter_configs,
                        self.loaded_adapter_fingerprints,
                        self.loaded_adapter_alphas,
                    ):
                        if nickname in cache:
                            rollback.callback(
                                cache.__setitem__, nickname, cache[nickname]
                            )
                        else:
                            rollback.callback(cache.pop, nickname, None)
                    self.load_lora_adapter(
                        path or cached_path, nickname, rank, lora_alpha=alpha
                    )
                    updated.add(nickname)
            for idx, (nickname, tgt) in enumerate(zip(lora_nicknames, targets)):
                resolved = self._resolve_adapter_target_modules(
                    nickname, tgt, modules_by_target[tgt]
                )
                self._check_adapter_matches_lora_layers(
                    nickname,
                    tgt,
                    resolved,
                    report_unused=rank == 0 and nickname in updated,
                )
                for module_name, _ in resolved:
                    module_to_indices[module_name].append(idx)
            rollback.pop_all()

        self._invalidate_lora_conditioning()
        adapted_count = 0
        modules_to_clear, modules_to_apply, merge_weights_by_module = (
            self._plan_set_lora_updates(
                selected_modules,
                module_to_indices,
                lora_nicknames,
                lora_paths,
                strengths,
                merge_mode,
                rank,
                updated,
            )
        )
        target_modules = modules_to_clear + [
            (update.module_name, update.lora_layers) for update in modules_to_apply
        ]
        if not target_modules:
            logger.info("LoRA configuration matches exactly, skipping")
        else:
            # merged LoRA and offloaded modules update backing weights; dynamic
            # reactivation only toggles wrapper metadata when cached tensors match
            if self._needs_lora_weight_update_context(
                target_modules, merge_weights_by_module
            ):
                weight_update_context = self._weight_update_context(target_modules)
            else:
                weight_update_context = nullcontext()

            with weight_update_context:
                for module_name, lora_layers_dict in modules_to_clear:
                    self._clear_module_lora_state(module_name, lora_layers_dict)
                for update in modules_to_apply:
                    module_name = update.module_name
                    lora_layers_dict = update.lora_layers
                    tgt_nicknames = update.nicknames
                    tgt_paths = update.paths
                    tgt_strengths = update.strengths
                    merged_name = (
                        ",".join(tgt_nicknames)
                        if len(tgt_nicknames) > 1
                        else tgt_nicknames[0]
                    )
                    effective_merge_weights = update.merge_weights
                    if (
                        effective_merge_weights
                        and merge_mode == "auto"
                        and self._auto_merge_rounds_away(
                            module_name,
                            lora_layers_dict,
                            tgt_nicknames,
                            tgt_paths,
                            rank,
                            tgt_strengths,
                        )
                    ):
                        effective_merge_weights = False
                    count = None
                    if not effective_merge_weights and not update.adapter_updated:
                        count = self._reactivate_cached_dynamic_lora_layers(
                            module_name,
                            lora_layers_dict,
                            tgt_nicknames,
                            tgt_paths,
                            tgt_strengths,
                        )
                    if count is None:
                        merge_cache = self._merge_cache_for(
                            module_name,
                            lora_layers_dict,
                            tgt_nicknames,
                            tgt_strengths,
                            enabled=cache_merged and effective_merge_weights,
                        )
                        count = self._apply_lora_to_layers(
                            lora_layers_dict,
                            tgt_nicknames,
                            tgt_paths,
                            rank,
                            tgt_strengths,
                            clear_existing=True,
                            merge_weights=effective_merge_weights,
                            merge_cache=merge_cache,
                        )
                        if merge_cache is not None:
                            merge_cache.finalize(
                                {"module": module_name, "paths": tgt_paths}
                            )
                    adapted_count += count
                    self.cur_adapter_name[module_name] = merged_name
                    self.cur_adapter_path[module_name] = ",".join(
                        str(p or self.loaded_adapter_paths.get(n, ""))
                        for n, p in zip(tgt_nicknames, tgt_paths)
                    )
                    self.is_lora_merged[module_name] = effective_merge_weights
                    self.cur_adapter_strength[module_name] = tgt_strengths[0]
                    # Store full configuration for multi-LoRA support (preserves order and all strengths)
                    self.cur_adapter_config[module_name] = (
                        tgt_nicknames.copy(),
                        tgt_strengths.copy(),
                    )
                    self._applied_adapter_identities[module_name] = (
                        update.adapter_identities
                    )

        from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.manager import (
            finish_offload_writeback,
        )

        finish_offload_writeback()

        logger.info(
            "Rank %d: LoRA adapter(s) %s applied to %d layers (targets: %s, strengths: %s, merge_mode=%s)",
            rank,
            ", ".join(map(str, lora_paths)) if lora_paths else None,
            adapted_count,
            ", ".join(targets) if len(set(targets)) > 1 else targets[0],
            (
                ", ".join(f"{s:.2f}" for s in strengths)
                if len(strengths) > 1
                else f"{strengths[0]:.2f}"
            ),
            merge_mode,
        )

    def _auto_merge_rounds_away(
        self,
        module_name: str,
        lora_layers: dict[str, BaseLayerWithLoRA],
        nicknames: list[str],
        paths: list[str | None],
        rank: int,
        strengths: list[float],
        measure: bool = True,
    ) -> bool:
        """Whether merge_mode "auto" should keep this adapter unmerged on the
        module. It is attached unmerged to measure, which is where it stays.
        With ``measure=False`` only a cached result is used."""
        key = (
            module_name,
            tuple(paths),
            tuple(strengths),
            tuple(self.loaded_adapter_alphas.get(n) for n in nicknames),
        )
        if key not in self.auto_merge_rounding_loss:
            if not measure:
                return False
            self._apply_lora_to_layers(
                lora_layers,
                nicknames,
                paths,
                rank,
                strengths,
                clear_existing=True,
                merge_weights=False,
            )
            self.auto_merge_rounding_loss[key] = merge_rounding_loss(lora_layers)
            loss = self.auto_merge_rounding_loss[key]
            if rank == 0 and loss is not None and loss > AUTO_MERGE_MAX_ROUNDING_LOSS:
                logger.info(
                    "LoRA %s stays unmerged on %s: merging it into the base weights "
                    "would round away %.0f%% of its update. Pass "
                    "--lora-merge-mode merge to merge anyway.",
                    ",".join(str(p) for p in paths),
                    module_name,
                    100 * loss,
                )
        loss = self.auto_merge_rounding_loss[key]
        return loss is not None and loss > AUTO_MERGE_MAX_ROUNDING_LOSS

    def _merge_via_cache(self, name, layer, merge_cache) -> None:
        """Merge one layer through the cache instead of in place.

        The in-place merge copy-on-writes the checkpoint mapping — the whole
        component's bytes become anonymous host memory, and so does the
        clone() snapshot the layer keeps for unmerging. Going through the
        cache leaves the base storage untouched: the layer computes the
        merged bytes, the cache holds them file-backed, and the layer adopts
        the mapping. If the cache cannot serve or take the bytes, fall back
        to the in-place merge — correctness first, memory second.
        """
        base_view = layer.weight.data
        mapped = merge_cache.get(name, base_view.shape, base_view.dtype)
        if mapped is None:
            mapped = merge_cache.put(name, layer.compute_merged_weight())
        if mapped is None:
            layer.merge_lora_weights()
            return
        layer.install_merged_weight(mapped, base_view)

    def _merge_cache_for(
        self,
        module_name: str,
        lora_layers: dict[str, BaseLayerWithLoRA],
        nicknames: list[str],
        strengths: list[float],
        enabled: bool,
    ) -> LoraMergeCache | None:
        if not enabled or envs.SGLANG_DIFFUSION_DISABLE_LORA_MERGE_CACHE:
            return None
        # Key on the resolved local file: the user-facing path may be a repo id.
        files = [self.loaded_adapter_files.get(nickname) for nickname in nicknames]
        if any(file is None for file in files):
            return None
        if any(layer.weight.device.type != "cpu" for layer in lora_layers.values()):
            # Cache entries are CPU mappings. Rebinding a resident accelerator
            # parameter to one would leave the module split across devices.
            return None
        if dist.is_initialized() and dist.get_world_size() > 1:
            # Sharded weights would need per-rank stores; not worth it until a
            # multi-GPU consumer deployment exists.
            return None
        # The effective alpha and PEFT config change the merged delta too. Use the
        # config snapshotted at load, since the weights were normalized with it.
        adapters = [
            (
                file,
                strength,
                (
                    self.loaded_adapter_alphas.get(n),
                    self.loaded_adapter_configs.get(n),
                ),
            )
            for file, n, strength in zip(files, nicknames, strengths)
        ]
        key = lora_merge_cache_key(
            [self.server_args.model_path, module_name],
            adapters,
            [self.loaded_adapter_fingerprints.get(n) for n in nicknames],
        )
        expected = sum(
            layer.weight.numel() * layer.weight.element_size()
            for layer in lora_layers.values()
        )
        store = LoraMergeCache(key, expected)
        if store.is_complete():
            logger.info(
                "LoRA merge cache found for %s; adopting instead of merging",
                module_name,
            )
        return store

    def deactivate_lora_weights(self, target: str = "all") -> None:
        """
        Disable LoRA for the specified target, regardless of whether weights were
        merged into the base model or are still active in the wrapped LoRA path.
        """
        self._invalidate_lora_conditioning()
        target_modules, error = self._get_target_lora_layers(target)
        if error:
            logger.warning("deactivate_lora_weights: %s", error)
        if not target_modules:
            return

        modules_requiring_unmerge = []
        for module_name, lora_layers_dict in target_modules:
            if self.is_lora_merged.get(module_name, False) or any(
                layer.merged for layer in lora_layers_dict.values()
            ):
                modules_requiring_unmerge.append((module_name, lora_layers_dict))

        offload_context = self._weight_update_context(modules_requiring_unmerge)
        with offload_context:
            for module_name, lora_layers_dict in target_modules:
                for layer in lora_layers_dict.values():
                    if layer.merged:
                        layer.unmerge_lora_weights()
                    if not layer.disable_lora:
                        layer.disable_lora = True
                self.is_lora_merged[module_name] = False
                self.cur_adapter_strength.pop(module_name, None)
                self.cur_adapter_config.pop(module_name, None)
                self._applied_adapter_identities.pop(module_name, None)
                logger.info("LoRA weights deactivated for %s", module_name)

    def _record_merge_strength(self, module_name: str, strength: float) -> None:
        self.cur_adapter_strength[module_name] = strength
        config = self.cur_adapter_config.get(module_name)
        if config is not None:
            self.cur_adapter_config[module_name] = (
                config[0],
                [strength] * len(config[0]),
            )

    def merge_lora_weights(self, target: str = "all", strength: float = 1.0) -> None:
        """
        Merge LoRA weights into the base model for the specified target.

        This operation is idempotent - calling it when LoRA is already merged is safe.

        Args:
            target: Which transformer(s) to merge. One of "all", "transformer",
                    "transformer_2", "critic".
            strength: LoRA strength for merge, default 1.0.
        """
        self._invalidate_lora_conditioning()
        target_modules, error = self._get_target_lora_layers(target)
        if error:
            logger.warning("merge_lora_weights: %s", error)
        if not target_modules:
            return

        with self._weight_update_context(target_modules):
            for module_name, lora_layers_dict in target_modules:
                if not self._should_merge_lora_for_layers(
                    module_name, lora_layers_dict, self.server_args.lora_merge_mode
                ):
                    for layer in lora_layers_dict.values():
                        if layer.lora_A is None:
                            continue
                        if layer.merged:
                            layer.unmerge_lora_weights()
                        layer.disable_lora = False
                        layer.set_dynamic_strength(strength)
                    self.is_lora_merged[module_name] = False
                    self._record_merge_strength(module_name, strength)
                    logger.info(
                        "Dynamic LoRA activated for %s (strength: %s)",
                        module_name,
                        strength,
                    )
                    continue
                if self.is_lora_merged.get(module_name, False):
                    # Check if strength is the same - if so, skip (idempotent)
                    config = self.cur_adapter_config.get(module_name)
                    current = (
                        config[1]
                        if config
                        else [self.cur_adapter_strength.get(module_name)]
                    )
                    if all(s == strength for s in current):
                        logger.warning(
                            "LoRA weights are already merged for %s with same strength",
                            module_name,
                        )
                        continue
                    # Different strength requested - allow re-merge (layer handles unmerge internally)
                    logger.info(
                        "Re-merging LoRA weights for %s with new strength %s",
                        module_name,
                        strength,
                    )
                for name, layer in lora_layers_dict.items():
                    # Only re-enable LoRA for layers that actually have LoRA weights
                    if layer.lora_A is None:
                        continue
                    layer.disable_lora = False
                    try:
                        layer.merge_lora_weights(strength=strength)
                    except Exception as e:
                        logger.warning("Could not merge layer %s: %s", name, e)
                        continue
                self.is_lora_merged[module_name] = True
                self._record_merge_strength(module_name, strength)
                logger.info(
                    "LoRA weights merged for %s (strength: %s)", module_name, strength
                )
        from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.manager import (
            finish_offload_writeback,
        )

        finish_offload_writeback()

    def unmerge_lora_weights(self, target: str = "all") -> None:
        """
        Unmerge LoRA weights from the base model for the specified target.
        This also disables LoRA so it won't be computed on-the-fly.

        This operation is idempotent - calling it when LoRA is not merged is safe.

        Args:
            target: Which transformer(s) to unmerge. One of "all", "transformer",
                    "transformer_2", "critic".
        """
        self._invalidate_lora_conditioning()
        target_modules, error = self._get_target_lora_layers(target)
        if error:
            logger.warning("unmerge_lora_weights: %s", error)
        if not target_modules:
            return

        # Disable layerwise offload if enabled: load all layers to GPU

        for module_name, lora_layers_dict in target_modules:
            if not self.is_lora_merged.get(module_name, False):
                if self._has_active_unmerged_lora(lora_layers_dict):
                    for layer in lora_layers_dict.values():
                        if not layer.disable_lora:
                            layer.disable_lora = True
                    self.cur_adapter_strength.pop(module_name, None)
                    self.cur_adapter_config.pop(module_name, None)
                    self._applied_adapter_identities.pop(module_name, None)
                    logger.info("Unmerged LoRA weights deactivated for %s", module_name)
                else:
                    logger.warning(
                        "LoRA weights are not merged for %s, skipping", module_name
                    )
                continue
            with self._weight_update_context(target_modules):
                for name, layer in lora_layers_dict.items():
                    # Check layer-level state to avoid raising exception
                    if hasattr(layer, "merged") and not layer.merged:
                        logger.warning("Layer %s is not merged, skipping", name)
                        # Still disable LoRA to prevent on-the-fly computation
                        if hasattr(layer, "disable_lora"):
                            layer.disable_lora = True
                        continue
                    try:
                        layer.unmerge_lora_weights()
                        # Disable LoRA after unmerge to prevent on-the-fly computation
                        if hasattr(layer, "disable_lora"):
                            layer.disable_lora = True
                    except ValueError as e:
                        logger.warning("Could not unmerge layer %s: %s", name, e)
                        # Still disable LoRA even if unmerge failed
                        if hasattr(layer, "disable_lora"):
                            layer.disable_lora = True
                        continue
                self.is_lora_merged[module_name] = False
                self.cur_adapter_strength.pop(module_name, None)
                self.cur_adapter_config.pop(module_name, None)
                self._applied_adapter_identities.pop(module_name, None)
            logger.info("LoRA weights unmerged for %s", module_name)
        from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.manager import (
            finish_offload_writeback,
        )

        finish_offload_writeback()

    def apply_request_lora(
        self, adapters: tuple[LoRAAdapterRequest, ...] | None
    ) -> None:
        """Make the layers carry ``adapters`` for the next batch.

        Request adapters are applied unmerged, exactly as a server started with
        them and ``--lora-merge-mode dynamic`` holds them. None puts back the
        server's own layer state (``--lora-path``, ``/v1/set_lora``) as it was;
        base weights never change in either direction.
        """
        if self.modules.get("transformer") is None:
            # a disaggregated role without the DiT has no layers to adapt
            return
        if adapters == self._request_lora:
            for nickname in self._request_nicknames:
                self._request_registry.touch(nickname)
            return
        plan = None if adapters is None else self._prepare_request_lora(adapters)
        if self._request_lora is None:
            self._server_lora_state = [
                (layer, layer.lora_state())
                for _, layers in self._get_target_lora_layers("all")[0]
                for layer in layers.values()
            ]
        self._request_lora = _REQUEST_LORA_UNKNOWN
        self._request_module_nicknames = {}
        set_request_lora_graph_key(_REQUEST_LORA_UNKNOWN)
        if plan is None:
            self._switch_lora_layers(self._restore_server_lora_state)
            self._request_nicknames = ()
        else:
            self._switch_lora_layers(lambda: self._apply_lora_plan(plan))
            self._request_nicknames = tuple(
                {n: None for _, _, names, _, _ in plan for n in names}
            )
            self._request_module_nicknames = {
                module_name: tuple(names) for module_name, _, names, _, _ in plan
            }
        self._request_lora = adapters
        set_request_lora_graph_key(adapters)

    def request_lora_status(self) -> dict[str, Any]:
        return {
            "request_adapters": self._request_registry.request_loaded(),
            "max_device_loras": self._request_registry.capacity,
        }

    def claim_server_adapters(self, nicknames: list[str]) -> None:
        """Adapters the server applied itself are never evicted."""
        self._request_registry.pin(nicknames)

    def _prepare_request_lora(
        self, adapters: tuple[LoRAAdapterRequest, ...]
    ) -> list[tuple[str, dict[str, BaseLayerWithLoRA], list[str], list[float], bool]]:
        """Validate and load ``adapters`` without changing the layers' adapters.

        Everything a request can get wrong is checked before the first request
        wraps the layers, which is permanent.
        """
        self._check_request_lora_supported(adapters)
        registry = self._request_registry
        server_paths = {
            name: path
            for name, path in self.loaded_adapter_paths.items()
            if not registry.is_request_loaded(name)
        }
        resolved = [registry.resolve(adapter, server_paths) for adapter in adapters]
        nicknames = [nickname for nickname, _ in resolved]
        if len(set(nicknames)) != len(nicknames):
            raise ValueError(f"lora lists the same adapter twice: {nicknames}")
        for nickname, path in resolved:
            if nickname not in self.loaded_adapter_paths:
                self._fetch_request_lora(path)
        if not self.lora_initialized:
            self.convert_to_lora_layers()
        newly_loaded = self._load_request_adapters(resolved)

        modules, _ = self._get_target_lora_layers("all")
        report = get_replica_group().rank_in_group == 0
        resolved_by_adapter: list[set[str]] = []
        for adapter, nickname in zip(adapters, nicknames):
            candidates = [
                (name, layers)
                for name, layers in modules
                if adapter.target in ("all", name)
            ]
            resolved = self._resolve_adapter_target_modules(
                nickname, adapter.target, candidates
            )
            self._check_adapter_matches_lora_layers(
                nickname,
                adapter.target,
                resolved,
                report_unused=report and nickname in newly_loaded,
            )
            resolved_by_adapter.append({name for name, _ in resolved})
        plan = []
        for module_name, layers in modules:
            chosen = [
                (nickname, adapter.scale)
                for adapter, nickname, resolved_names in zip(
                    adapters, nicknames, resolved_by_adapter
                )
                if module_name in resolved_names
            ]
            plan.append(
                (
                    module_name,
                    layers,
                    [nickname for nickname, _ in chosen],
                    [scale for _, scale in chosen],
                    any(nickname in newly_loaded for nickname, _ in chosen),
                )
            )
        return plan

    def _check_request_lora_supported(
        self, adapters: tuple[LoRAAdapterRequest, ...]
    ) -> None:
        if not self.supports_request_lora:
            raise ValueError(
                f"{type(self).__name__} switches LoRA adapters between its own "
                "stages and does not accept request LoRA adapters"
            )
        if self.server_args.enable_torch_compile:
            # wrapping the layers recompiles the DiT and changes how the
            # compiled graph fuses the base path, so requests without LoRA
            # would stop matching their earlier output
            raise ValueError(
                "Request LoRA adapters are not supported with "
                "--enable-torch-compile; serve them eager or with "
                "--enable-breakable-cuda-graph"
            )
        transformer = self.modules["transformer"]
        if (
            not self.lora_initialized
            and isinstance(transformer, BaseDiT)
            and transformer.lora_wrapping_changes_base_path()
        ):
            raise ValueError(
                f"{type(transformer).__name__} turns its fused quantized paths "
                "off once its layers are wrapped for LoRA, which would change "
                "requests without LoRA; enable LoRA at startup with --lora-path "
                "to serve request adapters"
            )
        if any(self.is_lora_merged.values()) or any(
            layer.merged
            for _, layers in self._get_target_lora_layers("all")[0]
            for layer in layers.values()
        ):
            raise ValueError(
                "Request LoRA adapters replace the server's adapter, which is "
                "merged into the base weights; start the server with "
                "--lora-merge-mode dynamic to serve both"
            )
        modules = {"transformer_2": "transformer_2", "critic": "fake_score_transformer"}
        for adapter in adapters:
            module = modules.get(adapter.target)
            if module is not None and self.modules.get(module) is None:
                raise ValueError(
                    f"LoRA target {adapter.target!r} does not exist in this pipeline"
                )

    def _switch_lora_layers(self, update: Callable[[], None]) -> None:
        modules, _ = self._get_target_lora_layers("all")
        if self._needs_lora_weight_update_context(
            modules, {module_name: False for module_name, _ in modules}
        ):
            update_context = self._weight_update_context(modules)
        else:
            update_context = nullcontext()
        self._invalidate_lora_conditioning()
        with update_context:
            update()

    def _restore_server_lora_state(self) -> None:
        for layer, state in self._server_lora_state:
            layer.set_lora_state(state)

    def _apply_lora_plan(
        self,
        plan: list[
            tuple[str, dict[str, BaseLayerWithLoRA], list[str], list[float], bool]
        ],
    ) -> None:
        rank = get_replica_group().rank_in_group
        for _, layers, nicknames, strengths, report_coverage in plan:
            if not nicknames:
                for layer in layers.values():
                    layer.clear_lora_weights()
                    layer.disable_lora = True
                continue
            self._apply_lora_to_layers(
                layers,
                nicknames,
                [self.loaded_adapter_paths[nickname] for nickname in nicknames],
                rank,
                strengths,
                clear_existing=True,
                merge_weights=False,
                report_coverage=report_coverage,
            )

    def _load_request_adapters(self, resolved: list[tuple[str, str]]) -> set[str]:
        """Load the adapters not loaded yet, evicting least recently used ones;
        returns the names loaded just now."""
        registry = self._request_registry
        nicknames = [nickname for nickname, _ in resolved]
        for victim in registry.evictions(self.loaded_adapter_paths.keys(), nicknames):
            self._unload_lora_adapter(victim)
        rank = get_replica_group().rank_in_group
        newly_loaded = set()
        for nickname, path in resolved:
            if nickname in self.loaded_adapter_paths:
                registry.touch(nickname)
                continue
            self.load_lora_adapter(path, nickname, rank)
            registry.record_load(nickname, path)
            newly_loaded.add(nickname)
            if rank == 0:
                logger.info("Loaded request LoRA adapter %s from %s", nickname, path)
        return newly_loaded

    def _fetch_request_lora(self, lora_path: str) -> None:
        """Resolve the file on the replica's first rank and share its failure,
        so a bad request path fails on every rank instead of stalling the
        others. A replica serves its requests alone, so its group, not the
        world, takes part."""
        group = get_replica_group()
        error = None
        if group.rank_in_group == 0:
            try:
                maybe_download_lora(lora_path)
            except Exception as exc:  # noqa: BLE001 - reported on every rank
                error = f"{type(exc).__name__}: {exc}"
        error = group.broadcast_object(error, src=0)
        if error is not None:
            raise ValueError(f"Cannot load LoRA adapter {lora_path!r}: {error}")

    def _unload_lora_adapter(self, nickname: str) -> None:
        for cache in (
            self.lora_adapters,
            self.loaded_adapter_paths,
            self.loaded_adapter_files,
            self.loaded_adapter_configs,
            self.loaded_adapter_fingerprints,
            self.loaded_adapter_alphas,
        ):
            cache.pop(nickname, None)
        self.loaded_adapter_metadata = {
            name: metadata
            for name, metadata in self.loaded_adapter_metadata.items()
            if name != nickname
        }
        self._request_registry.forget(nickname)

    def get_lora_status(self) -> dict[str, Any]:
        """
        Summarize loaded LoRA adapters and current application status per module.

        Returns a plain Python dict with no tensor values to allow safe JSON serialization.
        """
        # Loaded adapters: list of {nickname, path}
        loaded_adapters = [
            {"nickname": nickname, "path": path}
            for nickname, path in self.loaded_adapter_paths.items()
        ]

        def _module_status(module_name: str) -> list[dict] | None:
            # return list of dict to support multi-lora in the future
            if module_name == "transformer":
                lora_layers = self.lora_layers
            elif module_name == "transformer_2":
                lora_layers = self.lora_layers_transformer_2
            else:
                lora_layers = self.lora_layers_critic

            if not self._is_lora_effective_for_module(module_name, lora_layers):
                return None
            else:
                nicknames, strengths = self.cur_adapter_config.get(
                    module_name,
                    (
                        [self.cur_adapter_name.get(module_name, None)],
                        [self.cur_adapter_strength.get(module_name, None)],
                    ),
                )
                return [
                    {
                        "nickname": self.cur_adapter_name.get(module_name, None),
                        "nicknames": nicknames,
                        "path": self.cur_adapter_path.get(module_name, None),
                        "merged": self.is_lora_merged.get(module_name, False),
                        "mode": (
                            "merged"
                            if self.is_lora_merged.get(module_name, False)
                            else "unmerged"
                        ),
                        "strength": self.cur_adapter_strength.get(module_name, None),
                        "strengths": strengths,
                    }
                ]

        # Build active usage per module only for modules that exist in this pipeline
        active: dict[str, Any] = {}
        if (
            "transformer" in self.modules
            and self.modules["transformer"] is not None
            and (status := _module_status("transformer")) is not None
        ):
            active["transformer"] = status
        if (
            "transformer_2" in self.modules
            and self.modules["transformer_2"] is not None
            and (status := _module_status("transformer_2")) is not None
        ):
            active["transformer_2"] = status
        if (
            "fake_score_transformer" in self.modules
            and self.modules["fake_score_transformer"] is not None
            and (status := _module_status("critic")) is not None
        ):
            active["critic"] = status

        return {
            "loaded_adapters": loaded_adapters,
            "active": active,
        }
