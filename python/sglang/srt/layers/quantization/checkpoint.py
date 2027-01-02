# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterable, Optional

if TYPE_CHECKING:
    from sglang.srt.model_loader.auto_loader import WeightsMapper


def _canonicalize_module_prefix(name: str) -> str:
    """Normalize checkpoint and runtime wrapper prefixes without conflating MTP."""
    name = name.lstrip(".").replace(".self_attn.", ".")
    for wrapper in (
        "model.language_model.",
        "language_model.model.",
        "language_model.",
        "model.",
    ):
        if name.startswith(wrapper):
            return name.removeprefix(wrapper)
    return name


class _CheckpointTensorManifest:
    """Immutable index of dense vs quantized checkpoint modules.

    ``__deepcopy__`` returns ``self`` in O(1) because ``get_linear_quant_method``
    deep-copies the quantization config once per linear layer.
    """

    def __init__(
        self,
        weight_modules: Iterable[str],
        qweight_modules: Iterable[str],
    ) -> None:
        self.weight_modules = frozenset(m.lstrip(".") for m in weight_modules if m)
        self.qweight_modules = frozenset(m.lstrip(".") for m in qweight_modules if m)
        self.canon_weight_modules = frozenset(
            _canonicalize_module_prefix(m) for m in self.weight_modules
        )
        self.canon_qweight_modules = frozenset(
            _canonicalize_module_prefix(m) for m in self.qweight_modules
        )

    @classmethod
    def from_tensor_names(
        cls, tensor_names: Iterable[str]
    ) -> _CheckpointTensorManifest:
        weight_modules: set[str] = set()
        qweight_modules: set[str] = set()
        for name in tensor_names:
            if name.endswith(".weight"):
                weight_modules.add(name.removesuffix(".weight"))
            elif name.endswith(".qweight"):
                qweight_modules.add(name.removesuffix(".qweight"))
        return cls(weight_modules, qweight_modules)

    def __deepcopy__(self, memo: dict[int, Any]) -> _CheckpointTensorManifest:
        return self

    def with_weight_name_mapper(
        self, hf_to_sglang_mapper: WeightsMapper
    ) -> _CheckpointTensorManifest:
        def _map_set(modules: frozenset[str]) -> set[str]:
            mapped_set = set(modules)
            for mod in modules:
                mapped = hf_to_sglang_mapper._map_name(f"{mod}.weight")
                if mapped is not None and mapped.endswith(".weight"):
                    mapped_set.add(mapped.removesuffix(".weight"))
            return mapped_set

        return _CheckpointTensorManifest(
            _map_set(self.weight_modules),
            _map_set(self.qweight_modules),
        )

    def classify_module(self, target: str) -> Optional[str]:
        raw_target = target.lstrip(".")
        has_dense = raw_target in self.weight_modules
        has_quant = raw_target in self.qweight_modules
        if not (has_dense or has_quant):
            canon = _canonicalize_module_prefix(raw_target)
            has_dense = canon in self.canon_weight_modules
            has_quant = canon in self.canon_qweight_modules
        if has_dense and has_quant:
            raise ValueError(
                f"Checkpoint contains both dense '.weight' and quantized "
                f"'.qweight' tensors for '{target}'."
            )
        if has_quant:
            return "quantized"
        if has_dense:
            return "dense"
        return None

    def is_fused_layer_dense(
        self, prefix: str, shard_paths: Iterable[str], *, require_all: bool
    ) -> bool:
        states = {path: self.classify_module(path) for path in shard_paths}
        if require_all and None in states.values():
            missing = [path for path, state in states.items() if state is None]
            raise ValueError(
                f"Checkpoint is missing shards for fused layer '{prefix}': {missing}."
            )
        if "dense" in states.values() and "quantized" in states.values():
            raise ValueError(
                f"Detected mixed dense and quantized shards for fused layer "
                f"'{prefix}' in checkpoint ({states}). "
                "All shards of a fused layer must share the same precision."
            )
        return all(state == "dense" for state in states.values())


class _CheckpointMixin:
    _checkpoint_tensor_manifest: Optional[_CheckpointTensorManifest] = None

    def set_checkpoint_tensor_names(
        self, tensor_names: Optional[Iterable[str]]
    ) -> None:
        if tensor_names is None:
            self._checkpoint_tensor_manifest = None
        else:
            self._checkpoint_tensor_manifest = (
                _CheckpointTensorManifest.from_tensor_names(tensor_names)
            )

    def apply_weight_name_mapper(self, hf_to_sglang_mapper: WeightsMapper) -> None:
        if self._checkpoint_tensor_manifest is not None:
            self._checkpoint_tensor_manifest = (
                self._checkpoint_tensor_manifest.with_weight_name_mapper(
                    hf_to_sglang_mapper
                )
            )
