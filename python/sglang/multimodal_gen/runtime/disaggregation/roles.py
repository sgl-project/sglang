# SPDX-License-Identifier: Apache-2.0
"""Role definitions for diffusion pipeline disaggregation."""

from collections.abc import Mapping
from enum import Enum

_ROLE_ALIASES = {"denoising": "denoiser", "ed": "encoder_decoder"}


def _matches_component_type(component_name: str, component_type: str) -> bool:
    prefix = f"{component_type}_"
    return component_name == component_type or (
        component_name.startswith(prefix) and component_name[len(prefix) :].isdigit()
    )


class RoleType(str, Enum):
    MONOLITHIC = "monolithic"
    ENCODER = "encoder"
    PROMPT_ENCODER = "prompt_encoder"
    IMAGE_ENCODER = "image_encoder"
    DENOISER = "denoiser"
    DECODER = "decoder"
    ENCODER_DECODER = "encoder_decoder"
    SERVER = "server"  # Head node (no GPU, routes requests)

    @property
    def is_input_encoder(self) -> bool:
        return self in (
            RoleType.ENCODER,
            RoleType.PROMPT_ENCODER,
            RoleType.ENCODER_DECODER,
        )

    @property
    def is_decoder(self) -> bool:
        return self in (RoleType.DECODER, RoleType.ENCODER_DECODER)

    @property
    def is_transfer_receiver(self) -> bool:
        return self in (
            RoleType.IMAGE_ENCODER,
            RoleType.DENOISER,
            RoleType.DECODER,
            RoleType.ENCODER_DECODER,
        )

    def includes_stage(self, affinity: "RoleType") -> bool:
        return (
            self == RoleType.MONOLITHIC
            or self == affinity
            or (
                self == RoleType.ENCODER
                and affinity in (RoleType.PROMPT_ENCODER, RoleType.IMAGE_ENCODER)
            )
            or (
                self == RoleType.ENCODER_DECODER
                and affinity
                in (
                    RoleType.ENCODER,
                    RoleType.PROMPT_ENCODER,
                    RoleType.IMAGE_ENCODER,
                    RoleType.DECODER,
                )
            )
        )

    def includes_module_role(self, module_role: "RoleType") -> bool:
        return (
            self == RoleType.MONOLITHIC
            or self == module_role
            or (
                self == RoleType.ENCODER_DECODER
                and module_role in (RoleType.ENCODER, RoleType.DECODER)
            )
        )

    @classmethod
    def from_string(cls, value: str) -> "RoleType":
        v = _ROLE_ALIASES.get(value.lower(), value.lower())
        try:
            return cls(v)
        except ValueError:
            raise ValueError(
                f"Invalid role: {value}. Must be one of: {', '.join([r.value for r in cls])}"
            ) from None

    @classmethod
    def choices(cls) -> list[str]:
        return [role.value for role in cls] + sorted(_ROLE_ALIASES)


def get_module_role(module_name: str) -> "RoleType | None":
    """Classify a module name to its primary role. Returns None for shared modules."""
    encoder_prefixes = (
        "text_encoder",
        "tokenizer",
        "image_encoder",
        "image_processor",
        "processor",
        "connectors",
        "duration_head",
        "vision_language_encoder",
    )
    if any(
        module_name == p or module_name.startswith(p + "_") for p in encoder_prefixes
    ):
        return RoleType.ENCODER

    if module_name in {"hy3dshape_conditioner", "hy3dshape_image_processor"}:
        return RoleType.ENCODER

    denoising_prefixes = (
        "transformer",
        "unconditional_transformer",
        "video_dit",
        "audio_dit",
        "dual_tower_bridge",
    )
    if any(
        module_name == p or module_name.startswith(p + "_") for p in denoising_prefixes
    ):
        return RoleType.DENOISER

    if module_name == "hy3dshape_model":
        return RoleType.DENOISER

    decoder_prefixes = (
        "vae",
        "audio_vae",
        "video_vae",
        "vocoder",
        "diffusion_decoder",
    )
    if any(
        module_name == p or module_name.startswith(p + "_") for p in decoder_prefixes
    ):
        return RoleType.DECODER

    if module_name == "hy3dshape_vae":
        return RoleType.DECODER

    return None


def filter_modules_for_role(
    module_names: list[str],
    role: "RoleType",
    *,
    extra_allowed_modules: set[str] | None = None,
    structural_component_names: Mapping[str, str] | None = None,
) -> list[str]:
    """Filter module names to only those needed by the given role."""
    if role in (RoleType.MONOLITHIC, RoleType.SERVER):
        return module_names

    extra_allowed_modules = extra_allowed_modules or set()
    structural_component_names = structural_component_names or {}
    filtered = []
    for name in module_names:
        structural_name = structural_component_names.get(name, name)
        module_role = get_module_role(structural_name)

        if module_role is None:
            filtered.append(name)
        elif role.includes_module_role(module_role):
            filtered.append(name)
        elif (
            name in extra_allowed_modules
            or structural_name in extra_allowed_modules
            or any(
                _matches_component_type(structural_name, component_type)
                for component_type in extra_allowed_modules
            )
        ):
            filtered.append(name)

    return filtered
