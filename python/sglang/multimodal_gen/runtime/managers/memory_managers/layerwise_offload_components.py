from collections.abc import Collection, Sequence

LAYERWISE_OFFLOAD_ALL_COMPONENTS = "all"
LAYERWISE_OFFLOAD_DIT_GROUP = "dit"
LAYERWISE_OFFLOAD_TEXT_ENCODER_GROUP = "text_encoder"
LAYERWISE_OFFLOAD_IMAGE_ENCODER_GROUP = "image_encoder"
LAYERWISE_OFFLOAD_VAE_GROUP = "vae"
LAYERWISE_OFFLOAD_DEFAULT_GROUP = "default"

# Which layers --dit-layerwise-resident-layers keeps on the GPU. Lives here
# rather than in layerwise_offload.py because server_args needs it for the CLI
# choices and layerwise_offload.py imports server_args, which would be a cycle.
RESIDENCY_POLICY_LEADING = "leading"
RESIDENCY_POLICY_STRIDED = "strided"
RESIDENCY_POLICIES = (RESIDENCY_POLICY_LEADING, RESIDENCY_POLICY_STRIDED)

# How long those layers stay. `stage`: placed when the component's stage starts
# running its layers for a request, released when that stage finishes, host
# copy kept. `permanent`: placed at load, no host copy, never released.
RESIDENCY_LIFETIME_STAGE = "stage"
RESIDENCY_LIFETIME_PERMANENT = "permanent"
RESIDENCY_LIFETIMES = (RESIDENCY_LIFETIME_STAGE, RESIDENCY_LIFETIME_PERMANENT)
# `forward` was the first name of `stage` and is still accepted.
RESIDENCY_LIFETIME_ALIASES = {"forward": RESIDENCY_LIFETIME_STAGE}


def normalize_residency_lifetime(value: str) -> str:
    return RESIDENCY_LIFETIME_ALIASES.get(value, value)


# Components whose layerwise policy has been validated as a better default than
# component-level CPU offload when the user has not pinned their placement.
LAYERWISE_OFFLOAD_DEFAULT_GROUP_COMPONENTS = (
    LAYERWISE_OFFLOAD_TEXT_ENCODER_GROUP,
    LAYERWISE_OFFLOAD_IMAGE_ENCODER_GROUP,
    LAYERWISE_OFFLOAD_VAE_GROUP,
)
DIT_COMPONENT_NAMES = frozenset(
    {
        "transformer",
        "video_dit",
        "audio_dit",
        "delight_transformer",
        "hy3dshape_model",
        "paint_transformer",
        "unconditional_transformer",
    }
)
LEGACY_DIT_OFFLOAD_COMPONENT_NAMES = frozenset(
    {
        "connectors",
        "dual_tower_bridge",
        "vision_language_encoder",
    }
)
VAE_COMPONENT_NAMES = frozenset(
    {
        "vae",
        "video_vae",
        "audio_vae",
        "vocoder",
        "spatial_upsampler",
        "latent_upscaler",
        "condition_image_encoder",
        "delight_vae",
        "diffusion_decoder",
        "hy3dshape_vae",
        "paint_vae",
        "sound_tokenizer",
    }
)
DEFAULT_LAYERWISE_VAE_COMPONENT_NAMES = frozenset(
    {
        "vae",
        "video_vae",
        "condition_image_encoder",
        "delight_vae",
        "paint_vae",
    }
)
CPU_OFFLOAD_ALL_COMPONENTS = "all"


def component_base_name(component_name: str) -> str:
    prefix, separator, suffix = component_name.rpartition("_")
    if separator and suffix.isdigit():
        return prefix
    return component_name


def is_dit_component_name(component_name: str) -> bool:
    return component_base_name(component_name) in DIT_COMPONENT_NAMES


def is_legacy_dit_offload_component_name(component_name: str) -> bool:
    return (
        is_dit_component_name(component_name)
        or component_base_name(component_name) in LEGACY_DIT_OFFLOAD_COMPONENT_NAMES
    )


def normalize_cpu_offload_components(
    component_names: str | Sequence[str] | None,
) -> list[str] | None:
    """Normalize component keys accepted by ``--cpu-offload-components``."""
    if component_names is None:
        return None

    raw_components = (
        [component_names] if isinstance(component_names, str) else component_names
    )
    normalized_components: list[str] = []
    for raw_component in raw_components:
        if not isinstance(raw_component, str):
            raise ValueError(f"Invalid CPU offload component name: {raw_component}.")
        normalized_components.extend(
            component_name
            for value in raw_component.split(",")
            if (component_name := value.strip().replace("-", "_").lower())
        )

    unique_components = list(dict.fromkeys(normalized_components))
    if "none" in unique_components:
        if len(unique_components) != 1:
            raise ValueError("'none' cannot be combined with other components.")
        return []
    return unique_components or None


def cpu_offload_component_matches(
    component_name: str,
    selected_component_names: Collection[str] | None,
) -> bool:
    if selected_component_names is None:
        return False
    if CPU_OFFLOAD_ALL_COMPONENTS in selected_component_names:
        return True
    if component_name in selected_component_names:
        return True
    if LAYERWISE_OFFLOAD_DIT_GROUP in selected_component_names:
        return is_legacy_dit_offload_component_name(component_name)
    if LAYERWISE_OFFLOAD_TEXT_ENCODER_GROUP in selected_component_names:
        return is_text_encoder_component_name(component_name)
    if LAYERWISE_OFFLOAD_IMAGE_ENCODER_GROUP in selected_component_names:
        return is_legacy_image_encoder_offload_component_name(component_name)
    if LAYERWISE_OFFLOAD_VAE_GROUP in selected_component_names:
        return is_vae_component_name(component_name)
    return False


def is_text_encoder_component_name(component_name: str) -> bool:
    return component_name.startswith("text_encoder") or component_name.endswith(
        "text_encoder"
    )


def is_image_encoder_component_name(component_name: str) -> bool:
    return component_base_name(component_name) in {
        "image_encoder",
        "hy3dshape_conditioner",
    }


def is_legacy_image_encoder_offload_component_name(component_name: str) -> bool:
    return (
        is_image_encoder_component_name(component_name)
        or component_base_name(component_name) == "condition_image_encoder"
    )


def is_vae_component_name(component_name: str) -> bool:
    return component_base_name(component_name) in VAE_COMPONENT_NAMES


def layerwise_component_matches_selection(
    component_name: str,
    selected_component_name: str,
) -> bool:
    """if the provided component_name (unnormalized, e.g., text_encoder_2)  matches with the selected_component_name (normalized)"""
    if selected_component_name == LAYERWISE_OFFLOAD_TEXT_ENCODER_GROUP:
        return is_text_encoder_component_name(component_name)
    if selected_component_name == LAYERWISE_OFFLOAD_IMAGE_ENCODER_GROUP:
        return is_image_encoder_component_name(component_name)
    if selected_component_name == LAYERWISE_OFFLOAD_VAE_GROUP:
        # `vae` is a default-policy selector; AV-side decoders remain explicit-only
        return component_name in DEFAULT_LAYERWISE_VAE_COMPONENT_NAMES
    return component_name == selected_component_name


def layerwise_component_matches_any_selection(
    component_name: str,
    selected_component_names: Collection[str],
) -> bool:
    return any(
        layerwise_component_matches_selection(component_name, selected_component_name)
        for selected_component_name in selected_component_names
    )


def expand_layerwise_offload_component_group(component_name: str) -> tuple[str, ...]:
    if component_name == LAYERWISE_OFFLOAD_DEFAULT_GROUP:
        return LAYERWISE_OFFLOAD_DEFAULT_GROUP_COMPONENTS
    return (component_name,)


def normalize_layerwise_offload_components(
    component_names: str | Sequence[str] | None,
) -> list[str] | None:
    if component_names is None:
        return None

    raw_components = (
        [component_names] if isinstance(component_names, str) else component_names
    )
    normalized_components: list[str] = []
    for raw_component in raw_components:
        if not isinstance(raw_component, str):
            raise ValueError(
                f"Invalid layerwise offload component name: {raw_component}."
            )
        for component_name in raw_component.split(","):
            component_name = component_name.strip().replace("-", "_").lower()
            if not component_name:
                continue
            for expanded_component_name in expand_layerwise_offload_component_group(
                component_name
            ):
                if expanded_component_name == LAYERWISE_OFFLOAD_ALL_COMPONENTS:
                    return [LAYERWISE_OFFLOAD_ALL_COMPONENTS]
                if expanded_component_name not in normalized_components:
                    normalized_components.append(expanded_component_name)

    return normalized_components or None
