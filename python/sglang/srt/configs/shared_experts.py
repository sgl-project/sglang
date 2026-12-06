"""Resolved shared-expert layout for one loaded model."""

import msgspec


class SharedExpertsConfig(msgspec.Struct, frozen=True):
    """Immutable layout shared by a model, its routers and its captured graphs."""

    fusion_disabled: bool = False
    num_fused_shared_experts: int = 0
    use_waterfill: bool = False
    # The model's MoE block appends the fused shared columns itself after
    # routing (with its own per-token weights), so the router writes none.
    appended_by_layer: bool = False

    @property
    def num_shared_topk_slots(self) -> int:
        """Shared id/weight slots the router emits, before Waterfill expansion."""
        if self.use_waterfill or self.appended_by_layer:
            return 0
        return self.num_fused_shared_experts

    @property
    def num_captured_shared_columns(self) -> int:
        """Shared columns in a captured routed-experts row: the router's, or
        the ones Waterfill appends. None when the MoE block appends them after
        the capture."""
        return 0 if self.appended_by_layer else self.num_fused_shared_experts


def default_shared_experts_config(args) -> SharedExpertsConfig:
    """Publication has no loaded model yet; retain only the startup intent."""
    return SharedExpertsConfig(fusion_disabled=args.disable_shared_experts_fusion)
