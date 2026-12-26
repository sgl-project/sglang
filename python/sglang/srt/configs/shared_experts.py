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
    # MoE layers that keep their shared expert standalone although the model
    # fuses, by the index the model's checkpoint numbers them with.
    unfused_layers: frozenset[int] = frozenset()
    # Under EP > 1 every rank holds a replica of the fused shared expert, and row m's shared
    # slot is id num_routed + (m % ep_size): rank r computes the shared expert for its stripe
    # of the (TP-replicated) rows only, with weight 1 (no 1 / ep_size scaling).
    striped_ep_slots: bool = False

    @property
    def num_shared_topk_slots(self) -> int:
        """Shared id/weight slots the router emits, before Waterfill expansion."""
        if self.use_waterfill or self.appended_by_layer:
            return 0
        return self.num_fused_shared_experts

    @property
    def num_captured_shared_columns(self) -> int:
        """Shared columns captured after the routed ids; zero if appended later."""
        return 0 if self.appended_by_layer else self.num_fused_shared_experts

    def for_layer(self, index: int) -> "SharedExpertsConfig":
        """The layout one MoE layer is built with."""
        if index not in self.unfused_layers:
            return self
        return msgspec.structs.replace(
            self, fusion_disabled=True, num_fused_shared_experts=0
        )


def default_shared_experts_config(args) -> SharedExpertsConfig:
    """Publication has no loaded model yet; retain only the startup intent."""
    return SharedExpertsConfig(fusion_disabled=args.disable_shared_experts_fusion)
