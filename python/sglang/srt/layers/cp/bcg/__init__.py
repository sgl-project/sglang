"""Strategy dispatch for prefill context parallel CUDA graphs."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolved_view,
    resolving_view,
)
from sglang.srt.layers.cp.base import (
    ContextParallelStrategyKind,
    CPAttentionBackendKind,
)

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs


PREFILL_CP_BCG_SUPPORTED_COMBINATIONS: set[
    tuple[ContextParallelStrategyKind, CPAttentionBackendKind]
] = {
    (ContextParallelStrategyKind.ZIGZAG, CPAttentionBackendKind.TRTLLM_MHA),
    (ContextParallelStrategyKind.INTERLEAVE, CPAttentionBackendKind.DSA),
    (ContextParallelStrategyKind.INTERLEAVE, CPAttentionBackendKind.DSV4),
}


def get_cp_bcg_input_type(
    strategy: ContextParallelStrategyKind,
    attention_backend: CPAttentionBackendKind = CPAttentionBackendKind.DSA,
):
    # Keep runtime adapters lazy: config resolution also queries CP BCG support.
    if strategy == ContextParallelStrategyKind.INTERLEAVE:
        if attention_backend == CPAttentionBackendKind.DSV4:
            from sglang.srt.layers.cp.bcg.dsv4_bcg import DSV4CPBCGInput

            return DSV4CPBCGInput
        from sglang.srt.layers.cp.bcg.interleave_bcg import InterleaveCPBCGInput

        return InterleaveCPBCGInput
    if strategy == ContextParallelStrategyKind.ZIGZAG:
        from sglang.srt.layers.cp.bcg.zigzag_bcg import ZigzagCPBCGInput

        return ZigzagCPBCGInput
    raise ValueError(f"Unsupported CP BCG strategy: {strategy}")


def supports_prefill_cp_bcg(server_args: ServerArgs) -> bool:
    """Return whether the selected prefill-CP configuration supports BCG."""

    cfg = resolving_view(server_args)
    resolved = resolved_view(server_args)
    # Pipeline parallelism is decided per strategy in its ``supports``.
    if not (cfg.enable_prefill_cp and resolved.attn_cp_size == cfg.tp_size):
        return False
    prefill_attention_backend, _ = attention_backends_of(resolved)
    try:
        combination = (
            ContextParallelStrategyKind.from_string(cfg.cp_strategy),
            CPAttentionBackendKind.from_string(prefill_attention_backend),
        )
    except ValueError:
        # Other backends (or an unresolved backend/strategy) cannot use CP BCG.
        return False
    if combination not in PREFILL_CP_BCG_SUPPORTED_COMBINATIONS:
        return False
    input_type = get_cp_bcg_input_type(*combination)
    # Decoder bounded-tail replay needs an adapter that runs the late layers
    # over CP tail rows. Feature validation runs before automatic CP graph
    # selection, so keep the eager choice for the other adapters.
    if (
        cfg.enable_decoder_swa_bounded_replay
        and not input_type.supports_decoder_bounded_replay
    ):
        return False
    return input_type.supports(server_args)
