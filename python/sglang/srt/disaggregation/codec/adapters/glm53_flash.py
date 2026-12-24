"""GLM-5.3-Flash model codec adapter.

Handoff set per the project component table (verified 2026-11-26):
  c_KV     11 DSA layers x 1536 tokens x 512 dims x bf16 = 1.5 MiB/frame
  idx_k    11 DSA layers x 1536 tokens x 128 dims x bf16 = 0.375 MiB/frame
  idx_tail 11 DSA layers x 2 KiB per request (rolling, final chunk only)
  kda_conv 34 KDA layers x 18 KiB per rank at TP8 (rolling, final chunk)
  kda_state 34 KDA layers x 512 KiB per rank at TP8, fp32 (rolling, final)

Sizing derives from the served config where the mapping is direct
(kv_lora_rank, index_head_dim, KDA head geometry). Sizes are LOGICAL
(unsharded): the wire planner divides them by the TARGET tp for split
components, so asymmetric TP (P4 -> D8) works without changing this file -
replicated KV/index streams are planned once, KDA state is split per
target rank. The KDA conv channel width stays a project-table constant
until the frozen representation spec lands; it is marked below.
"""

from __future__ import annotations

from typing import Optional

from sglang.srt.disaggregation.codec.adapters.base import (
    ComponentKind,
    ComponentSpec,
    ModelCodecAdapter,
    ShardRoute,
)
from sglang.srt.disaggregation.codec.pack import FLAG_OPAQUE
from sglang.srt.disaggregation.codec.spi import ComponentId, ScalarType, SelfCheckReport

BF16_BYTES = 2
FP32_BYTES = 4
# Project component table constant (GLM-5.3-Flash KDA conv channel width).
# The table splits it by TP8 to 18,432 B per layer per rank. Re-derive from
# the frozen representation spec before changing.
KDA_CONV_CHANNELS = 24576
KDA_CONV_TAPS = 3
# idx_tail leading factor from the same table (tail window count).
IDX_TAIL_WINDOWS = 2
DEFAULT_BLOCK_TOKENS = 1536


def _cfg(cfg, key, default=None):
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _dsa_and_kda_layers(text_config) -> tuple[list[int], list[int]]:
    linear = _cfg(text_config, "linear_attn_config") or {}
    kda = list(_cfg(linear, "kda_layers") or [])
    full = list(_cfg(linear, "full_attn_layers") or [])
    if kda or full:
        return sorted(full), sorted(kda)
    num_layers = int(_cfg(text_config, "num_hidden_layers"))
    layer_types = _cfg(text_config, "layer_types") or []
    dsa, kda = [], []
    for idx in range(num_layers):
        kind = layer_types[idx] if idx < len(layer_types) else "linear_attention"
        (kda if kind == "linear_attention" else dsa).append(idx)
    return dsa, kda


class Glm53FlashAdapter(ModelCodecAdapter):
    model_types = ("glm5_next_text", "glm5.3-flash")
    architectures = ("Glm5NextForConditionalGeneration",)
    profile_name = "glm53_flash"

    def block_tokens(self) -> int:
        return DEFAULT_BLOCK_TOKENS

    def page_granularity(
        self, text_config, native_page_size: Optional[int] = None
    ) -> int:
        # Native source page from the serving pool; DSA forces 64 * index_kpool.
        # The wire pool page is sized by chunk_tokens, not by this value.
        return native_page_size or 64

    def components(
        self, text_config, tp_size: int, native_page_size: Optional[int] = None
    ) -> tuple[ComponentSpec, ...]:
        if tp_size <= 0:
            raise ValueError(f"tp_size must be positive, got {tp_size}")
        # 64 is the contract default for callers that have no serving pool.
        page = native_page_size or 64
        # tp_size gates divisibility only; declared sizes stay logical.
        dsa_layers, kda_layers = _dsa_and_kda_layers(text_config)
        kv_lora_rank = int(_cfg(text_config, "kv_lora_rank"))
        index_head_dim = int(_cfg(text_config, "index_head_dim"))
        # index_kpool compresses the fp8 indexer: several tokens share one
        # index slot, so the wire keeps the compressed per-slot row count
        # (index_page_size = page_size // index_kpool), not one row per token.
        index_kpool = int(_cfg(text_config, "index_kpool", 1))
        linear = _cfg(text_config, "linear_attn_config") or {}
        kda_heads = int(_cfg(linear, "num_heads"))
        kda_head_dim = int(_cfg(linear, "head_dim"))

        kda_state_bytes = kda_heads * kda_head_dim * kda_head_dim * FP32_BYTES
        kda_conv_bytes = KDA_CONV_TAPS * KDA_CONV_CHANNELS * BF16_BYTES
        if kda_state_bytes % tp_size or kda_conv_bytes % tp_size:
            raise ValueError(
                f"KDA state/conv bytes not divisible by tp={tp_size}: "
                f"state={kda_state_bytes}, conv={kda_conv_bytes}"
            )

        return (
            ComponentSpec(
                component=ComponentId.MLA_KV,
                kind=ComponentKind.TOKEN_SCALED,
                layers=tuple(dsa_layers),
                route=ShardRoute.REPLICATE,
                logical_axes="token,head,dim",
                # P KV pool is fp8 e4m3 with an fp32 scale per 128 values;
                # the wire target is bf16 (dequantized on export).
                src_dtype=ScalarType.FP8_E4M3,
                src_quant="blockwise_e4m3_128x128",
                logical_per_token_bytes=kv_lora_rank * BF16_BYTES,
                logical_elements_per_token=kv_lora_rank,
                valid_range_rule="valid_len_tail_crop",
                snapshot_boundary="per_block",
                # The wire payload covers whole native pages (a short tail
                # page rides along, waste accepted for step 1).
                src_page_tokens=page,
            ),
            ComponentSpec(
                component=ComponentId.IDX_K,
                kind=ComponentKind.TOKEN_SCALED,
                layers=tuple(dsa_layers),
                route=ShardRoute.REPLICATE,
                logical_axes="token,head,dim",
                # Indexer keys live in the same fp8 KV pool (NEEDS-CONFIRMATION:
                # contract lists kv_cache_dtype fp8 for the pool as a whole).
                # The wire keeps the compressed layout: one bf16 row per index
                # slot, and index_kpool tokens share a slot, so per-token
                # wire bytes divide by index_kpool.
                src_dtype=ScalarType.FP8_E4M3,
                src_quant="blockwise_e4m3_128x128",
                logical_per_token_bytes=(index_head_dim * BF16_BYTES) // index_kpool,
                logical_elements_per_token=index_head_dim // index_kpool,
                valid_range_rule="valid_len_tail_crop",
                snapshot_boundary="per_block",
                depends_on=(int(ComponentId.MLA_KV),),
                # Same native page as c_KV; per-token bytes already carry
                # the index_kpool compression (one slot per 4 tokens).
                src_page_tokens=page,
            ),
            ComponentSpec(
                component=ComponentId.IDX_TAIL,
                kind=ComponentKind.SNAPSHOT,
                layers=tuple(dsa_layers),
                route=ShardRoute.REPLICATE,
                logical_axes="window,kpool,dim",
                src_dtype=ScalarType.BF16,
                logical_snapshot_bytes=(
                    IDX_TAIL_WINDOWS * index_kpool * index_head_dim * BF16_BYTES
                ),
                logical_snapshot_elements=(
                    IDX_TAIL_WINDOWS * index_kpool * index_head_dim
                ),
                valid_range_rule="whole_snapshot",
                snapshot_boundary="final_chunk",
                depends_on=(int(ComponentId.IDX_K),),
                frame_flags=FLAG_OPAQUE,
            ),
            ComponentSpec(
                component=ComponentId.KDA_CONV,
                kind=ComponentKind.SNAPSHOT,
                layers=tuple(kda_layers),
                route=ShardRoute.SPLIT,
                logical_axes="tap,channel",
                src_dtype=ScalarType.BF16,
                logical_snapshot_bytes=kda_conv_bytes,
                logical_snapshot_elements=KDA_CONV_TAPS * KDA_CONV_CHANNELS,
                valid_range_rule="whole_snapshot",
                snapshot_boundary="final_chunk",
                frame_flags=FLAG_OPAQUE,
            ),
            ComponentSpec(
                component=ComponentId.KDA_RECURRENT,
                kind=ComponentKind.SNAPSHOT,
                layers=tuple(kda_layers),
                route=ShardRoute.SPLIT,
                logical_axes="head,dim,dim",
                src_dtype=ScalarType.FP32,
                logical_snapshot_bytes=kda_state_bytes,
                logical_snapshot_elements=(
                    kda_heads * kda_head_dim * kda_head_dim
                ),
                valid_range_rule="whole_snapshot",
                snapshot_boundary="final_chunk",
                frame_flags=FLAG_OPAQUE,
            ),
        )

    def selfcheck(self, text_config, tp_size: int) -> SelfCheckReport:
        report = super().selfcheck(text_config, tp_size)
        if not report.ok:
            return report
        dsa, kda = _dsa_and_kda_layers(text_config)
        num_layers = int(_cfg(text_config, "num_hidden_layers"))
        covered = set(dsa) | set(kda)
        if covered != set(range(num_layers)):
            missing = sorted(set(range(num_layers)) - covered)
            return SelfCheckReport(
                ok=False, detail=f"layer coverage gap, missing {missing}"
            )
        return SelfCheckReport(
            ok=True,
            detail=f"{len(dsa)} DSA + {len(kda)} KDA layers, tp={tp_size}",
        )

    def mla_layer_groups_for(
        self, text_config, group_size: int = 4
    ) -> tuple[tuple[int, ...], ...]:
        """Chunk-internal grouping hint for the layer-group pipeline: the 11
        MLA layers split into groups of group_size (4, 4, 3 for size 4)."""
        if group_size <= 0:
            raise ValueError(f"group_size must be positive, got {group_size}")
        dsa, _ = _dsa_and_kda_layers(text_config)
        return tuple(
            tuple(dsa[i:i + group_size]) for i in range(0, len(dsa), group_size)
        )
