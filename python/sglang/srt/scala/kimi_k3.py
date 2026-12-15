# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed SCALA contract for the native Kimi K3 text model."""

from __future__ import annotations

from collections.abc import Sequence

from sglang.srt.scala.kimi import kda_resident_layer_ids, mla_resident_layer_ids

KIMI_K3_ARCHITECTURE = "KimiK3ForConditionalGeneration"
KIMI_K3_MODEL_TYPE = "kimi_k3"
KIMI_K3_LAYER_COUNT = 93
KIMI_K3_MLA_LAYER_IDS = tuple(range(3, 92, 4)) + (92,)
KIMI_K3_KDA_LAYER_IDS = tuple(
    layer_id
    for layer_id in range(KIMI_K3_LAYER_COUNT)
    if layer_id not in KIMI_K3_MLA_LAYER_IDS
)


def kimi_k3_resident_layer_ids(layer_ids: Sequence[int] | None) -> tuple[int, ...]:
    """Resident KDA layers for K3, validated against its 69 KDA / 24 MLA topology."""
    return kda_resident_layer_ids(
        layer_ids,
        kda_layer_ids=KIMI_K3_KDA_LAYER_IDS,
        mla_layer_ids=KIMI_K3_MLA_LAYER_IDS,
        layer_count=KIMI_K3_LAYER_COUNT,
        model_name="Kimi K3",
    )


def kimi_k3_mla_resident_layer_ids(
    layer_ids: Sequence[int] | None,
) -> tuple[int, ...]:
    """Resident MLA layers for K3 (one HBM arena each), same validation."""
    return mla_resident_layer_ids(
        layer_ids,
        kda_layer_ids=KIMI_K3_KDA_LAYER_IDS,
        mla_layer_ids=KIMI_K3_MLA_LAYER_IDS,
        layer_count=KIMI_K3_LAYER_COUNT,
        model_name="Kimi K3",
    )


def is_kimi_k3_architecture(config) -> bool:
    return config.model_type == KIMI_K3_MODEL_TYPE and tuple(
        config.architectures or ()
    ) == (KIMI_K3_ARCHITECTURE,)


def kimi_k3_text_config(config):
    if not is_kimi_k3_architecture(config):
        raise ValueError(f"Kimi K3 SCALA requires the native {KIMI_K3_ARCHITECTURE}")
    text_config = getattr(config, "text_config", None)
    if text_config is None:
        raise ValueError("Kimi K3 SCALA requires a text_config")
    return text_config


def check_kimi_k3_config(config) -> None:
    """Validate the exact state ABI used by the native K3 kernels and pools."""
    text_config = kimi_k3_text_config(config)
    if not getattr(config, "language_only", False):
        raise ValueError("Kimi K3 SCALA currently requires --language-only")
    if text_config.model_type != "kimi_linear":
        raise ValueError("Kimi K3 SCALA requires a kimi_linear text config")
    if text_config.num_hidden_layers != KIMI_K3_LAYER_COUNT:
        raise ValueError("Kimi K3 SCALA metadata requires 93 text layers")
    if tuple(text_config.linear_layer_ids) != KIMI_K3_KDA_LAYER_IDS:
        raise ValueError("Kimi K3 KDA topology mismatch")
    if tuple(text_config.full_attention_layer_ids) != KIMI_K3_MLA_LAYER_IDS:
        raise ValueError("Kimi K3 MLA topology mismatch")
    if (
        text_config.num_attention_heads != 96
        or text_config.kv_lora_rank != 512
        or text_config.qk_rope_head_dim != 64
        or text_config.v_head_dim != 128
        or not text_config.mla_use_nope
    ):
        raise ValueError("Kimi K3 MLA state geometry mismatch")

    linear = text_config.linear_attn_config
    expected = {
        "num_heads": 96,
        "head_dim": 128,
        "short_conv_kernel_size": 4,
        "use_full_rank_gate": True,
    }
    if not isinstance(linear, dict) or any(
        linear.get(name) != value for name, value in expected.items()
    ):
        raise ValueError("Kimi K3 KDA state geometry mismatch")


def check_kimi_k3_tp_size(config, *, tp_size: int) -> None:
    """Validate plain TP against every native attention-sharded axis."""
    if type(tp_size) is not int or tp_size < 1:
        raise ValueError("Kimi K3 SCALA requires a positive integer TP size")
    text_config = kimi_k3_text_config(config)
    kda_heads = text_config.linear_attn_config["num_heads"]
    mla_heads = text_config.num_attention_heads
    if kda_heads % tp_size != 0 or mla_heads % tp_size != 0:
        raise ValueError(
            "Kimi K3 SCALA TP size must divide both native head counts "
            f"(KDA={kda_heads}, MLA={mla_heads}); got TP{tp_size}"
        )


def check_kimi_k3_parallelism(config, *, tp_size: int, dcp_size: int = 1) -> None:
    """Validate the admitted TP and DCP topology for K3.

    TP16/DCP16 is an experimental qualification target, not a benchmark claim.
    """
    check_kimi_k3_config(config)
    check_kimi_k3_tp_size(config, tp_size=tp_size)
    if dcp_size == 1:
        return
    # TP8/DCP8 is the two-node deployment the paged layout and the DCP planner
    # already express (rank r owns virtual row v when v % dcp == r); it joins the
    # qualified list for the deployment study on 288 GB parts.
    if type(dcp_size) is not int or (tp_size, dcp_size) not in (
        (16, 2),
        (16, 16),
        (8, 8),
    ):
        raise ValueError(
            "Kimi K3 SCALA currently supports DCP only for TP16/DCP2, TP16/DCP16 "
            f"or TP8/DCP8; got TP{tp_size}/DCP{dcp_size}"
        )
