# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.8-27B: recurrent GDN plus paged GQA state families.

The checkpoint is served by SGLang's Qwen3.5 implementation.  Its 64 language
layers repeat three GDN layers followed by one full-attention layer.  SCALA
keeps all logical state canonical in pinned host memory and binds the native
kernels to two GQA arenas and six GDN arenas.
"""

from __future__ import annotations

from collections.abc import Sequence

from sglang.srt.scala.canonical import CanonicalHostStorage
from sglang.srt.scala.dense_pool import ScalaDenseMHATokenToKVPool
from sglang.srt.scala.families import (
    Ownership,
    StateFamily,
    TensorGeometry,
    Writeback,
)
from sglang.srt.scala.qwen import build_qwen_family

QWEN38_27B_ARCHITECTURE = "Qwen3_5ForConditionalGeneration"
QWEN38_27B_MODEL_TYPE = "qwen3_5"
QWEN38_27B_TEXT_MODEL_TYPE = "qwen3_5_text"
QWEN38_27B_LAYER_COUNT = 64
QWEN38_27B_GQA_LAYER_IDS = tuple(range(3, QWEN38_27B_LAYER_COUNT, 4))
QWEN38_27B_GDN_LAYER_IDS = tuple(
    layer_id
    for layer_id in range(QWEN38_27B_LAYER_COUNT)
    if layer_id not in QWEN38_27B_GQA_LAYER_IDS
)
QWEN38_GDN_SLOT_BASE = 0
# Two groups of three recurrent layers let writeback progress around GQA fills.
QWEN38_GDN_ARENA_COUNT = 6
QWEN38_GQA_SLOT_BASE = QWEN38_GDN_ARENA_COUNT


def is_qwen38_27b_architecture(config) -> bool:
    return (
        config.model_type == QWEN38_27B_MODEL_TYPE
        and tuple(config.architectures or ()) == (QWEN38_27B_ARCHITECTURE,)
        and config.text_config.model_type == QWEN38_27B_TEXT_MODEL_TYPE
    )


def check_qwen38_27b_config(config) -> None:
    """Fail closed unless the language state has the audited 27B geometry."""
    if not is_qwen38_27b_architecture(config):
        raise ValueError(f"Qwen3.8-27B SCALA requires {QWEN38_27B_ARCHITECTURE}")
    text = config.text_config
    fields = (
        ("num_hidden_layers", text.num_hidden_layers, QWEN38_27B_LAYER_COUNT),
        ("full_attention_interval", text.full_attention_interval, 4),
        ("hidden_size", text.hidden_size, 5120),
        ("intermediate_size", text.intermediate_size, 17408),
        ("vocab_size", text.vocab_size, 248320),
        ("max_position_embeddings", text.max_position_embeddings, 262144),
        ("linear_conv_kernel_dim", text.linear_conv_kernel_dim, 4),
        ("linear_key_head_dim", text.linear_key_head_dim, 128),
        ("linear_value_head_dim", text.linear_value_head_dim, 128),
        ("linear_num_key_heads", text.linear_num_key_heads, 16),
        ("linear_num_value_heads", text.linear_num_value_heads, 48),
        ("num_attention_heads", text.num_attention_heads, 24),
        ("num_key_value_heads", text.num_key_value_heads, 4),
        ("head_dim", text.head_dim, 256),
        ("mamba_ssm_dtype", text.mamba_ssm_dtype, "float32"),
        ("output_gate_type", text.output_gate_type, "swish"),
    )
    for name, actual, value in fields:
        if actual != value:
            raise ValueError(
                f"Qwen3.8-27B SCALA requires {name}={value}; got {actual!r}"
            )
    if tuple(text.linear_layer_ids) != QWEN38_27B_GDN_LAYER_IDS:
        raise ValueError("Qwen3.8-27B GDN topology mismatch")
    if tuple(text.full_attention_layer_ids) != QWEN38_27B_GQA_LAYER_IDS:
        raise ValueError("Qwen3.8-27B GQA topology mismatch")


def build_qwen38_families(
    *,
    mha_pool: ScalaDenseMHATokenToKVPool,
    gdn_arena_tensors: Sequence[Sequence],
    gdn_hosts: Sequence[CanonicalHostStorage],
    gdn_zero_rows: Sequence,
) -> tuple[StateFamily, StateFamily]:
    if not (len(gdn_arena_tensors) == len(gdn_hosts) == len(gdn_zero_rows)):
        raise ValueError("SCALA Qwen3.8 GDN state tensor counts differ")
    if mha_pool.arena_count != 2:
        raise ValueError("SCALA Qwen3.8 requires two GQA arenas")
    gdn = StateFamily(
        name="gdn",
        layer_ids=QWEN38_27B_GDN_LAYER_IDS,
        ownership=Ownership.REQUEST_SLOTS,
        writeback=Writeback.FULL_STATE,
        slot_base=QWEN38_GDN_SLOT_BASE,
        arena_count=QWEN38_GDN_ARENA_COUNT,
        tensors=tuple(
            TensorGeometry.from_layers(
                host_layers=host.layers,
                arena_layers=arenas,
                zero_rows=zero_rows,
            )
            for host, arenas, zero_rows in zip(
                gdn_hosts, gdn_arena_tensors, gdn_zero_rows
            )
        ),
    )
    gqa = build_qwen_family(
        pool=mha_pool,
        layer_ids=QWEN38_27B_GQA_LAYER_IDS,
        slot_base=QWEN38_GQA_SLOT_BASE,
        name="gqa",
    )
    return gdn, gqa
