# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kimi-Linear-48B-A3B: two state families with independent arena pairs.

- ``kda`` (20 layers): recurrent per-request state (conv windows + temporal
  state) owned by native Mamba request slots, written back whole.
- ``mla`` (7 layers): paged latent KV rows, append rows written back exactly.

Only the audited 27-layer topology is supported; anything else fails closed.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence

from sglang.srt.scala.canonical import CanonicalHostStorage
from sglang.srt.scala.families import (
    Ownership,
    StateFamily,
    TensorGeometry,
    Writeback,
)

logger = logging.getLogger(__name__)

KIMI_LINEAR_48B_ARCHITECTURE = "KimiLinearForCausalLM"
KIMI_LINEAR_48B_MODEL_TYPE = "kimi_linear"
KIMI_LINEAR_48B_LAYER_COUNT = 27
KIMI_LINEAR_48B_MLA_LAYER_IDS = (3, 7, 11, 15, 19, 23, 26)
KIMI_LINEAR_48B_KDA_LAYER_IDS = tuple(
    layer_id
    for layer_id in range(KIMI_LINEAR_48B_LAYER_COUNT)
    if layer_id not in KIMI_LINEAR_48B_MLA_LAYER_IDS
)
KIMI_KDA_SLOT_BASE = 0
KIMI_MLA_SLOT_BASE = 2
KIMI_ARENA_COUNT = 2


def mla_arena_count(streamed_layer_count: int, *, layer_count: int) -> int:
    """``SGLANG_SCALA_MLA_ARENA_COUNT``: arenas the streamed MLA layers alternate over.

    2 is the default.  ``streamed_layer_count`` is the model's MLA layer count
    (``layer_count``: 7 for Kimi Linear 48B-A3B, 24 for Kimi K3) minus the MLA
    layers listed in ``--scala-resident-layers``, which own one arena each and
    are not streamed.  One arena per layer for the whole model is residency,
    not streaming, so that spelling is rejected in favour of the layer list.
    """
    raw = os.environ.get("SGLANG_SCALA_MLA_ARENA_COUNT", str(KIMI_ARENA_COUNT))
    try:
        count = int(raw)
    except ValueError as error:
        raise ValueError(
            f"SGLANG_SCALA_MLA_ARENA_COUNT must be an integer; got {raw!r}"
        ) from error
    if layer_count > 1 and count == layer_count:
        raise ValueError(
            f"SGLANG_SCALA_MLA_ARENA_COUNT={count} is one arena per MLA layer; keep "
            "MLA pages resident by listing the MLA layer IDs in "
            "--scala-resident-layers instead"
        )
    if not 1 <= count <= streamed_layer_count:
        raise ValueError(
            f"SGLANG_SCALA_MLA_ARENA_COUNT must be within 1..{streamed_layer_count} "
            f"(the streamed MLA layers); got {count}"
        )
    return count


def _resident_layer_ids(
    layer_ids: Sequence[int] | None,
    *,
    kda_layer_ids: tuple[int, ...],
    mla_layer_ids: tuple[int, ...],
    layer_count: int,
    model_name: str,
) -> tuple[int, ...]:
    """One startup placement, expressed in global model layer IDs.

    KDA IDs keep their complete native state pool in HBM; MLA IDs keep their
    token pages in one HBM arena per layer, with no canonical DRAM copy.
    """
    layers = tuple(layer_ids or ())
    if (
        any(type(layer) is not int for layer in layers)
        or len(set(layers)) != len(layers)
        or not set(layers).issubset((*kda_layer_ids, *mla_layer_ids))
    ):
        raise ValueError(
            f"Invalid --scala-resident-layers {layers}: select unique zero-based global "
            f"{model_name} layer IDs: KDA {kda_layer_ids} (native state pool stays in "
            f"HBM) or MLA {mla_layer_ids} (one HBM arena per layer); negative IDs, "
            f"IDs >= {layer_count}, and duplicates are not supported."
        )
    return tuple(sorted(layers))


def kda_resident_layer_ids(
    layer_ids: Sequence[int] | None,
    *,
    kda_layer_ids: tuple[int, ...] = KIMI_LINEAR_48B_KDA_LAYER_IDS,
    mla_layer_ids: tuple[int, ...] = KIMI_LINEAR_48B_MLA_LAYER_IDS,
    layer_count: int = KIMI_LINEAR_48B_LAYER_COUNT,
    model_name: str = "Kimi Linear 48B-A3B",
) -> tuple[int, ...]:
    """The KDA part of the validated selection (defaults: Kimi Linear 48B-A3B)."""
    selected = _resident_layer_ids(
        layer_ids,
        kda_layer_ids=kda_layer_ids,
        mla_layer_ids=mla_layer_ids,
        layer_count=layer_count,
        model_name=model_name,
    )
    return tuple(layer for layer in selected if layer in kda_layer_ids)


def mla_resident_layer_ids(
    layer_ids: Sequence[int] | None,
    *,
    kda_layer_ids: tuple[int, ...] = KIMI_LINEAR_48B_KDA_LAYER_IDS,
    mla_layer_ids: tuple[int, ...] = KIMI_LINEAR_48B_MLA_LAYER_IDS,
    layer_count: int = KIMI_LINEAR_48B_LAYER_COUNT,
    model_name: str = "Kimi Linear 48B-A3B",
) -> tuple[int, ...]:
    """The MLA part of the validated selection (defaults: Kimi Linear 48B-A3B)."""
    selected = _resident_layer_ids(
        layer_ids,
        kda_layer_ids=kda_layer_ids,
        mla_layer_ids=mla_layer_ids,
        layer_count=layer_count,
        model_name=model_name,
    )
    return tuple(layer for layer in selected if layer in mla_layer_ids)


def is_kimi_linear_48b_architecture(config) -> bool:
    return config.model_type == KIMI_LINEAR_48B_MODEL_TYPE and tuple(
        config.architectures or ()
    ) == (KIMI_LINEAR_48B_ARCHITECTURE,)


def check_kimi_linear_48b_config(config) -> None:
    """Fail closed unless the config is exactly the audited topology."""
    if not is_kimi_linear_48b_architecture(config):
        raise ValueError(
            f"Kimi Linear SCALA requires the native {KIMI_LINEAR_48B_ARCHITECTURE}"
        )
    if config.num_hidden_layers != KIMI_LINEAR_48B_LAYER_COUNT:
        raise ValueError("Kimi Linear 48B SCALA metadata requires 27 layers")
    if tuple(config.linear_layer_ids) != KIMI_LINEAR_48B_KDA_LAYER_IDS:
        raise ValueError("Kimi Linear 48B KDA topology mismatch")
    if tuple(config.full_attention_layer_ids) != KIMI_LINEAR_48B_MLA_LAYER_IDS:
        raise ValueError("Kimi Linear 48B MLA topology mismatch")


def check_kimi_linear_48b_parallelism(
    config, *, tp_size: int, dcp_size: int = 1
) -> None:
    """Validate SCALA against native Kimi TP and DCP geometry.

    SCALA mirrors the native rank-local cache tensors and does not communicate
    state between ranks. TP must partition both native head geometries; the
    initial DCP slice is deliberately limited to the qualified TP2/DCP2
    topology.
    """
    check_kimi_linear_48b_config(config)
    check_kimi_linear_48b_tp_size(config, tp_size=tp_size)
    if dcp_size == 1:
        return
    if (tp_size, dcp_size) != (2, 2):
        raise ValueError(
            "Kimi Linear SCALA currently supports DCP only for TP2/DCP2; "
            f"got TP{tp_size}/DCP{dcp_size}"
        )


def check_kimi_linear_48b_tp_size(config, *, tp_size: int) -> None:
    """Validate TP after the caller has validated the Kimi model topology."""
    if type(tp_size) is not int or tp_size < 1:
        raise ValueError("Kimi Linear SCALA requires a positive integer TP size")

    kda_heads = config.linear_attn_config["num_heads"]
    mla_heads = config.num_attention_heads
    if kda_heads % tp_size != 0 or mla_heads % tp_size != 0:
        raise ValueError(
            "Kimi Linear SCALA TP size must divide both native head counts "
            f"(KDA={kda_heads}, MLA={mla_heads}); got TP{tp_size}"
        )


def build_kimi_families(
    *,
    mla_arenas: Sequence,
    mla_host: CanonicalHostStorage | None,
    kda_arena_tensors: Sequence[Sequence],
    kda_hosts: Sequence[CanonicalHostStorage],
    kda_zero_rows: Sequence,
    page_size: int,
    kda_layer_ids: tuple[int, ...] = KIMI_LINEAR_48B_KDA_LAYER_IDS,
    mla_layer_ids: tuple[int, ...] = KIMI_LINEAR_48B_MLA_LAYER_IDS,
) -> tuple[StateFamily, ...]:
    """Build the streamed families (kda, mla) from arenas and canonical storages.

    ``kda_layer_ids`` / ``mla_layer_ids`` are the *streamed* layers of each
    kind; explicitly resident layers own native HBM state and have no family.
    ``mla_arenas[a]`` is arena ``a``'s ``[slots, 1, kv_dim]`` rows and
    ``mla_host.layers`` the canonical copy of each streamed MLA layer, in
    ``mla_layer_ids`` order; ``kda_arena_tensors[t][a]`` is state tensor ``t``
    (conv windows..., temporal) in arena ``a`` with ``[slots, ...]`` rows;
    ``kda_hosts[t]`` its canonical copy; ``kda_zero_rows[t]`` pinned
    ``[slots, ...]`` zeros (fresh-slot H2D source).
    """
    if not (len(kda_arena_tensors) == len(kda_hosts) == len(kda_zero_rows)):
        raise ValueError("SCALA Kimi KDA state tensor counts differ")
    if bool(mla_layer_ids) != (mla_host is not None and len(mla_arenas) > 0):
        raise ValueError("SCALA Kimi streamed MLA layers, arenas and host disagree")
    kda = (
        StateFamily(
            name="kda",
            layer_ids=kda_layer_ids,
            ownership=Ownership.REQUEST_SLOTS,
            writeback=Writeback.FULL_STATE,
            slot_base=KIMI_KDA_SLOT_BASE,
            arena_count=KIMI_ARENA_COUNT,
            tensors=tuple(
                TensorGeometry.from_layers(
                    host_layers=host.layers, arena_layers=arenas, zero_rows=zero_rows
                )
                for host, arenas, zero_rows in zip(
                    kda_hosts, kda_arena_tensors, kda_zero_rows
                )
            ),
        )
        if kda_layer_ids
        else None
    )
    if not mla_layer_ids:
        if kda is None:
            raise ValueError("SCALA needs at least one streamed state family")
        logger.info("SCALA MLA family: none, every MLA layer is resident")
        return (kda,)
    mla = StateFamily(
        name="mla",
        layer_ids=mla_layer_ids,
        ownership=Ownership.TOKEN_PAGES,
        writeback=Writeback.APPEND_ROWS,
        slot_base=KIMI_MLA_SLOT_BASE if kda is not None else 0,
        arena_count=len(mla_arenas),
        page_size=page_size,
        tensors=(
            TensorGeometry.from_layers(
                host_layers=mla_host.layers, arena_layers=mla_arenas
            ),
        ),
    )
    logger.info(
        "SCALA MLA family: %d streamed layers, %d arenas",
        mla.layer_count,
        len(mla_arenas),
    )
    return (kda, mla) if kda is not None else (mla,)
