# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Assemble the SCALA engine for the supported model adapters.

This is the only place that knows which model gets which state-family table,
and it proves that the transfer geometry addresses exactly the arena buffers
the native kernels are bound to.  Anything else fails closed.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.kv.decl import STATE_PART
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.runtime_context import (
    get_disagg,
    get_memory,
    get_parallel,
    is_pure_pd_decode,
)
from sglang.srt.scala.arena import ArenaTransferMachine
from sglang.srt.scala.dense_pool import ScalaDenseMHATokenToKVPool
from sglang.srt.scala.engine import ScalaEngine
from sglang.srt.scala.families import Ownership, StateFamily
from sglang.srt.scala.hybrid_pool import (
    ScalaHybridLinearKVPool,
    ScalaHybridReqToTokenPool,
    ScalaKimiMLATokenToKVPool,
)
from sglang.srt.scala.kimi import (
    build_kimi_families,
    check_kimi_linear_48b_config,
    is_kimi_linear_48b_architecture,
    kda_resident_layer_ids,
)
from sglang.srt.scala.kimi_k3 import (
    KIMI_K3_KDA_LAYER_IDS,
    KIMI_K3_MLA_LAYER_IDS,
    check_kimi_k3_config,
    is_kimi_k3_architecture,
    kimi_k3_resident_layer_ids,
)
from sglang.srt.scala.qwen import build_qwen_family, is_qwen3_dense_architecture
from sglang.srt.scala.qwen38 import (
    build_qwen38_families,
    check_qwen38_27b_config,
    is_qwen38_27b_architecture,
)

logger = logging.getLogger(__name__)


def _check_kernel_binding(
    family: StateFamily, bound: Sequence[Sequence[torch.Tensor]]
) -> None:
    """``bound[o][t]`` is the buffer the kernel reads for layer ordinal ``o``,
    state tensor ``t``; it must be the arena the transfer program fills."""
    for ordinal, layer_tensors in enumerate(bound):
        arena = family.arena_of_ordinal(ordinal)
        for tensor, geometry in zip(layer_tensors, family.tensors, strict=True):
            if tensor.data_ptr() != int(geometry.arena_base[arena]):
                raise RuntimeError(
                    f"SCALA {family.name} layer {family.layer_ids[ordinal]} kernel buffer "
                    "is not the arena its transfers target"
                )


def _bound_recurrent_state(
    token_to_kv_pool, layer_ids: Sequence[int]
) -> list[tuple[torch.Tensor, ...]]:
    """Per layer, the state tensors SGLang's linear-attention kernels read:
    resolved through the KV pool's layer router, the route the backend binds."""
    router = token_to_kv_pool.layer_router
    if router.part_view(STATE_PART) is None:
        raise RuntimeError(
            "SCALA recurrent state is not bound to the KV pool's layer router"
        )
    bound = []
    for layer_id in layer_ids:
        kv = router.layer(layer_id, STATE_PART)
        state = kv.view.mamba2_layer_cache(kv.view_layer_id)
        bound.append((*state.conv, state.temporal))
    return bound


def _machine(
    families: tuple[StateFamily, ...], device: torch.device
) -> ArenaTransferMachine:
    from sglang.kernels.ops.kvcache.scala_transfer import (
        scala_enqueue_transfer_program,
        scala_memcpy_batch,
        scala_stream_wait_value32,
        scala_stream_write_value32,
    )

    slot_of_layer = {
        layer_id: family.slot_of_ordinal(ordinal)
        for family in families
        for ordinal, layer_id in enumerate(family.layer_ids)
    }
    return ArenaTransferMachine(
        device=device,
        slot_count=sum(family.arena_count for family in families),
        consumer_order=sorted(slot_of_layer),
        slot_of_layer=slot_of_layer,
        state_wait=scala_stream_wait_value32,
        state_write=scala_stream_write_value32,
        enqueue_program=scala_enqueue_transfer_program,
        copy_batch=scala_memcpy_batch,
    )


def _build_kimi(
    token_to_kv_pool,
    req_to_token_pool,
    *,
    kda_layer_ids: tuple[int, ...],
    mla_layer_ids: tuple[int, ...],
    resident_ids: tuple[int, ...],
    req_pool_type: type[HybridReqToTokenPool],
) -> ScalaEngine:
    if not isinstance(token_to_kv_pool, ScalaHybridLinearKVPool):
        raise RuntimeError("SCALA Kimi requires the SCALA hybrid KV pool")
    if not isinstance(req_to_token_pool, HybridReqToTokenPool):
        raise RuntimeError(
            "SCALA Kimi requires a native-compatible hybrid request pool"
        )
    mla_pool = token_to_kv_pool.full_kv_pool
    if (
        not isinstance(mla_pool, ScalaKimiMLATokenToKVPool)
        or tuple(mla_pool.logical_layer_ids) != mla_layer_ids
    ):
        raise RuntimeError("SCALA Kimi model and MLA pool topologies disagree")
    kda_pool = (
        req_to_token_pool.mamba_pool
        if isinstance(req_to_token_pool, req_pool_type)
        else None
    )
    if (kda_pool is None) != (len(resident_ids) == len(kda_layer_ids)):
        raise RuntimeError("SCALA KDA placement disagrees with its request pool")
    if kda_pool is not None and tuple(kda_pool.logical_layer_ids) != kda_layer_ids:
        raise RuntimeError("SCALA Kimi model and KDA pool topologies disagree")
    families = build_kimi_families(
        mla_arenas=mla_pool.streamed_arenas,
        mla_host=mla_pool.canonical_host,
        kda_arena_tensors=(
            [
                [tensor[arena] for arena in range(kda_pool.arena_count)]
                for tensor in kda_pool.arena_tensors_by_state
            ]
            if kda_pool is not None
            else ()
        ),
        kda_hosts=kda_pool.canonical_hosts if kda_pool is not None else (),
        kda_zero_rows=kda_pool.zero_rows if kda_pool is not None else (),
        page_size=mla_pool.page_size,
        kda_layer_ids=kda_pool.streamed_layer_ids if kda_pool is not None else (),
        mla_layer_ids=mla_pool.streamed_layer_ids,
    )
    for family in families:
        if family.ownership is Ownership.TOKEN_PAGES:
            _check_kernel_binding(
                family,
                [
                    [mla_pool.kv_buffer[mla_pool.logical_layer_ids.index(layer)]]
                    for layer in family.layer_ids
                ],
            )
    if kda_pool is not None:
        _check_kernel_binding(
            families[0],
            _bound_recurrent_state(token_to_kv_pool, kda_pool.streamed_layer_ids),
        )
    engine = ScalaEngine(
        families=families,
        machine=_machine(families, mla_pool.scala_device),
        # Native DCP extend constructs live prefix-gather metadata eagerly.
        # Captured prefill cannot carry that metadata yet, while decode remains
        # a required full graph.
        requires_prefill_graph=not get_parallel().dcp_enabled,
    )
    engine.stats.resident_layer_ids = resident_ids
    engine.stats.resident_mla_layer_ids = mla_pool.resident_layer_ids
    engine.stats.resident_mla_bytes = mla_pool.resident_arena_bytes
    engine.stats.resident_state_bytes = (
        kda_pool.resident_state_bytes
        if kda_pool is not None
        else int(req_to_token_pool.mamba_pool.get_kv_size_bytes())
    )
    logger.info(
        "SCALA KDA resident IDs=%s; full native slot/checkpoint pool included: %d bytes; "
        "streamed KDA IDs=%s; SCALA resident MLA layers: %d of %d %s, one native "
        "arena each, %d bytes, no canonical DRAM; state HBM=%d bytes; "
        "KDA conv=%s temporal=%s",
        resident_ids,
        engine.stats.resident_state_bytes,
        kda_pool.streamed_layer_ids if kda_pool is not None else (),
        len(mla_pool.resident_layer_ids),
        len(mla_layer_ids),
        mla_pool.resident_layer_ids,
        engine.stats.resident_mla_bytes,
        int(mla_pool.get_kv_size_bytes())
        + int(req_to_token_pool.mamba_pool.get_kv_size_bytes()),
        req_to_token_pool.mamba_pool.mamba_cache.conv[0].dtype,
        req_to_token_pool.mamba_pool.mamba_cache.temporal.dtype,
    )
    return engine


def _build_qwen38(hf_config, token_to_kv_pool, req_to_token_pool) -> ScalaEngine:
    check_qwen38_27b_config(hf_config)
    if not isinstance(token_to_kv_pool, ScalaHybridLinearKVPool):
        raise RuntimeError("SCALA Qwen3.8 requires the SCALA hybrid KV pool")
    if not isinstance(req_to_token_pool, ScalaHybridReqToTokenPool):
        raise RuntimeError("SCALA Qwen3.8 requires the SCALA hybrid request pool")
    mha_pool = token_to_kv_pool.full_kv_pool
    if not isinstance(mha_pool, ScalaDenseMHATokenToKVPool):
        raise RuntimeError("SCALA Qwen3.8 requires the SCALA MHA arena pool")
    gdn_pool = req_to_token_pool.mamba_pool
    gdn, gqa = build_qwen38_families(
        mha_pool=mha_pool,
        gdn_arena_tensors=[
            [tensor[arena] for arena in range(gdn_pool.arena_count)]
            for tensor in gdn_pool.arena_tensors_by_state
        ],
        gdn_hosts=gdn_pool.canonical_hosts,
        gdn_zero_rows=gdn_pool.zero_rows,
    )
    names = mha_pool.scala_buffer_names()
    buffers = mha_pool.scala_layer_buffers()
    _check_kernel_binding(
        gqa,
        [
            tuple(buffers[name][ordinal] for name in names)
            for ordinal in range(gqa.layer_count)
        ],
    )
    _check_kernel_binding(gdn, _bound_recurrent_state(token_to_kv_pool, gdn.layer_ids))
    families = (gdn, gqa)
    return ScalaEngine(
        families=families,
        machine=_machine(families, mha_pool.scala_device),
    )


def _build_qwen(token_to_kv_pool) -> ScalaEngine:
    if not isinstance(token_to_kv_pool, ScalaDenseMHATokenToKVPool):
        raise RuntimeError("SCALA Qwen requires the SCALA dense KV pool")
    kv = build_qwen_family(pool=token_to_kv_pool)
    # A quantized recipe contributes extra per-layer buffers (e.g. scales), so
    # the bound tuple is built from the same names the family used rather than
    # a hardcoded (K, V) pair.
    names = token_to_kv_pool.scala_buffer_names()
    buffers = token_to_kv_pool.scala_layer_buffers()
    _check_kernel_binding(
        kv,
        [
            tuple(buffers[name][layer] for name in names)
            for layer in range(kv.layer_count)
        ],
    )
    return ScalaEngine(
        families=(kv,),
        machine=_machine((kv,), token_to_kv_pool.scala_device),
    )


def check_scala_prefill_graph_extend(hf_config) -> None:
    """Fail at startup if SGLang would capture the linear-attention prefill
    extend: a batch above its sequence cap runs eagerly, which SCALA rejects."""
    if is_pure_pd_decode():
        return
    if is_kimi_linear_48b_architecture(hf_config) or is_kimi_k3_architecture(hf_config):
        # Under DCP the prefill graph backend is off and nothing is captured.
        if (
            not get_parallel().dcp_enabled
            and not envs.SGLANG_DISABLE_KDA_PREFILL_GRAPH_EXTEND.get()
        ):
            raise RuntimeError(
                "SCALA requires SGLANG_DISABLE_KDA_PREFILL_GRAPH_EXTEND=1 in the "
                "scheduler process: the captured KDA prefill extend is not "
                "supported"
            )
    elif is_qwen38_27b_architecture(hf_config):
        if envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.get():
            raise RuntimeError(
                "SCALA does not support SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND: "
                "the captured GDN prefill extend must stay off"
            )


def build_scala_engine(
    *,
    hf_config,
    token_to_kv_pool,
    req_to_token_pool,
    ledger,
    capture_batch_sizes: Sequence[int] | None,  # None on PD prefill only
    max_running_requests: int,
) -> ScalaEngine:
    if ledger is None:
        raise RuntimeError("SCALA requires the paged allocator host membership ledger")
    # One transfer program has one state cycle per real decode unit, so every
    # batch size the scheduler can form must replay its own exact graph.
    if capture_batch_sizes is None:
        if get_disagg().disaggregation_mode != "prefill":
            raise RuntimeError("SCALA requires effective decode graph coverage")
    elif list(capture_batch_sizes) != list(range(1, max_running_requests + 1)):
        raise RuntimeError(
            "SCALA requires exact effective decode graph coverage through "
            f"runtime capacity {max_running_requests}; got {list(capture_batch_sizes)}"
        )
    if is_kimi_linear_48b_architecture(hf_config):
        check_kimi_linear_48b_config(hf_config)
        return _build_kimi(
            token_to_kv_pool,
            req_to_token_pool,
            kda_layer_ids=tuple(hf_config.linear_layer_ids),
            mla_layer_ids=tuple(hf_config.full_attention_layer_ids),
            resident_ids=kda_resident_layer_ids(get_memory().scala_resident_layers),
            req_pool_type=ScalaHybridReqToTokenPool,
        )
    if is_kimi_k3_architecture(hf_config):
        check_kimi_k3_config(hf_config)
        return _build_kimi(
            token_to_kv_pool,
            req_to_token_pool,
            kda_layer_ids=KIMI_K3_KDA_LAYER_IDS,
            mla_layer_ids=KIMI_K3_MLA_LAYER_IDS,
            resident_ids=kimi_k3_resident_layer_ids(get_memory().scala_resident_layers),
            # Not the K3 subclass: a PD decode node builds the decode request
            # pool, which derives from the common SCALA hybrid pool only.
            req_pool_type=ScalaHybridReqToTokenPool,
        )
    if is_qwen38_27b_architecture(hf_config):
        return _build_qwen38(hf_config, token_to_kv_pool, req_to_token_pool)
    if is_qwen3_dense_architecture(hf_config):
        return _build_qwen(token_to_kv_pool)
    raise RuntimeError(
        "SCALA supports only Qwen3 dense, Qwen3.8-27B, and Kimi models "
        "(Kimi-Linear-48B or Kimi K3)"
    )
