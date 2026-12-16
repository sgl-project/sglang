# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Breakable CUDA graphs of DeepSeek-V4.1 prefill-CP layer ranges.

Under prefill context parallelism a decoder layer launches about 60 kernels and
costs about 4 ms of host time whatever its row count, so short prompts are
host-bound. With the ``prefill_graph`` subsystem on, the decoder layers run from
breakable CUDA graphs keyed on the exact CP-local row count: every layer, or under
decoder SWA bounded replay the layers before the switch (head) and from it (tail).
The ops that read per-forward metadata run eagerly between graph segments against
the live batch: in every layer the CP KV gather, the window-KV store, the
compressor and indexer and the attention core (one break), the Engram lookup, and
the DSpark aux capture.

This runner never pads: a range replays only when its row count equals a captured
one, so the graph runs the kernels eager prefill runs on the same shapes and is
bitwise identical to it. A shape is captured on its second forward, by every rank
in lockstep (interleave CP shards are rank-uniform); breaks do not run while
capturing, and the first replay computes the forward that triggered the capture.

Rows come pre-padded: ``pad_logical_token_to_physical`` aligns every rank's
CP-local rows, and ``SGLANG_DSV4_PG_BUCKET`` widens that alignment so the row
count takes one value per bucket instead of one per chunk length. Both paths see
the padded rows, so the graph stays bitwise the eager forward of the same batch.
The row caps, the per-range graph cap, the warmup count and the free-memory floor
are ``SGLANG_DSV4_PG_ROWS``, ``_MAX_GRAPHS``, ``_WARMUP`` and ``_MIN_FREE_GB``.

A capture that finds a rank under the floor runs the shape eagerly. Under
``SGLANG_OPT_DSV41_TAIL_GRAPH_HYGIENE`` the ranks first agree on one idle graph,
evict it, return the allocator's unused blocks to the device and vote again
(``deepseek_v4_batched_index_plan.LowMemoryEvictor``); the floor itself stands.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, Any, Callable, Dict, List, NamedTuple, Optional

import torch

from sglang.srt.disaggregation.utils import all_reduce_flags
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    set_graph_pool_id,
)
from sglang.srt.distributed.dsv41_shm_ipc import shm_collectives_enabled
from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import (
    ExpertDistributionRecorder,
    get_global_expert_distribution_recorder,
)
from sglang.srt.layers.cp.utils import cp_materialize_global_token_order
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    BreakableCUDAGraph,
    BreakableCUDAGraphCapture,
    eager_on_graph,
)
from sglang.srt.model_executor.runner_utils.pool import (
    get_or_create_global_graph_capture_stream,
    get_or_create_global_graph_memory_pool,
    graph_pool_capture_scope,
    graph_pool_replay_scope,
)
from sglang.srt.models import deepseek_v4_boundary as hc_boundary
from sglang.srt.models.deepseek_v4_cp_prefill import (
    start_cp_compressor_gather,
    start_cp_kv_gather,
)
from sglang.srt.models.deepseek_v4_mhc import (
    HcCombined,
    HcNormed,
    HcQuantized,
    HcState,
)
from sglang.srt.models.deepseek_v4_batched_index_plan import (
    EvictionCandidate,
    LowMemoryEvictor,
)
from sglang.srt.runtime_context import get_forward, get_parallel, get_schedule
from sglang.srt.utils import is_cuda, is_npu

if TYPE_CHECKING:
    from sglang.srt.layers.attention.deepseek_v4_backend import LateLayerTail
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)

_is_npu = is_npu()

FULL = "full"
HEAD = "head"
TAIL = "tail"

# Largest CP-local rows a range is captured for, by device. Measured on H20 and
# H20-3e (TP8 + prefill CP8, with and without PD): a 2048-row head cost 2.5 GiB
# with no TTFT gain. A device without an entry keeps the eager path.
_MAX_ROWS = {
    "NVIDIA H20": {FULL: 512, HEAD: 512, TAIL: 128},
    "NVIDIA H20-3e": {FULL: 512, HEAD: 512, TAIL: 128},
}


def _env_int(name: str, default: int) -> int:
    import os

    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("DSV4 prefill graph: ignoring %s=%r", name, raw)
        return default
    return value if value > 0 else default


def _env_float(name: str, default: float) -> float:
    import os

    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("DSV4 prefill graph: ignoring %s=%r", name, raw)
        return default
    return value if value > 0 else default


def _env_rows(default: Optional[Dict[str, int]]) -> Optional[Dict[str, int]]:
    """``SGLANG_DSV4_PG_ROWS="FULL:1024,HEAD:1024,TAIL:256"`` overrides the
    per-range CP-local row caps; it also enables the subsystem on a device
    without a measured entry."""
    import os

    raw = os.environ.get("SGLANG_DSV4_PG_ROWS")
    if not raw:
        return default
    rows = dict(default or {})
    for item in raw.replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        name, _, value = item.partition(":")
        region = name.strip().lower()
        if region not in (FULL, HEAD, TAIL) or not value.strip().isdigit():
            logger.warning("DSV4 prefill graph: ignoring SGLANG_DSV4_PG_ROWS %r", item)
            continue
        rows[region] = int(value)
    missing = [r for r in (FULL, HEAD, TAIL) if r not in rows]
    if missing:
        logger.warning(
            "DSV4 prefill graph: SGLANG_DSV4_PG_ROWS leaves %s unset; eager path",
            missing,
        )
        return default
    return rows


# Graphs kept per range, least recently used evicted first; measured on H20-3e.
def _env_max_graphs() -> int:
    return _env_int("SGLANG_DSV4_PG_MAX_GRAPHS", 32)


# Eager forwards of a shape before it is captured: they JIT-compile its kernels.
def _env_warmup() -> int:
    return _env_int("SGLANG_DSV4_PG_WARMUP", 1)


# Capture needs this much free device memory on every rank; a capture under
# exhausted memory segfaulted inside NCCL. Raise it to leave the eager path its
# workspace: the graphs hold a private pool the allocator cannot reuse.
def _env_min_free_bytes() -> int:
    return int(_env_float("SGLANG_DSV4_PG_MIN_FREE_GB", 1.0) * (1 << 30))


def _eager_moe_workspace_bytes(model, parallel) -> int:
    """Peak ping-pong workspace allocated by eager MoE on a full prefill chunk.

    Prefill graphs hold private CUDA graph pools that PyTorch's caching allocator
    cannot reuse. Adding this geometry-derived reserve on top of the base floor
    prevents dynamic graph capture from starving an eager chunked prefill on any
    GPU or chunk size, without hardcoding device-specific GB thresholds.
    """
    try:
        schedule = get_schedule()
    except Exception:
        return 0
    max_tokens = int(
        getattr(schedule, "chunked_prefill_size", 0)
        or getattr(schedule, "max_prefill_tokens", 0)
        or 0
    )
    if max_tokens <= 0:
        return 0
    cfg = getattr(model, "config", None)
    if cfg is None:
        return 0
    cfg = getattr(cfg, "text_config", cfg)
    hidden = int(getattr(cfg, "hidden_size", 0) or 0)
    top_k = int(getattr(cfg, "num_experts_per_tok", 0) or 0)
    moe_inter = int(getattr(cfg, "moe_intermediate_size", 0) or 0)
    if hidden <= 0 or top_k <= 0:
        return 0
    tp = max(1, int(getattr(parallel, "tp_size", 1) or 1))
    inter_per_tp = (moe_inter + tp - 1) // tp if moe_inter > 0 else 0
    embed = getattr(model, "embed_tokens", None)
    elem_bytes = (
        embed.weight.element_size()
        if embed is not None and hasattr(embed, "weight")
        else torch.bfloat16.itemsize
    )
    # Two alternating workspaces (humming.py:prepare_buffers):
    #   slot A: down_output    (T * top_k, hidden_size)
    #   slot B: gate_up_output (T * top_k, 2 * inter_per_tp)
    return max_tokens * top_k * (hidden + 2 * inter_per_tp) * elem_bytes


_MAX_GRAPHS = _env_max_graphs()
_WARMUP = _env_warmup()
_MIN_FREE_BYTES = _env_min_free_bytes()
_LOG_EVERY = 200


class _Live:
    """What the eager breaks read on replay; they run with their capture-time
    arguments, so per-forward state comes from here."""

    capturing: bool = False
    forward_batch: Optional[ForwardBatch] = None
    tail: Optional[LateLayerTail] = None
    # The DSpark aux packer the breaks write into (AuxHiddenStatePacker.slot).
    packer: Any = None


_live = _Live()


def is_capturing() -> bool:
    """True while a layer range is being captured: the attention defers its CP
    span to `cp_attention` and the range body routes Engram and DSpark aux
    through their breaks."""
    return _live.capturing


class CpAttentionInputs(NamedTuple):
    """The activations the CP attention span reads, deferred to its break."""

    x: torch.Tensor
    q_lora: torch.Tensor
    kv: torch.Tensor
    positions: torch.Tensor


def _cp_attention(layer, x, q_lora, kv, positions, q, attn_sink, o) -> None:
    # MQALayer._forward_prepare's CP branch from the gather on, its sources and
    # MQALayer.forward's attention core, on the live batch. The cp gathers start
    # as MQALayer._start_cp_prefill_gathers starts them before q_b.
    forward_batch = _live.forward_batch
    attn_backend = get_attn_backend()
    finish_kv = finish_projected = None
    if layer.cp_prefill_symm:
        finish_kv = start_cp_kv_gather(kv=kv, forward_batch=forward_batch)
        if layer.compress_ratio in (1, 2) and attn_backend.cp_low_ratio_compressor_runs(
            layer, forward_batch
        ):
            finish_projected = start_cp_compressor_gather(
                compressor=layer.compressor, x=x, forward_batch=forward_batch
            )
    kv = (
        finish_kv()
        if finish_kv is not None
        else cp_materialize_global_token_order(
            kv, forward_batch, torch.cuda.current_stream()
        )
    )
    tail = attn_backend.forward_metadata.late_layer_tail
    global_positions = (
        tail.pos_global if tail is not None else forward_batch.positions[: kv.shape[0]]
    )
    get_token_to_kv_pool().set_swa_key_buffer_radix_fused_norm_rope(
        layer_id=layer.layer_id,
        swa_loc=attn_backend.get_swa_out_cache_loc(forward_batch),
        kv=kv,
        kv_weight=layer.kv_norm.weight.data,
        eps=layer.eps,
        freqs_cis=layer.freqs_cis,
        positions=global_positions,
    )
    del kv
    if layer.compress_ratio in (1, 2) and (
        layer.compressor is not None or layer.indexer is not None
    ):
        attn_backend.forward_low_ratio_sources(
            layer=layer,
            x=x,
            q_lora=q_lora,
            positions=positions,
            forward_batch=forward_batch,
            cp_projected=None if finish_projected is None else finish_projected(),
        )
    else:
        if layer.indexer is not None:
            layer.indexer(
                x=x,
                q_lora=q_lora,
                forward_batch=forward_batch,
                attn_backend=attn_backend,
                q_lora_quant=None,
            )
        if layer.compressor is not None:
            attn_backend.forward_core_compressor(
                x, forward_batch, layer.layer_id, layer.compressor
            )
    out = attn_backend.forward(
        q=q,
        k=q,
        v=q,
        layer=layer.attn_mqa,
        forward_batch=forward_batch,
        compress_ratio=layer.compress_ratio,
        attn_sink=attn_sink,
        save_kv_cache=False,
    )
    if out.dtype != o.dtype or out.numel() != o.numel():
        raise RuntimeError(
            f"CP attention returned {out.dtype} {tuple(out.shape)}, the graph "
            f"holds {o.dtype} {tuple(o.shape)}"
        )
    o.view(out.shape).copy_(out)


cp_attention = eager_on_graph(_cp_attention)


def _engram_lookup(engram, x, hash_ids, input_ids, gate_basis, out) -> None:
    out.copy_(
        engram(
            x,
            hash_ids,
            _live.forward_batch,
            input_ids=input_ids,
            cp_all_tokens=True,
            gate_basis=gate_basis,
        )
    )


engram_lookup = eager_on_graph(_engram_lookup)


def _write_dspark_aux(residual, tail, packer) -> None:
    from sglang.kernels.ops.layernorm.mhc import mhc_stream_mean

    aux = residual if tail is None else tail.rows(residual)
    mhc_stream_mean(aux, out=packer.slot(aux[:, 0]))


def _dspark_aux(residual, use_tail_rows: bool) -> None:
    _write_dspark_aux(residual, _live.tail if use_tail_rows else None, _live.packer)


dspark_aux = eager_on_graph(_dspark_aux)


# ---------------------------------------------------------------------------
# The mHC state crossing a range boundary, as graph inputs and outputs
# ---------------------------------------------------------------------------


def flatten_state(state: HcState) -> tuple:
    """The state's tensors and the structure `rebuild_state` needs; the structure
    is part of the graph key."""
    assert isinstance(state.streams, torch.Tensor), "prefill graphs are CUDA only"
    leaves = [state.streams]
    if state.pre is not None:
        leaves.append(state.pre)
    input_kind = None
    if isinstance(state.input, (HcNormed, HcCombined)):
        input_kind = type(state.input)
        leaves.append(state.input.rows)
    elif isinstance(state.input, HcQuantized):
        pair = state.input.pair
        input_kind = (HcQuantized, type(pair), len(pair))
        leaves.extend((state.input.rows, *pair))
    elif state.input is not None:
        raise TypeError(f"unsupported mHC input {type(state.input)}")
    num_stats = None if state.stats is None else len(state.stats)
    if num_stats is not None:
        leaves.extend(state.stats)
    return leaves, (state.pre is not None, input_kind, num_stats)


def rebuild_state(leaves: List[torch.Tensor], spec: tuple) -> HcState:
    has_pre, input_kind, num_stats = spec
    it = iter(leaves)
    streams = next(it)
    pre = next(it) if has_pre else None
    hc_input = None
    if input_kind in (HcNormed, HcCombined):
        hc_input = input_kind(next(it))
    elif input_kind is not None:
        _, pair_type, pair_len = input_kind
        rows = next(it)
        pair = [next(it) for _ in range(pair_len)]
        hc_input = HcQuantized(
            rows, pair_type(*pair) if pair_type is not tuple else tuple(pair)
        )
    stats = None if num_stats is None else tuple(next(it) for _ in range(num_stats))
    return HcState(streams, pre, hc_input, stats)


# ---------------------------------------------------------------------------
# The layers of one range, as the model's layer loop runs them
# ---------------------------------------------------------------------------


class _RangeArgs(NamedTuple):
    start: int
    end: int
    # The range ends at the bounded-replay switch, which reads the state the way
    # the loop's iteration at the switch materializes it.
    ends_at_switch: bool
    state_spec: tuple
    num_state: int


def _run_range(
    model,
    args: _RangeArgs,
    tensors: List[Optional[torch.Tensor]],
    *,
    forward_batch: ForwardBatch,
    tail: Optional[LateLayerTail],
    capture_dspark: bool,
    packer,
    capturing: bool,
) -> tuple:
    """Layers [start, end) of a prefill-CP forward, as
    DeepseekV4Model._forward_layers_hc_pre_from_prev runs them on CUDA; with
    ``capturing`` the Engram lookup and the DSpark aux capture are breaks."""
    n = args.num_state
    state = rebuild_state(tensors[:n], args.state_spec)
    positions, input_ids, input_ids_global, hash_ids = tensors[n:]
    if input_ids_global is None:
        input_ids_global = input_ids
    hidden_states = residual_batch.set_written(state, forward_batch)
    try:
        for i in range(args.start, args.end):
            layer = model.layers[i]
            dspark = capture_dspark and i in model.dspark_layers_to_capture
            if layer.engram is not None or dspark:
                hidden_states = state = _materialize(
                    model, i, hidden_states, input_ids, input_ids_global, forward_batch
                )
            if layer.engram is not None:
                hash_cols = hash_ids[:, layer.engram.layer_hash_index]
                gate_basis = (
                    getattr(model, "engram_gate_basis", None) if _is_npu else None
                )
                if capturing:
                    residual = torch.empty_like(state.residual)
                    engram_lookup(
                        layer.engram,
                        state.residual,
                        hash_cols,
                        input_ids,
                        gate_basis,
                        residual,
                    )
                else:
                    residual = layer.engram(
                        state.residual,
                        hash_cols,
                        forward_batch,
                        input_ids=input_ids,
                        cp_all_tokens=True,
                        gate_basis=gate_basis,
                    )
                state = state.with_residual(residual)
                hidden_states = residual_batch.set_written(state, forward_batch)
            if dspark:
                use_tail_rows = tail is not None and i < model.late_layer_start
                if capturing:
                    dspark_aux(state.residual, use_tail_rows)
                else:
                    _write_dspark_aux(
                        state.residual, tail if use_tail_rows else None, packer
                    )
            ctx = (
                nullcontext()
                if check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
                else get_global_expert_distribution_recorder().with_current_layer(i)
            )
            with ctx:
                hidden_states = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    input_ids=input_ids,
                    forward_batch=forward_batch,
                    input_ids_global=input_ids_global,
                )
        if args.ends_at_switch:
            state = _materialize(
                model,
                args.end,
                hidden_states,
                input_ids,
                input_ids_global,
                forward_batch,
            )
        else:
            state = residual_batch.read_output(
                hidden_states, forward_batch, hc_boundary.FinalRead(), None
            )
            state = state.materialized(model.layers[args.end - 1].hc_cfg)
    finally:
        residual_batch.clear(forward_batch)
    return flatten_state(state)


def _materialize(model, i, hidden_states, input_ids, input_ids_global, batch):
    call = hc_boundary.LayerCall(input_ids, input_ids_global)
    next_boundary = (
        hc_boundary.HcRead(model.layers[i], True).bind(batch, call).next_boundary
    )
    return hc_boundary.materialize(hidden_states, batch, next=next_boundary)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class _Graph:
    __slots__ = (
        "graph",
        "inputs",
        "outputs",
        "out_spec",
        "replays",
        "last_use",
        "serial",
        "registered",
    )

    def __init__(self, graph, inputs, outputs, out_spec):
        self.graph = graph
        self.inputs = inputs
        self.outputs = outputs
        self.out_spec = out_spec
        self.replays = 0
        self.last_use = 0
        self.serial = 0
        self.registered = False


class _Stats:
    __slots__ = ("eager", "captured", "replayed", "failed", "low_memory")

    def __init__(self):
        self.eager = self.captured = self.replayed = 0
        self.failed = self.low_memory = 0

    def __repr__(self):
        return " ".join(f"{name}={getattr(self, name)}" for name in self.__slots__)


# body(tensors, capturing) -> (output state leaves, output state spec)
Body = Callable[[List[Optional[torch.Tensor]], bool], tuple]


class PrefillGraphRunner:
    """Per-model cache of layer-range graphs. Every decision is a function of the
    shapes, the key and collective votes, so all ranks take the same path."""

    def __init__(
        self,
        *,
        max_rows: Dict[str, int],
        max_graphs: Optional[int] = None,
        warmup: Optional[int] = None,
        min_free_bytes: Optional[int] = None,
        evictor: Optional[LowMemoryEvictor] = None,
        use_shm_votes: bool = False,
        local_shortcircuit: bool = False,
        uniform_eligible: bool = False,
    ) -> None:
        self.max_rows = max_rows
        self.max_graphs = _env_max_graphs() if max_graphs is None else max_graphs
        self.warmup = _env_warmup() if warmup is None else warmup
        self.min_free_bytes = (
            _env_min_free_bytes() if min_free_bytes is None else min_free_bytes
        )
        # None: a rank under the free-memory floor keeps new shapes eager.
        self.evictor = evictor
        # Agreed on by every rank over Gloo; a rank alone on SHM would hang its peers.
        self._use_shm_votes = use_shm_votes
        # Agreed on unanimously at startup: all ranks share identical max_rows
        # and bucketing config, so strictly rank-uniform over-cap shapes skip
        # per-range collective votes without risking a hang.
        self._local_shortcircuit = local_shortcircuit
        self._uniform_eligible = uniform_eligible
        self.graphs: Dict[tuple, _Graph] = {}
        self._seen: Dict[tuple, int] = {}
        self._failed: set = set()
        self._buffers: Dict[tuple, torch.Tensor] = {}
        self._clock = 0
        self.stats = _Stats()

    @classmethod
    def maybe_create(cls, model) -> Optional[PrefillGraphRunner]:
        if not is_cuda():
            return None
        parallel = get_parallel()
        if (
            parallel.attn_cp_size == 1
            or parallel.attn_tp_size != 1
            or parallel.attn_dp_size != 1
            or model.pp_group.world_size != 1
        ):
            return None
        enabled = (
            dsv41_sm90_on("prefill_graph")
            and model.hc_pre_from_prev_sublayer
            and get_moe_a2a_backend().is_none()
        )
        max_rows = (
            _env_rows(_MAX_ROWS.get(torch.cuda.get_device_name())) if enabled else None
        )
        evictor = LowMemoryEvictor.from_env()
        # All workers of this CP-only TP group construct the model. A locally
        # unsupported GPU or graph configuration must not leave only its peers
        # entering the per-range votes and replay collectives.
        local_sc_req = _local_shortcircuit_requested()
        mode = (
            int(max_rows is not None)
            + 2 * int(evictor is not None)
            + 4 * int(local_sc_req)
        )
        if _all_ranks_agree(mode, use_shm=False) is None:
            logger.warning(
                "DSV4 prefill graph: workers differ on graph support or hygiene; running eagerly"
            )
            return None
        if max_rows is None:
            return None
        use_shm_votes = _all_ranks(_shm_votes_requested(), use_shm=False)
        local_shortcircuit = False
        uniform_eligible = False
        if local_sc_req:
            local_shortcircuit = _same_on_all_ranks(
                (
                    max_rows[FULL],
                    max_rows[HEAD],
                    max_rows[TAIL],
                    os.environ.get("SGLANG_DSV4_PG_BUCKET", "0"),
                    os.environ.get("SGLANG_DSV4_PG_BUCKET_MAX_ROWS", "1024"),
                )
            )
            if local_shortcircuit:
                uniform_eligible = _all_ranks(_recorder_is_noop(), use_shm=False)
        max_graphs = _env_max_graphs()
        warmup = _env_warmup()
        base_min_free = _env_min_free_bytes()
        workspace_reserve = _eager_moe_workspace_bytes(model, parallel)
        min_free_bytes = base_min_free + workspace_reserve
        if parallel.tp_rank == 0:
            logger.info(
                "DSV4 prefill graph on: CP-local row caps %s, <=%d graphs per "
                "range, %d warmup, %.2f GiB free needed (base %.2f + %.2f eager MoE workspace), "
                "row bucket %s, low-memory eviction %s, votes over %s, local shortcircuit %s",
                max_rows,
                max_graphs,
                warmup,
                min_free_bytes / 2**30,
                base_min_free / 2**30,
                workspace_reserve / 2**30,
                os.environ.get("SGLANG_DSV4_PG_BUCKET", "off"),
                "off" if evictor is None else "on",
                "shm" if use_shm_votes else "gloo",
                "on" if local_shortcircuit else "off",
            )
        return cls(
            max_rows=max_rows,
            max_graphs=max_graphs,
            warmup=warmup,
            min_free_bytes=min_free_bytes,
            evictor=evictor,
            use_shm_votes=use_shm_votes,
            local_shortcircuit=local_shortcircuit,
            uniform_eligible=uniform_eligible,
        )

    def eligible(self, forward_batch: ForwardBatch) -> bool:
        """Whether this CP extend may run its layers from graphs."""
        eligible = (
            forward_batch.forward_mode == ForwardMode.EXTEND
            and not get_forward().sp_active
            and not get_global_expert_distribution_recorder().recording
        )
        if self.evictor is None:
            return eligible
        if self._local_shortcircuit and self._uniform_eligible and _recorder_is_noop():
            return eligible
        return _all_ranks(eligible, use_shm=self._use_shm_votes)

    @staticmethod
    def _is_rank_uniform_rows(
        region: str, rows: int, forward_batch: ForwardBatch, tail: Optional[LateLayerTail]
    ) -> bool:
        """Return True only when CP padding metadata proves every rank holds
        exactly ``rows`` physical tokens for this region."""
        if region == TAIL:
            cp_meta = getattr(tail, "cp_metadata", None) if tail is not None else None
        else:
            cp_meta = getattr(forward_batch, "attn_cp_metadata", None)
        per_rank = getattr(cp_meta, "per_rank_actual_token", None)
        return bool(per_rank) and all(n == rows for n in per_rank)

    # -- entry points ------------------------------------------------------------

    def run_layers(
        self,
        model,
        *,
        region: str,
        start: int,
        end: int,
        state: HcState,
        positions: torch.Tensor,
        input_ids: torch.Tensor,
        input_ids_global: torch.Tensor,
        hash_ids: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        tail: Optional[LateLayerTail],
        capture_dspark: bool,
        packer,
    ) -> Optional[HcState]:
        """The state after layers [start, end) from a graph, or None when the
        caller runs them eagerly."""
        leaves, spec = flatten_state(state)
        args = _RangeArgs(start, end, region == HEAD, spec, len(leaves))
        ids_global = None if input_ids_global is input_ids else input_ids_global
        inputs = [*leaves, positions, input_ids, ids_global, hash_ids]
        key = (
            args,
            capture_dspark,
            forward_batch.num_token_non_padded is None,
        )

        def body(tensors, capturing):
            return _run_range(
                model,
                args,
                tensors,
                forward_batch=forward_batch,
                tail=tail,
                capture_dspark=capture_dspark,
                packer=packer,
                capturing=capturing,
            )

        out = self._run(
            region=region,
            key=key,
            inputs=inputs,
            body=body,
            forward_batch=forward_batch,
            tail=tail,
            packer=packer,
        )
        return None if out is None else rebuild_state(*out)

    def _run(self, *, region, key, inputs, body, forward_batch, tail, packer):
        rows = inputs[0].shape[0]
        eligible = 0 < rows <= self.max_rows[region]
        if not eligible and self.evictor is None:
            self.stats.eager += 1
            return None
        if (
            not eligible
            and self._local_shortcircuit
            and self._is_rank_uniform_rows(region, rows, forward_batch, tail)
        ):
            self._clock += 1
            self.stats.eager += 1
            return None
        graph_key = (
            region,
            rows,
            key,
            tuple(None if t is None else (tuple(t.shape), t.dtype) for t in inputs),
        )
        graph = self.graphs.get(graph_key)
        ready = False
        if eligible and graph is None and graph_key not in self._failed:
            seen = self._seen.get(graph_key, 0)
            self._seen[graph_key] = seen + 1
            ready = seen >= self.warmup

        self._clock += 1
        if self.evictor is not None:
            # A rank can see a different local input signature, or hit a cache
            # entry while its peers are still warming up. Vote *before* any
            # early return, capture or replay. A serial names one successful
            # collective capture for its entire lifetime, including after LRU.
            decision = (
                graph.serial
                if eligible and graph is not None
                else (-1 if ready else -2)
            )
            if _all_ranks_agree(decision, use_shm=self._use_shm_votes) in (None, -2):
                self.stats.eager += 1
                return None
        if graph is None:
            if ready and self.evictor is not None:
                # On the rare capture path compare the full key without a hash.
                # Hits need only the serial checked above.
                ready = _same_on_all_ranks(graph_key)
            if (
                ready
                and self._every_rank_has_capture_room()
                and self._make_cache_slot(region)
            ):
                graph = self._capture(graph_key, inputs, body, forward_batch, tail)
            if graph is None:
                self.stats.eager += 1
                return None
        graph.last_use = self._clock
        return self._replay(graph, inputs, forward_batch, tail, packer)

    # -- capture -----------------------------------------------------------------

    def _make_cache_slot(self, region: str) -> bool:
        keys = [key for key in self.graphs if key[0] == region]
        full = len(keys) >= self.max_graphs
        if self.evictor is None:
            if full:
                self._evict_lru(region)
            return True
        # Custom AR's registered peer pointers remain live until communicator
        # teardown. Both capacity eviction and pressure eviction respect that.
        victim = (
            min(
                (key for key in keys if not self.graphs[key].registered),
                key=lambda key: self.graphs[key].last_use,
                default=None,
            )
            if full
            else None
        )
        serial = (
            self.graphs[victim].serial if victim is not None else (-2 if full else -1)
        )
        agreed = _all_ranks_agree(serial, use_shm=self._use_shm_votes)
        if agreed is None or agreed == -2:
            return False
        if victim is not None:
            self._evict_for_room(victim)
        return True

    def _every_rank_has_capture_room(self) -> bool:
        # Replay needs every rank's graph (the segments hold collectives), so the
        # ranks capture together or not at all.
        free, _ = torch.cuda.mem_get_info()
        if _all_ranks(free >= self.min_free_bytes, use_shm=self._use_shm_votes):
            return True
        if self.evictor is not None and self.evictor.try_make_room(
            clock=self._clock,
            candidates=[
                EvictionCandidate(key=key, ticket=graph.serial, last_use=graph.last_use)
                for key, graph in self.graphs.items()
                if not graph.registered
            ],
            agree=self._agree_on_victim,
            evict=self._evict_for_room,
            has_room=self._every_rank_is_above_the_floor,
        ):
            return True
        self.stats.low_memory += 1
        if self.stats.low_memory % _LOG_EVERY == 1:
            logger.warning(
                "DSV4 prefill graph: a rank has under %d MiB free (this rank "
                "%.1f GiB); shapes not captured yet run eagerly (%d so far)",
                self.min_free_bytes >> 20,
                free / 2**30,
                self.stats.low_memory,
            )
        return False

    def _evict_lru(self, region: str) -> None:
        victim = min(
            (k for k in self.graphs if k[0] == region),
            key=lambda k: self.graphs[k].last_use,
        )
        graph = self.graphs.pop(victim)
        logger.info(
            "DSV4 prefill graph evicted %s rows %d (%d replays)",
            victim[0],
            victim[1],
            graph.replays,
        )

    def _every_rank_is_above_the_floor(self) -> bool:
        return _all_ranks(
            torch.cuda.mem_get_info()[0] >= self.min_free_bytes,
            use_shm=self._use_shm_votes,
        )

    def _agree_on_victim(self, ticket: int) -> Optional[int]:
        agreed = _all_ranks_agree(ticket, use_shm=self._use_shm_votes)
        if agreed is None:
            # The ranks' graph caches differ, which the runner's lockstep rules out.
            logger.error(
                "DSV4 prefill graph: ranks disagree on the graph to evict (this "
                "rank's ticket %d); evicting nothing",
                ticket,
            )
        return agreed

    def _evict_for_room(self, graph_key: tuple) -> None:
        # An idle cache entry can still have in-flight CUDA work, including
        # peer reads. Drain *all* devices before any rank drops its owners.
        torch.cuda.synchronize()
        torch.distributed.barrier(group=get_parallel().tp_group.cpu_group)
        with graph_pool_capture_scope():
            graph = self.graphs.pop(graph_key)
            logger.info(
                "DSV4 prefill graph evicted %s rows %d (%d replays)",
                graph_key[0],
                graph_key[1],
                graph.replays,
            )
            del graph
            # Other graphs can share a prefix of the same input storage. Retain
            # precisely the backing allocations those graphs still reference.
            self._release_unused_inputs()
            # Other segment graphs may still pin the shared capture pool.
            # empty_cache only returns blocks the allocator can actually free.
            torch.cuda.empty_cache()

    def _release_unused_inputs(self) -> None:
        live = {
            tensor.untyped_storage().data_ptr()
            for entry in self.graphs.values()
            for tensor in entry.inputs
            if tensor is not None
        }
        self._buffers = {
            key: base
            for key, base in self._buffers.items()
            if base.untyped_storage().data_ptr() in live
        }

    def _static_inputs(self, region, inputs) -> List[Optional[torch.Tensor]]:
        """Fixed-address inputs of a new graph. The graphs of one range never
        replay concurrently and load their inputs right before replay, so they
        share one growing buffer per input slot (views of its prefix)."""
        static = []
        for slot, t in enumerate(inputs):
            if t is None:
                static.append(None)
                continue
            buf_key = (region, slot, t.dtype)
            buf = self._buffers.get(buf_key)
            if buf is None or buf.numel() < t.numel():
                # Earlier graphs keep the old buffer alive through their views.
                buf = self._buffers[buf_key] = torch.empty(
                    t.numel(), dtype=t.dtype, device=t.device
                )
            s = buf[: t.numel()].view(t.shape)
            s.copy_(t)
            static.append(s)
        return static

    def _capture(self, graph_key, inputs, body, forward_batch, tail):
        from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
            CustomAllReduceV2,
        )

        parallel = get_parallel()
        groups = [parallel.tp_group]
        if self.evictor is not None:
            # These are the coordinators entered by parallel_state.graph_capture.
            # Some are aliases of TP; each registration owner is visited once.
            groups += [
                parallel.pp_group,
                parallel.attn_tp_group,
                parallel.moe_ep_group,
                parallel.moe_tp_group,
            ]
            if parallel.dcp_enabled:
                groups.append(parallel.dcp_group)
            if (parallel.shared_experts_tp_size or 0) > 1:
                groups.append(parallel.shared_experts_tp_group)
        comms = []
        for group in groups:
            comm = group.ca_comm
            if comm is not None and not comm.disabled and comm not in comms:
                comms.append(comm)
        # Legacy CA keeps pending graph buffers in C++ and cannot discard a failed capture.
        supported = all(isinstance(comm, CustomAllReduceV2) for comm in comms)
        if self.evictor is not None:
            supported = _all_ranks(supported, use_shm=self._use_shm_votes)
        if not supported:
            return None
        start = time.perf_counter()
        free_before = torch.cuda.mem_get_info()[0]
        ok, leaves, out_spec = True, [], None
        registered = False
        stream = get_or_create_global_graph_capture_stream()
        with graph_capture(stream=stream) as ctx:
            try:
                static = self._static_inputs(graph_key[0], inputs)
                pool = get_or_create_global_graph_memory_pool(torch.cuda)
                set_graph_pool_id(pool)
                graph = BreakableCUDAGraph()
            except Exception:
                logger.exception("DSV4 prefill graph setup failed for %s", graph_key)
                ok = False
            if self.evictor is not None:
                ok = _all_ranks(ok, use_shm=self._use_shm_votes)
            if ok:
                try:
                    with (
                        self._scope(forward_batch, tail, None, capturing=True),
                        graph_pool_capture_scope(),
                        BreakableCUDAGraphCapture(
                            cuda_graph=graph,
                            pool=pool,
                            stream=ctx.stream,
                            capture_error_mode="thread_local",
                        ),
                    ):
                        leaves, out_spec = body(static, True)
                except Exception:
                    logger.exception(
                        "DSV4 prefill graph capture failed for %s", graph_key
                    )
                    ok = False
            # CA input registration on context exit must follow the same vote on every rank.
            ok = _all_ranks(ok, use_shm=self._use_shm_votes)
            if ok and self.evictor is not None:
                pending = tuple(len(comm._pending_graph_inputs) for comm in comms)
                ok = _same_on_all_ranks(pending)
                registered = any(pending)
            if not ok:
                for comm in comms:
                    comm.discard_pending_graph_inputs()
        torch.cuda.current_stream().wait_stream(stream)
        if not ok:
            if self.evictor is not None:
                self._release_unused_inputs()
            self._failed.add(graph_key)
            self.stats.failed += 1
            return None
        entry = self.graphs[graph_key] = _Graph(graph, static, leaves, out_spec)
        entry.serial = self.stats.captured
        entry.registered = registered
        self.stats.captured += 1
        free_after = torch.cuda.mem_get_info()[0]
        logger.info(
            "DSV4 prefill graph captured %s rows %d: %d segments in %.0f ms, "
            "%.0f MiB, %d graphs, %.1f GiB free",
            graph_key[0],
            graph_key[1],
            len(graph._segments),
            (time.perf_counter() - start) * 1e3,
            (free_before - free_after) / 2**20,
            len(self.graphs),
            free_after / 2**30,
        )
        return entry

    @contextmanager
    def _scope(self, forward_batch, tail, packer, *, capturing: bool):
        saved = (_live.capturing, _live.forward_batch, _live.tail, _live.packer)
        _live.capturing = capturing
        _live.forward_batch = forward_batch
        _live.tail = tail
        _live.packer = packer
        try:
            yield
        finally:
            _live.capturing, _live.forward_batch, _live.tail, _live.packer = saved

    # -- replay ------------------------------------------------------------------

    def _replay(self, graph, inputs, forward_batch, tail, packer):
        for s, t in zip(graph.inputs, inputs):
            if t is not None and s.data_ptr() != t.data_ptr():
                s.copy_(t)
        with self._scope(forward_batch, tail, packer, capturing=False):
            with graph_pool_replay_scope():
                graph.graph.replay()
        graph.replays += 1
        self.stats.replayed += 1
        if self.stats.replayed % _LOG_EVERY == 0:
            logger.info(
                "DSV4 prefill graph stats: %s, graphs %d", self.stats, len(self.graphs)
            )
        # Pool blocks are rewritten by the next replay of any graph in the pool.
        return [None if o is None else o.clone() for o in graph.outputs], graph.out_spec


def _local_shortcircuit_requested() -> bool:
    raw = os.environ.get("SGLANG_OPT_DSV41_PREFILL_GRAPH_LOCAL_SHORTCIRCUIT")
    if not raw:
        return False
    return raw.strip().lower() in ("1", "true", "yes", "y", "on")


def _recorder_is_noop() -> bool:
    recorder = get_global_expert_distribution_recorder()
    return type(recorder).recording is ExpertDistributionRecorder.recording


def _shm_votes_requested() -> bool:
    """This rank's wish to vote over SHM; only a unanimous Gloo vote enables it."""
    return (
        envs.SGLANG_OPT_DSV41_SHM_PREFILL_GRAPH_VOTES.get()
        and shm_collectives_enabled()
    )


def _all_ranks(ok: bool, *, use_shm: bool = False) -> bool:
    if use_shm:
        (flag,) = all_reduce_flags(
            [1 if ok else 0],
            group=get_parallel().tp_group.cpu_group,
            op=torch.distributed.ReduceOp.MIN,
        )
        return bool(flag)
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(
        flag,
        op=torch.distributed.ReduceOp.MIN,
        group=get_parallel().tp_group.cpu_group,
    )
    return bool(flag.item())


def _all_ranks_agree(value: int, *, use_shm: bool = False) -> Optional[int]:
    """``value`` when every rank proposed it, else None."""
    if use_shm:
        # The votes are capture serials, -1/-2 sentinels and a 0..3 mode, so
        # all_reduce_flags' int32 Gloo fallback holds them exactly.
        lowest, neg_highest = all_reduce_flags(
            [int(value), -int(value)],
            group=get_parallel().tp_group.cpu_group,
            op=torch.distributed.ReduceOp.MIN,
        )
        highest = -neg_highest
        return lowest if lowest == highest else None
    bounds = torch.tensor([value, -value], dtype=torch.int64, device="cpu")
    torch.distributed.all_reduce(
        bounds,
        op=torch.distributed.ReduceOp.MIN,
        group=get_parallel().tp_group.cpu_group,
    )
    lowest, highest = bounds[0].item(), -bounds[1].item()
    return lowest if lowest == highest else None


def _same_on_all_ranks(value) -> bool:
    group = get_parallel().tp_group.cpu_group
    values = [None] * torch.distributed.get_world_size(group)
    torch.distributed.all_gather_object(values, value, group=group)
    return all(item == value for item in values)
