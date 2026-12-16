"""H20-measured routes of SM90 block-[32, 32] FP8 linears (DeepSeek-V4.1, ``fp8_gemm``).

Upstream quantizes the activation row-major and runs DeepGEMM at every row count.
With ``dsv41_sm90_on("fp8_gemm")`` a ue8m0 checkpoint's linear instead:

* quantizes straight into DeepGEMM's MN-major scale layout (the same FP8 values
  and scales, without DeepGEMM's transpose launch);
* takes the swap-AB Gluon GEMM at the row counts the device's table lists for the
  shape (split 1 is bitwise DeepGEMM; split > 1 sums fp32 K partials in a fixed
  order);
* takes the measured split-K Triton GEMM at decode-sized M on narrow-N/long-K or
  short-K shapes, which SM90 DeepGEMM (no split-K) leaves mostly idle.

The tables are looked up by device name and role. A device without them keeps
DeepGEMM at every row count; only the MN-major quantization stays.
"""

import json
import logging
from contextlib import contextmanager
from functools import cache, lru_cache
from typing import Any, Dict, Optional, Tuple, Union

import msgspec
import torch

from sglang.kernels.ops.gemm.fp8_block32_swapab import (
    BLOCK_W,
    SwapABConfig,
    SwapABTable,
    block32_swapab_gemm,
    h20_crossover_predicates,
    h20_decode_crossover,
    h20_swapab_variant,
    load_swapab_table_for_variant,
    lookup_swapab,
    num_tiles,
    parse_swapab_table,
)
from sglang.kernels.ops.gemm.fp8_kernel import (
    find_tuned_config,
    get_w8a8_block32_small_m_configs,
    w8a8_block_fp8_matmul_deepgemm,
    w8a8_block_fp8_matmul_triton,
)
from sglang.kernels.ops.quantization.fp8_block32_act_quant import (
    block32_act_quant_ue8m0_mn_major,
)
from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)
from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)
from sglang.srt.utils.log_utils import log_info_on_rank0

logger = logging.getLogger(__name__)

_BLOCK = [32, 32]
# Measured on H20-3e at M = 5, Triton vs DeepGEMM: 1792x5120 12.7 vs 14.5 us,
# 576x5120 9.1 vs 13.7 us, 5120x288 3.9 vs 5.0 us; 4096x1280 and 5120x1024 lose.
_TRITON_MAX_M = 16
# A Triton-routed shape the device table lacks: 16 is the smallest FP8 MMA M tile,
# with the same K accumulation and scale boundaries as the default config.
_TRITON_SMALL_M_DEFAULT = {
    "BLOCK_SIZE_M": 16,
    "BLOCK_SIZE_N": 32,
    "BLOCK_SIZE_K": 32,
    "GROUP_SIZE_M": 32,
    "num_warps": 4,
    "num_stages": 3,
}


# Largest decode CUDA graph; rows above it are prefill and keep the shared table.
_EMIT_EXACT_MAX_M = 256
# Grouped shape (N per group, K, groups) -> {exact M: config}.
GroupedEmitExact = Dict[Tuple[int, int, int], Dict[int, SwapABConfig]]
# id(routes table) -> (that table, its exact-M FP8-emit rows). Holding the table
# keeps its id from being reused by another dict.
_grouped_emit_exact: Dict[int, Tuple[SwapABTable, GroupedEmitExact]] = {}


def parse_grouped_emit_exact(
    raw: Dict[str, Dict[str, Optional[dict]]],
) -> GroupedEmitExact:
    """Exact-M rows for grouped swap-AB launches with the fused FP8 epilogue, in
    the swap-AB table's JSON format. Unlike the shared table, a row serves only its
    own M; a null row means no override."""
    exact: GroupedEmitExact = {}
    for shape, rows in parse_swapab_table(raw).items():
        if len(shape) != 3:
            raise ValueError(f"{shape}: FP8-emit overrides are grouped shapes only")
        bad = [m for m, _ in rows if m > _EMIT_EXACT_MAX_M]
        if bad:
            raise ValueError(
                f"{shape}: M {bad} above the decode graphs ({_EMIT_EXACT_MAX_M})"
            )
        exact[shape] = {m: cfg for m, cfg in rows if cfg is not None}
    return exact


@lru_cache(maxsize=None)
def load_grouped_emit_exact(device_name: str) -> GroupedEmitExact:
    """configs/block32_swapab,device_name=<GPU>,decode_emit.json; empty when the
    file is absent, which keeps the shared decode table for every row count."""
    path = find_tuned_config("block32_swapab", device_name, suffix=",decode_emit")
    if path is None:
        return {}
    with open(path) as f:
        return parse_grouped_emit_exact(json.load(f))


def register_grouped_emit_exact(table: SwapABTable, exact: GroupedEmitExact) -> None:
    """Attach exact-M FP8-emit rows to the routes table that callers pass as
    ``table``; an empty ``exact`` detaches them."""
    if exact:
        _grouped_emit_exact[id(table)] = (table, exact)
    else:
        _grouped_emit_exact.pop(id(table), None)
    # Exact-M rows carry their own split counts into _max_split_tiles.
    _max_tiles_memo.clear()


def _grouped_emit_override(
    table: SwapABTable, shape: Tuple[int, int, int], m: int
) -> Optional[SwapABConfig]:
    entry = _grouped_emit_exact.get(id(table))
    if entry is None or entry[0] is not table or m > _EMIT_EXACT_MAX_M:
        return None
    return entry[1].get(shape, {}).get(m)


class Block32Routes(msgspec.Struct, frozen=True):
    swapab: SwapABTable
    triton_small_m: Dict[Tuple[int, int], Dict[int, Dict[str, Any]]]
    # Rows up to which the Triton shapes leave DeepGEMM; 0 on unmeasured devices.
    triton_max_m: int
    local_decode_projection: bool = False
    h20_decode_v4: bool = False
    h20_conditional_graph: bool = False


def load_block32_routes(
    *, device_name: str, role: str, split_rows: bool = False
) -> Block32Routes:
    v4 = (
        device_name in ("NVIDIA H20", "NVIDIA H20-3e")
        and role in ("decode", "mix")
        and envs.SGLANG_OPT_DSV41_H20_SWAPAB_TUNED_V4.get()
    )
    return _load_block32_routes(
        device_name,
        role,
        split_rows,
        h20_swapab_variant(device_name, role),
        v4,
        v4
        and envs.SGLANG_OPT_DSV41_H20_SWAPAB_V4_CONDITIONAL.get()
        and envs.SGLANG_OPT_DSV41_SWAPAB_SKIP_EMPTY_TILES.get()
        and _supports_crossover_conditions(),
    )


@lru_cache(maxsize=None)
def _load_block32_routes(
    device_name: str,
    role: str,
    split_rows: bool,
    variant: str | None,
    v4: bool,
    conditional_graph: bool,
) -> Block32Routes:
    swapab = load_swapab_table_for_variant(device_name, role, split_rows, variant)
    triton_small_m = get_w8a8_block32_small_m_configs(device_name)
    routes = Block32Routes(
        swapab=swapab,
        triton_small_m=triton_small_m,
        triton_max_m=_TRITON_MAX_M if triton_small_m else 0,
        h20_decode_v4=v4,
        h20_conditional_graph=conditional_graph,
    )
    # Exact-M FP8-emit rows are measured on decode graphs (M <= _EMIT_EXACT_MAX_M) only.
    emit_exact = (
        load_grouped_emit_exact(device_name) if role in ("decode", "mix") else {}
    )
    if emit_exact and role == "mix" and not split_rows:
        emit_exact = {
            shape: filtered
            for shape, rows in emit_exact.items()
            if (filtered := {m: cfg for m, cfg in rows.items() if cfg.split == 1})
        }
    if emit_exact:
        register_grouped_emit_exact(swapab, emit_exact)
        log_info_on_rank0(
            logger,
            f"SM90 block32 grouped FP8-emit exact-M overrides on {device_name}: "
            + ", ".join(f"{s}: {sorted(rows)}" for s, rows in emit_exact.items()),
        )
    crossover = ""
    if v4:
        crossover = (
            " H20 V4 live-row conditional dispatch available."
            if conditional_graph
            else " H20 V4 full-row dispatch only."
        )
    # split_rows gates every split > 1 row, a variant's overlay rows included.
    variant_note = (
        f", variant={variant}, split_rows={split_rows}" if variant is not None else ""
    )
    log_info_on_rank0(
        logger,
        f"SM90 block32 FP8 linears on {device_name} ({role}{variant_note}): swap-AB rows for "
        f"{len(swapab)} shapes, Triton up to M={routes.triton_max_m} for "
        f"narrow-N/long-K and short-K shapes, DeepGEMM otherwise.{crossover}",
    )
    return routes


load_block32_routes.cache_clear = _load_block32_routes.cache_clear


def _prefers_triton(*, routes: Block32Routes, m: int, n: int, k: int) -> bool:
    if m > routes.triton_max_m or not ((n <= 2048 and k >= 4096) or k <= 512):
        return False
    # A row count the swap-AB table lists takes it over Triton.
    return torch._dynamo.is_compiling() or lookup_swapab(routes.swapab, n, k, m) is None


def non_deepgemm_rows(*, routes: Block32Routes, n: int, k: int) -> set[int]:
    """Row counts at which this linear may use a different K reduction from DeepGEMM."""
    rows = {
        m
        for m in range(1, routes.triton_max_m + 1)
        if _prefers_triton(routes=routes, m=m, n=n, k=k)
    }
    previous = 0
    for upper, cfg in routes.swapab.get((n, k), ()):
        if cfg is not None and cfg.split > 1:
            rows.update(range(previous + 1, upper + 1))
        previous = upper
    return rows


def keeps_deepgemm_bits(*, routes: Block32Routes, n: int, k: int) -> bool:
    return not non_deepgemm_rows(routes=routes, n=n, k=k)


def _triton_config(*, routes: Block32Routes, m: int, n: int, k: int) -> dict:
    configs = routes.triton_small_m.get((n, k))
    if not configs:
        return _TRITON_SMALL_M_DEFAULT
    return configs[min(configs.keys(), key=lambda x: abs(x - m))]


def _operands_fit(
    q: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out: Optional[torch.Tensor],
) -> bool:
    # TMA: 16-byte aligned base addresses and row strides, unit inner stride.
    n, k = weight.shape
    return (
        q.dtype == torch.float8_e4m3fn
        and weight.dtype == torch.float8_e4m3fn
        and q.stride(1) == 1
        and q.stride(0) % 16 == 0
        and q.data_ptr() % 16 == 0
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and k % 32 == 0
        and n % 8 == 0
        and x_scale.dtype == torch.float32
        and x_scale.stride(0) == 1
        and x_scale.stride(1) % 4 == 0
        and x_scale.data_ptr() % 16 == 0
        and weight_scale.dtype == torch.float32
        and weight_scale.is_contiguous()
        and tuple(weight_scale.shape) == ((n + 31) // 32, k // 32)
        and (
            out is None
            or (
                out.dtype == torch.bfloat16
                and out.stride(1) == 1
                and out.stride(0) % 8 == 0
                and out.data_ptr() % 16 == 0
            )
        )
    )


# (device index, weight data_ptr) -> int32 tile counters, zero between calls.
_split_counters: Dict[Tuple[int, int], torch.Tensor] = {}
# Replaced counter buffers stay alive: captured graphs keep their addresses.
_retired_counters = []
# (id(table), n, k, groups) -> (table, _max_split_tiles). Holds the table so a
# recycled id cannot answer for another one; emit-exact rows drop the memo.
_max_tiles_memo: Dict[Tuple[int, int, int, int], Tuple[SwapABTable, int]] = {}


def _max_split_tiles(table: SwapABTable, n: int, k: int, groups: int = 1) -> int:
    # Tiles grow with m for a fixed config, and m never exceeds its entry's key.
    # For grouped weights (groups > 1), table keys use per-group N (n // groups),
    # while the launched grid covers all n output rows.
    shape = (n, k) if groups == 1 else (n // groups, k, groups)
    best = max(
        (
            num_tiles(n, m, cfg.bt1, cfg.bt2)
            for m, cfg in table.get(shape, ())
            if cfg and cfg.split > 1
        ),
        default=0,
    )
    if groups > 1:
        entry = _grouped_emit_exact.get(id(table))
        if entry is not None and entry[0] is table:
            best = max(
                best,
                max(
                    (
                        num_tiles(n, m, cfg.bt1, cfg.bt2)
                        for m, cfg in entry[1].get(shape, {}).items()
                        if cfg.split > 1
                    ),
                    default=0,
                ),
            )
    return best


def _max_split_tiles_memo(
    table: SwapABTable, n: int, k: int, groups: int = 1
) -> int:
    """_max_split_tiles, memoized: every eager call of a weight without counters
    would otherwise rescan the table's rows for one unchanged answer."""
    key = (id(table), n, k, groups)
    entry = _max_tiles_memo.get(key)
    if entry is not None and entry[0] is table:
        return entry[1]
    tiles = _max_split_tiles(table, n, k, groups=groups)
    _max_tiles_memo[key] = (table, tiles)
    return tiles


def _counters_for(
    weight: torch.Tensor, tiles: int, table: SwapABTable, groups: int = 1
) -> Optional[torch.Tensor]:
    # One buffer per weight: two concurrent split GEMMs on the same weight
    # would share counters, which no decode graph does.
    key = (weight.device.index, weight.data_ptr())
    buf = _split_counters.get(key)
    if buf is None or buf.numel() < tiles:
        if torch.cuda.is_current_stream_capturing():
            # A buffer allocated here would live in this graph's pool.
            return None
        if buf is not None:
            _retired_counters.append(buf)
        size = max(tiles, _max_split_tiles(table, *weight.shape, groups=groups))
        buf = torch.zeros(size, dtype=torch.int32, device=weight.device)
        _split_counters[key] = buf
    return buf


@contextmanager
def _capture_crossover_if(graph, predicate):
    graph.begin_capture_to_if_node(predicate)
    try:
        yield
    except Exception:
        try:
            graph.end_capture_to_conditional_node()
        except Exception:  # noqa: BLE001, S110
            pass  # Preserve the exception from the branch body.
        raise
    else:
        graph.end_capture_to_conditional_node()


def _probe_crossover_conditions() -> None:
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        pred = torch.zeros((), dtype=torch.bool, device=stream.device)
        out = torch.zeros((), dtype=torch.int32, device=stream.device)
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin(capture_error_mode="thread_local")
        try:
            current = torch.cuda.CUDAGraph.get_currently_capturing_graph()
            with _capture_crossover_if(current, pred):
                out.fill_(1)
        except Exception:
            try:
                graph.capture_end()
            except Exception:  # noqa: BLE001, S110
                pass  # Ending an invalid root capture can fail as well.
            raise
        graph.capture_end()  # The default CUDAGraph instantiates here.

        try:
            for value in (0, 1):
                pred.fill_(bool(value))
                out.zero_()
                graph.replay()
                actual = out.item()
                if actual != value:
                    raise RuntimeError(f"IF probe with pred={value} wrote {actual}")
        finally:
            try:
                graph.reset()
            except Exception:  # noqa: BLE001, S110
                pass


@cache
def _device_supports_crossover_conditions(device_index: int) -> bool:
    try:
        backend = torch.cuda.get_allocator_backend()
        if backend != "native":
            logger.info(
                "H20 V4 conditional graph disabled on cuda:%d: allocator backend=%s (requires native)",
                device_index,
                backend,
            )
            return False
        settings = torch.cuda.memory._snapshot().get("allocator_settings", {})
        reuse = settings.get("graph_capture_record_stream_reuse")
        if reuse is not False:
            logger.info(
                "H20 V4 conditional graph disabled on cuda:%d: "
                "graph_capture_record_stream_reuse=%r (requires False)",
                device_index,
                reuse,
            )
            return False
        _probe_crossover_conditions()
        return True
    except Exception as exc:
        logger.warning(
            "H20 V4 conditional graph probe failed on cuda:%d, using full-row dispatch: %s",
            device_index,
            exc,
            exc_info=True,
        )
        return False


def _supports_crossover_conditions() -> bool:
    # Conditional nodes belong to the native PyTorch full graph. Breakable,
    # allocator-managed captures and older CUDA builds keep the original route.
    try:
        cuda = torch.version.cuda
        if (
            cuda is None
            or tuple(map(int, cuda.split(".")[:2])) < (12, 4)
            or not all(
                hasattr(torch.cuda.CUDAGraph, method)
                for method in (
                    "get_currently_capturing_graph",
                    "begin_capture_to_if_node",
                    "end_capture_to_conditional_node",
                )
            )
        ):
            return False
        from sglang.srt.model_executor.cuda_graph_config import Backend
        from sglang.srt.runtime_context import get_exec
        from sglang.srt.utils.foundry_adapter import get_foundry_adapter

        execution = get_exec()
        config = execution.graph.cuda_graph_config
        if (
            execution.features.enable_memory_saver
            or get_foundry_adapter().enabled
            or (config is not None and config.decode.backend != Backend.FULL)
        ):
            return False
        return _device_supports_crossover_conditions(torch.cuda.current_device())
    except Exception as exc:
        logger.warning(
            "H20 V4 conditional graph capability check failed, using full-row dispatch: %s",
            exc,
            exc_info=True,
        )
        return False


def _live_crossover_matmul(
    q: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out: torch.Tensor | None,
    live: torch.Tensor,
    base: SwapABConfig | None,
    rows: dict[int, SwapABConfig | None],
) -> torch.Tensor | None:
    arms = tuple(dict.fromkeys((base, *rows.values())))
    if len(arms) == 1:
        return None
    # The DeepGEMM wrapper allocates a temporary for a strided destination.
    # Keep the base route before allocating predicates or opening any IF nodes.
    if None in arms and out is not None and not out.is_contiguous():
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    graph = (
        torch.cuda.CUDAGraph.get_currently_capturing_graph() if capturing else None
    )
    if capturing and graph is None:
        return None

    if out is None:
        out = q.new_empty((q.shape[0], weight.shape[0]), dtype=torch.bfloat16)

    def launch(cfg):
        if cfg is None:
            w8a8_block_fp8_matmul_deepgemm(
                q, weight, x_scale, weight_scale, _BLOCK, torch.bfloat16, out=out
            )
        else:
            block32_swapab_gemm(
                q,
                x_scale,
                weight,
                weight_scale,
                bt1=cfg.bt1,
                bt2=cfg.bt2,
                stages=cfg.stages,
                split=1,
                maxnreg=cfg.maxnreg,
                counters=None,
                out=out,
                live_num_tokens_ptr=live,
            )

    predicates = h20_crossover_predicates(live, q.shape[0], base, rows, arms)
    if not capturing:
        # The graph runner publishes the same bound during eager warmup. Load
        # every conditional arm, then restore the original result in-place.
        for cfg in arms[1:]:
            launch(cfg)
        launch(base)
        return out

    # Every arm writes the same output, including a caller-owned strided view.
    # The branch bodies contain only this rank's local GEMM.
    for arm, cfg in enumerate(arms):
        with _capture_crossover_if(graph, predicates[arm]):
            launch(cfg)
    return out


def block32_swapab_matmul(
    q: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    table: SwapABTable,
    out: Optional[torch.Tensor] = None,
    local_decode_projection: bool = False,
    h20_decode_v4: bool = False,
    h20_conditional_graph: bool = False,
) -> Optional[torch.Tensor]:
    """bf16 [M, N] from the swap-AB GEMM, or None to keep DeepGEMM.

    q [M, K] e4m3 with x_scale its MN-major fp32 view [M, K / 32] (as from
    block32_act_quant_ue8m0_mn_major); weight [N, K] e4m3 with weight_scale
    [ceil(N / 32), K / 32] fp32.
    """
    if torch._dynamo.is_compiling():
        return None
    m, k = q.shape
    n = weight.shape[0]
    if (
        (weight.device.index, weight.data_ptr()) not in _split_counters
        and not torch.cuda.is_current_stream_capturing()
    ):
        max_tiles = _max_split_tiles_memo(table, n, k)
        if max_tiles > 0:
            _counters_for(weight, max_tiles, table)
    cfg = lookup_swapab(table, n, k, m)
    live_num_tokens_ptr = None
    if (
        (cfg is None or cfg.split == 1)
        and local_decode_projection
        and has_forward_context()
    ):
        bound = get_forward_context().local_decode_token_bound
        if bound is not None and m == bound[0]:
            live_num_tokens_ptr = bound[1]
    # Keep the underlying table as the padding contract (including the
    # V3-off case). DeepGEMM's entry point also requires contiguous q.
    # A live bound without conditional nodes always uses the table row.
    rows = (
        h20_decode_crossover(n, k, m, cfg)
        if h20_decode_v4
        and q.is_contiguous()
        and (live_num_tokens_ptr is None or h20_conditional_graph)
        else None
    )
    if (cfg is None and not rows) or not _operands_fit(
        q, x_scale, weight, weight_scale, out
    ):
        return None
    counters = None
    if cfg is not None and cfg.split > 1:
        counters = _counters_for(weight, num_tiles(n, m, cfg.bt1, cfg.bt2), table)
        if counters is None:
            return None
    if rows:
        if live_num_tokens_ptr is None:
            # No empty-tile specialization: every launch computes capacity rows.
            cfg = rows[m]
        elif (
            live_num_tokens_ptr.device == q.device
            and live_num_tokens_ptr.dtype == torch.int32
            and live_num_tokens_ptr.numel() == 1
        ):
            result = _live_crossover_matmul(
                q, x_scale, weight, weight_scale, out, live_num_tokens_ptr, cfg, rows
            )
            if result is not None:
                return result
        if cfg is None:
            return None
    return block32_swapab_gemm(
        q,
        x_scale,
        weight,
        weight_scale,
        bt1=cfg.bt1,
        bt2=cfg.bt2,
        stages=cfg.stages,
        split=cfg.split,
        maxnreg=cfg.maxnreg,
        counters=counters,
        out=out,
        live_num_tokens_ptr=live_num_tokens_ptr,
    )


def block32_swapab_grouped_matmul(
    q: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    groups: int,
    table: SwapABTable,
    out: Optional[torch.Tensor] = None,
    emit_block32_ue8m0: bool = False,
) -> Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]:
    """``out`` [M, N] bf16 (or ``(out_q, out_scale)`` when ``emit_block32_ue8m0``)
    from one swap-AB launch, or None to keep the per-group GEMMs.

    Block-diagonal: out[:, g * N / G:][:, :N / G] = q[:, g * K:][:, :K] @
    weight[g * N / G:][:N / G].T with q [M, G * K] e4m3, x_scale its MN-major fp32
    view [M, G * K / 32], weight [N, K] e4m3 and weight_scale [N / 32, K / 32] fp32.
    """
    if torch._dynamo.is_compiling():
        return None
    m = q.shape[0]
    n, k = weight.shape
    if (
        (weight.device.index, weight.data_ptr()) not in _split_counters
        and not torch.cuda.is_current_stream_capturing()
    ):
        max_tiles = _max_split_tiles_memo(table, n, k, groups=groups)
        if max_tiles > 0:
            _counters_for(weight, max_tiles, table, groups=groups)
    cfg = None
    if emit_block32_ue8m0:
        cfg = _grouped_emit_override(table, (n // groups, k, groups), m)
    if cfg is None:
        cfg = lookup_swapab(table, n // groups, k, m, groups)
    if cfg is None or q.shape[1] != groups * k:
        return None
    if emit_block32_ue8m0:
        if n % BLOCK_W != 0 or not _operands_fit(
            q, x_scale, weight, weight_scale, None
        ):
            return None
    else:
        if out is None or not _operands_fit(q, x_scale, weight, weight_scale, out):
            return None
    split = cfg.split
    counters = None
    if split > 1:
        counters = _counters_for(
            weight,
            num_tiles(n, m, cfg.bt1, cfg.bt2),
            table,
            groups=groups,
        )
        if counters is None:
            # Capture-time fallback when the weight was not eagerly warmed up
            # for split-K: drop back to split=1 rather than skipping grouped
            # swap-AB or failing capture.
            split = 1
    if emit_block32_ue8m0:
        aligned_m = ((m + 3) // 4) * 4
        out_q = torch.empty((m, n), device=q.device, dtype=torch.float8_e4m3fn)
        out_scale = torch.empty(
            (n // 32, aligned_m), device=q.device, dtype=torch.float32
        ).transpose(0, 1)[:m]
        return block32_swapab_gemm(
            q,
            x_scale,
            weight,
            weight_scale,
            bt1=cfg.bt1,
            bt2=cfg.bt2,
            stages=cfg.stages,
            split=split,
            maxnreg=cfg.maxnreg,
            counters=counters,
            out=None,
            group_n=n // groups,
            out_q=out_q,
            out_scale=out_scale,
        )
    return block32_swapab_gemm(
        q,
        x_scale,
        weight,
        weight_scale,
        bt1=cfg.bt1,
        bt2=cfg.bt2,
        stages=cfg.stages,
        split=split,
        maxnreg=cfg.maxnreg,
        counters=counters,
        out=out,
        group_n=n // groups,
    )


def _prequantized_linear(
    *,
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor,
    routes: Block32Routes,
) -> torch.Tensor:
    # Only MN-major input scales fit the swap-AB GEMM; DeepGEMM takes either layout.
    input_2d = input.view(-1, input.shape[-1])
    output = block32_swapab_matmul(
        input_2d,
        input_scale,
        weight,
        weight_scale,
        table=routes.swapab,
        local_decode_projection=routes.local_decode_projection,
        h20_decode_v4=routes.h20_decode_v4,
        h20_conditional_graph=routes.h20_conditional_graph,
    )
    if output is None:
        output = w8a8_block_fp8_matmul_deepgemm(
            input_2d,
            weight,
            input_scale,
            weight_scale,
            _BLOCK,
            output_dtype=torch.bfloat16,
        )
    return output


def _triton_linear(
    *,
    input_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    routes: Block32Routes,
) -> torch.Tensor:
    m, k = input_2d.shape
    q_input, x_scale = sglang_per_token_group_quant_fp8(
        input_2d, _BLOCK[1], scale_ue8m0=True
    )
    return w8a8_block_fp8_matmul_triton(
        q_input,
        weight,
        x_scale,
        weight_scale,
        _BLOCK,
        output_dtype=input_2d.dtype,
        config=_triton_config(routes=routes, m=m, n=weight.shape[0], k=k),
        fixed_order_split_k=True,
    )


def block32_routed_linear(
    *,
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    routes: Block32Routes,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """A DeepGEMM-servable bf16 block32 linear with ue8m0 activation scales.

    ``out`` (2D bf16 input only): a [M, N] row-major view, e.g. a column slice of a
    wider buffer, that receives the result; DeepGEMM and swap-AB write it directly.
    """
    n, k = weight.shape
    output_shape = [*input.shape[:-1], n]
    if input_scale is not None:
        assert out is None and input.dtype == torch.float8_e4m3fn
        output = _prequantized_linear(
            input=input,
            weight=weight,
            weight_scale=weight_scale,
            input_scale=input_scale,
            routes=routes,
        )
    else:
        assert out is None or input.dim() == 2
        input_2d = input.view(-1, k).contiguous()
        if _prefers_triton(routes=routes, m=input_2d.shape[0], n=n, k=k):
            output = _triton_linear(
                input_2d=input_2d,
                weight=weight,
                weight_scale=weight_scale,
                routes=routes,
            )
            if out is not None:
                out.copy_(output)
                output = out
        else:
            q_input, x_scale = block32_act_quant_ue8m0_mn_major(input_2d)
            output = block32_swapab_matmul(
                q_input,
                x_scale,
                weight,
                weight_scale,
                table=routes.swapab,
                out=out,
                local_decode_projection=routes.local_decode_projection,
                h20_decode_v4=routes.h20_decode_v4,
                h20_conditional_graph=routes.h20_conditional_graph,
            )
            if output is None:
                output = w8a8_block_fp8_matmul_deepgemm(
                    q_input,
                    weight,
                    x_scale,
                    weight_scale,
                    _BLOCK,
                    output_dtype=input.dtype,
                    out=out,
                )
    if bias is not None:
        output += bias
    return output if out is not None else output.view(*output_shape)
