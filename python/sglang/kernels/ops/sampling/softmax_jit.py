from __future__ import annotations

import bisect
import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
    parallel_compile,
)
from sglang.kernels.jit.utils.arch import _jit_cuda_version

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# NOTE: must match `kSoftmaxMaxCluster` and `kSoftmaxPairedElems` in `softmax.cuh`
_MAX_CLUSTER = 16
_PAIRED_ELEMS = 32
# Cached fp32 per thread before a row is split over more CTAs: the most that fits 128
# registers without spilling on SM100/SM103 (11 vectors of 8; 12 spills).
_MAX_ELEMS_PER_THREAD = 88
_THREADS_OPTIONS = (512, 256)
# Any cluster launch caps an SM at 8 CTAs; the occupancy query does not know about clusters.
_MAX_CLUSTER_CTAS_PER_SM = 8
# Per-wave fixed cost in units of one cached vector per thread, and the factor for 1-4 CTAs
# sharing the busiest SM; fit on B300 (see `_select_config`).
_WAVE_OVERHEAD = 1
_SHARED_SM_FACTOR = (1.0, 0.9, 0.8, 0.7)
# 16-bit logits: discount for the 64-register configs (1024 threads per SM); fit on B300.
_HALF_INPUT_PAIRED_FACTOR = 0.9
# Rows the dispatch table is tabulated for; past it the choice no longer changes in practice
_MAX_TABULATED_ROWS = 4096
# Rows chosen one by one; past it, tiers end at powers of two and their 1.5x, since the
# choice there moves by a few percent at most.
_EXACT_ROWS = 64
# The sample kernel runs 256 threads per CTA
_SAMPLE_THREADS = 256
# CUDA gridDim.y limit; mirrors `kMaxGridDimY` in `softmax.cuh` and `softmax_sample.cuh`.
_MAX_GRID_DIM_Y = 65535


class _Config(NamedTuple):
    cluster_size: int
    vecs_per_thread: int
    threads: int

    @property
    def max_cluster(self) -> int:
        # Only the pool merge's unroll depends on the cluster size, so round it up to a power of two
        return 1 << (self.cluster_size - 1).bit_length()


@cache_once
def _jit_softmax_module(
    threads: int,
    vecs_per_thread: int,
    max_cluster: int,
    dtype: torch.dtype,
) -> Module:
    args = make_cpp_args(
        is_arch_support_pdl(), threads, vecs_per_thread, max_cluster, dtype
    )
    return load_jit(
        "sampling_softmax",
        *args,
        cuda_files=["sampling/softmax.cuh"],
        cuda_wrappers=[
            ("softmax", f"SoftmaxKernel<{args}>::run"),
            ("occupancy", f"SoftmaxKernel<{args}>::occupancy"),
        ],
    )


@cache_once
def _jit_softmax_sample_module(
    threads: int, vecs_per_thread: int, pre_vecs: int, cluster_size: int
) -> Module:
    args = make_cpp_args(
        is_arch_support_pdl(), threads, vecs_per_thread, pre_vecs, cluster_size
    )
    return load_jit(
        "sampling_softmax_sample",
        *args,
        cuda_files=["sampling/softmax_sample.cuh"],
        cuda_wrappers=[
            ("softmax_sample", f"SoftmaxSampleKernel<{args}>::run"),
            ("occupancy", f"SoftmaxSampleKernel<{args}>::occupancy"),
        ],
    )


def _vec_size(arch=None) -> int:
    # fp32 elements per vector; mirrors `device::kMaxVecBytes` in `utils.cuh`,
    # which enables 256-bit (32 B) loads only when both SM >= 10.0 and nvcc >= 12.9.
    if arch is None:
        arch = current_arch()
    cuda = arch.cuda
    if cuda is not None and cuda.major >= 10 and _jit_cuda_version() < (12, 9):
        return 4
    return arch.max_vec_bytes // 4


_INPUT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def _max_schedulable_cluster(arch=None) -> int:
    """Largest cluster size <= `_MAX_CLUSTER` schedulable on the current CUDA device."""
    if arch is None:
        arch = current_arch()
    cuda = arch.cuda
    if cuda is None:
        return 0
    limit = _MAX_CLUSTER if cuda.supports_cluster else 1
    for cluster in range(limit, 0, -1):
        if _cluster_capacity(cluster, 1) > 0:
            return cluster
    return 0


def _max_supported_vocab_size(
    threads_options: tuple[int, ...], vec_size: Optional[int] = None, arch=None
) -> int:
    if arch is None:
        arch = current_arch()
    if vec_size is None:
        vec_size = _vec_size(arch)
    max_cluster = _max_schedulable_cluster(arch)
    max_elems_per_thread = (_MAX_ELEMS_PER_THREAD // vec_size) * vec_size
    return max_cluster * max(threads_options) * max_elems_per_thread


def can_softmax(
    logits: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    temperatures: Optional[torch.Tensor] = None,
    *,
    rows_per_request: int = 1,
) -> bool:
    if logits.dtype not in _INPUT_DTYPES or logits.ndim != 2 or not logits.is_cuda:
        return False
    num_rows, vocab_size = logits.shape
    if num_rows > _MAX_GRID_DIM_Y or rows_per_request <= 0:
        return False
    if temperatures is not None and (
        temperatures.dtype != torch.float32
        or temperatures.device != logits.device
        or not temperatures.is_contiguous()
        or temperatures.numel() * rows_per_request != num_rows
    ):
        return False
    arch = current_arch()
    vec_size = _vec_size(arch)
    if out is not None:
        if out is logits:
            if out.dtype != torch.float32:
                return False
        elif (
            out.dtype != torch.float32
            or out.shape != logits.shape
            or out.device != logits.device
            or out.stride(0) % vec_size != 0
            or out.stride(1) != 1
            or out.data_ptr() % (vec_size * 4) != 0
        ):
            return False
    max_vocab_size = _max_supported_vocab_size(_THREADS_OPTIONS, vec_size, arch)
    return (
        0 < vocab_size <= max_vocab_size
        and vocab_size % vec_size == 0
        and logits.stride(0) % vec_size == 0
        and logits.stride(1) == 1
        and logits.data_ptr() % (vec_size * logits.element_size()) == 0
    )


@cache_once
def _cluster_capacity(cluster_size: int, blocks_per_sm: int) -> int:
    """Clusters resident at once with `blocks_per_sm` CTAs per SM; GPC placement included."""
    if cluster_size == 1:
        return current_arch().num_sms * blocks_per_sm
    from sglang.kernels.jit.utils.occupancy import (
        NoSchedulableClustersError,
        get_max_active_clusters,
    )

    try:
        return get_max_active_clusters(cluster_size, blocks_per_sm)
    except NoSchedulableClustersError:
        return 0


def can_softmax_sample(vocab_size: int) -> bool:
    vec_size = _vec_size()
    max_vocab_size = _max_supported_vocab_size((_SAMPLE_THREADS,), vec_size)
    return 0 < vocab_size <= max_vocab_size and vocab_size % vec_size == 0


def _candidates(vocab_size: int, threads_options: tuple[int, ...]) -> list[_Config]:
    """Every (threads, cluster size) whose CTAs hold the row in registers with no idle thread."""
    cuda = current_arch().cuda
    assert cuda is not None, "only support CUDA implementation for now"
    max_cluster = _MAX_CLUSTER if cuda.supports_cluster else 1
    vec_size = _vec_size()
    num_vecs = vocab_size // vec_size
    max_vecs_per_thread = _MAX_ELEMS_PER_THREAD // vec_size
    configs = []
    for threads in threads_options:
        for cluster in range(1, max_cluster + 1):
            vecs_per_thread = -(-num_vecs // (cluster * threads))
            if vecs_per_thread > max_vecs_per_thread:
                continue
            if cluster > 1 and cluster * threads > num_vecs:
                break  # some threads would hold nothing
            if _cluster_capacity(cluster, 1) > 0:
                configs.append(_Config(cluster, vecs_per_thread, threads))
    if not configs:
        raise ValueError(
            f"softmax: vocab_size {vocab_size} does not fit any cluster on this device"
        )
    return configs


def _config_cost(
    config: _Config, num_rows: int, input_bytes: int, occupancy: int
) -> float:
    """Busiest-SM work of ``num_rows`` rows at the compiled kernel's ``occupancy``.

    Full waves stack ``occupancy`` CTAs on every SM; the last wave stacks the fewest CTAs per SM
    whose cluster capacity holds its rows (clusters never span GPCs, so this is not a division).
    Cost = (waves x `_WAVE_OVERHEAD` + layers x vecs_per_thread x threads / 512) x
    `_SHARED_SM_FACTOR[stacked - 1]`: co-resident CTAs hide each other's exchange and store
    phases. 16-bit logits favour the 1024-thread-per-SM configs by `_HALF_INPUT_PAIRED_FACTOR`.
    """
    cluster, vecs_per_thread, threads = config
    capacity = _cluster_capacity(cluster, occupancy)
    waves = -(-num_rows // capacity)
    tail = num_rows - (waves - 1) * capacity
    tail_layers = next(
        k for k in range(1, occupancy + 1) if _cluster_capacity(cluster, k) >= tail
    )
    layers = (waves - 1) * occupancy + tail_layers
    factor = _SHARED_SM_FACTOR[min(layers, occupancy, len(_SHARED_SM_FACTOR)) - 1]
    if input_bytes < 4 and vecs_per_thread * _vec_size() <= _PAIRED_ELEMS:
        factor *= _HALF_INPUT_PAIRED_FACTOR
    return (waves * _WAVE_OVERHEAD + layers * vecs_per_thread * threads / 512) * factor


def _select_config(
    rows: range,
    candidates: list[_Config],
    input_bytes: int,
    occupancy: dict[_Config, int],
) -> _Config:
    """The candidate with the least `_config_cost` summed over ``rows``, each row's cost taken
    relative to its cheapest candidate; ties go to fewer threads per row.

    Fit on B300 against an exhaustive sweep (V 129280 / 163840, 1-4096 rows, fp32 and bf16).
    """
    costs = {
        c: [_config_cost(c, r, input_bytes, occupancy[c]) for r in rows]
        for c in candidates
    }
    cheapest = [min(col) for col in zip(*costs.values())]
    return min(
        candidates,
        key=lambda c: (
            sum(x / m for x, m in zip(costs[c], cheapest)),
            c.cluster_size * c.threads,
        ),
    )


def _tier_bounds() -> list[int]:
    """Last row of each dispatch tier: every row up to `_EXACT_ROWS`, then 1.5x / 4/3x steps."""
    bounds = list(range(1, _EXACT_ROWS + 1))
    while bounds[-1] < _MAX_TABULATED_ROWS:
        edge = bounds[-1]
        edge = edge * 3 // 2 if edge & (edge - 1) == 0 else edge * 4 // 3
        bounds.append(min(edge, _MAX_TABULATED_ROWS))
    return bounds


class _SoftmaxModuleDispatch:
    """Maps a row count to the cluster size and module `_select_config` picks for it."""

    def __init__(self, max_rows: list[int], configs: list[_Config], mods: list[Module]):
        self._max_rows = max_rows
        self._entries = tuple(
            (config.cluster_size, mod)
            for config, mod in zip(configs, mods, strict=True)
        )

    def __call__(self, rows: int) -> tuple[int, Module]:
        index = min(bisect.bisect_left(self._max_rows, rows), len(self._entries) - 1)
        return self._entries[index]


def _build_dispatch(
    vocab_size: int,
    input_bytes: int,
    threads_options: tuple[int, ...],
    module_key: Callable[[_Config], tuple[int, ...]],
    build: Callable[..., Module],
    *extra_args,
) -> _SoftmaxModuleDispatch:
    """Compiles every candidate config with ``build(*module_key(config), *extra_args)`` and
    tabulates the `_select_config` choice per row count."""
    # Build every candidate: the cost needs the occupancy its registers actually reach
    candidates = _candidates(vocab_size, threads_options)
    keys = list(dict.fromkeys(module_key(c) for c in candidates))
    mods = parallel_compile(functools.partial(build, *k, *extra_args) for k in keys)
    built = dict(zip(keys, mods))
    occupancy = {}
    schedulable_candidates = []
    for c in candidates:
        occ = built[module_key(c)].occupancy()
        if c.cluster_size > 1:
            occ = min(occ, _MAX_CLUSTER_CTAS_PER_SM)
        if occ > 0 and _cluster_capacity(c.cluster_size, occ) > 0:
            occupancy[c] = occ
            schedulable_candidates.append(c)
    if not schedulable_candidates:
        raise ValueError(
            f"softmax: vocab_size {vocab_size} has no schedulable candidate on this device"
        )
    candidates = schedulable_candidates
    # Tabulate the choice per row count into (last row of a run, config) tiers
    max_rows: list[int] = []
    configs: list[_Config] = []
    first = 1
    for last in _tier_bounds():
        rows = range(first, last + 1)
        config = _select_config(rows, candidates, input_bytes, occupancy)
        first = last + 1
        if configs and configs[-1] == config:
            max_rows[-1] = last
        else:
            max_rows.append(last)
            configs.append(config)
    mods = [built[module_key(c)] for c in configs]
    return _SoftmaxModuleDispatch(max_rows, configs, mods)


@cache_once
def _precompile(dtype: torch.dtype, vocab_size: int) -> _SoftmaxModuleDispatch:
    if dtype not in _INPUT_DTYPES:
        raise ValueError(f"softmax: logits must be one of {_INPUT_DTYPES}, got {dtype}")
    return _build_dispatch(
        vocab_size,
        dtype.itemsize,
        _THREADS_OPTIONS,
        _module_key,
        _jit_softmax_module,
        dtype,
    )


@cache_once
def _precompile_sample(vocab_size: int) -> _SoftmaxModuleDispatch:
    return _build_dispatch(
        vocab_size,
        4,
        (_SAMPLE_THREADS,),
        _sample_module_key,
        _jit_softmax_sample_module,
    )


def _sample_pre_vecs(vecs_per_thread: int) -> int:
    """Vectors per thread whose E the sample kernel draws while its loads are in flight.

    As many as fit 13 vectors of logits plus E in 128 registers, at most 4, leaving at least one
    vector drawn in the main loop. Measured on B300 (vocab 128256-248320, 1-128 rows): within
    about 4 % of the best count in every cell, up to 30 % faster than 2 at 4-8 rows.
    """
    return max(0, min(4, vecs_per_thread - 1, 13 - vecs_per_thread))


def _sample_module_key(config: _Config) -> tuple[int, int, int, int]:
    pre_vecs = _sample_pre_vecs(config.vecs_per_thread)
    return config.threads, config.vecs_per_thread, pre_vecs, config.cluster_size


def _module_key(config: _Config) -> tuple[int, int, int]:
    return config.threads, config.vecs_per_thread, config.max_cluster


def softmax(
    logits: torch.Tensor,
    temperatures: Optional[torch.Tensor] = None,
    *,
    rows_per_request: int = 1,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``softmax(logits / T)`` over ``[rows, vocab]`` fp32 / bf16 / fp16 logits, into fp32
    probabilities; in place when ``out is logits`` (fp32 logits only).

    Rows must be whole aligned vectors (``vocab`` and the row stride multiples of 8 fp32 on
    Blackwell, 4 on Hopper; a 32 / 16 B aligned base), as every mainstream vocabulary is;
    anything else raises. ``temperatures`` holds one positive value per request (``rows //
    rows_per_request`` of them, any shape that flattens to that).
    """
    if out is None:
        out = torch.empty_like(logits, dtype=torch.float32)
    num_rows, vocab_size = logits.shape
    cluster_size, module = _precompile(logits.dtype, vocab_size)(num_rows)
    if temperatures is not None:
        temperatures = temperatures.view(-1)
    module.softmax(logits, out, temperatures, rows_per_request, cluster_size)
    return out


def softmax_sample(
    logits: torch.Tensor,
    temperatures: Optional[torch.Tensor],
    *,
    top_ks: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused draft proposal over fp32 ``[rows, vocab]`` logits, one token per row.

    Returns ``(probs, topk_p, topk_index)``. ``probs = softmax(logits / T)`` in fp32 (written
    into ``out`` if given; equal to `softmax` up to fp32 rounding, not bitwise).
    ``topk_index`` (int64 ``[rows, 1]``) is the lowest argmax of the raw logits for a row with
    ``top_ks[row] <= 1``, else a draw from ``probs[row]``; ``topk_p`` (fp32 ``[rows, 1]``) is
    ``probs[row, topk_index]``. ``temperatures`` holds one positive value per row, ``top_ks``
    one int32 per row.

    The draw is an exponential race (argmax of p / E, E ~ Exp(1) per element) on Philox numbers
    from the device's default CUDA generator, which advances by 4 per call as torch's own
    samplers do: ``torch.manual_seed`` reproduces it, and a captured CUDA graph draws afresh
    on every replay.
    """
    num_rows, vocab_size = logits.shape
    if out is None:
        out = torch.empty_like(logits, dtype=torch.float32)
    topk_p = logits.new_empty(num_rows, 1, dtype=torch.float32)
    topk_index = logits.new_empty((num_rows, 1), dtype=torch.int64)
    # The sample modules are built for one cluster size each
    _, module = _precompile_sample(vocab_size)(num_rows)
    if temperatures is not None:
        temperatures = temperatures.view(-1)
    generator = torch.cuda.default_generators[logits.device.index]
    # One Philox counter per group of 4 elements, as curand_uniform4
    seed, offset, intragraph = generator.philox_state(4)
    module.softmax_sample(
        logits,
        out,
        temperatures,
        top_ks.view(-1),
        seed,
        offset,
        intragraph,
        topk_p,
        topk_index,
    )
    return out, topk_p, topk_index
