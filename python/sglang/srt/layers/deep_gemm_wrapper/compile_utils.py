import fcntl
import logging
import math
import os
import time
from contextlib import contextmanager, nullcontext
from enum import Enum, IntEnum, auto
from functools import partial
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import torch
from tqdm import tqdm

from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    disable_symmetric_memory_context,
    restore_symmetric_memory_context,
)
from sglang.srt.environ import envs
from sglang.srt.layers.deep_gemm_wrapper.configurer import (
    DEEPGEMM_NEED_TMA_ALIGNED_SCALES,
    DEEPGEMM_SCALE_UE8M0,
    ENABLE_JIT_DEEPGEMM,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import (
    get_device,
    get_disagg,
    get_parallel,
    get_schedule,
)
from sglang.srt.utils import (
    ceil_align,
    ceil_div,
    get_available_gpu_memory,
    is_musa,
    is_sail,
)

logger = logging.getLogger(__name__)

_is_musa = is_musa()
_is_sail = is_sail()

if ENABLE_JIT_DEEPGEMM:
    import deep_gemm


_BUILTIN_M_LIST = list(range(1, 1024 * 16 + 1))
_ENABLE_JIT_DEEPGEMM_PRECOMPILE = envs.SGLANG_JIT_DEEPGEMM_PRECOMPILE.get()
_DO_COMPILE_ALL = True
_IS_FIRST_RANK_ON_NODE = envs.SGLANG_IS_FIRST_RANK_ON_NODE.get()
_IN_PRECOMPILE_STAGE = envs.SGLANG_IN_DEEPGEMM_PRECOMPILE_STAGE.get()
_FAST_WARMUP = envs.SGLANG_JIT_DEEPGEMM_FAST_WARMUP.get()

# Force redirect deep_gemm cache_dir. Defaults under SGLANG_CACHE_DIR so it
# sits with the other compiled-kernel caches; SGLANG_DG_CACHE_DIR still wins.
os.environ["DG_JIT_CACHE_DIR"] = envs.SGLANG_DG_CACHE_DIR.get()

# Refer to https://github.com/deepseek-ai/DeepGEMM/commit/d75b218b7b8f4a5dd5406ac87905039ead3ae42f
# NVRTC may have performance loss with some cases.
# And NVCC JIT speed is also 9x faster in the ref commit
os.environ["DG_JIT_USE_NVRTC"] = "1" if envs.SGLANG_DG_USE_NVRTC.get() else "0"


def update_deep_gemm_config(gpu_id: int):
    global _BUILTIN_M_LIST
    global _DO_COMPILE_ALL
    global _IS_FIRST_RANK_ON_NODE

    _BUILTIN_M_LIST = []

    if _FAST_WARMUP:
        # In fast warmup mode, only compile a small set of typical Ms

        # First cover all the small bs to ensure decode performance
        _BUILTIN_M_LIST += list(range(1, 1025))

        # Then cover larger batch sizes with gradually increasing steps
        # For example, when chunekd prefill size is 16384
        # The sampled Ms would be:
        #   1024, 1026, ... 2046 (step 2)
        #   2048, 2052, ... 4092 (step 4)
        #   4096, 5004, ... 8184 (step 8)
        #   8192, 9008, ... 16384 (step 16)
        # Totally 1024 + 1024 / 2 + 2048 / 4 + 4096 / 8 + 8192 / 16 = 3072 kernels
        next_m, sample_step = 1024, 2
        chunked_prefill_size = get_schedule().chunked_prefill_size
        max_prefill_bs = (
            min(chunked_prefill_size, 32 * 1024)
            if chunked_prefill_size >= 1
            else 16 * 1024
        )
        while next_m < max_prefill_bs:
            _BUILTIN_M_LIST += list(range(next_m, 2 * next_m, sample_step))
            next_m = next_m * 2
            sample_step = sample_step * 2
        _BUILTIN_M_LIST.append(max_prefill_bs)
        _BUILTIN_M_LIST = sorted(list(set(_BUILTIN_M_LIST)))
    else:
        # When fast warmup isn't enabled, generate m_max and compile all the covered Ms.
        m_max = 1024 * 16
        chunked_prefill_size = get_schedule().chunked_prefill_size
        if chunked_prefill_size < 1:
            m_max = 1024 * 64
        elif chunked_prefill_size > 8192:
            m_max = chunked_prefill_size * 2
        m_max = min(1024 * 128, m_max)
        _BUILTIN_M_LIST += list(range(1, m_max + 1))

    _IS_FIRST_RANK_ON_NODE = get_device().base_gpu_id == gpu_id

    # Check if is the first rank on node.
    # Default each rank will try compile all Ms to
    # load all symbols at the launch stages.
    # Avoid loading symbols at the serving stages.
    _DO_COMPILE_ALL = _IS_FIRST_RANK_ON_NODE


# The warmup kernel types every DeepGEMM build serves. A build that serves more
# declares them in an enum of its own (see
# hardware_backend/sail/deep_gemm/kernel_types.py); the signatures below take the
# bare ``Enum`` because every table keys on ``.name``, which any member has.
class DeepGemmKernelType(IntEnum):
    GROUPED_GEMM_NT_F8F8BF16_MASKED = auto()
    GROUPED_GEMM_NT_F8F8BF16_CONTIG = auto()
    GROUPED_GEMM_NT_BF16_MASKED = auto()
    GROUPED_GEMM_NT_BF16_CONTIG = auto()
    GEMM_NT_F8F8BF16 = auto()
    GEMM_NT_F8F8BF16_BLOCK32 = auto()
    GEMM_NT_BF16BF16F32 = auto()
    # Every other layout is served by a build-specific enum: the per-channel,
    # nopad, int8, fp4 and int4 GEMMs have no scale layout the CUDA build takes.


# Grouped layouts every build stores contiguously along M, so their warmup M
# list is trimmed to the build's M alignment. A build that serves contiguous
# layouts of its own answers through _trims_to_contiguous_alignment.
_CONTIG_KERNEL_TYPES = {
    "GROUPED_GEMM_NT_F8F8BF16_CONTIG",
    "GROUPED_GEMM_NT_BF16_CONTIG",
}


_INITIALIZATION_DICT: Dict[Tuple[Enum, int, int, int], bool] = dict()


@contextmanager
def _local_rank_compile_lock(kernel_type: Enum, n: int, k: int, num_groups: int):
    """Serialize one pre-compile group across the ranks sharing DG_JIT_CACHE_DIR.

    Every rank lazily walks the same (kernel_type, n, k, num_groups) groups in
    the same order, so without a lock N local ranks nvcc-compile N identical
    copies of every kernel. The lock holder compiles into the shared cache;
    waiters then find the cubins already present and their pass over the M
    list is execution warmup only.
    """
    lock_dir = Path(os.environ["DG_JIT_CACHE_DIR"]) / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"{kernel_type.name}_n{n}_k{k}_g{num_groups}.lock"
    with open(lock_path, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


# TODO improve code
def _maybe_compile_deep_gemm_one_type_all(
    kernel_type: Enum,
    n: int,
    k: int,
    num_groups: int,
    **executor_kwargs,
) -> None:
    global _INITIALIZATION_DICT
    global _BUILTIN_M_LIST

    # Scale recipes select a different kernel for the same shape.
    query_key = (kernel_type, n, k, num_groups, executor_kwargs.get("recipes"))
    if (
        _ENABLE_JIT_DEEPGEMM_PRECOMPILE
        and _DO_COMPILE_ALL
        # SAIL defers a shape first seen under graph capture to a later eager
        # call, since the warmup allocates and launches outside the graph.
        and not (_is_sail and torch.cuda.is_current_stream_capturing())
        and _INITIALIZATION_DICT.get(query_key) is None
    ):
        _INITIALIZATION_DICT[query_key] = True

        # TODO maybe improve logs
        if not _IN_PRECOMPILE_STAGE and _IS_FIRST_RANK_ON_NODE:
            logger.warning(
                "Entering DeepGEMM JIT Pre-Compile session. "
                "It may take a long time (typically 10-20 mins) "
                "if you have not run `sglang.compile_deep_gemm`. "
                "It is recommended to run `sglang.compile_deep_gemm` with same args as `sglang.launch_server`"
                " for pre-compilation to reduce the overhead if you have not run it before. "
                "For example: "
                "`python3 -m sglang.compile_deep_gemm --model deepseek-ai/DeepSeek-V3 --tp 8 --trust-remote-code`"
            )

        logger.info(
            f"Try DeepGEMM JIT Compiling for "
            f"<{kernel_type.name}> N={n}, K={k}, num_groups={num_groups} with all Ms."
            f"{' It only takes a little time (typically 1 sec) if you have run `python3 -m sglang.compile_deep_gemm`. ' if not _IN_PRECOMPILE_STAGE else ''}"
        )

        with _local_rank_compile_lock(kernel_type, n, k, num_groups):
            _compile_deep_gemm_one_type_all(
                kernel_type=kernel_type,
                n=n,
                k=k,
                num_groups=num_groups,
                m_list=_BUILTIN_M_LIST,
                **executor_kwargs,
            )


def _trims_to_contiguous_alignment(kernel_type: Enum) -> bool:
    """Whether the warmup M list is trimmed to the build's M alignment.

    ``_CONTIG_KERNEL_TYPES`` covers the contiguous layouts every build serves.
    A member of another enum is served by a build that declares its own, so ask
    that build, imported on demand the way ``create`` reaches its executors.
    """
    if kernel_type.name in _CONTIG_KERNEL_TYPES:
        return True
    if isinstance(kernel_type, DeepGemmKernelType):
        # Shared types are fully answered above; the CUDA build never imports
        # the platform tree.
        return False
    from sglang.srt.hardware_backend.sail.deep_gemm.warmup import is_contig_layout

    return is_contig_layout(kernel_type.name)


def contiguous_m_alignment() -> int:
    """M alignment of the contiguous grouped layouts.

    Builds that only expose the M-side query (the SAIL vendor build has no
    ``get_mk_alignment_for_contiguous_layout``) answer with it; every other
    build answers with the joint M/K query.
    """
    if hasattr(deep_gemm, "get_mk_alignment_for_contiguous_layout"):
        m_alignment = deep_gemm.get_mk_alignment_for_contiguous_layout()
    else:
        m_alignment = deep_gemm.get_m_alignment_for_contiguous_layout()
    if isinstance(m_alignment, tuple):
        m_alignment = m_alignment[0]
    return m_alignment


# NOTE(alcanderian): get_num_sms should be change when 2-batch-overlap is introduced
def _compile_deep_gemm_one_type_all(
    kernel_type: Enum,
    n: int,
    k: int,
    num_groups: int,
    m_list: List[int],
    **executor_kwargs,
) -> None:
    # Symmetric memory allocation performs a collective operation across all the GPUs.
    # Temporary disable symmetric memory during compilation since it only runs on the first rank.
    saved_context = disable_symmetric_memory_context()
    try:
        if _trims_to_contiguous_alignment(kernel_type):
            m_alignment = contiguous_m_alignment()
            m_list = sorted(list(set(m for m in m_list if m % m_alignment == 0)))

        if not m_list:
            return

        # Here the precompilation is only run on the first rank, so gpu_id should be 0
        memory_budget = get_available_gpu_memory(
            device="cuda", gpu_id=torch.cuda.current_device()
        )

        # If the memory budget is less memory requirement, we need to reduce max_m to avoid out of memory, which might further cause hanging during warmup
        max_m = max(m_list)
        borrows_rhs = "rhs" in executor_kwargs

        def memory_requirement(max_m: int) -> float:
            return _warmup_memory_requirement(
                kernel_type,
                max_m=max_m,
                n=n,
                k=k,
                num_groups=num_groups,
                borrows_rhs=borrows_rhs,
            )

        required_memory = memory_requirement(max_m)
        logger.info(
            f"Required memory for warmup: {required_memory}GB, Available memory: {memory_budget}GB"
        )
        if memory_budget < required_memory:
            # TODO: Maybe compute the max_m based on the memory budget
            while memory_requirement(max_m) > memory_budget and max_m > 2048:
                max_m = max_m // 2
            logger.warning(
                f"Available memory {memory_budget}GB is less than required memory {required_memory}GB for warmup, reducing max_m to {max_m} to avoid out of memory"
            )
            m_list = [m for m in m_list if m <= max_m]

        # Need some methods to estimate needed memory for warmup
        executor = _BaseWarmupExecutor.create(
            kernel_type,
            max_m=max_m,
            n=n,
            k=k,
            num_groups=num_groups,
            **executor_kwargs,
        )

        has_compile_mode_api = hasattr(deep_gemm, "get_compile_mode") and hasattr(
            deep_gemm, "set_compile_mode"
        )
        if has_compile_mode_api:
            old_compile_mode = deep_gemm.get_compile_mode()
            deep_gemm.set_compile_mode(1)

        # TODO can use multi thread
        for m in tqdm(m_list, desc="DeepGEMM warmup"):
            executor.execute(m=m)
        if has_compile_mode_api:
            deep_gemm.set_compile_mode(old_compile_mode)

        # clean up input buffers
        torch.cuda.current_stream().synchronize()
        del executor
        torch.cuda.empty_cache()
    finally:
        # Restore symmetric memory context
        restore_symmetric_memory_context(saved_context)


def _warmup_memory_requirement(
    kernel_type: Enum,
    *,
    max_m: int,
    n: int,
    k: int,
    num_groups: int,
    borrows_rhs: bool,
) -> float:
    """Warmup memory in GB, less the grouped FP8 weights and scales the
    executor borrows from the caller instead of allocating."""
    required = _BaseWarmupExecutor.get_memory_requirement(
        kernel_type, max_m=max_m, n=n, k=k, num_groups=num_groups
    )
    if borrows_rhs and kernel_type.name in (
        "GROUPED_GEMM_NT_F8F8BF16_CONTIG",
        "GROUPED_GEMM_NT_F8F8BF16_MASKED",
    ):
        rhs_scales = ceil_div(n, _BLOCK_SIZE) * ceil_div(k, _BLOCK_SIZE) * 4
        required -= num_groups * (n * k + rhs_scales) / (1 << 30)
    return required


def check_and_skip_execute(func):
    """Decorator that checks if the m exceeds self.max_m"""

    def wrapper(self, m):
        if hasattr(self, "max_m") and m > self.max_m:
            logger.warning(f"Skip DeepGEMM warmup: {m=} > max_m={self.max_m}.")
            return
        return func(self, m)

    return wrapper


class _BaseWarmupExecutorMeta(type):
    """Metaclass that automatically decorates 'execute' methods"""

    def __new__(cls, name, bases, attrs):
        if "execute" in attrs:
            attrs["execute"] = check_and_skip_execute(attrs["execute"])
        return super().__new__(cls, name, bases, attrs)


class _BaseWarmupExecutor(metaclass=_BaseWarmupExecutorMeta):
    @staticmethod
    def create(kernel_type: Enum, **kwargs):
        factory = _WARMUP_EXECUTORS.get(kernel_type)
        if factory is None:
            # Kernel types only the SAIL vendor build serves; their executors
            # live under srt/hardware_backend/sail and are imported on demand.
            from sglang.srt.hardware_backend.sail.deep_gemm.warmup import (
                create_sail_warmup_executor,
            )

            return create_sail_warmup_executor(kernel_type, **kwargs)
        return factory(**kwargs)

    @staticmethod
    def get_memory_requirement(
        kernel_type: Enum, max_m: int, n: int, k: int, num_groups: int
    ) -> float:
        # FP32 input scales remain live while DeepGEMM converts their layout.
        _GB = 1 << 30
        name = kernel_type.name
        if name == "GEMM_NT_BF16BF16F32":
            # bf16 lhs + bf16 rhs + fp32 out
            return (max_m * k * 2 + n * k * 2 + max_m * n * 4) / _GB
        if name == "GROUPED_GEMM_NT_BF16_MASKED":
            return (
                num_groups * max_m * k * 2
                + num_groups * n * k * 2
                + num_groups * 4
                + num_groups * max_m * n * 2
            ) / _GB
        if name == "GROUPED_GEMM_NT_BF16_CONTIG":
            return (
                max_m * k * 2 + num_groups * n * k * 2 + max_m * 4 + max_m * n * 2
            ) / _GB
        block_size = 32 if name == "GEMM_NT_F8F8BF16_BLOCK32" else _BLOCK_SIZE
        lhs_scales = max_m * ceil_div(k, block_size) * 4
        rhs_scales = ceil_div(n, block_size) * ceil_div(k, block_size) * 4
        if name in ("GEMM_NT_F8F8BF16", "GEMM_NT_F8F8BF16_BLOCK32"):
            return (
                max_m * k
                + n * k
                + max_m * n * 2
                + lhs_scales
                + rhs_scales
                + _get_fp8_scale_workspace(
                    max_m, n, k, lhs_groups=1, rhs_groups=1, block_size=block_size
                )
            ) / _GB
        if name == "GROUPED_GEMM_NT_F8F8BF16_MASKED":
            return (
                num_groups * max_m * k
                + num_groups * n * k
                + num_groups * 4
                + num_groups * max_m * n * 2
                + num_groups * (lhs_scales + rhs_scales)
                + _get_fp8_scale_workspace(
                    max_m,
                    n,
                    k,
                    lhs_groups=num_groups,
                    rhs_groups=num_groups,
                    block_size=block_size,
                )
            ) / _GB
        if name == "GROUPED_GEMM_NT_F8F8BF16_CONTIG":
            return (
                max_m * k
                + num_groups * n * k
                + max_m * 4
                + max_m * n * 2
                + lhs_scales
                + _get_fp8_scale_workspace(
                    max_m,
                    n,
                    k,
                    lhs_groups=1,
                    rhs_groups=num_groups,
                    block_size=block_size,
                )
                + num_groups * rhs_scales
            ) / _GB
        # Every remaining layout is declared by the build that serves it; that
        # build's module prices it against the buffers its own executors allocate.
        from sglang.srt.hardware_backend.sail.deep_gemm.memory import (
            sail_memory_requirement,
        )

        return sail_memory_requirement(
            kernel_type, max_m=max_m, n=n, k=k, num_groups=num_groups
        )

    def __init__(self, max_m: int, n: int, k: int, num_groups: int):
        self.max_m = max_m
        while True:
            try:
                self.setup_tensors(self.max_m, n, k, num_groups)
                break
            except torch.OutOfMemoryError:
                # Only SAIL shrinks M on OOM; other builds keep failing loudly.
                if not _is_sail or self.max_m <= 1:
                    raise
                # Drop the partially allocated tensors but keep executor config
                # such as the recipe, then shrink M.
                for name, value in list(vars(self).items()):
                    if isinstance(value, torch.Tensor):
                        delattr(self, name)
                del value
                torch.cuda.empty_cache()
                self.max_m = max(1, self.max_m // 2)

    def setup_tensors(self, max_m: int, n: int, k: int, num_groups: int):
        raise NotImplementedError

    def execute(self, m):
        raise NotImplementedError


def _packed_scale_workspace(rows: int, cols: int, groups: int) -> tuple[int, int]:
    packed_bytes = groups * ceil_align(rows, 4) * ceil_div(cols, 4) * 4
    peak_bytes = packed_bytes
    if groups > 1 and rows * cols % 4:
        # DeepGEMM's PyTorch fallback keeps the initial packed allocation while
        # shifting FP32 bits to uint8, padding, and transposing a second copy.
        token_scales = groups * rows * cols
        peak_bytes += max(5 * token_scales, token_scales + 2 * packed_bytes)
    return packed_bytes, peak_bytes


def _get_fp8_scale_workspace(
    max_m: int, n: int, k: int, lhs_groups: int, rhs_groups: int, block_size: int = 128
) -> int:
    scale_k = ceil_div(k, block_size)
    if DEEPGEMM_NEED_TMA_ALIGNED_SCALES:
        return lhs_groups * ceil_align(max_m, 4) * scale_k * 4
    if DEEPGEMM_SCALE_UE8M0:
        lhs_packed, lhs_peak = _packed_scale_workspace(max_m, scale_k, lhs_groups)
        _, rhs_peak = _packed_scale_workspace(n, scale_k, rhs_groups)
        # RHS block scales are broadcast to token scales before packing. The
        # int64 index tensor dies before packing; the packed LHS stays live.
        rhs_broadcast = rhs_groups * n * scale_k * 4
        return max(lhs_peak, lhs_packed + rhs_broadcast + max(n * 8, rhs_peak))
    return 0


def _empty_token_fp8(size, block_size=128):
    *dims, k = size
    return (
        torch.empty(size, device="cuda", dtype=torch.float8_e4m3fn),
        torch.ones(
            (*dims, ceil_div(k, block_size)), device="cuda", dtype=torch.float32
        ),
    )


def _empty_block_fp8(size, block_size=128):
    *dims, n, k = size
    return (
        torch.empty(size, device="cuda", dtype=torch.float8_e4m3fn),
        torch.ones(
            (*dims, ceil_div(n, block_size), ceil_div(k, block_size)),
            device="cuda",
            dtype=torch.float32,
        ),
    )


_BLOCK_SIZE = 128


class _NormalWarmupExecutor(_BaseWarmupExecutor):
    def __init__(
        self, max_m: int, n: int, k: int, num_groups: int, block_size: int = 128
    ):
        self.recipe = (1, block_size, block_size)
        super().__init__(max_m, n, k, num_groups)

    def setup_tensors(self, max_m: int, n: int, k: int, num_groups: int):
        block_size = self.recipe[1]
        self.lhs_q, self.lhs_s = _empty_token_fp8((max_m, k), block_size)
        self.rhs_q, self.rhs_s = _empty_block_fp8((n, k), block_size)
        self.out = torch.empty((max_m, n), device="cuda", dtype=torch.bfloat16)

    def execute(self, m):
        deep_gemm.fp8_gemm_nt(
            (self.lhs_q[:m], self.lhs_s[:m]),
            (self.rhs_q, self.rhs_s),
            self.out[:m],
            recipe=self.recipe,
        )


class _GroupedFP8WarmupExecutor(_BaseWarmupExecutor):
    """Grouped FP8 GEMMs run the caller's weights and scale recipes when given,
    so the warmup compiles the kernel the model runs (an MXFP4 weight scales
    every 32 K, the FP8 stand-in every 128) and holds no copy of the weights."""

    def __init__(
        self, max_m: int, n: int, k: int, num_groups: int, rhs=None, recipes=()
    ):
        self._rhs = rhs
        self.recipes = dict(recipes)
        super().__init__(max_m, n, k, num_groups)

    def _lhs_block_size(self) -> int:
        recipe_a = self.recipes.get("recipe_a")
        return recipe_a[1] if recipe_a else _BLOCK_SIZE

    def _rhs_or_stand_in(self, num_groups: int, n: int, k: int):
        if self._rhs is not None:
            return self._rhs
        return _empty_block_fp8((num_groups, n, k))


def _runner_contiguous_alignments(num_groups: int) -> List[int]:
    """Layout alignments the MoE runner can pick for ``num_groups`` experts.

    The runner aligns each batch to get_contiguous_layout_alignment of its
    assignments, and DeepGEMM compiles one kernel per alignment (its BLOCK_M).
    The alignment depends only on the rows per expert, and from the base
    alignment up it is the base, so rows 1..base reach every one.
    """
    from sglang.srt.layers.deep_gemm_wrapper import entrypoint

    if getattr(entrypoint, "deep_gemm", None) is None:
        return []
    base = entrypoint.base_contiguous_layout_alignment()
    return sorted(
        {
            entrypoint.get_contiguous_layout_alignment(
                rows * num_groups, num_groups, base
            )
            for rows in range(1, base + 1)
        }
    )


class _GroupedContWarmupExecutor(_GroupedFP8WarmupExecutor):
    def setup_tensors(self, max_m: int, n: int, k: int, num_groups: int):
        from sglang.srt.layers.deep_gemm_wrapper.entrypoint import (
            contiguous_layout_alignment_scope,
        )

        self.lhs_q, self.lhs_s = _empty_token_fp8((max_m, k), self._lhs_block_size())
        self.rhs_q, self.rhs_s = self._rhs_or_stand_in(num_groups, n, k)
        self.m_indices = torch.zeros((max_m,), device="cuda", dtype=torch.int32)
        self.out = torch.empty((max_m, n), device="cuda", dtype=torch.bfloat16)
        self.runner_alignments = _runner_contiguous_alignments(num_groups)
        self.alignment_scope = contiguous_layout_alignment_scope

    def _run(self, m):
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            (self.lhs_q[:m], self.lhs_s[:m]),
            (self.rhs_q, self.rhs_s),
            self.out[:m],
            self.m_indices[:m],
            **self.recipes,
        )

    def execute(self, m):
        self._run(m)
        # Warmup runs at the alignment of the call that triggered it; the first
        # M to reach each other alignment warms that kernel at M = alignment.
        while self.runner_alignments and self.runner_alignments[0] <= m:
            alignment = self.runner_alignments.pop(0)
            with self.alignment_scope(alignment):
                self._run(alignment)


class _BF16GroupedContWarmupExecutor(_BaseWarmupExecutor):
    def __init__(self, max_m: int, n: int, k: int, num_groups: int):
        super().__init__(max_m, n, k, num_groups)

    def setup_tensors(self, max_m: int, n: int, k: int, num_groups: int):
        self.a = torch.empty((max_m, k), device="cuda", dtype=torch.bfloat16)
        self.b = torch.empty((num_groups, n, k), device="cuda", dtype=torch.bfloat16)
        self.m_indices = torch.zeros((max_m,), device="cuda", dtype=torch.int32)
        self.out = torch.empty((max_m, n), device="cuda", dtype=torch.bfloat16)

    def execute(self, m):
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
            self.a[:m],
            self.b,
            self.out[:m],
            self.m_indices[:m],
        )


class _GroupedMaskedWarmupExecutor(_GroupedFP8WarmupExecutor):
    def setup_tensors(self, max_m: int, n: int, k: int, num_groups: int):
        self.lhs_q, self.lhs_s = _empty_token_fp8(
            (num_groups, max_m, k), self._lhs_block_size()
        )
        self.rhs_q, self.rhs_s = self._rhs_or_stand_in(num_groups, n, k)
        self.masked_m = torch.zeros((num_groups,), device="cuda", dtype=torch.int32)
        self.out = torch.empty(
            (num_groups, max_m, n), device="cuda", dtype=torch.bfloat16
        )

    def execute(self, m):
        deep_gemm.fp8_m_grouped_gemm_nt_masked(
            (self.lhs_q, self.lhs_s),
            (self.rhs_q, self.rhs_s),
            self.out,
            masked_m=self.masked_m,
            # DeepGEMM uses `expect_m` instead of input shape for `get_best_config`
            expected_m=m,
            **self.recipes,
        )


class _BF16F32WarmupExecutor(_BaseWarmupExecutor):
    def setup_tensors(self, max_m: int, n: int, k: int, num_groups: int):
        self.lhs = torch.empty((max_m, k), device="cuda", dtype=torch.bfloat16)
        self.rhs = torch.empty((n, k), device="cuda", dtype=torch.bfloat16)
        self.out = torch.empty((max_m, n), device="cuda", dtype=torch.float32)

    def execute(self, m):
        deep_gemm.bf16_gemm_nt(self.lhs[:m], self.rhs, self.out[:m])


class _BF16GroupedMaskedWarmupExecutor(_BaseWarmupExecutor):
    def __init__(self, max_m: int, n: int, k: int, num_groups: int):
        super().__init__(max_m, n, k, num_groups)

    def setup_tensors(self, max_m: int, n: int, k: int, num_groups: int):
        self.a = torch.empty(
            (num_groups, max_m, k), device="cuda", dtype=torch.bfloat16
        )
        self.b = torch.empty((num_groups, n, k), device="cuda", dtype=torch.bfloat16)
        self.masked_m = torch.zeros((num_groups,), device="cuda", dtype=torch.int32)
        self.out = torch.empty(
            (num_groups, max_m, n), device="cuda", dtype=torch.bfloat16
        )

    def execute(self, m):
        deep_gemm.m_grouped_bf16_gemm_nt_masked(
            self.a,
            self.b,
            self.out,
            masked_m=self.masked_m,
            # DeepGEMM uses `expect_m` instead of input shape for `get_best_config`
            expected_m=m,
        )


# The executors for the kernel types every DeepGEMM build serves. A build's own
# types are served by srt/hardware_backend/sail/deep_gemm/warmup.py, which
# `create` imports on demand when this table has no entry for the name.
_WARMUP_EXECUTORS: Dict[Enum, Callable] = {
    DeepGemmKernelType.GEMM_NT_F8F8BF16: _NormalWarmupExecutor,
    DeepGemmKernelType.GEMM_NT_F8F8BF16_BLOCK32: partial(
        _NormalWarmupExecutor, block_size=32
    ),
    DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_CONTIG: _GroupedContWarmupExecutor,
    DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_MASKED: _GroupedMaskedWarmupExecutor,
    DeepGemmKernelType.GEMM_NT_BF16BF16F32: _BF16F32WarmupExecutor,
    DeepGemmKernelType.GROUPED_GEMM_NT_BF16_CONTIG: _BF16GroupedContWarmupExecutor,
    DeepGemmKernelType.GROUPED_GEMM_NT_BF16_MASKED: _BF16GroupedMaskedWarmupExecutor,
}


def deep_gemm_execution_hook(
    m: int, n: int, k: int, num_groups: int, kernel_type: Enum, **executor_kwargs
):
    """``executor_kwargs`` reach the warmup executor: grouped FP8 calls pass
    their weights as ``rhs`` and their scale recipes as ``recipes``."""
    if _is_musa:
        return nullcontext()

    return _deep_gemm_execution_hook(
        m, n, k, num_groups, kernel_type, **executor_kwargs
    )


@contextmanager
def _deep_gemm_execution_hook(
    m: int, n: int, k: int, num_groups: int, kernel_type: Enum, **executor_kwargs
):
    if m > 0:
        _maybe_compile_deep_gemm_one_type_all(
            kernel_type, n, k, num_groups, **executor_kwargs
        )
    yield


def pp_parallel_deep_gemm_warmup(runner) -> None:
    """Run per-PP-rank dummy DECODE+EXTEND forwards so each rank's
    DeepGEMM JIT compiles in parallel instead of serially via the warmup
    /generate flowing through the pipeline. Opt-in via
    SGLANG_PP_PARALLEL_DEEPGEMM_WARMUP.

    Driven from BaseRunner.warmup(), which passes the runner; the dummy
    forwards go through runner._dummy_run (the autotune/dummy-run machinery now
    lives on BaseRunner). ModelRunner state is read via runner.model_runner.
    """
    model_runner = runner.model_runner
    # n_splits ~= n_sms / ceil(bs/block_m) with block_m=64; sweep 5 bs to
    # cover the brackets real /generate hits (smallest decode shape,
    # mid-low, two mid, and n_splits=1 for ~5K+ token prefill). Ceil-align
    # bs to the CP padding alignment (cp_size, or 2*cp_size for DSA
    # in-seq-split). _dummy_run does not pad q/hidden like the real flow, so
    # an unaligned bs makes DSA's padded num_splits longer than the q tokens
    # and trips FlashMLA's "num_splits must have shape (b+1)" check.
    from sglang.srt.layers.cp.padding import get_cp_padding_align_size
    from sglang.srt.layers.dp_attention import require_mlp_sync

    n_sms = torch.cuda.get_device_properties(model_runner.device).multi_processor_count
    block_m = 64
    cp = max(get_cp_padding_align_size(), 1)

    attn_tp_size = get_parallel().attn_tp_size
    mlp_sync = require_mlp_sync()

    def _align(bs: int) -> int:
        # Align to lcm(cp, attn_tp_size) so the CP multiple isn't undone by a
        # later attn_tp align (e.g. cp=2, attn_tp=3: 128 -> 128 -> 129).
        align = cp
        if mlp_sync and attn_tp_size > 1:
            align = math.lcm(cp, attn_tp_size)
        return ceil_align(bs, align)

    batch_sizes = sorted(
        {
            _align(bs)
            for bs in (
                1,
                2 * block_m,
                max(n_sms // 8, 2) * block_m,
                max(n_sms // 4, 4) * block_m,
                n_sms * block_m,
            )
        }
    )

    # In PD, prefill-only nodes never decode (indexer would OOM at large
    # bs) and decode-only nodes never extend.
    disagg_mode = get_disagg().disaggregation_mode
    run_decode = model_runner.is_generation and disagg_mode != "prefill"
    run_extend = disagg_mode != "decode"

    logger.info(
        "PP-parallel DeepGEMM warmup start "
        "(pp_rank=%d, tp_rank=%d, batch_sizes=%s, disagg=%s).",
        get_parallel().pp_rank,
        get_parallel().tp_rank,
        batch_sizes,
        disagg_mode,
    )

    # One buffer set sized to the largest shape, reused across the sweep
    # (the decode runner's max_bs is too small for n_sms*block_m).
    dummy_buffers = runner._alloc_dummy_decode_buffers(max(batch_sizes))

    t0 = time.perf_counter()
    with torch.inference_mode():
        for bs in batch_sizes:
            if run_decode:
                runner._dummy_run(
                    batch_size=bs,
                    forward_mode_override=ForwardMode.DECODE,
                    buffers=dummy_buffers,
                )
            if run_extend:
                runner._dummy_run(
                    batch_size=bs,
                    forward_mode_override=ForwardMode.EXTEND,
                    buffers=dummy_buffers,
                )

    logger.info(
        "PP-parallel DeepGEMM warmup done in %.2fs (pp_rank=%d).",
        time.perf_counter() - t0,
        get_parallel().pp_rank,
    )
