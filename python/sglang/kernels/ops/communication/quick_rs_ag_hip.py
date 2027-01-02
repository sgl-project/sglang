"""Row-block reduce-scatter and all-gather on ROCm from quick all-reduce's two phases (JIT, csrc/distributed/
quick_rs_ag_hip.cuh, on the JIT codecs in csrc/distributed/quick_all_reduce/). Rank r owns rows
[r * T / W, (r + 1) * T / W) of a (T, H) bf16 tensor; reduce_scatter returns that block of the group sum,
all_gather reassembles the blocks (all_gather_parts: up to four separately allocated per-row parts in one call).
Each phase quantizes at the given level (sgl-kernel's QuickReduceQuantLevel), so all_gather(reduce_scatter(x)) has
the error of one quick all-reduce.

Coverage: gfx94x / gfx95x, world size 2, 4 or 8 on one node (``supported()``), bf16 data (any dtype for the RAW
all-gather), at most 1 GiB per call, 16-byte aligned tensors.
"""

from typing import Optional

import torch
import torch.distributed as dist

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

_ENTRY_POINTS = (
    "init",
    "get_handle",
    "open_handles",
    "reduce_scatter",
    "all_gather",
    "all_gather_segs",
    "destroy",
    "handle_bytes",
)
FP, INT8, INT6, INT4, RAW = 0, 1, 2, 3, 4  # RAW: exact byte all-gather only
_LEVELS = (FP, INT8, INT6, INT4, RAW)
_WORLD_SIZES = (2, 4, 8)
_MAX_BYTES = 1 << 30  # the kernels address the buffer with 32-bit offsets
# Grid cap: sgl-kernel's quick all-reduce kMaxNumBlocks (304 CUs x 4).
_MAX_BLOCKS = 304 * 4
# Reduce-scatters from this many tiles send two tiles per flag release on gfx950 at world size 8: the crossover
# of sgl-kernel's quick all-reduce two-shot (between 288 and 576 tiles on MI350X TP8).
_RS_TWO_TILES_MIN = 512


@cache_once
def _module():
    return load_jit(
        "quick_rs_ag_hip",
        _MAX_BLOCKS,
        cuda_files=["distributed/quick_rs_ag_hip.cuh"],
        cuda_wrappers=[
            (name, f"quick_rs_ag_hip::QuickRsAg::{name}") for name in _ENTRY_POINTS
        ],
        # sgl-kernel's build defines
        extra_cuda_cflags=[
            f"-DQR_MAX_BLOCKS={_MAX_BLOCKS}",
            "-D__HIP_NO_HALF_OPERATORS__=1",
            "-D__HIP_NO_HALF_CONVERSIONS__=1",
        ],
    )


def supported(world_size: int) -> bool:
    """Whether ``QuickRsAg`` serves a group of ``world_size`` on this node's GPUs: ROCm gfx94x / gfx95x,
    world size 2, 4 or 8. Compiles nothing."""
    if world_size not in _WORLD_SIZES:
        return False
    hip = current_arch().hip
    return hip is not None and hip.gcn_arch.startswith(("gfx94", "gfx95"))


def _default_rs_two_tiles_min(world_size: int) -> int:
    hip = current_arch().hip
    gfx950 = hip is not None and hip.gcn_arch.startswith("gfx950")
    return _RS_TWO_TILES_MIN if gfx950 and world_size == 8 else 0


def _check_level(level: int) -> None:
    if level not in _LEVELS:
        raise ValueError(
            f"unknown quick reduce level {level}, expected one of {_LEVELS}"
        )


class QuickRsAg:
    """One rank's row-block reduce-scatter / all-gather over ``group`` (a non-NCCL group of one node).

    Reduce-scatters and all-gathers on one instance must alternate (rs, ag, rs, ...; either may come first):
    every tile has one slot per phase, and only the other kind's call proves that all ranks have read it. A
    second call of the same kind raises RuntimeError before launching; a captured graph must also alternate
    across its replay boundary. ``close()`` (or leaving the ``with`` block) frees the buffers; peers map them,
    so close every rank together after its last call has completed.

    ``rs_two_tiles_min``: reduce-scatters of at least this many tiles send two per flag release (same output for
    every level); 0 never. Defaults to 512 on gfx950 at world size 8, else 0.

    Every rank must pass the same ``max_bytes`` and ``rs_two_tiles_min``: both fix where a rank writes into its
    peers' buffers, so the constructor compares them across ranks and raises on a difference. ``level`` is the
    reducing level (FP / INT8 / INT6 / INT4); RAW is an all-gather level only (``all_gather(level=RAW)``).
    """

    def __init__(
        self,
        group,
        max_bytes: int,
        level: int = INT4,
        rs_two_tiles_min: Optional[int] = None,
    ):
        self._ptr = 0
        _check_level(level)
        if level == RAW:
            raise ValueError(
                "RAW is an all-gather level only: construct with FP / INT8 / INT6 / INT4 "
                "and pass level=RAW to all_gather"
            )
        self.group, self.level = group, level
        self.rank, self.world_size = dist.get_rank(group), dist.get_world_size(group)
        # Checked before the JIT build, which only succeeds on a ROCm toolchain.
        if not 0 < max_bytes <= _MAX_BYTES:
            raise ValueError(f"max_bytes must be in (0, 1 GiB], got {max_bytes}")
        if self.world_size not in _WORLD_SIZES:
            raise ValueError(
                f"quick RS/AG serves world size 2, 4 or 8, got {self.world_size}"
            )
        if not supported(self.world_size):
            hip = current_arch().hip
            raise RuntimeError(
                "quick RS/AG needs a ROCm gfx94x / gfx95x GPU, got "
                + (hip.gcn_arch if hip is not None else "no ROCm GPU")
            )
        if rs_two_tiles_min is None:
            rs_two_tiles_min = _default_rs_two_tiles_min(self.world_size)
        if not 0 <= rs_two_tiles_min < 2**32:
            raise ValueError(
                f"rs_two_tiles_min must be in [0, 2^32), got {rs_two_tiles_min}"
            )
        self.rs_two_tiles_min = rs_two_tiles_min
        # Reject layout mismatches collectively before any rank allocates or exports
        # HIP memory. A local IPC error would otherwise strand peers in the gather.
        layouts = [None] * self.world_size
        dist.all_gather_object(layouts, (max_bytes, rs_two_tiles_min), group=group)
        # max_bytes sets the buffer layout every rank writes into on its peers (flag area, phase offsets): a
        # difference would write outside a peer's buffer. A rank sending two tiles per flag and one waiting on
        # every tile's flag would hang.
        for i, name in enumerate(("max_bytes", "rs_two_tiles_min")):
            if any(p[i] != layouts[0][i] for p in layouts):
                raise ValueError(
                    f"{name} differs across ranks: " + str([p[i] for p in layouts])
                )

        self._ptr = _module().init(
            self.world_size, self.rank, max_bytes, rs_two_tiles_min
        )
        # Host tensors whatever the default device (the server sets it to the GPU).
        handle = torch.empty(_module().handle_bytes(), dtype=torch.uint8, device="cpu")
        _module().get_handle(self._ptr, handle)
        handles = [None] * self.world_size
        dist.all_gather_object(handles, handle, group=group)
        _module().open_handles(self._ptr, torch.stack([h.cpu() for h in handles]))

    def reduce_scatter(
        self,
        full: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        halo_rows: int = 0,
    ) -> torch.Tensor:
        """(T, H) per rank -> (T / W + halo_rows, H) rows of the sum: this rank's block preceded by halo_rows rows
        (rank 0: followed by them), bitwise equal to those rows on the rank that owns them. T divisible by W, and
        (T / W) * H * 2 bytes a multiple of 16; with a halo, (T / W) * H and halo_rows * H must be multiples of 64
        elements. Must follow an all_gather (or be the first call)."""
        if full.ndim != 2 or not full.is_contiguous():
            raise ValueError("reduce_scatter takes a contiguous (T, H) tensor")
        t, h = full.shape
        if t % self.world_size != 0:
            raise ValueError(
                f"T={t} is not divisible by the world size {self.world_size}"
            )
        if out is None:
            out = torch.empty(
                (t // self.world_size + halo_rows, h),
                dtype=full.dtype,
                device=full.device,
            )
        _module().reduce_scatter(
            self._ptr, full.view(-1), out.view(-1), self.level, halo_rows * h
        )
        return out

    def all_gather(
        self,
        shard: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        level: Optional[int] = None,
    ) -> torch.Tensor:
        """(T / W, H) row block per rank -> (T, H), blocks in rank order; a stacked (n, T / W, H) block gathers into
        (n, T, H). level=RAW copies the bytes exactly and takes any dtype whose rows are a multiple of 16 bytes per
        block segment (e.g. packed MX data); other levels take bf16 only. Must follow a reduce_scatter (or be the
        first call)."""
        if shard.ndim not in (2, 3) or not shard.is_contiguous():
            raise ValueError("all_gather takes a contiguous (S, H) or (n, S, H) tensor")
        level = self.level if level is None else level
        _check_level(level)
        segments = shard.shape[0] if shard.ndim == 3 else 1
        s, h = shard.shape[-2:]
        if out is None:
            out = torch.empty(
                (*shard.shape[:-2], s * self.world_size, h),
                dtype=shard.dtype,
                device=shard.device,
            )
        if level == RAW and shard.dtype != torch.bfloat16:
            shard = shard.view(-1).view(torch.uint8).view(torch.bfloat16)
            flat_out = out.view(-1).view(torch.uint8).view(torch.bfloat16)
        else:
            flat_out = out.view(-1)
        _module().all_gather(self._ptr, shard.view(-1), flat_out, level, segments)
        return out

    def all_gather_parts(self, *parts: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Exact all-gather of up to 4 separately allocated per-row parts of this rank's block in one call: each
        contiguous (S, ...) part of any dtype, a multiple of 16 bytes, gathers into (W * S, ...), blocks in rank
        order. The bytes of all_gather(level=RAW) on the parts concatenated per row, without the concatenation
        before or the per-part copies after. An all-gather for the alternation rule."""
        if not 1 <= len(parts) <= 4:
            raise ValueError(f"all_gather_parts takes 1 to 4 parts, got {len(parts)}")
        outs, table = [], []
        for part in parts:
            if (
                not part.is_contiguous()
                or part.ndim < 1
                or part.device != parts[0].device
            ):
                raise ValueError(
                    "all_gather_parts takes contiguous tensors on one device"
                )
            out = torch.empty(
                (part.shape[0] * self.world_size, *part.shape[1:]),
                dtype=part.dtype,
                device=part.device,
            )
            outs.append(out)
            table.append(
                (part.data_ptr(), out.data_ptr(), part.numel() * part.element_size())
            )
        # Host tensor: the addresses become kernel arguments (captured by value in a CUDA graph).
        _module().all_gather_segs(
            self._ptr,
            # only its device is read; uint8 so any dtype (e.g. fp4x2) crosses the FFI
            outs[0].view(-1).view(torch.uint8),
            torch.tensor(table, dtype=torch.int64, device="cpu"),
        )
        return tuple(outs)

    def close(self) -> None:
        if self._ptr:
            ptr, self._ptr = self._ptr, 0
            _module().destroy(ptr)

    def __enter__(self) -> "QuickRsAg":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):
        # At interpreter exit the module or the HIP runtime may already be gone.
        try:
            self.close()
        except Exception:
            pass
