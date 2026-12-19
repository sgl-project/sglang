"""Own, check and rebind kernel argument bytes for CUDA graph launches."""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from typing import Optional

from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.spec import LaunchOverride, TemplateArg


@dataclass(frozen=True)
class ScratchOffset:
    offset: int


_FIELD_WIDTH = {
    "u8": 1,
    "u16": 2,
    "u32": 4,
    "pad32": 4,
    "size": 8,
    "null": 8,
    "scratch": 8,
}


def _template_field(slot, raw, pointers, scratch, bound):
    if type(slot) is int:
        if not 0 <= slot < len(pointers) or raw != pointers[slot].to_bytes(8, "little"):
            raise ValueError("template pointer mismatch")
        bound.add(slot)
        return slot
    if slot == "scratch":
        ptr = int.from_bytes(raw, "little")
        if len(raw) != 8 or not scratch[0] <= ptr < scratch[1]:
            raise ValueError("template pointer outside scratch")
        return ScratchOffset(ptr - scratch[0])
    if (
        (slot == "scalar" and len(raw) in (1, 2, 4))
        or (slot in ("u8", "u16", "u32") and len(raw) == _FIELD_WIDTH[slot])
        or (slot == "pad32" and raw == bytes(4))
        or (slot == "null" and raw == bytes(8))
        or (
            slot == "size"
            and len(raw) == 8
            and 0 < int.from_bytes(raw, "little") <= 0x7FFFFFFF
        )
    ):
        return raw
    raise ValueError("unexpected scalar, pointer or opaque template argument")


def _bind_field(value, pointers, scratch):
    if isinstance(value, bytes):
        return value
    if isinstance(value, int):
        return pointers[value].to_bytes(8, "little")
    if isinstance(value, ScratchOffset):
        if not scratch:
            raise ValueError("missing template scratch")
        return (scratch + value.offset).to_bytes(8, "little")
    return b"".join(_bind_field(v, pointers, scratch) for v in value)


_BF16_CLAMP = (
    "_ZN2at6native29vectorized_elementwise_kernelILi8EZZZNS0_49_GLOBAL__N__"
    "037c6ad9_16_TensorCompare_cu_71e06f4e19launch_clamp_scalarERNS_18TensorIteratorBase"
    "EN3c106ScalarES6_NS0_6detail11ClampLimitsEENKUlvE_clEvENKUlvE10_clEvEUlNS5_"
    "8BFloat16EE_St5arrayIPcLm2EELb0EEEviT0_T1_"
)
_BF16_MUL = (
    "_ZN2at6native18elementwise_kernelILi128ELi4EZNS0_22gpu_kernel_impl_nocast"
    "INS0_13BinaryFunctorIN3c108BFloat16ES5_S5_NS0_15binary_internal10MulFunctorIf"
    "EEEEEEvRNS_18TensorIteratorBaseERKT_EUliE_EEviT1_"
)
_BF16_SUM = (
    "_ZN2at6native13reduce_kernelILi128ELi4ENS0_8ReduceOpIN3c108BFloat16ENS0_"
    "14func_wrapper_tIS4_ZNS0_11sum_functorIS4_fS4_EclERNS_14TensorIteratorEEUlffE_EE"
    "jS4_Li4ELi8EEEEEvT1_"
)
_SM100_LAYOUTS = {
    _BF16_CLAMP: ((0, 4), (8, 24), (32, 16)),
    _BF16_MUL: ((0, 4), (8, 648)),
    _BF16_SUM: ((0, 1048),),
}


def _clear_unused_offsets(raw: bytearray, base: int, arity: int) -> bool:
    # ATen/cuda/detail/OffsetCalculator.cuh: get() reads only the first
    # dims of sizes_[25] (three uint32s per divider) and strides_[25][arity].
    dims = int.from_bytes(raw[base : base + 4], "little")
    if not 0 < dims <= 25:
        return False
    sizes = base + 4
    strides = sizes + 25 * 12
    raw[sizes + dims * 12 : strides] = bytes((25 - dims) * 12)
    raw[strides + dims * arity * 4 : strides + 25 * arity * 4] = bytes(
        (25 - dims) * arity * 4
    )
    return True


def _canonical_aten_buffers(name: str, bufs: tuple[bytes, ...]) -> tuple[bytes, ...]:
    """ATen 2.15 CUDA ABI only. Unknown specializations remain byte-exact.

    Canonicalize the launch itself, not just its digest: the canary must
    execute the very same argument bytes that will be installed.
    """
    copy_bf16_to_float = (
        "_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_27converting_copy_kernel_cuda"
        "IN3c108BFloat16EfEEvRNS_18TensorIteratorBaseEEUlS4_E_St5arrayIPcLm2EELb0EEEviT0_T1_"
    )
    if name == copy_bf16_to_float and tuple(map(len, bufs)) == (4, 1, 16):
        # The stateless BF16 -> float conversion lambda is an empty C++ class.
        return bufs[0], b"\0", bufs[2]

    if name == _BF16_CLAMP and tuple(map(len, bufs)) == (4, 24, 16):
        # The reviewed sm_100 image reads ClampLimits and both FP32 bounds
        # at c[0][0x388..0x393], then data[2] at 0x3a0. The host closure
        # tail is not a device argument. Never clear either bound.
        if int.from_bytes(bufs[1][:4], "little") > 2:
            return bufs
        return bufs[0], bufs[1][:12] + bytes(12), bufs[2]

    if name == _BF16_MUL and tuple(map(len, bufs)) == (4, 648):
        # CUDALoops.cuh gpu_kernel_impl_nocast: OffsetCalculator<3>,
        # pointer alignment, data[3], functor. Keep both N and data intact.
        raw = bytearray(bufs[1])
        if not _clear_unused_offsets(raw, 0, 3):
            return bufs
        raw[604:608] = bytes(4)
        raw[632:] = bytes(16)  # stateless MulFunctor, past data[2] at 0x5f8
        return bufs[0], bytes(raw)

    prefix = "_ZN2at6native13reduce_kernelILi128ELi4ENS0_8ReduceOpIfNS0_"
    suffix = "jfLi4ELi4EEEEEvT1_"
    norm = name == prefix + "10NormTwoOpsIfffLb1EEE" + suffix
    if not norm and name != _BF16_SUM and name != prefix + "7MeanOpsIffffEE" + suffix:
        return bufs
    if len(bufs) != 1 or len(bufs[0]) != 1048:
        return bufs
    raw = bytearray(bufs[0])

    def word(offset):
        return int.from_bytes(raw[offset : offset + 4], "little")

    # ATen/native/cuda/Reduce.cuh: ops, identity, ReduceConfig, input
    # and output calculators, src, dst[2], workspaces, base, flags, noutputs.
    if word(8) != 4 or word(1044) != 1 or raw[64] > 1:
        return bufs
    if norm or name == _BF16_SUM:
        # Empty NormTwoOps or stateless sum lambda + alignment. Both use
        # an FP32 accumulator; the identity at offset 4 is live.
        raw[:4] = bytes(4)
    raw[65:68] = bytes(3)
    for base, arity in ((72, 1), (476, 2)):
        if not _clear_unused_offsets(raw, base, arity):
            return bufs
    raw[980:984] = bytes(4)  # pointer alignment
    raw[1000:1008] = bytes(8)  # second destination unused for noutputs == 1
    raw[1042:1044] = bytes(2)  # alignment before noutputs
    return (bytes(raw),)


class OwnedArgs:
    """A kernelParams array that owns copies of a node's argument bytes."""

    __slots__ = ("_bufs", "_ptrs")

    def __init__(self, k: driver.KernelNode, *, canonicalize_aten: bool = False):
        layout = driver.param_layout(k.func)
        kp = int(k.params.kernelParams)
        if not kp or not layout:
            raise ValueError(f"{k.name}: only kernelParams-form nodes are supported")
        ptrs = (ctypes.c_void_p * len(layout)).from_address(kp)
        bufs = tuple(
            ctypes.string_at(ptrs[i], size) for i, (_, size) in enumerate(layout)
        )
        if canonicalize_aten and k.name in _SM100_LAYOUTS:
            canonicalize_aten = layout == _SM100_LAYOUTS[k.name] and driver.func_attr(
                k.func, "BINARY_VERSION"
            ) in (100, 103)
        self._init_bytes(
            _canonical_aten_buffers(k.name, bufs) if canonicalize_aten else bufs
        )

    def _init_bytes(self, bufs: tuple[bytes, ...]) -> None:
        # The driver reads the ABI size, not a C string. Hold the immutable
        # byte copies directly; never index c_char_p (it would stop at NUL).
        self._bufs = bufs
        self._ptrs = (ctypes.c_char_p * len(bufs))(*bufs)

    def template(
        self,
        schema: tuple[TemplateArg, ...],
        pointers: tuple[int, ...],
        *,
        scratch: tuple[int, int] = (0, 0),
        chain_bound: Optional[set[int]] = None,
    ) -> tuple:
        """Check a declared ABI. Never infer pointers by scanning for matching bits."""
        if len(schema) != len(self._bufs):
            raise ValueError("template argument count mismatch")
        values = []
        bound = set() if chain_bound is None else chain_bound
        for slot, raw in zip(schema, self._bufs):
            if not isinstance(slot, tuple):
                values.append(_template_field(slot, raw, pointers, scratch, bound))
                continue
            fields, pos, alignment = [], 0, 1
            for index, tag in enumerate(slot):
                if tag == "align8":
                    # Only an explicitly declared 4-byte ABI gap before an
                    # 8-aligned field, or tail padding on an 8-aligned struct.
                    nxt = slot[index + 1] if index + 1 < len(slot) else None
                    align = (
                        alignment
                        if nxt is None
                        else (8 if type(nxt) is int else _FIELD_WIDTH.get(nxt))
                    )
                    if pos % 8 != 4 or align != 8:
                        raise ValueError("invalid template struct alignment gap")
                    fields.append(bytes(4))
                    pos += 4
                    continue
                width = 8 if type(tag) is int else _FIELD_WIDTH.get(tag)
                if not width or pos % width or pos + width > len(raw):
                    raise ValueError("invalid template struct field or alignment")
                alignment = max(width, alignment)
                if (
                    pos % 8 == 0
                    and pos + 8 <= len(raw)
                    and type(tag) is not int
                    and tag != "scratch"
                ):
                    word = int.from_bytes(raw[pos : pos + 8], "little")
                    if word in pointers or scratch[0] <= word < scratch[1]:
                        raise ValueError("undeclared struct pointer")
                fields.append(
                    _template_field(
                        tag, raw[pos : pos + width], pointers, scratch, bound
                    )
                )
                pos += width
            if not fields or pos != len(raw):
                raise ValueError("template does not cover entire struct")
            values.append(tuple(fields))
        if chain_bound is None and len(bound) != len(pointers):
            raise ValueError("template does not bind all region tensors")
        return tuple(values)

    @classmethod
    def bind_template(
        cls, values: tuple, pointers: tuple[int, ...], *, scratch: int = 0
    ) -> OwnedArgs:
        """Create a separate pointer array for each site, sharing only immutable literals."""
        args = cls.__new__(cls)
        args._init_bytes(tuple(_bind_field(v, pointers, scratch) for v in values))
        return args

    @property
    def address(self) -> int:
        return ctypes.addressof(self._ptrs)

    @property
    def buffers(self) -> tuple[bytes, ...]:
        """Immutable host-side copies for callers with an operator-specific ABI."""
        return self._bufs

    def flat_arguments(self, slots: dict[int, int]) -> tuple:
        """Normalize direct tensor pointers, keeping the exact bytes of scalar arguments."""
        result = []
        for raw in self._bufs:
            if len(raw) > 8:
                raise ValueError("stage requires flat pointer/scalar arguments")
            slot = slots.get(int.from_bytes(raw, "little")) if len(raw) == 8 else None
            result.append(raw if slot is None else slot)
        return tuple(result)

    def bindings(
        self, slots: dict[int, int], *, scratch: tuple[int, int] = (0, 0)
    ) -> tuple:
        """Positions of directly embedded tensor pointers, including pointers inside by-value structs.

        This is a consistency check for trusted out launchers, not inference of a kernel's read/write set.
        """
        matches = []
        for i, raw in enumerate(self._bufs):
            for j in range(0, len(raw) - 7, 8):
                value = int.from_bytes(raw[j : j + 8], "little")
                if value in slots:
                    matches.append((i, j, slots[value]))
                elif scratch[0] <= value < scratch[1]:
                    matches.append((i, j, ("scratch", value - scratch[0])))
        return tuple(matches)

    def normalized(
        self, slots: dict[int, int], *, scratch: tuple[int, int] = (0, 0)
    ) -> tuple:
        """Keep scalar and opaque argument bytes, masking only known tensor addresses."""
        bindings = self.bindings(slots, scratch=scratch)
        raw = [bytearray(b) for b in self._bufs]
        for i, offset, _ in bindings:
            raw[i][offset : offset + 8] = bytes(8)
        return bindings, tuple(bytes(b) for b in raw)


def swap_incompatibilities(
    old_func: int,
    new_func: int,
    *,
    name: str = "",
    smem: int = 0,
    block: Optional[tuple[int, int, int]] = None,
) -> list[str]:
    """Why a node captured for ``old_func`` cannot be repointed at ``new_func``; empty when ABI and hardware
    limits match. Checked before any repointed launch (both ``probe.canary`` and ``CudaGraphUpdater._gate``)."""
    label = name or driver.func_name(new_func)
    reasons = []
    if driver.param_layout(old_func) != driver.param_layout(new_func):
        reasons.append(
            f"{label}: argument layout {driver.param_layout(old_func)} -> {driver.param_layout(new_func)}"
        )
    dims = ("WIDTH", "HEIGHT", "DEPTH")
    if [driver.func_attr(old_func, f"REQUIRED_CLUSTER_{d}") for d in dims] != [
        driver.func_attr(new_func, f"REQUIRED_CLUSTER_{d}") for d in dims
    ]:
        reasons.append(f"{label}: compile-time cluster shape differs")
    if smem > driver.func_attr(new_func, "MAX_DYNAMIC_SHARED_SIZE_BYTES"):
        reasons.append(f"{label}: nodes need {smem} B of dynamic shared memory")
    if block is not None and math.prod(block) > driver.func_attr(
        new_func, "MAX_THREADS_PER_BLOCK"
    ):
        reasons.append(f"{label}: block {block} exceeds its thread limit")
    return reasons


def node_params(
    k: driver.KernelNode,
    args: OwnedArgs,
    *,
    func: Optional[int] = None,
    launch: Optional[LaunchOverride] = None,
):
    """CUDA_KERNEL_NODE_PARAMS for ``k`` with its arguments from ``args``, another function, or another launch."""
    src = k.params
    p = driver.cu.CUDA_KERNEL_NODE_PARAMS()
    p.func = driver.cu.CUfunction(func if func is not None else int(src.func))
    resolved = launch.resolve(k.launch) if launch is not None else k.launch
    p.gridDimX, p.gridDimY, p.gridDimZ = resolved.grid
    p.blockDimX, p.blockDimY, p.blockDimZ = resolved.block
    p.sharedMemBytes = resolved.smem
    p.kernelParams = args.address
    p.extra = 0
    return p
