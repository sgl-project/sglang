# Adapted from TokenSpeed (LightSeek Foundation, MIT License):
#   package tokenspeed-kernel-amd 0.1.4.post20261130, file
#   tokenspeed_kernel_amd/_extern.py
#   (built from lightseekorg commit 60509dc6a9b4945090c5b6097d72e03140a5866c).
# Changes: imports upstream triton.language instead of the tokenspeed_triton vendor build,
#   and names the extern libraries and their symbols gfx950_* instead of tokenspeed_*.
#
# MIT License
#
# Copyright (c) 2026 LightSeek Foundation <contact@lightseek.org>
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""AMD intrinsics Gluon does not expose, from external LLVM IR libraries.

Each category is one library, ``_intrinsics/_<category>.ll``: ``arith``
holds floating-point arithmetic controls, ``isched`` instruction scheduling
hints, ``sync`` memory synchronization, ``wave`` wave-level operations and
``shared`` explicitly masked shared-memory (LDS) accesses.
Kernels calling any function here launch
with :func:`extern_compile_options`. For a plain scheduling barrier use
``gl.amd.hint.sched_barrier()``.
"""

from pathlib import Path

import triton.language as tl

_INTRINSICS_DIRECTORY = Path(__file__).with_name("_intrinsics")

# Library name -> LLVM IR file of one category.
_LIBRARIES = {
    f"gfx950_{category}": str(_INTRINSICS_DIRECTORY / f"_{category}.ll")
    for category in ("arith", "isched", "sync", "wave", "shared")
}


def extern_compile_options() -> dict:
    """Return launch options for kernels using this module's intrinsics.

    Every library is listed: Triton links only those a kernel calls into and
    keys compiled kernels on the contents of all of them. Merge
    ``extern_libs`` with any other device libraries required by the caller.
    """
    return {"extern_libs": dict(_LIBRARIES)}


def _call(category, function, args, arg_types, ret_type, is_pure, _semantic):
    # Triton links a library into a kernel only when the kernel calls a
    # symbol containing the library name, hence the symbol prefix.
    library = f"gfx950_{category}"
    return tl.core.extern_elementwise(
        library,
        _LIBRARIES[library],
        args,
        {arg_types: (f"__{library}_{function}", ret_type)},
        is_pure=is_pure,
        _semantic=_semantic,
    )


# Floating-point arithmetic (_arith.ll).


@tl.core.extern
def arithmetic_fence(value, _semantic):
    """Return the FP32 ``value`` as one LLVM must treat as new
    (``llvm.arithmetic.fence``; no instruction): arithmetic on the result is
    neither merged with the same arithmetic on ``value`` nor reassociated
    across this point. Launch with :func:`extern_compile_options`.
    """
    return _call(
        "arith",
        "fence_f32",
        [value],
        (tl.float32,),
        tl.float32,
        is_pure=True,
        _semantic=_semantic,
    )


@tl.core.extern
def hw_rcp(value, _semantic):
    """``v_rcp_f32`` of FP32 ``value`` (``llvm.amdgcn.rcp``): the approximate
    reciprocal. Launch with :func:`extern_compile_options`."""
    return _call(
        "arith",
        "rcp_f32",
        [value],
        (tl.float32,),
        tl.float32,
        is_pure=True,
        _semantic=_semantic,
    )


# Instruction scheduling (_isched.ll).

# Instruction classes of ``llvm.amdgcn.sched.group.barrier`` masks.
_SCHED_GROUP_CLASSES = {
    "alu": 0x1,
    "valu": 0x2,
    "salu": 0x4,
    "mfma": 0x8,
    "vmem": 0x10,
    "vmem_read": 0x20,
    "vmem_write": 0x40,
    "ds": 0x80,
    "ds_read": 0x100,
    "ds_write": 0x200,
    "trans": 0x400,
}


def _sched_group_mask(mask) -> int:
    # A class name or a tuple of them; the classes are OR-ed together.
    mask = tl.core._unwrap_if_constexpr(mask)
    if isinstance(mask, tl.core.tuple):
        mask = mask.values
    if isinstance(mask, str):
        mask = (mask,)
    bits = 0
    for name in mask:
        name = tl.core._unwrap_if_constexpr(name)
        if name not in _SCHED_GROUP_CLASSES:
            raise ValueError(
                f"unknown sched_group class {name!r}; "
                f"expected one of {sorted(_SCHED_GROUP_CLASSES)}"
            )
        bits |= _SCHED_GROUP_CLASSES[name]
    return bits


@tl.core.extern
def sched_group(mask, size, _semantic):
    """Emit ``llvm.amdgcn.sched.group.barrier(mask, size, 0)``.

    ``mask`` names the instruction class, or a tuple of classes the group
    accepts: ``"alu"``, ``"valu"``, ``"salu"``, ``"mfma"``, ``"vmem"``,
    ``"vmem_read"``, ``"vmem_write"``, ``"ds"``, ``"ds_read"``, ``"ds_write"``
    and ``"trans"``. ``size`` is how many instructions of it the group takes.
    A sequence of these after a region's instructions pins their interleave.
    Direct-to-LDS ``buffer_load ... lds`` matches ``"vmem"`` but not
    ``"vmem_read"``. Only the (mask, size) pairs defined in
    ``_intrinsics/_isched.ll`` exist. Launch with
    :func:`extern_compile_options`.
    """
    mask = _sched_group_mask(mask)
    size = tl.core._unwrap_if_constexpr(size)
    return _call(
        "isched",
        f"group_barrier_{mask}_{size}",
        [],
        (),
        tl.int32,
        is_pure=False,
        _semantic=_semantic,
    )


# Memory synchronization (_sync.ll).


@tl.core.extern
def stop_on_fault(_semantic):
    """Stop the launch with a memory fault: a volatile store to the null page.

    For a wait that missed its deadline, so every rank stops instead of
    hanging. Unlike a trap, the code after it stays reachable in the IR.
    Launch with :func:`extern_compile_options`.
    """
    return _call(
        "sync", "stop_on_fault", [], (), tl.int32, is_pure=False, _semantic=_semantic
    )


@tl.core.extern
def realtime_clock(_semantic):
    """Read the constant 100 MHz device clock (``s_memrealtime``), as int64.

    The read keeps its order with this wave's memory accesses. Launch with
    :func:`extern_compile_options`.
    """
    return _call(
        "sync", "realtime_clock", [], (), tl.int64, is_pure=False, _semantic=_semantic
    )


@tl.core.extern
def sleep_one(_semantic):
    """Pause this wave for one hardware sleep unit (``s_sleep 1``), between
    the polls of a wait. Launch with :func:`extern_compile_options`.
    """
    return _call(
        "sync", "sleep_one", [], (), tl.int32, is_pure=False, _semantic=_semantic
    )


def _wait(function, _semantic):
    return _call("sync", function, [], (), tl.int32, is_pure=False, _semantic=_semantic)


@tl.core.extern
def wait_vmem(_semantic):
    """Wait for this wave's vector memory loads, stores and atomics
    (``s_waitcnt vmcnt(0)``). gfx9 targets such as gfx950 count them all in
    one counter. Launch with :func:`extern_compile_options`.

    Only this wave's operations are waited for: follow it with
    ``gl.barrier()`` when every wave's stores must land before one thread
    publishes. It doesn't write back any cache.
    """
    return _wait("wait_vmem", _semantic)


@tl.core.extern
def release_wait_vmem(_semantic):
    """:func:`wait_vmem` that also keeps this wave's earlier stores above the
    wait (a workgroup-scope release fence first, which adds no instruction
    on gfx950). Use it before publishing those stores with a flag. Launch
    with :func:`extern_compile_options`.
    """
    return _wait("release_wait_vmem", _semantic)


@tl.core.extern
def wait_stores(_semantic):
    """Wait for this wave's vector stores and non-returning atomics
    (``s_wait_storecnt 0x0``) on gfx12 targets such as gfx1250. Launch with
    :func:`extern_compile_options`.
    """
    return _wait("wait_stores", _semantic)


# Wave-level operations (_wave.ll).


@tl.core.extern
def wave_uniform_i32(value, _semantic):
    """Return lane 0's int32 ``value``, marking it wave-uniform (in an SGPR).

    Emits ``llvm.amdgcn.readfirstlane``. Unlike an inline-asm
    ``v_readfirstlane_b32``, the backend sees the instruction and inserts the
    wait states needed after a VALU write of its source; the inline-asm form
    can read a stale VGPR on gfx950. Launch with
    :func:`extern_compile_options`.
    """
    return _call(
        "wave",
        "readfirstlane_i32",
        [value],
        (tl.int32,),
        tl.int32,
        is_pure=True,
        _semantic=_semantic,
    )


@tl.core.extern
def wave_ballot_i64(predicate, _semantic):
    """Return an int64 mask of active lanes with nonzero int32 ``predicate``.

    Bit l represents lane l. Launch with :func:`extern_compile_options`.
    """
    return _call(
        "wave",
        "ballot_i64",
        [predicate],
        (tl.int32,),
        tl.int64,
        is_pure=False,
        _semantic=_semantic,
    )


@tl.core.extern
def wave_popcount_i64(mask, _semantic):
    """Return the int32 number of set bits in int64 ``mask``.

    Uses ``llvm.ctpop``. Launch with :func:`extern_compile_options`.
    """
    return _call(
        "wave",
        "popcount_i64",
        [mask],
        (tl.int64,),
        tl.int32,
        is_pure=True,
        _semantic=_semantic,
    )


@tl.core.extern
def wave_mbcnt(mask, _semantic):
    """Return the int32 count of set bits in int64 ``mask`` below this lane.

    Counts across a wave of 64 lanes. Launch with :func:`extern_compile_options`.
    """
    return _call(
        "wave",
        "mbcnt",
        [mask],
        (tl.int64,),
        tl.int32,
        is_pure=True,
        _semantic=_semantic,
    )


@tl.core.extern
def wave_inclusive_sum_i32(value, _semantic):
    """Return the inclusive sum of int32 ``value`` over this lane and the
    lanes below it in the wave (DPP row shifts and row broadcasts). Every
    lane of the wave must be active. Only gfx9 wave64 targets such as gfx950:
    gfx10 and later have no DPP row broadcasts. Launch with
    :func:`extern_compile_options`.
    """
    return _call(
        "wave",
        "inclusive_sum_i32",
        [value],
        (tl.int32,),
        tl.int32,
        is_pure=True,
        _semantic=_semantic,
    )


@tl.core.extern
def wave_all_equal(a, b, _semantic):
    """1 where ``a == b`` (FP32, ordered) holds in every active lane of the
    wave, else 0, as an int32 tensor whose value is the same across the
    wave (in an SGPR, so a branch on it is a scalar branch). One compare
    into a lane mask (``llvm.amdgcn.ballot``) tested against the active
    lanes. Launch with :func:`extern_compile_options`.
    """
    return _call(
        "wave",
        "all_equal_f32",
        [a, b],
        (tl.float32, tl.float32),
        tl.int32,
        is_pure=False,
        _semantic=_semantic,
    )


# Masked shared-memory (LDS) accesses (_shared.ll). ``address`` is the byte
# address of a shared-memory allocation in the LDS address space and
# ``index`` an element index into it. Only lanes whose ``live`` is nonzero
# access memory. None of these adds a workgroup barrier: the caller orders
# them against other waves.


@tl.core.extern
def shared_load_i32_masked(address, index, live, _semantic):
    """Load a 32-bit LDS element in live lanes; other lanes get 0. Launch
    with :func:`extern_compile_options`.
    """
    return _call(
        "shared",
        "load_i32_masked",
        [address, index, live],
        (tl.int32, tl.int32, tl.int32),
        tl.int32,
        is_pure=False,
        _semantic=_semantic,
    )


@tl.core.extern
def shared_store_i32_masked(address, index, value, live, _semantic):
    """Store a 32-bit LDS element in live lanes. Launch with
    :func:`extern_compile_options`.
    """
    return _call(
        "shared",
        "store_i32_masked",
        [address, index, value, live],
        (tl.int32, tl.int32, tl.int32, tl.int32),
        tl.int32,
        is_pure=False,
        _semantic=_semantic,
    )


@tl.core.extern
def shared_load_i64_masked(address, index, live, _semantic):
    """Load a 64-bit LDS element in live lanes; other lanes get 0. Launch
    with :func:`extern_compile_options`.
    """
    return _call(
        "shared",
        "load_i64_masked",
        [address, index, live],
        (tl.int32, tl.int32, tl.int32),
        tl.int64,
        is_pure=False,
        _semantic=_semantic,
    )


@tl.core.extern
def shared_store_i64_masked(address, index, value, live, _semantic):
    """Store a 64-bit LDS element in live lanes. Launch with
    :func:`extern_compile_options`.
    """
    return _call(
        "shared",
        "store_i64_masked",
        [address, index, value, live],
        (tl.int32, tl.int32, tl.int64, tl.int32),
        tl.int32,
        is_pure=False,
        _semantic=_semantic,
    )
