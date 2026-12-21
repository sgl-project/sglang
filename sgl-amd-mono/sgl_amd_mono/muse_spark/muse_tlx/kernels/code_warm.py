"""Warm a launch's own code into every XCD's L2 at its start.

A code task reads its share of the launch's ``.text`` once, as data, so the instruction fetches of the stages that
follow hit the L2. The kernel finds its code from its program counter (``s_getpc_b64`` next to a marker literal);
the host finds the marker in the compiled ``.text`` (:func:`text_range`) and passes its offset and the ``.text`` size
as runtime arguments.
"""

from __future__ import annotations

import struct

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from .glayouts import blocked, pin

XCDS = tl.constexpr(8)
MARKER = 0x5EC0DE01
_GETPC = tl.constexpr("s_getpc_b64 $0\ns_mov_b32 $1, 0x5ec0de01")


@triton.jit
def code_pointer(offset):
    """The start of this kernel's ``.text`` as an ``int32`` pointer, from ``offset`` (:func:`text_range`). Call it
    from one place in a kernel."""
    pc, _ = tl.inline_asm_elementwise(_GETPC, "=s,=s", [], dtype=(tl.int64, tl.int32), is_pure=False, pack=1)
    return (pc - offset).to(tl.pointer_type(tl.int32), bitcast=True)


@triton.jit
def code_warm_stage(task, TASKS: tl.constexpr, sink, offset, quads):
    """Code task ``task`` of ``TASKS`` (a multiple of 8): read its XCD's share of the ``4 * quads`` int32 words of
    this kernel's ``.text``. ``sink``: an int64 buffer the loads' values would go to (never stored: ``quads`` is
    never negative; the store keeps the loads)."""
    tl.static_assert(TASKS % XCDS == 0)
    code = code_pointer(offset)
    NW: tl.constexpr = tlx.num_warps()
    L: tl.constexpr = blocked([4], [64], [NW], [0])
    BLOCK: tl.constexpr = NW * 64 * 4
    i = pin(tl.arange(0, BLOCK), L)
    PARTS: tl.constexpr = TASKS // XCDS
    words = quads * 4
    share = (words + PARTS * BLOCK - 1) // (PARTS * BLOCK) * BLOCK
    first = (task // XCDS) * share
    acc = pin(tl.zeros([BLOCK], tl.int32), L)
    for k in range(0, share, BLOCK):
        o = first + k + i
        acc = pin(acc ^ pin(tl.load(code + o, mask=o < words, other=0), L), L)
    tl.store(sink + i, acc.to(tl.int64), mask=(i < 16) & (quads < 0))


_TEXT_RANGES: dict[int, tuple[tuple[int, int], object]] = {}


def text_range(kernel) -> tuple[int, int]:
    """``(offset, quads)`` of compiled kernel ``kernel``: the offset in its ``.text`` of the program counter that
    :func:`code_warm_stage` reads, and the ``.text`` size in 16-byte quads."""
    got = _TEXT_RANGES.get(id(kernel))
    if got is not None:
        return got[0]
    elf = kernel.asm["hsaco"]
    (shoff, ) = struct.unpack_from("<Q", elf, 0x28)
    entsize, count, names_index = struct.unpack_from("<HHH", elf, 0x3A)
    sections = [struct.unpack_from("<IIQQQQIIQQ", elf, shoff + k * entsize) for k in range(count)]
    names = sections[names_index][4]

    def name(at: int) -> str:
        return elf[names + at:elf.index(b"\0", names + at)].decode()

    text = next(s for s in sections if name(s[0]) == ".text")
    body = elf[text[4]:text[4] + text[5]]
    marker = struct.pack("<I", MARKER)
    if body.count(marker) != 1:
        raise RuntimeError(f"code warm: the marker occurs {body.count(marker)} times")
    got = (body.index(marker) - 4, text[5] // 16)
    _TEXT_RANGES[id(kernel)] = (got, kernel)
    return got
