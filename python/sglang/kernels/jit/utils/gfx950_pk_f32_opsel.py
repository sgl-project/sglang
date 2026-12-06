"""Bit-exact rewrite of the packed-FP32 op_sel encodings that gfx950 does not support.

Workaround for llvm/llvm-project#232016; drop once every ROCm image ships a Triton
with that fix (Triton >= 3.10, or a 3.9.x / 3.8.x backport).

Triton 3.7, 3.8 and 3.9.0 can emit v_pk_fma_f32 with op_sel set on src1 or src2, and
v_pk_add_f32 / v_pk_mul_f32 with op_sel:[0,1] on two VGPR sources. On gfx950 such a
kernel reads wrong data in lanes 32-63 when waves of another kernel share the CU.
The rewrite runs between Triton's amdgcn and hsaco stages. It swaps the two
multiplicands (and their op_sel, op_sel_hi, neg_lo, neg_hi bits), which moves OP_SEL_0
to src0, where gfx950 supports it; the instruction stays packed and the result is
bit-exact because multiplication commutes. When OP_SEL_0 sits on the FMA addend, or on
both multiplicands, the op is split into two scalar VOP3 ops instead: a packed op computes
lo = op(src_i[op_sel[i]]) and hi = op(src_i[op_sel_hi[i]]). Every other instruction is
left unchanged.
"""

import logging
import re
from typing import Dict, List, Optional, Set, Tuple

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Joins Triton's compile cache key, so rewritten and stock binaries never mix.
_CACHE_KEY = "sglang-gfx950-pk-f32-opsel-v1"
_PACKED_LINE = re.compile(r"^(\s+)(v_pk_(?:fma|mul|add)_f32)\s+(.*?)\s*(;.*)?$")
_REG_PAIR = re.compile(r"^([vs])\[(\d+):(\d+)\]$")
_MODIFIER = re.compile(r"\s(op_sel_hi|op_sel|neg_lo|neg_hi):\[([0-9,]+)\]")
_SCALAR_OP = {
    "v_pk_fma_f32": "v_fma_f32",
    "v_pk_mul_f32": "v_mul_f32_e64",
    "v_pk_add_f32": "v_add_f32_e64",
}

_kernel_names: Set[str] = set()
_installed = False


def _is_invalid(op: str, op_sel: List[int], srcs: List[str]) -> bool:
    if op == "v_pk_fma_f32":
        return op_sel[1] == 1 or op_sel[2] == 1
    both_vgpr = srcs[0].startswith("v") and srcs[1].startswith("v")
    return op_sel[0] == 0 and op_sel[1] == 1 and both_vgpr


def _parse(line: str) -> Optional[tuple]:
    m = _PACKED_LINE.match(line)
    if m is None:
        return None
    indent, op, body = m.group(1), m.group(2), m.group(3)
    nsrc = 3 if op == "v_pk_fma_f32" else 2
    mods = dict(_MODIFIER.findall(" " + body))
    operands = [t.strip() for t in _MODIFIER.sub("", " " + body).split(",")]
    if len(operands) != nsrc + 1 or not all(operands):
        return None

    def bits(name: str, default: int) -> List[int]:
        if name not in mods:
            return [default] * nsrc
        return [int(x) for x in mods[name].split(",")]

    # (indent, op, dst, srcs, op_sel, op_sel_hi, neg_lo, neg_hi)
    return (
        indent,
        op,
        operands[0],
        operands[1:],
        bits("op_sel", 0),
        bits("op_sel_hi", 1),
        bits("neg_lo", 0),
        bits("neg_hi", 0),
    )


def count_invalid(asm: str) -> int:
    """Number of gfx950-invalid packed-FP32 instructions in an AMDGCN listing."""
    n = 0
    for line in asm.split("\n"):
        parsed = _parse(line) if "v_pk_" in line else None
        if parsed is not None and _is_invalid(parsed[1], parsed[4], parsed[3]):
            n += 1
    return n


def _split(parsed: tuple) -> Optional[List[str]]:
    indent, op, dst, srcs, op_sel, op_sel_hi, neg_lo, neg_hi = parsed
    d = _REG_PAIR.match(dst)
    s = [_REG_PAIR.match(x) for x in srcs]
    if d is None or d.group(1) != "v" or not all(s):
        return None
    d_lo, d_hi = f"v{d.group(2)}", f"v{d.group(3)}"

    def half(m, sel: int, neg: int) -> str:
        return ("-" if neg else "") + f"{m.group(1)}{int(m.group(2)) + sel}"

    lo = [half(s[i], op_sel[i], neg_lo[i]) for i in range(len(srcs))]
    hi = [half(s[i], op_sel_hi[i], neg_hi[i]) for i in range(len(srcs))]
    hi_reads_lo = any(x.lstrip("-") == d_lo for x in hi)
    lo_reads_hi = any(x.lstrip("-") == d_hi for x in lo)
    if hi_reads_lo and lo_reads_hi:
        return None
    # Write the half the other one reads last.
    order = [(d_hi, hi), (d_lo, lo)] if hi_reads_lo else [(d_lo, lo), (d_hi, hi)]
    return [f"{indent}{_SCALAR_OP[op]} {dd}, {', '.join(ss)}" for dd, ss in order]


def _commute(parsed: tuple) -> Optional[str]:
    indent, op, dst, srcs, op_sel, op_sel_hi, neg_lo, neg_hi = parsed
    # Only the multiplicands commute; OP_SEL_0 on the addend or on both multiplicands stays invalid.
    if op == "v_pk_fma_f32" and (op_sel[0] or op_sel[2]):
        return None

    def swap(xs: list) -> list:
        return [xs[1], xs[0]] + xs[2:]

    srcs, op_sel, op_sel_hi = swap(srcs), swap(op_sel), swap(op_sel_hi)
    neg_lo, neg_hi = swap(neg_lo), swap(neg_hi)
    if _is_invalid(op, op_sel, srcs):
        return None
    mods = [f"op_sel:[{','.join(map(str, op_sel))}]"]
    if any(x != 1 for x in op_sel_hi):
        mods.append(f"op_sel_hi:[{','.join(map(str, op_sel_hi))}]")
    if any(neg_lo):
        mods.append(f"neg_lo:[{','.join(map(str, neg_lo))}]")
    if any(neg_hi):
        mods.append(f"neg_hi:[{','.join(map(str, neg_hi))}]")
    return f"{indent}{op} {dst}, {', '.join(srcs)} {' '.join(mods)}"


def rewrite_line(line: str) -> Tuple[List[str], Optional[str]]:
    """Returns the replacement lines and the action: None (valid, unchanged),
    "split", "commuted", or "left" (invalid but not rewritable)."""
    parsed = _parse(line) if "v_pk_" in line else None
    if parsed is None or not _is_invalid(parsed[1], parsed[4], parsed[3]):
        return [line], None
    commuted = _commute(parsed)
    if commuted is not None:
        return [commuted], "commuted"
    split = _split(parsed)
    if split is not None:
        return split, "split"
    return [line], "left"


def rewrite_asm(asm: str) -> Tuple[str, Dict[str, int]]:
    out: List[str] = []
    counts = {"split": 0, "commuted": 0, "left": 0}
    for line in asm.split("\n"):
        new_lines, action = rewrite_line(line)
        if action is not None:
            counts[action] += 1
        out.extend(new_lines)
    return "\n".join(out), counts


def _rewrite_stage(make_amdgcn):
    def amdgcn(src, metadata):
        asm = make_amdgcn(src, metadata)
        name = metadata["name"]
        if name not in _kernel_names:
            return asm
        asm, counts = rewrite_asm(asm)
        logger.debug("gfx950 packed-FP32 op_sel rewrite in %s: %s", name, counts)
        if counts["left"]:
            logger.warning(
                "%d gfx950-invalid packed-FP32 instructions left in %s; "
                "use a Triton with llvm/llvm-project#232016.",
                counts["left"],
                name,
            )
        return asm

    return amdgcn


def _make_hook(prev):
    from triton.backends.amd.compiler import HIPBackend

    def hook(backend=None, stages=None, options=None, language=None, capability=None):
        if stages is None:  # cache-key query
            if prev is None:
                return _CACHE_KEY, _CACHE_KEY
            key, digest = prev()
            return key + _CACHE_KEY, digest + _CACHE_KEY
        if prev is not None:
            prev(backend, stages, options, language, capability)
        if isinstance(backend, HIPBackend) and options.arch == "gfx950":
            stages["amdgcn"] = _rewrite_stage(stages["amdgcn"])

    return hook


def enable(kernel_name: str) -> None:
    """Rewrite the invalid instructions of `kernel_name` whenever it is compiled for gfx950."""
    global _installed
    if not envs.SGLANG_ENABLE_GFX950_PK_F32_OPSEL_REWRITE.get():
        return
    _kernel_names.add(kernel_name)
    if _installed:
        return
    import triton

    runtime = triton.knobs.runtime
    runtime.add_stages_inspection_hook = _make_hook(runtime.add_stages_inspection_hook)
    _installed = True
