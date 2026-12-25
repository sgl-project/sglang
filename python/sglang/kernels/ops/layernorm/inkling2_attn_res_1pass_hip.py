"""Single-read ROCm block attention residual (inkling2_norm_hip.attn_res, up to 3 queries).

inkling2_norm_hip's kernels read every source row twice (the logits pass, then the
weighted sum). Here one program per token row loads each source once and keeps it
in registers for both passes: the kernel is generated per source count, with each
source a named value, so the compiler cannot re-issue the loads. The row splits
into a power-of-two main part and a tail (4096 + 512 at hidden 4608). With three
queries and many sources (or few rows), one program per (query, row) on a
(queries, rows) grid keeps the registers per program at the one-query level; the
programs of one row run back to back, so its sources come from L2 after the first.
Math and output layout follow inkling2_norm_hip._attn_res_kernel (FP32, one
final rounding); the reduction order differs, so results are not bitwise.
Coverage: 1-3 queries and 1-9 sources (inkling2_norm_hip.attn_res dispatches the rest
elsewhere); any hidden size. One-query calls of 3-9 sources and up to 64 rows at hidden
4608 on gfx950 run inkling2_attn_res_decode_hip's HIP kernel instead."""

import functools
import linecache

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.layernorm import inkling2_attn_res_decode_hip

_ROW_TEMPLATE = """
@triton.jit
def {NAME}(
    {SRC_ARGS}, addend, queries, out, norm_w0, norm_w1, norm_w2, norm_pw0, norm_pw1,
    norm_pw2, normed, norm_eps, tokens,
    H: tl.constexpr, MAIN: tl.constexpr, TAIL: tl.constexpr, Q: tl.constexpr,
    HAS_ADDEND: tl.constexpr, NORMALIZE: tl.constexpr, NORM: tl.constexpr,
    HAS_W: tl.constexpr, HAS_PW: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cm = tl.arange(0, MAIN)
    ct = MAIN + tl.arange(0, TAIL)
    mt = ct < H
    base = row * H
{LOADS}{QUERIES}{LOGITS}{SOFTMAX}{OUTPUTS}"""

_QSPLIT_TEMPLATE = """
@triton.jit
def {NAME}(
    {SRC_ARGS}, addend, queries, norm_w, norm_pw, normed, norm_eps, tokens,
    H: tl.constexpr, MAIN: tl.constexpr, TAIL: tl.constexpr,
    HAS_ADDEND: tl.constexpr, NORMALIZE: tl.constexpr, HAS_W: tl.constexpr,
    HAS_PW: tl.constexpr,
):
    qi = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    cm = tl.arange(0, MAIN)
    ct = MAIN + tl.arange(0, TAIL)
    mt = ct < H
    base = row * H
{LOADS}    q0m = tl.load(queries + qi * H + cm)
    q0t = tl.load(queries + qi * H + ct, mt, other=0)
{LOGITS}{SOFTMAX}{ACC}    out_main = (qi * tokens + row) * H + cm
    out_tail = (qi * tokens + row) * H + ct
{NORM}    tl.store(normed + out_main, ym.to(normed.dtype.element_ty))
    tl.store(normed + out_tail, yt.to(normed.dtype.element_ty), mt)
"""


def _loads(n_sources):
    code = ""
    for n in range(n_sources):
        code += (
            f"    a{n}m = tl.load(src{n} + base + cm).to(tl.float32)\n"
            f"    a{n}t = tl.load(src{n} + base + ct, mt, other=0).to(tl.float32)\n"
        )
    last = n_sources - 1
    code += (
        "    if HAS_ADDEND:\n"
        f"        a{last}m += tl.load(addend + base + cm).to(tl.float32)\n"
        f"        a{last}t += tl.load(addend + base + ct, mt, other=0).to(tl.float32)\n"
    )
    return code


def _logits(n_sources, queries, indent="    "):
    code = ""
    for n in range(n_sources):
        code += (
            f"{indent}inv{n} = tl.math.rsqrt((tl.sum(a{n}m * a{n}m, 0)"
            f" + tl.sum(a{n}t * a{n}t, 0)) / H + 1e-6)\n"
        )
        for q in queries:
            code += (
                f"{indent}l{q}_{n} = (tl.sum(q{q}m * a{n}m, 0)"
                f" + tl.sum(q{q}t * a{n}t, 0)) * inv{n}\n"
            )
    return code


def _softmax(n_sources, q, indent="    "):
    mx = f"l{q}_0"
    for n in range(1, n_sources):
        mx = f"tl.maximum({mx}, l{q}_{n})"
    code = f"{indent}m{q} = {mx}\n"
    code += "".join(
        f"{indent}e{q}_{n} = tl.exp(l{q}_{n} - m{q})\n" for n in range(n_sources)
    )
    code += (
        f"{indent}s{q} = " + " + ".join(f"e{q}_{n}" for n in range(n_sources)) + "\n"
    )
    for n in range(n_sources):
        # normalized values: the source's RMS inverse folds into its weight
        code += (
            f"{indent}p{q}_{n} = e{q}_{n} / s{q}\n"
            f"{indent}if NORMALIZE:\n{indent}    p{q}_{n} = p{q}_{n} * inv{n}\n"
        )
    return code


def _acc(n_sources, q, indent="    "):
    return (
        f"{indent}accm = "
        + " + ".join(f"p{q}_{n} * a{n}m" for n in range(n_sources))
        + "\n"
        f"{indent}acct = "
        + " + ".join(f"p{q}_{n} * a{n}t" for n in range(n_sources))
        + "\n"
    )


def _norm(pw_m, pw_t, w_m, w_t, indent="    "):
    return (
        f"{indent}um = accm\n{indent}ut = acct\n"
        f"{indent}if HAS_PW:\n"
        f"{indent}    um = um * tl.load({pw_m}).to(tl.float32)\n"
        f"{indent}    ut = ut * tl.load({pw_t}, mt, other=0).to(tl.float32)\n"
        f"{indent}r = tl.math.rsqrt((tl.sum(um * um, 0) + tl.sum(ut * ut, 0)) / H + norm_eps)\n"
        f"{indent}ym = um * r\n{indent}yt = ut * r\n"
        f"{indent}if HAS_W:\n"
        f"{indent}    ym = ym * tl.load({w_m}).to(tl.float32)\n"
        f"{indent}    yt = yt * tl.load({w_t}, mt, other=0).to(tl.float32)\n"
    )


def _row_source(n_sources):
    queries, softmax, outputs = "", "", ""
    for q in range(3):
        guard = "" if q == 0 else f"    if Q > {q}:\n"
        ind = "    " if q == 0 else "        "
        queries += guard + (
            f"{ind}q{q}m = tl.load(queries + {q} * H + cm)\n"
            f"{ind}q{q}t = tl.load(queries + {q} * H + ct, mt, other=0)\n"
        )
    # logits per query (Q is constexpr: the guarded branches resolve at compile time)
    logits = _logits(n_sources, [0])
    for q in (1, 2):
        logits += f"    if Q > {q}:\n" + "".join(
            f"        l{q}_{n} = (tl.sum(q{q}m * a{n}m, 0) + tl.sum(q{q}t * a{n}t, 0)) * inv{n}\n"
            for n in range(n_sources)
        )
    for q in range(3):
        guard = "" if q == 0 else f"    if Q > {q}:\n"
        ind = "    " if q == 0 else "        "
        softmax += guard + _softmax(n_sources, q, ind)
        body = (
            _acc(n_sources, q, ind)
            + f"{ind}out_main = ({q} * tokens + row) * H + cm\n{ind}out_tail = ({q} * tokens + row) * H + ct\n"
            + f"{ind}if NORM:\n"
            + _norm(
                f"norm_pw{q} + cm",
                f"norm_pw{q} + ct",
                f"norm_w{q} + cm",
                f"norm_w{q} + ct",
                ind + "    ",
            )
            + f"{ind}    tl.store(normed + out_main, ym.to(normed.dtype.element_ty))\n"
            + f"{ind}    tl.store(normed + out_tail, yt.to(normed.dtype.element_ty), mt)\n"
            + f"{ind}else:\n{ind}    tl.store(out + out_main, accm)\n{ind}    tl.store(out + out_tail, acct, mt)\n"
        )
        outputs += guard + body
    return _ROW_TEMPLATE.format(
        NAME=f"_attn_res_1pass_n{n_sources}",
        SRC_ARGS=", ".join(f"src{n}" for n in range(n_sources)),
        LOADS=_loads(n_sources),
        QUERIES=queries,
        LOGITS=logits,
        SOFTMAX=softmax,
        OUTPUTS=outputs,
    )


def _qsplit_source(n_sources):
    return _QSPLIT_TEMPLATE.format(
        NAME=f"_attn_res_1pass_qsplit_n{n_sources}",
        SRC_ARGS=", ".join(f"src{n}" for n in range(n_sources)),
        LOADS=_loads(n_sources), LOGITS=_logits(n_sources, [0]),
        SOFTMAX=_softmax(n_sources, 0), ACC=_acc(n_sources, 0),
        NORM=_norm("norm_pw + qi * H + cm", "norm_pw + qi * H + ct",
                   "norm_w + qi * H + cm", "norm_w + qi * H + ct"),
    )  # fmt: skip


def _compile(source, name):
    filename = f"<{name}>"
    # Triton reads the kernel's source text back through linecache
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = {"triton": triton, "tl": tl}
    exec(compile(source, filename, "exec"), namespace)
    return namespace[name]


@functools.cache
def _row_kernel(n_sources):
    return _compile(_row_source(n_sources), f"_attn_res_1pass_n{n_sources}")


@functools.cache
def _qsplit_kernel(n_sources):
    return _compile(_qsplit_source(n_sources), f"_attn_res_1pass_qsplit_n{n_sources}")


def _parts(hidden):
    main = 1 << (hidden.bit_length() - 1)
    tail = triton.next_power_of_2(hidden - main) if hidden > main else 1
    return main, tail


def _stacked_norms(tensors):
    """The (Q, H) stack of per-query norm weights. Free when they are consecutive rows
    of one tensor (Inkling2's prepare_loop stacks the q / k / v norms that way): a view,
    which a reload into the rows updates and a captured graph keeps pointing at;
    otherwise torch.stack per call."""
    first = tensors[0]
    n = first.numel()
    rows = all(
        t.dim() == 1
        and t.is_contiguous()
        and t.dtype == first.dtype
        and t.untyped_storage().data_ptr() == first.untyped_storage().data_ptr()
        and t.storage_offset() == first.storage_offset() + i * n
        for i, t in enumerate(tensors)
    )
    if rows:
        return first.as_strided((len(tensors), n), (n, 1))
    return torch.stack(tensors)


def _takes_qsplit(tokens, n_sources, n_queries):
    """Swept on MI350X over a forward's calls: three-query calls with many sources, or
    few rows, run better as one program per (query, row)."""
    return n_queries == 3 and (n_sources >= 8 or (tokens <= 64 and n_sources >= 4))


def attn_res_1pass(
    *, sources, addend, queries, scratch, norm_w, norm_pw, normed, eps, normalize_values
):
    """The one-CTA attention residual of inkling2_norm_hip.attn_res (same arguments
    after its preparation): fills scratch (Q, T, H) FP32, or normed (Q, T, H) when
    norm parameters are given (norm_w / norm_pw: tuples of Q tensors or None)."""
    # gfx950, one query, 3-9 sources, hidden 4608, up to 64 rows: the HIP kernel reduces
    # a row's 2N sums together; the Triton kernels run 4N + 2 serial tl.sum calls
    if inkling2_attn_res_decode_hip.takes(
        sources=sources,
        addend=addend,
        queries=queries,
        scratch=scratch,
        norm_w=norm_w,
        norm_pw=norm_pw,
        normed=normed,
    ):
        inkling2_attn_res_decode_hip.attn_res_decode(
            sources=sources, addend=addend, queries=queries, scratch=scratch,
            norm_w=norm_w, norm_pw=norm_pw, normed=normed, eps=eps,
            normalize_values=normalize_values,
        )  # fmt: skip
        return
    n_sources = len(sources)
    tokens, hidden = sources[0].shape
    n_queries = queries.shape[0]
    main, tail = _parts(hidden)
    if normed is not None and _takes_qsplit(tokens, n_sources, n_queries):
        _qsplit_kernel(n_sources)[(n_queries, tokens)](
            *sources,
            addend if addend is not None else queries,
            queries,
            _stacked_norms(norm_w) if norm_w is not None else queries,
            _stacked_norms(norm_pw) if norm_pw is not None else queries,
            normed, eps, tokens,
            H=hidden, MAIN=main, TAIL=tail, HAS_ADDEND=addend is not None,
            NORMALIZE=normalize_values, HAS_W=norm_w is not None,
            HAS_PW=norm_pw is not None, num_warps=4,
        )  # fmt: skip
        return
    weights = list(norm_w) if norm_w is not None else []
    pre_weights = list(norm_pw) if norm_pw is not None else []
    w3 = (weights + [queries] * 3)[:3]
    pw3 = (pre_weights + [queries] * 3)[:3]
    _row_kernel(n_sources)[(tokens,)](
        *sources,
        addend if addend is not None else queries,
        queries, scratch if scratch is not None else normed, *w3, *pw3,
        normed if normed is not None else scratch, eps, tokens,
        H=hidden, MAIN=main, TAIL=tail, Q=n_queries, HAS_ADDEND=addend is not None,
        NORMALIZE=normalize_values, NORM=normed is not None,
        HAS_W=norm_w is not None, HAS_PW=norm_pw is not None, num_warps=4,
    )  # fmt: skip
