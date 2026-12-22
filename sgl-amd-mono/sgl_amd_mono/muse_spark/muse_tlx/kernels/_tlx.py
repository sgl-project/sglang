"""TLX helpers shared by the kernels: layouts given by explicit bases (:class:`linear_layout`, :func:`glayout`),
the one-element-per-thread lane layout, a CTA barrier, operand-less asm and one-buffer LDS allocations.
"""

from __future__ import annotations

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.language.core import _aggregate as aggregate  # noqa: F401  (re-exported)


class linear_layout(tlx.layout_encoding):
    """A distributed linear layout given by explicit register / lane / warp bases. ``tlx.layout`` only takes a CuTe shape/stride, which cannot express a basis that
    maps a register or lane to the same coordinate as another (a broadcast) in every rank; the builder's
    ``make_linear_encoding_attr`` can."""

    def __init__(self, reg_bases, lane_bases, warp_bases, shape):
        super().__init__()
        self.reg_bases = [list(map(int, b)) for b in reg_bases]
        self.lane_bases = [list(map(int, b)) for b in lane_bases]
        self.warp_bases = [list(map(int, b)) for b in warp_bases]
        self.shape = list(map(int, shape))

    def to_ir(self, builder, shape=None, element_type=None):
        del shape, element_type
        return builder.make_linear_encoding_attr(self.reg_bases, self.lane_bases, self.warp_bases, self.shape)

    def __repr__(self):
        return f"linear_layout(reg={self.reg_bases}, lane={self.lane_bases}, warp={self.warp_bases}, shape={self.shape})"

    def __eq__(self, other):
        return isinstance(other, linear_layout) and vars(self) == vars(other)

    def __hash__(self):
        return hash(repr(self))


class _GluonBuilder:
    """A host-side Gluon op builder (no module, no kernel): only its layout conversion is used. A class, so that the
    JIT's dependency scan of :func:`glayout` accepts the reference."""
    _state = []

    @classmethod
    def get(cls):
        if not cls._state:
            from triton._C.libtriton import gluon_ir, ir
            ctx = ir.context()
            ir.load_dialects(ctx)
            cls._state.extend((ctx, gluon_ir.GluonOpBuilder(ctx)))
            import atexit
            atexit.register(cls._state.clear)  # release the bindings before interpreter shutdown
        return cls._state[1]


# Register-layout constructors that run on the host under either TLX. fbtriton's ``tlx.amd_mfma_layout``,
# ``dot_operand_layout`` and ``slice_layout`` are layout classes; uTLX's are builtins (not callable from a
# ``constexpr_function``) over the encoding classes in ``tlx.layout_ops``, whose slice also takes a linear parent.
@triton.constexpr_function
def mfma(version, instr_shape, transposed, warps_per_cta):
    """``tlx.amd_mfma_layout(version, instr_shape, transposed, warps_per_cta)``."""
    args = (int(version), [int(d) for d in instr_shape], bool(transposed), [int(w) for w in warps_per_cta])
    if isinstance(tlx.amd_mfma_layout, type):
        return tlx.amd_mfma_layout(*args)
    return tlx.layout_ops.amd_mfma_layout_encoding(*args)


@triton.constexpr_function
def dot_operand(op_idx, parent, k_width):
    """``tlx.dot_operand_layout(op_idx, parent, k_width)``."""
    if isinstance(tlx.dot_operand_layout, type):
        return tlx.dot_operand_layout(int(op_idx), parent, int(k_width))
    return tlx.layout_ops.dot_operand_layout_encoding(int(op_idx), parent, int(k_width))


@triton.constexpr_function
def slice_of(parent, dim):
    """``tlx.slice_layout(parent, dim)`` of any distributed parent (MFMA, dot operand, linear, Gluon)."""
    if isinstance(tlx.slice_layout, type):
        return tlx.slice_layout(parent, int(dim))
    return tlx.layout_ops.slice_layout_encoding(parent, int(dim))


@triton.constexpr_function
def glayout(layout, shape):
    """The distributed Gluon layout ``layout`` (a ``triton.experimental.gluon.language`` layout object: blocked,
    slice, ...) of a tensor of ``shape``, as a TLX :class:`linear_layout` with the same bases.

    The bases come from the compiler's own ``toLinearLayout`` (``GluonOpBuilder.to_linear_layout``, the binding behind
    ``gl.to_linear_layout``), run on the host, so they are exact by construction (TLX has no blocked
    layout and no ``to_linear_layout``). A linear layout is bound to its shape: pin each shape with its own
    ``glayout``."""
    b = getattr(_GluonBuilder, "get")()  # by name: the JIT dependency scan rejects a plain method reference
    ll = b.to_linear_layout(layout._to_ir(b), [int(d) for d in shape])
    return linear_layout(ll.reg_bases, ll.lane_bases, ll.warp_bases, [int(d) for d in shape])


@triton.constexpr_function
def regs_per_thread(layout):
    """Registers a thread holds of a tensor in ``layout`` (a :class:`linear_layout`, or a ``tlx.slice_layout`` of
    one): ``2 ** (register bases)``; a slice drops the bases that vanish with its dimension, as the compiler's slice
    of a linear layout does. ``tl.inline_asm_elementwise(pack=P)`` emits ``registers / P`` asm instances, so an asm
    meant to cover a thread's whole share in one instance (one poll round trip) packs this many."""
    if isinstance(layout, linear_layout):
        return 2**len(layout.reg_bases)
    parent, dim = layout.parent, layout.dim
    assert isinstance(parent, linear_layout), f"regs_per_thread: {layout!r} is not a linear layout or a slice of one"
    kept = [b for b in parent.reg_bases if any(x != 0 for i, x in enumerate(b) if i != dim)]
    return 2**len(kept)


@triton.constexpr_function
def lane_layout(num_warps):
    """One-element-per-thread 1-D layout: thread ``i`` holds element ``i`` (``BlockedLayout([1], [64],
    [num_warps], [0])``)."""
    return tlx.layout(shape=((64 * num_warps, ), ()), stride=((1, ), ()))


@triton.constexpr_function
def next_pow2(n):
    """``triton.next_power_of_2`` as this package's own constexpr function. SGLang replaces
    ``triton.next_power_of_2`` with a plain function at import (``sglang/_platform_stubs.py``), and Triton's cache
    key refuses a plain function referenced from a jit function ("Unsupported function referenced")."""
    n = int(n)
    return 1 << (n - 1).bit_length() if n > 0 else 0


@triton.jit
def lanes():
    """``arange(0, 64 * num_warps)`` in :func:`lane_layout`."""
    return tlx.require_layout(tl.arange(0, 64 * tlx.num_warps()), lane_layout(tlx.num_warps()))


@triton.jit
def barrier():
    """A CTA barrier."""
    tl.debug_barrier()


@triton.jit
def asm_void(ASM: tl.constexpr):
    """A side-effecting asm statement with no operands: TLX's inline asm needs an output, so the statement writes a
    dummy SGPR."""
    tl.inline_asm_elementwise(ASM + "\ns_mov_b32 $0, 0", "=s", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def shared(shape: tl.constexpr, dtype: tl.constexpr, layout: tl.constexpr):
    """One LDS buffer of ``shape`` and ``dtype`` in shared layout ``layout``."""
    return tlx.local_view(tlx.local_alloc(shape, dtype, 1, layout=layout), 0)


@triton.constexpr_function
def swizzled_linear(vec, per_phase, max_phase, order, shape):
    """The shared layout ``SwizzledSharedLayout(vec, per_phase, max_phase, order)`` of a ``shape`` buffer, as a
    ``tlx.shared_linear_layout_encoding`` with the same offset bases. uTLX's ``local_alloc(layout=)`` keeps only
    padded and shared-linear encodings as given and lets its layout pass choose any other."""
    import triton.experimental.gluon.language as gl
    b = getattr(_GluonBuilder, "get")()
    ll = b.to_linear_layout(gl.SwizzledSharedLayout(int(vec), int(per_phase), int(max_phase),
                                                    [int(o) for o in order])._to_ir(b), [int(d) for d in shape])
    return tlx.shared_linear_layout_encoding(ll.offset_bases, ll.block_bases, alignment=16)


def _utlx_host():
    """:func:`utlx` for host code (builtins)."""
    return hasattr(tlx, "layout_ops")


def _asm_in_layout(asm, constraints, args, dtype, is_pure, pack, _semantic):
    """uTLX: ``tt.elementwise_inline_asm`` with every operand and result in the layout of the first operand that
    carries one, or None when no operand does. uTLX's wrapper releases the operands' layouts instead, and the layout
    pass then gives a packed asm operands a layout with fewer registers a thread than ``pack``: the lowering pads the
    asm with undefined operands (a poll's pointers). Kept in the operands' layout, the asm packs the registers the
    layout gives a thread, as on fbtriton. Each operand reaches the asm through a reshape marked ``efficient_layout``,
    which the layout pass keeps as an anchor, so the asm cannot inherit the layout of whatever computed its operands
    (a pinned put would otherwise store from the owners of another layout's copies, and its consumer waits forever);
    the asm is emitted impure (``is_pure`` is ignored), so the pass cannot rematerialize it in another layout
    either: a cross-lane asm (the top-8, the slot table) depends on which lane holds which element."""
    from utlx_plugin.compiler.semantic import _has_layout, _promote_value
    from utlx_plugin.layout_ops import _carrier, _require
    args = [_promote_value(a) for a in args]
    carrier = next((a for a in args if _has_layout(a)), None)
    if carrier is None:
        return None
    shape = [int(d) for d in carrier.shape]
    b = _semantic.builder

    def anchored(h):
        # A reshape to [*shape, 1] marked ``efficient_layout``: the layout pass keeps its result layout (an anchor)
        # and propagates it to the asm, rather than giving the asm the layout of whatever computed its operands.
        r = b.create_reshape(h, shape + [1], False)
        r.set_attr("efficient_layout", b.get_unit_attr())
        return r

    ops = []
    for a in args:
        a = _semantic.to_tensor(a)
        if not a.type.is_block():
            a = _semantic.splat(a, shape)
        ops.append(anchored(_require(_semantic, a, carrier).handle))
    dtype = tl.core._unwrap_if_constexpr(dtype)
    multi = isinstance(dtype, (tuple, list, tl.tuple))
    dts = [tl.core._unwrap_if_constexpr(d) for d in (dtype if multi else (dtype, ))]
    tys = [anchored(_require(_semantic, _semantic.full(shape, 0, d), carrier).handle).get_type() for d in dts]
    call = b.create_inline_asm(tl.core._unwrap_if_constexpr(asm), tl.core._unwrap_if_constexpr(constraints), ops, tys,
                               False, tl.core._unwrap_if_constexpr(pack))
    outs = [_require(_semantic, _carrier(b.create_reshape(call.get_result(i), shape, False), d), carrier)
            for i, d in enumerate(dts)]
    return tl.tuple(outs) if multi else outs[0]


@tl.core.builtin
def local_load_in(src, layout, _semantic=None):
    """``tlx.local_load(src, layout=layout)``. On uTLX that is a load in a layout the layout pass picks and a
    conversion to ``layout``, which for a dot operand goes through LDS (a store, a barrier and a load more); here
    the ``ttg.local_load`` is built with ``layout``'s result type, as fbtriton lowers it."""
    if not _utlx_host():
        return tlx.local_load(src, layout=layout, _semantic=_semantic)
    from utlx_plugin.layout_ops import _carrier, _require
    layout = tl.core._unwrap_if_constexpr(layout)
    shape = [int(d) for d in src.type.shape]
    dt = src.type.element_ty
    ty = _require(_semantic, _semantic.full(shape, 0, dt), layout).handle.get_type()
    return _require(_semantic, _carrier(_semantic.builder.create_local_load(ty, src.handle), dt), layout)


@tl.core.builtin
def widen_in(x, layout, dtype, _semantic=None):
    """``x.to(dtype)`` for ``x`` in ``layout`` (an FP8 cache's keys / values, a dot operand). uTLX's layout pass does
    not keep a dot operand's layout through a cast that widens the element: it casts in a blocked layout and converts
    the result to the operand layout through LDS. Here the cast is built with ``layout`` on both sides, as fbtriton
    keeps it."""
    dtype = tl.core._unwrap_if_constexpr(dtype)
    if not _utlx_host():
        return x.to(dtype, _semantic=_semantic)
    from utlx_plugin.layout_ops import _carrier, _require
    layout = tl.core._unwrap_if_constexpr(layout)
    shape = [int(d) for d in x.shape]
    x = _require(_semantic, x, layout)
    ty = _require(_semantic, _semantic.full(shape, 0, dtype), layout).handle.get_type()
    return _require(_semantic, _carrier(_semantic.builder.create_fp_to_fp(x.handle, ty, None), dtype), layout)


@tl.core.builtin
def asm_multi(asm, constraints, args, dtype, is_pure, pack, _semantic=None):
    """``tl.inline_asm_elementwise`` with several outputs.

    Under fbtriton it is the plain call. uTLX's wrapper of ``inline_asm_elementwise`` releases the operands' layouts
    (and takes a several-output result for a ``tuple`` where it is a ``tl.tuple``); here the asm keeps its operands'
    layout instead (:func:`_asm_in_layout`)."""
    asm_fn = tl.core.inline_asm_elementwise
    if not _utlx_host():
        return asm_fn(asm, constraints, args, dtype, is_pure, pack, _semantic=_semantic)
    out = _asm_in_layout(asm, constraints, args, dtype, is_pure, pack, _semantic)
    if out is None:
        out = asm_fn(asm, constraints, args, dtype, is_pure, pack, _semantic=_semantic)
    return out


@tl.core.builtin
def asm_in_layout(asm, constraints, args, dtype, is_pure, pack, _semantic=None):
    """``tl.inline_asm_elementwise`` of one output whose asm depends on its operands' layout (a packed or a
    cross-lane asm): on uTLX, :func:`_asm_in_layout`."""
    asm_fn = tl.core.inline_asm_elementwise
    if _utlx_host():
        out = _asm_in_layout(asm, constraints, args, dtype, is_pure, pack, _semantic)
        if out is not None:
            return out
    return asm_fn(asm, constraints, args, dtype, is_pure, pack, _semantic=_semantic)


@tl.core.builtin
def local_reshape(src, shape, _semantic=None):
    """``tlx.local_reshape``: a ``ttg.memdesc_reshape`` view of an LDS buffer (no data movement). uTLX has no
    ``local_reshape``; its builder's ``create_memdesc_reshape`` infers the reshaped encoding as the fork's does."""
    if hasattr(tlx, "local_reshape"):
        return tlx.local_reshape(src, shape, _semantic=_semantic)
    shape = [int(tl.core._unwrap_if_constexpr(d)) for d in shape]
    handle = _semantic.builder.create_memdesc_reshape(src.handle, shape)
    layout = tlx.swizzled_shared_layout_encoding.make_default(len(shape))
    return tlx.buffered_tensor(handle, src.type.scalar, shape, src.type.num, src.type.storage, layout)


# --- One layout for an elementwise op's operands on uTLX --------------------------------------------------------------
# fbtriton's layout fixup gives every operand of an elementwise op the layout of the op's pinned operand. uTLX's
# semantic only does so for a plain operand of the carrier's shape (a binary op, a select's arms and condition): a
# scalar select arm is splatted without the layout, tl.fma's operands are left as they are, and two operands pinned in
# different layouts (or one that matches only after a broadcast) stay apart, which the verifier rejects. The helpers
# below put the operands in one layout on uTLX: the first pinned operand's, as fbtriton's fixup would convert them.
# Under fbtriton they are the plain call and emit nothing more.


def _encoding(v):
    """The encoding part of a tensor's IR type (``#...``), without the shape and element type; None if it has none."""
    t = str(v.handle.get_type())
    i = t.find(", ")
    return t[i + 2:-1] if t.startswith("tensor<") and i >= 0 else None


def _same_layout(vals, _semantic):
    """uTLX: each block tensor of ``vals`` of the shape of the first that carries a layout, in that one's layout (the
    others, scalars and Python numbers, as they are)."""
    from utlx_plugin.compiler.semantic import _has_layout, _promote_value
    from utlx_plugin.layout_ops import _require
    vals = [_promote_value(v) for v in vals]
    carrier = next((v for v in vals if _has_layout(v)), None)
    if carrier is None:
        return vals
    shape = list(carrier.type.shape)
    out = []
    for v in vals:
        if (isinstance(getattr(v, "type", None), tl.block_type) and v is not carrier and list(v.type.shape) == shape
                and (not _has_layout(v) or _encoding(v) != _encoding(carrier))):
            v = _require(_semantic, v, carrier)
        out.append(v)
    return out


@tl.core.builtin
def where_in_layout(condition, x, y, _semantic=None):
    """``tl.where(condition, x, y)``. On uTLX the condition and both arms are first broadcast to one shape and put in
    the layout of the first of ``x``, ``y``, ``condition`` that carries one; a scalar arm (a Python number or a 0-d
    tensor, such as a ``tl.sum``) is splatted in that layout."""
    if not _utlx_host():
        return tl.where(condition, x, y, _semantic=_semantic)
    from utlx_plugin.compiler.semantic import _has_layout, _promote_value
    from utlx_plugin.layout_ops import _require
    uw = tl.core._unwrap_if_constexpr
    condition = _semantic.to_tensor(uw(condition))
    condition, x, y = (_promote_value(uw(v)) for v in (condition, x, y))
    blocks = [v for v in (condition, x, y) if isinstance(v, tl.tensor) and v.type.is_block()]
    if len(blocks) > 1 and any(_has_layout(v) for v in blocks):
        shape = [int(d) for d in blocks[0].type.shape]
        for v in blocks[1:]:
            shape = [a if b == 1 else b for a, b in zip(shape, [int(d) for d in v.type.shape])]

        def bcast(v):
            if isinstance(v, tl.tensor) and v.type.is_block() and [int(d) for d in v.type.shape] != shape:
                return _promote_value(_semantic.broadcast_impl_shape(v, shape))
            return v

        condition, x, y = bcast(condition), bcast(x), bcast(y)
        tensors = [v if isinstance(v, tl.tensor) else None for v in (x, y, condition)]
        unified = iter(_same_layout([v for v in tensors if v is not None], _semantic))
        x, y, condition = [next(unified) if t is not None else v for t, v in zip(tensors, (x, y, condition))]
    carrier = next((v for v in (x, y, condition) if _has_layout(v)), None)
    if carrier is not None:
        shape = list(carrier.type.shape)
        if not isinstance(x, tl.tensor) and not isinstance(y, tl.tensor):
            # Both arms Python numbers: typed as the select would type them.
            x, y = _semantic.binary_op_type_checking_impl(_semantic.to_tensor(x), _semantic.to_tensor(y))

        def splat(v):
            if isinstance(v, tl.tensor) and not v.type.is_block():
                return _require(_semantic, _semantic.splat(v, shape), carrier)
            return v

        x, y = splat(x), splat(y)
    return tl.where(condition, x, y, _semantic=_semantic)


@tl.core.builtin
def fma_in_layout(x, y, z, _semantic=None):
    """``tl.fma(x, y, z)``. On uTLX its operands are first typed and broadcast as ``tl.fma`` does, then put in the
    layout of the first that carries one."""
    if _utlx_host():
        uw = tl.core._unwrap_if_constexpr
        x, y, z = _semantic.ternary_op_type_checking_impl(uw(x), uw(y), uw(z))
        x, y, z = _same_layout([x, y, z], _semantic)
    return tl.fma(x, y, z, _semantic=_semantic)


@tl.core.builtin
def in_layout_of(x, ref, _semantic=None):
    """``x`` as an elementwise operand next to ``ref``. On uTLX a block tensor ``x`` is broadcast against ``ref`` and
    put in ``ref``'s layout if ``ref`` carries one and ``x`` is in another. Under fbtriton (and for a scalar ``x``) it
    is ``x``: no op."""
    if not _utlx_host():
        return x
    from utlx_plugin.compiler.semantic import _has_layout, _promote_value
    from utlx_plugin.layout_ops import _require
    x, ref = _promote_value(tl.core._unwrap_if_constexpr(x)), _promote_value(ref)
    if not (isinstance(x, tl.tensor) and x.type.is_block() and _has_layout(ref)):
        return x
    shape = [a if b == 1 else b for a, b in zip([int(d) for d in x.type.shape], [int(d) for d in ref.type.shape])]
    if [int(d) for d in x.type.shape] != shape:
        x = _promote_value(_semantic.broadcast_impl_shape(x, shape))
    if not _has_layout(x) or _encoding(x) != _encoding(ref):
        x = _require(_semantic, x, ref)
    return x


@triton.constexpr_function
def utlx():
    """Whether ``tlx`` is uTLX (upstream Triton's TLX plugin, which has the ``layout_ops`` module) rather than
    fbtriton's."""
    return hasattr(tlx, "layout_ops")
