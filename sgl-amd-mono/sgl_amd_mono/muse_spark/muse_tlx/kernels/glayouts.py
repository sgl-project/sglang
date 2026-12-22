"""Gluon layout objects as pinned TLX register layouts.

TLX (``@triton.jit``) tensors get their layouts from the compiler, except where ``tlx.require_layout`` pins one. The
kernels pin the tensors whose lane / register / warp mapping matters (reduction order, memory accesses). ``G`` wraps
any Gluon layout object; ``pin(x, G(...))`` pins ``x`` to exactly the encoding attribute that layout object builds
(``BlockedEncodingAttr``, ``SliceEncodingAttr``, ...): a ``GluonOpBuilder`` on the kernel's own MLIR context makes the
attribute, and TLX's ``create_require_layout`` pins it.

TLX's public layout API cannot name a blocked or a slice-of-blocked layout (``tlx.layout`` is a CuTe shape/stride, and
linear encodings are rejected where an op needs a slice encoding, e.g. ``expand_dims``).

Rules: do not re-pin a pinned value to another layout (TLXFixup oscillates); release it first
(:func:`convert`).
"""

from __future__ import annotations

import triton
import triton.experimental.gluon.language as gl
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton._C.libtriton import gluon_ir, ir

from ._tlx import linear_layout

class _Builders:
    """Gluon op builders by MLIR context, and the linear bases of Gluon layouts. A class, not module globals: the JIT
    dependency scanner of the constexpr functions below rejects plain functions and deep-copies global values."""

    builders = {}
    bases = {}

    @classmethod
    def gluon(cls, ctx):
        key = id(ctx)
        if key not in cls.builders:
            cls.builders[key] = (ctx, gluon_ir.GluonOpBuilder(ctx))
        return cls.builders[key][1]

    @classmethod
    def host(cls):
        if "host" not in cls.builders:
            ctx = ir.context()
            ir.load_dialects(ctx)
            cls.builders["host"] = (ctx, gluon_ir.GluonOpBuilder(ctx))
        return cls.builders["host"][1]

    @classmethod
    def linear_bases(cls, layout, shape):
        key = (repr(layout), tuple(shape))
        if key not in cls.bases:
            b = cls.host()
            ll = b.to_linear_layout(layout._to_ir(b), list(shape))
            cls.bases[key] = (tuple(map(tuple, ll.reg_bases)), tuple(map(tuple, ll.lane_bases)),
                              tuple(map(tuple, ll.warp_bases)))
        return cls.bases[key]


def linear_bases(layout, shape):
    """``(reg, lane, warp)`` bases of Gluon ``layout`` over ``shape`` (host code; JIT code uses ``G.bases``)."""
    return _Builders.linear_bases(layout, tuple(int(getattr(s, "value", s)) for s in shape))


class G(tlx.layout):
    """A Gluon distributed layout as a TLX constexpr."""

    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __init__(self, g):
        tlx.layout_encoding.__init__(self)
        self.g = g

    def attr(self, ctx):
        return self.g._to_ir(_Builders.gluon(ctx))

    def to_ir(self, builder, shape=None, element_type=None):
        """The Gluon attribute, for ``tlx.require_layout`` (uTLX's op builder is a ``GluonOpBuilder``)."""
        del shape, element_type
        if isinstance(builder, gluon_ir.GluonOpBuilder):
            return self.g._to_ir(builder)
        return self.attr(builder.get_context())

    # Methods, not module functions: the JIT dependency scanner does not follow a parameter's attributes.
    def bases(self, shape):
        return linear_bases(self.g, shape)

    def linear(self, shape):
        reg, lane, warp = self.bases(shape)
        return linear_layout(reg, lane, warp, [int(getattr(s, "value", s)) for s in shape])

    def __repr__(self):
        return f"G({self.g!r})"

    def __eq__(self, other):
        return type(other) is G and self.g == other.g

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash(("G", repr(self.g)))


@tl.core.builtin
def pin(x, L, _semantic=None):
    """``x`` pinned to layout ``L``: a Gluon layout object (``G``) or a TLX layout (``tlx.require_layout``)."""
    L = tl.core._unwrap_if_constexpr(L)
    x = _semantic.to_tensor(x)
    if not hasattr(_semantic.builder, "create_require_layout"):
        # uTLX: no require-layout builder op; tlx.require_layout takes the same encoding, without the pin.
        return tlx.require_layout(x, L, _semantic=_semantic)
    if isinstance(L, G):
        attr = L.attr(x.handle.get_context())
    elif isinstance(L, tlx.layout):
        attr = L.to_ir(_semantic.builder, x.shape, x.dtype)
    else:
        attr = L.to_ir(_semantic.builder)
    handle = _semantic.builder.create_require_layout(x.handle, attr, pin=True, late_address_compute=False)
    return tl.tensor(handle, x.type)


@tl.core.builtin
def local_load(src, L, _semantic=None):
    """Load a TLX shared-memory buffer into Gluon layout object ``L`` (a ``G``)."""
    L = tl.core._unwrap_if_constexpr(L)
    if not hasattr(_semantic.builder, "create_require_layout"):
        # uTLX: its local_load(layout=) is a load and a conversion to ``L``.
        return tlx.local_load(src, layout=L, _semantic=_semantic)
    enc = L.attr(src.handle.get_context())
    out = _semantic.builder.create_local_load(src.handle, None, layoutEncoding=enc, syncedViaAsyncWait=False,
                                              rematerializeCoordinates=False, rematerializeCoordinatesGroup=None)
    return tl.tensor(out, tl.block_type(src.type.element_ty, src.type.shape))


@triton.jit
def convert(x, L: tl.constexpr):
    """``x`` converted to layout ``L``; ``x`` may already be pinned (it is released first)."""
    return pin(tlx.release_layout(x), L)


@triton.constexpr_function
def blocked(spt, tpw, wpc, order):
    return G(gl.BlockedLayout(list(spt), list(tpw), list(wpc), list(order)))


@triton.constexpr_function
def sliced(dim, parent):
    return G(gl.SliceLayout(dim, parent.g))


@triton.constexpr_function
def elems(L, shape):
    """Registers per thread of a tensor of ``shape`` in ``L`` (the ``pack`` of an elementwise asm over it)."""
    lin = L if isinstance(L, linear_layout) else L.linear(shape)
    return 1 << len(lin.reg_bases)


@triton.constexpr_function
def as_linear(L, shape):
    """``L`` over ``shape`` as a :class:`_tlx.linear_layout` (``L`` itself when it is one)."""
    return L if isinstance(L, linear_layout) else L.linear(shape)
