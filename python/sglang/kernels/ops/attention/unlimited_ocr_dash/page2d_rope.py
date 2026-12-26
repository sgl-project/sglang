"""Page2D NeoX RoPE application kernels (Triton, bf16 bit-exact with PyTorch)."""

from __future__ import annotations

import torch

from sglang.kernels.spec import PlatformInfo


def _rope2d_torch(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, head_dim: int
) -> torch.Tensor:
    t = x.shape[0]
    v = x.view(t, -1, head_dim)
    x1 = v[..., : head_dim // 2]
    x2 = v[..., head_dim // 2 :]
    rot = torch.cat((-x2, x1), dim=-1)
    # Same dtype as training: cos/sin are built in fp32 and cast down before the
    # multiply, so the rotation itself runs in the model dtype.
    out = v * cos[:, None, :] + rot * sin[:, None, :]
    return out.view_as(x)


_rope_kernel = None
_rope_kernel_pair = None


def _get_rope_kernel():
    """Lazily built so this module still imports with torch alone (CPU parity tool)."""
    global _rope_kernel
    if _rope_kernel is None:
        import triton
        import triton.language as tl

        # Triton resolves kernel source names through the defining module, not
        # the enclosing function; bind them so the lazy kernels compile.
        globals().setdefault("triton", triton)
        globals().setdefault("tl", tl)

        @triton.jit
        def _k(
            x_ptr,
            o_ptr,
            cos_ptr,
            sin_ptr,
            n_heads,
            sx,
            sc,
            HD: tl.constexpr,
            HALF: tl.constexpr,
        ):
            pid = tl.program_id(0)
            row = pid // n_heads
            head = pid % n_heads
            base = row * sx + head * HD
            d = tl.arange(0, HD)
            xp = x_ptr + base + d
            x = tl.load(xp)
            # rotate_half: rot = cat(-x2, x1)
            other = tl.where(d < HALF, d + HALF, d - HALF)
            xo = tl.load(x_ptr + base + other)
            rot = tl.where(d < HALF, -xo, xo)
            c = tl.load(cos_ptr + row * sc + d)
            s = tl.load(sin_ptr + row * sc + d)
            # Match PyTorch bf16 by rounding each multiply before the add.
            # Integer-domain RTNE prevents truncation and fp32 fusion.
            v = x.to(tl.float32) * c.to(tl.float32)
            u = v.to(tl.uint32, bitcast=True)
            u = u + 0x7FFF + ((u >> 16) & 1)
            t1 = (u & 0xFFFF0000).to(tl.float32, bitcast=True)
            v = rot.to(tl.float32) * s.to(tl.float32)
            u = v.to(tl.uint32, bitcast=True)
            u = u + 0x7FFF + ((u >> 16) & 1)
            t2 = (u & 0xFFFF0000).to(tl.float32, bitcast=True)
            v = t1 + t2
            u = v.to(tl.uint32, bitcast=True)
            u = u + 0x7FFF + ((u >> 16) & 1)
            # The low 16 bits are already zero, so this last cast is exact.
            o = (u & 0xFFFF0000).to(tl.float32, bitcast=True).to(x.dtype)
            tl.store(o_ptr + base + d, o)

        _rope_kernel = _k
    return _rope_kernel


def apply_page2d_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, head_dim: int
) -> torch.Tensor:
    """Apply NeoX RoPE to ``[T, H * head_dim]``.

    Eligible bf16 layouts use a bit-identical fused Triton kernel; other dtypes
    and layouts use the PyTorch path.
    """
    t = x.shape[0]
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and t > 0
        and x.is_contiguous()
        and cos.is_contiguous()
        and sin.is_contiguous()
        and cos.dtype == x.dtype
        and sin.dtype == x.dtype
        and cos.shape == (t, head_dim)
        and sin.shape == (t, head_dim)
        and head_dim >= 2
        and head_dim & (head_dim - 1) == 0
        and x.shape[1] % head_dim == 0
    ):
        return _rope2d_torch(x, cos, sin, head_dim)
    if PlatformInfo.detect().device_type == "npu":
        from sglang.kernels.ops.attention.unlimited_ocr_dash.npu_rope import (
            apply_page2d_rope as _npu_page2d_rope,
        )

        return _npu_page2d_rope(x, cos, sin, head_dim)
    n_heads = x.shape[1] // head_dim
    out = torch.empty_like(x)
    _get_rope_kernel()[(t * n_heads,)](
        x,
        out,
        cos,
        sin,
        n_heads,
        x.stride(0),
        cos.stride(0),
        HD=head_dim,
        HALF=head_dim // 2,
    )
    return out


def _get_rope_kernel_pair():
    """Two tensors, one launch; each row runs the single-tensor kernel's body."""
    global _rope_kernel_pair
    if _rope_kernel_pair is None:
        import triton
        import triton.language as tl

        # Triton resolves kernel source names through the defining module, not
        # the enclosing function; bind them so the lazy kernels compile.
        globals().setdefault("triton", triton)
        globals().setdefault("tl", tl)

        @triton.jit
        def _row(
            x_ptr,
            o_ptr,
            base,
            cos_ptr,
            sin_ptr,
            crow,
            HD: tl.constexpr,
            HALF: tl.constexpr,
        ):
            d = tl.arange(0, HD)
            x = tl.load(x_ptr + base + d)
            other = tl.where(d < HALF, d + HALF, d - HALF)
            xo = tl.load(x_ptr + base + other)
            rot = tl.where(d < HALF, -xo, xo)
            c = tl.load(cos_ptr + crow + d)
            s = tl.load(sin_ptr + crow + d)
            # Same integer-domain rounding schedule as _get_rope_kernel -- see the
            # comment there for why it must go through uint32 to stay bit-exact.
            v = x.to(tl.float32) * c.to(tl.float32)
            u = v.to(tl.uint32, bitcast=True)
            u = u + 0x7FFF + ((u >> 16) & 1)
            t1 = (u & 0xFFFF0000).to(tl.float32, bitcast=True)
            v = rot.to(tl.float32) * s.to(tl.float32)
            u = v.to(tl.uint32, bitcast=True)
            u = u + 0x7FFF + ((u >> 16) & 1)
            t2 = (u & 0xFFFF0000).to(tl.float32, bitcast=True)
            v = t1 + t2
            u = v.to(tl.uint32, bitcast=True)
            u = u + 0x7FFF + ((u >> 16) & 1)
            o = (u & 0xFFFF0000).to(tl.float32, bitcast=True).to(x.dtype)
            tl.store(o_ptr + base + d, o)

        globals().setdefault("_row", _row)

        @triton.jit
        def _k2(
            x_ptr,
            ox_ptr,
            y_ptr,
            oy_ptr,
            cos_ptr,
            sin_ptr,
            nx,
            ny,
            sx,
            sy,
            sc,
            HD: tl.constexpr,
            HALF: tl.constexpr,
        ):
            pid = tl.program_id(0)
            total = nx + ny
            row = pid // total
            h = pid % total
            crow = row * sc
            if h < nx:
                _row(x_ptr, ox_ptr, row * sx + h * HD, cos_ptr, sin_ptr, crow, HD, HALF)
            else:
                _row(
                    y_ptr,
                    oy_ptr,
                    row * sy + (h - nx) * HD,
                    cos_ptr,
                    sin_ptr,
                    crow,
                    HD,
                    HALF,
                )

        _rope_kernel_pair = _k2
    return _rope_kernel_pair


def _rope_pair_ok(x, y, cos, sin, head_dim, t) -> bool:
    return (
        x.is_cuda
        and y.is_cuda
        and x.dtype == torch.bfloat16
        and y.dtype == torch.bfloat16
        and t > 0
        and y.shape[0] == t
        and x.is_contiguous()
        and y.is_contiguous()
        and cos.is_contiguous()
        and sin.is_contiguous()
        and cos.dtype == x.dtype
        and sin.dtype == x.dtype
        and cos.shape == (t, head_dim)
        and sin.shape == (t, head_dim)
        and head_dim >= 2
        and head_dim & (head_dim - 1) == 0
        and x.shape[1] % head_dim == 0
        and y.shape[1] % head_dim == 0
    )


def apply_page2d_rope_pair(
    x: torch.Tensor,
    y: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply ``apply_page2d_rope`` to both tensors, fusing when eligible."""
    t = x.shape[0]
    if not _rope_pair_ok(x, y, cos, sin, head_dim, t):
        return (
            apply_page2d_rope(x, cos, sin, head_dim),
            apply_page2d_rope(y, cos, sin, head_dim),
        )
    if PlatformInfo.detect().device_type == "npu":
        from sglang.kernels.ops.attention.unlimited_ocr_dash.npu_rope import (
            apply_page2d_rope_pair as _npu_page2d_rope_pair,
        )

        return _npu_page2d_rope_pair(x, y, cos, sin, head_dim)
    nx = x.shape[1] // head_dim
    ny = y.shape[1] // head_dim
    ox = torch.empty_like(x)
    oy = torch.empty_like(y)
    _get_rope_kernel_pair()[(t * (nx + ny),)](
        x,
        ox,
        y,
        oy,
        cos,
        sin,
        nx,
        ny,
        x.stride(0),
        y.stride(0),
        cos.stride(0),
        HD=head_dim,
        HALF=head_dim // 2,
    )
    return ox, oy


_rope_kernel_quad = None


def _get_rope_kernel_quad():
    """Two independent pairs, one launch: the main and index branches share t.

    Decode launches are floor-bound (a ~17-program kernel still costs ~18 us),
    so the second branch is nearly free inside this kernel.
    """
    global _rope_kernel_quad
    if _rope_kernel_quad is None:
        import triton
        import triton.language as tl

        globals().setdefault("triton", triton)
        globals().setdefault("tl", tl)

        @triton.jit
        def _row(
            x_ptr,
            o_ptr,
            base,
            cos_ptr,
            sin_ptr,
            crow,
            HD: tl.constexpr,
            HALF: tl.constexpr,
        ):
            d = tl.arange(0, HD)
            x = tl.load(x_ptr + base + d)
            other = tl.where(d < HALF, d + HALF, d - HALF)
            xo = tl.load(x_ptr + base + other)
            rot = tl.where(d < HALF, -xo, xo)
            c = tl.load(cos_ptr + crow + d)
            s = tl.load(sin_ptr + crow + d)
            # Same integer-domain rounding schedule as the pair kernel.
            v = x.to(tl.float32) * c.to(tl.float32)
            u = v.to(tl.uint32, bitcast=True)
            u = u + 0x7FFF + ((u >> 16) & 1)
            t1 = (u & 0xFFFF0000).to(tl.float32, bitcast=True)
            v = rot.to(tl.float32) * s.to(tl.float32)
            u = v.to(tl.uint32, bitcast=True)
            u = u + 0x7FFF + ((u >> 16) & 1)
            t2 = (u & 0xFFFF0000).to(tl.float32, bitcast=True)
            v = t1 + t2
            u = v.to(tl.uint32, bitcast=True)
            u = u + 0x7FFF + ((u >> 16) & 1)
            o = (u & 0xFFFF0000).to(tl.float32, bitcast=True).to(x.dtype)
            tl.store(o_ptr + base + d, o)

        # Both helpers are the same body; Triton resolves `_row` by name from
        # this module, so whichever build ran first owns the binding.
        globals().setdefault("_row", _row)

        @triton.jit
        def _k4(
            x1_ptr,
            o1_ptr,
            y1_ptr,
            p1_ptr,
            x2_ptr,
            o2_ptr,
            y2_ptr,
            p2_ptr,
            cos1_ptr,
            sin1_ptr,
            cos2_ptr,
            sin2_ptr,
            nx1,
            ny1,
            nx2,
            ny2,
            sx1,
            sy1,
            sc1,
            sx2,
            sy2,
            sc2,
            HD1: tl.constexpr,
            HALF1: tl.constexpr,
            HD2: tl.constexpr,
            HALF2: tl.constexpr,
        ):
            pid = tl.program_id(0)
            total = nx1 + ny1 + nx2 + ny2
            row = pid // total
            h = pid % total
            if h < nx1:
                _row(
                    x1_ptr,
                    o1_ptr,
                    row * sx1 + h * HD1,
                    cos1_ptr,
                    sin1_ptr,
                    row * sc1,
                    HD1,
                    HALF1,
                )
            elif h < nx1 + ny1:
                _row(
                    y1_ptr,
                    p1_ptr,
                    row * sy1 + (h - nx1) * HD1,
                    cos1_ptr,
                    sin1_ptr,
                    row * sc1,
                    HD1,
                    HALF1,
                )
            elif h < nx1 + ny1 + nx2:
                _row(
                    x2_ptr,
                    o2_ptr,
                    row * sx2 + (h - nx1 - ny1) * HD2,
                    cos2_ptr,
                    sin2_ptr,
                    row * sc2,
                    HD2,
                    HALF2,
                )
            else:
                _row(
                    y2_ptr,
                    p2_ptr,
                    row * sy2 + (h - nx1 - ny1 - nx2) * HD2,
                    cos2_ptr,
                    sin2_ptr,
                    row * sc2,
                    HD2,
                    HALF2,
                )

        _rope_kernel_quad = _k4
    return _rope_kernel_quad


def apply_page2d_rope_quad(
    x1: torch.Tensor,
    y1: torch.Tensor,
    cos1: torch.Tensor,
    sin1: torch.Tensor,
    head_dim1: int,
    x2: torch.Tensor,
    y2: torch.Tensor,
    cos2: torch.Tensor,
    sin2: torch.Tensor,
    head_dim2: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rotate two independent pairs in one launch; falls back to two pair calls."""
    t = x1.shape[0]
    if not (
        _rope_pair_ok(x1, y1, cos1, sin1, head_dim1, t)
        and _rope_pair_ok(x2, y2, cos2, sin2, head_dim2, t)
    ):
        o1, p1 = apply_page2d_rope_pair(x1, y1, cos1, sin1, head_dim1)
        o2, p2 = apply_page2d_rope_pair(x2, y2, cos2, sin2, head_dim2)
        return o1, p1, o2, p2
    if PlatformInfo.detect().device_type == "npu":
        from sglang.kernels.ops.attention.unlimited_ocr_dash.npu_rope import (
            apply_page2d_rope_quad as _npu_page2d_rope_quad,
        )

        return _npu_page2d_rope_quad(
            x1,
            y1,
            cos1,
            sin1,
            head_dim1,
            x2,
            y2,
            cos2,
            sin2,
            head_dim2,
        )
    nx1 = x1.shape[1] // head_dim1
    ny1 = y1.shape[1] // head_dim1
    nx2 = x2.shape[1] // head_dim2
    ny2 = y2.shape[1] // head_dim2
    o1 = torch.empty_like(x1)
    p1 = torch.empty_like(y1)
    o2 = torch.empty_like(x2)
    p2 = torch.empty_like(y2)
    _get_rope_kernel_quad()[(t * (nx1 + ny1 + nx2 + ny2),)](
        x1,
        o1,
        y1,
        p1,
        x2,
        o2,
        y2,
        p2,
        cos1,
        sin1,
        cos2,
        sin2,
        nx1,
        ny1,
        nx2,
        ny2,
        x1.stride(0),
        y1.stride(0),
        cos1.stride(0),
        x2.stride(0),
        y2.stride(0),
        cos2.stride(0),
        HD1=head_dim1,
        HALF1=head_dim1 // 2,
        HD2=head_dim2,
        HALF2=head_dim2 // 2,
    )
    return o1, p1, o2, p2
