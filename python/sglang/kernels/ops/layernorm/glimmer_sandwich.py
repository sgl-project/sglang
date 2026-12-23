from functools import lru_cache

import cutlass
import torch
from cutlass import BFloat16, Float32, Int64, cute
from flashinfer.norm.utils import predicate_k, row_reduce_sum_multirow


@cute.jit
def _get(t: cute.Tensor, block, lane, mask: cute.Tensor, copier):
    src = lane.partition_S(cute.local_tile(t, (1, 7168), (block, 0)))
    buf = cute.make_fragment_like(src)
    buf.fill(BFloat16(0.0))
    cute.copy(copier, src, buf, pred=mask)
    return buf.load().to(Float32)


@cute.jit
def _save(
    t: cute.Tensor, block, lane, mask: cute.Tensor, copier, value: cute.TensorSSA
):
    dst = lane.partition_D(cute.local_tile(t, (1, 7168), (block, 0)))
    buf = cute.make_fragment_like(dst)
    buf.store(value)
    cute.copy(copier, buf, dst, pred=mask)


@cute.kernel
def _sandwich(
    x: cute.Tensor,
    r: cute.Tensor,
    w: cute.Tensor,
    u: cute.Tensor,
    c: cute.Tensor,
    y: cute.Tensor,
    eps0: Float32,
    eps1: Float32,
):
    t, _, _ = cute.arch.thread_idx()
    b, _, _ = cute.arch.block_idx()
    smem = cutlass.utils.SmemAllocator()
    p0 = smem.allocate_tensor(Float32, cute.make_layout((1, 4)), byte_alignment=4)
    p1 = smem.allocate_tensor(Float32, cute.make_layout((1, 4)), byte_alignment=4)
    layout = cute.make_layout(((128, 1), (8, 7)), stride=((8, 1), (1, 1024)))
    cp = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128
    )
    lane = cute.make_tiled_copy(cp, layout, (1, 7168)).get_slice(t)
    coord = lane.partition_S(
        cute.local_tile(cute.make_identity_tensor(x.shape), (1, 7168), (b, 0))
    )
    mask = predicate_k(coord, limit=6656)
    post = _get(w, 0, lane, mask, cp)
    pre = _get(u, 0, lane, mask, cp)
    cute.arch.griddepcontrol_wait()
    a = _get(x, b, lane, mask, cp)
    residual = _get(r, b, lane, mask, cp)
    ss0 = row_reduce_sum_multirow(a * a, 128, p0, None, 1)
    factor = cute.math.rsqrt(ss0 / Float32(6656) + eps0, fastmath=True)
    branch = (a * factor * post).to(BFloat16)
    combined = (residual + branch.to(Float32)).to(BFloat16)
    _save(c, b, lane, mask, cp, combined)
    v = combined.to(Float32)
    ss1 = row_reduce_sum_multirow(v * v, 128, p1, None, 1)
    scale = cute.math.rsqrt(ss1 / Float32(6656) + eps1, fastmath=True)
    _save(y, b, lane, mask, cp, (v * scale * pre).to(BFloat16))
    cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _invoke(
    x: cute.Tensor,
    r: cute.Tensor,
    w: cute.Tensor,
    u: cute.Tensor,
    c: cute.Tensor,
    y: cute.Tensor,
    m: Int64,
    eps0: Float32,
    eps1: Float32,
    stream,
):
    _sandwich(x, r, w, u, c, y, eps0, eps1).launch(
        grid=[m, 1, 1], block=[128, 1, 1], use_pdl=True, stream=stream
    )


@lru_cache(None)
def _compile():
    def fake(m):
        return cute.runtime.make_fake_compact_tensor(
            BFloat16, (m, 6656), stride_order=(1, 0), assumed_align=16
        )

    x = fake(cute.sym_int(64))
    w = fake(1)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        _invoke,
        x,
        x,
        w,
        w,
        x,
        x,
        Int64(1),
        Float32(1e-8),
        Float32(1e-5),
        stream,
        options="--enable-tvm-ffi",
    )


def run(x, r, w, u, c, y, eps0, eps1):
    if not x.shape[0]:
        return
    if x.ndim != 2 or x.shape[1] != 6656:
        raise ValueError(
            f"glimmer_sandwich expects shape (M, 6656), got {tuple(x.shape)}"
        )
    for t in (x, r, c, y):
        if (
            not t.is_cuda
            or t.dtype != torch.bfloat16
            or t.shape != x.shape
            or not t.is_contiguous()
            or t.data_ptr() % 16 != 0
        ):
            raise ValueError(
                f"glimmer_sandwich expects contiguous 16B-aligned CUDA bf16 {tuple(x.shape)} tensor, "
                f"got {tuple(t.shape)} {t.dtype} {t.device}"
            )
    for weight in (w, u):
        if (
            not weight.is_cuda
            or weight.dtype != torch.bfloat16
            or weight.numel() != 6656
            or not weight.is_contiguous()
            or weight.data_ptr() % 16 != 0
        ):
            raise ValueError(
                f"glimmer_sandwich expects contiguous 16B-aligned CUDA bf16 weight of 6656 elements, "
                f"got {tuple(weight.shape)} {weight.dtype} {weight.device}"
            )
    if torch.cuda.get_device_capability(x.device)[0] < 9:
        raise RuntimeError("glimmer_sandwich requires SM90+ for PDL")
    _compile()(x, r, w.view(1, -1), u.view(1, -1), c, y, x.shape[0], eps0, eps1)


def norm_pair(x, residual, post, pre):
    stream = torch.empty_like(x)
    normalized = torch.empty_like(x)
    run(
        x,
        residual,
        post.weight,
        pre.weight,
        stream,
        normalized,
        post.variance_epsilon,
        pre.variance_epsilon,
    )
    return stream, normalized
