# SPDX-License-Identifier: Apache-2.0
"""V20 Brand-New FlyDSL Fused Multi-Field Full-GPU Peer Pull for 4K/8K SP Prefill.

Replaces 6 separate 16-WG pull launches (COMPACT) and 2 separate 16-WG pull launches
([codes, scales]) with ONE single launch + ONE peer flag wait + ONE acquire fence +
full-GPU persistent grid (64 or 128 WGs = 16 or 32 WGs per rank). 100% bit-exact.
"""
import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Vector as Vec

from .kernel import WORLD, NT, SYS, _flag_read, _sel4

UNROLL = 4
STEP = NT * 4 * UNROLL  # 4096 dwords = 16 KiB per WG per loop iteration


@flyc.jit
def _copy_field_v42(src, dst, n_dw, pb0, tx, stride_w, is_local):
    off = pb0 * STEP + tx * 4
    if is_local:
        while off < n_dw:
            vals = []
            for u in range_constexpr(UNROLL):
                o = off + u * NT * 4
                vals.append(
                    Vec(
                        buffer_ops.buffer_load(
                            src, o, vec_width=4, dtype=fx.Int32, mask=o < n_dw, cache_modifier=0
                        )
                    )
                )
            for u in range_constexpr(UNROLL):
                o = off + u * NT * 4
                buffer_ops.buffer_store(vals[u], dst, o, mask=o < n_dw)
            off = off + stride_w * STEP
    else:
        while off < n_dw:
            vals = []
            for u in range_constexpr(UNROLL):
                o = off + u * NT * 4
                vals.append(
                    Vec(
                        buffer_ops.buffer_load(
                            src, o, vec_width=4, dtype=fx.Int32, mask=o < n_dw, cache_modifier=SYS
                        )
                    )
                )
            for u in range_constexpr(UNROLL):
                o = off + u * NT * 4
                buffer_ops.buffer_store(vals[u], dst, o, mask=o < n_dw)
            off = off + stride_w * STEP


def compile_device_pull2(pull_wgs: int = 64):
    assert pull_wgs > 0 and pull_wgs % WORLD == 0
    stride_w = pull_wgs // WORLD
    name = f"m31_v42_device_pull2_w{pull_wgs}"

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        arg_d0: fx.Int64, arg_d1: fx.Int64,
        arg_off0: fx.Int64, arg_off1: fx.Int64,
        arg_n0: fx.Int64, arg_n1: fx.Int64,
        arg_s0: fx.Int64, arg_s1: fx.Int64, arg_s2: fx.Int64, arg_s3: fx.Int64,
        arg_f0: fx.Int64, arg_f1: fx.Int64, arg_f2: fx.Int64, arg_f3: fx.Int64,
        counter: fx.Tensor, i64_stride: fx.Int64, i32_me: fx.Int32,
    ):
        i32_seq = fx.Int32(counter[0])
        slot_off = fx.Int64((i32_seq - 1) & 1) * i64_stride
        tx = fx.thread_idx.x
        bid = fx.block_idx.x
        p = bid % WORLD
        pb0 = bid // WORLD
        if (tx == 0) & (p != i32_me):
            fa = _sel4(p, arg_f0, arg_f1, arg_f2, arg_f3)
            f = _flag_read(fa)
            while f < i32_seq:
                fx.rocdl.s_sleep(1)
                f = _flag_read(fa)
        fx.gpu.barrier()
        _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="workgroup")
        src_base = _sel4(p, arg_s0, arg_s1, arg_s2, arg_s3) + slot_off
        ds = (arg_d0, arg_d1)
        offs = (arg_off0, arg_off1)
        ns = (arg_n0, arg_n1)
        for fi in range_constexpr(2):
            n_bytes = ns[fi]
            src = buffer_ops.create_buffer_resource_from_addr(
                src_base + offs[fi], num_records_bytes=n_bytes
            )
            dst = buffer_ops.create_buffer_resource_from_addr(
                ds[fi] + fx.Int64(p) * n_bytes, num_records_bytes=n_bytes
            )
            n_dw = fx.Int32(n_bytes // 4)
            _copy_field_v42(src, dst, n_dw, pb0, tx, stride_w, p == i32_me)

    @flyc.jit
    def launch_pull2(
        arg_d0: fx.Int64, arg_d1: fx.Int64,
        arg_off0: fx.Int64, arg_off1: fx.Int64,
        arg_n0: fx.Int64, arg_n1: fx.Int64,
        arg_s0: fx.Int64, arg_s1: fx.Int64, arg_s2: fx.Int64, arg_s3: fx.Int64,
        arg_f0: fx.Int64, arg_f1: fx.Int64, arg_f2: fx.Int64, arg_f3: fx.Int64,
        counter: fx.Tensor, i64_stride: fx.Int64, i32_me: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            arg_d0, arg_d1, arg_off0, arg_off1, arg_n0, arg_n1,
            arg_s0, arg_s1, arg_s2, arg_s3, arg_f0, arg_f1, arg_f2, arg_f3,
            counter, i64_stride, i32_me,
        ).launch(grid=(pull_wgs, 1, 1), block=(NT, 1, 1), stream=stream)

    launch_pull2.kernel_name = name
    return launch_pull2


def compile_device_pull6(pull_wgs: int = 64):
    assert pull_wgs > 0 and pull_wgs % WORLD == 0
    stride_w = pull_wgs // WORLD
    name = f"m31_v42_device_pull6_w{pull_wgs}"

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        arg_d0: fx.Int64, arg_d1: fx.Int64, arg_d2: fx.Int64,
        arg_d3: fx.Int64, arg_d4: fx.Int64, arg_d5: fx.Int64,
        arg_off0: fx.Int64, arg_off1: fx.Int64, arg_off2: fx.Int64,
        arg_off3: fx.Int64, arg_off4: fx.Int64, arg_off5: fx.Int64,
        arg_n0: fx.Int64, arg_n1: fx.Int64, arg_n2: fx.Int64,
        arg_n3: fx.Int64, arg_n4: fx.Int64, arg_n5: fx.Int64,
        arg_s0: fx.Int64, arg_s1: fx.Int64, arg_s2: fx.Int64, arg_s3: fx.Int64,
        arg_f0: fx.Int64, arg_f1: fx.Int64, arg_f2: fx.Int64, arg_f3: fx.Int64,
        counter: fx.Tensor, i64_stride: fx.Int64, i32_me: fx.Int32,
    ):
        i32_seq = fx.Int32(counter[0])
        slot_off = fx.Int64((i32_seq - 1) & 1) * i64_stride
        tx = fx.thread_idx.x
        bid = fx.block_idx.x
        p = bid % WORLD
        pb0 = bid // WORLD
        if (tx == 0) & (p != i32_me):
            fa = _sel4(p, arg_f0, arg_f1, arg_f2, arg_f3)
            f = _flag_read(fa)
            while f < i32_seq:
                fx.rocdl.s_sleep(1)
                f = _flag_read(fa)
        fx.gpu.barrier()
        _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="workgroup")
        src_base = _sel4(p, arg_s0, arg_s1, arg_s2, arg_s3) + slot_off
        ds = (arg_d0, arg_d1, arg_d2, arg_d3, arg_d4, arg_d5)
        offs = (arg_off0, arg_off1, arg_off2, arg_off3, arg_off4, arg_off5)
        ns = (arg_n0, arg_n1, arg_n2, arg_n3, arg_n4, arg_n5)
        for fi in range_constexpr(6):
            n_bytes = ns[fi]
            src = buffer_ops.create_buffer_resource_from_addr(
                src_base + offs[fi], num_records_bytes=n_bytes
            )
            dst = buffer_ops.create_buffer_resource_from_addr(
                ds[fi] + fx.Int64(p) * n_bytes, num_records_bytes=n_bytes
            )
            n_dw = fx.Int32(n_bytes // 4)
            _copy_field_v42(src, dst, n_dw, pb0, tx, stride_w, p == i32_me)

    @flyc.jit
    def launch_pull6(
        arg_d0: fx.Int64, arg_d1: fx.Int64, arg_d2: fx.Int64,
        arg_d3: fx.Int64, arg_d4: fx.Int64, arg_d5: fx.Int64,
        arg_off0: fx.Int64, arg_off1: fx.Int64, arg_off2: fx.Int64,
        arg_off3: fx.Int64, arg_off4: fx.Int64, arg_off5: fx.Int64,
        arg_n0: fx.Int64, arg_n1: fx.Int64, arg_n2: fx.Int64,
        arg_n3: fx.Int64, arg_n4: fx.Int64, arg_n5: fx.Int64,
        arg_s0: fx.Int64, arg_s1: fx.Int64, arg_s2: fx.Int64, arg_s3: fx.Int64,
        arg_f0: fx.Int64, arg_f1: fx.Int64, arg_f2: fx.Int64, arg_f3: fx.Int64,
        counter: fx.Tensor, i64_stride: fx.Int64, i32_me: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            arg_d0, arg_d1, arg_d2, arg_d3, arg_d4, arg_d5,
            arg_off0, arg_off1, arg_off2, arg_off3, arg_off4, arg_off5,
            arg_n0, arg_n1, arg_n2, arg_n3, arg_n4, arg_n5,
            arg_s0, arg_s1, arg_s2, arg_s3, arg_f0, arg_f1, arg_f2, arg_f3,
            counter, i64_stride, i32_me,
        ).launch(grid=(pull_wgs, 1, 1), block=(NT, 1, 1), stream=stream)

    launch_pull6.kernel_name = name
    return launch_pull6


def compile_device_pull4(pull_wgs: int = 64):
    assert pull_wgs > 0 and pull_wgs % WORLD == 0
    stride_w = pull_wgs // WORLD
    name = f"m31_v43_device_pull4_w{pull_wgs}"

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        arg_d0: fx.Int64, arg_d1: fx.Int64, arg_d2: fx.Int64, arg_d3: fx.Int64,
        arg_off0: fx.Int64, arg_off1: fx.Int64, arg_off2: fx.Int64, arg_off3: fx.Int64,
        arg_n0: fx.Int64, arg_n1: fx.Int64, arg_n2: fx.Int64, arg_n3: fx.Int64,
        arg_s0: fx.Int64, arg_s1: fx.Int64, arg_s2: fx.Int64, arg_s3: fx.Int64,
        arg_f0: fx.Int64, arg_f1: fx.Int64, arg_f2: fx.Int64, arg_f3: fx.Int64,
        counter: fx.Tensor, i64_stride: fx.Int64, i32_me: fx.Int32,
    ):
        i32_seq = fx.Int32(counter[0])
        slot_off = fx.Int64((i32_seq - 1) & 1) * i64_stride
        tx = fx.thread_idx.x
        bid = fx.block_idx.x
        p = bid % WORLD
        pb0 = bid // WORLD
        if (tx == 0) & (p != i32_me):
            fa = _sel4(p, arg_f0, arg_f1, arg_f2, arg_f3)
            f = _flag_read(fa)
            while f < i32_seq:
                fx.rocdl.s_sleep(1)
                f = _flag_read(fa)
        fx.gpu.barrier()
        _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="workgroup")
        src_base = _sel4(p, arg_s0, arg_s1, arg_s2, arg_s3) + slot_off
        ds = (arg_d0, arg_d1, arg_d2, arg_d3)
        offs = (arg_off0, arg_off1, arg_off2, arg_off3)
        ns = (arg_n0, arg_n1, arg_n2, arg_n3)
        for fi in range_constexpr(4):
            n_bytes = ns[fi]
            src = buffer_ops.create_buffer_resource_from_addr(
                src_base + offs[fi], num_records_bytes=n_bytes
            )
            dst = buffer_ops.create_buffer_resource_from_addr(
                ds[fi] + fx.Int64(p) * n_bytes, num_records_bytes=n_bytes
            )
            n_dw = fx.Int32(n_bytes // 4)
            _copy_field_v42(src, dst, n_dw, pb0, tx, stride_w, p == i32_me)

    @flyc.jit
    def launch_pull4(
        arg_d0: fx.Int64, arg_d1: fx.Int64, arg_d2: fx.Int64, arg_d3: fx.Int64,
        arg_off0: fx.Int64, arg_off1: fx.Int64, arg_off2: fx.Int64, arg_off3: fx.Int64,
        arg_n0: fx.Int64, arg_n1: fx.Int64, arg_n2: fx.Int64, arg_n3: fx.Int64,
        arg_s0: fx.Int64, arg_s1: fx.Int64, arg_s2: fx.Int64, arg_s3: fx.Int64,
        arg_f0: fx.Int64, arg_f1: fx.Int64, arg_f2: fx.Int64, arg_f3: fx.Int64,
        counter: fx.Tensor, i64_stride: fx.Int64, i32_me: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            arg_d0, arg_d1, arg_d2, arg_d3,
            arg_off0, arg_off1, arg_off2, arg_off3,
            arg_n0, arg_n1, arg_n2, arg_n3,
            arg_s0, arg_s1, arg_s2, arg_s3, arg_f0, arg_f1, arg_f2, arg_f3,
            counter, i64_stride, i32_me,
        ).launch(grid=(pull_wgs, 1, 1), block=(NT, 1, 1), stream=stream)

    launch_pull4.kernel_name = name
    return launch_pull4
