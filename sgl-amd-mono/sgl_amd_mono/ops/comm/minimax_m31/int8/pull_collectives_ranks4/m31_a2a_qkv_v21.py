# SPDX-License-Identifier: Apache-2.0
"""V21a Brand-New FlyDSL Fused Fence-Publish + 3-Remote-Peer A2A Pull for Single-Lane QKV_A2A.

Used by single-lane 4K/8K SP (`SeqParallelHandoffs`) right after `mxfp8_qkv_full_peer_slab`
writes:
  - local rank's own [rows, 2560] BF16 directly into `out[me * block]` (ZERO local copy!)
  - peer p's [rows, 2560] BF16 directly into `pool[me] + slot_off + p * block` (ZERO stage!)

This single launch:
  1) All 64 WGs release XCD dirty caches + take atomic ticket; last WG publishes `i32_seq`
     to `flag[me]` (no separate publish launch, no counter race because host passes seq/slot_off).
  2) 60 WGs (20 WGs per remote peer, skipping `me` completely!) spin on remote peer `p`'s
     flag, acquire, and pull `block` bytes from `pool[p] + slot_off + me * block` into
     `out + p * block` at 100% xGMI line rate!
"""
import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Vector as Vec

from .kernel import FENCE_WGS, NT, SYS, _flag_add, _flag_read, _sel4

UNROLL = 4
STEP = NT * 4 * UNROLL  # 4096 dwords = 16 KiB per WG step
PULL_PER_PEER = 20      # 3 remote peers x 20 WGs = 60 WGs <= FENCE_WGS (64)
PULL_ACTIVE = 3 * PULL_PER_PEER


def compile_fence_pull_a2a_3peers():
    name = f"m31_v42_fence_pull_a2a_3peers_w{PULL_ACTIVE}"

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        arg_dst: fx.Int64,
        arg_s0: fx.Int64, arg_s1: fx.Int64, arg_s2: fx.Int64, arg_s3: fx.Int64,
        arg_f0: fx.Int64, arg_f1: fx.Int64, arg_f2: fx.Int64, arg_f3: fx.Int64,
        i64_block: fx.Int64,
        i64_slot_off: fx.Int64,
        i32_seq: fx.Int32,
        i32_me: fx.Int32,
    ):
        tx = fx.thread_idx.x
        bid = fx.block_idx.x
        # 1. Release producer writes on all XCDs and publish i32_seq on last ticket.
        _llvm.FenceOp(_llvm.AtomicOrdering.release, syncscope="")
        own_flag = _sel4(i32_me, arg_f0, arg_f1, arg_f2, arg_f3)
        if tx == 0:
            ticket = _flag_add(own_flag + 4, 1)
            if ticket == FENCE_WGS - 1:
                _flag_add(own_flag + 4, -FENCE_WGS)
                fr = buffer_ops.create_buffer_resource_from_addr(own_flag, num_records_bytes=64)
                buffer_ops.buffer_store(i32_seq, fr, 0, cache_modifier=SYS)
        # 2. 60 WGs pull ONLY the 3 remote peers (20 WGs per peer).
        if bid < PULL_ACTIVE:
            k = bid % 3
            pb0 = bid // 3
            p = (k < i32_me).select(k, k + 1)
            if tx == 0:
                fa = _sel4(p, arg_f0, arg_f1, arg_f2, arg_f3)
                f = _flag_read(fa)
                while f < i32_seq:
                    fx.rocdl.s_sleep(1)
                    f = _flag_read(fa)
            fx.gpu.barrier()
            _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="workgroup")
            src_addr = _sel4(p, arg_s0, arg_s1, arg_s2, arg_s3) + i64_slot_off + fx.Int64(i32_me) * i64_block
            dst_addr = arg_dst + fx.Int64(p) * i64_block
            src = buffer_ops.create_buffer_resource_from_addr(src_addr, num_records_bytes=i64_block)
            dst = buffer_ops.create_buffer_resource_from_addr(dst_addr, num_records_bytes=i64_block)
            n_dw = fx.Int32(i64_block // 4)
            off = pb0 * STEP + tx * 4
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
                off = off + PULL_PER_PEER * STEP

    @flyc.jit
    def launch_fence_pull_a2a_3peers(
        arg_dst: fx.Int64,
        arg_s0: fx.Int64, arg_s1: fx.Int64, arg_s2: fx.Int64, arg_s3: fx.Int64,
        arg_f0: fx.Int64, arg_f1: fx.Int64, arg_f2: fx.Int64, arg_f3: fx.Int64,
        i64_block: fx.Int64,
        i64_slot_off: fx.Int64,
        i32_seq: fx.Int32,
        i32_me: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_dst, arg_s0, arg_s1, arg_s2, arg_s3, arg_f0, arg_f1, arg_f2, arg_f3,
            i64_block, i64_slot_off, i32_seq, i32_me,
        ).launch(grid=(FENCE_WGS, 1, 1), block=(NT, 1, 1), stream=stream)

    launch_fence_pull_a2a_3peers.kernel_name = name
    return launch_fence_pull_a2a_3peers
