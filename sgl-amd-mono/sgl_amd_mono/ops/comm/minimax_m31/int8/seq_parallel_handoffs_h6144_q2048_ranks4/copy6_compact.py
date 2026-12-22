# SPDX-License-Identifier: Apache-2.0
"""1-launch coalesced 16B-vectorized copy of all 6 MoeInputCompact fields for SdmaSeqParallelHandoffs.

Field row sizes (from handoffs._COMPACT, all multiples of 16 B):
  f0: 192 B (12 x 16B)  routed MXFP4 scales
  f1:  16 B ( 1 x 16B)  top-4 weights
  f2:  16 B ( 1 x 16B)  top-4 ids
  f3: 6144 B (384 x 16B) shared-expert MXFP8 codes
  f4: 192 B (12 x 16B)  shared-expert MXFP8 scales
  f5: 768 B (48 x 16B)  correction bits

One 256-thread workgroup per row copies all 6 fields in 2 vectorized 16B loads + 2 stores.
"""
import functools
import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops
from flydsl.expr.typing import Vector as Vec

NT = 256


@functools.cache
def compile_copy6_compact():
    @flyc.kernel(name="m31_copy6_compact_v164", known_block_size=[NT, 1, 1])
    def kernel(
        i32_rows: fx.Int32,
        arg_s0: fx.Int64, arg_d0: fx.Int64,
        arg_s1: fx.Int64, arg_d1: fx.Int64,
        arg_s2: fx.Int64, arg_d2: fx.Int64,
        arg_s3: fx.Int64, arg_d3: fx.Int64,
        arg_s4: fx.Int64, arg_d4: fx.Int64,
        arg_s5: fx.Int64, arg_d5: fx.Int64,
    ):
        r = fx.block_idx.x
        tid = fx.thread_idx.x
        r64 = fx.Int64(r)

        # Pass 1: all 256 threads copy f3[0..4095] (256 x 16B)
        s3r = buffer_ops.create_buffer_resource_from_addr(arg_s3 + r64 * 6144, num_records_bytes=6144)
        d3r = buffer_ops.create_buffer_resource_from_addr(arg_d3 + r64 * 6144, num_records_bytes=6144)
        v3a = Vec(buffer_ops.buffer_load(s3r, tid * 4, vec_width=4, dtype=fx.Int32))
        buffer_ops.buffer_store(v3a, d3r, tid * 4)

        # Pass 2: waves 0-1 finish f3[4096..6143]; wave 2 copies f5, f0, f1, f2; wave 3 copies f4
        if tid < 128:
            off3b = (256 + tid) * 4
            v3b = Vec(buffer_ops.buffer_load(s3r, off3b, vec_width=4, dtype=fx.Int32))
            buffer_ops.buffer_store(v3b, d3r, off3b)
        if (tid >= 128) & (tid < 176):
            idx = (tid - 128) * 4
            s5r = buffer_ops.create_buffer_resource_from_addr(arg_s5 + r64 * 768, num_records_bytes=768)
            d5r = buffer_ops.create_buffer_resource_from_addr(arg_d5 + r64 * 768, num_records_bytes=768)
            v5 = Vec(buffer_ops.buffer_load(s5r, idx, vec_width=4, dtype=fx.Int32))
            buffer_ops.buffer_store(v5, d5r, idx)
        if (tid >= 176) & (tid < 188):
            idx = (tid - 176) * 4
            s0r = buffer_ops.create_buffer_resource_from_addr(arg_s0 + r64 * 192, num_records_bytes=192)
            d0r = buffer_ops.create_buffer_resource_from_addr(arg_d0 + r64 * 192, num_records_bytes=192)
            v0 = Vec(buffer_ops.buffer_load(s0r, idx, vec_width=4, dtype=fx.Int32))
            buffer_ops.buffer_store(v0, d0r, idx)
        if tid == 188:
            s1r = buffer_ops.create_buffer_resource_from_addr(arg_s1 + r64 * 16, num_records_bytes=16)
            d1r = buffer_ops.create_buffer_resource_from_addr(arg_d1 + r64 * 16, num_records_bytes=16)
            v1 = Vec(buffer_ops.buffer_load(s1r, 0, vec_width=4, dtype=fx.Int32))
            buffer_ops.buffer_store(v1, d1r, 0)
        if tid == 189:
            s2r = buffer_ops.create_buffer_resource_from_addr(arg_s2 + r64 * 16, num_records_bytes=16)
            d2r = buffer_ops.create_buffer_resource_from_addr(arg_d2 + r64 * 16, num_records_bytes=16)
            v2 = Vec(buffer_ops.buffer_load(s2r, 0, vec_width=4, dtype=fx.Int32))
            buffer_ops.buffer_store(v2, d2r, 0)
        if (tid >= 192) & (tid < 204):
            idx = (tid - 192) * 4
            s4r = buffer_ops.create_buffer_resource_from_addr(arg_s4 + r64 * 192, num_records_bytes=192)
            d4r = buffer_ops.create_buffer_resource_from_addr(arg_d4 + r64 * 192, num_records_bytes=192)
            v4 = Vec(buffer_ops.buffer_load(s4r, idx, vec_width=4, dtype=fx.Int32))
            buffer_ops.buffer_store(v4, d4r, idx)

    @flyc.jit
    def launch_copy6_compact(
        i32_rows: fx.Int32,
        arg_s0: fx.Int64, arg_d0: fx.Int64,
        arg_s1: fx.Int64, arg_d1: fx.Int64,
        arg_s2: fx.Int64, arg_d2: fx.Int64,
        arg_s3: fx.Int64, arg_d3: fx.Int64,
        arg_s4: fx.Int64, arg_d4: fx.Int64,
        arg_s5: fx.Int64, arg_d5: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(
            i32_rows,
            arg_s0, arg_d0, arg_s1, arg_d1, arg_s2, arg_d2,
            arg_s3, arg_d3, arg_s4, arg_d4, arg_s5, arg_d5,
        ).launch(grid=(fx.Int64(i32_rows), 1, 1), block=(NT, 1, 1), stream=stream)

    launch_copy6_compact.kernel_name = "m31_copy6_compact_v164"
    return launch_copy6_compact


@functools.cache
def compile_copy4_routed():
    """V33: 1-pass 256-thread vectorized 16B copy of the 4 routed-only MoeInput fields (3296 B/row):
      f0: 3072 B (192 x 16B) routed MXFP4 codes
      f1:  192 B ( 12 x 16B) routed MXFP4 scales
      f2:   16 B (  1 x 16B) top-4 weights
      f3:   16 B (  1 x 16B) top-4 ids
    Total 206 x 16B <= 256 threads -> single load + single store per thread!
    """
    @flyc.kernel(name="m31_copy4_routed_v33", known_block_size=[NT, 1, 1])
    def kernel(
        i32_rows: fx.Int32,
        arg_s0: fx.Int64, arg_d0: fx.Int64,
        arg_s1: fx.Int64, arg_d1: fx.Int64,
        arg_s2: fx.Int64, arg_d2: fx.Int64,
        arg_s3: fx.Int64, arg_d3: fx.Int64,
    ):
        r = fx.block_idx.x
        tid = fx.thread_idx.x
        r64 = fx.Int64(r)
        if tid < 192:
            s0r = buffer_ops.create_buffer_resource_from_addr(arg_s0 + r64 * 3072, num_records_bytes=3072)
            d0r = buffer_ops.create_buffer_resource_from_addr(arg_d0 + r64 * 3072, num_records_bytes=3072)
            v0 = Vec(buffer_ops.buffer_load(s0r, tid * 4, vec_width=4, dtype=fx.Int32))
            buffer_ops.buffer_store(v0, d0r, tid * 4)
        if (tid >= 192) & (tid < 204):
            idx = (tid - 192) * 4
            s1r = buffer_ops.create_buffer_resource_from_addr(arg_s1 + r64 * 192, num_records_bytes=192)
            d1r = buffer_ops.create_buffer_resource_from_addr(arg_d1 + r64 * 192, num_records_bytes=192)
            v1 = Vec(buffer_ops.buffer_load(s1r, idx, vec_width=4, dtype=fx.Int32))
            buffer_ops.buffer_store(v1, d1r, idx)
        if tid == 204:
            s2r = buffer_ops.create_buffer_resource_from_addr(arg_s2 + r64 * 16, num_records_bytes=16)
            d2r = buffer_ops.create_buffer_resource_from_addr(arg_d2 + r64 * 16, num_records_bytes=16)
            v2 = Vec(buffer_ops.buffer_load(s2r, 0, vec_width=4, dtype=fx.Int32))
            buffer_ops.buffer_store(v2, d2r, 0)
        if tid == 205:
            s3r = buffer_ops.create_buffer_resource_from_addr(arg_s3 + r64 * 16, num_records_bytes=16)
            d3r = buffer_ops.create_buffer_resource_from_addr(arg_d3 + r64 * 16, num_records_bytes=16)
            v3 = Vec(buffer_ops.buffer_load(s3r, 0, vec_width=4, dtype=fx.Int32))
            buffer_ops.buffer_store(v3, d3r, 0)

    @flyc.jit
    def launch_copy4_routed(
        i32_rows: fx.Int32,
        arg_s0: fx.Int64, arg_d0: fx.Int64,
        arg_s1: fx.Int64, arg_d1: fx.Int64,
        arg_s2: fx.Int64, arg_d2: fx.Int64,
        arg_s3: fx.Int64, arg_d3: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(
            i32_rows,
            arg_s0, arg_d0, arg_s1, arg_d1, arg_s2, arg_d2, arg_s3, arg_d3,
        ).launch(grid=(fx.Int64(i32_rows), 1, 1), block=(NT, 1, 1), stream=stream)

    launch_copy4_routed.kernel_name = "m31_copy4_routed_v33"
    return launch_copy4_routed
