// Fused ROCm / gfx950 DCP prefill gather kernels for DSA KV (656 B fp8_ds_mla) and
// index-K (128 B fp8 + 4 B fp32 scale, preshuffled or linear pages).
//
// 1. dcp_kv_gather_send_kernel: 1 wave (64 lanes) per slot, lanes 0..40 copy one uint4
//    (16 B -> 656 B/row) straight from kv_cache[row_ids[owned_starts[req] + j]] into
//    send_out[slot], skipping send_idx materialization, row_ids[send_idx], and PyTorch
//    int64 index_select.
// 2. dcp_index_k_gather_send_kernel: reads directly from paged (preshuffled 16x16 or
//    linear) index-K cache into a 128-B-aligned split send slab:
//      [num_slots * 128 B keys | num_slots * 4 B scales],
//    replacing cp_gather_indexer_k_quant_cache + torch.cat + index_select(send_idx).
// 3. dcp_index_k_deinterleave_split_kernel: reads the all-gathered rank slabs
//    [dcp_size, num_slots * 132 B] and writes contiguous k_out [num_rows, 128] +
//    s_out [num_rows, 4] in one vectorized uint4 pass using compact [B+1] request
//    tables (zero recv_idx allocation, replacing index_select + split + contiguous).
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {
namespace dcp_prefill_gather_hip {

constexpr int kKvRowBytes = 656;
constexpr int kKvChunks16 = kKvRowBytes / 16;  // 41 x 16 B = 656 B
constexpr int kIndexDim = 128;
constexpr int kIndexChunks16 = kIndexDim / 16;  // 8 x 16 B = 128 B
constexpr int kIndexRowBytes = kIndexDim + 4;   // 132 B
constexpr int kFp4PayloadBytes = 64;
constexpr int kFp4RowBytes = 68;  // 64 B e2m1 payload + 4 B ue8m0 scales

// Binary search for the largest req in [0, B) with starts[req] <= idx < starts[req + 1].
SGL_DEVICE int find_req(const int32_t* __restrict__ starts, int B, int idx) {
  int lo = 0;
  int hi = B - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (starts[mid] <= idx) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

// 4 waves (256 threads) per CTA, 1 wave per slot. Lanes 0..40 each move one 16-B uint4.
__global__ __launch_bounds__(256) void dcp_kv_gather_send_kernel(
    const uint8_t* __restrict__ kv_cache,        // [N_pool, 656]
    const int64_t* __restrict__ row_ids,         // [owned_total] (may be null if owned_total == 0)
    const int32_t* __restrict__ slot_starts,     // [B + 1]
    const int32_t* __restrict__ owned_starts,    // [B + 1]
    uint8_t* __restrict__ send_out,              // [num_slots, 656]
    int B,
    int num_slots,
    int64_t kv_rows) {
  const int wave = threadIdx.x >> 6;
  const int lane = threadIdx.x & 63;
  const int slot = static_cast<int>(blockIdx.x) * 4 + wave;
  if (slot >= num_slots || lane >= kKvChunks16) return;

  const int req = find_req(slot_starts, B, slot);
  const int j = slot - slot_starts[req];
  const int owned_s = owned_starts[req];
  const int owned_n = owned_starts[req + 1] - owned_s;

  uint4 val = {0u, 0u, 0u, 0u};
  if (j < owned_n) {
    const int64_t src_row = row_ids[owned_s + j];
    if (src_row >= 0 && src_row < kv_rows) {
      val = *reinterpret_cast<const uint4*>(
          kv_cache + src_row * static_cast<int64_t>(kKvRowBytes) + lane * 16);
    }
  }
  *reinterpret_cast<uint4*>(
      send_out + static_cast<int64_t>(slot) * kKvRowBytes + lane * 16) = val;
}

// 256 threads = 32 slots per CTA (8 lanes per slot: each lane copies 16 B -> 128 B K;
// lane 0 also copies the 4-B fp32 scale). Output layout is split-aligned:
//   send_out[0 .. num_slots * 128):            K bytes [num_slots, 128]
//   send_out[num_slots * 128 .. num_slots*132): scale bytes [num_slots, 4]
template <bool kPreshuffle>
__global__ __launch_bounds__(256) void dcp_index_k_gather_send_kernel(
    const uint8_t* __restrict__ index_buf,       // [num_pages, page_stride]
    const int32_t* __restrict__ block_table,     // [B, num_blocks]
    const int32_t* __restrict__ slot_starts,     // [B + 1]
    const int32_t* __restrict__ owned_lens,      // [B]
    uint8_t* __restrict__ send_out,              // [num_slots * 132]
    int B,
    int num_slots,
    int num_blocks,
    int page_size,
    int64_t page_stride) {
  const int local_slot = threadIdx.x >> 3;  // 0..31
  const int col_chunk = threadIdx.x & 7;    // 0..7 (16 B each -> 128 B)
  const int slot = static_cast<int>(blockIdx.x) * 32 + local_slot;
  if (slot >= num_slots) return;

  const int req = find_req(slot_starts, B, slot);
  const int j = slot - slot_starts[req];
  const int owned_n = owned_lens[req];

  uint4 k_val = {0u, 0u, 0u, 0u};
  uint32_t s_val = 0u;
  if (j < owned_n) {
    const int page_pos = j / page_size;
    const int tok_in_page = j - page_pos * page_size;
    const int64_t phys_page =
        static_cast<int64_t>(block_table[static_cast<int64_t>(req) * num_blocks + page_pos]);
    const int64_t page_base = phys_page * page_stride;

    int64_t src_k_off;
    if constexpr (kPreshuffle) {
      constexpr int kTile = 16;
      const int tok_tile = tok_in_page >> 4;
      const int tok_in_t = tok_in_page & 15;
      // col_chunk = head_idx / 16 (0..7), col_in_tile = 0 (aligned 16 B)
      src_k_off = page_base +
                  static_cast<int64_t>(tok_tile) * (kTile * kIndexDim) +
                  static_cast<int64_t>(col_chunk) * (kTile * kTile) +
                  static_cast<int64_t>(tok_in_t) * kTile;
    } else {
      src_k_off = page_base + static_cast<int64_t>(tok_in_page) * kIndexDim + col_chunk * 16;
    }
    k_val = *reinterpret_cast<const uint4*>(index_buf + src_k_off);
    if (col_chunk == 0) {
      const int64_t src_s_off =
          page_base + static_cast<int64_t>(page_size) * kIndexDim + tok_in_page * 4;
      s_val = *reinterpret_cast<const uint32_t*>(index_buf + src_s_off);
    }
  }

  *reinterpret_cast<uint4*>(
      send_out + static_cast<int64_t>(slot) * kIndexDim + col_chunk * 16) = k_val;
  if (col_chunk == 0) {
    uint32_t* s_dst = reinterpret_cast<uint32_t*>(
        send_out + static_cast<int64_t>(num_slots) * kIndexDim);
    s_dst[slot] = s_val;
  }
}

// 256 threads = 32 output rows per CTA (8 lanes per row). Reads all-gathered slabs
// [dcp_size, num_slots * 132] where each rank slab is [num_slots * 128 B K | num_slots * 4 B S],
// and writes contiguous k_out [num_rows, 128] + s_out [num_rows, 4].
template <bool kPow2Dcp>
__global__ __launch_bounds__(256) void dcp_index_k_deinterleave_split_kernel(
    const uint8_t* __restrict__ gathered,        // [dcp_size * num_slots * 132]
    const int32_t* __restrict__ req_kv_starts,   // [B + 1]
    const int32_t* __restrict__ req_slot_starts, // [B + 1]
    uint8_t* __restrict__ k_out,                 // [num_rows, 128]
    uint8_t* __restrict__ s_out,                 // [num_rows, 4]
    int B,
    int num_rows,
    int num_slots,
    int dcp_size,
    int dcp_mask,
    int dcp_shift) {
  const int local_row = threadIdx.x >> 3;  // 0..31
  const int col_chunk = threadIdx.x & 7;   // 0..7
  const int row = static_cast<int>(blockIdx.x) * 32 + local_row;
  if (row >= num_rows) return;

  const int req = find_req(req_kv_starts, B, row);
  const int pos = row - req_kv_starts[req];
  int rank, local_slot;
  if constexpr (kPow2Dcp) {
    rank = pos & dcp_mask;
    local_slot = pos >> dcp_shift;
  } else {
    rank = pos % dcp_size;
    local_slot = pos / dcp_size;
  }
  const int slot = req_slot_starts[req] + local_slot;
  const int64_t k_slab_bytes = static_cast<int64_t>(num_slots) * kIndexDim;
  const int64_t s_slab_bytes = ((static_cast<int64_t>(num_slots) * 4 + 127) & ~int64_t{127});
  const int64_t slab_bytes = k_slab_bytes + s_slab_bytes;
  const uint8_t* rank_base = gathered + static_cast<int64_t>(rank) * slab_bytes;

  const uint4 k_val = *reinterpret_cast<const uint4*>(
      rank_base + static_cast<int64_t>(slot) * kIndexDim + col_chunk * 16);
  *reinterpret_cast<uint4*>(
      k_out + static_cast<int64_t>(row) * kIndexDim + col_chunk * 16) = k_val;
  if (col_chunk == 0) {
    const uint32_t* s_src = reinterpret_cast<const uint32_t*>(rank_base + k_slab_bytes);
    reinterpret_cast<uint32_t*>(s_out)[row] = s_src[slot];
  }
}

// 256 threads = 64 slots per CTA (4 lanes per slot: each lane copies 16 B payload + 1 B scale
// -> 68 B/row straight from paged FP4 index-K buffers into contiguous [num_slots, 68] send buf).
template <bool kLargePage>
__global__ __launch_bounds__(256) void dcp_fp4_index_k_gather_send_kernel(
    const uint8_t* __restrict__ payload_buf,
    const uint8_t* __restrict__ scale_buf,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ slot_starts,
    const int32_t* __restrict__ owned_lens,
    uint8_t* __restrict__ send_out,
    int B,
    int num_slots,
    int num_blocks,
    int page_keys) {
  const int local_slot = threadIdx.x >> 2;  // 0..63
  const int col_chunk = threadIdx.x & 3;    // 0..3 (16 B payload + 1 B scale)
  const int slot = static_cast<int>(blockIdx.x) * 64 + local_slot;
  if (slot >= num_slots) return;

  const int req = find_req(slot_starts, B, slot);
  const int j = slot - slot_starts[req];
  const int owned_n = owned_lens[req];

  uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
  uint8_t s_byte = 0u;
  if (j < owned_n) {
    const int page_pos = j / page_keys;
    const int tok_in_page = j - page_pos * page_keys;
    const int64_t phys_page =
        static_cast<int64_t>(block_table[static_cast<int64_t>(req) * num_blocks + page_pos]);
    int64_t p_off, s_off;
    if constexpr (kLargePage) {
      p_off = phys_page * (static_cast<int64_t>(page_keys) * kFp4PayloadBytes) +
              static_cast<int64_t>(col_chunk) * (static_cast<int64_t>(page_keys) * 16) +
              static_cast<int64_t>(tok_in_page) * 16;
      s_off = phys_page * (static_cast<int64_t>(page_keys) * 4) +
              static_cast<int64_t>(col_chunk) * page_keys +
              static_cast<int64_t>(tok_in_page & 15) * 4 + (tok_in_page >> 4);
    } else {
      p_off = phys_page * (static_cast<int64_t>(page_keys) * kFp4PayloadBytes) +
              static_cast<int64_t>(tok_in_page & 3) * (static_cast<int64_t>(page_keys) * 16) +
              static_cast<int64_t>(col_chunk) * (static_cast<int64_t>(page_keys) * 4) +
              static_cast<int64_t>(tok_in_page >> 2) * 16;
      s_off = phys_page * (static_cast<int64_t>(page_keys) * 4) +
              static_cast<int64_t>(col_chunk) * page_keys + tok_in_page;
    }
    const uint4 v = *reinterpret_cast<const uint4*>(payload_buf + p_off);
    w0 = v.x;
    w1 = v.y;
    w2 = v.z;
    w3 = v.w;
    s_byte = scale_buf[s_off];
  }

  uint8_t* dst = send_out + static_cast<int64_t>(slot) * kFp4RowBytes;
  uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst + col_chunk * 16);
  dst_u32[0] = w0;
  dst_u32[1] = w1;
  dst_u32[2] = w2;
  dst_u32[3] = w3;
  dst[kFp4PayloadBytes + col_chunk] = s_byte;
}

// 256 threads = 64 output rows per CTA (4 lanes per row). De-interleaves
// [dcp_size * num_slots, 68] uint8 -> contiguous [num_rows, 68] uint8.
template <bool kPow2Dcp>
__global__ __launch_bounds__(256) void dcp_fp4_index_k_deinterleave_kernel(
    const uint8_t* __restrict__ gathered,
    const int32_t* __restrict__ req_kv_starts,
    const int32_t* __restrict__ req_slot_starts,
    uint8_t* __restrict__ out,
    int B,
    int num_rows,
    int num_slots,
    int dcp_size,
    int dcp_mask,
    int dcp_shift) {
  const int local_row = threadIdx.x >> 2;
  const int col_chunk = threadIdx.x & 3;
  const int row = static_cast<int>(blockIdx.x) * 64 + local_row;
  if (row >= num_rows) return;

  const int req = find_req(req_kv_starts, B, row);
  const int pos = row - req_kv_starts[req];
  int rank, local_slot;
  if constexpr (kPow2Dcp) {
    rank = pos & dcp_mask;
    local_slot = pos >> dcp_shift;
  } else {
    rank = pos % dcp_size;
    local_slot = pos / dcp_size;
  }
  const int64_t src_row = static_cast<int64_t>(rank) * num_slots + req_slot_starts[req] + local_slot;
  const uint8_t* src = gathered + src_row * kFp4RowBytes;
  uint8_t* dst = out + static_cast<int64_t>(row) * kFp4RowBytes;
  const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(src + col_chunk * 16);
  uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst + col_chunk * 16);
  dst_u32[0] = src_u32[0];
  dst_u32[1] = src_u32[1];
  dst_u32[2] = src_u32[2];
  dst_u32[3] = src_u32[3];
  dst[kFp4PayloadBytes + col_chunk] = src[kFp4PayloadBytes + col_chunk];
}

// Kernel 4: Block-cyclic (tile-row strided) pack of DCP prefill indexer inputs for
// load-balanced multi-GPU scoring across causal triangles and mixed-length LPM batches.
// Rank r owns tiles r, r + world, r + 2*world, ... of `tile` consecutive query rows.
__global__ __launch_bounds__(256) void dcp_cyclic_pack_indexer_inputs_kernel(
    const uint8_t* __restrict__ q_in,      // [q_offset, q_row_bytes] uint8 (16-B aligned rows)
    const float* __restrict__ w_in,        // [q_offset, w_cols] float32
    const int32_t* __restrict__ ks_in,     // [q_offset]
    const int32_t* __restrict__ ke_in,     // [q_offset]
    const int32_t* __restrict__ seq_in,    // [q_offset]
    const int32_t* __restrict__ off_in,    // [>= q_offset]
    uint8_t* __restrict__ q_out,           // [my_rows, q_row_bytes] uint8
    float* __restrict__ w_out,             // [my_rows, w_cols] float32
    int32_t* __restrict__ ks_out,          // [my_rows]
    int32_t* __restrict__ ke_out,          // [my_rows]
    int32_t* __restrict__ seq_out,         // [my_rows]
    int32_t* __restrict__ off_out,         // [my_rows]
    int q_row_bytes,
    int w_cols,
    int world,
    int rank,
    int tile) {
  const int lrow = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lt = lrow / tile;
  const int off = lrow - lt * tile;
  const int src_row = (lt * world + rank) * tile + off;

  const int n_vec = q_row_bytes >> 4;
  const uint4* q_src =
      reinterpret_cast<const uint4*>(q_in + static_cast<int64_t>(src_row) * q_row_bytes);
  uint4* q_dst =
      reinterpret_cast<uint4*>(q_out + static_cast<int64_t>(lrow) * q_row_bytes);
  for (int i = tid; i < n_vec; i += 256) {
    q_dst[i] = q_src[i];
  }
  const float* w_src = w_in + static_cast<int64_t>(src_row) * w_cols;
  float* w_dst = w_out + static_cast<int64_t>(lrow) * w_cols;
  for (int i = tid; i < w_cols; i += 256) {
    w_dst[i] = w_src[i];
  }
  if (tid == 0) {
    ks_out[lrow] = ks_in[src_row];
    ke_out[lrow] = ke_in[src_row];
    seq_out[lrow] = seq_in[src_row];
    off_out[lrow] = off_in[src_row];
  }
}

// Kernel 4b: Block-cyclic pack for MXFP4 indexer inputs (Fp4IndexQuery payload + scale + bf16 weights).
__global__ __launch_bounds__(256) void dcp_cyclic_pack_fp4_indexer_inputs_kernel(
    const uint8_t* __restrict__ qp_in,     // [q_offset, qp_row_bytes] uint8 (16-B aligned)
    const uint8_t* __restrict__ qs_in,     // [q_offset, qs_row_bytes] uint8 (16-B aligned)
    const uint8_t* __restrict__ w_in,      // [q_offset, w_row_bytes] uint8 (bf16/fp32, 16-B aligned)
    const int32_t* __restrict__ ks_in,     // [q_offset]
    const int32_t* __restrict__ ke_in,     // [q_offset]
    const int32_t* __restrict__ seq_in,    // [q_offset]
    const int32_t* __restrict__ off_in,    // [>= q_offset]
    uint8_t* __restrict__ qp_out,          // [my_rows, qp_row_bytes]
    uint8_t* __restrict__ qs_out,          // [my_rows, qs_row_bytes]
    uint8_t* __restrict__ w_out,           // [my_rows, w_row_bytes]
    int32_t* __restrict__ ks_out,          // [my_rows]
    int32_t* __restrict__ ke_out,          // [my_rows]
    int32_t* __restrict__ seq_out,         // [my_rows]
    int32_t* __restrict__ off_out,         // [my_rows]
    int qp_row_bytes,
    int qs_row_bytes,
    int w_row_bytes,
    int world,
    int rank,
    int tile) {
  const int lrow = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lt = lrow / tile;
  const int off = lrow - lt * tile;
  const int src_row = (lt * world + rank) * tile + off;

  const int np = qp_row_bytes >> 4;
  const uint4* qp_src =
      reinterpret_cast<const uint4*>(qp_in + static_cast<int64_t>(src_row) * qp_row_bytes);
  uint4* qp_dst =
      reinterpret_cast<uint4*>(qp_out + static_cast<int64_t>(lrow) * qp_row_bytes);
  for (int i = tid; i < np; i += 256) {
    qp_dst[i] = qp_src[i];
  }
  const int ns = qs_row_bytes >> 4;
  const uint4* qs_src =
      reinterpret_cast<const uint4*>(qs_in + static_cast<int64_t>(src_row) * qs_row_bytes);
  uint4* qs_dst =
      reinterpret_cast<uint4*>(qs_out + static_cast<int64_t>(lrow) * qs_row_bytes);
  for (int i = tid; i < ns; i += 256) {
    qs_dst[i] = qs_src[i];
  }
  const int nw = w_row_bytes >> 4;
  const uint4* w_src =
      reinterpret_cast<const uint4*>(w_in + static_cast<int64_t>(src_row) * w_row_bytes);
  uint4* w_dst =
      reinterpret_cast<uint4*>(w_out + static_cast<int64_t>(lrow) * w_row_bytes);
  for (int i = tid; i < nw; i += 256) {
    w_dst[i] = w_src[i];
  }
  if (tid == 0) {
    ks_out[lrow] = ks_in[src_row];
    ke_out[lrow] = ke_in[src_row];
    seq_out[lrow] = seq_in[src_row];
    off_out[lrow] = off_in[src_row];
  }
}

// Kernel 5: Vectorized uint4 inverse of block-cyclic DCP split after all_gather_into_tensor.
// Scatters gathered [world * row_per, topk] int32 back into row-order out [q_offset, topk].
__global__ __launch_bounds__(256) void dcp_cyclic_unshuffle_topk_kernel(
    const int32_t* __restrict__ gathered,  // [world * row_per, topk]
    int32_t* __restrict__ out,             // [q_offset, topk]
    int topk,
    int world,
    int row_per,
    int tile) {
  const int src_row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int gt = src_row / tile;
  const int off = src_row - gt * tile;
  const int r = gt % world;
  const int lt = gt / world;
  const int gathered_row = r * row_per + lt * tile + off;

  const int32_t* src = gathered + static_cast<int64_t>(gathered_row) * topk;
  int32_t* dst = out + static_cast<int64_t>(src_row) * topk;
  if ((topk & 3) == 0) {
    const int n_vec = topk >> 2;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (int i = tid; i < n_vec; i += 256) {
      d4[i] = s4[i];
    }
  } else {
    for (int i = tid; i < topk; i += 256) {
      dst[i] = src[i];
    }
  }
}

}  // namespace dcp_prefill_gather_hip

struct DcpPrefillGatherHipKernel {
  static void kv_gather_send(
      const tvm::ffi::TensorView kv_cache,      // [N_pool, 656] uint8
      const tvm::ffi::TensorView row_ids,       // [owned_total] int64
      const tvm::ffi::TensorView slot_starts,   // [B + 1] int32
      const tvm::ffi::TensorView owned_starts,  // [B + 1] int32
      const tvm::ffi::TensorView send_out) {    // [num_slots, 656] uint8
    using namespace host;
    namespace k = dcp_prefill_gather_hip;
    RuntimeCheck(
        kv_cache.ndim() == 2 && kv_cache.size(1) == k::kKvRowBytes && kv_cache.stride(1) == 1 &&
            kv_cache.stride(0) == k::kKvRowBytes,
        "kv_cache [N, 656] contiguous uint8");
    RuntimeCheck(
        send_out.ndim() == 2 && send_out.size(1) == k::kKvRowBytes && send_out.is_contiguous(),
        "send_out [num_slots, 656] contiguous uint8");
    RuntimeCheck(
        slot_starts.ndim() == 1 && owned_starts.ndim() == 1 &&
            slot_starts.size(0) == owned_starts.size(0) && slot_starts.size(0) >= 2 &&
            slot_starts.is_contiguous() && owned_starts.is_contiguous(),
        "slot_starts/owned_starts [B + 1] contiguous int32");
    RuntimeCheck(row_ids.ndim() == 1 && row_ids.is_contiguous(), "row_ids [owned_total] contiguous int64");
    const int64_t num_slots = send_out.size(0);
    if (num_slots == 0) return;
    const int B = static_cast<int>(slot_starts.size(0) - 1);
    const uint32_t blocks = static_cast<uint32_t>((num_slots + 3) / 4);
    LaunchKernel(blocks, 256, send_out.device())(
        k::dcp_kv_gather_send_kernel,
        static_cast<const uint8_t*>(kv_cache.data_ptr()),
        row_ids.size(0) > 0 ? static_cast<const int64_t*>(row_ids.data_ptr()) : nullptr,
        static_cast<const int32_t*>(slot_starts.data_ptr()),
        static_cast<const int32_t*>(owned_starts.data_ptr()),
        static_cast<uint8_t*>(send_out.data_ptr()),
        B,
        static_cast<int>(num_slots),
        kv_cache.size(0));
  }

  static void index_k_gather_send(
      const tvm::ffi::TensorView index_buf,    // [num_pages, page_bytes] uint8 (possibly strided dim 0)
      const tvm::ffi::TensorView block_table,  // [B, num_blocks] int32 contiguous
      const tvm::ffi::TensorView slot_starts,  // [B + 1] int32
      const tvm::ffi::TensorView owned_lens,   // [B] int32
      const tvm::ffi::TensorView send_out,     // [num_slots * 132] uint8 contiguous
      const int64_t page_size,
      const int64_t num_slots,
      const int64_t preshuffle) {
    using namespace host;
    namespace k = dcp_prefill_gather_hip;
    RuntimeCheck(
        index_buf.ndim() == 2 && index_buf.stride(1) == 1 &&
            index_buf.size(1) == page_size * k::kIndexRowBytes,
        "index_buf [num_pages, page_size * 132] uint8");
    const int64_t page_stride = index_buf.size(0) > 1 ? index_buf.stride(0) : index_buf.size(1);
    RuntimeCheck(page_stride >= index_buf.size(1) && (page_stride % 16) == 0, "page_stride 16-B aligned");
    RuntimeCheck(
        block_table.ndim() == 2 && block_table.is_contiguous(), "block_table [B, num_blocks] contiguous int32");
    const int B = static_cast<int>(owned_lens.size(0));
    RuntimeCheck(
        B >= 1 && block_table.size(0) >= B && slot_starts.size(0) == B + 1 &&
            slot_starts.is_contiguous() && owned_lens.is_contiguous(),
        "batch metadata shape mismatch");
    const int64_t slab_bytes =
        num_slots * k::kIndexDim + ((num_slots * 4 + 127) & ~int64_t{127});
    RuntimeCheck(
        send_out.is_contiguous() && send_out.numel() * send_out.dtype().bits / 8 >= slab_bytes,
        "send_out size");
    if (num_slots == 0) return;
    const uint32_t blocks = static_cast<uint32_t>((num_slots + 31) / 32);
    if (preshuffle) {
      RuntimeCheck((page_size % 16) == 0, "preshuffle requires page_size % 16 == 0");
      LaunchKernel(blocks, 256, send_out.device())(
          k::dcp_index_k_gather_send_kernel<true>,
          static_cast<const uint8_t*>(index_buf.data_ptr()),
          static_cast<const int32_t*>(block_table.data_ptr()),
          static_cast<const int32_t*>(slot_starts.data_ptr()),
          static_cast<const int32_t*>(owned_lens.data_ptr()),
          static_cast<uint8_t*>(send_out.data_ptr()),
          B,
          static_cast<int>(num_slots),
          static_cast<int>(block_table.size(1)),
          static_cast<int>(page_size),
          page_stride);
    } else {
      LaunchKernel(blocks, 256, send_out.device())(
          k::dcp_index_k_gather_send_kernel<false>,
          static_cast<const uint8_t*>(index_buf.data_ptr()),
          static_cast<const int32_t*>(block_table.data_ptr()),
          static_cast<const int32_t*>(slot_starts.data_ptr()),
          static_cast<const int32_t*>(owned_lens.data_ptr()),
          static_cast<uint8_t*>(send_out.data_ptr()),
          B,
          static_cast<int>(num_slots),
          static_cast<int>(block_table.size(1)),
          static_cast<int>(page_size),
          page_stride);
    }
  }

  static void index_k_deinterleave_split(
      const tvm::ffi::TensorView gathered,         // [dcp_size * num_slots * 132] uint8 contiguous
      const tvm::ffi::TensorView req_kv_starts,    // [B + 1] int32
      const tvm::ffi::TensorView req_slot_starts,  // [B + 1] int32
      const tvm::ffi::TensorView k_out,            // [num_rows, 128] uint8 contiguous
      const tvm::ffi::TensorView s_out,            // [num_rows, 4] uint8 contiguous
      const int64_t num_slots,
      const int64_t dcp_size) {
    using namespace host;
    namespace k = dcp_prefill_gather_hip;
    const int64_t num_rows = k_out.size(0);
    RuntimeCheck(
        k_out.ndim() == 2 && k_out.size(1) == k::kIndexDim && k_out.is_contiguous(),
        "k_out [num_rows, 128] contiguous uint8");
    RuntimeCheck(
        s_out.ndim() == 2 && s_out.size(0) == num_rows && s_out.size(1) == 4 && s_out.is_contiguous(),
        "s_out [num_rows, 4] contiguous uint8");
    RuntimeCheck(
        req_kv_starts.ndim() == 1 && req_slot_starts.ndim() == 1 &&
            req_kv_starts.size(0) == req_slot_starts.size(0) && req_kv_starts.size(0) >= 2 &&
            req_kv_starts.is_contiguous() && req_slot_starts.is_contiguous(),
        "req_kv_starts/req_slot_starts [B + 1] contiguous int32");
    const int64_t slab_bytes =
        num_slots * k::kIndexDim + ((num_slots * 4 + 127) & ~int64_t{127});
    RuntimeCheck(
        gathered.is_contiguous() &&
            gathered.numel() * gathered.dtype().bits / 8 >= dcp_size * slab_bytes,
        "gathered buffer too small");
    RuntimeCheck(dcp_size >= 1, "dcp_size >= 1");
    if (num_rows == 0) return;
    const int B = static_cast<int>(req_kv_starts.size(0) - 1);
    const uint32_t blocks = static_cast<uint32_t>((num_rows + 31) / 32);
    const bool is_pow2 = (dcp_size & (dcp_size - 1)) == 0;
    if (is_pow2) {
      int shift = 0;
      for (int64_t t = dcp_size; t > 1; t >>= 1) ++shift;
      LaunchKernel(blocks, 256, k_out.device())(
          k::dcp_index_k_deinterleave_split_kernel<true>,
          static_cast<const uint8_t*>(gathered.data_ptr()),
          static_cast<const int32_t*>(req_kv_starts.data_ptr()),
          static_cast<const int32_t*>(req_slot_starts.data_ptr()),
          static_cast<uint8_t*>(k_out.data_ptr()),
          static_cast<uint8_t*>(s_out.data_ptr()),
          B,
          static_cast<int>(num_rows),
          static_cast<int>(num_slots),
          static_cast<int>(dcp_size),
          static_cast<int>(dcp_size - 1),
          shift);
    } else {
      LaunchKernel(blocks, 256, k_out.device())(
          k::dcp_index_k_deinterleave_split_kernel<false>,
          static_cast<const uint8_t*>(gathered.data_ptr()),
          static_cast<const int32_t*>(req_kv_starts.data_ptr()),
          static_cast<const int32_t*>(req_slot_starts.data_ptr()),
          static_cast<uint8_t*>(k_out.data_ptr()),
          static_cast<uint8_t*>(s_out.data_ptr()),
          B,
          static_cast<int>(num_rows),
          static_cast<int>(num_slots),
          static_cast<int>(dcp_size),
          0,
          0);
    }
  }

  static void fp4_index_k_gather_send(
      const tvm::ffi::TensorView payload_buf,
      const tvm::ffi::TensorView scale_buf,
      const tvm::ffi::TensorView block_table,
      const tvm::ffi::TensorView slot_starts,
      const tvm::ffi::TensorView owned_lens,
      const tvm::ffi::TensorView send_out,
      const int64_t page_keys,
      const int64_t num_slots) {
    using namespace host;
    namespace k = dcp_prefill_gather_hip;
    RuntimeCheck(
        payload_buf.is_contiguous() && scale_buf.is_contiguous() && block_table.ndim() == 2 &&
            block_table.is_contiguous() && slot_starts.ndim() == 1 && slot_starts.is_contiguous() &&
            owned_lens.ndim() == 1 && owned_lens.is_contiguous(),
        "fp4_index_k_gather_send inputs must be contiguous");
    RuntimeCheck(
        send_out.ndim() == 2 && send_out.size(0) == num_slots && send_out.size(1) == k::kFp4RowBytes &&
            send_out.is_contiguous(),
        "send_out must be [num_slots, 68] contiguous uint8");
    RuntimeCheck(page_keys >= 1 && slot_starts.size(0) == owned_lens.size(0) + 1, "invalid params");
    if (num_slots == 0) return;
    const int B = static_cast<int>(owned_lens.size(0));
    const uint32_t blocks = static_cast<uint32_t>((num_slots + 63) / 64);
    if (page_keys >= 64) {
      LaunchKernel(blocks, 256, send_out.device())(
          k::dcp_fp4_index_k_gather_send_kernel<true>,
          static_cast<const uint8_t*>(payload_buf.data_ptr()),
          static_cast<const uint8_t*>(scale_buf.data_ptr()),
          static_cast<const int32_t*>(block_table.data_ptr()),
          static_cast<const int32_t*>(slot_starts.data_ptr()),
          static_cast<const int32_t*>(owned_lens.data_ptr()),
          static_cast<uint8_t*>(send_out.data_ptr()),
          B,
          static_cast<int>(num_slots),
          static_cast<int>(block_table.size(1)),
          static_cast<int>(page_keys));
    } else {
      LaunchKernel(blocks, 256, send_out.device())(
          k::dcp_fp4_index_k_gather_send_kernel<false>,
          static_cast<const uint8_t*>(payload_buf.data_ptr()),
          static_cast<const uint8_t*>(scale_buf.data_ptr()),
          static_cast<const int32_t*>(block_table.data_ptr()),
          static_cast<const int32_t*>(slot_starts.data_ptr()),
          static_cast<const int32_t*>(owned_lens.data_ptr()),
          static_cast<uint8_t*>(send_out.data_ptr()),
          B,
          static_cast<int>(num_slots),
          static_cast<int>(block_table.size(1)),
          static_cast<int>(page_keys));
    }
  }

  static void fp4_index_k_deinterleave(
      const tvm::ffi::TensorView gathered,
      const tvm::ffi::TensorView req_kv_starts,
      const tvm::ffi::TensorView req_slot_starts,
      const tvm::ffi::TensorView out,
      const int64_t num_slots,
      const int64_t dcp_size) {
    using namespace host;
    namespace k = dcp_prefill_gather_hip;
    const int64_t num_rows = out.size(0);
    RuntimeCheck(
        out.ndim() == 2 && out.size(1) == k::kFp4RowBytes && out.is_contiguous() &&
            gathered.ndim() == 2 && gathered.size(0) >= dcp_size * num_slots &&
            gathered.size(1) == k::kFp4RowBytes && gathered.is_contiguous(),
        "gathered [dcp_size*num_slots, 68] and out [num_rows, 68] contiguous uint8");
    RuntimeCheck(
        req_kv_starts.ndim() == 1 && req_slot_starts.ndim() == 1 &&
            req_kv_starts.size(0) == req_slot_starts.size(0) && req_kv_starts.size(0) >= 2 &&
            req_kv_starts.is_contiguous() && req_slot_starts.is_contiguous() && dcp_size >= 1,
        "invalid fp4 deinterleave params");
    if (num_rows == 0) return;
    const int B = static_cast<int>(req_kv_starts.size(0) - 1);
    const uint32_t blocks = static_cast<uint32_t>((num_rows + 63) / 64);
    const bool is_pow2 = (dcp_size & (dcp_size - 1)) == 0;
    if (is_pow2) {
      int shift = 0;
      for (int64_t t = dcp_size; t > 1; t >>= 1) ++shift;
      LaunchKernel(blocks, 256, out.device())(
          k::dcp_fp4_index_k_deinterleave_kernel<true>,
          static_cast<const uint8_t*>(gathered.data_ptr()),
          static_cast<const int32_t*>(req_kv_starts.data_ptr()),
          static_cast<const int32_t*>(req_slot_starts.data_ptr()),
          static_cast<uint8_t*>(out.data_ptr()),
          B,
          static_cast<int>(num_rows),
          static_cast<int>(num_slots),
          static_cast<int>(dcp_size),
          static_cast<int>(dcp_size - 1),
          shift);
    } else {
      LaunchKernel(blocks, 256, out.device())(
          k::dcp_fp4_index_k_deinterleave_kernel<false>,
          static_cast<const uint8_t*>(gathered.data_ptr()),
          static_cast<const int32_t*>(req_kv_starts.data_ptr()),
          static_cast<const int32_t*>(req_slot_starts.data_ptr()),
          static_cast<uint8_t*>(out.data_ptr()),
          B,
          static_cast<int>(num_rows),
          static_cast<int>(num_slots),
          static_cast<int>(dcp_size),
          0,
          0);
    }
  }

  static void cyclic_pack_indexer_inputs(
      const tvm::ffi::TensorView q_in,
      const tvm::ffi::TensorView w_in,
      const tvm::ffi::TensorView ks_in,
      const tvm::ffi::TensorView ke_in,
      const tvm::ffi::TensorView seq_in,
      const tvm::ffi::TensorView off_in,
      const tvm::ffi::TensorView q_out,
      const tvm::ffi::TensorView w_out,
      const tvm::ffi::TensorView ks_out,
      const tvm::ffi::TensorView ke_out,
      const tvm::ffi::TensorView seq_out,
      const tvm::ffi::TensorView off_out,
      const int64_t world,
      const int64_t rank,
      const int64_t tile) {
    using namespace host;
    namespace k = dcp_prefill_gather_hip;
    const int64_t my_rows = q_out.size(0);
    const int64_t q_row_bytes = q_out.size(1);
    const int64_t w_cols = w_out.size(1);
    RuntimeCheck(
        q_in.ndim() == 2 && q_out.ndim() == 2 && q_in.size(1) == q_row_bytes &&
            (q_row_bytes & 15) == 0 && q_in.is_contiguous() && q_out.is_contiguous(),
        "q_in/q_out [rows, q_row_bytes] contiguous uint8, row bytes multiple of 16");
    RuntimeCheck(
        w_in.ndim() == 2 && w_out.ndim() == 2 && w_in.size(1) == w_cols &&
            w_out.size(0) == my_rows && w_in.is_contiguous() && w_out.is_contiguous(),
        "w_in/w_out [rows, w_cols] contiguous float32");
    RuntimeCheck(
        ks_in.is_contiguous() && ke_in.is_contiguous() && seq_in.is_contiguous() &&
            off_in.is_contiguous() && ks_out.is_contiguous() && ke_out.is_contiguous() &&
            seq_out.is_contiguous() && off_out.is_contiguous(),
        "ks/ke/seq/off must be contiguous int32");
    RuntimeCheck(world >= 1 && rank >= 0 && rank < world && tile >= 1, "invalid cyclic params");
    if (my_rows == 0) return;
    LaunchKernel(static_cast<uint32_t>(my_rows), 256, q_out.device())(
        k::dcp_cyclic_pack_indexer_inputs_kernel,
        static_cast<const uint8_t*>(q_in.data_ptr()),
        static_cast<const float*>(w_in.data_ptr()),
        static_cast<const int32_t*>(ks_in.data_ptr()),
        static_cast<const int32_t*>(ke_in.data_ptr()),
        static_cast<const int32_t*>(seq_in.data_ptr()),
        static_cast<const int32_t*>(off_in.data_ptr()),
        static_cast<uint8_t*>(q_out.data_ptr()),
        static_cast<float*>(w_out.data_ptr()),
        static_cast<int32_t*>(ks_out.data_ptr()),
        static_cast<int32_t*>(ke_out.data_ptr()),
        static_cast<int32_t*>(seq_out.data_ptr()),
        static_cast<int32_t*>(off_out.data_ptr()),
        static_cast<int>(q_row_bytes),
        static_cast<int>(w_cols),
        static_cast<int>(world),
        static_cast<int>(rank),
        static_cast<int>(tile));
  }

  static void cyclic_pack_fp4_indexer_inputs(
      const tvm::ffi::TensorView qp_in,
      const tvm::ffi::TensorView qs_in,
      const tvm::ffi::TensorView w_in,
      const tvm::ffi::TensorView ks_in,
      const tvm::ffi::TensorView ke_in,
      const tvm::ffi::TensorView seq_in,
      const tvm::ffi::TensorView off_in,
      const tvm::ffi::TensorView qp_out,
      const tvm::ffi::TensorView qs_out,
      const tvm::ffi::TensorView w_out,
      const tvm::ffi::TensorView ks_out,
      const tvm::ffi::TensorView ke_out,
      const tvm::ffi::TensorView seq_out,
      const tvm::ffi::TensorView off_out,
      const int64_t world,
      const int64_t rank,
      const int64_t tile) {
    using namespace host;
    namespace k = dcp_prefill_gather_hip;
    const int64_t my_rows = qp_out.size(0);
    const int64_t qp_row_bytes = qp_out.size(1);
    const int64_t qs_row_bytes = qs_out.size(1);
    const int64_t w_row_bytes = w_out.size(1);
    RuntimeCheck(
        qp_in.ndim() == 2 && qp_out.ndim() == 2 && qp_in.size(1) == qp_row_bytes &&
            (qp_row_bytes & 15) == 0 && qp_in.is_contiguous() && qp_out.is_contiguous(),
        "qp_in/qp_out [rows, qp_row_bytes] contiguous uint8, row bytes multiple of 16");
    RuntimeCheck(
        qs_in.ndim() == 2 && qs_out.ndim() == 2 && qs_in.size(1) == qs_row_bytes &&
            qs_out.size(0) == my_rows && (qs_row_bytes & 15) == 0 &&
            qs_in.is_contiguous() && qs_out.is_contiguous(),
        "qs_in/qs_out [rows, qs_row_bytes] contiguous uint8, row bytes multiple of 16");
    RuntimeCheck(
        w_in.ndim() == 2 && w_out.ndim() == 2 && w_in.size(1) == w_row_bytes &&
            w_out.size(0) == my_rows && (w_row_bytes & 15) == 0 &&
            w_in.is_contiguous() && w_out.is_contiguous(),
        "w_in/w_out [rows, w_row_bytes] contiguous uint8, row bytes multiple of 16");
    RuntimeCheck(
        ks_in.is_contiguous() && ke_in.is_contiguous() && seq_in.is_contiguous() &&
            off_in.is_contiguous() && ks_out.is_contiguous() && ke_out.is_contiguous() &&
            seq_out.is_contiguous() && off_out.is_contiguous(),
        "ks/ke/seq/off must be contiguous int32");
    RuntimeCheck(world >= 1 && rank >= 0 && rank < world && tile >= 1, "invalid cyclic params");
    if (my_rows == 0) return;
    LaunchKernel(static_cast<uint32_t>(my_rows), 256, qp_out.device())(
        k::dcp_cyclic_pack_fp4_indexer_inputs_kernel,
        static_cast<const uint8_t*>(qp_in.data_ptr()),
        static_cast<const uint8_t*>(qs_in.data_ptr()),
        static_cast<const uint8_t*>(w_in.data_ptr()),
        static_cast<const int32_t*>(ks_in.data_ptr()),
        static_cast<const int32_t*>(ke_in.data_ptr()),
        static_cast<const int32_t*>(seq_in.data_ptr()),
        static_cast<const int32_t*>(off_in.data_ptr()),
        static_cast<uint8_t*>(qp_out.data_ptr()),
        static_cast<uint8_t*>(qs_out.data_ptr()),
        static_cast<uint8_t*>(w_out.data_ptr()),
        static_cast<int32_t*>(ks_out.data_ptr()),
        static_cast<int32_t*>(ke_out.data_ptr()),
        static_cast<int32_t*>(seq_out.data_ptr()),
        static_cast<int32_t*>(off_out.data_ptr()),
        static_cast<int>(qp_row_bytes),
        static_cast<int>(qs_row_bytes),
        static_cast<int>(w_row_bytes),
        static_cast<int>(world),
        static_cast<int>(rank),
        static_cast<int>(tile));
  }

  static void cyclic_unshuffle_topk(
      const tvm::ffi::TensorView gathered,
      const tvm::ffi::TensorView out,
      const int64_t world,
      const int64_t row_per,
      const int64_t tile) {
    using namespace host;
    namespace k = dcp_prefill_gather_hip;
    const int64_t q_offset = out.size(0);
    const int64_t topk = out.size(1);
    RuntimeCheck(
        gathered.ndim() == 2 && out.ndim() == 2 && gathered.size(1) == topk &&
            gathered.size(0) >= world * row_per && gathered.is_contiguous() && out.is_contiguous(),
        "gathered [world*row_per, topk] and out [q_offset, topk] contiguous int32");
    RuntimeCheck(world >= 1 && row_per >= 1 && tile >= 1, "invalid cyclic unshuffle params");
    if (q_offset == 0) return;
    LaunchKernel(static_cast<uint32_t>(q_offset), 256, out.device())(
        k::dcp_cyclic_unshuffle_topk_kernel,
        static_cast<const int32_t*>(gathered.data_ptr()),
        static_cast<int32_t*>(out.data_ptr()),
        static_cast<int>(topk),
        static_cast<int>(world),
        static_cast<int>(row_per),
        static_cast<int>(tile));
  }
};

}  // namespace sglang
