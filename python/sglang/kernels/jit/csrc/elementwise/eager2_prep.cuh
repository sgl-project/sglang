#include <sgl_kernel/tensor.h>  // For SymbolicDevice
#include <sgl_kernel/utils.h>   // For CHECK_HOST, div_ceil

#include <sgl_kernel/utils.cuh>  // For LaunchKernel

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

/// SGLANG_Q38_EAGER2_R1/R2/R3 (EAGER2, eager/README.md stage 2): one launch for an eager region's graph-input
/// field copies, its QSA graph metadata (modes 0/1/2 of qsa/graph_metadata.py, the draft extend layout included)
/// and the mamba replay state indices. Every output is written with the integer results of the kernels it replaces;
/// metadata inputs that the copies write in the same launch are read from the copies' sources ("views").

constexpr int32_t kE2MaxCopy = 20;
constexpr int32_t kE2MaxQsa = 4;
constexpr int32_t kE2Block = 128;
constexpr int32_t kE2PagesPerThread = 4;
constexpr int64_t kE2CopyEntries = 7;
constexpr int64_t kE2ViewEntries = 5;
constexpr int64_t kE2QsaEntries = 3 * kE2ViewEntries + 9 + 3 + 10;
constexpr int64_t kE2MambaEntries = kE2ViewEntries + 7;
constexpr int64_t kE2DescEntries = 3 + kE2MaxCopy * kE2CopyEntries + kE2MaxQsa * kE2QsaEntries + kE2MambaEntries;
// Per-field block cap of the copy part (as small_field_copy's vec launch).
constexpr int64_t kE2CopyMaxBlocks = 128;

enum E2Kind : int32_t {
  kE2Copy8 = 0,
  kE2Copy16 = 1,
  kE2Copy32 = 2,
  kE2Copy64 = 3,
  kE2Int32ToInt64 = 4,
  kE2Int64ToInt32 = 5,
  kE2Copy128 = 6,
};

/// value(i) = i < n_src ? src[i] cast to the buffer's width : buf[i]
struct E2View {
  const void* src;
  const void* buf;
  int64_t n_src;
  int32_t src_is64;
  int32_t buf_is64;
};

struct E2Qsa {
  E2View seq, req, ext;
  int32_t* row_seq;
  int32_t* row_req;
  int32_t* row_prefix;
  int32_t* comp_lens;
  int32_t* write_locs;
  int32_t* page_table;
  int32_t* logical;
  int64_t* state_slots;
  int32_t* ring_locs;
  const void* r2t;
  int64_t r2t_is64;
  int64_t r2t_stride;
  int32_t mode, rows, bs, num_padding, extend_len, seq_offset, max_pages, ratio, full_page, ring;
  int32_t n_pb, block_start;
};

struct E2Mamba {
  E2View req;
  void* req_buf;
  int32_t req_buf_is64;
  const int32_t* map;
  const int64_t* v2p;
  int32_t* out;
  int32_t valid_bs, total_bs;
};

struct E2Params {
  const void* src[kE2MaxCopy];
  void* dst[kE2MaxCopy];
  int64_t rows[kE2MaxCopy];
  int64_t cols[kE2MaxCopy];
  int64_t src_row_stride[kE2MaxCopy];
  int64_t dst_row_stride[kE2MaxCopy];
  int32_t kind[kE2MaxCopy];
  int32_t block_start[kE2MaxCopy + 1];
  int32_t num_copy;
  int32_t num_qsa;
  int32_t has_mamba;
  E2Qsa qsa[kE2MaxQsa];
  E2Mamba mamba;
};

SGL_DEVICE int64_t e2_ld(const void* p, int64_t i, int32_t is64) {
  return is64 ? static_cast<const int64_t*>(p)[i] : static_cast<int64_t>(static_cast<const int32_t*>(p)[i]);
}

/// The element as the copy's destination buffer holds it, sign-extended to int64.
SGL_DEVICE int64_t e2_view(const E2View& v, int64_t i) {
  if (i < v.n_src) {
    const int64_t x = e2_ld(v.src, i, v.src_is64);
    return v.buf_is64 ? x : static_cast<int64_t>(static_cast<int32_t>(x));
  }
  return e2_ld(v.buf, i, v.buf_is64);
}

SGL_DEVICE void e2_copy(const E2Params& p, int32_t block) {
  int32_t field = 0;
  while (field + 1 < p.num_copy && block >= p.block_start[field + 1]) {
    ++field;
  }
  const int64_t rows = p.rows[field];
  const int64_t cols = p.cols[field];
  const int64_t n = rows * cols;
  const int64_t src_stride = p.src_row_stride[field];
  const int64_t dst_stride = p.dst_row_stride[field];
  const int32_t kind = p.kind[field];
  const int64_t stride = static_cast<int64_t>(p.block_start[field + 1] - p.block_start[field]) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(block - p.block_start[field]) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const int64_t row = rows == 1 ? 0 : i / cols;
    const int64_t col = i - row * cols;
    const int64_t s = row * src_stride + col;
    const int64_t d = row * dst_stride + col;
    switch (kind) {
      case kE2Copy8:
        static_cast<uint8_t*>(p.dst[field])[d] = static_cast<const uint8_t*>(p.src[field])[s];
        break;
      case kE2Copy16:
        static_cast<uint16_t*>(p.dst[field])[d] = static_cast<const uint16_t*>(p.src[field])[s];
        break;
      case kE2Copy32:
        static_cast<uint32_t*>(p.dst[field])[d] = static_cast<const uint32_t*>(p.src[field])[s];
        break;
      case kE2Copy64:
        static_cast<uint64_t*>(p.dst[field])[d] = static_cast<const uint64_t*>(p.src[field])[s];
        break;
      case kE2Int32ToInt64:
        static_cast<int64_t*>(p.dst[field])[d] = static_cast<int64_t>(static_cast<const int32_t*>(p.src[field])[s]);
        break;
      case kE2Int64ToInt32:
        static_cast<int32_t*>(p.dst[field])[d] = static_cast<int32_t>(static_cast<const int64_t*>(p.src[field])[s]);
        break;
      case kE2Copy128:
        static_cast<uint4*>(p.dst[field])[d] = static_cast<const uint4*>(p.src[field])[s];
        break;
      default:
        break;
    }
  }
}

/// qsa/graph_metadata.py: _qsa_graph_layout_kernel (mode 2) + _qsa_graph_row_metadata_kernel, one CTA per
/// (row, 128-page block). Triton's signed // and % truncate like C++'s.
SGL_DEVICE void e2_qsa(const E2Qsa& q, int32_t local) {
  const int32_t row = local / q.n_pb;
  const int32_t pb = local - row * q.n_pb;
  __shared__ int32_t s_seq, s_req32, s_prefix, s_hit;
  int32_t seq_len = 0;
  int64_t req = 0;
  if (q.mode == 0 || q.mode == 1) {
    const int32_t req_row = q.mode == 0 ? row : row / q.extend_len;
    const bool real = req_row < q.bs - q.num_padding;
    const int32_t base = real ? static_cast<int32_t>(e2_view(q.seq, req_row)) : 0;
    req = real ? e2_view(q.req, req_row) : 0;
    int32_t prefix;
    if (q.mode == 0) {
      seq_len = real ? base + q.seq_offset : 1;
      prefix = seq_len - 1 > 0 ? seq_len - 1 : 0;
    } else {
      seq_len = real ? base + row % q.extend_len + 1 : 1;
      prefix = real ? base : 0;
    }
    if (pb == 0 && threadIdx.x == 0) {
      q.row_seq[row] = seq_len;
      q.row_req[row] = static_cast<int32_t>(req);
      q.row_prefix[row] = prefix;
    }
  } else {
    // mode 2: the layout kernel's rows. Request j owns rows [off_j, off_j + e_j), e_j = extend_lens[j] for the
    // real requests (0 for padding); rows past the real ones are dummies (seq 1, prefix 0, request slot 0).
    // Warp 0 scans the extend lengths 32 requests at a time with shuffles; one block barrier publishes the row.
    const int32_t real_reqs = q.bs - q.num_padding;
    if (threadIdx.x < 32) {
      const int32_t lane = static_cast<int32_t>(threadIdx.x);
      if (lane == 0) s_hit = 0;
      __syncwarp();
      int32_t carry = 0;
      for (int32_t base_j = 0; base_j < q.bs; base_j += 32) {
        const int32_t j = base_j + lane;
        const bool live = j < q.bs && j < real_reqs;
        // one round of loads: the extend length, base length and slot of this lane's request
        const int32_t e = live ? static_cast<int32_t>(e2_view(q.ext, j)) : 0;
        const int32_t base = live ? static_cast<int32_t>(e2_view(q.seq, j)) : 0;
        const int32_t slot = live ? static_cast<int32_t>(e2_view(q.req, j)) : 0;
        int32_t incl = e;
        for (int32_t d = 1; d < 32; d <<= 1) {
          const int32_t up = __shfl_up_sync(0xffffffffu, incl, d);
          if (lane >= d) incl += up;
        }
        const int32_t off = carry + incl - e;
        if (live && e > 0 && row >= off && row < off + e) {
          const int32_t prefix = base - e > 0 ? base - e : 0;
          const int32_t sl = prefix + 1 + (row - off);
          s_seq = sl < base ? sl : base;
          s_prefix = prefix;
          // the layout kernel stores the slot as int32; the row kernel reloads it and widens
          s_req32 = slot;
          s_hit = 1;
        }
        carry += __shfl_sync(0xffffffffu, incl, 31);
      }
      __syncwarp();
      if (lane == 0 && !s_hit) {
        s_seq = 1;
        s_prefix = 0;
        s_req32 = 0;
      }
    }
    __syncthreads();
    seq_len = s_seq;
    req = static_cast<int64_t>(s_req32);
    if (pb == 0 && threadIdx.x == 0) {
      q.row_seq[row] = seq_len;
      q.row_prefix[row] = s_prefix;
      q.row_req[row] = s_req32;
    }
  }
  const int64_t token_row = req * q.r2t_stride;
  if (pb == 0 && threadIdx.x == 0) {
    const int32_t current = seq_len - 1 > 0 ? seq_len - 1 : 0;
    const int32_t last_loc = static_cast<int32_t>(e2_ld(q.r2t, token_row + current, static_cast<int32_t>(q.r2t_is64)));
    q.comp_lens[row] = seq_len / q.ratio;
    const bool boundary = (seq_len > 0) && (seq_len % q.ratio == 0);
    q.write_locs[row] = boundary ? last_loc / q.ratio : 0;
    q.logical[row] = current;
    q.state_slots[row] = req * q.ring + static_cast<int64_t>(current % q.ring);
    const int64_t ring_base = static_cast<int64_t>(row) * q.ratio;
    for (int32_t k = 0; k < q.ratio; ++k) {
      const int32_t m = current - (q.ratio - 1 - k);
      const int32_t member = m > 0 ? m : 0;
      const int64_t slot = req * q.ring + static_cast<int64_t>(member % q.ring);
      q.ring_locs[ring_base + k] = static_cast<int32_t>(slot);
    }
  }
  const int32_t row_width_pages = static_cast<int32_t>(q.r2t_stride / q.full_page);
  const int32_t limit = q.max_pages < row_width_pages ? q.max_pages : row_width_pages;
  // kE2PagesPerThread independent loads in flight per thread (fewer CTAs per row, same entries)
  int32_t loc[kE2PagesPerThread];
#pragma unroll
  for (int32_t k = 0; k < kE2PagesPerThread; ++k) {
    const int32_t idx = (pb * kE2PagesPerThread + k) * kE2Block + static_cast<int32_t>(threadIdx.x);
    loc[k] = idx < limit ? static_cast<int32_t>(e2_ld(
                               q.r2t, token_row + static_cast<int64_t>(idx * q.full_page),
                               static_cast<int32_t>(q.r2t_is64)))
                         : 0;
  }
#pragma unroll
  for (int32_t k = 0; k < kE2PagesPerThread; ++k) {
    const int32_t idx = (pb * kE2PagesPerThread + k) * kE2Block + static_cast<int32_t>(threadIdx.x);
    if (idx < limit) {
      const int32_t page = loc[k] / q.full_page;
      q.page_table[static_cast<int64_t>(row) * q.max_pages + idx] = page > 0 ? page : 0;
    }
  }
}

/// mamba_state_indices_triton.py: _fused_replay_state_indices_kernel (one CTA, rows strided by the block).
SGL_DEVICE void e2_mamba(const E2Mamba& m) {
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < m.total_bs; i += blockDim.x) {
    const bool valid = i < m.valid_bs;
    int32_t out = -1;
    if (valid) {
      const int64_t req = e2_view(m.req, i);
      int64_t idx = static_cast<int64_t>(m.map[req]);
      if (m.v2p != nullptr) idx = m.v2p[idx];
      out = static_cast<int32_t>(idx);
    } else {
      if (m.req_buf_is64) {
        static_cast<int64_t*>(m.req_buf)[i] = 0;
      } else {
        static_cast<int32_t*>(m.req_buf)[i] = 0;
      }
    }
    m.out[i] = out;
  }
}

__global__ void eager2_prep_kernel(const __grid_constant__ E2Params p) {
  int32_t block = static_cast<int32_t>(blockIdx.x);
  // block 0 is the mamba job when present: its three dependent loads are the longest chain, so it starts first
  if (p.has_mamba) {
    if (block == 0) {
      e2_mamba(p.mamba);
      return;
    }
    --block;
  }
  const int32_t copy_end = p.block_start[p.num_copy];
  if (block < copy_end) {
    e2_copy(p, block);
    return;
  }
  for (int32_t s = 0; s < p.num_qsa; ++s) {
    const E2Qsa& q = p.qsa[s];
    if (block >= q.block_start && block < q.block_start + q.rows * q.n_pb) {
      e2_qsa(q, block - q.block_start);
      return;
    }
  }
}

struct Eager2Prep {
  /// \param anchor Any CUDA tensor on the target device; selects the device and its stream.
  /// \param desc Host int64 descriptor of kE2DescEntries entries (layout: eager2_prep.py).
  /// \return 0 after launching; 1 without launching when two copy fields overlap.
  static int64_t run(tvm::ffi::TensorView anchor, tvm::ffi::TensorView desc) {
    using namespace host;
    CHECK_HOST(
        desc.device().device_type == kDLCPU && is_type<int64_t>(desc.dtype()) && desc.ndim() == 1 &&
        desc.size(0) == kE2DescEntries && desc.stride(0) == 1)
        << "descriptor must be a contiguous host int64 vector of " << kE2DescEntries;
    const int64_t* d = static_cast<const int64_t*>(desc.data_ptr());
    SymbolicDevice device_;
    device_.set_options<kDLCUDA, kDLROCM>();
    device_.verify(anchor.device());

    E2Params p{};
    const int64_t n_copy = d[0];
    const int64_t n_qsa = d[1];
    CHECK_HOST(n_copy >= 0 && n_copy <= kE2MaxCopy && n_qsa >= 0 && n_qsa <= kE2MaxQsa) << "bad counts";
    p.has_mamba = static_cast<int32_t>(d[2] != 0);

    // copy part: small_field_copy's validation, overlap refusal and vectorization
    uintptr_t sb[kE2MaxCopy], se[kE2MaxCopy], db[kE2MaxCopy], de[kE2MaxCopy];
    int32_t nf = 0;
    const int64_t* c = d + 3;
    for (int64_t f = 0; f < n_copy; ++f, c += kE2CopyEntries) {
      const auto src = static_cast<uintptr_t>(c[0]);
      const auto dst = static_cast<uintptr_t>(c[1]);
      const int64_t rows = c[2], cols = c[3], ss = c[4], ds = c[5];
      const auto kind = static_cast<int32_t>(c[6]);
      CHECK_HOST(kind >= kE2Copy8 && kind <= kE2Int64ToInt32) << "bad kind " << kind;
      CHECK_HOST(rows >= 0 && cols >= 0) << "bad shape";
      if (rows == 0 || cols == 0) continue;
      const bool raw = kind <= kE2Copy64;
      if (raw && src == dst && ss == ds) continue;
      const int64_t src_size = kind == kE2Int64ToInt32 ? 8 : kind == kE2Int32ToInt64 ? 4 : (int64_t{1} << kind);
      const int64_t dst_size = kind == kE2Int32ToInt64 ? 8 : kind == kE2Int64ToInt32 ? 4 : (int64_t{1} << kind);
      const int32_t i = nf++;
      p.src[i] = reinterpret_cast<const void*>(src);
      p.dst[i] = reinterpret_cast<void*>(dst);
      p.rows[i] = rows;
      p.cols[i] = cols;
      p.src_row_stride[i] = ss;
      p.dst_row_stride[i] = ds;
      p.kind[i] = kind;
      sb[i] = src;
      se[i] = src + static_cast<uintptr_t>(((rows - 1) * ss + cols) * src_size);
      db[i] = dst;
      de[i] = dst + static_cast<uintptr_t>(((rows - 1) * ds + cols) * dst_size);
    }
    for (int32_t i = 0; i < nf; ++i) {
      for (int32_t j = 0; j < nf; ++j) {
        if (i != j && db[i] < se[j] && sb[j] < de[i]) return 1;
        if (i < j && db[i] < de[j] && db[j] < de[i]) return 1;
      }
      if (db[i] < se[i] && sb[i] < de[i]) return 1;
    }
    p.num_copy = nf;
    p.block_start[0] = 0;
    for (int32_t i = 0; i < nf; ++i) {
      vectorize(p, i, p.kind[i] <= kE2Copy64 ? (int64_t{1} << p.kind[i]) : 0);
      const int64_t blocks = div_ceil(p.rows[i] * p.cols[i], int64_t{kE2Block});
      p.block_start[i + 1] =
          p.block_start[i] + static_cast<int32_t>(blocks < kE2CopyMaxBlocks ? blocks : kE2CopyMaxBlocks);
    }
    int32_t next = p.block_start[nf];

    const int64_t* q = d + 3 + kE2MaxCopy * kE2CopyEntries;
    int32_t nq = 0;
    for (int64_t s = 0; s < n_qsa; ++s, q += kE2QsaEntries) {
      E2Qsa& j = p.qsa[nq];
      view(j.seq, q + 0);
      view(j.req, q + kE2ViewEntries);
      view(j.ext, q + 2 * kE2ViewEntries);
      const int64_t* o = q + 3 * kE2ViewEntries;
      j.row_seq = reinterpret_cast<int32_t*>(o[0]);
      j.row_req = reinterpret_cast<int32_t*>(o[1]);
      j.row_prefix = reinterpret_cast<int32_t*>(o[2]);
      j.comp_lens = reinterpret_cast<int32_t*>(o[3]);
      j.write_locs = reinterpret_cast<int32_t*>(o[4]);
      j.page_table = reinterpret_cast<int32_t*>(o[5]);
      j.logical = reinterpret_cast<int32_t*>(o[6]);
      j.state_slots = reinterpret_cast<int64_t*>(o[7]);
      j.ring_locs = reinterpret_cast<int32_t*>(o[8]);
      const int64_t* r = o + 9;
      j.r2t = reinterpret_cast<const void*>(r[0]);
      j.r2t_is64 = r[1];
      j.r2t_stride = r[2];
      const int64_t* k = r + 3;
      j.mode = static_cast<int32_t>(k[0]);
      j.rows = static_cast<int32_t>(k[1]);
      j.bs = static_cast<int32_t>(k[2]);
      j.num_padding = static_cast<int32_t>(k[3]);
      j.extend_len = static_cast<int32_t>(k[4]);
      j.seq_offset = static_cast<int32_t>(k[5]);
      j.max_pages = static_cast<int32_t>(k[6]);
      j.ratio = static_cast<int32_t>(k[7]);
      j.full_page = static_cast<int32_t>(k[8]);
      j.ring = static_cast<int32_t>(k[9]);
      CHECK_HOST(j.mode >= 0 && j.mode <= 2 && j.ratio > 0 && j.full_page > 0 && j.ring > 0 && j.max_pages > 0)
          << "bad qsa job";
      CHECK_HOST(j.mode != 1 || j.extend_len > 0) << "mode 1 needs extend_len";
      if (j.rows <= 0) continue;
      j.n_pb = static_cast<int32_t>(div_ceil(int64_t{j.max_pages}, int64_t{kE2Block} * kE2PagesPerThread));
      j.block_start = next;
      next += j.rows * j.n_pb;
      ++nq;
    }
    p.num_qsa = nq;
    if (p.has_mamba) {
      const int64_t* m = d + 3 + kE2MaxCopy * kE2CopyEntries + kE2MaxQsa * kE2QsaEntries;
      view(p.mamba.req, m);
      const int64_t* x = m + kE2ViewEntries;
      p.mamba.req_buf = reinterpret_cast<void*>(x[0]);
      p.mamba.req_buf_is64 = static_cast<int32_t>(x[1]);
      p.mamba.map = reinterpret_cast<const int32_t*>(x[2]);
      p.mamba.v2p = reinterpret_cast<const int64_t*>(x[3]);
      p.mamba.out = reinterpret_cast<int32_t*>(x[4]);
      p.mamba.valid_bs = static_cast<int32_t>(x[5]);
      p.mamba.total_bs = static_cast<int32_t>(x[6]);
      next += 1;  // grid block 0
    }
    if (next == 0) return 0;
    LaunchKernel(dim3(static_cast<uint32_t>(next)), static_cast<uint32_t>(kE2Block), device_.unwrap())(
        eager2_prep_kernel, p);
    return 0;
  }

 private:
  static void view(E2View& v, const int64_t* e) {
    v.src = reinterpret_cast<const void*>(e[0]);
    v.buf = reinterpret_cast<const void*>(e[1]);
    v.n_src = e[2];
    v.src_is64 = static_cast<int32_t>(e[3]);
    v.buf_is64 = static_cast<int32_t>(e[4]);
  }

  /// small_field_copy.cuh's vectorize(): a contiguous field becomes one row, and an aligned raw field moves in
  /// 16-byte units.
  static void vectorize(E2Params& p, int32_t i, int64_t elem_size) {
    if (p.rows[i] > 1 && p.src_row_stride[i] == p.cols[i] && p.dst_row_stride[i] == p.cols[i]) {
      p.cols[i] *= p.rows[i];
      p.rows[i] = 1;
      p.src_row_stride[i] = p.dst_row_stride[i] = p.cols[i];
    }
    if (p.kind[i] > kE2Copy64) return;
    const int64_t row_bytes = p.cols[i] * elem_size;
    const int64_t src_bytes = p.src_row_stride[i] * elem_size;
    const int64_t dst_bytes = p.dst_row_stride[i] * elem_size;
    const bool aligned = row_bytes % 16 == 0 && reinterpret_cast<uintptr_t>(p.src[i]) % 16 == 0 &&
                         reinterpret_cast<uintptr_t>(p.dst[i]) % 16 == 0 &&
                         (p.rows[i] == 1 || (src_bytes % 16 == 0 && dst_bytes % 16 == 0));
    if (!aligned) return;
    p.kind[i] = kE2Copy128;
    p.cols[i] = row_bytes / 16;
    p.src_row_stride[i] = p.rows[i] == 1 ? p.cols[i] : src_bytes / 16;
    p.dst_row_stride[i] = p.rows[i] == 1 ? p.cols[i] : dst_bytes / 16;
  }
};

}  // namespace sglang
