// The scorer kernel of qsa_filtered_topk.hip, included once per mode: QSA_FTK_SCORER_NAME is the kernel's name and
// QSA_FTK_SCORER_MODE its mode. Two plain kernels rather than one template: hipModuleGetFunction looks kernels up by
// their unmangled names, and the same body as a template inlined into a wrapper kernel compiles to different code.
//
// One block = 32 rows x 4 heads (128 MFMA rows) against 64-key tiles of the union of its rows' key ranges; the tiles
// are split over gridDim.y. Wave w, lane group g (16 lanes) owns row bx * 32 + w * 4 + g.
//   MODE 0: stores the score of every S-th key (absolute key index a multiple of S) of each row into Slog,
//           row-relative.
//   MODE 1 (S = 1): appends every key scoring >= Thr[row] to Cand (column, score bits), in key order, and the count to
//           Cnt; a split writes at most `cap` candidates but counts all of them.
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(1, 512))) QSA_FTK_SCORER_NAME(
    const int* __restrict__ Starts,
    const int* __restrict__ Ends,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ Q,
    int keys,
    int rows,
    int key_splits,
    int S,
    float* __restrict__ Slog,
    int ws,
    const float* __restrict__ Thr,
    int* __restrict__ Cnt,
    int2* __restrict__ Cand,
    int cap) {
  constexpr int MODE = QSA_FTK_SCORER_MODE;
  constexpr int MT = 1;  // 32-row query tiles per block
  constexpr int RB = 32 * MT;
  __attribute__((shared)) __attribute__((aligned(1024))) uint16_t q_shared[MT * 128 * 128];
  const int bx = blockIdx.x, by = blockIdx.y;
  // The union of the block's rows' key ranges, in units of S keys, cut into
  // 64-unit tiles that the key splits share.
  int start_min = 2147483647, end_max = -2147483648;
  for (int qi = 0; qi < RB; ++qi) {
    int r = bx * RB + qi;
    if (r < rows) {
      start_min = min(start_min, min(Starts[r], keys));
      end_max = max(end_max, min(Ends[r], keys));
    }
  }
  const int m_lo = cdiv(start_min, S);
  const int m_hi = cdiv(end_max, S);
  const int num_tiles = max(m_hi - m_lo + 63, 0) >> 6;
  const int tps = (num_tiles + key_splits - 1) / key_splits;
  const int tile_begin = by * tps;
  const int tile_count = max(min(num_tiles - tile_begin, tps), 0);
  if (tile_count <= 0) {
    if (MODE == 1 && ((int)threadIdx.x) < RB && bx * RB + ((int)threadIdx.x) < rows)
      Cnt[(int64_t)(bx * RB + ((int)threadIdx.x)) * key_splits + by] = 0;
    return;
  }
  // Stage the block's 128 query vectors (32 rows x 4 heads) in LDS.
#pragma unroll
  for (int h = 0; h < MT; ++h) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint4 v = make_uint4(0, 0, 0, 0);
      if ((bx * RB * 4 + h * 128 + i * 32 + (((int)threadIdx.x) >> 4)) < rows * 4)
        v = *(const uint4*)(Q + ((int64_t)bx * RB * 512 + (int64_t)h * 16384 + (int64_t)i * 4096 +
                                 (int64_t)((int)threadIdx.x) * 8));
      *(uint4*)(q_shared + h * 16384 + tile_store_off(((int)threadIdx.x), i, 8192)) = v;
    }
  }
  const int w = ((int)threadIdx.x) >> 6, g = (((int)threadIdx.x) & 63) >> 4;
  int my_row[MT], my_end[MT], my_ms[MT], run[MT];
  bool row_ok[MT];
  float my_thr[MT];
  float* slog_row[MT];
  int2* cand_row[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    my_row[m] = bx * RB + (MT * w + m) * 4 + g;
    row_ok[m] = my_row[m] < rows;
    const int st = row_ok[m] ? Starts[my_row[m]] : 0;
    my_end[m] = row_ok[m] ? min(Ends[my_row[m]], keys) : 0;  // keys past the last one do not exist
    my_ms[m] = cdiv(st, S);
    my_thr[m] = (MODE == 1 && row_ok[m]) ? Thr[my_row[m]] : 3.0e38f;
    slog_row[m] = Slog + (int64_t)my_row[m] * ws;
    cand_row[m] = Cand + ((int64_t)my_row[m] * key_splits + by) * cap;
    run[m] = 0;
  }
  __syncthreads();
  // Each lane keeps its MFMA A operand (its row's query dims) in registers.
  bf16x8 qb[MT][4];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int t = MT * w + m;
#pragma unroll
    for (int kj = 0; kj < 4; ++kj) {
      const int k = 32 * kj + 8 * g;
      qb[m][kj] = *(const bf16x8*)(q_shared + (t >> 3) * 16384 +
                                   (((k >> 6) * 8192) + ((t & 7) * 1024) + ((((int)threadIdx.x) & 15) * 64) +
                                    ((((k >> 3) & 7) ^ (((int)threadIdx.x) & 7)) * 8)));
    }
  }
  __syncthreads();
  // Key tiles are double-buffered through the same LDS: the next tile's global
  // loads overlap this tile's MFMAs.
  uint4 kv[2];
  auto load_tile = [&](int t) {
    const int m_base = m_lo + (tile_begin + t) * 64;
#pragma unroll
    for (int i_1 = 0; i_1 < 2; ++i_1) {
      const int key = (m_base + i_1 * 32 + (((int)threadIdx.x) >> 4)) * S;
      kv[i_1] = (key < keys && key >= 0)
                    ? *(const uint4*)(K + ((int64_t)key * 128 + (int64_t)(((int)threadIdx.x) & 15) * 8))
                    : make_uint4(0, 0, 0, 0);
    }
  };
  load_tile(0);
  for (int ti = 0; ti < tile_count; ++ti) {
    uint16_t* const k_shared = q_shared + (ti & 1) * 8192;
#pragma unroll
    for (int i_1 = 0; i_1 < 2; ++i_1)
      *(uint4*)(k_shared + k_lds_off(i_1)) = kv[i_1];
    __syncthreads();
    if (ti + 1 < tile_count) load_tile(ti + 1);
    f32x4 acc[MT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        acc[m][i] = (f32x4){0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kj = 0; kj < 4; ++kj) {
      const int k = 32 * kj + 8 * g;
      bf16x8 a[4];
#pragma unroll
      for (int i_3 = 0; i_3 < 4; ++i_3)
        a[i_3] = *(const bf16x8*)(k_shared + (((k >> 6) * 4096) + (i_3 * 1024) + ((((int)threadIdx.x) & 15) * 64) +
                                              ((((k >> 3) & 7) ^ (((int)threadIdx.x) & 7)) * 8)));
#pragma unroll
      for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int i_4 = 0; i_4 < 4; ++i_4)
          acc[m][i_4] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(qb[m][kj], a[i_4], acc[m][i_4], 0, 0, 0);
    }
    const int m_base = m_lo + (tile_begin + ti) * 64;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
      for (int i_8 = 0; i_8 < 4; ++i_8) {
        // The 4 accumulator lanes of a key are this row's 4 heads: the score is
        // the sum of their relu, in head order.
        float red = fmaxf(acc[m][i_8][0], 0.f);
#pragma unroll
        for (int rv = 1; rv < 4; ++rv)
          red = red + fmaxf(acc[m][i_8][rv], 0.f);
        const int mk = i_8 * 16 + m_base + (((int)threadIdx.x) & 15);
        const int column = mk - my_ms[m];
        const bool inrow = row_ok[m] && column >= 0 && mk * S < my_end[m];
        if (MODE == 0) {
          if (inrow) slog_row[m][column] = red;
        } else {
          const bool pass = inrow && red >= my_thr[m];
          const uint64_t b = __ballot(pass);
          if (b) {
            // Lane group g's passing keys go after the ones it appended before,
            // in key order.
            const uint64_t glow = (1ull << (16 * g)) - 1ull;
            const int gbase = __popcll(b & glow);
            const int gcnt = __popcll((b >> (16 * g)) & 0xFFFFull);
            if (pass) {
              const int slot = run[m] + mbcnt64(b) - gbase;
              if (slot < cap) cand_row[m][slot] = make_int2(column, __float_as_int(red));
            }
            run[m] += gcnt;
          }
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MT; ++m)
    if (MODE == 1 && row_ok[m] && (((int)threadIdx.x) & 15) == 0) Cnt[(int64_t)my_row[m] * key_splits + by] = run[m];
}
