// Shared primitives for the PDL-chained FP8/FP4 prefill DSA exact fallback kernels.
//
// Very rare slow path (slab/bank overflow or under-selection; 0% on typical serving traffic).
// Intentionally kept simple -- do not over-optimize at the cost of complexity or fast-path overhead.
//
// Contract with upstream indexers and `workspace.py`:
//   - `fallback_state[0..2]` starts zeroed; upstream indexer increments `[0]`, fallback uses `[1]`
//     for cluster work claiming and `[2]` to self-reset `[0..2]` to 0 on the last exiting cluster.
//   - `fallback_state[0]` is read before `PDLWaitPrimary` (indexer finishes before `topk_candidates`
//     triggers PDL); `PDLWaitPrimary` runs once after prologue before any write to `scratch` or `out`.
#pragma once

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/barrier.cuh>

#include "topk_candidates_common.cuh"
#include <algorithm>
#include <climits>
#include <cstdint>

namespace sglang {

namespace device::ptx {

// Read a 32-bit word from a peer CTA's shared memory at the `mapa.shared::cluster` address `remote_addr`.
SGL_DEVICE uint32_t ld_shared_cluster_u32(uint32_t remote_addr) {
  uint32_t v;
  asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(v) : "r"(remote_addr));
  return v;
}

// Two fp32 -> packed bf16x2 with ReLU (`hi` in the upper half), round-to-nearest-even.
SGL_DEVICE bf16x2_t cvt_rn_relu_bf16x2(float hi, float lo) {
  uint32_t raw;
  asm("cvt.rn.relu.bf16x2.f32 %0, %1, %2;" : "=r"(raw) : "f"(hi), "f"(lo));
  bf16x2_t packed;
  __builtin_memcpy(&packed, &raw, sizeof(packed));
  return packed;
}

SGL_DEVICE void fence_acquire_gpu() {
  asm volatile("fence.acquire.gpu;" ::: "memory");
}

}  // namespace device::ptx

namespace device::litetopk_fallback {

inline constexpr uint32_t kDefaultClusterSize = 8;
inline constexpr uint32_t kNumMathWarps = 4;
inline constexpr uint32_t kBlockSize = 256;
inline constexpr uint32_t kNumWarps = kBlockSize / kWarpThreads;
inline constexpr uint32_t kMaxTopK = 2048;
inline constexpr uint32_t kTileKeys = 128;
inline constexpr uint32_t kChunkKeys = 32768;
inline constexpr uint32_t kRadixMaxBins = 2048;  // 11-bit histogram (8 KB SMEM)

template <uint32_t kClusterSize>
SGL_DEVICE void cluster_sync() {
  if constexpr (kClusterSize > 1) {
    ptx::bar_cluster_sync();
  } else {
    __syncthreads();
  }
}

// Per-CTA scratch stride (in uint32_t words; every region is 128-byte aligned):
//   best_keys[kMaxTopK], best_ids[kMaxTopK],
//   tmp_keys[kMaxTopK],  tmp_ids[kMaxTopK],
//   meta[32] (best_cnt at [0]),
//   logits[kChunkKeys] (32768 u32 FP8 keys or 32768 u16 FP4 keys in the first half).
inline constexpr uint32_t kScratchBestKeysOff = 0;
inline constexpr uint32_t kScratchBestIdsOff = kScratchBestKeysOff + kMaxTopK;
inline constexpr uint32_t kScratchTmpKeysOff = kScratchBestIdsOff + kMaxTopK;
inline constexpr uint32_t kScratchTmpIdsOff = kScratchTmpKeysOff + kMaxTopK;
inline constexpr uint32_t kScratchMetaOff = kScratchTmpIdsOff + kMaxTopK;
inline constexpr uint32_t kScratchLogitsOff = kScratchMetaOff + 32;
inline constexpr uint32_t kScratchWordsPerCta = kScratchLogitsOff + kChunkKeys;

template <uint32_t kStages>
struct Ring {
  uint32_t stage = 0;
  uint32_t phase = 0;
  SGL_DEVICE void advance() {
    if (++stage == kStages) {
      stage = 0;
      phase ^= 1u;
    }
  }
};

// Shared memory scratch for CTA-level 11-bit/10-bit/5-bit radix selection and cluster work broadcasting.
struct FallbackRadixSmem {
  alignas(16) uint32_t hist[kRadixMaxBins];
  uint32_t warp_sums[kNumWarps];
  uint32_t cluster_counts[8];
  uint32_t match[3];  // bin, count_above, count_in_bin
  uint32_t counter;
  uint32_t eq_counter;
  uint32_t cluster_work_idx;
};

// Block-wide descending walk over `r.hist[0..kNumBins)` to locate the bin holding the `remain`-th
// largest of `active_total` active keys. Writes `{bin, count_above, count_in_bin}` to `r.match`.
template <uint32_t kNumBins>
SGL_DEVICE void find_radix_pivot(
    FallbackRadixSmem& r, uint32_t tx, uint32_t warp_id, uint32_t lane_id, uint32_t active_total, uint32_t remain) {
  static_assert(kNumBins == 32 || kNumBins == 1024 || kNumBins == 2048);
  static_assert(kBlockSize == 256);

  if constexpr (kNumBins == 32) {
    if (warp_id == 0) {
      const uint32_t cnt = r.hist[lane_id];
      const uint32_t inc = topk_cands::prefix_sum(cnt);
      const uint32_t above = active_total - inc;
      if (above < remain && above + cnt >= remain) {
        r.match[0] = lane_id;
        r.match[1] = above;
        r.match[2] = cnt;
      }
    }
    __syncthreads();
  } else {
    constexpr uint32_t kPerThread = kNumBins / kBlockSize;  // 4 or 8
    uint32_t cnt[kPerThread];
    uint32_t local_sum = 0;
#pragma unroll
    for (uint32_t g = 0; g < kPerThread; g += 4) {
      AlignedVector<uint32_t, 4> vec;
      vec.load(r.hist + tx * kPerThread + g);
#pragma unroll
      for (uint32_t e = 0; e < 4; ++e) {
        cnt[g + e] = vec[e];
        local_sum += vec[e];
      }
    }
    const uint32_t warp_inc = topk_cands::prefix_sum(local_sum);
    if (lane_id == kWarpThreads - 1) r.warp_sums[warp_id] = warp_inc;
    __syncthreads();

    uint32_t below_end = warp_inc;
#pragma unroll
    for (uint32_t w = 0; w < kNumWarps; ++w) {
      if (w < warp_id) below_end += r.warp_sums[w];
    }
    uint32_t above = active_total - below_end;
    if (above < remain && above + local_sum >= remain) {
#pragma unroll
      for (int32_t j = static_cast<int32_t>(kPerThread) - 1; j >= 0; --j) {
        const uint32_t c = cnt[j];
        if (above < remain && above + c >= remain) {
          r.match[0] = tx * kPerThread + static_cast<uint32_t>(j);
          r.match[1] = above;
          r.match[2] = c;
          break;
        }
        above += c;
      }
    }
    __syncthreads();
  }
}

// Single radix pass: builds the `kPassBits`-bit histogram at bit offset `kShift`, narrows `prefix`,
// `remain`, `active_total`, and updates `final_shift`.
template <uint32_t kPassBits, uint32_t kShift, bool kIsFirst, typename ForEachFn>
SGL_DEVICE void radix_pass(
    FallbackRadixSmem& r,
    uint32_t tx,
    uint32_t warp_id,
    uint32_t lane_id,
    uint32_t& prefix,
    uint32_t& remain,
    uint32_t& active_total,
    uint32_t& final_shift,
    ForEachFn&& for_each_key) {
  constexpr uint32_t kNumBins = 1u << kPassBits;
  constexpr uint32_t kBinMask = kNumBins - 1u;

  for (uint32_t b = tx; b < kNumBins; b += kBlockSize) {
    r.hist[b] = 0;
  }
  __syncthreads();

  if constexpr (kIsFirst) {
    for_each_key([&](uint32_t key, uint32_t) { atomicAdd(&r.hist[(key >> kShift) & kBinMask], 1u); });
  } else {
    constexpr uint32_t kMatchedMask = ~0u << (kShift + kPassBits);
    const uint32_t cur_prefix = prefix;
    for_each_key([&](uint32_t key, uint32_t) {
      if (((key ^ cur_prefix) & kMatchedMask) == 0) {
        atomicAdd(&r.hist[(key >> kShift) & kBinMask], 1u);
      }
    });
  }
  __syncthreads();

  find_radix_pivot<kNumBins>(r, tx, warp_id, lane_id, active_total, remain);
  prefix |= r.match[0] << kShift;
  remain -= r.match[1];
  active_total = r.match[2];
  final_shift = kShift;
}

// Exact CTA-level radix selection over `total` keys visited by `for_each_key(fn)` where `fn(key, id)`:
//   - 16-bit (FP4): 11-bit + 5-bit (exits after 1 pass when the pivot bin is exact).
//   - 32-bit (FP8): 11-bit + 11-bit + 10-bit (exits early as soon as `active_total == remain`).
// When `kDeterministic` is true, exact score ties at the pivot are broken by smaller `id` (larger `~id`).
// Emits exactly `kTopK` largest entries via `emit(slot, key, id)`. Requires `total > kTopK`.
template <uint32_t kBits, uint32_t kTopK, bool kDeterministic = false, typename ForEachFn, typename EmitFn>
SGL_DEVICE void cta_radix_select(
    FallbackRadixSmem& r,
    uint32_t tx,
    uint32_t warp_id,
    uint32_t lane_id,
    uint32_t total,
    ForEachFn&& for_each_key,
    EmitFn&& emit) {
  static_assert(kBits == 16 || kBits == 32);
  uint32_t prefix = 0;
  uint32_t remain = kTopK;
  uint32_t active_total = total;
  uint32_t final_shift = 0;

  if constexpr (kBits == 16) {
    radix_pass<11, 5, true>(r, tx, warp_id, lane_id, prefix, remain, active_total, final_shift, for_each_key);
    if (active_total > remain) {
      radix_pass<5, 0, false>(r, tx, warp_id, lane_id, prefix, remain, active_total, final_shift, for_each_key);
    }
  } else {
    radix_pass<11, 21, true>(r, tx, warp_id, lane_id, prefix, remain, active_total, final_shift, for_each_key);
    if (active_total > remain) {
      radix_pass<11, 10, false>(r, tx, warp_id, lane_id, prefix, remain, active_total, final_shift, for_each_key);
    }
    if (active_total > remain) {
      radix_pass<10, 0, false>(r, tx, warp_id, lane_id, prefix, remain, active_total, final_shift, for_each_key);
    }
  }

  const uint32_t low_mask = final_shift == 0 ? 0u : ((1u << final_shift) - 1u);
  const uint32_t high_mask = ~low_mask;
  const uint32_t hi_thresh = prefix | low_mask;

  if constexpr (kDeterministic) {
    if (active_total > remain) {
      // Score bits are exhausted (`final_shift == 0`), so tied entries have exact `key == prefix`.
      // Break ties by smaller `id` (larger `~id`); IDs are unique per row, so the threshold is exact.
      const uint32_t score_prefix = prefix;
      const uint32_t score_remain = remain;
      const uint32_t score_gt_base = kTopK - score_remain;
      const auto for_each_tie = [&](auto&& fn) {
        for_each_key([&](uint32_t key, uint32_t id) {
          if (key == score_prefix) fn(~id, id);
        });
      };
      uint32_t id_prefix = 0;
      uint32_t id_remain = score_remain;
      uint32_t id_active = active_total;
      uint32_t id_final_shift = 0;
      radix_pass<11, 21, true>(r, tx, warp_id, lane_id, id_prefix, id_remain, id_active, id_final_shift, for_each_tie);
      if (id_active > id_remain) {
        radix_pass<11, 10, false>(
            r, tx, warp_id, lane_id, id_prefix, id_remain, id_active, id_final_shift, for_each_tie);
      }
      if (id_active > id_remain) {
        radix_pass<10, 0, false>(
            r, tx, warp_id, lane_id, id_prefix, id_remain, id_active, id_final_shift, for_each_tie);
      }
      if (tx == 0) {
        r.counter = 0;
        r.eq_counter = 0;
      }
      __syncthreads();
      for_each_key([&](uint32_t key, uint32_t id) {
        if (key > score_prefix) {
          const uint32_t slot = atomicAdd(&r.counter, 1u);
          emit(slot, key, id);
        } else if (key == score_prefix && ~id >= id_prefix) {
          const uint32_t slot = atomicAdd(&r.eq_counter, 1u);
          if (slot < score_remain) {
            emit(score_gt_base + slot, key, id);
          }
        }
      });
      __syncthreads();
      return;
    }
  }

  if (tx == 0) {
    r.counter = 0;
    r.eq_counter = 0;
  }
  __syncthreads();

  for_each_key([&](uint32_t key, uint32_t id) {
    if (key > hi_thresh) {
      const uint32_t slot = atomicAdd(&r.counter, 1u);
      emit(slot, key, id);
    } else if ((key & high_mask) == prefix) {
      const uint32_t slot = atomicAdd(&r.eq_counter, 1u);
      if (slot < remain) {
        emit(kTopK - remain + slot, key, id);
      }
    }
  });
  __syncthreads();
}

// Phase 2 per-CTA chunk merge: merges `chunk_len` canonical order keys stored in L2-hot
// `cta_scratch + kScratchLogitsOff` (`LogitT` = `uint16_t` for FP4 or `uint32_t` for FP8)
// with `best[0..best_cnt)` using vectorized 128-bit loads and updates `best_cnt`.
template <typename LogitT, uint32_t kBits, uint32_t kTopK, bool kDeterministic = false>
SGL_DEVICE void cta_merge_chunk_topk(
    FallbackRadixSmem& r,
    uint32_t* cta_scratch,
    uint32_t tx,
    uint32_t warp_id,
    uint32_t lane_id,
    uint32_t chunk_rel,
    uint32_t chunk_len,
    uint32_t& best_cnt) {
  static_assert((std::is_same_v<LogitT, uint16_t> && kBits == 16) || (std::is_same_v<LogitT, uint32_t> && kBits == 32));
  constexpr uint32_t kVecElems = 16u / sizeof(LogitT);  // 8 u16 or 4 u32 per 128-bit load
  constexpr uint32_t kVecShift = std::is_same_v<LogitT, uint16_t> ? 3u : 2u;

  const auto best_keys = assume_global(cta_scratch + kScratchBestKeysOff);
  const auto best_ids = assume_global(cta_scratch + kScratchBestIdsOff);
  const void* const logits_raw = assume_global(cta_scratch + kScratchLogitsOff);

  const uint32_t total = best_cnt + chunk_len;
  if (total <= kTopK) {
    for (uint32_t i = tx; i < chunk_len; i += kBlockSize) {
      best_keys[best_cnt + i] = static_cast<uint32_t>(load_as<LogitT>(logits_raw, i));
      best_ids[best_cnt + i] = chunk_rel + i;
    }
    best_cnt = total;
    __syncthreads();
    return;
  }

  const uint32_t vec_n = chunk_len >> kVecShift;
  const uint32_t tail0 = vec_n << kVecShift;
  const auto scan_chunk = [&](auto&& fn) {
    const void* const lp = assume_global(cta_scratch + kScratchLogitsOff);
    for (uint32_t v = tx; v < vec_n; v += kBlockSize) {
      AlignedVector<LogitT, kVecElems> pack;
      pack.load(lp, v);
      const uint32_t base_id = chunk_rel + (v << kVecShift);
#pragma unroll
      for (uint32_t e = 0; e < kVecElems; ++e) {
        fn(static_cast<uint32_t>(pack[e]), base_id + e);
      }
    }
    if (tail0 + tx < chunk_len) {
      fn(static_cast<uint32_t>(load_as<LogitT>(lp, tail0 + tx)), chunk_rel + tail0 + tx);
    }
  };

  if (best_cnt == 0) {
    // First chunk (the only chunk for rows <= kClusterSize * kChunkKeys = 262,144): emit directly to `best`.
    cta_radix_select<kBits, kTopK, kDeterministic>(
        r, tx, warp_id, lane_id, chunk_len, scan_chunk, [&](uint32_t slot, uint32_t key, uint32_t id) {
          assume_global(cta_scratch + kScratchBestKeysOff)[slot] = key;
          assume_global(cta_scratch + kScratchBestIdsOff)[slot] = id;
        });
    best_cnt = kTopK;
    return;
  }

  const uint32_t cur_best = best_cnt;
  const auto scan_both = [&](auto&& fn) {
    const auto bk = assume_global(cta_scratch + kScratchBestKeysOff);
    const auto bi = assume_global(cta_scratch + kScratchBestIdsOff);
    for (uint32_t i = tx; i < cur_best; i += kBlockSize) {
      fn(bk[i], bi[i]);
    }
    scan_chunk(fn);
  };

  cta_radix_select<kBits, kTopK, kDeterministic>(
      r, tx, warp_id, lane_id, total, scan_both, [&](uint32_t slot, uint32_t key, uint32_t id) {
        assume_global(cta_scratch + kScratchTmpKeysOff)[slot] = key;
        assume_global(cta_scratch + kScratchTmpIdsOff)[slot] = id;
      });

  const auto tk = assume_global(cta_scratch + kScratchTmpKeysOff);
  const auto ti = assume_global(cta_scratch + kScratchTmpIdsOff);
  const auto bk = assume_global(cta_scratch + kScratchBestKeysOff);
  const auto bi = assume_global(cta_scratch + kScratchBestIdsOff);
  for (uint32_t v = tx; v < kTopK / 4; v += kBlockSize) {
    AlignedVector<uint32_t, 4> kv, iv;
    kv.load(tk, v);
    iv.load(ti, v);
    kv.store(bk, v);
    iv.store(bi, v);
  }
  best_cnt = kTopK;
  __syncthreads();
}

// Final cluster merge on Rank-0 CTA: merges `kClusterSize` CTAs' `best` buffers (`<= kClusterSize * kTopK`
// entries) from global scratch and writes the final `kTopK` indices (+ `off`) directly to `out_row`.
// When `kDeterministic` is true, selected relative IDs are sorted ascending via `r.hist` before adding `off`.
template <uint32_t kBits, uint32_t kTopK, uint32_t kClusterSize, bool kDeterministic = false>
SGL_DEVICE void cluster_merge_and_write_out(
    FallbackRadixSmem& r,
    uint32_t* cluster_scratch,  // base of rank 0's CTA scratch (`kClusterSize` consecutive CTAs)
    int32_t* out_row,
    int32_t off,
    uint32_t tx,
    uint32_t warp_id,
    uint32_t lane_id) {
  static_assert(kClusterSize <= 8);
  if (tx < kClusterSize) {
    r.cluster_counts[tx] =
        assume_global(cluster_scratch)[static_cast<int64_t>(tx) * kScratchWordsPerCta + kScratchMetaOff];
  }
  __syncthreads();

  uint32_t total = 0;
#pragma unroll
  for (uint32_t c = 0; c < kClusterSize; ++c) {
    total += r.cluster_counts[c];
  }

  const auto scan_cluster = [&](auto&& fn) {
#pragma unroll 1
    for (uint32_t c = 0; c < kClusterSize; ++c) {
      const uint32_t n = r.cluster_counts[c];
      const auto keys =
          assume_global(cluster_scratch) + static_cast<int64_t>(c) * kScratchWordsPerCta + kScratchBestKeysOff;
      const auto ids =
          assume_global(cluster_scratch) + static_cast<int64_t>(c) * kScratchWordsPerCta + kScratchBestIdsOff;
      const uint32_t vec_n = n >> 2;
      for (uint32_t v = tx; v < vec_n; v += kBlockSize) {
        AlignedVector<uint32_t, 4> kv, iv;
        kv.load(keys, v);
        iv.load(ids, v);
#pragma unroll
        for (uint32_t e = 0; e < 4; ++e) {
          fn(kv[e], iv[e]);
        }
      }
      const uint32_t tail0 = vec_n << 2;
      if (tail0 + tx < n) {
        fn(keys[tail0 + tx], ids[tail0 + tx]);
      }
    }
  };

  if constexpr (kDeterministic) {
    static_assert(sizeof(r.hist) >= kTopK * sizeof(int32_t));
    // `r.hist` is disjoint from `r.counter`/`r.eq_counter`/`r.cluster_counts` and dead during emit.
    const auto smem_ids = reinterpret_cast<int32_t*>(r.hist);
    if (total <= kTopK) {
      uint32_t base = 0;
#pragma unroll 1
      for (uint32_t c = 0; c < kClusterSize; ++c) {
        const uint32_t n = r.cluster_counts[c];
        const auto ids =
            assume_global(cluster_scratch) + static_cast<int64_t>(c) * kScratchWordsPerCta + kScratchBestIdsOff;
        for (uint32_t i = tx; i < n; i += kBlockSize) {
          smem_ids[base + i] = static_cast<int32_t>(ids[i]);
        }
        base += n;
      }
      for (uint32_t i = base + tx; i < kTopK; i += kBlockSize) {
        smem_ids[i] = INT_MAX;
      }
      __syncthreads();
    } else {
      cta_radix_select<kBits, kTopK, true>(
          r, tx, warp_id, lane_id, total, scan_cluster, [&](uint32_t slot, uint32_t, uint32_t id) {
            smem_ids[slot] = static_cast<int32_t>(id);
          });
    }
    topk_cands::sort_and_store_selected_ids<kTopK, kBlockSize, true>(
        smem_ids, assume_global(out_row), off, tx, lane_id);
    return;
  }

  if (total <= kTopK) {
    uint32_t base = 0;
#pragma unroll 1
    for (uint32_t c = 0; c < kClusterSize; ++c) {
      const uint32_t n = r.cluster_counts[c];
      const auto ids =
          assume_global(cluster_scratch) + static_cast<int64_t>(c) * kScratchWordsPerCta + kScratchBestIdsOff;
      for (uint32_t i = tx; i < n; i += kBlockSize) {
        assume_global(out_row)[base + i] = static_cast<int32_t>(ids[i]) + off;
      }
      base += n;
    }
    for (uint32_t i = base + tx; i < kTopK; i += kBlockSize) {
      assume_global(out_row)[i] = -1;
    }
    return;
  }

  cta_radix_select<kBits, kTopK, false>(
      r, tx, warp_id, lane_id, total, scan_cluster, [&](uint32_t slot, uint32_t, uint32_t id) {
        assume_global(out_row)[slot] = static_cast<int32_t>(id) + off;
      });
}

}  // namespace device::litetopk_fallback

namespace host::litetopk_fallback {

// Opt `kernel` into `smem_bytes` of dynamic shared memory and cache its fixed 1-wave cluster count
// per device on the current CUDA device.
template <auto kernel, uint32_t kClusterSize>
inline uint32_t get_fallback_clusters(DLDevice device, std::size_t smem_bytes) {
  using device::litetopk_fallback::kBlockSize;
  runtime::set_max_dynamic_smem_per_device<kernel>(device, smem_bytes);
  static runtime::DeviceCacheMap<uint32_t, 0> s_clusters_cache;
  return s_clusters_cache.get_cached(device.device_id, [&](int32_t dev_id) {
    const uint32_t sm_count = runtime::get_sm_count(dev_id);
    const uint32_t max_by_sms = std::max(1u, sm_count / kClusterSize);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(max_by_sms * kClusterSize, 1, 1);
    cfg.blockDim = dim3(kBlockSize, 1, 1);
    cfg.dynamicSmemBytes = smem_bytes;
    int max_active = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveClusters(&max_active, reinterpret_cast<const void*>(kernel), &cfg));
    return max_active > 0 ? std::min(max_by_sms, static_cast<uint32_t>(max_active)) : max_by_sms;
  });
}

}  // namespace host::litetopk_fallback

}  // namespace sglang
