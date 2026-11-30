#pragma once // Kernels and shared-memory records for routed-expert work sharing
             // between TP ranks; see expert_share.py.
#include <cuda/atomic>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>

namespace sglang::expert_share {
using T = tvm::ffi::TensorView;
using Key = unsigned long long;
using Atom = cuda::atomic_ref<Key, cuda::thread_scope_system>;
constexpr int HeaderBytes = 256;
enum Mode { Idle, Borrow, Repair, Returned };
struct Header {
  Key offer, reply;
  int expert, rows;
};
struct alignas(256) Work {
  Key enabled, epoch, donations, served, repairs, key;
  int donor, helper, expert, rows, start, rank, mode;
  char *input, *output;
};
template <class S> inline S *ptr(T t) { return static_cast<S *>(t.data_ptr()); }
inline auto stream(T t) {
  return host::LaunchKernel::resolve_device(t.device());
}
__device__ inline Key timer() {
  Key t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ inline bool await(Key &flag, Key expected) {
  const Key start = timer();
  while (Atom(flag).load(cuda::memory_order_acquire) != expected) {
    if (timer() - start > 10000000)
      return false;
    __nanosleep(64);
  }
  return true;
}
__global__ void histogram(const int *ids, int routes, int *hist) {
  __shared__ int counts[256];
  int t = threadIdx.x;
  if (!t && !blockIdx.x)
    *reinterpret_cast<Key *>(hist + gridDim.x * 256) = ~Key(0);
  counts[t] = 0;
  __syncthreads();
  for (int j = 0; j < 4; ++j) {
    int i = blockIdx.x * 1024 + t + 256 * j;
    int e = i < routes ? ids[i] : -1;
    if (unsigned(e) < 256)
      atomicAdd(counts + e, 1);
  }
  __syncthreads();
  hist[blockIdx.x * 256 + t] = counts[t];
}
__global__ void select(int *hist, int chunks, int *padded, Work *w, int self,
                       int layer, int capacity, int dense, int weight_rows) {
  __shared__ int loads[8], blocks[8], order[8];
  __shared__ int end[8];
  auto winning = reinterpret_cast<Key *>(hist + chunks * 256);
  bool commit = gridDim.x == 1;
  int code = commit ? int(*winning & 255) : blockIdx.x;
  if (commit && threadIdx.x < 3) {
    auto state = w + threadIdx.x;
    state->rows = 0;
    state->mode = Idle;
    state->rank = self;
    ++state->epoch;
  }
  int r = threadIdx.x / 32, e = threadIdx.x % 32, n = 0;
  for (int i = 0; i < chunks; ++i)
    n += hist[i * 256 + threadIdx.x];
  int total = __reduce_add_sync(~0u, n),
      groups = __reduce_add_sync(~0u, (n + 63) / 64);
  if (!e) {
    loads[r] = total;
    blocks[r] = groups;
  }
  __syncthreads();
  int pos = 0;
  for (int k = 0; k < 8; ++k)
    pos += loads[k] < loads[r] || (loads[k] == loads[r] && k < r);
  if (!e)
    order[pos] = r;
  __syncthreads();
  int members[3], count = 0, moved[3] = {};
  int digits = code;
  for (int i = 0; i < 5; ++i) {
    if (digits % 3 == 7 - pos && count < 3)
      members[count++] = order[i];
    digits /= 3;
  }
  int original = n, remaining = loads[r], available = blocks[r];
  for (int k = 0; k < count; ++k) {
    int peer = members[k], target = 0;
    for (int width = count - k; width; --width) {
      int spread = 0;
      for (int j = k; j < k + width; ++j)
        spread += loads[members[j]] - loads[peer];
      target =
          (136 * (remaining - loads[peer]) - 33 * weight_rows + 120 * spread) /
          (155 + 137 * width);
      int gap = loads[members[k + width - 1]] - loads[peer];
      if (width == 1 || target - 136 * gap / 155 > (dense - 1) * 64)
        break;
    }
    int limit = min(capacity / 64, available - dense) * 64;
    int left =
        max(0, max((n - target + 96) / 192, (n - limit + 191) / 192)) * 192;
    int rows = n - left, gain = min(rows, 2 * target - rows);
    int best = (rows + 63) / 64 >= dense && gain > 0 ? gain * 32 + 31 - e : 0;
    best = __reduce_max_sync(~0u, best);
    if (!best)
      continue;
    int chosen = 31 - best % 32;
    int keep = __shfl_sync(~0u, left, chosen),
        amount = __shfl_sync(~0u, rows, chosen);
    int full = __shfl_sync(~0u, original, chosen);
    moved[k] = amount;
    if (commit && !e && (self == r || self == peer)) {
      auto state = w + k;
      state->donor = r;
      state->helper = peer;
      state->expert = chosen;
      state->key = (state->epoch << 19) | (layer << 6) | (r << 3) | peer;
      state->rows = state->enabled ? amount : 0;
      if (self == r && state->rows) {
        if (padded[65 + chosen] != full ||
            padded[33 + chosen] != (keep + amount + 63) / 64)
          state->rows = 0;
        else {
          state->start = padded[1 + chosen] * 64 + keep;
          padded[33 + chosen] = keep / 64;
          ++state->donations;
        }
      }
    }
    if (e == chosen)
      n = keep;
    available -= (amount + 63) / 64;
    remaining -= amount;
  }
  if (!commit) {
    int total = loads[r] - remaining, finish = 136 * loads[r];
    if (total) {
      finish += 11 * weight_rows - 137 * total;
      for (int k = 0; k < count; ++k)
        if (moved[k])
          finish = max(finish, 136 * loads[members[k]] + 44 * weight_rows +
                                   155 * moved[k]);
      finish += 13 * total;
    }
    if (!e)
      end[r] = finish;
    __syncthreads();
    if (!threadIdx.x) {
      int worst = 0;
      for (int j : end)
        worst = max(worst, j);
      atomicMin(winning, (Key(worst) << 8) | code);
    }
  }
}
inline void plan(T ids, T hist, T padded, T work, int64_t rank, int64_t layer,
                 int64_t capacity, int64_t dense, int64_t weight_rows) {
  int n = ids.numel(), chunks = (n + 1023) / 1024;
  histogram<<<chunks, 256, 0, stream(ids)>>>(ptr<int>(ids), n, ptr<int>(hist));
  for (int teams : {243, 1})
    select<<<teams, 256, 0, stream(ids)>>>(
        ptr<int>(hist), chunks, ptr<int>(padded), ptr<Work>(work), rank, layer,
        capacity, dense, weight_rows);
}
__global__ void stage(Work *w, int4 *dst, const int4 *packed, int width) {
  if (!w->rows || w->rank != w->donor)
    return;
  int size = (w->rows + 63) / 64 * 64 * width;
  packed += w->start * width;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
       i += gridDim.x * blockDim.x)
    dst[i] = packed[i];
}
__global__ void offer(Work *w, Header *h) {
  if (w->rows && w->rank == w->donor) {
    h->expert = w->expert;
    h->rows = w->rows;
    Atom(h->offer).store(w->key, cuda::memory_order_release);
  }
}
inline void pack(T work, T slab, T packed) {
  auto dst = reinterpret_cast<int4 *>(ptr<char>(slab) + HeaderBytes);
  stage<<<528, 128, 0, stream(work)>>>(ptr<Work>(work), dst, ptr<int4>(packed),
                                       packed.size(1) / 8);
  offer<<<1, 1, 0, stream(work)>>>(ptr<Work>(work), ptr<Header>(slab));
}
__device__ int active_rows(const Work &w) {
  return w.mode == Borrow || w.mode == Repair ? w.rows : 0;
}
__global__ void choose_input(Work *work, char **peers, char *repair, int *meta,
                             int capacity, int span) {
  int t = threadIdx.x;
  if (t < 3 && work[t].rows) {
    Work &w = work[t];
    auto mailbox = [&](int rank) {
      return peers[rank] + size_t(t) * (HeaderBytes + 2 * span);
    };
    auto h = reinterpret_cast<Header *>(
        mailbox(w.rank == w.helper ? w.donor : w.helper));
    if (w.rank == w.helper) {
      if (await(h->offer, w.key) && h->expert == w.expert && h->rows == w.rows)
        w.mode = Borrow;
    } else {
      w.mode = await(h->reply, w.key) ? Returned : Repair;
      w.repairs += w.mode == Repair;
    }
    w.input = mailbox(w.donor) + HeaderBytes;
    w.output = w.mode == Repair ? repair + size_t(t) * span : w.input + span;
  }
  __syncthreads();
  if (!t) {
    char *out = repair;
    int end = 0;
    for (int k = 0; k < 3; ++k) {
      int rows = active_rows(work[k]);
      if (rows)
        end = k * capacity + (rows + 63) / 64 * 64;
      if (work[k].mode == Borrow)
        out = work[k].output - size_t(k) * span;
    }
    meta[0] = end;
    *reinterpret_cast<char **>(meta + 98) = out;
  } else if (t < 97) {
    int column = (t - 1) % 32, field = (t - 1) / 32;
    int rows = column < 3 ? active_rows(work[column]) : 0;
    meta[t] = !field && column < 3 ? column * capacity / 64
              : field == 1         ? (rows + 63) / 64
              : field == 2         ? rows
                                   : 0;
  }
}
__global__ void pull_input(Work *work, char *input, const char **weights,
                           const Key *layout, int row_bytes, int span) {
  int slot = blockIdx.z;
  Work &w = work[slot];
  if (!active_rows(w))
    return;
  int f = blockIdx.y, bytes;
  const char *src;
  char *dst;
  if (f < 6) {
    bytes = layout[2 * f + 1];
    src = weights[6 * w.donor + f] + size_t(w.expert) * bytes;
    dst = reinterpret_cast<char *>(layout[2 * f]) + size_t(slot) * bytes;
  } else {
    bytes = (w.rows + 63) / 64 * 64 * row_bytes;
    src = w.input;
    dst = input + size_t(slot) * span;
  }
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes / 16;
       i += gridDim.x * blockDim.x)
    reinterpret_cast<int4 *>(dst)[i] = reinterpret_cast<const int4 *>(src)[i];
  if (bytes < 16 && !blockIdx.x && !threadIdx.x)
    for (int i = 0; i < bytes; ++i)
      dst[i] = src[i];
}
inline void acquire(T work, T peers, T x, T repair, T meta, T weights,
                    T layout) {
  int cap = x.size(0) / 3, width = x.size(1) * 2, span = cap * width;
  choose_input<<<1, 128, 0, stream(work)>>>(ptr<Work>(work), ptr<char *>(peers),
                                            ptr<char>(repair), ptr<int>(meta),
                                            cap, span);
  pull_input<<<dim3(528, 7, 3), 128, 0, stream(work)>>>(
      ptr<Work>(work), ptr<char>(x), ptr<const char *>(weights),
      ptr<Key>(layout), width, span);
}
__global__ void restore(Work *work, char *slab, int stride, const int *slots,
                        int4 *dest, int width) {
  int k = blockIdx.y;
  Work &w = work[k];
  if (w.mode == Borrow && !blockIdx.x && !threadIdx.x) {
    ++w.served;
    Atom(reinterpret_cast<Header *>(slab + size_t(k) * stride)->reply)
        .store(w.key, cuda::memory_order_release);
  }
  if (w.mode != Returned && w.mode != Repair)
    return;
  auto src = reinterpret_cast<const int4 *>(w.output);
  for (int i = blockIdx.x; i < w.rows; i += gridDim.x) {
    int row = slots[w.start + i];
    for (int j = threadIdx.x; j < width; j += blockDim.x)
      dest[size_t(row) * width + j] = src[i * width + j];
  }
}
inline void finish(T work, T slab, T slots, T dest) {
  restore<<<dim3(528, 3), 128, 0, stream(work)>>>(
      ptr<Work>(work), ptr<char>(slab), slab.size(1), ptr<int>(slots),
      ptr<int4>(dest), dest.size(1) / 8);
}
} // namespace sglang::expert_share
