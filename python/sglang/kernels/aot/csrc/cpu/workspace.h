#pragma once

#include <torch/all.h>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace cpu {

// 64B cacheline alignment for AVX-512 / AMX loads and stores.
constexpr size_t kWorkspaceAlign = 64;
constexpr size_t kHugePageSize = 2ULL * 1024 * 1024;
// Cap resident thread-local workspace to bound per-rank RSS; larger requests fall back to heap allocations.
constexpr size_t kMaxCachedWorkspaceBytes = 1024ULL * 1024 * 1024;

inline size_t align_up_bytes(size_t n, size_t align) {
  TORCH_CHECK(align > 0 && (align & (align - 1)) == 0, "align must be a power of two");
  TORCH_CHECK(n <= std::numeric_limits<size_t>::max() - (align - 1), "workspace size overflow");
  return (n + align - 1) & ~(align - 1);
}

namespace detail {
class WorkspacePool;
}  // namespace detail

/**
 * \brief Reusable, NUMA-safe thread-local scratchpad for CPU kernels.
 *
 * Allocation guidelines:
 *   1. Stack vs. Workspace:
 *      - Keep small, compile-time-sized per-thread scratch (<= 16-32 KB/thread,
 *        e.g., Ctmp[BLOCK_M * BLOCK_N] = 4 KB) on the OpenMP thread stack with
 *        alignas(64) for L1D residency and zero indirection.
 *      - Use cpu::Workspace for runtime-sized or large scratch (B_tmp, dqB_tmp,
 *        A_tmp, intermediate caches, quantized activations, alignment buffers).
 *   2. Layout order (M-invariant first, M-dependent second):
 *      - Reserve M-invariant per-thread buffers first (B_tmp, dqB_tmp, A_tmp),
 *        then M-dependent buffers (intermediate_cache*, Aq_tmp, As_tmp).
 *      - This keeps each OpenMP thread's hot scratch slice at a fixed virtual
 *        address across dynamic batch sizes M, preserving NUMA first-touch
 *        placement and TLB/cache locality.
 *   3. Backing memory & lifecycle:
 *      - Shared per calling thread; grows by 1.5x (2 MB aligned, MADV_HUGEPAGE)
 *        up to kMaxCachedWorkspaceBytes (1 GB). Larger or re-entrant requests
 *        fall back to posix_memalign/free (matching at::empty) released when
 *        the Workspace instance goes out of scope.
 *      - Do not memset on the main thread; let OpenMP workers first-touch their
 *        own slices. Call cpu::reset_workspace() after changing NUMA membind.
 *
 * Multi-buffer usage:
 * \code
 *   cpu::Workspace ws;
 *   const size_t off_btmp = ws.reserve<int8_t>(num_threads * btmp_per_thread);
 *   const size_t off_aq = ws.reserve<uint8_t>(M * K);
 *   const size_t off_as = ws.reserve<float>(M);
 *   ws.allocate();
 *   int8_t* btmp = ws.ptr<int8_t>(off_btmp);
 *   uint8_t* aq = ws.ptr<uint8_t>(off_aq);
 *   float* as = ws.ptr<float>(off_as);
 * \endcode
 *
 * Single-buffer usage:
 * \code
 *   cpu::Workspace ws;
 *   scalar_t* buf = ws.alloc<scalar_t>(num_threads * size_per_thread);
 * \endcode
 */
class Workspace {
 public:
  Workspace() = default;
  Workspace(Workspace&& other) noexcept;
  Workspace& operator=(Workspace&& other) noexcept;
  Workspace(const Workspace&) = delete;
  Workspace& operator=(const Workspace&) = delete;
  ~Workspace();

  template <typename T>
  size_t reserve(int64_t count) {
    TORCH_CHECK(!allocated_, "Workspace::reserve must be called before allocate()");
    TORCH_CHECK(count >= 0, "Workspace::reserve count must be non-negative, got ", count);
    const size_t ucount = static_cast<size_t>(count);
    TORCH_CHECK(ucount <= std::numeric_limits<size_t>::max() / sizeof(T), "Workspace element size overflow");
    return reserve_bytes(ucount * sizeof(T));
  }

  size_t reserve_bytes(size_t nbytes) {
    TORCH_CHECK(!allocated_, "Workspace::reserve_bytes must be called before allocate()");
    total_ = align_up_bytes(total_, kWorkspaceAlign);
    const size_t offset = total_;
    TORCH_CHECK(nbytes <= std::numeric_limits<size_t>::max() - total_, "Workspace size overflow");
    total_ += nbytes;
    return offset;
  }

  void allocate();

  template <typename T>
  T* alloc(int64_t count) {
    const size_t offset = reserve<T>(count);
    allocate();
    return ptr<T>(offset);
  }

  template <typename T>
  T* ptr(size_t offset) const noexcept {
    if (ptr_ == nullptr) {
      return nullptr;
    }
    return reinterpret_cast<T*>(static_cast<char*>(ptr_) + offset);
  }

  void* data() const noexcept {
    return ptr_;
  }
  size_t size() const noexcept {
    return size_;
  }
  size_t total_bytes() const noexcept {
    return total_;
  }

 private:
  void release() noexcept;

  size_t total_ = 0;
  detail::WorkspacePool* owner_ = nullptr;
  void* ptr_ = nullptr;
  size_t size_ = 0;
  size_t aligned_size_ = 0;
  size_t prev_offset_ = 0;
  bool allocated_ = false;
  bool is_fallback_ = false;
  bool is_mmap_ = false;
};

// Releases the calling thread's resident workspace; call after NUMA memory policy changes.
void reset_workspace();

}  // namespace cpu
