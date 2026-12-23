#include "workspace.h"

#include <pthread.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>

namespace cpu {

namespace {

struct RawAlloc {
  void* ptr = nullptr;
  size_t size = 0;
  bool is_mmap = false;
};

void free_raw(void* ptr, size_t size, bool is_mmap) noexcept {
  if (ptr == nullptr) {
    return;
  }
  if (is_mmap) {
    munmap(ptr, size);
  } else {
    std::free(ptr);
  }
}

RawAlloc alloc_heap(size_t nbytes) {
  if (nbytes == 0) {
    return {};
  }
  const size_t aligned_len = align_up_bytes(nbytes, kWorkspaceAlign);
  void* ptr = nullptr;
  const int rc = posix_memalign(&ptr, kWorkspaceAlign, aligned_len);
  TORCH_CHECK(rc == 0 && ptr != nullptr, "Failed to allocate CPU workspace of ", aligned_len, " bytes");
  return {ptr, aligned_len, false};
}

RawAlloc alloc_raw(size_t nbytes) {
  if (nbytes == 0) {
    return {};
  }
  // Use 2MB-aligned anonymous mmap + MADV_HUGEPAGE for large workspaces so THP cuts dTLB misses
  // while respecting the process NUMA membind policy and OpenMP first-touch placement.
  if (nbytes >= kHugePageSize) {
    const size_t aligned_len = align_up_bytes(nbytes, kHugePageSize);
    if (aligned_len <= std::numeric_limits<size_t>::max() - kHugePageSize) {
      const size_t map_len = aligned_len + kHugePageSize;
      void* raw = mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (raw != MAP_FAILED) {
        const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
        const uintptr_t aligned_addr = (raw_addr + kHugePageSize - 1) & ~(kHugePageSize - 1);
        const size_t prefix = aligned_addr - raw_addr;
        const size_t suffix = map_len - prefix - aligned_len;
        if (prefix > 0) {
          munmap(raw, prefix);
        }
        if (suffix > 0) {
          munmap(reinterpret_cast<void*>(aligned_addr + aligned_len), suffix);
        }
        void* aligned_ptr = reinterpret_cast<void*>(aligned_addr);
#if defined(MADV_HUGEPAGE)
        (void)madvise(aligned_ptr, aligned_len, MADV_HUGEPAGE);
#endif
        return {aligned_ptr, aligned_len, true};
      }
    }
  }

  return alloc_heap(nbytes);
}

std::atomic<uint64_t> g_fork_epoch{0};
std::once_flag g_atfork_once;

void on_fork_child() {
  g_fork_epoch.fetch_add(1, std::memory_order_relaxed);
}

void ensure_atfork_registered() {
  std::call_once(g_atfork_once, []() { pthread_atfork(nullptr, nullptr, on_fork_child); });
}

}  // namespace

namespace detail {

class WorkspacePool {
 public:
  struct Lease {
    WorkspacePool* owner = nullptr;
    void* ptr = nullptr;
    size_t size = 0;
    size_t aligned_size = 0;
    size_t prev_offset = 0;
    bool is_fallback = false;
    bool is_mmap = false;
  };

  WorkspacePool() : fork_epoch_(g_fork_epoch.load(std::memory_order_relaxed)) {
    ensure_atfork_registered();
  }

  ~WorkspacePool() {
    release_buffer();
  }

  WorkspacePool(const WorkspacePool&) = delete;
  WorkspacePool& operator=(const WorkspacePool&) = delete;

  Lease acquire(size_t nbytes) {
    if (nbytes == 0) {
      return {};
    }

    const size_t aligned_size = align_up_bytes(nbytes, kWorkspaceAlign);
    const uint64_t cur_epoch = g_fork_epoch.load(std::memory_order_relaxed);
    if (fork_epoch_ != cur_epoch) {
      if (active_leases_ == 0) {
        release_buffer();
        fork_epoch_ = cur_epoch;
      } else {
        return allocate_fallback(nbytes, aligned_size);
      }
    }

    if (active_leases_ == 0) {
      if (aligned_size > kMaxCachedWorkspaceBytes) {
        return allocate_fallback(nbytes, aligned_size);
      }
      if (aligned_size > capacity_) {
        grow(aligned_size);
      }
      offset_ = aligned_size;
      active_leases_ = 1;
      return {this, data_, nbytes, aligned_size, 0, false, false};
    }

    // Re-entrant call: never reallocate while an outer lease holds raw pointers into data_.
    if (aligned_size <= capacity_ - offset_) {
      const size_t prev_offset = offset_;
      void* ptr = static_cast<char*>(data_) + offset_;
      offset_ += aligned_size;
      active_leases_ += 1;
      return {this, ptr, nbytes, aligned_size, prev_offset, false, false};
    }

    return allocate_fallback(nbytes, aligned_size);
  }

  void release_lease(size_t prev_offset, size_t aligned_size) noexcept {
    active_leases_ -= 1;
    if (active_leases_ <= 0) {
      active_leases_ = 0;
      offset_ = 0;
      if (pending_reset_) {
        pending_reset_ = false;
        release_buffer();
      }
    } else if (prev_offset + aligned_size == offset_) {
      offset_ = prev_offset;
    }
  }

  void reset() noexcept {
    if (active_leases_ == 0) {
      release_buffer();
      pending_reset_ = false;
    } else {
      pending_reset_ = true;
    }
  }

 private:
  // Use process heap (posix_memalign/free) for temporary fallbacks so tcmalloc/jemalloc
  // can reuse pages without per-call mmap + MADV_HUGEPAGE compaction or TLB shootdowns.
  static Lease allocate_fallback(size_t nbytes, size_t aligned_size) {
    RawAlloc raw = alloc_heap(aligned_size);
    return {nullptr, raw.ptr, nbytes, raw.size, 0, true, raw.is_mmap};
  }

  void grow(size_t min_bytes) {
    size_t target = min_bytes;
    if (capacity_ > 0) {
      const size_t grown = capacity_ + (capacity_ >> 1);
      if (grown > target) {
        target = grown;
      }
    }
    if (target >= kHugePageSize) {
      target = align_up_bytes(target, kHugePageSize);
    }
    target = std::min(target, kMaxCachedWorkspaceBytes);

    // Free before allocating so peak RSS does not double during growth.
    release_buffer();
    RawAlloc raw = alloc_raw(target);
    data_ = raw.ptr;
    capacity_ = raw.size;
    is_mmap_ = raw.is_mmap;
  }

  void release_buffer() noexcept {
    free_raw(data_, capacity_, is_mmap_);
    data_ = nullptr;
    capacity_ = 0;
    offset_ = 0;
    is_mmap_ = false;
  }

  void* data_ = nullptr;
  size_t capacity_ = 0;
  size_t offset_ = 0;
  int active_leases_ = 0;
  bool is_mmap_ = false;
  bool pending_reset_ = false;
  uint64_t fork_epoch_ = 0;
};

}  // namespace detail

namespace {

detail::WorkspacePool& thread_pool() {
  thread_local detail::WorkspacePool pool;
  return pool;
}

}  // namespace

Workspace::Workspace(Workspace&& other) noexcept
    : total_(other.total_),
      owner_(other.owner_),
      ptr_(other.ptr_),
      size_(other.size_),
      aligned_size_(other.aligned_size_),
      prev_offset_(other.prev_offset_),
      allocated_(other.allocated_),
      is_fallback_(other.is_fallback_),
      is_mmap_(other.is_mmap_) {
  other.total_ = 0;
  other.owner_ = nullptr;
  other.ptr_ = nullptr;
  other.size_ = 0;
  other.aligned_size_ = 0;
  other.prev_offset_ = 0;
  other.allocated_ = false;
  other.is_fallback_ = false;
  other.is_mmap_ = false;
}

Workspace& Workspace::operator=(Workspace&& other) noexcept {
  if (this != &other) {
    release();
    total_ = other.total_;
    owner_ = other.owner_;
    ptr_ = other.ptr_;
    size_ = other.size_;
    aligned_size_ = other.aligned_size_;
    prev_offset_ = other.prev_offset_;
    allocated_ = other.allocated_;
    is_fallback_ = other.is_fallback_;
    is_mmap_ = other.is_mmap_;
    other.total_ = 0;
    other.owner_ = nullptr;
    other.ptr_ = nullptr;
    other.size_ = 0;
    other.aligned_size_ = 0;
    other.prev_offset_ = 0;
    other.allocated_ = false;
    other.is_fallback_ = false;
    other.is_mmap_ = false;
  }
  return *this;
}

Workspace::~Workspace() {
  release();
}

void Workspace::allocate() {
  TORCH_CHECK(!allocated_, "Workspace::allocate() called more than once");
  allocated_ = true;
  if (total_ == 0) {
    return;
  }
  const detail::WorkspacePool::Lease lease = thread_pool().acquire(total_);
  owner_ = lease.owner;
  ptr_ = lease.ptr;
  size_ = lease.size;
  aligned_size_ = lease.aligned_size;
  prev_offset_ = lease.prev_offset;
  is_fallback_ = lease.is_fallback;
  is_mmap_ = lease.is_mmap;
}

void Workspace::release() noexcept {
  if (ptr_ != nullptr) {
    if (is_fallback_) {
      free_raw(ptr_, aligned_size_, is_mmap_);
    } else if (owner_ != nullptr) {
      owner_->release_lease(prev_offset_, aligned_size_);
    }
  }
  total_ = 0;
  owner_ = nullptr;
  ptr_ = nullptr;
  size_ = 0;
  aligned_size_ = 0;
  prev_offset_ = 0;
  allocated_ = false;
  is_fallback_ = false;
  is_mmap_ = false;
}

void reset_workspace() {
  thread_pool().reset();
}

}  // namespace cpu
