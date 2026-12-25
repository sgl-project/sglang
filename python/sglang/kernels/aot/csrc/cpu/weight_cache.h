#pragma once

#include <ATen/ATen.h>
#include <c10/util/SmallVector.h>

#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

namespace cpu {

// Thread-safe cache for prepacked CPU weights keyed by data_ptr with weak StorageImpl validation.
// Uses shared_mutex for lock-shared hits, weak_intrusive_ptr<StorageImpl> to prevent ABA reuse,
// and validates tensor version, sizes, numel, and dtype to avoid stale or reshaped-view false hits.
class WeightCache {
 public:
  template <typename PackFn>
  at::Tensor get_or_pack(const at::Tensor& weight, PackFn&& pack_fn) {
    const void* data_ptr = weight.data_ptr();
    c10::StorageImpl* storage_impl = weight.storage().unsafeGetStorageImpl();
    const uint32_t version = weight.unsafeGetTensorImpl()->version_counter().current_version();
    const int64_t numel = weight.numel();
    const at::ScalarType dtype = weight.scalar_type();
    const at::IntArrayRef sizes = weight.sizes();

    {
      std::shared_lock<std::shared_mutex> lock(mu_);
      auto it = cache_.find(data_ptr);
      if (it != cache_.end() && matches(it->second, storage_impl, version, numel, dtype, sizes)) {
        return it->second.packed;
      }
    }

    at::Tensor packed = pack_fn(weight);
    {
      std::unique_lock<std::shared_mutex> lock(mu_);
      auto it = cache_.find(data_ptr);
      if (it != cache_.end() && matches(it->second, storage_impl, version, numel, dtype, sizes)) {
        return it->second.packed;
      }
      CacheEntry entry{
          c10::weak_intrusive_ptr<c10::StorageImpl>(c10::intrusive_ptr<c10::StorageImpl>::reclaim_copy(storage_impl)),
          storage_impl,
          version,
          numel,
          dtype,
          c10::SmallVector<int64_t, 4>(sizes.begin(), sizes.end()),
          std::move(packed)};
      auto [inserted_it, _] = cache_.insert_or_assign(data_ptr, std::move(entry));
      return inserted_it->second.packed;
    }
  }

 private:
  struct CacheEntry {
    c10::weak_intrusive_ptr<c10::StorageImpl> storage_weak;
    c10::StorageImpl* storage_impl = nullptr;
    uint32_t version = 0;
    int64_t numel = 0;
    at::ScalarType dtype = at::ScalarType::Undefined;
    c10::SmallVector<int64_t, 4> sizes;
    at::Tensor packed;
  };

  static bool matches(
      const CacheEntry& e,
      c10::StorageImpl* storage_impl,
      uint32_t version,
      int64_t numel,
      at::ScalarType dtype,
      at::IntArrayRef sizes) {
    return !e.storage_weak.expired() && e.storage_impl == storage_impl && e.version == version && e.numel == numel &&
           e.dtype == dtype && at::IntArrayRef(e.sizes) == sizes;
  }

  std::shared_mutex mu_;
  std::unordered_map<const void*, CacheEntry> cache_;
};

}  // namespace cpu
