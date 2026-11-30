#pragma once  // Shared host helpers: typed tensor pointer and tiled TMA descriptor encoding.
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda.h>
#define SGL_MBAR_INIT(ADDR) asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(ADDR) : "memory")
#define SGL_CHECK_TENSOR(TYPE, VALUE, DEVICE, ...) \
  TensorMatcher({__VA_ARGS__}).with_dtype<TYPE>().with_device(DEVICE).verify(VALUE)
#define SGL_MBAR_EXPECT(ADDR, BYTES) \
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" ::"r"(ADDR), "r"(BYTES) : "memory")
namespace sglang {
using tvm::ffi::TensorView;
using TV = TensorView;
using i64 = int64_t;
using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
template <class T>
inline T* tensor_ptr(const tvm::ffi::TensorView& tensor) {
  return static_cast<T*>(tensor.data_ptr());
}
}  // namespace sglang
#define SGL_MBAR_FENCE() asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory")
#define SGL_TMA_LOAD(DIM, ...) \
  "cp.async.bulk.tensor." #DIM "d.shared::cluster.global." __VA_ARGS__ "mbarrier::complete_tx::bytes "
#define SGL_MAX_SMEM(KERNEL, BYTES) \
  RuntimeDeviceCheck(cudaFuncSetAttribute(KERNEL, cudaFuncAttributeMaxDynamicSharedMemorySize, BYTES))
#define SGL_SMEM(PTR) uint32_t(__cvta_generic_to_shared(PTR))
#define SGL_WG_ARRIVE() asm volatile("wgmma.fence.sync.aligned;" ::: "memory")
#define SGL_WG_COMMIT() asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory")
#define SGL_WG_WAIT(N) asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory")

namespace sglang::host {
inline CUresult encode_tma(
    CUtensorMap* map,
    uint32_t rank,
    void* data,
    const uint64_t* dims,
    const uint64_t* strides,
    const uint32_t* box,
    unsigned swizzle_bytes = 128,
    bool promote = 0,
    CUtensorMapDataType type = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16) {
  const uint32_t steps[5] = {1, 1, 1, 1, 1};
  auto swizzle = swizzle_bytes == 128  ? CU_TENSOR_MAP_SWIZZLE_128B
                 : swizzle_bytes == 64 ? CU_TENSOR_MAP_SWIZZLE_64B
                                       : CU_TENSOR_MAP_SWIZZLE_NONE;
  return cuTensorMapEncodeTiled(
      map,
      type,
      rank,
      data,
      dims,
      strides,
      box,
      steps,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
      promote ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
}  // namespace sglang::host
