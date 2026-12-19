#pragma once

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/distributed/fusion.cuh>

#include <concepts>
#include <cstdint>

namespace sglang::device::distributed::push {

/// GATED rounds the gated shared branch and the routed sum each to bf16, then adds them in bf16.
enum class SharedExpertMode : uint32_t {
  NONE = 0,
  ADD = 1,    // bf16(bf16(routed) + shared)
  GATED = 2,  // bf16(gate * shared) + bf16(routed)
};

/**
 * \brief A prologue produces this rank's partial, one bf16 vector per thread:
 *   - `Params`: its tensors, a member of the kernel's `__grid_constant__` parameters (held by reference);
 *   - `T{params, row, col, vid}`: the thread's vector `col` of row `row` (`vid = row * kRowVecs + col`, the
 *     vector's index in the whole tensor);
 *   - `load()`: the partial's vector there.
 */
template <typename T>
concept Prologue = requires(const T obj) {
  requires std::constructible_from<T, typename T::Params, uint32_t, uint32_t, uint32_t>;
  { obj.load() } -> std::same_as<typename T::Vec>;
};

}  // namespace sglang::device::distributed::push
