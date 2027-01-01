#pragma once

#include <nanobind/nanobind.h>

#include <string>

#include "mlx/backend/metal/device.h"
#include "mlx/dtype.h"

namespace sgl_metal {

// MLX caches libraries by name, independently of their file paths.
inline constexpr const char* kLibraryName = "sgl_metal_kernels";

void register_library_impl(const std::string& path);
MTL::Library* get_metal_library();
const char* dtype_suffix(mlx::core::Dtype dt);

void register_rope_pool_fused(nanobind::module_& m);
void register_paged_decode_attn(nanobind::module_& m);

}  // namespace sgl_metal
