#include <nanobind/stl/string.h>

#include <stdexcept>

#include "metal_common.h"

namespace nb = nanobind;
using namespace mlx::core;

namespace sgl_metal {

namespace {
MTL::Library* g_library = nullptr;
}  // namespace

void register_library_impl(const std::string& path) {
  if (path.empty()) {
    throw std::runtime_error("register_library requires a non-empty path");
  }
  auto& d = metal::device(Device::gpu);
  g_library = d.get_library(kLibraryName, path);
  if (g_library == nullptr) {
    throw std::runtime_error("failed to load .metallib from: " + path);
  }
}

MTL::Library* get_metal_library() {
  return g_library;
}

const char* dtype_suffix(Dtype dt) {
  switch (dt) {
    case float16:
      return "f16";
    case bfloat16:
      return "bf16";
    case float32:
      return "f32";
    default:
      throw std::runtime_error("sgl_kernel._metal: unsupported dtype (expected float16, bfloat16, or float32)");
  }
}

}  // namespace sgl_metal

NB_MODULE(_metal, m) {
  m.def("register_library", &sgl_metal::register_library_impl, nb::arg("path"));
  sgl_metal::register_rope_pool_fused(m);
  sgl_metal::register_paged_decode_attn(m);
}
