#include "common.h"
#include "vec.h"

namespace {

// Elements of a contiguous entry one task copies: 64 KB of fp32 SSM state
constexpr int64_t kBlockSize = 16384;

template <typename scalar_t>
inline void copy_stub(scalar_t* __restrict__ out, const scalar_t* __restrict__ src, int64_t size) {
  using Vec = at::vec::Vectorized<scalar_t>;
  constexpr int64_t kVecSize = Vec::size();
  int64_t d = 0;
  for (; d <= size - kVecSize; d += kVecSize) {
    Vec::loadu(src + d).store(out + d);
  }
  for (; d < size; ++d) {
    out[d] = src[d];
  }
}

template <typename scalar_t>
inline void copy_strided_stub(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ src,
    int64_t size,
    int64_t out_stride,
    int64_t src_stride) {
  for (int64_t d = 0; d < size; ++d) {
    out[d * out_stride] = src[d * src_stride];
  }
}

// Index tensors come as the caller holds them: int32 or int64, any stride
inline std::vector<int64_t> load_indices(const at::Tensor& indices) {
  CHECK_CPU(indices);
  CHECK_DIM(1, indices);
  const int64_t size = indices.size(0);
  const int64_t stride = indices.stride(0);
  std::vector<int64_t> values(size);
  AT_DISPATCH_INDEX_TYPES(indices.scalar_type(), "mamba_state_scatter_with_mask_indices", [&] {
    const index_t* data = indices.data_ptr<index_t>();
    for (int64_t i = 0; i < size; ++i) {
      values[i] = data[i * stride];
    }
  });
  return values;
}

template <typename scalar_t>
void mamba_state_scatter_with_mask_kernel_impl(
    scalar_t* __restrict__ dst,
    const scalar_t* __restrict__ src,
    const int64_t* __restrict__ dst_indices,
    const int64_t* __restrict__ step_indices,
    const int64_t* __restrict__ src_indices,
    int64_t elem_per_entry,
    bool entry_contiguous,
    int64_t num_blocks,
    int64_t dim,
    int64_t dst_dim_stride,
    int64_t dst_win_stride,
    int64_t src_dim_stride,
    int64_t src_win_stride,
    int64_t num_layers,
    int64_t num_requests,
    int64_t dst_layer_stride,
    int64_t dst_req_stride,
    int64_t src_layer_stride,
    int64_t src_req_stride,
    int64_t src_step_stride,
    int64_t dst_cache_size,
    int64_t src_req_size,
    int64_t src_step_size) {
  // A block is a run of elements in a contiguous entry, else one window column:
  // the AMX pool is dim-contiguous, so writing a column at a time is sequential
  at::parallel_for(0, num_requests * num_layers * num_blocks, 0, [&](int64_t begin, int64_t end) {
    int64_t req{0}, layer{0}, nb{0};
    data_index_init(begin, req, num_requests, layer, num_layers, nb, num_blocks);

    for (int64_t i = begin; i < end; ++i) {
      const int64_t step = step_indices[req];
      const int64_t dst_index = dst_indices[req];
      const int64_t src_index = src_indices != nullptr ? src_indices[req] : req;

      // A padded request carries a negative step or slot and commits nothing
      const bool valid = step >= 0 && step < src_step_size && src_index >= 0 && src_index < src_req_size &&
                         dst_index >= 0 && dst_index < dst_cache_size;
      if (valid) {
        scalar_t* __restrict__ dst_entry = dst + layer * dst_layer_stride + dst_index * dst_req_stride;
        const scalar_t* __restrict__ src_entry =
            src + layer * src_layer_stride + src_index * src_req_stride + step * src_step_stride;
        if (entry_contiguous) {
          const int64_t offset = nb * kBlockSize;
          copy_stub(dst_entry + offset, src_entry + offset, std::min(kBlockSize, elem_per_entry - offset));
        } else {
          copy_strided_stub(
              dst_entry + nb * dst_win_stride, src_entry + nb * src_win_stride, dim, dst_dim_stride, src_dim_stride);
        }
      }

      data_index_step(req, num_requests, layer, num_layers, nb, num_blocks);
    }
  });
}

}  // anonymous namespace

// Commit one accepted per-step state per request into the persistent caches,
// for every mamba layer at once:
//
//   dst[layer, dst_indices[i]] = src[layer, src_indices[i], step_indices[i]]
//
// CPU counterpart of the Triton fused_mamba_state_scatter_with_mask and
// fused_conv_window_scatter_with_mask.
//
// The AMX pool keeps conv_states dim-contiguous while the verify scratch is
// window-contiguous, so a [dim, win] entry is indexed through its own strides.
//
//   dst : [num_layers, cache_size, *entry]
//   src : [num_layers, scratch_size, steps, *entry]
//       entries are contiguous in both tensors, or 2D with any strides
//   dst_indices / step_indices : [num_requests] int32 or int64; a negative
//       entry marks a request with nothing to commit
//   src_indices : [num_requests] int32 or int64, the scratch row of each
//       request; request i reads row i without it
//
void mamba_state_scatter_with_mask_cpu(
    at::Tensor& dst,
    const at::Tensor& src,
    const at::Tensor& dst_indices,
    const at::Tensor& step_indices,
    const std::optional<at::Tensor>& src_indices) {
  CHECK_CPU(dst);
  CHECK_CPU(src);
  CHECK_GE(dst.dim(), 2);
  CHECK_EQ(src.dim(), dst.dim() + 1);
  CHECK_EQ(dst.scalar_type(), src.scalar_type());
  CHECK_EQ(dst.size(0), src.size(0));

  const int64_t entry_ndim = dst.dim() - 2;
  int64_t elem_per_entry = 1;
  bool entry_contiguous = true;
  for (int64_t d = entry_ndim - 1; d >= 0; --d) {
    const int64_t size = dst.size(d + 2);
    CHECK_EQ(size, src.size(d + 3));
    if (size != 1) {
      entry_contiguous = entry_contiguous && dst.stride(d + 2) == elem_per_entry && src.stride(d + 3) == elem_per_entry;
    }
    elem_per_entry *= size;
  }

  const std::vector<int64_t> dst_rows = load_indices(dst_indices);
  const std::vector<int64_t> steps = load_indices(step_indices);
  CHECK_EQ(dst_rows.size(), steps.size());
  std::vector<int64_t> src_rows;
  if (src_indices.has_value()) {
    src_rows = load_indices(src_indices.value());
    CHECK_EQ(src_rows.size(), steps.size());
  }

  const int64_t num_layers = dst.size(0);
  const int64_t num_requests = steps.size();
  if (num_requests == 0 || num_layers == 0 || elem_per_entry == 0) {
    return;
  }

  const bool is_2d = entry_ndim == 2;
  TORCH_CHECK(
      entry_contiguous || is_2d,
      "mamba_state_scatter_with_mask_cpu: expect contiguous entries unless they are 2D, got ",
      entry_ndim,
      " entry dims");

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kBFloat16, at::kHalf, dst.scalar_type(), "mamba_state_scatter_with_mask_kernel_impl", [&] {
        mamba_state_scatter_with_mask_kernel_impl<scalar_t>(
            dst.data_ptr<scalar_t>(),
            src.data_ptr<scalar_t>(),
            dst_rows.data(),
            steps.data(),
            src_indices.has_value() ? src_rows.data() : nullptr,
            elem_per_entry,
            entry_contiguous,
            entry_contiguous ? div_up(elem_per_entry, kBlockSize) : dst.size(3),
            is_2d ? dst.size(2) : 0,
            is_2d ? dst.stride(2) : 0,
            is_2d ? dst.stride(3) : 0,
            is_2d ? src.stride(3) : 0,
            is_2d ? src.stride(4) : 0,
            num_layers,
            num_requests,
            dst.stride(0),
            dst.stride(1),
            src.stride(0),
            src.stride(1),
            src.stride(2),
            dst.size(1),
            src.size(1),
            src.size(2));
      });
}
