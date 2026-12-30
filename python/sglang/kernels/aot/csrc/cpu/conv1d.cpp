#include "common.h"
#include "gemm.h"
#include "vec.h"
#include "vec_pack.h"

namespace {

// Convert Ctmp [M, N] float to C [M, N_out_stride] scalar_t, optionally adding bias.
template <typename scalar_t>
inline void copy_conv1d_epilogue(
    scalar_t* __restrict__ C,
    const float* __restrict__ Ctmp,
    const scalar_t* __restrict__ bias,
    int64_t M,
    int64_t N,
    int64_t ldc) {
  using fVec = at::vec::Vectorized<float>;
  constexpr int kVecSize = at::vec::Vectorized<scalar_t>::size();

  for (int64_t d = 0; d < N; d += kVecSize) {
    fVec bias0 = fVec(0.0f);
    fVec bias1 = fVec(0.0f);
    if (bias != nullptr) {
      std::tie(bias0, bias1) = load_float_vec2(bias + d);
    }

    for (int64_t m = 0; m < M; ++m) {
      auto [data0, data1] = load_float_vec2(Ctmp + m * N + d);
      if (bias != nullptr) {
        data0 = data0 + bias0;
        data1 = data1 + bias1;
      }
      store_float_vec2(C + m * ldc + d, data0, data1);
    }
  }
}

// im2col for Conv1d: input [N, IC, L] padded -> col [N*L_out, IC*kernel_size]
//
// The im2col collects elements for each output position as:
//   col[n*L_out + l, ic*kernel_size + k] = padded_input[n, ic, l*stride + k]
//
// For GEMM weight layout [OC, IC*kernel_size], K dimension = (ic, k) in row major.
//
template <typename scalar_t>
void im2col_conv1d(
    scalar_t* __restrict__ col,
    const scalar_t* __restrict__ input,
    int64_t N,
    int64_t IC,
    int64_t L,
    int64_t L_out,
    int64_t kernel_size,
    int64_t stride,
    int64_t padding) {
  // input layout: [N, IC, L]
  using bVec = at::vec::Vectorized<scalar_t>;
  constexpr int kVecSize = bVec::size();
  const int64_t K = IC * kernel_size;

  at::parallel_for(0, N * L_out, 0, [&](int64_t begin, int64_t end) {
    for (int64_t idx = begin; idx < end; ++idx) {
      int64_t n = idx / L_out;
      int64_t l = idx % L_out;

      scalar_t* col_ptr = col + idx * K;
      const scalar_t* inp_n = input + n * IC * L;

      for (int64_t ic = 0; ic < IC; ++ic) {
        const scalar_t* inp_ic = inp_n + ic * L;
        scalar_t* col_ic = col_ptr + ic * kernel_size;

        for (int64_t k = 0; k < kernel_size; ++k) {
          int64_t l_in = l * stride + k - padding;
          if (l_in >= 0 && l_in < L) {
            col_ic[k] = inp_ic[l_in];
          } else {
            col_ic[k] = scalar_t(0);
          }
        }
      }
    }
  });
}

// Conv1d kernel implementation using AMX brgemm
//
// Computes: output[n, oc, l] = sum_{ic, k} input[n, ic, l*stride+k-padding] * weight[oc, ic, k] + bias[oc]
//
// Maps to GEMM:
//   A = im2col(input) : [N*L_out, IC*kernel_size]
//   B = weight        : [OC, IC*kernel_size] packed in VNNI
//   C = output        : [N*L_out, OC]
//
template <typename scalar_t>
void conv1d_kernel_impl(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ col,
    const scalar_t* __restrict__ weight,
    const scalar_t* __restrict__ bias,
    int64_t M,  // N_batch * L_out
    int64_t OC,
    int64_t K) {  // IC * kernel_size

  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(OC, BLOCK_N);

  // col   : [M, K]
  // weight: [OC/BLOCK_N][K/2, BLOCK_N, 2] in VNNI format
  // out   : [M, OC]
  parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    alignas(64) float Ctmp[BLOCK_M * BLOCK_N];

    loop_2d<scalar_t>(mb0, mb1, nb0, nb1, BLOCK_N * K, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
      int64_t mb_start = mb * BLOCK_M;
      int64_t mb_size = std::min(M - mb_start, BLOCK_M);
      int64_t nb_start = nb * BLOCK_N;
      int64_t nb_size = std::min(OC - nb_start, BLOCK_N);

      const scalar_t* __restrict__ A = col + mb_start * K;
      const scalar_t* __restrict__ B = weight + nb_start * K;

      at::native::cpublas::brgemm(mb_size, nb_size, K, K, BLOCK_N, BLOCK_N, false, A, B, Ctmp);

      copy_conv1d_epilogue(
          out + mb_start * OC + nb_start, Ctmp, bias != nullptr ? bias + nb_start : nullptr, mb_size, nb_size, OC);
    });

    at::native::cpublas::brgemm_release();
  });
}

}  // anonymous namespace

// Pack weight for conv1d from [OC, IC, kernel_size] to VNNI format
//
//   from [OC, IC, kernel_size]
//   view [OC, IC * kernel_size]  (K = IC * kernel_size)
//   pack [OC / BLOCK_N, BLOCK_N, K]
//   to   [OC / BLOCK_N][K / 2, BLOCK_N, 2]
//
at::Tensor conv1d_weight_pack(const at::Tensor& weight) {
  CHECK_INPUT(weight);
  CHECK_DIM(3, weight);

  int64_t OC = weight.size(0);
  int64_t IC = weight.size(1);
  int64_t kernel_size = weight.size(2);
  int64_t K = IC * kernel_size;

  constexpr int64_t BLOCK_N = block_size_n();
  TORCH_CHECK(OC % BLOCK_N == 0, "conv1d_weight_pack: expect OC divisible by ", BLOCK_N);
  // K needs to be even for VNNI bf16 packing
  TORCH_CHECK(K % 2 == 0, "conv1d_weight_pack: expect IC*kernel_size to be even, got ", K);

  const int64_t NB = div_up(OC, BLOCK_N);
  at::Tensor weight_contig = weight.contiguous().view({OC, K});
  at::Tensor packed_weight = at::empty_like(weight_contig);

  AT_DISPATCH_REDUCED_FLOATING_TYPES(weight.scalar_type(), "conv1d_weight_pack", [&] {
    at::parallel_for(0, NB, 0, [&](int64_t begin, int64_t end) {
      const scalar_t* w_data = weight_contig.data_ptr<scalar_t>();
      scalar_t* packed_data = packed_weight.data_ptr<scalar_t>();

      for (int64_t nb = begin; nb < end; ++nb) {
        int64_t n = nb * BLOCK_N;
        pack_vnni<scalar_t>(packed_data + nb * BLOCK_N * K, w_data + n * K, BLOCK_N, K, K, BLOCK_N);
      }
    });
  });

  return packed_weight;
}

// Conv1d using AMX GEMM
//
// input:  [N, IC, L]
// weight: [OC, IC, kernel_size] or pre-packed VNNI
// bias:   [OC] or None
// output: [N, OC, L_out]
//
at::Tensor conv1d_cpu(
    const at::Tensor& input,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    int64_t stride,
    int64_t padding,
    bool is_vnni) {
  CHECK_CONTIGUOUS(input);
  CHECK_CPU(input);
  CHECK_DIM(3, input);
  TORCH_CHECK(stride > 0, "conv1d_cpu: stride must be positive, got ", stride);
  TORCH_CHECK(padding >= 0, "conv1d_cpu: padding must be non-negative, got ", padding);

  const int64_t N = input.size(0);
  const int64_t IC = input.size(1);
  const int64_t L = input.size(2);
  TORCH_CHECK(IC > 0, "conv1d_cpu: input channels must be positive, got ", IC);

  // weight is [OC, IC, kernel_size] or packed [OC, IC * kernel_size]
  int64_t OC, kernel_size;
  if (is_vnni) {
    // packed weight is [OC, IC * kernel_size] but we need to know kernel_size
    // infer from weight shape
    CHECK_DIM(2, weight);
    OC = weight.size(0);
    int64_t K = weight.size(1);
    TORCH_CHECK(K % IC == 0, "conv1d_cpu: packed weight K dimension must be divisible by IC");
    kernel_size = K / IC;
  } else {
    CHECK_DIM(3, weight);
    OC = weight.size(0);
    TORCH_CHECK(weight.size(1) == IC, "conv1d_cpu: weight IC mismatch");
    kernel_size = weight.size(2);
  }
  TORCH_CHECK(kernel_size > 0, "conv1d_cpu: kernel size must be positive, got ", kernel_size);

  const int64_t L_out = (L + 2 * padding - kernel_size) / stride + 1;
  const int64_t K = IC * kernel_size;
  const int64_t M = N * L_out;

  const auto st = input.scalar_type();
  if (bias.has_value()) {
    CHECK_INPUT(bias.value());
    TORCH_CHECK(bias.value().size(0) == OC, "conv1d_cpu: bias size mismatch");
    TORCH_CHECK(bias.value().scalar_type() == st, "conv1d_cpu: bias dtype mismatch");
  }

  auto packed_w = is_vnni ? weight : conv1d_weight_pack(weight);

  // allocate im2col buffer
  at::Tensor col = at::empty({M, K}, input.options());

  // allocate output [N, L_out, OC] then transpose to [N, OC, L_out]
  at::Tensor out_flat = at::empty({M, OC}, input.options());

  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "conv1d_cpu", [&] {
    // im2col
    im2col_conv1d<scalar_t>(
        col.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(), N, IC, L, L_out, kernel_size, stride, padding);

    // GEMM
    const scalar_t* bias_data = bias.has_value() ? bias.value().data_ptr<scalar_t>() : nullptr;
    conv1d_kernel_impl<scalar_t>(
        out_flat.data_ptr<scalar_t>(), col.data_ptr<scalar_t>(), packed_w.data_ptr<scalar_t>(), bias_data, M, OC, K);
  });

  // reshape from [N*L_out, OC] to [N, L_out, OC]
  return out_flat.view({N, L_out, OC});
}
