#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <limits>
#include <string>

namespace sglang {

enum class ActivationKind : uint32_t {
  kSiLU,
  kGELU,
  kGELUTanh,
  kReLU2,
};

template <ActivationKind kAct, bool kFastMath>
SGL_DEVICE float apply_activation_f32(float x_f32) {
  if constexpr (kAct == ActivationKind::kSiLU) {
    return device::activation::silu<kFastMath>(x_f32);
  } else if constexpr (kAct == ActivationKind::kGELU) {
    return device::activation::gelu<kFastMath>(x_f32);
  } else if constexpr (kAct == ActivationKind::kGELUTanh) {
    return device::activation::gelu_tanh<kFastMath>(x_f32);
  } else if constexpr (kAct == ActivationKind::kReLU2) {
    return device::activation::relu2<kFastMath>(x_f32);
  } else {
    static_assert(host::dependent_false_v<decltype(kAct)>, "unsupported activation kind");
    return 0.0f;
  }
}

struct ActivationParams {
  const void* __restrict__ input;
  void* __restrict__ out;
  uint32_t hidden_dim;
  uint32_t num_tokens;
  // Optional MoE expert filtering: when expert_ids != nullptr, a token is
  // skipped if expert_ids[token_id / expert_step] == -1. expert_step is 1
  // for per-token routing and BLOCK_SIZE_M for sorted/TMA routing.
  const int32_t* __restrict__ expert_ids;
  uint32_t expert_step;
  float clamp_limit;
  // Optional sorted-layout filtering (MoE TMA down path): a row is skipped if it
  // is at or past *num_tokens_post_padded or its sorted_token_ids entry is the
  // padding sentinel (>= num_valid_tokens). Must match token_mask in fused_moe_kernel.
  const int32_t* __restrict__ sorted_token_ids;
  const int32_t* __restrict__ num_tokens_post_padded;
  uint32_t num_valid_tokens;
};

template <
    typename T,
    ActivationKind kAct,
    bool kUsePDL,
    bool kFastMath,
    bool kFilterExpert,
    bool kRoundActivation = false,
    bool kReuseInput = false,
    bool kClamp = false,
    bool kFilterSorted = false>
__global__ void act_and_mul_kernel(const __grid_constant__ ActivationParams params) {
  using namespace device;
  constexpr auto kVecSize = kMaxVecBytes / sizeof(T);
  using vec_t = AlignedVector<T, kMaxVecBytes / sizeof(T)>;
  const auto num_vecs = params.hidden_dim / kVecSize;  // per token
  const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
  const auto token_id = tid / num_vecs;

  if (token_id >= params.num_tokens) return;
  // Like expert_ids, these are moe_align_block_size outputs the up GEMM already
  // waited on (gdc_wait) before triggering this launch, so they may be read before
  // PDLWaitPrimary. The host checks that both arrays cover every row, so the three
  // loads are issued together instead of one after another.
  if constexpr (kFilterSorted) {
    const auto num_post = static_cast<uint32_t>(*params.num_tokens_post_padded);
    const auto sorted_id = static_cast<uint32_t>(params.sorted_token_ids[token_id]);
    const auto expert_id = params.expert_ids[token_id / params.expert_step];
    if (token_id >= num_post || sorted_id >= params.num_valid_tokens || expert_id == -1) return;
  } else if constexpr (kFilterExpert) {
    if (params.expert_ids[token_id / params.expert_step] == -1) return;
  }
  const auto offset = tid % num_vecs;
  const auto input_offset = token_id * (num_vecs * 2) + offset;
  const auto output_offset = kReuseInput ? input_offset : tid;
  PDLWaitPrimary<kUsePDL>();
  const auto input = assume_global(const_cast<void*>(params.input));
  vec_t gate, up;
  gate.load(input, input_offset);
  up.load(input, input_offset + num_vecs);
  const float limit = device::cast<fp32_t>(device::cast<T>(params.clamp_limit));
  vec_t out;
#pragma unroll
  for (int i = 0; i < kVecSize; ++i) {
    float gate_f32 = device::cast<fp32_t>(gate[i]);
    float up_f32 = device::cast<fp32_t>(up[i]);
    if constexpr (kClamp) {
      static_assert(kAct == ActivationKind::kSiLU);
      gate_f32 = gate_f32 > limit ? limit : gate_f32;
      up_f32 = up_f32 > limit ? limit : (up_f32 < -limit ? -limit : up_f32);
    }
    if constexpr (kRoundActivation) {
      const T activated = device::cast<T>(apply_activation_f32<kAct, kFastMath>(gate_f32));
      out[i] = device::cast<T>(device::cast<fp32_t>(activated) * up_f32);
    } else {
      out[i] = device::cast<T>(apply_activation_f32<kAct, kFastMath>(gate_f32) * up_f32);
    }
  }
  if constexpr (kReuseInput) {
    out.store(input, output_offset);
  } else {
    out.store(params.out, output_offset);
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <typename T, ActivationKind kAct, bool kUsePDL, bool kFastMath, bool kRoundActivation = false>
__global__ void act_and_mul_filtered_persistent_kernel(const __grid_constant__ ActivationParams params) {
  using namespace device;
  constexpr auto kVecSize = kMaxVecBytes / sizeof(T);
  using vec_t = AlignedVector<T, kMaxVecBytes / sizeof(T)>;
  const uint32_t num_vecs = params.hidden_dim / kVecSize;
  const uint32_t num_tokens = params.num_tokens;
  const uint32_t step = params.expert_step;
  const int32_t* __restrict__ expert_ids = params.expert_ids;
  bool pdl_waited = false;

  for (uint32_t token_id = blockIdx.x; token_id < num_tokens; token_id += gridDim.x) {
    if (expert_ids[token_id / step] == -1) continue;
    if constexpr (kUsePDL) {
      if (!pdl_waited) {
        PDLWaitPrimary<true>();
        pdl_waited = true;
      }
    }
    const uint64_t in_base = static_cast<uint64_t>(token_id) * (num_vecs * 2u);
    const uint64_t out_base = static_cast<uint64_t>(token_id) * num_vecs;
    for (uint32_t offset = threadIdx.x; offset < num_vecs; offset += blockDim.x) {
      const auto gate = device::load_as<vec_t>(params.input, in_base + offset);
      const auto up = device::load_as<vec_t>(params.input, in_base + num_vecs + offset);
      vec_t out;
#pragma unroll
      for (int i = 0; i < kVecSize; ++i) {
        const float gate_f32 = device::cast<fp32_t>(gate[i]);
        const float up_f32 = device::cast<fp32_t>(up[i]);
        if constexpr (kRoundActivation) {
          const T activated = device::cast<T>(apply_activation_f32<kAct, kFastMath>(gate_f32));
          out[i] = device::cast<T>(device::cast<fp32_t>(activated) * up_f32);
        } else {
          out[i] = device::cast<T>(apply_activation_f32<kAct, kFastMath>(gate_f32) * up_f32);
        }
      }
      device::store_as<vec_t>(params.out, out, out_base + offset);
    }
  }
  PDLTriggerSecondary<kUsePDL>();
}

struct UnaryActivationParams {
  const void* __restrict__ input;
  void* __restrict__ out;
  uint32_t num_vecs;
};

template <typename T, ActivationKind kAct, bool kUsePDL, bool kFastMath>
__global__ void act_kernel(const __grid_constant__ UnaryActivationParams params) {
  using namespace device;
  constexpr auto kVecSize = kMaxVecBytes / sizeof(T);
  using vec_t = AlignedVector<T, kMaxVecBytes / sizeof(T)>;
  const auto vec_id = blockIdx.x * blockDim.x + threadIdx.x;
  if (vec_id >= params.num_vecs) return;
  PDLWaitPrimary<kUsePDL>();
  vec_t in;
  in.load(assume_global(params.input), vec_id);
  vec_t out;
#pragma unroll
  for (int i = 0; i < kVecSize; ++i) {
    out[i] = device::cast<T>(apply_activation_f32<kAct, kFastMath>(device::cast<fp32_t>(in[i])));
  }
  out.store(params.out, vec_id);
  PDLTriggerSecondary<kUsePDL>();
}

// SiLU rounded to T depends only on the 16-bit input, so the rounded gated kernel
// can read it from a table holding every bit pattern's value instead of running
// expf and the IEEE divide per element (which made it ALU-bound at power-capped clocks).
constexpr uint32_t kSiluTableSize = 1u << 16;
constexpr uint32_t kSiluTableThreads = 1024;

template <typename T, bool kFastMath>
__global__ void silu_rounding_table_kernel(T* __restrict__ table) {
  const auto bits = static_cast<uint16_t>(blockIdx.x * blockDim.x + threadIdx.x);
  const T x = reinterpret_cast<const T&>(bits);
  table[bits] = device::cast<T>(apply_activation_f32<ActivationKind::kSiLU, kFastMath>(device::cast<fp32_t>(x)));
}

/// \brief `act_and_mul_kernel<T, kSiLU, kUsePDL, kFastMath, false, true, kReuseInput>` with the
/// rounded SiLU looked up in a shared-memory copy of the table; same bytes out.
template <typename T, bool kUsePDL, bool kReuseInput>
__global__ void __launch_bounds__(kSiluTableThreads)
    silu_and_mul_rounded_table_kernel(const __grid_constant__ ActivationParams params, const T* __restrict__ table) {
  using namespace device;
  static_assert(sizeof(T) == sizeof(uint16_t));
  constexpr auto kVecSize = kMaxVecBytes / sizeof(T);
  using vec_t = AlignedVector<T, kMaxVecBytes / sizeof(T)>;
  extern __shared__ uint16_t silu_table[];
  using table_vec_t = AlignedVector<uint16_t, 8>;
  for (uint32_t i = threadIdx.x; i < kSiluTableSize / 8; i += blockDim.x) {
    store_as<table_vec_t>(silu_table, load_as<table_vec_t>(table, i), i);
  }
  __syncthreads();

  const uint32_t num_vecs = params.hidden_dim / kVecSize;
  const uint32_t num_items = params.num_tokens * num_vecs;
  PDLWaitPrimary<kUsePDL>();
  for (uint32_t item = blockIdx.x * blockDim.x + threadIdx.x; item < num_items; item += gridDim.x * blockDim.x) {
    const uint32_t token_id = item / num_vecs;
    const uint32_t input_offset = token_id * (num_vecs * 2) + item % num_vecs;
    const auto gate = load_as<vec_t>(params.input, input_offset);
    const auto up = load_as<vec_t>(params.input, input_offset + num_vecs);
    vec_t out;
#pragma unroll
    for (int i = 0; i < kVecSize; ++i) {
      const T gate_value = gate[i];
      const uint16_t activated_bits = silu_table[reinterpret_cast<const uint16_t&>(gate_value)];
      const T activated = reinterpret_cast<const T&>(activated_bits);
      out[i] = cast<T>(cast<fp32_t>(activated) * cast<fp32_t>(up[i]));
    }
    if constexpr (kReuseInput) {
      store_as<vec_t>(const_cast<void*>(params.input), out, input_offset);
    } else {
      store_as<vec_t>(params.out, out, item);
    }
  }
  PDLTriggerSecondary<kUsePDL>();
}

// kFastMath = false reproduces eager PyTorch's activations.
template <typename T, bool kUsePDL, bool kFastMath>
struct ActivationKernel {
  static constexpr auto kVecSize = device::kMaxVecBytes / sizeof(T);
  static constexpr auto kBlockSize = 256u;
  // the SiLU table serves 16-bit types on CUDA; ROCm never selects it
#ifdef USE_ROCM
  static constexpr bool kSiluTableUnsupported = true;
#else
  static constexpr bool kSiluTableUnsupported = sizeof(T) != sizeof(uint16_t);
#endif

  using kernel_fn_t = decltype(&act_and_mul_kernel<T, ActivationKind::kSiLU, kUsePDL, kFastMath, false>);
  using unary_kernel_fn_t = decltype(&act_kernel<T, ActivationKind::kReLU2, kUsePDL, kFastMath>);

  template <
      ActivationKind kAct,
      bool kFilterExpert,
      bool kRoundActivation = false,
      bool kReuseInput = false,
      bool kFilterSorted = false>
  static constexpr kernel_fn_t activation_kernel = act_and_mul_kernel<
      T,
      kAct,
      kUsePDL,
      kFastMath,
      kFilterExpert,
      kRoundActivation,
      kReuseInput,
      false,
      kFilterSorted>;

  static_assert(device::kMaxVecBytes % sizeof(T) == 0, "unsupported data type");

  template <bool kFilterExpert, bool kRoundActivation = false, bool kReuseInput = false, bool kFilterSorted = false>
  static kernel_fn_t select_kernel(const std::string& type) {
    using namespace host;
    if (type == "silu") {
      return activation_kernel<ActivationKind::kSiLU, kFilterExpert, kRoundActivation, kReuseInput, kFilterSorted>;
    } else if (type == "gelu") {
      return activation_kernel<ActivationKind::kGELU, kFilterExpert, kRoundActivation, kReuseInput, kFilterSorted>;
    } else if (type == "gelu_tanh") {
      return activation_kernel<ActivationKind::kGELUTanh, kFilterExpert, kRoundActivation, kReuseInput, kFilterSorted>;
    } else {
      Panic("unsupported activation type: ", type);
    }
    return nullptr;
  }

  template <bool kRoundActivation = false, bool kReuseInput = false, bool kClamp = false>
  static void launch(
      const tvm::ffi::TensorView& input,
      const tvm::ffi::TensorView& out,
      const std::string& type,
      const int32_t* expert_ids,
      uint32_t expert_step,
      float clamp_limit = 0.0f,
      const int32_t* sorted_token_ids = nullptr,
      const int32_t* num_tokens_post_padded = nullptr,
      uint32_t num_valid_tokens = 0) {
    using namespace host;

    auto N = SymbolicSize{"num_tokens"};
    auto D_in = SymbolicSize{"input_width"};
    auto D_out = SymbolicSize{"output_width"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    if constexpr (kReuseInput) {
      TensorMatcher({N, D_out}).with_strides({D_in, 1}).with_dtype<T>().with_device(device_).verify(out);
    } else {
      TensorMatcher({N, D_out}).with_dtype<T>().with_device(device_).verify(out);
    }
    TensorMatcher({N, D_in})  //
        .with_dtype<T>()
        .with_device(device_)
        .verify(input);

    const auto hidden_size = static_cast<uint32_t>(D_out.unwrap());
    const auto num_tokens = static_cast<uint32_t>(N.unwrap());
    const auto device = device_.unwrap();
    if (num_tokens == 0) return;
    RuntimeCheck(hidden_size * 2 == D_in.unwrap(), "invalid activation dimension");
    RuntimeCheck(hidden_size % kVecSize == 0, "hidden size must be divisible by vector size");
    if constexpr (kReuseInput) {
      RuntimeCheck(input.data_ptr() == out.data_ptr(), "in-place activation output must alias input");
    }
    // the kernel indexes input vectors in uint32, and there are two per item
    const auto num_total_items = static_cast<uint64_t>(num_tokens) * (hidden_size / kVecSize);
    CHECK_HOST(num_total_items * 2 <= std::numeric_limits<uint32_t>::max())
        << "too many items for 32-bit indexing: " << num_total_items;
    const auto num_blocks = div_ceil(static_cast<uint32_t>(num_total_items), kBlockSize);
    const auto params = ActivationParams{
        .input = input.data_ptr(),
        .out = kReuseInput ? nullptr : out.data_ptr(),
        .hidden_dim = hidden_size,
        .num_tokens = num_tokens,
        .expert_ids = expert_ids,
        .expert_step = expert_step,
        .clamp_limit = clamp_limit,
        .sorted_token_ids = sorted_token_ids,
        .num_tokens_post_padded = num_tokens_post_padded,
        .num_valid_tokens = num_valid_tokens,
    };
    if constexpr (kClamp) {
      RuntimeCheck(type == "silu" && expert_ids == nullptr, "clamping requires unfiltered SiLU");
      const auto kernel =
          act_and_mul_kernel<T, ActivationKind::kSiLU, kUsePDL, kFastMath, false, kRoundActivation, kReuseInput, true>;
      LaunchKernel(num_blocks, kBlockSize, device).enable_pdl(kUsePDL)(kernel, params);
    } else if (sorted_token_ids != nullptr) {
      // Only the plain (non-rounding, out-of-place) path takes the sorted
      // layout; the sorted layout always comes with block-level expert_ids.
      if constexpr (kRoundActivation || kReuseInput) {
        Panic("sorted filtering is not supported for this activation variant");
      } else {
        const auto kernel = select_kernel<true, false, false, true>(type);
        LaunchKernel(num_blocks, kBlockSize, device).enable_pdl(kUsePDL)(kernel, params);
      }
    } else if (expert_ids != nullptr) {
      RuntimeCheck(expert_step > 0, "expert_step must be positive");
      if constexpr (!kReuseInput && !kClamp) {
        if (type == "silu" && num_tokens >= 1024u) {
          const uint32_t p_blocks = num_tokens < 2048u ? num_tokens : 2048u;
          const auto p_kernel =
              act_and_mul_filtered_persistent_kernel<T, ActivationKind::kSiLU, kUsePDL, kFastMath, kRoundActivation>;
          LaunchKernel(p_blocks, kBlockSize, device).enable_pdl(kUsePDL)(p_kernel, params);
          return;
        }
      }
      const auto kernel = select_kernel<true, kRoundActivation, kReuseInput>(type);
      LaunchKernel(num_blocks, kBlockSize, device).enable_pdl(kUsePDL)(kernel, params);
    } else {
      const auto kernel = select_kernel<false, kRoundActivation, kReuseInput>(type);
      LaunchKernel(num_blocks, kBlockSize, device).enable_pdl(kUsePDL)(kernel, params);
    }
  }

  static void run_activation(const tvm::ffi::TensorView input, const tvm::ffi::TensorView out, std::string type) {
    launch(input, out, type, /*expert_ids=*/nullptr, /*expert_step=*/1);
  }

  static void run_activation_with_rounding(
      const tvm::ffi::TensorView input, const tvm::ffi::TensorView out, std::string type, double clamp_limit) {
    if (clamp_limit > 0) {
      launch<true, false, true>(input, out, type, /*expert_ids=*/nullptr, /*expert_step=*/1, clamp_limit);
    } else {
      launch<true>(input, out, type, /*expert_ids=*/nullptr, /*expert_step=*/1);
    }
  }

  static void run_activation_with_rounding_input_inplace(
      const tvm::ffi::TensorView input, const tvm::ffi::TensorView out, std::string type) {
    launch<true, true>(input, out, type, /*expert_ids=*/nullptr, /*expert_step=*/1);
  }

  static void build_silu_rounding_table(const tvm::ffi::TensorView table) {
    using namespace host;
    if constexpr (kSiluTableUnsupported) {
      Panic("the SiLU table covers 16-bit types on CUDA only");
    } else {
      auto device_ = SymbolicDevice{};
      device_.set_options<kDLGPU>();
      TensorMatcher({kSiluTableSize}).with_dtype<T>().with_device(device_).verify(table);
      LaunchKernel(kSiluTableSize / 256, 256, device_.unwrap())(
          silu_rounding_table_kernel<T, kFastMath>, static_cast<T*>(table.data_ptr()));
    }
  }

  /// \brief run_activation_with_rounding[_input_inplace] for SiLU through the table.
  template <bool kReuseInput>
  static void run_silu_and_mul_rounded_table(
      const tvm::ffi::TensorView input, const tvm::ffi::TensorView out, const tvm::ffi::TensorView table) {
    using namespace host;
    if constexpr (kSiluTableUnsupported) {
      Panic("the SiLU table covers 16-bit types on CUDA only");
    } else {
      auto N = SymbolicSize{"num_tokens"};
      auto D_in = SymbolicSize{"input_width"};
      auto D_out = SymbolicSize{"output_width"};
      auto device_ = SymbolicDevice{};
      device_.set_options<kDLGPU>();
      if constexpr (kReuseInput) {
        TensorMatcher({N, D_out}).with_strides({D_in, 1}).with_dtype<T>().with_device(device_).verify(out);
      } else {
        TensorMatcher({N, D_out}).with_dtype<T>().with_device(device_).verify(out);
      }
      TensorMatcher({N, D_in}).with_dtype<T>().with_device(device_).verify(input);
      TensorMatcher({kSiluTableSize}).with_dtype<T>().with_device(device_).verify(table);
      const auto hidden_size = static_cast<uint32_t>(D_out.unwrap());
      const auto num_tokens = static_cast<uint32_t>(N.unwrap());
      const auto device = device_.unwrap();
      if (num_tokens == 0) return;
      RuntimeCheck(hidden_size * 2 == D_in.unwrap(), "invalid activation dimension");
      RuntimeCheck(hidden_size % kVecSize == 0, "hidden size must be divisible by vector size");
      if constexpr (kReuseInput) {
        RuntimeCheck(input.data_ptr() == out.data_ptr(), "in-place activation output must alias input");
      }
      // the kernel indexes input vectors in uint32, and there are two per item
      const auto num_items = static_cast<uint64_t>(num_tokens) * (hidden_size / kVecSize);
      CHECK_HOST(num_items * 2 <= std::numeric_limits<uint32_t>::max())
          << "too many items for 32-bit indexing: " << num_items;
      constexpr auto kernel = silu_and_mul_rounded_table_kernel<T, kUsePDL, kReuseInput>;
      constexpr std::size_t kSmemBytes = kSiluTableSize * sizeof(T);
      runtime::set_max_dynamic_smem_per_device<kernel>(device, kSmemBytes);
      const auto num_sm = runtime::get_sm_count(device.device_id);
      const auto per_sm = runtime::get_blocks_per_sm(kernel, kSiluTableThreads, kSmemBytes);
      const auto num_blocks = std::min<uint64_t>(
          static_cast<uint64_t>(num_sm) * std::max(per_sm, 1u), div_ceil(num_items, uint64_t{kSiluTableThreads}));
      const auto params = ActivationParams{
          .input = input.data_ptr(),
          .out = kReuseInput ? nullptr : out.data_ptr(),
          .hidden_dim = hidden_size,
          .num_tokens = num_tokens,
      };
      LaunchKernel(static_cast<uint32_t>(num_blocks), kSiluTableThreads, device, kSmemBytes)
          .enable_pdl(kUsePDL)(kernel, params, static_cast<const T*>(table.data_ptr()));
    }
  }

  static void run_silu_and_mul_rounded_table_out(
      const tvm::ffi::TensorView input, const tvm::ffi::TensorView out, const tvm::ffi::TensorView table) {
    run_silu_and_mul_rounded_table<false>(input, out, table);
  }

  static void run_silu_and_mul_rounded_table_input_inplace(
      const tvm::ffi::TensorView input, const tvm::ffi::TensorView out, const tvm::ffi::TensorView table) {
    run_silu_and_mul_rounded_table<true>(input, out, table);
  }

  static void run_activation_filtered(
      const tvm::ffi::TensorView input,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView expert_ids,
      int64_t expert_step,
      std::string type) {
    using namespace host;
    RuntimeCheck(is_type<int32_t>(expert_ids.dtype()), "expert_ids must have dtype int32");
    RuntimeCheck(expert_step >= 1, "expert_step must be positive");
    launch(input, out, type, static_cast<const int32_t*>(expert_ids.data_ptr()), static_cast<uint32_t>(expert_step));
  }

  /// \brief Gated activation over the sorted, block-padded MoE layout.
  /// \param expert_ids Per-block expert ids (-1 = non-local expert), one per expert_step rows.
  /// \param sorted_token_ids moe_align_block_size output; entries >= num_valid_tokens are padding.
  /// \param num_tokens_post_padded Device scalar; rows at or past it are padding.
  /// Rows the MoE GEMM never reads are skipped and left unwritten in out.
  static void run_activation_sorted_filtered(
      const tvm::ffi::TensorView input,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView expert_ids,
      int64_t expert_step,
      const tvm::ffi::TensorView sorted_token_ids,
      const tvm::ffi::TensorView num_tokens_post_padded,
      int64_t num_valid_tokens,
      std::string type) {
    using namespace host;
    CHECK_HOST(is_type<int32_t>(expert_ids.dtype())) << "expert_ids must have dtype int32";
    CHECK_HOST(is_type<int32_t>(sorted_token_ids.dtype())) << "sorted_token_ids must have dtype int32";
    CHECK_HOST(is_type<int32_t>(num_tokens_post_padded.dtype())) << "num_tokens_post_padded must have dtype int32";
    CHECK_HOST(expert_step >= 1) << "expert_step must be positive, got " << expert_step;
    CHECK_HOST(sorted_token_ids.numel() >= input.size(0)) << "sorted_token_ids must cover every row";
    CHECK_HOST(expert_ids.numel() * expert_step >= input.size(0)) << "expert_ids must cover every row";
    CHECK_HOST(0 <= num_valid_tokens && num_valid_tokens <= std::numeric_limits<int32_t>::max())
        << "num_valid_tokens out of range: " << num_valid_tokens;
    launch(
        input,
        out,
        type,
        static_cast<const int32_t*>(expert_ids.data_ptr()),
        static_cast<uint32_t>(expert_step),
        /*clamp_limit=*/0.0f,
        static_cast<const int32_t*>(sorted_token_ids.data_ptr()),
        static_cast<const int32_t*>(num_tokens_post_padded.data_ptr()),
        static_cast<uint32_t>(num_valid_tokens));
  }

  template <ActivationKind kAct>
  static constexpr auto unary_kernel = act_kernel<T, kAct, kUsePDL, kFastMath>;

  // Use the explicit non-const function-pointer type (mirrors select_kernel's
  // kernel_fn_t) rather than a trailing `decltype(unary_kernel<...>)` return,
  // which deduces a const-qualified pointer that clang-HIP (gfx942) refuses to
  // initialize from an lvalue / nullptr. nvcc accepts both; this form works for
  // CUDA and ROCm alike.
  static unary_kernel_fn_t select_unary_kernel(const std::string& type) {
    using namespace host;
    if (type == "relu2") {
      return ActivationKernel::template unary_kernel<ActivationKind::kReLU2>;
    } else {
      Panic("unsupported unary activation type: ", type);
    }
    return nullptr;
  }

  static void run_unary_activation(const tvm::ffi::TensorView input, const tvm::ffi::TensorView out, std::string type) {
    using namespace host;

    auto N = SymbolicSize{"num_tokens"};
    auto D = SymbolicSize{"hidden"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({N, D})  //
        .with_dtype<T>()
        .with_device(device_)
        .verify(out)
        .verify(input);

    const auto num_elems = static_cast<int64_t>(N.unwrap()) * D.unwrap();
    const auto device = device_.unwrap();
    if (num_elems == 0) return;
    RuntimeCheck(num_elems % kVecSize == 0, "num elements must be divisible by vector size");
    const auto num_vecs = num_elems / kVecSize;
    RuntimeCheck(num_vecs <= std::numeric_limits<uint32_t>::max(), "too many items for 32-bit indexing");
    const auto num_blocks = div_ceil(static_cast<uint32_t>(num_vecs), kBlockSize);
    const auto params = UnaryActivationParams{
        .input = input.data_ptr(),
        .out = out.data_ptr(),
        .num_vecs = static_cast<uint32_t>(num_vecs),
    };
    const auto kernel = select_unary_kernel(type);
    LaunchKernel(num_blocks, kBlockSize, device).enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
