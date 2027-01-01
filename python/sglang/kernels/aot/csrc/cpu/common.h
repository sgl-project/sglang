#pragma once

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>

#include <atomic>
#include <exception>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace {

enum class CpuIsa { AMX, AMX_FP8 };

#if defined(CPU_CAPABILITY_AMX_FP8)
inline bool has_amx_fp8() {
  static const bool available = __builtin_cpu_supports("avx10.2") && __builtin_cpu_supports("amx-fp8");
  return available;
}
#endif

// Dispatch outside hot loops so the callback can use isa as a template argument.
#if defined(CPU_CAPABILITY_AMX_FP8)
#define CPU_DISPATCH_ISA(...)                 \
  [&]() -> decltype(auto) {                   \
    if (::has_amx_fp8()) {                    \
      constexpr auto isa = ::CpuIsa::AMX_FP8; \
      return __VA_ARGS__();                   \
    } else {                                  \
      constexpr auto isa = ::CpuIsa::AMX;     \
      return __VA_ARGS__();                   \
    }                                         \
  }()
#else
#define CPU_DISPATCH_ISA(...)           \
  [&]() -> decltype(auto) {             \
    constexpr auto isa = ::CpuIsa::AMX; \
    return __VA_ARGS__();               \
  }()
#endif

// dispatch bool
#define AT_DISPATCH_BOOL(BOOL_V, BOOL_NAME, ...) \
  [&] {                                          \
    if (BOOL_V) {                                \
      constexpr bool BOOL_NAME = true;           \
      return __VA_ARGS__();                      \
    } else {                                     \
      constexpr bool BOOL_NAME = false;          \
      return __VA_ARGS__();                      \
    }                                            \
  }()

#define AT_DISPATCH_BOOL2(BOOL_V1, BOOL_NAME1, BOOL_V2, BOOL_NAME2, ...) \
  [&] {                                                                  \
    if (BOOL_V1) {                                                       \
      constexpr bool BOOL_NAME1 = true;                                  \
      if (BOOL_V2) {                                                     \
        constexpr bool BOOL_NAME2 = true;                                \
        return __VA_ARGS__();                                            \
      } else {                                                           \
        constexpr bool BOOL_NAME2 = false;                               \
        return __VA_ARGS__();                                            \
      }                                                                  \
    } else {                                                             \
      constexpr bool BOOL_NAME1 = false;                                 \
      if (BOOL_V2) {                                                     \
        constexpr bool BOOL_NAME2 = true;                                \
        return __VA_ARGS__();                                            \
      } else {                                                           \
        constexpr bool BOOL_NAME2 = false;                               \
        return __VA_ARGS__();                                            \
      }                                                                  \
    }                                                                    \
  }()

// Half + BFloat16, plus one extra scalar type
#define AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES_AND(SCALARTYPE, ...) \
  AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES(__VA_ARGS__)               \
  AT_DISPATCH_CASE(SCALARTYPE, __VA_ARGS__)

#define AT_DISPATCH_REDUCED_FLOATING_TYPES_AND(SCALARTYPE, TYPE, NAME, ...) \
  AT_DISPATCH_SWITCH(TYPE, NAME, AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES_AND(SCALARTYPE, __VA_ARGS__))

// dispatch: bfloat16, float16, int8_t, fp8_e4m3, uint8_t(mxfp4/int4)
#define CPU_DISPATCH_PACKED_TYPES(TYPE, ...)                     \
  [&] {                                                          \
    switch (TYPE) {                                              \
      case at::ScalarType::BFloat16: {                           \
        using packed_t = at::BFloat16;                           \
        return __VA_ARGS__();                                    \
      }                                                          \
      case at::ScalarType::Half: {                               \
        using packed_t = at::Half;                               \
        return __VA_ARGS__();                                    \
      }                                                          \
      case at::ScalarType::Char: {                               \
        using packed_t = int8_t;                                 \
        return __VA_ARGS__();                                    \
      }                                                          \
      case at::ScalarType::Float8_e4m3fn: {                      \
        using packed_t = at::Float8_e4m3fn;                      \
        return __VA_ARGS__();                                    \
      }                                                          \
      case at::ScalarType::Byte: {                               \
        using packed_t = uint8_t;                                \
        return __VA_ARGS__();                                    \
      }                                                          \
      default:                                                   \
        TORCH_CHECK(false, "Unsupported floating data type.\n"); \
    }                                                            \
  }()

// Helper MICRO for CPU_DISPATCH_FLOATING_TYPES_EXT:
//   TYPE1: the primary dtype (input, output, weight);
//   TYPE2: defined as PARAM_T input
#define CPU_DISPATCH_TYPE1_WITH_PARAM(TYPE1, PARAM_T, ...)   \
  switch (TYPE1) {                                           \
    case at::ScalarType::BFloat16: {                         \
      using scalar_t = at::BFloat16;                         \
      using param_t = PARAM_T;                               \
      return __VA_ARGS__();                                  \
    }                                                        \
    case at::ScalarType::Half: {                             \
      using scalar_t = at::Half;                             \
      using param_t = PARAM_T;                               \
      return __VA_ARGS__();                                  \
    }                                                        \
    case at::ScalarType::Float: {                            \
      using scalar_t = float;                                \
      using param_t = PARAM_T;                               \
      return __VA_ARGS__();                                  \
    }                                                        \
    default:                                                 \
      TORCH_CHECK(false, "Unsupported floating data type."); \
  }

// Helper MICRO for CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT:
//   TYPE1: the primary dtype (input, output, weight);
//   TYPE2: defined as PARAM_T input
#define CPU_DISPATCH_TYPE1_WITH_PARAM_REDUCED(TYPE1, PARAM_T, ...) \
  switch (TYPE1) {                                                 \
    case at::ScalarType::BFloat16: {                               \
      using scalar_t = at::BFloat16;                               \
      using param_t = PARAM_T;                                     \
      return __VA_ARGS__();                                        \
    }                                                              \
    case at::ScalarType::Half: {                                   \
      using scalar_t = at::Half;                                   \
      using param_t = PARAM_T;                                     \
      return __VA_ARGS__();                                        \
    }                                                              \
    default:                                                       \
      TORCH_CHECK(false, "Unsupported floating data type.");       \
  }

// Helper MICRO for CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT:
//   TYPE1: the dtype both for scalar_t and param_t
#define CPU_DISPATCH_TYPE1_WITH_SAME_PARAM_REDUCED(TYPE1, ...)       \
  switch (TYPE1) {                                                   \
    case at::ScalarType::BFloat16: {                                 \
      using scalar_t = at::BFloat16;                                 \
      using param_t = at::BFloat16;                                  \
      return __VA_ARGS__();                                          \
    }                                                                \
    case at::ScalarType::Half: {                                     \
      using scalar_t = at::Half;                                     \
      using param_t = at::Half;                                      \
      return __VA_ARGS__();                                          \
    }                                                                \
    default:                                                         \
      TORCH_CHECK(false, "Unsupported reduced floating data type."); \
  }

// dispatch with mixed dtypes (TYPE1, TYPE2):
//   TYPE1: the primary dtype (input, output, weight);
//   TYPE2: the secondary dtype (bias, etc.).
#define CPU_DISPATCH_FLOATING_TYPES_EXT(TYPE1, TYPE2, ...)            \
  [&] {                                                               \
    if (TYPE2 == at::kFloat) {                                        \
      CPU_DISPATCH_TYPE1_WITH_PARAM(TYPE1, float, __VA_ARGS__)        \
    } else if (TYPE2 == at::ScalarType::BFloat16) {                   \
      CPU_DISPATCH_TYPE1_WITH_PARAM(TYPE1, at::BFloat16, __VA_ARGS__) \
    } else if (TYPE2 == at::ScalarType::Half) {                       \
      CPU_DISPATCH_TYPE1_WITH_PARAM(TYPE1, at::Half, __VA_ARGS__)     \
    } else {                                                          \
      TORCH_CHECK(false, "Unsupported floating data type.");          \
    }                                                                 \
  }()

// dispatch with mixed dtypes (reduced one, no float for TYPE1) (TYPE1, TYPE2):
//   TYPE1: the primary dtype (input, output, weight);
//   TYPE2: the secondary dtype (bias, etc.).
#define CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT(TYPE1, TYPE2, ...)     \
  [&] {                                                                \
    if (TYPE2 == at::kFloat) {                                         \
      CPU_DISPATCH_TYPE1_WITH_PARAM_REDUCED(TYPE1, float, __VA_ARGS__) \
    } else {                                                           \
      TORCH_CHECK(TYPE1 == TYPE2);                                     \
      CPU_DISPATCH_TYPE1_WITH_SAME_PARAM_REDUCED(TYPE1, __VA_ARGS__)   \
    }                                                                  \
  }()

#define UNUSED(x) (void)(x)

#define CHECK_CPU(x) TORCH_CHECK(x.device().type() == at::kCPU, #x " must be a CPU tensor")

#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_LAST_DIM_CONTIGUOUS(x) \
  TORCH_CHECK(x.strides()[x.strides().size() - 1] == 1, #x "must be contiguous at last dimension")

#define CHECK_INPUT(x) \
  CHECK_CPU(x);        \
  CHECK_CONTIGUOUS(x)
#define CHECK_LAST_DIM_CONTIGUOUS_INPUT(x) \
  CHECK_CPU(x);                            \
  CHECK_LAST_DIM_CONTIGUOUS(x)

#define CHECK_DIM(d, x) TORCH_CHECK(x.dim() == d, #x " must be a " #d "D tensor")

#define CHECK_EQ(a, b) TORCH_CHECK((a) == (b), "CHECK_EQ(" #a ", " #b ") failed. ", a, " vs ", b)
#define CHECK_GT(a, b) TORCH_CHECK((a) > (b), "CHECK_GT(" #a ", " #b ") failed. ", a, " vs ", b)
#define CHECK_GE(a, b) TORCH_CHECK((a) >= (b), "CHECK_GE(" #a ", " #b ") failed. ", a, " vs ", b)

template <bool is_only_lastdim_contiguous>
static inline void CHECK_INPUT_SHAPE_DTYPE(const at::Tensor& tensor, const at::IntArrayRef sizes, at::ScalarType st) {
  TORCH_CHECK(tensor.sizes() == sizes, "Input tensor shape mismatch: expected ", sizes, ", got ", tensor.sizes());
  TORCH_CHECK(tensor.scalar_type() == st, "Input tensor dtype mismatch");
  if constexpr (is_only_lastdim_contiguous) {
    CHECK_LAST_DIM_CONTIGUOUS_INPUT(tensor);
  } else {
    CHECK_INPUT(tensor);
  }
}

// [NB] Parallel Routines
//
//  * at::parallel_for - applies for most of generic use cases, this will be compiled
//                       against openmp in default torch release.
//
//  * parallel_for     - same function as above, can choose payload partition scheme in
//                       balance211, and skips OpenMP when n < threshold without
//                       throttling thread count above threshold.
//
//  * parallel_2d      - parallel for 2 dimensions, used in GEMM, etc.
//                       this one will do payload balance across 2 dimensions.
//

// grain size for each thread
constexpr int GRAIN_SIZE = 1024;

template <typename T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
inline T div_up(T x, T y) {
  return (x + y - 1) / y;
}

// you can only use at::get_thread_num() with at::parallel_for()
// as it is lazy initialized, otherwise it will always return 0.
inline int get_thread_num() {
#if defined(_OPENMP)
  return omp_get_thread_num();
#else
  return 0;
#endif
}

// balance payload across each thread
template <typename T>
inline void balance211(T n, T nth, T ith, T& n_start, T& n_end) {
#if 0
    // onednn partition pattern
    T& n_my = n_end;
    if (nth <= 1 || n == 0) {
        n_start = 0;
        n_my = n;
    } else {
        T n1 = div_up(n, nth);
        T n2 = n1 - 1;
        T T1 = n - n2 * nth;
        n_my = ith < T1 ? n1 : n2;
        n_start = ith <= T1 ? ith*n1 : T1 * n1 + (ith - T1) * n2;
    }
    n_end += n_start;
#else
  // pytorch aten partition pattern
  T n_my = div_up(n, nth);
  n_start = ith * n_my;
  n_end = std::min(n_start + n_my, n);
#endif
}

template <typename func_t>
inline void parallel_for(int64_t n, int64_t threshold, const func_t& f) {
  if (n <= 0) {
    return;
  }
#if defined(_OPENMP)
  if (n <= 1 || n < threshold || omp_in_parallel()) {
    f(0, n);
    return;
  }
  std::atomic_flag err_flag = ATOMIC_FLAG_INIT;
  std::exception_ptr eptr;
#pragma omp parallel
  {
    int64_t nth = omp_get_num_threads();
    int64_t ith = omp_get_thread_num();
    int64_t tbegin, tend;
    balance211(n, nth, ith, tbegin, tend);
    if (tbegin < tend) {
      try {
        f(tbegin, tend);
      } catch (...) {
        if (!err_flag.test_and_set()) {
          eptr = std::current_exception();
        }
      }
    }
  }
  if (eptr) {
    std::rethrow_exception(eptr);
  }
#else
  f(0, n);
#endif
}

template <typename func_t>
inline void parallel_for(int64_t n, const func_t& f) {
  parallel_for(n, 2, f);
}

// Run two parallel_for stages inside a single OpenMP parallel region separated by a barrier,
// avoiding a second fork/join (e.g., Split-K compute + reduction).
template <typename func1_t, typename func2_t>
inline void parallel_for_2stage(int64_t n1, int64_t n2, int64_t threshold2, const func1_t& f1, const func2_t& f2) {
  if (n1 <= 0 && n2 <= 0) {
    return;
  }
#if defined(_OPENMP)
  if ((n1 <= 1 && n2 < threshold2) || omp_in_parallel()) {
    if (n1 > 0) {
      f1(0, n1);
    }
    if (n2 > 0) {
      f2(0, n2);
    }
    return;
  }
  const bool parallel_stage2 = n2 >= threshold2 && n2 > 1;
  if (!parallel_stage2) {
    parallel_for(n1, f1);
    if (n2 > 0) {
      f2(0, n2);
    }
    return;
  }
  std::atomic_flag err_flag = ATOMIC_FLAG_INIT;
  std::exception_ptr eptr;
#pragma omp parallel
  {
    const int64_t nth = omp_get_num_threads();
    const int64_t ith = omp_get_thread_num();
    int64_t tbegin, tend;
    if (n1 > 0) {
      balance211(n1, nth, ith, tbegin, tend);
      if (tbegin < tend) {
        try {
          f1(tbegin, tend);
        } catch (...) {
          if (!err_flag.test_and_set()) {
            eptr = std::current_exception();
          }
        }
      }
    }
#pragma omp barrier
    if (n2 > 0 && !err_flag.test(std::memory_order_relaxed)) {
      balance211(n2, nth, ith, tbegin, tend);
      if (tbegin < tend) {
        try {
          f2(tbegin, tend);
        } catch (...) {
          if (!err_flag.test_and_set()) {
            eptr = std::current_exception();
          }
        }
      }
    }
  }
  if (eptr) {
    std::rethrow_exception(eptr);
  }
#else
  if (n1 > 0) {
    f1(0, n1);
  }
  if (n2 > 0) {
    f2(0, n2);
  }
#endif
}

// Adaptive 2D/1D partition over [0, m) x [0, n) using the full OpenMP team
// (never resizes the team via num_threads()). Minimizes per-thread tile work
// (mb_t * nb_t + m_scale * mb_t + n_scale * nb_t, where m_scale/n_scale model
// extra per-M/per-N overhead such as runtime B unpacking, breaking ties by
// aspect ratio), and falls back to a flat 1D split (<= 3 contiguous rectangles
// per thread) when 2D rounding inflates max per-thread tiles by >10% and
// n_scale <= m_scale (no extra B-panel unpack reuse along M).
template <typename func_t>
inline void parallel_2d(int m, int n, int m_scale, int n_scale, const func_t& f) {
  if (m <= 0 || n <= 0) {
    return;
  }
#if defined(_OPENMP)
  const int total = m * n;
  if (total <= 1 || omp_in_parallel()) {
    f(0, m, 0, n);
    return;
  }
  const int nth = at::get_num_threads();
  const int max_1d = div_up(total, nth);

  auto split = [](int len, int parts, int idx, int& begin, int& end) {
    int q = len / parts;
    int r = len % parts;
    begin = idx * q + std::min(idx, r);
    end = begin + q + (idx < r ? 1 : 0);
  };

  bool use_flat_1d = (m == 1 || n == 1 || total <= nth);
  int nth_m = 1;
  int nth_n = std::min(n, nth);

  if (!use_flat_1d) {
    const int nb_init = div_up(n, nth_n);
    int best_cost = m * nb_init + m_scale * m + n_scale * nb_init;
    int best_max = m * nb_init;
    float best_aspect = 1e30f;
    const int max_tm = std::min(m, nth);
    const int m_w = std::max(1, m_scale);
    const int n_w = std::max(1, n_scale);
    for (int tm = 1; tm <= max_tm; ++tm) {
      int tn = std::min(n, nth / tm);
      if (tn <= 0) {
        continue;
      }
      int mb_t = div_up(m, tm);
      int nb_t = div_up(n, tn);
      int mx = mb_t * nb_t;
      int cost = mx + m_scale * mb_t + n_scale * nb_t;
      float tile_m = static_cast<float>(m * m_w) / tm;
      float tile_n = static_cast<float>(n * n_w) / tn;
      float aspect = tile_m > tile_n ? (tile_m / tile_n) : (tile_n / tile_m);
      if (cost < best_cost || (cost == best_cost && aspect < best_aspect)) {
        best_cost = cost;
        best_max = mx;
        nth_m = tm;
        nth_n = tn;
        best_aspect = aspect;
      }
    }
    if (n_scale <= m_scale && best_max * 10 > max_1d * 11) {
      use_flat_1d = true;
    }
  }

#pragma omp parallel
  {
    const int ith = omp_get_thread_num();
    const int active_nth = omp_get_num_threads();
    // Collect rectangles and invoke `f` from a single call site to improve
    // GCC inlining of large kernel lambdas inside the OpenMP region.
    struct Rect {
      int m0, m1, n0, n1;
    };
    Rect rects[3];
    int nrects = 0;
    if (use_flat_1d) {
      int begin = 0, end = 0;
      split(total, active_nth, ith, begin, end);
      if (begin < end) {
        int mb_first = begin / n;
        int nb_first = begin % n;
        int mb_last = (end - 1) / n;
        int nb_last = (end - 1) % n + 1;
        if (mb_first == mb_last) {
          rects[nrects++] = {mb_first, mb_first + 1, nb_first, nb_last};
        } else {
          if (nb_first > 0) {
            rects[nrects++] = {mb_first, mb_first + 1, nb_first, n};
            ++mb_first;
          }
          if (nb_last == n) {
            rects[nrects++] = {mb_first, mb_last + 1, 0, n};
          } else {
            if (mb_first < mb_last) {
              rects[nrects++] = {mb_first, mb_last, 0, n};
            }
            rects[nrects++] = {mb_last, mb_last + 1, 0, nb_last};
          }
        }
      }
    } else if (ith < nth_m * nth_n) {
      int ith_m = ith / nth_n;
      int ith_n = ith % nth_n;
      int begin_m, end_m, begin_n, end_n;
      split(m, nth_m, ith_m, begin_m, end_m);
      split(n, nth_n, ith_n, begin_n, end_n);
      rects[nrects++] = {begin_m, end_m, begin_n, end_n};
    }
    for (int r = 0; r < nrects; ++r) {
      f(rects[r].m0, rects[r].m1, rects[r].n0, rects[r].n1);
    }
  }
#else
  f(0, m, 0, n);
#endif
}

template <typename func_t>
inline void parallel_2d(int m, int n, const func_t& f) {
  parallel_2d(m, n, 0, 0, f);
}

// limit max cache blocks
// when we need to do pre-unpack for weights, e.g. fp8
#define MAX_CACHE_BLOCK_SIZE 32

template <typename T>
inline int get_cache_blocks(int chunk_size) {
  // L2 2MB and ratio of 50%
  const int L2_size = 2048 * 1024 >> 1;
  return std::max(1, int(L2_size / (chunk_size * sizeof(T))));
}

template <>
inline int get_cache_blocks<at::Float8_e4m3fn>(int chunk_size) {
  // fp8 uses bf16 as accumulate type
  int cache_block_size = std::min(MAX_CACHE_BLOCK_SIZE, get_cache_blocks<at::BFloat16>(chunk_size));
  return cache_block_size > 4 ? (cache_block_size & ~1) : cache_block_size;
}

template <>
inline int get_cache_blocks<uint8_t>(int chunk_size) {
  // mxfp4 w4a16 unpacks to bf16; w4a8_int8 uses get_cache_blocks<int8_t> (1B/elem)
  int cache_block_size = std::min(MAX_CACHE_BLOCK_SIZE, get_cache_blocks<at::BFloat16>(chunk_size));
  return cache_block_size > 4 ? (cache_block_size & ~1) : cache_block_size;
}

// 2d sequential loop in range : [mb0, mb1), [nb0, nb1)
template <typename T, typename func_t>
inline void loop_2d(int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1, int64_t chunk_size, const func_t& f) {
  // get number of blocks for L2 in most inner loop
  int64_t cache_blocks_nb = get_cache_blocks<T>(chunk_size);

  // loop order: [NB / cache_blocks_nb, MB, cache_blocks_nb]
  // TODO: implement reverse order of [MB / cache_blocks_mb, NB, cache_blocks_mb]
  for (int64_t nbb = nb0; nbb < nb1; nbb += cache_blocks_nb) {
    for (int64_t mb = mb0; mb < mb1; ++mb) {
      for (int64_t nb = nbb; nb < std::min(nbb + cache_blocks_nb, nb1); ++nb) {
        f(mb, nb, nb - nbb);
      }
    }
  }
}

// data indexing for dimension collapse
template <typename T>
inline T data_index_init(T offset) {
  return offset;
}

template <typename T, typename... Args>
inline T data_index_init(T offset, T& x, const T& X, Args&&... args) {
  offset = data_index_init(offset, std::forward<Args>(args)...);
  x = offset % X;
  return offset / X;
}

inline bool data_index_step() {
  return true;
}

template <typename T, typename... Args>
inline bool data_index_step(T& x, const T& X, Args&&... args) {
  if (data_index_step(std::forward<Args>(args)...)) {
    x = ((x + 1) == X) ? 0 : (x + 1);
    return x == 0;
  }
  return false;
}

// forced unroll for perf critical path

#if __has_attribute(always_inline)
#define ALWAYS_INLINE __attribute__((__always_inline__)) inline
#else
#define ALWAYS_INLINE inline
#endif

template <int n>
struct Unroll {
  template <typename Func, typename... Args>
  ALWAYS_INLINE void operator()(const Func& f, Args... args) const {
    Unroll<n - 1>{}(f, args...);
    f(std::integral_constant<int, n - 1>{}, args...);
  }
};

template <>
struct Unroll<1> {
  template <typename Func, typename... Args>
  ALWAYS_INLINE void operator()(const Func& f, Args... args) const {
    f(std::integral_constant<int, 0>{}, args...);
  }
};

// conditional data ptr for optional tensor
template <typename T>
inline T* conditional_data_ptr(const std::optional<at::Tensor>& opt) {
  return opt.has_value() ? opt.value().data_ptr<T>() : nullptr;
}

}  // anonymous namespace
