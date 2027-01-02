// ---------------------------------------------------------------------------
// sgl-kernel / MUSA compat shim for flashinfer's CUB version guard.
//
// Force-included for every MUSA TU from setup_musa.py (mcc_flags). It is a
// no-op unless the bundled CUB really lacks the legacy public FlagHeads API,
// so it does not depend on the MUSA GPU arch (mp_31 / mp_32 use the same
// headers).
//
// Why this exists
// ---------------
// include/flashinfer/sampling.cuh selects between CUB's `SubtractLeft` and the
// legacy `FlagHeads` with nvcc-only macros:
//
//   #if (__CUDACC_VER_MAJOR__ * 10000 + __CUDACC_VER_MINOR__ * 100 >= 120100)
//   #define FLASHINFER_CUB_SUBTRACTLEFT_DEFINED
//   #endif
//
// mcc (clang-based) defines neither __CUDACC_VER_MAJOR__ nor
// __CUDACC_VER_MINOR__, so the condition degenerates to `0 >= 120100` (false)
// and flashinfer falls into the CUDA-11.8 branch, calling the deprecated
// cub::BlockAdjacentDifference::FlagHeads, which was removed in CCCL 2.1.0
// (CUDA 12.1) while MUSA 5.x toolkits ship CCCL 2.x ->
//   "no member named 'FlagHeads' in 'cub::BlockAdjacentDifference<...>'".
//
// Forcing FLASHINFER_CUB_SUBTRACTLEFT_DEFINED selects the `SubtractLeft`
// branch, and a clang-based frontend requires the `template` keyword for a
// dependent-name member template call `.SubtractLeft<VEC_SIZE>(...)`.
// ---------------------------------------------------------------------------
#pragma once

#if defined(__MUSACC__)

#include <cub/cub.cuh>

#if defined(CCCL_MAJOR_VERSION) && defined(CCCL_MINOR_VERSION)
#define SGL_MUSA_CUB_LEGACY_FLAGHEADS_REMOVED \
  ((CCCL_MAJOR_VERSION > 2) || (CCCL_MAJOR_VERSION == 2 && CCCL_MINOR_VERSION >= 1))
#elif defined(CUB_MAJOR_VERSION) && defined(CUB_MINOR_VERSION)
#define SGL_MUSA_CUB_LEGACY_FLAGHEADS_REMOVED \
  ((CUB_MAJOR_VERSION > 2) || (CUB_MAJOR_VERSION == 2 && CUB_MINOR_VERSION >= 1))
#else
#define SGL_MUSA_CUB_LEGACY_FLAGHEADS_REMOVED (__MUSACC_VER_MAJOR__ >= 5)
#endif

#if SGL_MUSA_CUB_LEGACY_FLAGHEADS_REMOVED

#ifndef FLASHINFER_CUB_SUBTRACTLEFT_DEFINED
#define FLASHINFER_CUB_SUBTRACTLEFT_DEFINED
#endif

#define SubtractLeft template SubtractLeft

#endif  // SGL_MUSA_CUB_LEGACY_FLAGHEADS_REMOVED

#endif  // __MUSACC__
