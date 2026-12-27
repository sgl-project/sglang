// Warp-group matrix ops of Hopper (wgmma, PTX ISA 9.7.15): bf16 operands, fp32 accumulators.

#pragma once

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/barrier.cuh>

#include <cstdint>

namespace sglang::device::ptx {

/// Descriptor of a 128-byte-swizzled operand at `addr`. `leading_bytes` is the distance between 128-byte column blocks,
/// `stride_bytes` the distance between groups of 8 rows (1024 for a tile written by one TMA copy).
template <SmemAddress Addr>
SGL_DEVICE uint64_t wgmma_desc_sw128(Addr addr, uint32_t leading_bytes = 16, uint32_t stride_bytes = 1024) {
  return static_cast<uint64_t>((to_shared(addr) & 0x3FFFFu) >> 4) | (static_cast<uint64_t>(leading_bytes >> 4) << 16) |
         (static_cast<uint64_t>(stride_bytes >> 4) << 32) | (uint64_t{1} << 62);
}

/// Moves a descriptor by `bytes` (a multiple of 16) inside its operand.
SGL_DEVICE uint64_t wgmma_desc_offset(uint64_t desc, uint32_t bytes) {
  return desc + (bytes >> 4);
}

SGL_DEVICE void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}

SGL_DEVICE void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

/// Waits until at most `kPending` committed groups of this warp are in flight.
template <uint32_t kPending>
SGL_DEVICE void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(kPending) : "memory");
}

/// Keeps reads and writes of accumulators behind the preceding `wgmma_wait`.
template <uint32_t kNum>
SGL_DEVICE void wgmma_pin(float (&acc)[kNum]) {
#pragma unroll
  for (uint32_t i = 0; i < kNum; ++i) {
    asm volatile("" : "+f"(acc[i])::"memory");
  }
}

#define SGL_WG_R8(d, i)                                                                                               \
  "+f"((d)[(i)]), "+f"((d)[(i) + 1]), "+f"((d)[(i) + 2]), "+f"((d)[(i) + 3]), "+f"((d)[(i) + 4]), "+f"((d)[(i) + 5]), \
      "+f"((d)[(i) + 6]), "+f"((d)[(i) + 7])
#define SGL_WG_R32(d, i) SGL_WG_R8(d, i), SGL_WG_R8(d, (i) + 8), SGL_WG_R8(d, (i) + 16), SGL_WG_R8(d, (i) + 24)
#define SGL_WG_S0 "%0,%1,%2,%3,%4,%5,%6,%7"
#define SGL_WG_S8 ",%8,%9,%10,%11,%12,%13,%14,%15"
#define SGL_WG_S16 ",%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"
#define SGL_WG_S32 ",%32,%33,%34,%35,%36,%37,%38,%39"
#define SGL_WG_S40 ",%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"
#define SGL_WG_S64 ",%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79"
#define SGL_WG_S80                                                                                       \
  ",%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99"                     \
  ",%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119" \
  ",%120,%121,%122,%123,%124,%125,%126,%127"
#define SGL_WG_ASM(n, regs, a, b, p, tb, outs, ...)                                               \
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, " p ", 0;\nwgmma.mma_async.sync.aligned.m64n" #n \
               "k16.f32.bf16.bf16 {" regs "}, " a ", " b ", p, 1, 1" tb ";\n}"                    \
               : outs                                                                             \
               : __VA_ARGS__)

/// acc += (or =, without `accumulate`) A[64, 16] * B[N, 16]^T with both operands in shared memory, K-major.
/// Lane l of warp w holds rows 16 w + l / 4 (acc[4 j], acc[4 j + 1]) and that row + 8 (acc[4 j + 2], acc[4 j + 3]) at
/// columns 8 j + 2 (l % 4) and the one after it.
template <uint32_t N>
SGL_DEVICE void wgmma_m64k16_bf16(float (&acc)[N / 2], uint64_t desc_a, uint64_t desc_b, bool accumulate) {
  const auto flag = static_cast<uint32_t>(accumulate);
#define SGL_WG_IN "l"(desc_a), "l"(desc_b), "r"(flag)
#define SGL_WG_ARGS(...) __VA_ARGS__
  if constexpr (N == 16) {
    SGL_WG_ASM(16, SGL_WG_S0, "%8", "%9", "%10", ", 0, 0", SGL_WG_ARGS(SGL_WG_R8(acc, 0)), SGL_WG_IN);
  } else if constexpr (N == 32) {
    SGL_WG_ASM(
        32,
        SGL_WG_S0 SGL_WG_S8,
        "%16",
        "%17",
        "%18",
        ", 0, 0",
        SGL_WG_ARGS(SGL_WG_R8(acc, 0), SGL_WG_R8(acc, 8)),
        SGL_WG_IN);
  } else if constexpr (N == 64) {
    SGL_WG_ASM(
        64, SGL_WG_S0 SGL_WG_S8 SGL_WG_S16, "%32", "%33", "%34", ", 0, 0", SGL_WG_ARGS(SGL_WG_R32(acc, 0)), SGL_WG_IN);
  } else if constexpr (N == 80) {
    SGL_WG_ASM(
        80,
        SGL_WG_S0 SGL_WG_S8 SGL_WG_S16 SGL_WG_S32,
        "%40",
        "%41",
        "%42",
        ", 0, 0",
        SGL_WG_ARGS(SGL_WG_R32(acc, 0), SGL_WG_R8(acc, 32)),
        SGL_WG_IN);
  } else if constexpr (N == 128) {
    SGL_WG_ASM(
        128,
        SGL_WG_S0 SGL_WG_S8 SGL_WG_S16 SGL_WG_S32 SGL_WG_S40,
        "%64",
        "%65",
        "%66",
        ", 0, 0",
        SGL_WG_ARGS(SGL_WG_R32(acc, 0), SGL_WG_R32(acc, 32)),
        SGL_WG_IN);
  } else if constexpr (N == 160) {
    SGL_WG_ASM(
        160,
        SGL_WG_S0 SGL_WG_S8 SGL_WG_S16 SGL_WG_S32 SGL_WG_S40 SGL_WG_S64,
        "%80",
        "%81",
        "%82",
        ", 0, 0",
        SGL_WG_ARGS(SGL_WG_R32(acc, 0), SGL_WG_R32(acc, 32), SGL_WG_R8(acc, 64), SGL_WG_R8(acc, 72)),
        SGL_WG_IN);
  } else {
    static_assert(N == 256, "unsupported wgmma N");
    SGL_WG_ASM(
        256,
        SGL_WG_S0 SGL_WG_S8 SGL_WG_S16 SGL_WG_S32 SGL_WG_S40 SGL_WG_S64 SGL_WG_S80,
        "%128",
        "%129",
        "%130",
        ", 0, 0",
        SGL_WG_ARGS(SGL_WG_R32(acc, 0), SGL_WG_R32(acc, 32), SGL_WG_R32(acc, 64), SGL_WG_R32(acc, 96)),
        SGL_WG_IN);
  }
#undef SGL_WG_IN
#undef SGL_WG_ARGS
}

/// acc += A[64, 16] * B[16, 256] with A in registers and B in shared memory, one row of B per K index. a[2 j] packs row
/// 16 w + l / 4 and a[2 j + 1] that row + 8, at columns 8 j + 2 (l % 4) and the one after it, as `acc` of the K-major
/// form lays them out. `desc_b` needs the distance between the 128-byte column blocks of B as its leading bytes.
SGL_DEVICE void wgmma_m64n256k16_bf16_reg(float (&acc)[128], const uint32_t (&a)[4], uint64_t desc_b) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.eq.b32 p, 0, 0;\nwgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {" SGL_WG_S0
          SGL_WG_S8 SGL_WG_S16 SGL_WG_S32 SGL_WG_S40 SGL_WG_S64 SGL_WG_S80
      "}, {%128,%129,%130,%131}, %132, p, 1, 1, 1;\n}"
      : SGL_WG_R32(acc, 0), SGL_WG_R32(acc, 32), SGL_WG_R32(acc, 64), SGL_WG_R32(acc, 96)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
}

#undef SGL_WG_R8
#undef SGL_WG_R32
#undef SGL_WG_S0
#undef SGL_WG_S8
#undef SGL_WG_S16
#undef SGL_WG_S32
#undef SGL_WG_S40
#undef SGL_WG_S64
#undef SGL_WG_S80
#undef SGL_WG_ASM

}  // namespace sglang::device::ptx
