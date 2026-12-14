// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// Ergo-1 routed experts of one decode step (<= 8 rows) as one persistent launch over every SM, with the all-reduce
// fused in (sm_107a; sm_103a with ERGO_PE_SM103; all-reduce EP over 8 ranks, MXFP4 x MXFP8). The design follows the experts stage of a
// TensorRT-LLM sm_107 megakernel: in-kernel routing, ring-window
// expert replication, an even byte cut of the touched experts' weights over the SMs, N = 8 block-scaled tcgen05 MMAs,
// the per-expert output norm from per-tile sums of squares, and the finalize all-reduce.
#pragma once

#include <sgl_kernel/once.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <stdio.h>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

// ERGO_PE_SM103 (set by the loader on sm_103a, GB300): kind::mxf8f6f4 has only K 32 there and reads E2M1 unpacked in
// shared memory (16 elements in 16 bytes), so each unit's weights come in through a 16U4_ALIGN16B tensor map (two
// 128-row x 128-element SW128 boxes, 32 KiB of shared memory per unit) and run as 8 K32 MMAs with scale ids 0..3. The
// unit image keeps its 17 KiB stride, with the weight half as its two K-halves of 128 rows x 64 B, so that one TMA
// (box {128, 256, 1}) brings in both. The ring then has 4 stages. Unset: the sm_107a kernel (every #if ERGO_PE_SM103
// below keeps the sm_107a code in its #else, unchanged).
#ifndef ERGO_PE_SM103
#define ERGO_PE_SM103 0
#endif
// This build is the FAST control loop (the same units, MMAs and results as the regular loop, which is not in this
// tree): every loop runs on the whole warp, waits on all lanes and issues from one elected lane:
// - the producer warp computes the image indices of its next 64 units lane-parallel (one per lane, two batches in
//   registers) and takes each with a shuffle; the first ring stages and lookahead prefetches go out the same way;
// - the MMA warp waits for groups of 1, 2 or 4 units (Params::flags bits 20-21) and one elected lane issues them, the
//   MMAs fully unrolled;
// - the L2 lookahead (Params::flags bits 0-7: units each CTA pulls into L2 ahead of its 8-stage ring; 4 on sm_103a);
// - the waits' watchdog reads the SM clock (clock64) instead of %globaltimer;
// - the SM's domain entry is read at entry with the routing inputs, and the second half of the rows is pulled into L1
//   there, so the quantization does not wait on a second load.
// ERGO_PE_PDL (SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_PDL=1): the launch is a programmatic dependent of the kernel before
// it (the router GEMV). Everything that reads nothing an earlier kernel writes runs before the griddepcontrol.wait:
// the SM's domain entry, the tensor-map prefetch, the barriers, the TMEM allocation, the token-scale staging and the
// router bias. Every CTA triggers its dependents once its roles are done, before its final unit (Params::flags bit
// 22: right after its wait instead, measured slower on GB300: the dependents' early CTAs slow the stream). With it the
// final units load the gains before they wait (ERGO_PE_TAIL_PREFETCH). Same units, MMAs and bits.
#ifndef ERGO_PE_PDL
#define ERGO_PE_PDL 0
#endif
// ERGO_PE_TAIL_PREFETCH (on in the ERGO_PE_PDL builds unless set): the final units load the experts' gains before
// they wait for the experts' outputs. Same values and arithmetic.
#ifndef ERGO_PE_TAIL_PREFETCH
#define ERGO_PE_TAIL_PREFETCH (ERGO_PE_PDL ? 1 : 0)
#endif
// ERGO_PE_LOCAL (SGLANG_OPT_ERGO_PE_PUSH_BOUNDARY): the build without the exchange, `run_local` only: the final units
// write this rank's routed partial to `out` for a caller that all-reduces it (the AR_NORM_FUSION push MoE boundary,
// with the shared expert's partial), then empty their slices of the Lamport copy as the exchange would, so launches
// with the exchange (the other builds, same workspace and receive area) may follow. Same partial as the one the
// exchange sums.
#ifndef ERGO_PE_LOCAL
#define ERGO_PE_LOCAL 0
#endif
// ERGO_PE_RAW_TAIL (SGLANG_OPT_ERGO_PE_RAW_TAIL, with ERGO_PE_LOCAL): the local build without its weighted sum,
// `run_local_raw` only: CTA 0 writes each token's picks in k order ({slot, window, weight}) to Params::rawMeta after
// the placement, and the final units only empty their slices of the Lamport copy (no y-flag waits, no y / sums of
// squares / gain loads, no partial store). The push MoE boundary's prologue (`ErgoPeRawPackLoad`) forms the routed
// partial from y, the sums of squares, the gains and the picks with the final unit's arithmetic and order.
#ifndef ERGO_PE_RAW_TAIL
#define ERGO_PE_RAW_TAIL 0
#endif
#if ERGO_PE_RAW_TAIL && !ERGO_PE_LOCAL
#error "ERGO_PE_RAW_TAIL is an option of the ERGO_PE_LOCAL build"
#endif
// Each build has its own names (the host code's inline statics and the kernel symbol are not shared between builds).
#if ERGO_PE_PDL && ERGO_PE_RAW_TAIL
#define ergo_persistent ergo_persistent_fast_raw_pdl
#define ErgoPersistentExperts ErgoPersistentExpertsFastRawPdl
#elif ERGO_PE_PDL && ERGO_PE_LOCAL
#define ergo_persistent ergo_persistent_fast_local_pdl
#define ErgoPersistentExperts ErgoPersistentExpertsFastLocalPdl
#elif ERGO_PE_PDL
#define ergo_persistent ergo_persistent_fast_pdl
#define ErgoPersistentExperts ErgoPersistentExpertsFastPdl
#elif ERGO_PE_RAW_TAIL
#define ergo_persistent ergo_persistent_fast_raw
#define ErgoPersistentExperts ErgoPersistentExpertsFastRaw
#elif ERGO_PE_LOCAL
#define ergo_persistent ergo_persistent_fast_local
#define ErgoPersistentExperts ErgoPersistentExpertsFastLocal
#else
#define ergo_persistent ergo_persistent_fast
#define ErgoPersistentExperts ErgoPersistentExpertsFast
#endif
#if ERGO_PE_SM103
#include <sgl_kernel/ptx/async.cuh>
#include <map>
#include <utility>
#endif

namespace sglang
{
namespace ergo_persistent
{


// ---- geometry ----------------------------------------------------------------------------------------------------
constexpr int kHidden = 8192;
constexpr int kInter = 4096;
constexpr int kExperts = 256;
constexpr int kTopK = 8;
constexpr int kRanks = 8;
constexpr int kBlock = kExperts / kRanks; // 32 experts per ring block
constexpr int kTok = 8;                   // rows of the MMA's N
constexpr int kThreads = 256;
constexpr int kChunkK = 128;                       // K of one UE8M0 scale word (4 x 32) and one B atom
constexpr int kUnitChunks = 2;                     // K 256 per unit
constexpr int kFc1Tiles = kInter / 128;            // 32
constexpr int kFc2Tiles = kHidden / 128;           // 64
constexpr int kFc1Chunks = kHidden / kChunkK;      // 64
constexpr int kFc2Chunks = kInter / kChunkK;       // 32
constexpr int kFc1Upt = kFc1Chunks / kUnitChunks;  // 32 units per FC1 tile
constexpr int kFc2Upt = kFc2Chunks / kUnitChunks;  // 16 units per FC2 tile
constexpr int kFc1Units = kFc1Tiles * kFc1Upt;     // 1024 per slot
constexpr int kFc2Units = kFc2Tiles * kFc2Upt;     // 1024 per slot
constexpr int kMaxSlots = kTok * kTopK;            // 64
#if ERGO_PE_SM103
constexpr int kStages = 4; // 33 KiB stages: 4 fit next to the X / h area
#else
constexpr int kStages = 8;
#endif
// Locality domains (the two dies): each streams the units whose weights live in its own HBM. Domain d holds FC1 tiles
// [16 d, 16 d + 16) and FC2 tiles [32 d, 32 d + 32) of every expert, as contiguous 17 KiB unit images.
constexpr int kDoms = 2;
constexpr int kFc1TilesD = kFc1Tiles / kDoms;      // 16
constexpr int kFc2TilesD = kFc2Tiles / kDoms;      // 32
constexpr int kUnitsD = kFc1TilesD * kFc1Upt;      // 512 units per slot per list per domain
static_assert(kUnitsD == kFc2TilesD * kFc2Upt, "both lists have 512 units per slot per domain");
constexpr int kImgPerWin = 2 * kUnitsD;            // unit images of one window expert in one domain
constexpr int kMaxCtaDom = 128;
constexpr int kHGroup = 8;                         // h chunks per loader copy (8 KiB)
constexpr int kHGroups = kFc2Chunks / kHGroup;     // 4
constexpr int kWBox = 128 * 64;                    // one SW64 TMA box: 128 rows x 64 B (128 E2M1)
constexpr int kUnitW = kUnitChunks * kWBox;        // 16 KiB
constexpr int kUnitSf = kUnitChunks * 512;         // 1 KiB (two 128x4 scale chunks)
constexpr int kUnitBytes = kUnitW + kUnitSf;       // 17 KiB
// A ring stage in shared memory: the unit's weights (sm_103a: unpacked, twice the bytes), then its 1 KiB of scales.
#if ERGO_PE_SM103
constexpr int kStageW = 2 * kUnitW;                // two 128 x 128 B SW128 boxes (K 0..127, K 128..255)
#else
constexpr int kStageW = kUnitW;
#endif
constexpr int kStageBytes = kStageW + kUnitSf;
constexpr int kAccs = 4;
constexpr int kFinalChunk = 512;
constexpr int kFinalPerTok = kHidden / kFinalChunk; // 16
constexpr int kW1RowBytes = kHidden / 2;            // 4096
constexpr int kW2RowBytes = kInter / 2;             // 2048

// ---- shared memory -------------------------------------------------------------------------------------------------
constexpr int kSmRing = 0;
constexpr int kSmXH = kSmRing + kStages * kStageBytes;        // X (FC1 B, 64 chunks x 1 KiB) / h (2 slots x 32 KiB)
constexpr int kSmSfbX = kSmXH + 65536;                        // 32 x 128 B token-scale blocks (2 chunks each)
constexpr int kSmSfbH = kSmSfbX + 4096;                       // 2 slots x 16 x 128 B
constexpr int kSmMisc = kSmSfbH + 4096;
constexpr int kSmBytes = kSmMisc + 4096;
constexpr int kSmAlloc = kSmBytes + 1024; // the base is rounded up to 1 KiB
static_assert(kSmAlloc <= 232448, "shared memory opt-in");
static_assert(kSmRing % 1024 == 0 && kSmXH % 1024 == 0 && kStageBytes % 1024 == 0, "swizzle atoms");

// misc area
constexpr int kMsBars = 0;
constexpr int kBarFull = 0;
constexpr int kBarEmpty = kBarFull + kStages;
constexpr int kBarAccFull = kBarEmpty + kStages;
constexpr int kBarAccEmpty = kBarAccFull + kAccs;
constexpr int kBarHReady = kBarAccEmpty + kAccs; // [FC2 list A / B][2 slot buffers][4 groups of 8 h chunks]
constexpr int kBarFc1Done = kBarHReady + 2 * 2 * 4; // the CTA's FC1 MMAs are complete (X area free)
constexpr int kBarFc2aDone = kBarFc1Done + 1;     // the CTA's FC2(A) MMAs are complete (h buffers free for B)
constexpr int kNumBars = kBarFc2aDone + 1;
static_assert(kNumBars * 8 <= 1024, "barriers");
constexpr int kMsTmem = 1024;
constexpr int kMsE = 1028;
constexpr int kMsEpoch = 1032;
constexpr int kMsSel = 1088;     // int [8][8]
constexpr int kMsW = 1344;       // float [8][8]
constexpr int kMsLocal = 1600;   // int [8][8] window id or -1
constexpr int kMsTokSlot = 1856; // int8 [8][8]
constexpr int kMsPres = 1920;    // u32 [8] block presence + [3] local presence
constexpr int kMsMoved = 1984;   // int [16]
constexpr int kMsSlotWin = 2048; // int [64]
constexpr int kMsSlotMask = 2304; // u32 [64]
constexpr int kMsEpiRed = 2560;  // float [4][8]
constexpr int kMsFinal = 2688;   // float [8] scratch of the final unit
constexpr int kMsFlagOk = 2752;  // int
constexpr int kMsProg = 2816;    // int: reserved

// ---- TMEM columns ----
constexpr uint32_t kTmD = 0;      // accumulators: 8 columns each; [32, 64): the second set (kFlagSplitAcc)
constexpr uint32_t kTmSfa = 64;   // ring stage s: [64 + 8 s, + 8), chunk c at + 4 c
constexpr uint32_t kTmSfbX = 128; // FC1 token scales: chunk c at + 2 c
constexpr uint32_t kTmSfbH = 256; // FC2 token scales: slot buffer b, chunk c at + 64 b + 2 c
constexpr uint32_t kTmCols = 512;

// ---- descriptors -----------------------------------------------------------------------------------------------------
// K-major SWIZZLE_64B (weights: 8-row x 64 B atoms 512 B apart) and SWIZZLE_128B (tokens) operand descriptors without
// their start address; version 1.
constexpr uint64_t kDescSw64 = (1ull << 16) | (static_cast<uint64_t>(512 >> 4) << 32) | (1ull << 46) | (4ull << 61);
constexpr uint64_t kDescSw128 = (1ull << 16) | (static_cast<uint64_t>(1024 >> 4) << 32) | (1ull << 46) | (2ull << 61);
// tcgen05.cp 32x128b source descriptor without its start address: 8-row x 16 B core matrices 128 B apart.
constexpr uint64_t kDescSf = (static_cast<uint64_t>(128 >> 4) << 32) | (1ull << 46);
#if ERGO_PE_SM103
// kind::mxf8f6f4 block-scaled: A E2M1 (5), B E4M3 (0), N 8, UE8M0 scales, M 128, K 32 (sm_100 / sm_103: bit 31 = 0).
constexpr uint32_t kIdesc = (5u << 7) | (0u << 10) | ((8u >> 3) << 17) | (1u << 23) | ((128u >> 4) << 24);
#else
// kind::mxf8f6f4 block-scaled: A E2M1 (5), B E4M3 (0), N 8, UE8M0 scales, M 128, K 64 (sm_107, bit 31).
constexpr uint32_t kIdesc = (5u << 7) | (0u << 10) | ((8u >> 3) << 17) | (1u << 23) | ((128u >> 4) << 24) | (1u << 31);
#endif

// Params::flags: bits 0-7 units prefetched into L2 past the ring; the rest below (tuning only, off in the release).
constexpr int kFlagSplitAcc = 2048; // the two K-halves of a chunk accumulate into two accumulators (summed by the epilogue)
constexpr int kFlagPlaceWarp = 16384; // placement in warp 0 alone (placeWarp) instead of place()
// bits 20-21: log2 of the units the MMA thread waits for before it issues them (1, 2 or 4)
constexpr int kFlagFastGroupShift = 20;
#if ERGO_PE_PDL
constexpr int kFlagPdlEarlyTrigger = 1 << 22; // the CTA triggers its dependents right after its wait, not after its roles
#endif

struct Params
{
#if ERGO_PE_SM103
    // Per domain: the weight halves of the unit images as {K 128 E2M1, 2 x 128 rows of 64 B, units 17 KiB apart},
    // 16U4_ALIGN16B, SWIZZLE_128B, box {128, 256, 1}: rows [0, 128) are K 0..127, rows [128, 256) K 128..255.
    CUtensorMap tmapW[kDoms];
#endif
    // Unit images per domain: [win][FC1: 16 tiles x 32 units | FC2: 32 tiles x 16 units][17 KiB]; a unit image is
    // two SW64 K-major boxes (128 rows x 64 B of E2M1 each, the 2 K-halves) then two 128x4 UE8M0 chunks.
    uint8_t const* wimg[kDoms];
    int16_t const* smDom; // [num SMs]: domain << 8 | index of the SM within its domain
    int smDomN;           // entries of smDom indexed by %smid (a CTA on an SM past them traps)
    int nDom[kDoms];      // SMs (CTAs) per domain
    float const* logits; // [T][256]
    float const* bias;   // [256]
    __nv_bfloat16 const* x; // [T][8192]
    float const* gain;   // [win][8192]
    float* part;          // [2 domains x 128][4 lists][128][8]
    uint32_t* partFlag;   // [2 domains x 128][4 lists]
    uint8_t* h;           // [64 slots][32 chunks][1024 B] SW128 images
    uint8_t* hsf;         // [64 slots][16 blocks][128 B]: the FC2 token-scale staging image (Rows8, zero pads)
    uint32_t* hFlag;      // [64][32]
    __nv_bfloat16* y;     // [64][8][8192]
    float* ssq;           // [64][8][64 tiles]
    uint32_t* yFlag;      // [64][64]
    __nv_bfloat16* out;   // [T][8192] this rank's partial, or (fused all-reduce) the sum over the ranks
    // Fused all-reduce (one-shot push, Lamport words, 3 rotating copies): every rank's receive area
    // [3 copies][2 planes][8 sources][8 tokens][4096 words] mapped here; nullptr: no all-reduce.
    uint32_t* arPeer[kRanks];
    __nv_bfloat16 const* shared; // optional [T][8192] shared-expert partial, reduced in plane 1
    __nv_bfloat16* sharedOut;    // [T][8192] its sum over the ranks
    // [0] epoch of the last launch (1 .. 2^32 - 1, see nextEpoch), [1] CTAs done, [2] reserved
    uint32_t* epochPtr;
    int T;
    int rank;
    int windows; // 1 or 3 (2: one predecessor)
    float scaling;
    float eps;
    int flags;
#if ERGO_PE_RAW_TAIL
    int4* rawMeta; // [8 tokens][8 picks]: {slot or -1, window, weight bits, 0}, the picks in k order
#endif
};


// ---- PTX helpers -----------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smemAddr(void const* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbarInit(uint32_t bar, uint32_t count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

__device__ __forceinline__ void mbarExpectTx(uint32_t bar, uint32_t bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbarArrive(uint32_t bar)
{
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}

// Watchdog: a wait that does not finish within 4 s records (code, CTA, thread, a, b) in host-pinned memory and traps.
__device__ int32_t* gErr;

__device__ __forceinline__ uint64_t gtime()
{
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __noinline__ void hang(int code, int a, int b)
{
    int32_t* e = gErr;
    if (e != nullptr)
    {
        volatile int32_t* v = e;
        v[0] = code;
        v[1] = static_cast<int32_t>(blockIdx.x);
        v[2] = static_cast<int32_t>(threadIdx.x);
        v[3] = a;
        v[4] = b;
        __threadfence_system();
    }
    printf("ergo_experts hang: code %d cta %d thread %d a %d b %d\n", code, blockIdx.x, threadIdx.x, a, b);
    __trap();
}

constexpr uint64_t kHangNs = 4000000000ull;



__device__ __forceinline__ bool mbarTry(uint32_t bar, uint32_t parity)
{
    uint32_t ok;
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
        "selp.u32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(ok)
        : "r"(bar), "r"(parity)
        : "memory");
    return ok != 0;
}

constexpr long long kHangCycles = 8000000000ll; // about 4 s

__device__ __forceinline__ void mbarWait(uint32_t bar, uint32_t parity, int code)
{
    if (mbarTry(bar, parity))
    {
        return;
    }
    long long const c0 = clock64();
    uint32_t i = 0;
    while (!mbarTry(bar, parity))
    {
        if ((++i & 1023u) == 0 && clock64() - c0 > kHangCycles)
        {
            hang(code, static_cast<int>(bar & 0xffff), static_cast<int>(parity));
        }
    }
}

__device__ __forceinline__ void tcFenceBefore()
{
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tcFenceAfter()
{
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tmemAlloc(uint32_t dst, uint32_t cols)
{
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(dst), "r"(cols) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tmemDealloc(uint32_t taddr, uint32_t cols)
{
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(cols) : "memory");
}

// 512 B of block scales (128x4 layout) into 4 TMEM columns, replicated over the 4 lane quarters.
__device__ __forceinline__ void utccp(uint32_t taddr, uint32_t src)
{
    uint64_t const sdesc = kDescSf | ((src & 0x3ffffu) >> 4);
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(taddr), "l"(sdesc) : "memory");
}

// As utccp, all four 8-row groups from the same 128 bytes (the N = 8 operand's rows 0-7 in every 8 lanes).
__device__ __forceinline__ void utccpRows8(uint32_t taddr, uint32_t src)
{
    uint64_t const sdesc = (1ull << 46) | ((src & 0x3ffffu) >> 4);
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(taddr), "l"(sdesc) : "memory");
}

__device__ __forceinline__ void mmaMx(uint32_t d, uint64_t adesc, uint64_t bdesc, uint32_t idesc, uint32_t sfa,
    uint32_t sfb, uint32_t acc)
{
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %6, 0;\n"
        "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n"
        "}\n" ::"r"(d),
        "l"(adesc), "l"(bdesc), "r"(idesc), "r"(sfa), "r"(sfb), "r"(acc)
        : "memory");
}

__device__ __forceinline__ void commit(uint32_t bar)
{
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bar) : "memory");
}

// 8 columns of the warp's TMEM lane quarter (lane = row), waited.
__device__ __forceinline__ void tmemLd8(uint32_t taddr, float (&v)[8])
{
    uint32_t r[8];
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
                 : "r"(taddr)
                 : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        v[i] = __uint_as_float(r[i]);
    }
}

__device__ __forceinline__ uint64_t policyEvictFirst()
{
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ void tmaLoad2d(uint32_t dst, void const* tmap, int x, int y, uint32_t bar, uint64_t policy)
{
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst),
        "l"(tmap), "r"(x), "r"(y), "r"(bar), "l"(policy)
        : "memory");
}

__device__ __forceinline__ void tmaLoad3d(
    uint32_t dst, void const* tmap, int x, int y, int z, uint32_t bar, uint64_t policy)
{
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3, %4}], [%5], %6;" ::"r"(dst),
        "l"(tmap), "r"(x), "r"(y), "r"(z), "r"(bar), "l"(policy)
        : "memory");
}

__device__ __forceinline__ void bulkLoad(uint32_t dst, void const* src, uint32_t bytes, uint32_t bar, uint64_t policy)
{
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
            dst),
        "l"(src), "r"(bytes), "r"(bar), "l"(policy)
        : "memory");
}

__device__ __forceinline__ void bulkLoadNoHint(uint32_t dst, void const* src, uint32_t bytes, uint32_t bar)
{
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
        "l"(src), "r"(bytes), "r"(bar)
        : "memory");
}

__device__ __forceinline__ void prefetchTmap(void const* tmap)
{
    asm volatile("prefetch.tensormap [%0];" ::"l"(tmap) : "memory");
}

__device__ __forceinline__ void fenceProxyAsyncShared()
{
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void fenceProxyAsyncGlobal()
{
    asm volatile("fence.proxy.async.global;" ::: "memory");
}

__device__ __forceinline__ void namedSync(int id, int threads)
{
    asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
}

__device__ __forceinline__ bool electOne()
{
    uint32_t e;
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "elect.sync _|p, 0xffffffff;\n"
        "selp.u32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(e));
    return e != 0;
}

__device__ __forceinline__ uint32_t ldAcquire(uint32_t const* p)
{
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void stRelease(uint32_t* p, uint32_t v)
{
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// One thread publishes the group's writes (ordered before it by the preceding bar.sync): fence.acq_rel + relaxed store.
__device__ __forceinline__ void publish(uint32_t* p, uint32_t v)
{
    asm volatile("fence.acq_rel.gpu;\n\tst.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void waitFlag(uint32_t const* p, uint32_t want, int code, int idx)
{
    if (ldAcquire(p) == want)
    {
        return;
    }
    long long const c0 = clock64();
    uint32_t i = 0;
    while (ldAcquire(p) != want)
    {
        if ((++i & 255u) == 0 && clock64() - c0 > kHangCycles)
        {
            hang(code, idx, static_cast<int>(ldAcquire(p)));
        }
    }
}

__device__ __forceinline__ void sts128(uint32_t addr, uint4 v)
{
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void sts32(uint32_t addr, uint32_t v)
{
    asm volatile("st.shared.u32 [%0], %1;" ::"r"(addr), "r"(v) : "memory");
}

// Two FP32 to E4M3 (RN, satfinite): lo in the low byte.
__device__ __forceinline__ uint32_t cvtE4m3x2(float lo, float hi)
{
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}

// UE8M0 exponent of an MXFP8 group: ceil(log2(max(amax, 2^-120) / 448)), clamped to [-127, 127].
// 448 = 1.75 x 2^8, so for amax = m 2^E (m in [1, 2)): ceil(log2(amax / 448)) = E - 8 + (m > 1.75); the same
// integer as the fp32 division and ceil (the quotient is a power of two only when m = 1.75).
__device__ __forceinline__ int mxExp(float amax)
{
    uint32_t const b = __float_as_uint(fmaxf(amax, 7.52316384526264e-37f)); // 2^-120
    int const e = static_cast<int>((b >> 23) & 0xffu) - 127 - 8 + ((b & 0x7fffffu) > 0x600000u ? 1 : 0);
    return e < -127 ? -127 : (e > 127 ? 127 : e);
}

// 2^-e for e in [-127, 126].
__device__ __forceinline__ float pow2Neg(int e)
{
    return __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
}

__device__ __forceinline__ uint32_t orderKey(float f)
{
    uint32_t const u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// ---- the cut (identical in every CTA) ----------------------------------------------------------------------------
// Four lists, each cut evenly over the domain's CTAs: FC1 of the slot half A = [0, EA), FC1 of B = [EA, E), FC2 of A,
// FC2 of B. A CTA streams its parts in that order, so FC2(A)'s h is produced while FC1(B) streams and FC2(B)'s while
// FC2(A) streams: no list waits on the one right before it.
constexpr int kLists = 4;


struct Cut
{
    int E, EA;
    int dom, didx, G; // the CTA's domain, its index there, CTAs in the domain
    int a[kLists], b[kLists];
    int U[kLists];
    int n[kLists + 1]; // units of the CTA before list L; n[4]: all
};

__device__ __forceinline__ int upt(int fc)
{
    return fc == 0 ? kFc1Upt : kFc2Upt;
}

// log2 of the units per tile (32 for FC1, 16 for FC2): unit decodes are shifts, not divisions.
__device__ __forceinline__ int uptLog(int fc)
{
    static_assert(kFc1Upt == 32 && kFc2Upt == 16, "units per tile");
    return 5 - fc;
}

__device__ __forceinline__ int listFc(int L)
{
    return L >> 1;
}

__device__ __forceinline__ int listSlot0(Cut const& c, int L)
{
    return (L & 1) ? c.EA : 0;
}

__device__ __forceinline__ void makeCut(Cut& c, int E, int dom, int didx, int G)
{
    c.E = E;
    c.EA = (E + 1) >> 1;
    c.dom = dom;
    c.didx = didx;
    c.G = G;
    c.n[0] = 0;
#pragma unroll
    for (int L = 0; L < kLists; ++L)
    {
        c.U[L] = ((L & 1) ? E - c.EA : c.EA) * kUnitsD;
        c.a[L] = (c.U[L] * didx) / G;
        c.b[L] = (c.U[L] * (didx + 1)) / G;
        c.n[L + 1] = c.n[L] + c.b[L] - c.a[L];
    }
}

// The index (in the CTA's domain) of the CTA whose range holds unit u of list L.
__device__ __forceinline__ int ctaOfUnit(Cut const& c, int L, int u)
{
    return (c.G * (u + 1) - 1) / c.U[L];
}

// Unit j of the CTA's part of list L: the last tile's units first (the only tile that can continue on the next CTA,
// so its partial goes out before this CTA waits for any other CTA's partial), then the earlier tiles, descending.
__device__ __forceinline__ int listUnit(Cut const& c, int L, int j)
{
    int const sh = uptLog(listFc(L));
    int const n = 1 << sh;
    int const a = c.a[L];
    int const lastLo = ((c.b[L] - 1) >> sh) << sh;
    int const lastFrom = lastLo > a ? lastLo : a;
    int const nLast = c.b[L] - lastFrom;
    if (j < nLast)
    {
        return lastFrom + j;
    }
    int const jj = j - nLast;
    int const lo = lastLo - n * (1 + (jj >> sh));
    return (lo > a ? lo : a) + (jj & (n - 1));
}

__device__ __forceinline__ void unitAt(Cut const& c, int j, int& L, int& u)
{
    L = 0;
#pragma unroll
    for (int i = 1; i < kLists; ++i)
    {
        L += j >= c.n[i] ? 1 : 0;
    }
    u = listUnit(c, L, j - c.n[L]);
}

// Unit u of the domain's list L: its slot, global tile, k-block and index r in the slot's list.
__device__ __forceinline__ void decodeUnit(Cut const& c, int L, int u, int& slot, int& tile, int& kb, int& r)
{
    int const fc = listFc(L);
    int const sh = uptLog(fc);
    static_assert(kUnitsD == 512, "slot shift");
    slot = listSlot0(c, L) + (u >> 9);
    r = u & (kUnitsD - 1);
    int const tl = r >> sh;
    kb = r & ((1 << sh) - 1);
    tile = c.dom * (fc == 0 ? kFc1TilesD : kFc2TilesD) + tl;
}

__device__ __forceinline__ uint8_t const* unitSrc(Params const& p, Cut const& c, int fc, int slot, int r, int const* slotWin)
{
    return p.wimg[c.dom] + (static_cast<size_t>(slotWin[slot]) * kImgPerWin + fc * kUnitsD + r) * kUnitBytes;
}

// ---- routing (warp t = token t) ------------------------------------------------------------------------------------
struct RouteIn
{
    float4 l0, l1, b0, b1;
};

// The routing inputs of warp t's token, loaded first thing in the kernel.
__device__ __forceinline__ RouteIn routeLoad(Params const& p)
{
    int const t = threadIdx.x >> 5;
    int const lane = threadIdx.x & 31;
    RouteIn r;
    int const tt = t < p.T ? t : 0;
    r.l0 = __ldg(reinterpret_cast<float4 const*>(p.logits + tt * kExperts + 8 * lane));
    r.l1 = __ldg(reinterpret_cast<float4 const*>(p.logits + tt * kExperts + 8 * lane + 4));
    r.b0 = __ldg(reinterpret_cast<float4 const*>(p.bias + 8 * lane));
    r.b1 = __ldg(reinterpret_cast<float4 const*>(p.bias + 8 * lane + 4));
    return r;
}

#if ERGO_PE_PDL
// routeLoad in two halves: the bias (a weight) before the griddepcontrol.wait, the logits after it.
__device__ __forceinline__ void routeLoadBias(Params const& p, RouteIn& r)
{
    int const lane = threadIdx.x & 31;
    r.b0 = __ldg(reinterpret_cast<float4 const*>(p.bias + 8 * lane));
    r.b1 = __ldg(reinterpret_cast<float4 const*>(p.bias + 8 * lane + 4));
}

__device__ __forceinline__ void routeLoadLogits(Params const& p, RouteIn& r)
{
    int const t = threadIdx.x >> 5;
    int const lane = threadIdx.x & 31;
    int const tt = t < p.T ? t : 0;
    // after the wait: plain (L1-allocating) loads would be fine too, the logits are new to this grid
    r.l0 = __ldcg(reinterpret_cast<float4 const*>(p.logits + tt * kExperts + 8 * lane));
    r.l1 = __ldcg(reinterpret_cast<float4 const*>(p.logits + tt * kExperts + 8 * lane + 4));
}

__device__ __forceinline__ void pdlWait()
{
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void pdlTrigger()
{
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
#endif

__device__ __forceinline__ void route(Params const& p, uint8_t* ms, RouteIn const& ri)
{
    int const t = threadIdx.x >> 5;
    int const lane = threadIdx.x & 31;
    if (t >= p.T)
    {
        return;
    }
    float4 const l0 = ri.l0, l1 = ri.l1, b0 = ri.b0, b1 = ri.b1;
    float const lg[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
    float const bs[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    float score[8];
    uint32_t key[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        score[j] = 1.0f / (1.0f + expf(-lg[j]));
        key[j] = orderKey(score[j] + bs[j]);
    }
    int* sel = reinterpret_cast<int*>(ms + kMsSel) + t * kTopK;
    float* wS = reinterpret_cast<float*>(ms + kMsW) + t * kTopK;
    // The lane's 8 keys (selection key, then 255 - e: the lower expert id wins a tie), sorted once (Batcher's
    // odd-even merge, as the reference kernel's rtSort8); then per pick one max over the lanes' heads, and the
    // winner shifts its list.
    uint64_t k64[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        k64[j] = (static_cast<uint64_t>(key[j]) << 32) | (255u - static_cast<uint32_t>(8 * lane + j));
    }
    auto cas = [](uint64_t& a, uint64_t& b)
    {
        uint64_t const hi = a > b ? a : b;
        uint64_t const lo = a > b ? b : a;
        a = hi;
        b = lo;
    };
    cas(k64[0], k64[1]), cas(k64[2], k64[3]), cas(k64[4], k64[5]), cas(k64[6], k64[7]);
    cas(k64[0], k64[2]), cas(k64[1], k64[3]), cas(k64[4], k64[6]), cas(k64[5], k64[7]);
    cas(k64[1], k64[2]), cas(k64[5], k64[6]);
    cas(k64[0], k64[4]), cas(k64[1], k64[5]), cas(k64[2], k64[6]), cas(k64[3], k64[7]);
    cas(k64[2], k64[4]), cas(k64[3], k64[5]);
    cas(k64[1], k64[2]), cas(k64[3], k64[4]), cas(k64[5], k64[6]);
#pragma unroll 1
    for (int k = 0; k < kTopK; ++k)
    {
        uint32_t const hi = static_cast<uint32_t>(k64[0] >> 32);
        uint32_t const lo = static_cast<uint32_t>(k64[0]);
        uint32_t const mh = __reduce_max_sync(0xffffffffu, hi);
        uint32_t const ml = __reduce_max_sync(0xffffffffu, hi == mh ? lo : 0u);
        bool const win = hi == mh && lo == ml;
        int const e = 255 - static_cast<int>(ml);
        int const owner = e >> 3;
        int const je = e & 7;
        float sc = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            sc = j == je ? score[j] : sc;
        }
        float const pk = __shfl_sync(0xffffffffu, sc, owner);
#pragma unroll
        for (int j = 0; j < 7; ++j)
        {
            k64[j] = win ? k64[j + 1] : k64[j];
        }
        k64[7] = win ? 0ull : k64[7];
        if (lane == 0)
        {
            sel[k] = e;
            wS[k] = pk;
        }
    }
    __syncwarp();
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k)
    {
        sum += wS[k];
    }
    float const w = wS[lane & (kTopK - 1)];
    __syncwarp();
    float const norm = sum > 0.0f ? sum : 1.0f;
    if (lane < kTopK)
    {
        wS[lane] = __fdiv_rn(w, norm) * p.scaling;
    }
    __syncwarp();
}

// ---- placement (the reference kernel's windows.place: three windows; generalized to 1 or 2) and the slot list ----
__device__ __forceinline__ void place(Params const& p, uint8_t* ms)
{
    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const nPick = p.T * kTopK;
    uint32_t* presence = reinterpret_cast<uint32_t*>(ms + kMsPres);
    int* m12 = reinterpret_cast<int*>(ms + kMsMoved);
    int const* sel = reinterpret_cast<int const*>(ms + kMsSel);
    if (tid < 16)
    {
        presence[tid] = 0u;
    }
    if (tid < kMaxSlots)
    {
        reinterpret_cast<uint32_t*>(ms + kMsSlotMask)[tid] = 0u;
    }
    __syncthreads();
    if (tid < nPick)
    {
        int const e = sel[tid];
        atomicOr(presence + (e >> 5), 1u << (e & 31));
    }
    __syncthreads();
    if (tid < 32)
    {
        int const W = p.windows;
        int const load = lane < kRanks ? __popc(presence[lane]) : 0;
        int moved1 = 0, moved2 = 0;
        if (W > 1)
        {
            int const D = static_cast<int>(__reduce_add_sync(0xffffffffu, static_cast<uint32_t>(load)));
            // The smallest feasible maximum: ceil(D / 8) and every arc of n blocks over its min(n + W - 1, 8) ranks.
            int tr = 0;
            int arc = 0;
#pragma unroll
            for (int n = 1; n < kRanks; ++n)
            {
                arc += __shfl_sync(0xffffffffu, load, (lane - n + 1) & 7);
                int const reach = n + W - 1 < kRanks ? n + W - 1 : kRanks;
                tr = max(tr, (arc + reach - 1) / reach);
            }
            int const Tm = max((D + kRanks - 1) / kRanks,
                static_cast<int>(__reduce_max_sync(0xffffffffu, static_cast<uint32_t>(lane < kRanks ? tr : 0))));
            // c: experts crossing the edge lane -> lane + 1 in the smallest flow of maximum Tm.
            int c = 0;
            arc = 0;
#pragma unroll
            for (int n = 1; n <= kRanks; ++n)
            {
                arc += __shfl_sync(0xffffffffu, load, (lane - n + 1) & 7);
                c = max(c, arc - n * Tm);
            }
            int const lv0 = min(c, load);
            if (W >= 3)
            {
                int const cNext = __shfl_sync(0xffffffffu, c, (lane + 1) & 7);
                int const lv0Next = __shfl_sync(0xffffffffu, lv0, (lane + 1) & 7);
                int const lv1 = min(max(0, cNext - lv0Next), lv0);
                moved1 = lv0 - lv1;
                moved2 = lv1;
            }
            else
            {
                moved1 = lv0;
            }
        }
        if (lane < kRanks)
        {
            m12[lane] = moved1;
            m12[kRanks + lane] = moved2;
        }
    }
    __syncthreads();
    int* local = reinterpret_cast<int*>(ms + kMsLocal);
    int const rank = p.rank;
    if (tid < nPick)
    {
        int const e = sel[tid];
        int const b = e >> 5;
        int const i = e & 31;
        int const pos = __popc(static_cast<uint32_t>(static_cast<uint64_t>(presence[b]) >> (i + 1)));
        int const mv2 = m12[kRanks + b];
        int const mv1 = m12[b];
        int const runsOn = pos < mv2 ? ((b + 2) & 7) : pos < mv2 + mv1 ? ((b + 1) & 7) : b;
        int const id = runsOn == rank ? ((rank - b) & 7) * kBlock + i : -1;
        local[tid] = id;
        if (id >= 0)
        {
            atomicOr(presence + 8 + (id >> 5), 1u << (id & 31));
        }
    }
    __syncthreads();
    uint32_t const lp0 = presence[8], lp1 = presence[9], lp2 = presence[10];
    auto prefix = [&](int id)
    {
        int const w = id >> 5;
        uint32_t const below = (1u << (id & 31)) - 1u;
        return (w > 0 ? __popc(lp0) : 0) + (w > 1 ? __popc(lp1) : 0)
            + __popc((w == 0 ? lp0 : w == 1 ? lp1 : lp2) & below);
    };
    int const E = __popc(lp0) + __popc(lp1) + __popc(lp2);
    int* slotWin = reinterpret_cast<int*>(ms + kMsSlotWin);
    uint32_t* slotMask = reinterpret_cast<uint32_t*>(ms + kMsSlotMask);
    int8_t* tokSlot = reinterpret_cast<int8_t*>(ms + kMsTokSlot);
    if (tid < 3 * kBlock)
    {
        uint32_t const w = tid < 32 ? lp0 : tid < 64 ? lp1 : lp2;
        if ((w >> (tid & 31)) & 1u)
        {
            slotWin[prefix(tid)] = tid;
        }
    }
    if (tid < kTok * kTopK)
    {
        int8_t s = -1;
        if (tid < nPick)
        {
            int const id = local[tid];
            if (id >= 0)
            {
                s = static_cast<int8_t>(prefix(id));
                atomicOr(slotMask + s, 1u << (tid >> 3));
            }
        }
        tokSlot[tid] = s;
    }
    if (tid == 0)
    {
        *reinterpret_cast<int*>(ms + kMsE) = E;
    }
    __syncthreads();
}

// As place(), in warp 0 alone (warp-synchronous; the reference kernel's placeWarp): lane l holds picks l and l + 32;
// presence words are warp OR-reductions; the flow is place()'s. Same window ids, slots and order; the caller runs one
// __syncthreads.
__device__ __forceinline__ void placeWarp(Params const& p, uint8_t* ms)
{
    int const lane = threadIdx.x & 31;
    int const nPick = p.T * kTopK;
    int const* sel = reinterpret_cast<int const*>(ms + kMsSel);
    uint32_t* slotMask = reinterpret_cast<uint32_t*>(ms + kMsSlotMask);
    slotMask[lane] = 0u;
    slotMask[lane + 32] = 0u;
    int const e0 = lane < nPick ? sel[lane] : -1;
    int const e1 = lane + 32 < nPick ? sel[lane + 32] : -1;
    uint32_t presence[kRanks];
#pragma unroll
    for (int b = 0; b < kRanks; ++b)
    {
        uint32_t const v = (e0 >= 0 && (e0 >> 5) == b ? 1u << (e0 & 31) : 0u)
            | (e1 >= 0 && (e1 >> 5) == b ? 1u << (e1 & 31) : 0u);
        presence[b] = __reduce_or_sync(0xffffffffu, v);
    }
    uint32_t myPres = 0;
#pragma unroll
    for (int b = 0; b < kRanks; ++b)
    {
        myPres = lane == b ? presence[b] : myPres;
    }
    int const W = p.windows;
    int const load = lane < kRanks ? __popc(myPres) : 0;
    int moved1 = 0, moved2 = 0;
    if (W > 1)
    {
        int const D = static_cast<int>(__reduce_add_sync(0xffffffffu, static_cast<uint32_t>(load)));
        int tr = 0;
        int arc = 0;
#pragma unroll
        for (int n = 1; n < kRanks; ++n)
        {
            arc += __shfl_sync(0xffffffffu, load, (lane - n + 1) & 7);
            int const reach = n + W - 1 < kRanks ? n + W - 1 : kRanks;
            tr = max(tr, (arc + reach - 1) / reach);
        }
        int const Tm = max((D + kRanks - 1) / kRanks,
            static_cast<int>(__reduce_max_sync(0xffffffffu, static_cast<uint32_t>(lane < kRanks ? tr : 0))));
        int cf = 0;
        arc = 0;
#pragma unroll
        for (int n = 1; n <= kRanks; ++n)
        {
            arc += __shfl_sync(0xffffffffu, load, (lane - n + 1) & 7);
            cf = max(cf, arc - n * Tm);
        }
        int const lv0 = min(cf, load);
        if (W >= 3)
        {
            int const cNext = __shfl_sync(0xffffffffu, cf, (lane + 1) & 7);
            int const lv0Next = __shfl_sync(0xffffffffu, lv0, (lane + 1) & 7);
            int const lv1 = min(max(0, cNext - lv0Next), lv0);
            moved1 = lv0 - lv1;
            moved2 = lv1;
        }
        else
        {
            moved1 = lv0;
        }
    }
    int const rank = p.rank;
    auto localId = [&](int e)
    {
        if (e < 0)
        {
            return -1;
        }
        int const b = e >> 5;
        int const i = e & 31;
        uint32_t pb = 0;
#pragma unroll
        for (int k = 0; k < kRanks; ++k)
        {
            pb = k == b ? presence[k] : pb;
        }
        int const pos = __popc(static_cast<uint32_t>(static_cast<uint64_t>(pb) >> (i + 1)));
        return pos; // the block's moved counts are applied by the caller (they need shuffles from lane b)
    };
    int const pos0 = localId(e0), pos1 = localId(e1);
    int const b0 = e0 >= 0 ? e0 >> 5 : 0, b1 = e1 >= 0 ? e1 >> 5 : 0;
    int const mv1a = __shfl_sync(0xffffffffu, moved1, b0), mv2a = __shfl_sync(0xffffffffu, moved2, b0);
    int const mv1b = __shfl_sync(0xffffffffu, moved1, b1), mv2b = __shfl_sync(0xffffffffu, moved2, b1);
    auto winId = [&](int e, int pos, int mv1, int mv2)
    {
        if (e < 0)
        {
            return -1;
        }
        int const b = e >> 5;
        int const runsOn = pos < mv2 ? ((b + 2) & 7) : pos < mv2 + mv1 ? ((b + 1) & 7) : b;
        return runsOn == rank ? ((rank - b) & 7) * kBlock + (e & 31) : -1;
    };
    int const id0 = winId(e0, pos0, mv1a, mv2a), id1 = winId(e1, pos1, mv1b, mv2b);
    uint32_t lp[3];
#pragma unroll
    for (int w = 0; w < 3; ++w)
    {
        uint32_t const v = (id0 >= 0 && (id0 >> 5) == w ? 1u << (id0 & 31) : 0u)
            | (id1 >= 0 && (id1 >> 5) == w ? 1u << (id1 & 31) : 0u);
        lp[w] = __reduce_or_sync(0xffffffffu, v);
    }
    auto prefix = [&](int id)
    {
        int const w = id >> 5;
        uint32_t const below = (1u << (id & 31)) - 1u;
        return (w > 0 ? __popc(lp[0]) : 0) + (w > 1 ? __popc(lp[1]) : 0)
            + __popc((w == 0 ? lp[0] : w == 1 ? lp[1] : lp[2]) & below);
    };
    int const E = __popc(lp[0]) + __popc(lp[1]) + __popc(lp[2]);
    int* slotWin = reinterpret_cast<int*>(ms + kMsSlotWin);
    int8_t* tokSlot = reinterpret_cast<int8_t*>(ms + kMsTokSlot);
    int* local = reinterpret_cast<int*>(ms + kMsLocal);
    __syncwarp();
    int const s0 = id0 >= 0 ? prefix(id0) : -1;
    int const s1 = id1 >= 0 ? prefix(id1) : -1;
    if (s0 >= 0)
    {
        slotWin[s0] = id0;
        atomicOr(slotMask + s0, 1u << (lane >> 3));
    }
    if (s1 >= 0)
    {
        slotWin[s1] = id1;
        atomicOr(slotMask + s1, 1u << ((lane + 32) >> 3));
    }
    tokSlot[lane] = static_cast<int8_t>(s0);
    tokSlot[lane + 32] = static_cast<int8_t>(s1);
    local[lane] = id0;
    local[lane + 32] = id1;
    if (lane == 0)
    {
        *reinterpret_cast<int*>(ms + kMsE) = E;
    }
}

// ---- X: MXFP8 quantization of the 8 rows into the FC1 B operand (SW128) and the token-scale staging ----------------
// Thread g quantizes group g (32 elements) of every token; tokens go in batches of 4 (16 loads in flight per thread).
constexpr int kQBatch = 4;

__device__ __forceinline__ void loadX(Params const& p, int t0, uint4 (&v)[kQBatch][4])
{
    int const g = threadIdx.x;
#pragma unroll
    for (int b = 0; b < kQBatch; ++b)
    {
        int const t = t0 + b;
#pragma unroll
        for (int q = 0; q < 4; ++q)
        {
            v[b][q] = t < p.T ? __ldg(reinterpret_cast<uint4 const*>(p.x + static_cast<size_t>(t) * kHidden + 32 * g) + q)
                              : make_uint4(0, 0, 0, 0);
        }
    }
}

__device__ __forceinline__ void quantBatch(uint8_t* sm, int t0, uint4 const (&v)[kQBatch][4])
{
    int const g = threadIdx.x;
    int const c = g >> 2;
    int const k = g & 3;
    uint32_t const xh = smemAddr(sm + kSmXH);
    uint8_t* sfb = sm + kSmSfbX;
#pragma unroll
    for (int b = 0; b < kQBatch; ++b)
    {
        int const t = t0 + b;
        float f[32];
#pragma unroll
        for (int q = 0; q < 4; ++q)
        {
            uint32_t const w4[4] = {v[b][q].x, v[b][q].y, v[b][q].z, v[b][q].w};
#pragma unroll
            for (int r = 0; r < 4; ++r)
            {
                f[8 * q + 2 * r] = __uint_as_float(w4[r] << 16);
                f[8 * q + 2 * r + 1] = __uint_as_float(w4[r] & 0xffff0000u);
            }
        }
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j)
        {
            amax = fmaxf(amax, fabsf(f[j]));
        }
        int const e = mxExp(amax);
        float const sc = pow2Neg(e);
        uint32_t wd[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            uint32_t const lo = cvtE4m3x2(f[4 * j] * sc, f[4 * j + 1] * sc);
            uint32_t const hi = cvtE4m3x2(f[4 * j + 2] * sc, f[4 * j + 3] * sc);
            wd[j] = lo | (hi << 16);
        }
        // bytes [32 k, 32 k + 32) of row t in chunk c: 16-byte pieces 2 k and 2 k + 1, swizzled by the row
        uint32_t const atom = xh + c * 1024 + t * 128;
        sts128(atom + ((((2 * k) ^ t) & 7) << 4), make_uint4(wd[0], wd[1], wd[2], wd[3]));
        sts128(atom + ((((2 * k + 1) ^ t) & 7) << 4), make_uint4(wd[4], wd[5], wd[6], wd[7]));
        sfb[(c >> 1) * 128 + t * 16 + (c & 1) * 8 + k] = static_cast<uint8_t>(e + 127);
    }
}

// ---- roles -------------------------------------------------------------------------------------------------------
// The producer also pulls unit j + ahead into L2 (one bulk prefetch of its 17 KiB image) when it loads unit j;
// ahead = Params::flags bits 0-7.
__device__ __forceinline__ int l2Ahead(Params const& p)
{
    return p.flags & 255;
}

__device__ __forceinline__ void prefetchUnitL2(Params const& p, Cut const& c, int j, int const* slotWin)
{
    int L, u, slot, tile, kb, r;
    unitAt(c, j, L, u);
    decodeUnit(c, L, u, slot, tile, kb, r);
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(unitSrc(p, c, listFc(L), slot, r, slotWin)),
        "r"(static_cast<uint32_t>(kUnitBytes))
        : "memory");
}


// Unit j's image index in its domain: [win][FC1 | FC2][512] units.
__device__ __forceinline__ int unitZ(Cut const& c, int j, int const* slotWin)
{
    int L, u, slot, tile, kb, r;
    unitAt(c, j, L, u);
    decodeUnit(c, L, u, slot, tile, kb, r);
    return slotWin[slot] * kImgPerWin + listFc(L) * kUnitsD + r;
}

// Unit image z into ring stage st (an elected lane).
__device__ __forceinline__ void issueZ(Params const& p, uint32_t smBase, uint32_t barBase, int dom, int st, int z,
    uint64_t policy)
{
    uint32_t const full = barBase + 8 * (kBarFull + st);
    uint32_t const dst = smBase + kSmRing + st * kStageBytes;
    uint8_t const* const src = p.wimg[dom] + static_cast<size_t>(z) * kUnitBytes;
    // the transaction count is the global bytes in both cases (16U4_ALIGN16B counts the packed bytes)
    mbarExpectTx(full, kUnitBytes);
#if ERGO_PE_SM103
    tmaLoad3d(dst, &p.tmapW[dom], 0, 0, z, full, policy);
    bulkLoad(dst + kStageW, src + kUnitW, kUnitSf, full, policy);
#else
    bulkLoad(dst, src, kUnitBytes, full, policy);
#endif
}

// The first ring stages and the first lookahead prefetches, by warp 0 before the quantization: lane-parallel indices,
// then one elected lane per copy (single-lane copies from a divergent warp were measured slow on GB300).
__device__ __forceinline__ void earlyFast(Params const& p, uint32_t smBase, uint32_t barBase, Cut const& c,
    int const* slotWin, int nEarly)
{
    int const lane = threadIdx.x & 31;
    int const n = c.n[kLists];
    int const nPre = min(nEarly + l2Ahead(p), n);
    uint64_t const policy = policyEvictFirst();
    uint8_t const* const img = p.wimg[c.dom];
#pragma unroll 1
    for (int j0 = 0; j0 < nPre; j0 += 32)
    {
        int const z = j0 + lane < nPre ? unitZ(c, j0 + lane, slotWin) : 0;
        int const m = min(32, nPre - j0);
#pragma unroll 1
        for (int k = 0; k < m; ++k)
        {
            int const zk = __shfl_sync(0xffffffffu, z, k);
            if (electOne())
            {
                int const j = j0 + k;
                if (j < nEarly)
                {
                    issueZ(p, smBase, barBase, c.dom, j, zk, policy);
                }
                else
                {
                    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(
                                     img + static_cast<size_t>(zk) * kUnitBytes),
                        "r"(static_cast<uint32_t>(kUnitBytes))
                        : "memory");
                }
            }
            __syncwarp();
        }
    }
}

// The producer warp: per unit one table read (the next unit's, ahead of its wait), the stage's empty wait by the whole
// warp with running stage / parity counters, then one elected lane issues the L2 lookahead and the copies.
__device__ __forceinline__ void produceLoopFast(Params const& p, uint32_t smBase, uint32_t barBase, Cut const& c,
    int const* slotWin, int from)
{
    int const n = c.n[kLists];
    uint64_t const policy = policyEvictFirst();
    int const ahead = l2Ahead(p);
    uint8_t const* const img = p.wimg[c.dom];
    int st = from % kStages;
    uint32_t wph = static_cast<uint32_t>((from / kStages) - 1) & 1u; // empty parity of unit j: ((j / kStages) - 1) & 1
    // image indices of units [base, base + 32) (zA) and [base + 32, base + 64) (zB), lane l holding base + l (+ 32)
    int const lane = threadIdx.x & 31;
    int base = from;
    int zA = base + lane < n ? unitZ(c, base + lane, slotWin) : 0;
    int zB = base + 32 + lane < n ? unitZ(c, base + 32 + lane, slotWin) : 0;
#pragma unroll 1
    for (int j = from; j < n; ++j)
    {
        if (j - base == 32)
        {
            base += 32;
            zA = zB;
            zB = base + 32 + lane < n ? unitZ(c, base + 32 + lane, slotWin) : 0;
        }
        int const z = __shfl_sync(0xffffffffu, zA, j - base);
        int zAhead = -1;
        if (ahead > 0 && j + ahead < n)
        {
            int const o = j + ahead - base;
            if (ahead <= 32)
            {
                int const va = __shfl_sync(0xffffffffu, zA, o & 31);
                int const vb = __shfl_sync(0xffffffffu, zB, o & 31);
                zAhead = o < 32 ? va : vb;
            }
            else
            {
                zAhead = unitZ(c, j + ahead, slotWin);
            }
        }
        // the lookahead first: it does not wait for the ring
        bool const lead = electOne();
        if (lead && zAhead >= 0)
        {
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(
                             img + static_cast<size_t>(zAhead) * kUnitBytes),
                "r"(static_cast<uint32_t>(kUnitBytes))
                : "memory");
        }
        __syncwarp();
        if (j >= kStages)
        {
            mbarWait(barBase + 8 * (kBarEmpty + st), wph, 2);
        }
        if (electOne())
        {
            issueZ(p, smBase, barBase, c.dom, st, z, policy);
        }
        __syncwarp();
        if (++st == kStages)
        {
            st = 0;
            wph ^= 1u;
        }
    }
}

// The lane that issues (all lanes of the warp run the loop and its waits), and the warp's reconvergence after it.
__device__ __forceinline__ bool fastLead()
{
    return electOne();
}

__device__ __forceinline__ void fastSync()
{
    __syncwarp();
}

// The MMA warp: walks the CTA's tiles in the producer's order (lists 0..3, the last tile of each first, then
// descending) with running stage / parity counters; groups of 1, 2 or 4 units of a tile (Params::flags bits 20-21)
// are waited for by the whole warp, then issued by one elected lane.
__device__ __forceinline__ void mmaLoopFast(Params const& p, uint32_t smBase, uint32_t barBase, uint32_t tmem, Cut const& c)
{
    int const n1 = c.n[2];
    int const n2a = c.n[3];
    bool const split = (p.flags & kFlagSplitAcc) != 0;
    int const gl = (p.flags >> kFlagFastGroupShift) & 3;
    int const group = min(gl > 2 ? 4 : 1 << gl, kStages);
    bool const lane0 = (threadIdx.x & 31) == 0;
    tcFenceAfter();
    if (n1 > 0)
    {
        if (fastLead())
        {
#pragma unroll 1
            for (int q = 0; q < kFc1Chunks / 2; ++q)
            {
                utccpRows8(tmem + kTmSfbX + 4 * q, smBase + kSmSfbX + 128 * q);
            }
        }
        fastSync();
    }
    else if (lane0)
    {
        mbarArrive(barBase + 8 * kBarFc1Done);
    }
    if (n2a == n1 && lane0)
    {
        mbarArrive(barBase + 8 * kBarFc2aDone);
    }
    uint32_t hDone = 0; // bit (FC2 list half, buffer, group)
    int ti = -1;
    int j = 0;
    int st0 = 0; // stage / parity of the next unit (every lane)
    uint32_t ph0 = 0;
#pragma unroll 1
    for (int L = 0; L < kLists; ++L)
    {
        int const fc = listFc(L);
        int const sh = uptLog(fc);
        int const nu = 1 << sh;
        int const a = c.a[L], b = c.b[L];
        if (b <= a)
        {
            continue;
        }
        int const lastLo = ((b - 1) >> sh) << sh;
        int const slotLo = listSlot0(c, L) + (a >> 9);
#pragma unroll 1
        for (int tLo = lastLo; tLo + nu > a; tLo -= nu)
        {
            int const segLo = tLo > a ? tLo : a;
            int const segHi = (tLo + nu < b ? tLo + nu : b) - 1;
            ++ti;
            int const acc = ti & (kAccs - 1);
            if (ti >= kAccs)
            {
                mbarWait(barBase + 8 * (kBarAccEmpty + acc), ((ti / kAccs) - 1) & 1, 3);
                tcFenceAfter();
            }
            int const hb = listSlot0(c, L) + (segLo >> 9) - slotLo;
            uint32_t const d = tmem + kTmD + 8 * acc;
            uint32_t const bTile = fc == 0 ? smBase + kSmXH : smBase + kSmXH + 32768 * hb;
            uint32_t const sfbTile = fc == 0 ? tmem + kTmSfbX : tmem + kTmSfbH + 64 * hb;
            uint32_t const sfbSrcTile = smBase + kSmSfbH + 2048 * hb;
#pragma unroll 1
            for (int u = segLo; u <= segHi;)
            {
                int const cnt = min(group, segHi - u + 1);
                {
                    int sw = st0;
                    uint32_t pw = ph0;
#pragma unroll 1
                    for (int k = 0; k < cnt; ++k)
                    {
                        if (fc == 1)
                        {
                            int const kb = (u + k) & (nu - 1);
                            int const bit = (((L - 2) * 2 + hb) * kHGroups) + (kUnitChunks * kb) / kHGroup;
                            if (!((hDone >> bit) & 1u))
                            {
                                mbarWait(barBase + 8 * (kBarHReady + bit), 0, 4);
                                hDone |= 1u << bit;
                            }
                        }
                        mbarWait(barBase + 8 * (kBarFull + sw), pw, 1);
                        if (++sw == kStages)
                        {
                            sw = 0;
                            pw ^= 1u;
                        }
                    }
                }
                tcFenceAfter();
                // one elected lane issues the group (its own copy of the stage counters)
                if (fastLead())
                {
                int st = st0;
                uint32_t ph = ph0;
#pragma unroll 1
                for (int k = 0; k < cnt; ++k)
                {
                    int const uu = u + k;
                    int const kb = uu & (nu - 1);
                    uint32_t const stage = smBase + kSmRing + st * kStageBytes;
                    uint32_t const sfa = tmem + kTmSfa + 8 * st;
                    uint32_t const bBase = bTile + (kUnitChunks * kb) * 1024;
                    uint32_t const sfbBase = sfbTile + 4 * kb;
                    uint32_t const empty = barBase + 8 * (kBarEmpty + st);
                    bool skip = false;
                    {
                        utccp(sfa, stage + kStageW);
                        utccp(sfa + 4, stage + kStageW + 512);
                        if (fc == 1)
                        {
                            utccpRows8(sfbBase, sfbSrcTile + 128 * kb);
                        }
                    }
                    if (!skip)
                    {
#if ERGO_PE_SM103
                        // K 32 per MMA: chunk cc (one 128 x 128 B box), step kk at +32 B, scale byte kk of the chunk
#pragma unroll
                        for (int m = 0; m < 4 * kUnitChunks; ++m)
                        {
                            int const cc = m >> 2;
                            int const kk = m & 3;
                            int const half = kk >> 1;
                            uint64_t const adesc = kDescSw128 | (((stage + cc * (kStageW / 2) + kk * 32) & 0x3ffffu) >> 4);
                            uint64_t const bdesc = kDescSw128 | (((bBase + cc * 1024 + kk * 32) & 0x3ffffu) >> 4);
                            uint32_t const sfId = static_cast<uint32_t>(kk);
                            uint32_t const idesc = kIdesc | (sfId << 4) | (sfId << 29);
                            uint32_t const dd = split && half ? d + 32 : d;
                            bool const fresh = uu == segLo && cc == 0 && (split ? (kk & 1) == 0 : kk == 0);
                            mmaMx(dd, adesc, bdesc, idesc, sfa + 4 * cc, sfbBase + 2 * cc, fresh ? 0u : 1u);
                        }
#else
#pragma unroll
                        for (int m = 0; m < 2 * kUnitChunks; ++m)
                        {
                            int const cc = m >> 1;
                            int const half = m & 1;
                            uint64_t const adesc = kDescSw64 | (((stage + cc * kWBox + half * 32) & 0x3ffffu) >> 4);
                            uint64_t const bdesc = kDescSw128 | (((bBase + cc * 1024 + half * 64) & 0x3ffffu) >> 4);
                            uint32_t const sfId = 2u * half;
                            uint32_t const idesc = kIdesc | (sfId << 4) | (sfId << 29);
                            uint32_t const dd = split && half ? d + 32 : d;
                            bool const fresh = uu == segLo && (split ? m < 2 : m == 0);
                            mmaMx(dd, adesc, bdesc, idesc, sfa + 4 * cc, sfbBase + 2 * cc, fresh ? 0u : 1u);
                        }
#endif
                        commit(empty);
                    }
                    if (++st == kStages)
                    {
                        st = 0;
                        ph ^= 1u;
                    }
                }
                (void)ph;
                if (u + cnt - 1 == segHi)
                {
                    commit(barBase + 8 * (kBarAccFull + acc));
                }
                if (j <= n1 - 1 && n1 - 1 < j + cnt)
                {
                    commit(barBase + 8 * kBarFc1Done);
                }
                if (n2a > n1 && j <= n2a - 1 && n2a - 1 < j + cnt)
                {
                    commit(barBase + 8 * kBarFc2aDone);
                }
                }
                fastSync();
                st0 += cnt;
                if (st0 >= kStages)
                {
                    st0 -= kStages;
                    ph0 ^= 1u;
                }
                u += cnt;
                j += cnt;
            }
        }
    }
}

// The h loader: FC2(A)'s slots' h once the CTA's FC1 MMAs are complete (the X area is free), then FC2(B)'s once its
// FC2(A) MMAs are complete; per group of 8 chunks every lane polls one needed chunk's flag, then one 8 KiB copy of h
// and one 512 B copy of the group's token scales.
__device__ __forceinline__ void loaderLoop(Params const& p, uint8_t* sm, uint32_t smBase, uint32_t barBase, Cut const& c,
    uint32_t epoch)
{
    int const lane = threadIdx.x & 31;
#pragma unroll 1
    for (int L = 2; L < kLists; ++L)
    {
        int const a = c.a[L], b = c.b[L];
        if (b <= a)
        {
            continue;
        }
        int const slotLo = listSlot0(c, L) + (a >> 9);
        int const slotHi = listSlot0(c, L) + ((b - 1) >> 9);
        if (slotHi - slotLo > 1)
        {
            // two h buffers: the CTA's units of an FC2 list must span at most two slots (the host checks the cut)
            hang(17, L, slotHi - slotLo);
        }
        uint32_t need[2] = {0u, 0u};
        for (int u = a; u < b; ++u)
        {
            int slot, tile, kb, r;
            decodeUnit(c, L, u, slot, tile, kb, r);
            need[slot - slotLo] |= 3u << (kUnitChunks * kb);
        }
        mbarWait(barBase + 8 * kBarFc1Done, 0, 6); // h shares its area with X
        if (L == 3)
        {
            mbarWait(barBase + 8 * kBarFc2aDone, 0, 7);
        }
        tcFenceAfter();
#pragma unroll 1
        for (int o = 0; o < 2; ++o)
        {
            int const slot = o == 0 ? slotHi : slotLo;
            if (o == 1 && slotLo == slotHi)
            {
                break;
            }
            int const hb = slot - slotLo;
#pragma unroll 1
            for (int g = 0; g < kHGroups; ++g)
            {
                uint32_t const gneed = (need[hb] >> (kHGroup * g)) & ((1u << kHGroup) - 1u);
                if (gneed == 0u)
                {
                    continue;
                }
                if (lane < kHGroup && ((gneed >> lane) & 1u))
                {
                    int const ch = kHGroup * g + lane;
                    waitFlag(p.hFlag + slot * kFc2Chunks + ch, epoch, 10, slot * kFc2Chunks + ch);
                }
                __syncwarp();
                if (lane == 0)
                {
                    fenceProxyAsyncGlobal();
                    uint32_t const bar = barBase + 8 * (kBarHReady + ((L - 2) * 2 + hb) * kHGroups + g);
                    mbarExpectTx(bar, kHGroup * 1024 + 512);
                    bulkLoadNoHint(smBase + kSmXH + 32768 * hb + kHGroup * g * 1024,
                        p.h + (static_cast<size_t>(slot) * kFc2Chunks + kHGroup * g) * 1024, kHGroup * 1024, bar);
                    bulkLoadNoHint(smBase + kSmSfbH + 2048 * hb + 512 * g,
                        p.hsf + static_cast<size_t>(slot) * 2048 + 512 * g, 512, bar);
                }
                __syncwarp();
            }
        }
    }
}

// ---- epilogues (warps 4-7: TMEM lane quarter q = warp - 4, row 32 q + lane of the tile) ----------------------------
__device__ __forceinline__ float warpMax(float v)
{
    return __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(v))); // v >= 0
}

__device__ __forceinline__ float warpSum(float v)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

__device__ __forceinline__ void fc1Epilogue(Params const& p, float const (&v)[8], int slot, int tile, uint32_t epoch,
    int et)
{
    int const lane = threadIdx.x & 31;
    int const q = (threadIdx.x >> 5) - 4;
    uint8_t* hd = p.h + (static_cast<size_t>(slot) * kFc2Chunks + tile) * 1024;
    int const col = 32 * q + lane; // byte of the token row in this chunk
#pragma unroll
    for (int t = 0; t < kTok; ++t)
    {
        float const r = fmaxf(v[t], 0.0f);
        float const hv = r * r;
        float const amax = warpMax(hv);
        int const e = mxExp(amax);
        float const s = pow2Neg(e);
        uint32_t const b = cvtE4m3x2(hv * s, 0.0f) & 0xffu;
        uint32_t w = b;
        w |= __shfl_down_sync(0xffffffffu, b, 1) << 8;
        w |= __shfl_down_sync(0xffffffffu, b, 2) << 16;
        w |= __shfl_down_sync(0xffffffffu, b, 3) << 24;
        if ((lane & 3) == 0)
        {
            int const piece = col >> 4;
            __stcg(reinterpret_cast<uint32_t*>(hd + t * 128 + (((piece ^ t) & 7) << 4) + (col & 15)), w);
        }
        if (lane == 0)
        {
            p.hsf[static_cast<size_t>(slot) * 2048 + (tile >> 1) * 128 + t * 16 + (tile & 1) * 8 + q]
                = static_cast<uint8_t>(e + 127);
        }
    }
    namedSync(1, 128);
    if (et == 0)
    {
        publish(p.hFlag + slot * kFc2Chunks + tile, epoch);
    }
}

__device__ __forceinline__ void fc2Epilogue(Params const& p, uint8_t* ms, float const (&v)[8], int slot, int tile,
    uint32_t epoch, int et)
{
    int const lane = threadIdx.x & 31;
    int const q = (threadIdx.x >> 5) - 4;
    uint32_t const mask = reinterpret_cast<uint32_t const*>(ms + kMsSlotMask)[slot];
    int const row = tile * 128 + 32 * q + lane;
    float* red = reinterpret_cast<float*>(ms + kMsEpiRed);
#pragma unroll
    for (int t = 0; t < kTok; ++t)
    {
        __nv_bfloat16 const yb = __float2bfloat16_rn(v[t]);
        float const yf = __bfloat162float(yb);
        float const s = warpSum(yf * yf);
        uint32_t const bits = static_cast<uint32_t>(__bfloat16_as_ushort(yb));
        uint32_t const pair = bits | (__shfl_down_sync(0xffffffffu, bits, 1) << 16);
        if ((mask >> t) & 1u)
        {
            if ((lane & 1) == 0)
            {
                __stcg(reinterpret_cast<uint32_t*>(p.y + (static_cast<size_t>(slot) * kTok + t) * kHidden + row), pair);
            }
        }
        if (lane == 0)
        {
            red[q * kTok + t] = s;
        }
    }
    namedSync(1, 128);
    if (et < kTok)
    {
        float const s = (red[et] + red[kTok + et]) + (red[2 * kTok + et] + red[3 * kTok + et]);
        __stcg(p.ssq + (static_cast<size_t>(slot) * kTok + et) * kFc2Tiles + tile, s);
    }
    namedSync(1, 128);
    if (et == 0)
    {
        publish(p.yFlag + slot * kFc2Tiles + tile, epoch);
    }
}

__device__ __forceinline__ void epilogueLoop(Params const& p, uint8_t* ms, uint32_t barBase, uint32_t tmem, Cut const& c,
    uint32_t epoch)
{
    int const lane = threadIdx.x & 31;
    int const q = (threadIdx.x >> 5) - 4;
    int const et = threadIdx.x - 128; // 0..127, the tile row
    int const cta = c.dom * kMaxCtaDom + c.didx; // partial slot of this CTA
    int ti = -1;
#pragma unroll 1
    for (int L = 0; L < kLists; ++L)
    {
        int const fc = listFc(L);
        int const sh = uptLog(fc);
        int const n = 1 << sh;
        int const a = c.a[L], b = c.b[L];
        if (b > a)
        {
            int const lastLo = ((b - 1) >> sh) << sh;
            // tiles in the MMA order: the last tile, then descending
#pragma unroll 1
            for (int tLo = lastLo; tLo + n > a; tLo -= n)
            {
                int const segLo = tLo > a ? tLo : a;
                int const segHi = (tLo + n < b ? tLo + n : b) - 1;
                ++ti;
                int const acc = ti & (kAccs - 1);
                mbarWait(barBase + 8 * (kBarAccFull + acc), (ti / kAccs) & 1, 5);
                tcFenceAfter();
                float v[8];
                tmemLd8(tmem + kTmD + 8 * acc + ((32u * q) << 16), v);
                if (p.flags & kFlagSplitAcc)
                {
                    float v2[8];
                    tmemLd8(tmem + kTmD + 32 + 8 * acc + ((32u * q) << 16), v2);
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                    {
                        v[i] += v2[i];
                    }
                }
                tcFenceBefore();
                __syncwarp();
                if (lane == 0)
                {
                    mbarArrive(barBase + 8 * (kBarAccEmpty + acc));
                }
                int slot, tile, kb, r;
                decodeUnit(c, L, segLo, slot, tile, kb, r);
                bool const finisher = (segHi & (n - 1)) == n - 1;
                if (!finisher)
                {
                    // this CTA's last tile of the list continues on the next CTA: publish the partial
                    float4* dst = reinterpret_cast<float4*>(p.part + ((static_cast<size_t>(cta) * kLists + L) * 128 + et) * kTok);
                    __stcg(dst, make_float4(v[0], v[1], v[2], v[3]));
                    __stcg(dst + 1, make_float4(v[4], v[5], v[6], v[7]));
                    namedSync(1, 128);
                    if (et == 0)
                    {
                        publish(p.partFlag + cta * kLists + L, epoch);
                    }
                    continue;
                }
                if (segLo > tLo)
                {
                    // the tile started on earlier CTAs of the domain: wait for all their partials at once, then sum
                    // them in CTA order, then this CTA's sum
                    int const c0 = c.dom * kMaxCtaDom + ctaOfUnit(c, L, tLo);
                    int const np = cta - c0;
                    if (et < np)
                    {
                        waitFlag(p.partFlag + (c0 + et) * kLists + L, epoch, 11, (c0 + et) * kLists + L);
                    }
                    namedSync(1, 128);
                    float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
                    for (int i0 = 0; i0 < np; i0 += 4)
                    {
                        float4 x[4][2];
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                        {
                            if (i0 + i < np)
                            {
                                float4 const* src = reinterpret_cast<float4 const*>(
                                    p.part + ((static_cast<size_t>(c0 + i0 + i) * kLists + L) * 128 + et) * kTok);
                                x[i][0] = __ldcg(src);
                                x[i][1] = __ldcg(src + 1);
                            }
                        }
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                        {
                            if (i0 + i < np)
                            {
                                float const xv[8] = {x[i][0].x, x[i][0].y, x[i][0].z, x[i][0].w, x[i][1].x, x[i][1].y,
                                    x[i][1].z, x[i][1].w};
#pragma unroll
                                for (int k = 0; k < 8; ++k)
                                {
                                    sum[k] = (i0 + i == 0) ? xv[k] : sum[k] + xv[k];
                                }
                            }
                        }
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                    {
                        v[i] = sum[i] + v[i];
                    }
                }
                if (fc == 0)
                {
                    fc1Epilogue(p, v, slot, tile, epoch, et);
                }
                else
                {
                    fc2Epilogue(p, ms, v, slot, tile, epoch, et);
                }
            }
        }
    }
}


// ---- epochs --------------------------------------------------------------------------------------------------------
// A launch's epoch is the last launch's plus one, skipping 0: the flags and the boundary's sum words start at 0 (no
// ABA at epoch 0), and a period of 2^32 - 1 epochs, a multiple of 3, keeps the Lamport copy (epoch % 3) rotating
// across the wrap (2^32 itself is 1 mod 3: two launches in a row on copy 0, the second reading the first's words).
__device__ __forceinline__ uint32_t nextEpoch(uint32_t last)
{
    uint32_t const e = last + 1u;
    return e == 0u ? 1u : e;
}

// The Lamport copy a launch empties: the one the launch before it wrote, which the launch after next writes
// (from the copy index, not epoch + 2, which wraps for the last two epochs of a period).
__device__ __forceinline__ uint32_t arClearCopy(uint32_t epoch)
{
    return (epoch % 3u + 2u) % 3u;
}

// The last CTA of the period's last launch (epoch 2^32 - 1), once every CTA is done: every flag, the boundary's sum
// words and the CLEAR_SKIP record back to 0, so nothing written in this period matches an epoch of the next one.
__device__ __noinline__ void epochWrapReset(uint32_t* hFlag, uint32_t* yFlag, uint32_t* partFlag,
    unsigned long long* bSums, int nSums, uint32_t* epochPtr)
{
    for (int i = 0; i < kMaxSlots * kFc2Chunks; ++i)
    {
        hFlag[i] = 0u;
    }
    for (int i = 0; i < kMaxSlots * kFc2Tiles; ++i)
    {
        yFlag[i] = 0u;
    }
    for (int i = 0; i < kDoms * kMaxCtaDom * kLists; ++i)
    {
        partFlag[i] = 0u;
    }
    for (int i = 0; bSums != nullptr && i < nSums; ++i)
    {
        bSums[i] = 0ull;
    }
    epochPtr[2] = 0u;
}


#if ERGO_PE_LOCAL
__device__ __forceinline__ void arClearSlice(Params const& p, int fu, uint32_t epoch);
#endif

// ---- the final unit: token t, columns [512 f, 512 f + 512): this rank's bf16(sum_k w_k bf16(y_k rstd_k g_e)) -------
__device__ __forceinline__ void finalUnit(Params const& p, uint8_t* ms, int fu, uint32_t epoch)
{
    int const tid = threadIdx.x;
    int const t = fu / kFinalPerTok;
    int const col = (fu % kFinalPerTok) * kFinalChunk + 2 * tid;
    int8_t const* tokSlot = reinterpret_cast<int8_t const*>(ms + kMsTokSlot) + t * kTopK;
    float const* wS = reinterpret_cast<float const*>(ms + kMsW) + t * kTopK;
    int const* slotWin = reinterpret_cast<int const*>(ms + kMsSlotWin);
    float* fs = reinterpret_cast<float*>(ms + kMsFinal);
    // this rank's picks of the token, in k order
    int ks[kTopK];
    int nk = 0;
#pragma unroll
    for (int k = 0; k < kTopK; ++k)
    {
        if (tokSlot[k] >= 0)
        {
            ks[nk++] = k;
        }
    }
#if ERGO_PE_TAIL_PREFETCH
    // the gains (weights) before the flag waits: only y and the sums of squares wait for the experts
    float2 g[kTopK];
#pragma unroll
    for (int j = 0; j < kTopK; ++j)
    {
        if (j < nk)
        {
            g[j] = __ldg(reinterpret_cast<float2 const*>(p.gain + static_cast<size_t>(slotWin[tokSlot[ks[j]]]) * kHidden + col));
        }
    }
#endif
    for (int i = tid; i < nk * kFc2Tiles; i += kThreads)
    {
        int const s = tokSlot[ks[i / kFc2Tiles]];
        waitFlag(p.yFlag + s * kFc2Tiles + (i % kFc2Tiles), epoch, 12, s * kFc2Tiles + (i % kFc2Tiles));
    }
    __syncthreads();
    int const warp = tid >> 5;
    int const lane = tid & 31;
#if ERGO_PE_TAIL_PREFETCH
    // the rows of y and the sums of squares in one round of loads (same values as below)
    uint32_t yw[kTopK];
#pragma unroll
    for (int j = 0; j < kTopK; ++j)
    {
        if (j < nk)
        {
            int const s = tokSlot[ks[j]];
            yw[j] = __ldcg(reinterpret_cast<uint32_t const*>(p.y + (static_cast<size_t>(s) * kTok + t) * kHidden + col));
        }
    }
#endif
    if (warp < nk)
    {
        int const s = tokSlot[ks[warp]];
        float const* sq = p.ssq + (static_cast<size_t>(s) * kTok + t) * kFc2Tiles;
        float v = __ldcg(sq + lane) + __ldcg(sq + 32 + lane);
        v = warpSum(v);
        if (lane == 0)
        {
            fs[warp] = rsqrtf(v / static_cast<float>(kHidden) + p.eps);
        }
    }
#if !ERGO_PE_TAIL_PREFETCH
    uint32_t yw[kTopK];
    float2 g[kTopK];
#pragma unroll
    for (int j = 0; j < kTopK; ++j)
    {
        if (j < nk)
        {
            int const s = tokSlot[ks[j]];
            yw[j] = __ldcg(reinterpret_cast<uint32_t const*>(p.y + (static_cast<size_t>(s) * kTok + t) * kHidden + col));
            g[j] = __ldg(reinterpret_cast<float2 const*>(p.gain + static_cast<size_t>(slotWin[s]) * kHidden + col));
        }
    }
#endif
    __syncthreads();
    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
    for (int j = 0; j < kTopK; ++j)
    {
        if (j < nk)
        {
            float const rstd = fs[j];
            float const y0 = __uint_as_float(yw[j] << 16);
            float const y1 = __uint_as_float(yw[j] & 0xffff0000u);
            float const n0 = __bfloat162float(__float2bfloat16_rn(y0 * rstd * g[j].x));
            float const n1 = __bfloat162float(__float2bfloat16_rn(y1 * rstd * g[j].y));
            float const w = wS[ks[j]];
            acc0 += n0 * w;
            acc1 += n1 * w;
        }
    }
    __nv_bfloat162 const o = __floats2bfloat162_rn(acc0, acc1);
#if ERGO_PE_LOCAL
    // this rank's partial; the slice of the Lamport copy this launch empties (arClearCopy), as with the exchange
    *reinterpret_cast<__nv_bfloat162*>(p.out + static_cast<size_t>(t) * kHidden + col) = o;
    arClearSlice(p, fu, epoch);
    return;
#endif
    if (p.arPeer[0] == nullptr)
    {
        *reinterpret_cast<__nv_bfloat162*>(p.out + static_cast<size_t>(t) * kHidden + col) = o;
        return;
    }
    // one-shot push of this (token, 512 columns) slice to every rank, then the sum of the 8 slices in rank order
    constexpr uint32_t kEmpty = 0xffffffffu;
    int const nPlanes = p.shared != nullptr ? 2 : 1;
    uint32_t val[2];
    val[0] = *reinterpret_cast<uint32_t const*>(&o);
    val[1] = nPlanes > 1 ? __ldg(reinterpret_cast<uint32_t const*>(p.shared + static_cast<size_t>(t) * kHidden + col)) : 0u;
    uint32_t const cp = epoch % 3u;
    uint32_t const clr = arClearCopy(epoch);
    auto idx = [&](uint32_t copy, int plane, int src)
    { return ((((static_cast<size_t>(copy) * 2 + plane) * kRanks + src) * kTok + t) * (kHidden / 2)) + (col >> 1); };
    for (int pl = 0; pl < nPlanes; ++pl)
    {
        uint32_t const v = val[pl] == kEmpty ? 0x7fff7fffu : val[pl];
#pragma unroll
        for (int r = 0; r < kRanks; ++r)
        {
            asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(p.arPeer[r] + idx(cp, pl, p.rank)), "r"(v) : "memory");
        }
    }
    uint32_t* mine = p.arPeer[p.rank];
    for (int pl = 0; pl < nPlanes; ++pl)
    {
        uint32_t got[kRanks];
#pragma unroll
        for (int r = 0; r < kRanks; ++r)
        {
            got[r] = kEmpty;
        }
        uint64_t t0 = 0;
        uint32_t it = 0;
        for (;;)
        {
            bool all = true;
#pragma unroll
            for (int r = 0; r < kRanks; ++r)
            {
                if (got[r] == kEmpty)
                {
                    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(got[r]) : "l"(mine + idx(cp, pl, r)) : "memory");
                    all = all && got[r] != kEmpty;
                }
            }
            if (all)
            {
                break;
            }
            if ((++it & 255u) == 0)
            {
                uint64_t const now = gtime();
                t0 = t0 == 0 ? now : t0;
                if (now - t0 > kHangNs)
                {
                    hang(13, pl, static_cast<int>(epoch));
                }
            }
        }
        float f0 = 0.0f, f1 = 0.0f;
#pragma unroll
        for (int r = 0; r < kRanks; ++r)
        {
            f0 += __uint_as_float(got[r] << 16);
            f1 += __uint_as_float(got[r] & 0xffff0000u);
        }
        __nv_bfloat162 const s2 = __floats2bfloat162_rn(f0, f1);
        __nv_bfloat16* dst = pl == 0 ? p.out : p.sharedOut;
        *reinterpret_cast<__nv_bfloat162*>(dst + static_cast<size_t>(t) * kHidden + col) = s2;
    }
    // Empty this slice of the copy the next launch writes after this one (both planes, whatever this launch used).
#pragma unroll
    for (int pl = 0; pl < 2; ++pl)
    {
#pragma unroll
        for (int r = 0; r < kRanks; ++r)
        {
            mine[idx(clr, pl, r)] = kEmpty;
        }
    }
}

// A token row past T: empty its slice of that copy too, so a later launch with more rows never reads stale words.
__device__ __forceinline__ void arClearSlice(Params const& p, int fu, uint32_t epoch)
{
    constexpr uint32_t kEmpty = 0xffffffffu;
    int const t = fu / kFinalPerTok;
    int const col = (fu % kFinalPerTok) * kFinalChunk + 2 * threadIdx.x;
    uint32_t const clr = arClearCopy(epoch);
    uint32_t* mine = p.arPeer[p.rank];
#pragma unroll
    for (int pl = 0; pl < 2; ++pl)
    {
#pragma unroll
        for (int r = 0; r < kRanks; ++r)
        {
            mine[((((static_cast<size_t>(clr) * 2 + pl) * kRanks + r) * kTok + t) * (kHidden / 2)) + (col >> 1)] = kEmpty;
        }
    }
}

// ---- the kernel ----------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads, 1) ergoExpertsKernel(__grid_constant__ Params const p)
{
    extern __shared__ __align__(1024) uint8_t smRaw[];
    uint8_t* sm = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smRaw) + 1023) & ~uintptr_t(1023));
    uint8_t* ms = sm + kSmMisc;
    uint32_t const smBase = smemAddr(sm);
    uint32_t const barBase = smBase + kSmMisc + kMsBars;
    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const G = gridDim.x;
#if ERGO_PE_PDL
    RouteIn ri;
    routeLoadBias(p, ri);
#else
    RouteIn const ri = routeLoad(p);
    uint32_t const lastEpoch = __ldcg(p.epochPtr);
    uint32_t const epoch = nextEpoch(lastEpoch);
#endif
    // the SM's domain entry with the routing inputs (it does not depend on them)
    uint32_t smidEarly;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smidEarly));
    if (smidEarly >= static_cast<uint32_t>(p.smDomN))
    {
        hang(16, static_cast<int>(smidEarly), p.smDomN);
    }
    int const sdEarly = __ldg(p.smDom + smidEarly);
#if ERGO_PE_SM103
    if (tid < kDoms)
    {
        prefetchTmap(&p.tmapW[tid]);
    }
#endif
    if (tid == 0)
    {
        for (int i = 0; i < kStages; ++i)
        {
            mbarInit(barBase + 8 * (kBarFull + i), 1);
            mbarInit(barBase + 8 * (kBarEmpty + i), 1);
        }
        for (int i = 0; i < kAccs; ++i)
        {
            mbarInit(barBase + 8 * (kBarAccFull + i), 1);
            mbarInit(barBase + 8 * (kBarAccEmpty + i), 4);
        }
        for (int i = 0; i < 2 * 2 * kHGroups; ++i)
        {
            mbarInit(barBase + 8 * (kBarHReady + i), 1);
        }
        mbarInit(barBase + 8 * kBarFc1Done, 1);
        mbarInit(barBase + 8 * kBarFc2aDone, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 1)
    {
        tmemAlloc(smBase + kSmMisc + kMsTmem, kTmCols);
    }
    if (tid == 0)
    {
        *reinterpret_cast<int*>(ms + kMsProg) = 0;
    }
    // zero the token-scale staging (pad bytes must be finite scales)
    for (int i = tid; i < (4096 + 4096) / 16; i += kThreads)
    {
        sts128(smBase + kSmSfbX + 16 * i, make_uint4(0, 0, 0, 0));
    }
    uint4 xv[kQBatch][4];
#if ERGO_PE_PDL
    pdlWait();
    routeLoadLogits(p, ri);
    uint32_t const lastEpoch = __ldcg(p.epochPtr);
    uint32_t const epoch = nextEpoch(lastEpoch);
    if (p.flags & kFlagPdlEarlyTrigger)
    {
        pdlTrigger();
    }
#endif
    loadX(p, 0, xv);
    // the second half of the rows into L1 now: its loads after the first half's quantization then hit
#pragma unroll
    for (int b = 0; b < kQBatch; ++b)
    {
        if (kQBatch + b < p.T)
        {
            asm volatile("prefetch.global.L1 [%0];" ::"l"(p.x + static_cast<size_t>(kQBatch + b) * kHidden + 32 * tid)
                         : "memory");
        }
    }
    route(p, ms, ri);
    __syncthreads();
    if (!(p.flags & kFlagPlaceWarp))
    {
        place(p, ms);
    }
    else
    {
        if (warp == 0)
        {
            placeWarp(p, ms);
        }
        __syncthreads();
    }
    int const E = *reinterpret_cast<int const*>(ms + kMsE);
#if ERGO_PE_RAW_TAIL
    // each token's picks in k order for the push prologue (the placement ends with a block barrier)
    if (blockIdx.x == 0 && tid < kTok * kTopK)
    {
        int const t = tid / kTopK;
        int const j = tid % kTopK;
        int8_t const* tokSlot = reinterpret_cast<int8_t const*>(ms + kMsTokSlot) + t * kTopK;
        float const* wS = reinterpret_cast<float const*>(ms + kMsW) + t * kTopK;
        int4 m = make_int4(-1, 0, 0, 0);
        int seen = 0;
#pragma unroll
        for (int k = 0; k < kTopK; ++k)
        {
            int const s = t < p.T ? tokSlot[k] : -1;
            if (s >= 0)
            {
                if (seen == j)
                {
                    m = make_int4(s, reinterpret_cast<int const*>(ms + kMsSlotWin)[s], __float_as_int(wS[k]), 0);
                }
                ++seen;
            }
        }
        p.rawMeta[tid] = m;
    }
#endif
    int const sd = sdEarly;
    if (sd < 0 || (sd >> 8) >= kDoms || (sd & 0xff) >= p.nDom[(sd >> 8) & 1])
    {
        // the SM's entry must name a domain and an index below its CTA count
        hang(16, -1, sd);
    }
    Cut c;
    makeCut(c, E, sd >> 8, sd & 0xff, p.nDom[sd >> 8]);
    int const n = c.n[kLists];
    int const* slotWin = reinterpret_cast<int const*>(ms + kMsSlotWin);
    // the first ring stages go out before the quantization (weights do not depend on the rows)
    int const nEarly = n < kStages ? n : kStages;
    if (warp == 0)
    {
        earlyFast(p, smBase, barBase, c, slotWin, nEarly);
    }

    if (warp == 0)
    {
        __syncwarp();
    }
    quantBatch(sm, 0, xv);
    if (p.T > kQBatch)
    {
        loadX(p, kQBatch, xv);
        quantBatch(sm, kQBatch, xv);
    }
    fenceProxyAsyncShared();
    __syncthreads();
    tcFenceAfter();
    uint32_t const tmem = *reinterpret_cast<uint32_t const*>(ms + kMsTmem);
    if (warp == 0)
    {
        produceLoopFast(p, smBase, barBase, c, slotWin, nEarly);
        __syncwarp();
    }
    else if (warp == 1)
    {
        mmaLoopFast(p, smBase, barBase, tmem, c);
        __syncwarp();
    }
    else if (warp == 2)
    {
        loaderLoop(p, sm, smBase, barBase, c, epoch);
    }
    else if (warp >= 4)
    {
        epilogueLoop(p, ms, barBase, tmem, c, epoch);
    }
    tcFenceBefore();
    __syncthreads();
    tcFenceAfter();
#if ERGO_PE_PDL
    if (!(p.flags & kFlagPdlEarlyTrigger))
    {
        pdlTrigger();
    }
#endif
    if (warp == 1)
    {
        tmemDealloc(tmem, kTmCols);
    }
    // final units on CTAs 0 .. 16 T - 1; CTAs 16 T .. 127 empty the all-reduce rows past T
    int const fu = static_cast<int>(blockIdx.x);
#if ERGO_PE_RAW_TAIL
    // the weighted sum runs in the push prologue: only the Lamport slices (rows < T included)
    if (fu < kTok * kFinalPerTok)
    {
        arClearSlice(p, fu, epoch);
    }
#else
    if (fu < p.T * kFinalPerTok)
    {
        finalUnit(p, ms, fu, epoch);
    }
    else if (fu < kTok * kFinalPerTok && p.arPeer[0] != nullptr)
    {
        arClearSlice(p, fu, epoch);
    }
#endif
    // the last CTA to finish advances the epoch
    if (tid == 0)
    {
        __threadfence();
        uint32_t const done = atomicAdd(p.epochPtr + 1, 1u);
        if (done == static_cast<uint32_t>(G) - 1)
        {
            p.epochPtr[1] = 0u;
            if (epoch == 0xffffffffu)
            {
                epochWrapReset(p.hFlag, p.yFlag, p.partFlag, nullptr, 0, p.epochPtr);
            }
            __threadfence();
            p.epochPtr[0] = epoch;
        }
    }
}


} // namespace ergo_persistent

/// \brief Host entry of the Ergo experts kernel (see ergo_persistent_experts.py for the tensors' layouts).
struct ErgoPersistentExperts
{
#if !ERGO_PE_LOCAL
    static void run(tvm::ffi::TensorView wimg_ptrs, tvm::ffi::TensorView sm_dom, int64_t n_dom0, int64_t n_dom1,
        tvm::ffi::TensorView logits, tvm::ffi::TensorView bias, tvm::ffi::TensorView x, tvm::ffi::TensorView gain,
        tvm::ffi::TensorView part, tvm::ffi::TensorView part_flag, tvm::ffi::TensorView h, tvm::ffi::TensorView hsf,
        tvm::ffi::TensorView h_flag, tvm::ffi::TensorView y, tvm::ffi::TensorView ssq, tvm::ffi::TensorView y_flag,
        tvm::ffi::TensorView out, tvm::ffi::TensorView epoch, tvm::ffi::TensorView ar_peers,
        tvm::ffi::Optional<tvm::ffi::TensorView> shared, tvm::ffi::Optional<tvm::ffi::TensorView> shared_out,
        int64_t rank, int64_t windows, double scaling, double eps, int64_t l2_ahead)
    {
        impl(wimg_ptrs, sm_dom, n_dom0, n_dom1, logits, bias, x, gain, part, part_flag, h, hsf, h_flag, y, ssq, y_flag,
            out, epoch, ar_peers, shared, shared_out, rank, windows, scaling, eps, l2_ahead);
    }
#elif !ERGO_PE_RAW_TAIL
    /// `run` without the exchange (ERGO_PE_LOCAL): `out` gets this rank's routed partial (bf16), for a caller that
    /// all-reduces it itself; `ar_peers` must still be the receive area, whose copy the kernel keeps emptying.
    static void run_local(tvm::ffi::TensorView wimg_ptrs, tvm::ffi::TensorView sm_dom, int64_t n_dom0, int64_t n_dom1,
        tvm::ffi::TensorView logits, tvm::ffi::TensorView bias, tvm::ffi::TensorView x, tvm::ffi::TensorView gain,
        tvm::ffi::TensorView part, tvm::ffi::TensorView part_flag, tvm::ffi::TensorView h, tvm::ffi::TensorView hsf,
        tvm::ffi::TensorView h_flag, tvm::ffi::TensorView y, tvm::ffi::TensorView ssq, tvm::ffi::TensorView y_flag,
        tvm::ffi::TensorView out, tvm::ffi::TensorView epoch, tvm::ffi::TensorView ar_peers, int64_t rank,
        int64_t windows, double scaling, double eps, int64_t l2_ahead)
    {
        using namespace host;
        TensorMatcher({ergo_persistent::kRanks}).with_dtype<int64_t>().with_device<kDLCPU>().verify(ar_peers);
        CHECK_HOST(static_cast<int64_t const*>(ar_peers.data_ptr())[0] != 0)
            << "ergo_persistent_experts: run_local needs the receive area";
        impl(wimg_ptrs, sm_dom, n_dom0, n_dom1, logits, bias, x, gain, part, part_flag, h, hsf, h_flag, y, ssq, y_flag,
            out, epoch, ar_peers, tvm::ffi::Optional<tvm::ffi::TensorView>(),
            tvm::ffi::Optional<tvm::ffi::TensorView>(), rank, windows, scaling, eps, l2_ahead);
    }
#else
    /// `run_local` without the weighted sum (ERGO_PE_RAW_TAIL): `out` (shape only) is not written; `meta` (int32
    /// [8 * 8 * 4]) gets the tokens' picks, and y / ssq keep the experts' outputs, for the push prologue that sums
    /// them (`ErgoPeRawPackLoad`). Valid until the next launch on the workspace.
    static void run_local_raw(tvm::ffi::TensorView wimg_ptrs, tvm::ffi::TensorView sm_dom, int64_t n_dom0,
        int64_t n_dom1, tvm::ffi::TensorView logits, tvm::ffi::TensorView bias, tvm::ffi::TensorView x,
        tvm::ffi::TensorView gain, tvm::ffi::TensorView part, tvm::ffi::TensorView part_flag, tvm::ffi::TensorView h,
        tvm::ffi::TensorView hsf, tvm::ffi::TensorView h_flag, tvm::ffi::TensorView y, tvm::ffi::TensorView ssq,
        tvm::ffi::TensorView y_flag, tvm::ffi::TensorView out, tvm::ffi::TensorView epoch,
        tvm::ffi::TensorView ar_peers, int64_t rank, int64_t windows, double scaling, double eps, int64_t l2_ahead,
        tvm::ffi::TensorView meta)
    {
        using namespace host;
        namespace em = ergo_persistent;
        TensorMatcher({em::kTok * em::kTopK * 4}).with_dtype<int32_t>().with_device<kDLCUDA>().verify(meta);
        CHECK_HOST(reinterpret_cast<uintptr_t>(meta.data_ptr()) % 16 == 0) << "ergo_persistent_experts: meta alignment";
        TensorMatcher({em::kRanks}).with_dtype<int64_t>().with_device<kDLCPU>().verify(ar_peers);
        CHECK_HOST(static_cast<int64_t const*>(ar_peers.data_ptr())[0] != 0)
            << "ergo_persistent_experts: run_local_raw needs the receive area";
        impl(wimg_ptrs, sm_dom, n_dom0, n_dom1, logits, bias, x, gain, part, part_flag, h, hsf, h_flag, y, ssq, y_flag,
            out, epoch, ar_peers, tvm::ffi::Optional<tvm::ffi::TensorView>(),
            tvm::ffi::Optional<tvm::ffi::TensorView>(), rank, windows, scaling, eps, l2_ahead,
            static_cast<int4*>(meta.data_ptr()));
    }
#endif

private:
    static void impl(tvm::ffi::TensorView wimg_ptrs, tvm::ffi::TensorView sm_dom, int64_t n_dom0, int64_t n_dom1,
        tvm::ffi::TensorView logits, tvm::ffi::TensorView bias, tvm::ffi::TensorView x, tvm::ffi::TensorView gain,
        tvm::ffi::TensorView part, tvm::ffi::TensorView part_flag, tvm::ffi::TensorView h, tvm::ffi::TensorView hsf,
        tvm::ffi::TensorView h_flag, tvm::ffi::TensorView y, tvm::ffi::TensorView ssq, tvm::ffi::TensorView y_flag,
        tvm::ffi::TensorView out, tvm::ffi::TensorView epoch, tvm::ffi::TensorView ar_peers,
        tvm::ffi::Optional<tvm::ffi::TensorView> shared, tvm::ffi::Optional<tvm::ffi::TensorView> shared_out,
        int64_t rank, int64_t windows, double scaling, double eps, int64_t l2_ahead,
        [[maybe_unused]] int4* raw_meta = nullptr)
    {
        using namespace host;
        namespace em = ergo_persistent;
        auto T = SymbolicSize{"num_tokens"};
        auto device = SymbolicDevice{};
        device.set_options<kDLCUDA>();
        TensorMatcher({T, em::kHidden}) //
            .with_dtype<bf16_t>()
            .with_device<kDLCUDA>(device)
            .verify(x)
            .verify(out);
        TensorMatcher({T, em::kExperts}) //
            .with_dtype<fp32_t>()
            .with_device<kDLCUDA>(device)
            .verify(logits);
        TensorMatcher({em::kExperts}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(bias);
        TensorMatcher({-1, em::kHidden}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(gain);
        int64_t const t = T.unwrap();
        CHECK_HOST(t >= 1 && t <= em::kTok) << "ergo_persistent_experts: 1..8 rows, got " << t;
        // every domain streams its own units: each needs CTAs
        CHECK_HOST(n_dom0 >= 1 && n_dom1 >= 1 && n_dom0 <= em::kMaxCtaDom && n_dom1 <= em::kMaxCtaDom)
            << "ergo_persistent_experts: domain sizes " << n_dom0 << ", " << n_dom1;
        CHECK_HOST(windows >= 1 && windows <= 3 && gain.size(0) >= windows * em::kBlock)
            << "ergo_persistent_experts: windows " << windows << " with " << gain.size(0) << " gain rows";
        TensorMatcher({em::kDoms}).with_dtype<int64_t>().with_device<kDLCPU>().verify(wimg_ptrs);
        TensorMatcher({em::kRanks}).with_dtype<int64_t>().with_device<kDLCPU>().verify(ar_peers);
        bool const ar = static_cast<int64_t const*>(ar_peers.data_ptr())[0] != 0;
        // the final units (CTAs 0 .. 16 T - 1) and, with the all-reduce, the 128 Lamport slices of every launch
        CHECK_HOST(n_dom0 + n_dom1 >= (ar ? em::kTok : t) * em::kFinalPerTok)
            << "ergo_persistent_experts: " << n_dom0 + n_dom1 << " CTAs for " << t << " rows"
            << (ar ? " with the all-reduce (128 Lamport slices)" : "");
        // sm_dom: int16 on the device, an entry for every %smid (the kernel traps on an SM past smDomN)
        int sms = 0;
        CHECK_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device.unwrap().device_id));
        CHECK_HOST(n_dom0 + n_dom1 <= sms) << "ergo_persistent_experts: " << n_dom0 + n_dom1 << " CTAs on " << sms
                                           << " SMs (one CTA per SM)";
        CHECK_HOST(sm_dom.ndim() == 1 && sm_dom.dtype().code == kDLInt && sm_dom.dtype().bits == 16
            && sm_dom.device().device_type == kDLCUDA && sm_dom.device().device_id == device.unwrap().device_id
            && sm_dom.size(0) >= sms)
            << "ergo_persistent_experts: sm_dom must be int16 [>= " << sms << " SMs] on the kernel's device";
        // Two h buffers: a CTA's units of an FC2 list (ceil(E / 2) or floor(E / 2) slots of 512 units per domain) must
        // span at most two slots. A range of <= 513 units does at any offset; the even cut gives <= ceil(U / G).
        // (The weighted cut: checked where its table is built, and the kernel traps on a wider range.)
        {
            int64_t const eMax = t * em::kTopK < windows * em::kBlock ? t * em::kTopK : windows * em::kBlock;
            int64_t const u = (eMax + 1) / 2 * em::kUnitsD;
            CHECK_HOST(u <= (em::kUnitsD + 1) * n_dom0 && u <= (em::kUnitsD + 1) * n_dom1)
                << "ergo_persistent_experts: domains of " << n_dom0 << " and " << n_dom1 << " CTAs for up to " << eMax
                << " experts (a CTA's FC2 units would span more than two slots)";
        }
        CHECK_HOST(shared.has_value() == shared_out.has_value()) << "ergo_persistent_experts: shared and shared_out";
        em::Params p;
        auto const* wp = static_cast<int64_t const*>(wimg_ptrs.data_ptr());
        p.wimg[0] = reinterpret_cast<uint8_t const*>(wp[0]);
        p.wimg[1] = reinterpret_cast<uint8_t const*>(wp[1]);
        p.smDom = static_cast<int16_t const*>(sm_dom.data_ptr());
        p.smDomN = static_cast<int>(sm_dom.size(0));
        p.nDom[0] = static_cast<int>(n_dom0);
        p.nDom[1] = static_cast<int>(n_dom1);
        p.logits = static_cast<float const*>(logits.data_ptr());
        p.bias = static_cast<float const*>(bias.data_ptr());
        p.x = static_cast<__nv_bfloat16 const*>(x.data_ptr());
        p.gain = static_cast<float const*>(gain.data_ptr());
        p.part = static_cast<float*>(part.data_ptr());
        p.partFlag = static_cast<uint32_t*>(part_flag.data_ptr());
        p.h = static_cast<uint8_t*>(h.data_ptr());
        p.hsf = static_cast<uint8_t*>(hsf.data_ptr());
        p.hFlag = static_cast<uint32_t*>(h_flag.data_ptr());
        p.y = static_cast<__nv_bfloat16*>(y.data_ptr());
        p.ssq = static_cast<float*>(ssq.data_ptr());
        p.yFlag = static_cast<uint32_t*>(y_flag.data_ptr());
        p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
        CHECK_HOST(epoch.numel() >= 3 && epoch.dtype().bits == 32 && epoch.device().device_type == kDLCUDA)
            << "ergo_persistent_experts: epoch must be a 32-bit [>= 3] device tensor";
        p.epochPtr = static_cast<uint32_t*>(epoch.data_ptr());
        auto const* ap = static_cast<int64_t const*>(ar_peers.data_ptr());
        for (int r = 0; r < em::kRanks; ++r)
        {
            p.arPeer[r] = reinterpret_cast<uint32_t*>(ap[r]);
        }
        p.shared = shared.has_value() ? static_cast<__nv_bfloat16 const*>(shared.value().data_ptr()) : nullptr;
        p.sharedOut = shared_out.has_value() ? static_cast<__nv_bfloat16*>(shared_out.value().data_ptr()) : nullptr;
        p.T = static_cast<int>(t);
        p.rank = static_cast<int>(rank);
        p.windows = static_cast<int>(windows);
        p.scaling = static_cast<float>(scaling);
        p.eps = static_cast<float>(eps);
        p.flags = 0;
        // bits 0-7: units prefetched into L2 past the ring (both archs); higher bits: Params::flags (tuning only)
        CHECK_HOST(l2_ahead >= 0 && (l2_ahead & 255) + em::kStages <= em::kThreads && l2_ahead < (1 << 24))
            << "ergo_persistent_experts: l2_ahead " << l2_ahead;
        p.flags = static_cast<int>(l2_ahead);
#if ERGO_PE_SM103
        {
            // one map pair per (image, windows), built once: under graph capture the launch keeps its copy
            static std::map<std::pair<uintptr_t, int64_t>, CUtensorMap> maps;
            int64_t const units = windows * em::kBlock * em::kImgPerWin;
            for (int d = 0; d < em::kDoms; ++d)
            {
                auto const key = std::make_pair(reinterpret_cast<uintptr_t>(p.wimg[d]), units);
                auto it = maps.find(key);
                if (it == maps.end())
                {
                    CHECK_HOST(key.first % 32 == 0) << "ergo_persistent_experts: unit images must be 32-byte aligned";
                    it = maps.emplace(key,
                                 host::tma::make_map(p.wimg[d], CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
                                     {128, 256, static_cast<cuuint64_t>(units)},
                                     {64, static_cast<cuuint64_t>(em::kUnitBytes)}, {128, 256, 1},
                                     {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B}))
                             .first;
                }
                p.tmapW[d] = it->second;
            }
        }
#endif
#if ERGO_PE_RAW_TAIL
        CHECK_HOST(raw_meta != nullptr) << "ergo_persistent_experts: the raw-tail build runs run_local_raw only";
        p.rawMeta = raw_meta;
#endif
        host::init_once([] {
            CHECK_CUDA(cudaFuncSetAttribute(
                em::ergoExpertsKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, em::kSmAlloc));
            return 0;
        });
#if ERGO_PE_PDL
        // a programmatic dependent of the kernel before it (see ERGO_PE_PDL)
        LaunchKernel(static_cast<uint32_t>(n_dom0 + n_dom1), em::kThreads, device.unwrap(), em::kSmAlloc)
            .enable_cooperative(true)
            .enable_pdl(true)(em::ergoExpertsKernel, p);
#else
        LaunchKernel(static_cast<uint32_t>(n_dom0 + n_dom1), em::kThreads, device.unwrap(), em::kSmAlloc)
            .enable_cooperative(true)(em::ergoExpertsKernel, p);
#endif
    }
};

} // namespace sglang
