// MiniMax-M3's TP4 decode layer boundary (hidden 6144) in one barrier-free kernel: a lamport all-reduce of the
// partial sums, then residual add + Gemma RMSNorm + the per-token fp8 quant the next GEMM reads, one block per row.
// Lamport protocol as AITER's lamportAllReduceWaveSplit (csrc/include/custom_all_reduce.cuh): every rank pushes
// into its peers' inboxes (uncached IPC memory, 0xffff sentinel = not arrived) and polls only its own, three
// rotating buffers, the previous round's buffer re-armed by the poller. The input is read locally only, so it
// needs neither registration nor a staging copy, in or out of CUDA graphs.
//   one-shot: pusher blocks send this rank's rows to every peer; a row block sums the four copies.
//   two-shot: row i is reduced on rank i % 4 by chunk blocks, which push the bf16 sum to every rank; a row
//   block polls its row's sums.
// Both sum in rank order in fp32 and round once, as AITER's lamport kernels do; the epilogue follows
// gemma_add_rmsnorm_fp8's math.
//
// Memory ordering, in acquire/release terms (AMDGPU LLVM memory model, GFX942/GFX950: "Memory Model" and its
// "Memory Model GFX942" code sequences; kernel start and end are system-scope acquire and release of the
// launching stream). Inside a launch there is no flag, lock or counter shared between blocks, so no atomic and
// no fence is used:
//  * send: a relaxed non-temporal store of one 16-byte packet to the peer's uncached (system-coherent) inbox.
//    The packet is its own flag: it counts as arrived only when none of its eight half-words is the 0xffff
//    sentinel (real data is canonicalized so it never is), so a partly visible packet is never consumed and the
//    publication needs no release ordering between the payload and a flag, only that the store eventually
//    becomes visible to the poller (coherence of uncached memory).
//  * poll: relaxed non-temporal loads repeated until the whole packet has arrived; the consumed value is the
//    packet itself, so no acquire ordering is needed for data read through another address.
//  * re-arm (store of the sentinel into an inbox slot) of the previous round's buffer ((round + 2) % 3, the one
//    round n - 1 used and round n + 2 uses next) happens in the launch of round n, and the buffer is written again (by
//    a peer, in its round n + 2) only after that peer has received this rank's round n + 1 data, which this rank sends
//    in the launch that follows. The re-arm is therefore released by the end of launch n (kernel end, system-scope
//    release) and acquired through the data dependency of the peer's round n + 1, so a late peer store cannot be
//    overwritten by an earlier re-arm. A rank cannot run more than one round ahead of another (round n + 1 of a rank
//    needs every peer's round n + 1 data), so three buffers are enough whatever the skew between the ranks.
//  * round counters are plain device memory of this rank, read at the start of a launch and written by one
//    thread of the launch that consumes the round: they are ordered by the stream (kernel end release, next
//    kernel start acquire). The launches of one communicator must therefore run one at a time, in order; the
//    Python side orders them (it does not check): see the shared-state contract in
//    all_reduce_norm_quant_lamport_hip.py.
#pragma once

#ifndef USE_ROCM
#error "all_reduce_norm_quant_lamport_hip.cuh is a ROCm (gfx9 wave64) kernel"
#endif

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {
namespace all_reduce_norm_quant_lamport_hip {

constexpr int kWorldSize = 4;
constexpr int kHidden = 6144;
constexpr int kPack = 8;                   // bf16 per 16-byte packet
constexpr int kThreads = kHidden / kPack;  // one packet of the row per thread
constexpr int kWaves = kThreads / 64;
constexpr float kFp8Max = 448.0f;
static_assert(kWaves * 64 == kThreads, "a row splits into whole waves");

// Inbox capacity, in rows; the Python side sizes the IPC buffer with inbox_bytes().
constexpr int kMaxOneShotRows = 64;
constexpr int kMaxTwoShotRows = 128;
constexpr int kBuffers = 3;
constexpr int64_t kRowPacks = kThreads;
// one-shot: [kBuffers][source rank][kMaxOneShotRows rows]
constexpr int64_t kOneShotSlot = kMaxOneShotRows * kRowPacks;
constexpr int64_t kOneShotBuffer = kWorldSize * kOneShotSlot;
// two-shot reduce-scatter: [kBuffers][source rank][rows owned, i / 4]
constexpr int64_t kRsSlot = (kMaxTwoShotRows / kWorldSize) * kRowPacks;
constexpr int64_t kRsBuffer = kWorldSize * kRsSlot;
// two-shot all-gather: [kBuffers][row], each row has one sender (its owner)
constexpr int64_t kAgBuffer = kMaxTwoShotRows * kRowPacks;
constexpr int64_t kRsBase = kBuffers * kOneShotBuffer;
constexpr int64_t kAgBase = kRsBase + kBuffers * kRsBuffer;
constexpr int64_t kInboxPacks = kAgBase + kBuffers * kAgBuffer;
// One-shot pushers cover 64-packet chunks, kPushChunks per block (a wave per chunk and peer).
constexpr int kChunk = 64;
constexpr int kChunksPerRow = kThreads / kChunk;
constexpr int kPushChunks = 1;
static_assert(kChunksPerRow % kPushChunks == 0 && kPushChunks * (kWorldSize - 1) <= kWaves);
// Round counters: one-shot rows, one-shot chunks, two-shot rows, two-shot chunks. A chunk's counter and its
// row's advance in step: a chunk is launched exactly when its row is.
constexpr int kChunkCounters = kMaxOneShotRows;
constexpr int kTwoShotCounters = kChunkCounters + kMaxOneShotRows * kChunksPerRow;
constexpr int kTwoShotChunkCounters = kTwoShotCounters + kMaxTwoShotRows;
constexpr int kNumCounters = kTwoShotChunkCounters + kMaxTwoShotRows * kChunksPerRow;

using u32x4 = __attribute__((__vector_size__(4 * sizeof(uint32_t)))) uint32_t;

struct __align__(16) Peers {
  u32x4* ptrs[kWorldSize];
};

// bit 15 of every half-word of w that is the 0xffff sentinel
__device__ __forceinline__ uint32_t sentinel_mask(uint32_t w) {
  const uint32_t x = ~w;
  const uint32_t tmp = ((x & 0x7fff7fffu) + 0x7fff7fffu) | x;
  return (tmp & 0x80008000u) ^ 0x80008000u;
}

// 0xffff -> 0x7fff, both NaN, so real data never looks like the sentinel
__device__ __forceinline__ u32x4 canonicalize(u32x4 v) {
#pragma unroll
  for (int k = 0; k < 4; ++k)
    v[k] ^= sentinel_mask(v[k]);
  return v;
}

__device__ __forceinline__ bool arrived(const u32x4 v) {
  return (sentinel_mask(v[0]) | sentinel_mask(v[1]) | sentinel_mask(v[2]) | sentinel_mask(v[3])) == 0;
}

__device__ __forceinline__ u32x4 poll(const u32x4* slot) {
  u32x4 v;
  do {
    asm volatile("" ::: "memory");  // keeps the load in the loop
    v = __builtin_nontemporal_load(slot);
  } while (!arrived(v));
  return v;
}

// The three peers' slots polled together: one memory latency, not three in a row. x[p - 1] is from rank
// (rank + p) % 4.
__device__ __forceinline__ void poll_peers(const u32x4* base, int64_t slot_stride, int rank, u32x4 (&x)[3]) {
  const u32x4* a = base + ((rank + 1) % kWorldSize) * slot_stride;
  const u32x4* b = base + ((rank + 2) % kWorldSize) * slot_stride;
  const u32x4* c = base + ((rank + 3) % kWorldSize) * slot_stride;
  bool da = false, db = false, dc = false;
  do {
    asm volatile("" ::: "memory");
    if (!da) x[0] = __builtin_nontemporal_load(a);
    if (!db) x[1] = __builtin_nontemporal_load(b);
    if (!dc) x[2] = __builtin_nontemporal_load(c);
    da = arrived(x[0]);
    db = arrived(x[1]);
    dc = arrived(x[2]);
  } while (!(da && db && dc));
}

__device__ __forceinline__ void send(u32x4* slot, u32x4 v) {
  __builtin_nontemporal_store(v, slot);
}

__device__ __forceinline__ void rearm(u32x4* slot) {
  const u32x4 sentinel{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
  __builtin_nontemporal_store(sentinel, slot);
}

// bf16 is the top half of an fp32: bit operations, so no packet needs an address (it would go to scratch).
__device__ __forceinline__ void unpack(const u32x4 p, float (&v)[kPack]) {
#pragma unroll
  for (int k = 0; k < kPack / 2; ++k) {
    v[2 * k] = __uint_as_float(p[k] << 16);
    v[2 * k + 1] = __uint_as_float(p[k] & 0xFFFF0000u);
  }
}

__device__ __forceinline__ uint32_t bf16_bits(float v) {
  return __builtin_bit_cast(uint16_t, __float2bfloat16(v));
}

__device__ __forceinline__ u32x4 pack(const float (&v)[kPack]) {
  return u32x4{
      bf16_bits(v[0]) | bf16_bits(v[1]) << 16,
      bf16_bits(v[2]) | bf16_bits(v[3]) << 16,
      bf16_bits(v[4]) | bf16_bits(v[5]) << 16,
      bf16_bits(v[6]) | bf16_bits(v[7]) << 16};
}

// The bf16 sum (canonical bits) of this rank's `own` and the peers' x (poll_peers order), added in rank
// order 0..3 in fp32 and rounded once.
__device__ __forceinline__ u32x4 sum_ranks(int rank, const u32x4 own, const u32x4 (&x)[3]) {
  float s[kPack], v[kPack];
#pragma unroll
  for (int r = 0; r < kWorldSize; ++r) {
    const int p = (r - rank + kWorldSize) % kWorldSize;
    const u32x4 val = p == 0 ? own : p == 1 ? x[0] : p == 2 ? x[1] : x[2];
    unpack(val, r == 0 ? s : v);
    if (r > 0) {
#pragma unroll
      for (int j = 0; j < kPack; ++j)
        s[j] += v[j];
    }
  }
  return canonicalize(pack(s));
}

// Rounds through bf16, as storing the value and reading it back does.
__device__ __forceinline__ float round_bf16(float v) {
  return __bfloat162float(__float2bfloat16(v));
}

// Sum (or max) over the block; every thread gets the result. `slots` holds one value per wave.
template <bool kMax>
__device__ __forceinline__ float block_reduce(float v, float* slots) {
#pragma unroll
  for (int mask = 32; mask > 0; mask >>= 1) {
    const float other = __shfl_xor(v, mask, 64);
    v = kMax ? fmaxf(v, other) : v + other;
  }
  if (threadIdx.x % 64 == 0) slots[threadIdx.x / 64] = v;
  __syncthreads();
  float total = slots[0];
#pragma unroll
  for (int w = 1; w < kWaves; ++w)
    total = kMax ? fmaxf(total, slots[w]) : total + slots[w];
  __syncthreads();  // the slots are reused by the next reduction
  return total;
}

// fp8 e4m3fn of four values already clamped to +-448, round to nearest even (gfx950's OCP flavour).
__device__ __forceinline__ uint32_t fp8x4(float a, float b, float c, float d) {
  int packed = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
  packed = __builtin_amdgcn_cvt_pk_fp8_f32(c, d, packed, true);
  return static_cast<uint32_t>(packed);
}

struct Epilogue {
  const u32x4* residual;
  const u32x4* weight;
  float eps;
  u32x4* residual_out;
  uint2* q_out;
  float* scale_out;
  u32x4* norm_out;
};

// residual_out = sum + residual, then the Gemma norm (bf16) and its per-token fp8 quant, for packet t of row.
template <bool kKeepBf16>
__device__ __forceinline__ void
epilogue(const Epilogue& e, int row, int t, const u32x4 sum, const float (&res)[kPack], float* slots) {
  const int64_t index = static_cast<int64_t>(row) * kRowPacks + t;
  float gamma[kPack];
  unpack(e.weight[t], gamma);
  float s[kPack];
  unpack(sum, s);
  float sum_sq = 0.0f;
#pragma unroll
  for (int j = 0; j < kPack; ++j) {
    s[j] += res[j];
    sum_sq += s[j] * s[j];
  }
  e.residual_out[index] = pack(s);
  const float rstd = 1.0f / sqrtf(block_reduce<false>(sum_sq, slots) / kHidden + e.eps);
  float y[kPack];
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < kPack; ++j) {
    y[j] = round_bf16(s[j] * rstd * (1.0f + gamma[j]));
    amax = fmaxf(amax, fabsf(y[j]));
  }
  if constexpr (kKeepBf16) e.norm_out[index] = pack(y);
  // aiter's per-token quant: v_rcp_f32 of the scale. An all-zero row (graph padding) has scale 0, so its codes
  // saturate to -448 and dequantize to zero; the amax is not floored, to keep the per-token codes of that kernel.
  const float scale = block_reduce<true>(amax, slots) * (1.0f / kFp8Max);
  const float inv = __builtin_amdgcn_rcpf(scale);
  if (t == 0) e.scale_out[row] = scale;
#pragma unroll
  for (int j = 0; j < kPack; ++j)
    y[j] = fminf(fmaxf(y[j] * inv, -kFp8Max), kFp8Max);
  e.q_out[index] = make_uint2(fp8x4(y[0], y[1], y[2], y[3]), fp8x4(y[4], y[5], y[6], y[7]));
}

// One-shot. The first rows * kChunksPerRow / kPushChunks blocks push this rank's chunks to every peer (a
// wave per chunk and peer) and re-arm the peer's slots of the previous round, which the row blocks read in the
// last launch; the last `rows` blocks each poll a row's three copies, sum and run the epilogue.
template <bool kKeepBf16>
__global__ void __launch_bounds__(kThreads) one_shot_kernel(
    const u32x4* __restrict__ input, Peers peers, uint32_t* __restrict__ counters, int rank, int rows, Epilogue e) {
  __shared__ float slots[kWaves];
  __shared__ uint32_t s_round[kPushChunks];
  const int num_pushers = rows * (kChunksPerRow / kPushChunks);
  u32x4* self = peers.ptrs[rank];
  if (static_cast<int>(blockIdx.x) < num_pushers) {
    uint32_t* chunk_counters = counters + kChunkCounters + blockIdx.x * kPushChunks;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int group = wave / (kWorldSize - 1);
    if (threadIdx.x < kPushChunks) s_round[threadIdx.x] = chunk_counters[threadIdx.x];
    __syncthreads();
    if (group >= kPushChunks) return;
    const int peer = (rank + 1 + wave % (kWorldSize - 1)) % kWorldSize;
    const uint32_t round = s_round[group];
    const int64_t pos = static_cast<int64_t>(blockIdx.x * kPushChunks + group) * kChunk + threadIdx.x % 64;
    send(peers.ptrs[peer] + round * kOneShotBuffer + rank * kOneShotSlot + pos, canonicalize(input[pos]));
    rearm(self + (round + 2) % kBuffers * kOneShotBuffer + peer * kOneShotSlot + pos);
    if (threadIdx.x % 64 == 0 && wave % (kWorldSize - 1) == 0) chunk_counters[group] = (round + 1) % kBuffers;
    return;
  }
  const int row = blockIdx.x - num_pushers;
  const int t = threadIdx.x;
  uint32_t* counter = counters + row;
  if (t == 0) s_round[0] = *counter;
  const int64_t index = static_cast<int64_t>(row) * kRowPacks + t;
  const u32x4 own = canonicalize(input[index]);
  float res[kPack];
  unpack(e.residual[index], res);  // loads while the ranks exchange
  __syncthreads();
  const uint32_t round = s_round[0];
  u32x4 x[3];
  poll_peers(self + round * kOneShotBuffer + index, kOneShotSlot, rank, x);
  if (t == 0) *counter = (round + 1) % kBuffers;
  epilogue<kKeepBf16>(e, row, t, sum_ranks(rank, own, x), res, slots);
}

// Two-shot, the exchange spread over chunk blocks. The first rows * kChunksPerRow blocks each own a
// 64-packet chunk: on the row's owner (row % 4) wave w polls the copy of peer (rank + 1 + w) % 4 from the
// reduce-scatter inbox, every wave sums the four in rank order (same bits), wave w pushes the sum to that peer's
// all-gather inbox and re-arms the polled slot of the previous round, wave 0 also writes it to this rank's own
// all-gather inbox; elsewhere wave 0 pushes this rank's copy to the owner. The last `rows` blocks each poll
// their row's sums from this rank's all-gather inbox, re-arm them and run the epilogue.
template <bool kKeepBf16>
__global__ void __launch_bounds__(kThreads) two_shot_kernel(
    const u32x4* __restrict__ input, Peers peers, uint32_t* __restrict__ counters, int rank, int rows, Epilogue e) {
  __shared__ float slots[kWaves];
  __shared__ uint32_t s_round;
  __shared__ u32x4 s_data[kWorldSize][kChunk];
  const int num_chunks = rows * kChunksPerRow;
  u32x4* self = peers.ptrs[rank];
  if (static_cast<int>(blockIdx.x) < num_chunks) {
    uint32_t* counter = counters + kTwoShotChunkCounters + blockIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int lane = threadIdx.x % 64;
    if (threadIdx.x == 0) s_round = *counter;
    __syncthreads();
    const bool active = wave < kWorldSize - 1;
    const uint32_t round = s_round;
    const int row = blockIdx.x / kChunksPerRow;
    const int owner = row % kWorldSize;
    const int64_t pos = static_cast<int64_t>(blockIdx.x) * kChunk + lane;  // packet of the message
    const int64_t rs_pos = static_cast<int64_t>(row / kWorldSize) * kRowPacks + pos % kRowPacks;
    if (owner != rank) {  // block-uniform
      if (wave == 0) {
        send(peers.ptrs[owner] + kRsBase + round * kRsBuffer + rank * kRsSlot + rs_pos, canonicalize(input[pos]));
        if (lane == 0) *counter = (round + 1) % kBuffers;
      }
      return;
    }
    const int peer = (rank + 1 + wave) % kWorldSize;
    if (active) {
      s_data[peer][lane] = poll(self + kRsBase + round * kRsBuffer + peer * kRsSlot + rs_pos);
      if (wave == 0) s_data[rank][lane] = canonicalize(input[pos]);
      rearm(self + kRsBase + (round + 2) % kBuffers * kRsBuffer + peer * kRsSlot + rs_pos);
    }
    __syncthreads();
    if (!active) return;
    float s[kPack], v[kPack];
#pragma unroll
    for (int r = 0; r < kWorldSize; ++r) {
      unpack(s_data[r][lane], r == 0 ? s : v);
      if (r > 0) {
#pragma unroll
        for (int j = 0; j < kPack; ++j)
          s[j] += v[j];
      }
    }
    const u32x4 sum = canonicalize(pack(s));
    send(peers.ptrs[peer] + kAgBase + round * kAgBuffer + pos, sum);
    if (wave == 0) {
      send(self + kAgBase + round * kAgBuffer + pos, sum);
      if (lane == 0) *counter = (round + 1) % kBuffers;
    }
    return;
  }
  const int row = blockIdx.x - num_chunks;
  const int t = threadIdx.x;
  uint32_t* counter = counters + kTwoShotCounters + row;
  if (t == 0) s_round = *counter;
  const int64_t index = static_cast<int64_t>(row) * kRowPacks + t;
  float res[kPack];
  unpack(e.residual[index], res);
  __syncthreads();
  const uint32_t round = s_round;
  const u32x4 sum = poll(self + kAgBase + round * kAgBuffer + index);
  rearm(self + kAgBase + (round + 2) % kBuffers * kAgBuffer + index);
  if (t == 0) *counter = (round + 1) % kBuffers;
  epilogue<kKeepBf16>(e, row, t, sum, res, slots);
}

struct AllReduceNormQuantLamport {
  /// \brief Bytes of one rank's IPC inbox.
  static int64_t inbox_bytes() {
    return kInboxPacks * 16;
  }

  /// \brief Round counters the caller allocates (int32, zeroed, rank-local).
  static int64_t num_counters() {
    return kNumCounters;
  }

  /// \brief Largest row counts of the one-shot and the two-shot.
  static int64_t max_rows(bool two_shot) {
    return two_shot ? kMaxTwoShotRows : kMaxOneShotRows;
  }

  /// \brief Fills this rank's inbox with the sentinel; every rank must finish before any rank sends. One-time, at
  ///   construction: the device-wide synchronize is intended (the sentinel must be in memory before the barrier that
  ///   lets any rank send), so it is not on a launch stream.
  static void init_inbox(int64_t inbox) {
    host::RuntimeDeviceCheck(hipMemset(reinterpret_cast<void*>(inbox), 0xff, inbox_bytes()));
    host::RuntimeDeviceCheck(hipDeviceSynchronize());
  }

  /// \brief residual_out, q_out and scale_out (and norm_out) = the boundary of the bf16 [m, 6144] partial sums
  ///   `input` with `residual` and the Gemma weight `weight` (applied as 1 + weight), quantized per token.
  /// \param counters int32 [num_counters()], rank-local, zeroed once.
  /// \param inbox0..inbox3 every rank's inbox (this rank's own, the peers' mapped), by rank.
  /// \param q_out fp8 e4m3fn codes as bytes: [m, 6144].
  /// \param scale_out fp32: m of them.
  /// \param two_shot the same on every rank.
  static void
  run(const tvm::ffi::TensorView input,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView residual_out,
      const tvm::ffi::TensorView q_out,
      const tvm::ffi::TensorView scale_out,
      const tvm::ffi::TensorView norm_out,
      const tvm::ffi::TensorView counters,
      int64_t inbox0,
      int64_t inbox1,
      int64_t inbox2,
      int64_t inbox3,
      int64_t rank,
      double eps,
      bool keep_bf16,
      bool two_shot) {
    using namespace host;
    auto M = SymbolicSize{"num_rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({M, kHidden})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(input)
        .verify(residual)
        .verify(residual_out);
    TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(device).verify(weight);
    TensorMatcher({kNumCounters}).with_dtype<int32_t>().with_device(device).verify(counters);
    const int64_t rows = M.unwrap();
    RuntimeCheck(rows >= 1 && rows <= max_rows(two_shot), "all_reduce_norm_quant_lamport: ", rows, " rows");
    RuntimeCheck(rank >= 0 && rank < kWorldSize, "rank ", rank);
    if (keep_bf16) TensorMatcher({M, kHidden}).with_dtype<bf16_t>().with_device(device).verify(norm_out);
    TensorMatcher({M, kHidden}).with_dtype<uint8_t>().with_device(device).verify(q_out);
    RuntimeCheck(scale_out.numel() == rows && scale_out.is_contiguous(), "scale_out must hold ", rows, " floats");

    Peers peers;
    const int64_t inboxes[kWorldSize] = {inbox0, inbox1, inbox2, inbox3};
    for (int r = 0; r < kWorldSize; ++r)
      peers.ptrs[r] = reinterpret_cast<u32x4*>(inboxes[r]);
    const Epilogue e{
        static_cast<const u32x4*>(residual.data_ptr()),
        static_cast<const u32x4*>(weight.data_ptr()),
        static_cast<float>(eps),
        static_cast<u32x4*>(residual_out.data_ptr()),
        static_cast<uint2*>(q_out.data_ptr()),
        static_cast<float*>(scale_out.data_ptr()),
        keep_bf16 ? static_cast<u32x4*>(norm_out.data_ptr()) : nullptr};
    const auto* in = static_cast<const u32x4*>(input.data_ptr());
    auto* cnt = static_cast<uint32_t*>(counters.data_ptr());
    const auto stream = LaunchKernel::resolve_device(device.unwrap());
    const int r = static_cast<int>(rank);
    const int m = static_cast<int>(rows);
    if (two_shot) {
      LaunchKernel(static_cast<uint32_t>(m * kChunksPerRow + m), kThreads, stream)(
          pick<true>(keep_bf16), in, peers, cnt, r, m, e);
    } else {
      const auto blocks = static_cast<uint32_t>(m * (kChunksPerRow / kPushChunks) + m);
      LaunchKernel(blocks, kThreads, stream)(pick<false>(keep_bf16), in, peers, cnt, r, m, e);
    }
  }

 private:
  using KernelFn = void (*)(const u32x4*, Peers, uint32_t*, int, int, Epilogue);

  template <bool kTwoShot, bool kKeepBf16>
  static KernelFn kernel() {
    if constexpr (kTwoShot)
      return two_shot_kernel<kKeepBf16>;
    else
      return one_shot_kernel<kKeepBf16>;
  }

  template <bool kTwoShot>
  static KernelFn pick(bool keep_bf16) {
    return keep_bf16 ? kernel<kTwoShot, true>() : kernel<kTwoShot, false>();
  }
};

}  // namespace all_reduce_norm_quant_lamport_hip
}  // namespace sglang
