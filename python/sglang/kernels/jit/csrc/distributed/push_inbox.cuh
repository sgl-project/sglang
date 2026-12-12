// gfx1250 one-shot and two-shot all-reduce, and all-gather, over inboxes of
// their own, included by custom_all_reduce.cuh on ROCm. Rounds are counted per
// wave32; only gfx1250 builds instantiate these kernels.
//
// The push plane re-arms a slot right after reading it, inside the call, which
// puts a round of stores to the slots the call just polled on its critical path.
// The inbox rotates three buffers instead: a call reads buffer `round` and
// re-arms buffer `(round + 2) % 3`, which no peer writes before this rank's next
// call has started: a peer's round + 2 kernel starts only after its whole round
// + 1 kernel, which read data this rank sent in round + 1. This needs each
// call to be one kernel that ends before the next starts on the same stream (no
// PDL, persistent or fused variants). Rounds are counted per wave of 32 packs,
// rank-local, so a call of any size advances exactly the waves it runs and every
// rank agrees on them. Only these kernels write the counters, always a value
// below kInboxBuffers, so the buffer index is not reduced again: any ALU on the
// round before the first remote store is on the decode-size critical path.
//
// A poll issues all its loads in one batch, with no branch between them (a load
// behind a branch waits for the one before it): the all-reduce polls load the
// own, never written line too and mask it out, the gather polls pick the peers'
// lines by select.
//
// Layout of a rank's inbox, in 16-byte packs of `slot` each:
//   [kInboxBuffers][world_size][slot]  one-shot data and two-shot reduce-scatter
//   [world_size][slot]                 two-shot all-gather, re-armed when read
// A pack is empty while it holds a zero word: the producer remaps zero words
// (LamportTrait), as on the push plane, and the sum is in rank order.
#pragma once

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/distributed/ptx.cuh>

#include <cstddef>
#include <cstdint>

namespace sglang {

namespace inbox_detail {

using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
using global_u32x4_t = __attribute__((address_space(1))) u32x4_t;

/// Poll of this rank's inbox at system scope, which is faster than an agent-scope
/// poll here. The signal fence keeps a polling loop from hoisting the load.
template <typename V>
SGL_DEVICE void ld_poll_16B(V& x, const void* addr, int64_t vec_offset) {
  static_assert(alignof(V) == 16 && sizeof(V) == 16);
  const auto ptr = static_cast<const u32x4_t*>(addr) + vec_offset;
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_global_load_b128)
  __atomic_signal_fence(__ATOMIC_SEQ_CST);
  const u32x4_t val = __builtin_amdgcn_global_load_b128((global_u32x4_t*)ptr, "");
#else
  const u32x4_t val = *reinterpret_cast<const volatile u32x4_t*>(ptr);
#endif
  x = *reinterpret_cast<const V*>(&val);
}

}  // namespace inbox_detail

inline constexpr uint32_t kInboxBuffers = 3;
inline constexpr uint32_t kInboxWave = 32;

/// Threads per block for `packs` packs a thread: small blocks spread a decode-size
/// call over more CUs, large ones cut the block count of a big call. Measured
/// graph-mode crossovers; re-tune with the kernels.
inline uint32_t inbox_block_size(uint32_t packs) {
  return packs <= 2048 ? 64u : packs <= 384u * 1024 ? 256u : 512u;
}

/// The same for the gather inbox, whose crossover to 512 threads is lower (3 MB).
inline uint32_t gather_block_size(uint32_t packs) {
  return packs <= 2048 ? 64u : packs <= 192u * 1024 ? 256u : 512u;
}

/// Kernel arguments are scalars and pointers only: gfx1250 preloads them into
/// SGPRs up to the first aggregate, and an aggregate costs serial scalar loads
/// before the first remote store. Each peer inbox is a pointer argument of its
/// own: 8 up to 8 ranks, 16 up to 16, so the small groups take no more arguments
/// than they need. The inbox table is selected by constant index only, since a
/// runtime index would put it in scratch.
template <uint32_t kWorldSize>
inline constexpr uint32_t kInboxPtrs = kWorldSize <= 8 ? 8 : 16;
template <std::size_t>
using inbox_ptr_t = uint8_t*;

#define SGL_INBOX_PARAMS uint32_t *__restrict__ rounds, uint32_t slot, uint32_t rank, Ptrs... w

template <uint32_t kWorldSize>
struct InboxTable {
  static_assert(kWorldSize <= 16);
  uint8_t* w[kInboxPtrs<kWorldSize>];
  uint8_t* own;

  template <typename... Ptrs>
  SGL_DEVICE InboxTable(uint32_t rank, Ptrs... ptrs) : w{ptrs...}, own(w[0]) {
    static_assert(sizeof...(Ptrs) == kInboxPtrs<kWorldSize>);
#pragma unroll
    for (uint32_t i = 1; i < kWorldSize; ++i) {
      own = i == rank ? w[i] : own;
    }
  }
};

template <typename T, uint32_t kWorldSize, uint32_t kBlock, typename... Ptrs>
__global__ __launch_bounds__(kBlock, 1) void all_reduce_1shot_inbox_kernel(
    const void* __restrict__ input, void* __restrict__ output, uint32_t num_vecs, SGL_INBOX_PARAMS) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  using Lamport = distributed::LamportTrait<T, kVecSize * 2, /*kAtom=*/4>;
  const uint32_t vid = blockIdx.x * kBlock + threadIdx.x;
  const uint32_t wave = __builtin_amdgcn_readfirstlane(vid / kInboxWave);
  // waves past the input sit the call out and keep their round
  if (wave * kInboxWave >= num_vecs) return;
  const InboxTable<kWorldSize> tab{rank, w...};
  const uint32_t round = rounds[wave];
  const uint32_t rearm = (round + 2) % kInboxBuffers;
  const auto slot_ptr = [&](uint8_t* base, uint32_t buffer, uint32_t src) {
    return base + (static_cast<uint64_t>(buffer * kWorldSize + src) * slot) * sizeof(vec_t);
  };

  if (vid < num_vecs) {
    vec_t self;
    self.load(input, vid);
    Lamport::clear_pos_zero(self.data());
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      if (i != rank) ptx::st_relaxed_16B(self, slot_ptr(tab.w[i], round, rank), vid);
    }
    vec_t vec[kWorldSize];
    do {
      bool has_zero = false;
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        inbox_detail::ld_poll_16B(vec[i], slot_ptr(tab.own, round, i), vid);
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        has_zero |= ((i != rank) & Lamport::has_pos_zero(vec[i].data()));
      }
      if (!has_zero) break;
    } while (true);
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      if (i == rank) vec[i] = self;
    }
    reduce_vec(vec).store(output, vid);
  }

  // every lane of a running wave re-arms its previous buffer, whatever the size of this call
  vec_t empty;
  Lamport::fill_pos_zero(empty.data());
#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    if (i != rank) ptx::st_relaxed_16B(empty, slot_ptr(tab.own, rearm, i), vid);
  }
  if (threadIdx.x % kInboxWave == 0) rounds[wave] = (round + 1) % kInboxBuffers;
}

/// Chunk c of the flat tensor (`part` packs, the last ones may be short) is owned
/// by rank c, and thread j owns pack j of every chunk: it sends pack j of chunk c
/// to rank c, sums pack j of its own chunk and sends the sum to every peer, then
/// collects pack j of the peers' chunks. The reduce-scatter takes one round of
/// the shared buffers on the thread's wave, as the one-shot does.
template <typename T, uint32_t kWorldSize, uint32_t kBlock, typename... Ptrs>
__global__ __launch_bounds__(kBlock, 1) void all_reduce_2shot_inbox_kernel(
    const void* __restrict__ input, void* __restrict__ output, uint32_t num_vecs, uint32_t part, SGL_INBOX_PARAMS) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  using Lamport = distributed::LamportTrait<T, kVecSize * 2, /*kAtom=*/4>;
  const uint32_t j = blockIdx.x * kBlock + threadIdx.x;
  const uint32_t wave = __builtin_amdgcn_readfirstlane(j / kInboxWave);
  if (wave * kInboxWave >= part) return;
  const InboxTable<kWorldSize> tab{rank, w...};
  const uint32_t round = rounds[wave];
  const uint32_t rearm = (round + 2) % kInboxBuffers;
  const auto slot_ptr = [&](uint8_t* base, uint32_t buffer, uint32_t src) {
    return base + (static_cast<uint64_t>(buffer * kWorldSize + src) * slot) * sizeof(vec_t);
  };
  // the all-gather area follows the rotating buffers
  const auto gather_ptr = [&](uint8_t* base, uint32_t src) { return slot_ptr(base, kInboxBuffers, src); };
  vec_t empty;
  Lamport::fill_pos_zero(empty.data());

  if (j < part) {
    vec_t parts[kWorldSize];
#pragma unroll
    for (uint32_t c = 0; c < kWorldSize; ++c) {
      if (c * part + j < num_vecs) parts[c].load(input, c * part + j);
    }
    // reduce-scatter
#pragma unroll
    for (uint32_t c = 0; c < kWorldSize; ++c) {
      if (c != rank && c * part + j < num_vecs) {
        Lamport::clear_pos_zero(parts[c].data());
        ptx::st_relaxed_16B(parts[c], slot_ptr(tab.w[c], round, rank), j);
      }
    }
    // this rank's chunk: the sum of pack j over the ranks, to every peer
    if (rank * part + j < num_vecs) {
      vec_t vec[kWorldSize];
      do {
        bool has_zero = false;
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          inbox_detail::ld_poll_16B(vec[i], slot_ptr(tab.own, round, i), j);
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (uint32_t i = 0; i < kWorldSize; ++i) {
          has_zero |= ((i != rank) & Lamport::has_pos_zero(vec[i].data()));
        }
        if (!has_zero) break;
      } while (true);
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (i == rank) vec[i] = parts[i];
      }
      auto sum = reduce_vec(vec);
      // remap before the local store too, so every rank holds identical bits
      Lamport::clear_pos_zero(sum.data());
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (i != rank) ptx::st_relaxed_16B(sum, gather_ptr(tab.w[i], rank), j);
      }
      sum.store(output, rank * part + j);
    }
    // all-gather: re-armed as soon as read; a peer writes it again only with this
    // rank's reduce-scatter data of a later call, sent after this kernel
    vec_t got[kWorldSize];
    bool pending;
    do {
#pragma unroll
      for (uint32_t c = 0; c < kWorldSize; ++c) {
        inbox_detail::ld_poll_16B(got[c], gather_ptr(tab.own, c), j);
      }
      __builtin_amdgcn_sched_barrier(0);
      pending = false;
#pragma unroll
      for (uint32_t c = 0; c < kWorldSize; ++c) {
        pending |= (c != rank) & (c * part + j < num_vecs) & Lamport::has_pos_zero(got[c].data());
      }
    } while (pending);
#pragma unroll
    for (uint32_t c = 0; c < kWorldSize; ++c) {
      if (c != rank && c * part + j < num_vecs) {
        got[c].store(output, c * part + j);
        ptx::st_relaxed_16B(empty, gather_ptr(tab.own, c), j);
      }
    }
  }

#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    if (i != rank) ptx::st_relaxed_16B(empty, slot_ptr(tab.own, rearm, i), j);
  }
  if (threadIdx.x % kInboxWave == 0) rounds[wave] = (round + 1) % kInboxBuffers;
}

/// All-gather along dim 0 over a gather inbox of its own, byte for byte, with
/// the three rotating buffers and per-wave rounds of the inbox all-reduce. Thread
/// j sends pack j into slot `rank` of buffer `round` of every peer and re-arms
/// buffer `(round + 2) % 3`. kGatherEmpty is the empty marker (the inbox is armed
/// with it), so a pack holding that word also sends an escape mask (bit w: word w
/// is a real kGatherEmpty, bit 4 always), and such a word is pending until its bit
/// arrives. A receiver reads a mask only for a pack that shows some marker words,
/// or only marker words after a few polls, and re-arms it as soon as it has read
/// it, for the current round; the sender writes it again three rounds later. The
/// tail lanes of the last wave run the poll loop with nothing pending rather than
/// branch around it, which keeps the loop out of a divergent region.
/// Layout of a rank's gather inbox: [kInboxBuffers][world_size][slot] packs, then
/// [kInboxBuffers][world_size][slot] escape words.
inline constexpr uint32_t kGatherMaskSpins = 8;
/// Rare in every dtype, unlike zero: a bf16 pair (-0.0, smallest denormal), an
/// int32 of -2^31 + 1, an fp32 denormal. Integer data bit-cast to a float dtype,
/// zeros included, then needs no escape masks.
inline constexpr uint32_t kGatherEmpty = 0x80000001u;
/// Up to this many packs (2 MB) a receiver polls every mask with the packs, so a
/// real marker word costs no extra trip; above, the extra loads cost bandwidth.
inline constexpr uint32_t kGatherBatchMaskPacks = 128u * 1024;

/// kPairForward (partition pairs, rank 2g + h = partition h of accelerator g):
/// a rank pushes its pack to its sibling and to partition h of every other
/// accelerator, which forward it to their siblings, so each piece enters every
/// other accelerator once instead of twice; the forward costs a hop on the
/// pair link.
/// kSplit: the grid holds kGatherRoles<kPairForward> copies of the blocks, one a
/// role: senders (push this rank's packs), then receivers (poll and store), and
/// with kPairForward forwarders (poll the same partition of the other
/// accelerators, forward to the sibling) before the pair receivers (poll the
/// sibling and its forwards). A load waits for the acknowledgements of the
/// stores its own wave issued before it, so a sender wave never loads after its
/// pushes and a receiver wave never stores to a peer before it polls. Waves of a
/// role only wait on waves of earlier roles, which the dispatcher starts first.
/// Each role counts its own rounds, `rounds` + role x (slot / kInboxWave); the
/// combined kernel (!kSplit) moves every role's count, so the two forms can
/// alternate. The last role re-arms.
template <bool kPairForward>
inline constexpr uint32_t kGatherRoles = kPairForward ? 3 : 2;
inline constexpr uint32_t kGatherMaxRoles = 3;

template <uint32_t kWorldSize, uint32_t kBlock, bool kBatchMasks, bool kPairForward, bool kSplit, typename... Ptrs>
__global__ __launch_bounds__(kBlock, 1) void all_gather_inbox_kernel(
    const void* __restrict__ input, void* __restrict__ output, uint32_t num_vecs, SGL_INBOX_PARAMS) {
  using namespace device;
  using pack_t = AlignedVector<uint32_t, 4>;
  static_assert(!kPairForward || (kWorldSize % 2 == 0 && kWorldSize >= 4), "pair forwarding needs 2+ partition pairs");
  constexpr uint32_t kMaskSet = 1u << 4;
  constexpr uint32_t kRoles = kSplit ? kGatherRoles<kPairForward> : 1;
  // the role is uniform over a block: blocks [role x per_role, (role + 1) x per_role)
  const uint32_t per_role = gridDim.x / kRoles;
  const uint32_t role = kSplit ? blockIdx.x / per_role : 0;
  const uint32_t vid = (blockIdx.x - role * per_role) * kBlock + threadIdx.x;
  const uint32_t wave = __builtin_amdgcn_readfirstlane(vid / kInboxWave);
  if (wave * kInboxWave >= num_vecs) return;
  const InboxTable<kWorldSize> tab{rank, w...};
  const uint32_t role_rounds = slot / kInboxWave;
  const uint32_t round = rounds[role * role_rounds + wave];
  const bool sends = !kSplit || role == 0;
  const bool last_role = !kSplit || role == kRoles - 1;
  const uint32_t rearm = (round + 2) % kInboxBuffers;
  const bool live = vid < num_vecs;
  const uint64_t escape_offset = static_cast<uint64_t>(kInboxBuffers * kWorldSize) * slot * sizeof(pack_t);
  const auto index = [&](uint32_t buffer, uint32_t src) {
    return static_cast<uint64_t>(buffer * kWorldSize + src) * slot + vid;
  };
  const auto pack_ptr = [&](uint8_t* base, uint32_t buffer, uint32_t src) {
    return reinterpret_cast<pack_t*>(base) + index(buffer, src);
  };
  const auto escape_ptr = [&](uint8_t* base, uint32_t buffer, uint32_t src) {
    return reinterpret_cast<uint32_t*>(base + escape_offset) + index(buffer, src);
  };
  const auto out = static_cast<pack_t*>(output);

  if (sends) {
    pack_t v;
    v[0] = v[1] = v[2] = v[3] = 0;
    if (live) v = static_cast<const pack_t*>(input)[vid];
    uint32_t mask = 0;
#pragma unroll
    for (uint32_t w = 0; w < 4; ++w) {
      mask |= (v[w] == kGatherEmpty ? 1u : 0u) << w;
    }
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      // with kPairForward, only the sibling and the same partition of the other
      // accelerators; their siblings get it forwarded
      const bool to = i != rank && (!kPairForward || ((i ^ rank) & 1u) == 0 || i == (rank ^ 1u));
      if (to && live) {
        ptx::st_relaxed_16B(v, pack_ptr(tab.w[i], round, rank), 0);
        if (mask) {
          __hip_atomic_store(
              escape_ptr(tab.w[i], round, rank), mask | kMaskSet, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
      }
    }
    if (live) out[rank * num_vecs + vid] = v;
  }

  // polls this rank's slots from the ranks in `src` until none is pending, in
  // one batch of loads a spin; the peers are picked by select so the loads stay
  // in one batch
  const auto poll = [&]<uint32_t kN>(const uint32_t (&src)[kN], pack_t(&got)[kN], uint32_t (&escape)[kN]) {
    bool pending;
    uint32_t spins = 0;
    do {
#pragma unroll
      for (uint32_t k = 0; k < kN; ++k) {
        inbox_detail::ld_poll_16B(got[k], pack_ptr(tab.own, round, src[k]), 0);
        if constexpr (kBatchMasks) {
          escape[k] =
              __hip_atomic_load(escape_ptr(tab.own, round, src[k]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
      }
      __builtin_amdgcn_sched_barrier(0);
      uint32_t markers[kN];
      bool read_mask = false;
#pragma unroll
      for (uint32_t k = 0; k < kN; ++k) {
        uint32_t z = 0;
#pragma unroll
        for (uint32_t w = 0; w < 4; ++w) {
          z |= (got[k][w] == kGatherEmpty ? 1u : 0u) << w;
        }
        markers[k] = live ? z & ~escape[k] : 0u;
        // an all-marker pack has most likely not landed yet: its mask is read only
        // after a few polls, so data without marker words reads none
        read_mask |= (markers[k] != 0) & ((markers[k] != 0xfu) | (spins >= kGatherMaskSpins));
      }
      if (!kBatchMasks && read_mask) {
#pragma unroll
        for (uint32_t k = 0; k < kN; ++k) {
          if (markers[k]) {
            escape[k] =
                __hip_atomic_load(escape_ptr(tab.own, round, src[k]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          }
        }
      }
      pending = false;
#pragma unroll
      for (uint32_t k = 0; k < kN; ++k) {
        pending |= (markers[k] & ~escape[k]) != 0;
      }
      ++spins;
    } while (pending);
  };
  // stores what `poll` collected and frees the escape words it read
  const auto finish = [&]<uint32_t kN>(
                          const uint32_t (&src)[kN], const pack_t(&got)[kN], const uint32_t (&escape)[kN]) {
    if (live) {
#pragma unroll
      for (uint32_t k = 0; k < kN; ++k) {
        out[src[k] * num_vecs + vid] = got[k];
        if (escape[k]) {
          __hip_atomic_store(escape_ptr(tab.own, round, src[k]), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
      }
    }
  };
  const auto wrap = [](uint32_t p) { return p >= kWorldSize ? p - kWorldSize : p; };

  if constexpr (!kPairForward) {
    if (!kSplit || role == 1) {
      // every peer, (rank + k) % kWorldSize for k = 1 .. kWorldSize - 1
      constexpr uint32_t kPeers = kWorldSize - 1;
      uint32_t peer[kPeers];
#pragma unroll
      for (uint32_t k = 0; k < kPeers; ++k) {
        peer[k] = wrap(rank + k + 1);
      }
      pack_t got[kPeers];
      uint32_t escape[kPeers] = {};
      poll(peer, got, escape);
      finish(peer, got, escape);
    }
  } else {
    // first the same partition of every other accelerator, which pushed here;
    // those packs go on to the sibling, in the slots their owners would fill, so
    // each slot keeps one writer. The sibling forwards the other half's the same
    // way, so a thread waits on its sibling's forwards only after making its own.
    const uint32_t sibling = rank ^ 1u;
    if (!kSplit || role == 1) {
      constexpr uint32_t kCross = kWorldSize / 2 - 1;
      uint32_t cross[kCross];
#pragma unroll
      for (uint32_t k = 0; k < kCross; ++k) {
        cross[k] = wrap(rank + 2 * (k + 1));
      }
      pack_t got_x[kCross];
      uint32_t escape_x[kCross] = {};
      poll(cross, got_x, escape_x);
      uint8_t* sib = tab.w[0];
#pragma unroll
      for (uint32_t i = 1; i < kWorldSize; ++i) {
        sib = i == sibling ? tab.w[i] : sib;
      }
      if (live) {
#pragma unroll
        for (uint32_t k = 0; k < kCross; ++k) {
          ptx::st_relaxed_16B(got_x[k], pack_ptr(sib, round, cross[k]), 0);
          if (escape_x[k]) {
            __hip_atomic_store(
                escape_ptr(sib, round, cross[k]), escape_x[k], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          }
        }
      }
      finish(cross, got_x, escape_x);
    }
    if (!kSplit || role == 2) {
      // then the sibling's own pack and the other half's, forwarded by the sibling
      constexpr uint32_t kPair = kWorldSize / 2;
      uint32_t pair[kPair];
#pragma unroll
      for (uint32_t k = 0; k < kPair; ++k) {
        pair[k] = wrap(sibling + 2 * k);
      }
      pack_t got_p[kPair];
      uint32_t escape_p[kPair] = {};
      poll(pair, got_p, escape_p);
      finish(pair, got_p, escape_p);
    }
  }

  // every lane of a running wave of the last role re-arms its previous buffer,
  // whatever the size of this call
  if (last_role) {
    pack_t empty;
    empty[0] = empty[1] = empty[2] = empty[3] = kGatherEmpty;
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      if (i != rank) ptx::st_relaxed_16B(empty, pack_ptr(tab.own, rearm, i), 0);
    }
  }
  // a role moves its own round count; the last role also those of the roles this
  // form lacks (the combined kernel: every role's), so every form reads the same
  if (threadIdx.x % kInboxWave == 0) {
    const uint32_t next = (round + 1) % kInboxBuffers;
    const uint32_t top = last_role ? kGatherMaxRoles - 1 : role;
    for (uint32_t r = role; r <= top; ++r) {
      rounds[r * role_rounds + wave] = next;
    }
  }
}

#undef SGL_INBOX_PARAMS

}  // namespace sglang
