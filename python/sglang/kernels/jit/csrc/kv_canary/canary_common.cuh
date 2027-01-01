#pragma once

#include <sgl_kernel/utils.cuh>  // For SGL_DEVICE

#include "consts.cuh"
#include <climits>
#include <cstdint>

namespace sglang {

namespace canary {

// Device-side handle for one real-KV source; RealKvSource in kv_canary/verify.py states the layout.
struct RealKvSourceHandle {
  const uint8_t* tensor;      // raw uint8 byte pointer to the source tensor
  int64_t page_stride_bytes;  // tensor.stride(0) in bytes: one row per page
  // The five source parameters arrive as int32. Widen before multiplying offsets.
  int32_t segment_stride_bytes;  // between a slot's segments within its row
  int32_t page_size;
  int32_t token_stride_bytes;  // between consecutive slots of one segment
  int32_t read_bytes_per_segment;
  int32_t num_segments;
};

SGL_DEVICE_HOST uint64_t splitmix64(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

SGL_DEVICE_HOST uint64_t splitmix64_mix3(uint64_t a, uint64_t b, uint64_t c) {
  uint64_t h = splitmix64(a);
  h = splitmix64(h ^ b);
  h = splitmix64(h ^ c);
  return h;
}

// Folds slot_idx's bytes in one source, 16 aligned bytes at a time as two little-endian words:
// read_bytes_per_segment of each of its segments in order, or the first 16 bytes of its first segment in partial
// mode. Matches _compute_real_kv_hash_scalar in kv_canary/verify_ref.py.
SGL_DEVICE uint64_t real_kv_fold_one_source(const RealKvSourceHandle& src, int64_t slot_idx, RealKvHashMode mode) {
  const bool partial = mode == RealKvHashMode::kPartial;
  const int32_t num_segments = partial ? 1 : src.num_segments;
  const int64_t read_bytes = partial ? static_cast<int64_t>(16) : src.read_bytes_per_segment;
  const uint8_t* slot_bytes = src.tensor + (slot_idx / src.page_size) * src.page_stride_bytes +
                              (slot_idx % src.page_size) * static_cast<int64_t>(src.token_stride_bytes);
  uint64_t acc = 0ULL;
  for (int32_t segment = 0; segment < num_segments; ++segment) {
    const uint8_t* segment_bytes = slot_bytes + static_cast<int64_t>(segment) * src.segment_stride_bytes;
    for (int64_t byte_offset = 0; byte_offset < read_bytes; byte_offset += 16) {
      const uint4 vec = *reinterpret_cast<const uint4*>(segment_bytes + byte_offset);
      acc = splitmix64(acc ^ (static_cast<uint64_t>(vec.x) | (static_cast<uint64_t>(vec.y) << 32)));
      acc = splitmix64(acc ^ (static_cast<uint64_t>(vec.z) | (static_cast<uint64_t>(vec.w) << 32)));
    }
  }
  return acc;
}

// Fold all configured real-KV sources for a given slot. Iterates sequentially and combines each source's
// contribution via acc = splitmix64(acc XOR source_hash); matches _compute_real_kv_hash_scalar in
// kv_canary/verify_ref.py. In OFF mode the function returns 0 unconditionally (the running real_kv_hash
// field is always 0).
SGL_DEVICE uint64_t
real_kv_fold_sources(const RealKvSourceHandle* sources, int num_sources, int64_t slot_idx, RealKvHashMode mode) {
  if (mode == RealKvHashMode::kNone || num_sources <= 0) {
    return 0ULL;
  }
  uint64_t acc = 0ULL;
  for (int s = 0; s < num_sources; ++s) {
    const uint64_t source_hash = real_kv_fold_one_source(sources[s], slot_idx, mode);
    acc = splitmix64(acc ^ source_hash);
  }
  return acc;
}

struct ViolationSink {
  int64_t* __restrict__ ring;
  int32_t* __restrict__ write_index;
  int32_t ring_capacity;
  int32_t kernel_kind;
};

struct ViolationRow {
  int64_t slot_idx;
  int64_t position;
  int64_t stored_token;
  int64_t expected_token;
  int64_t stored_chain_hash;
  int64_t expected_aux;
  int64_t fail_reason_bits;
};

SGL_DEVICE void record_violation(const ViolationSink& sink, const ViolationRow& row) {
  // Saturating 32-bit atomicCAS loop: never wrap past INT32_MAX and never form
  // a negative ring index. Preserves the int32* ABI and single-copy delayed
  // status layout.
  int32_t old = atomicCAS(sink.write_index, INT32_MAX, INT32_MAX);
  while (true) {
    if (old < 0 || old == INT32_MAX) {
      return;
    }
    const int32_t assumed = old;
    old = atomicCAS(sink.write_index, assumed, assumed + 1);
    if (old == assumed) {
      break;
    }
  }
  const int32_t seq = old;
  if (seq < sink.ring_capacity) {
    int64_t* dst = sink.ring + static_cast<int64_t>(seq) * kViolationFields;
    dst[kViolationFieldKernelKind] = static_cast<int64_t>(sink.kernel_kind);
    dst[kViolationFieldSlotIdx] = row.slot_idx;
    dst[kViolationFieldPosition] = row.position;
    dst[kViolationFieldStoredToken] = row.stored_token;
    dst[kViolationFieldExpectedToken] = row.expected_token;
    dst[kViolationFieldStoredChainHash] = row.stored_chain_hash;
    dst[kViolationFieldExpectedAux] = row.expected_aux;
    dst[kViolationFieldFailReasonBits] = row.fail_reason_bits;
    __threadfence_system();
  }
}

// Each label has the same fields. In token-major storage the stride includes
// the rest of the token entry. Packed pages use a single stride across slots.
struct LabelRows {
  uint8_t* base;
  int64_t page_size;
  int64_t page_stride_bytes;
  int64_t token_stride_bytes;
  bool paged;
};

SGL_DEVICE int64_t* label_row(const LabelRows& rows, int64_t slot_idx) {
  const int64_t offset = rows.paged ? (slot_idx / rows.page_size) * rows.page_stride_bytes +
                                          (slot_idx % rows.page_size) * rows.token_stride_bytes
                                    : slot_idx * rows.token_stride_bytes;
  return reinterpret_cast<int64_t*>(rows.base + offset);
}

SGL_DEVICE int64_t canary_load_field(const LabelRows& rows, int64_t slot_idx, int field) {
  return label_row(rows, slot_idx)[field];
}

SGL_DEVICE void canary_store_field(const LabelRows& rows, int64_t slot_idx, int field, int64_t value) {
  label_row(rows, slot_idx)[field] = value;
}

SGL_DEVICE uint64_t compute_slot_hash(const LabelRows& rows, int64_t source_slot_idx) {
  if (source_slot_idx < 0) {
    return splitmix64(kCanaryChainAnchor);
  }
  const int64_t* row = label_row(rows, source_slot_idx);
  const int64_t token = row[kCanaryFieldToken];
  const int64_t position = row[kCanaryFieldPosition];
  const int64_t prev_hash = row[kCanaryFieldPrevHash];
  return splitmix64_mix3(
      static_cast<uint64_t>(prev_hash), static_cast<uint64_t>(token), static_cast<uint64_t>(position));
}

}  // namespace canary

}  // namespace sglang
