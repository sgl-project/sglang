#pragma once

#include <cstdint>

namespace sglang {

namespace canary {

constexpr uint64_t kCanaryChainAnchor = 0xC0FFEE1234567890ULL;
constexpr uint64_t kU64Mask = 0xFFFFFFFFFFFFFFFFULL;

// Mirrors SGLang's TokenToKVPoolAllocator contract: token-to-KV slot 0 is reserved for padded-token dummy
// writes. No id resolves to it; as a predecessor row it marks a chain link left unchecked.
constexpr int64_t kTokenToKvSlotPadding = 0;
constexpr int64_t kReqPoolIdxPadding = 0;

// A required row the plan could not resolve to a label row: an id outside its band's table, a table
// entry <= 0, or a row outside the band. Kernels report it and never dereference it.
constexpr int64_t kUnboundRow = -2;

// A token that is not known: a plan's expected token past the request's known
// tokens, or a label's for a row a draft wrote from its own guess. The token
// check skips a row whose expected token is unknown, and one whose stored token
// is only in a launch whose rows can hold guesses.
constexpr int64_t kUnknownToken = -1;

constexpr int kCanaryFieldsPerSlot = 4;
constexpr int kCanaryFieldToken = 0;
constexpr int kCanaryFieldPosition = 1;
constexpr int kCanaryFieldPrevHash = 2;
constexpr int kCanaryFieldRealKvHash = 3;

constexpr uint64_t kCanaryInfoSamplingDigestSalt = 1ULL;

constexpr int kViolationFields = 8;
constexpr int kViolationFieldKernelKind = 0;
constexpr int kViolationFieldSlotIdx = 1;
constexpr int kViolationFieldPosition = 2;
constexpr int kViolationFieldStoredToken = 3;
constexpr int kViolationFieldExpectedToken = 4;
constexpr int kViolationFieldStoredChainHash = 5;
constexpr int kViolationFieldExpectedAux = 6;
constexpr int kViolationFieldFailReasonBits = 7;

enum class FailReason : int64_t {
  kVerifyChainHashMismatch = 1LL << 0,
  kVerifyPositionMismatch = 1LL << 1,
  kVerifyRealKvHashMismatch = 1LL << 2,
  kWriteTokenMismatch = 1LL << 3,
  kWritePositionMismatch = 1LL << 4,
  kVerifyTokenMismatch = 1LL << 5,
  kVerifyRowUnbound = 1LL << 6,
  kWriteRowUnbound = 1LL << 7,
};

constexpr FailReason operator|(FailReason a, FailReason b) {
  return static_cast<FailReason>(static_cast<int64_t>(a) | static_cast<int64_t>(b));
}

constexpr FailReason& operator|=(FailReason& a, FailReason b) {
  a = a | b;
  return a;
}

enum class RealKvHashMode : int32_t {
  kNone = 0,
  kPartial = 1,
  kAll = 2,
};

constexpr int kMaxRealKvSources = 4;

constexpr int kRealKvSourceFieldsPerEntry = 5;
constexpr int kRealKvSourceFieldPageSize = 0;
constexpr int kRealKvSourceFieldNumBytesPerToken = 1;
constexpr int kRealKvSourceFieldReadBytes = 2;
constexpr int kRealKvSourceFieldNumSegments = 3;
constexpr int kRealKvSourceFieldSegmentStrideBytes = 4;

}  // namespace canary

}  // namespace sglang
