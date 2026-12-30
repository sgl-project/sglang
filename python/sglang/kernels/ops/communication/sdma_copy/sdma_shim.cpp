// SPDX-License-Identifier: Apache-2.0
// Device-to-device copies on the SDMA engines of an AMD GPU, ordered against a
// HIP stream. Adapted from Pika-Labs/Pika-H3-Flex@contrib/amd-mi350x
// (src/pika_h3/csrc/sdma_shim.cpp).
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#define SD_MAX_WAITS 16
struct WaitArgs {
  uint64_t addr[SD_MAX_WAITS];
  int64_t val[SD_MAX_WAITS];
  int32_t eq[SD_MAX_WAITS];
  uint64_t fault_addr;
  uint64_t timeout_ticks;
  int32_t n;
};

// One thread waits for every condition in two ordered phases:
//   Phase 1 (eq == 1): local completion signals (*addr == val, negative values
//                      indicate an HSA async copy error -> *fault = 2). Always
//                      runs first so sender buffers are never released early
//                      even when a peer wait has already faulted.
//   Phase 2 (eq == 0): peer arrival flags (*addr >= val). Fast-exits when
//                      *fault is already set; otherwise bounds spin time with
//                      one shared per-kernel wall_clock64() deadline sampled
//                      every 256 spins (clock starts at the first checkpoint)
//                      and stores *fault = 1 on expiry instead of wedging.
__global__ void sd_wait_values(WaitArgs a) {
  if (threadIdx.x != 0)
    return;
  int32_t *fault = (int32_t *)a.fault_addr;
  uint64_t t0 = 0;

  // Phase 1: local completion signals (eq == 1).
  for (int i = 0; i < a.n; ++i) {
    if (!a.eq[i])
      continue;
    int64_t *p = (int64_t *)a.addr[i];
    uint32_t spins = 0;
    while (true) {
      int64_t cur =
          __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
      if (cur == a.val[i])
        break;
      if (cur < a.val[i]) {
        if (fault)
          __hip_atomic_store(fault, 2, __ATOMIC_RELEASE,
                             __HIP_MEMORY_SCOPE_SYSTEM);
        break;
      }
      if (a.timeout_ticks > 0 && (++spins & 0xFFu) == 0) {
        uint64_t now = wall_clock64();
        if (t0 == 0) {
          t0 = now;
        } else if (now - t0 >= a.timeout_ticks) {
          if (fault)
            __hip_atomic_store(fault, 2, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_SYSTEM);
          return;
        }
      }
      __builtin_amdgcn_s_sleep(2);
    }
  }

  // Once faulted (local copy error or earlier peer timeout), skip peer waits
  // without stalling the stream for another full timeout window.
  if (fault && __hip_atomic_load(fault, __ATOMIC_ACQUIRE,
                                 __HIP_MEMORY_SCOPE_SYSTEM) != 0)
    return;

  // Phase 2: peer arrival flags (eq == 0).
  for (int i = 0; i < a.n; ++i) {
    if (a.eq[i])
      continue;
    int64_t *p = (int64_t *)a.addr[i];
    uint32_t spins = 0;
    while (true) {
      int64_t cur =
          __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
      if (cur >= a.val[i])
        break;
      if (a.timeout_ticks > 0 && (++spins & 0xFFu) == 0) {
        uint64_t now = wall_clock64();
        if (t0 == 0) {
          t0 = now;
        } else if (now - t0 >= a.timeout_ticks) {
          if (fault)
            __hip_atomic_store(fault, 1, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_SYSTEM);
          return;
        }
      }
      __builtin_amdgcn_s_sleep(2);
    }
  }
}

static int hsa_ok(hsa_status_t s, const char *what) {
  if (s == HSA_STATUS_SUCCESS)
    return 0;
  const char *msg = "";
  hsa_status_string(s, &msg);
  fprintf(stderr, "[sdma] %s: %s\n", what, msg);
  return -1;
}

static int hip_ok(hipError_t e, const char *what) {
  if (e == hipSuccess)
    return 0;
  fprintf(stderr, "[sdma] %s: %s\n", what, hipGetErrorString(e));
  // the caller falls back; do not leave the error for the next launch check to
  // find
  (void)hipGetLastError();
  return -1;
}

extern "C" {

int sd_init() { return hsa_ok(hsa_init(), "hsa_init"); }

int sd_max_waits() { return SD_MAX_WAITS; }

// The HSA agent (device) that owns `p`; 0 on failure.
uint64_t sd_agent(void *p) {
  hsa_amd_pointer_info_t info;
  memset(&info, 0, sizeof(info));
  info.size = sizeof(info);
  if (hsa_ok(hsa_amd_pointer_info(p, &info, nullptr, nullptr, nullptr),
             "pointer_info"))
    return 0;
  return info.agentOwner.handle;
}

// Bit mask of the engine the driver prefers for copies src -> dst (0: none).
uint32_t sd_preferred(uint64_t dst, uint64_t src) {
  uint32_t mask = 0;
  if (hsa_amd_memory_get_preferred_copy_engine(
          hsa_agent_t{dst}, hsa_agent_t{src}, &mask) != HSA_STATUS_SUCCESS)
    return 0;
  return mask;
}

// Bit mask of all hardware SDMA engines available for copies src -> dst
// (0: none). SR-IOV VFs (e.g. MI355X/MI350X VF) report 0 from
// preferred_copy_engine while copy_engine_status exposes the usable hardware
// SDMA engines (e.g. 0xfffc, 14 engines on bits 2..15).
uint32_t sd_copy_engine_status(uint64_t dst, uint64_t src) {
  uint32_t mask = 0;
  if (hsa_amd_memory_copy_engine_status(hsa_agent_t{dst}, hsa_agent_t{src},
                                        &mask) != HSA_STATUS_SUCCESS)
    return 0;
  return mask;
}

uint64_t sd_signal() {
  hsa_signal_t s;
  if (hsa_ok(hsa_signal_create(0, 0, nullptr, &s), "signal_create"))
    return 0;
  return s.handle;
}

int sd_signal_destroy(uint64_t s) {
  if (!s)
    return 0;
  return hsa_ok(hsa_signal_destroy(hsa_signal_t{s}), "signal_destroy");
}

void sd_signal_set(uint64_t s, int64_t v) {
  hsa_signal_store_screlease(hsa_signal_t{s}, v);
}

void sd_signal_add(uint64_t s, int64_t delta) {
  hsa_signal_add_screlease(hsa_signal_t{s}, delta);
}

// Address of the signal's value (amd_signal_t: int64 kind; int64 value; ...).
void *sd_signal_addr(uint64_t s) { return (void *)(s + 8); }

int sd_wall_clock_khz(int dev) {
  int khz = 0;
  if (hip_ok(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev),
             "wall_clock_rate"))
    return 0;
  return khz;
}

static uint64_t sd_ms_to_hsa_ticks(uint64_t ms, uint64_t freq) {
  if (freq == 0) {
    return ms > (UINT64_MAX / 1000000ULL) ? UINT64_MAX : ms * 1000000ULL;
  }
  uint64_t sec = ms / 1000ULL;
  uint64_t rem_ms = ms % 1000ULL;
  if (sec > UINT64_MAX / freq)
    return UINT64_MAX;
  uint64_t whole = sec * freq;
  uint64_t frac =
      (rem_ms * (freq / 1000ULL)) + ((rem_ms * (freq % 1000ULL)) / 1000ULL);
  if (UINT64_MAX - whole < frac)
    return UINT64_MAX;
  uint64_t ticks = whole + frac;
  return ticks == 0 ? 1 : ticks;
}

// Host wait until the signal's value drops below 1, bounded by timeout_ms
// (0 means wait indefinitely). Retries positive spurious wakeups against a
// monotonic deadline. Returns 0 on completion (val == 0), -1 on timeout
// (val > 0), and -2 on HSA asynchronous copy error (val < 0).
int sd_wait_timeout(uint64_t s, uint64_t timeout_ms) {
  uint64_t freq = 0;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq) !=
      HSA_STATUS_SUCCESS) {
    freq = 0;
  }
  using Clock = std::chrono::steady_clock;
  const bool bounded = timeout_ms > 0;
  const auto deadline =
      bounded ? (Clock::now() + std::chrono::milliseconds(timeout_ms))
              : Clock::time_point{};
  while (true) {
    uint64_t wait_ticks = UINT64_MAX;
    if (bounded) {
      auto now = Clock::now();
      if (now >= deadline) {
        int64_t cur = hsa_signal_load_scacquire(hsa_signal_t{s});
        if (cur == 0)
          return 0;
        return cur < 0 ? -2 : -1;
      }
      auto rem_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
              .count();
      wait_ticks =
          sd_ms_to_hsa_ticks(rem_ms > 0 ? (uint64_t)rem_ms : 1ULL, freq);
    }
    int64_t val =
        hsa_signal_wait_scacquire(hsa_signal_t{s}, HSA_SIGNAL_CONDITION_LT, 1,
                                  wait_ticks, HSA_WAIT_STATE_ACTIVE);
    if (val == 0)
      return 0;
    if (val < 0)
      return -2;
    if (bounded && Clock::now() >= deadline)
      return -1;
  }
}

// Host wait until the signal's value drops below 1.
int64_t sd_wait(uint64_t s) {
  return hsa_signal_wait_scacquire(hsa_signal_t{s}, HSA_SIGNAL_CONDITION_LT, 1,
                                   UINT64_MAX, HSA_WAIT_STATE_ACTIVE);
}

// Copy n bytes on `engine` once every signal in deps is 0; decrements `done`
// when finished.
int sd_copy(void *dst, uint64_t dst_agent, const void *src, uint64_t src_agent,
            size_t n, uint64_t done, uint32_t engine, int ndep,
            const uint64_t *deps) {
  return hsa_ok(hsa_amd_memory_async_copy_on_engine(
                    dst, hsa_agent_t{dst_agent}, src, hsa_agent_t{src_agent}, n,
                    ndep, (const hsa_signal_t *)deps, hsa_signal_t{done},
                    (hsa_amd_sdma_engine_id_t)engine, true),
                "copy_on_engine");
}

int sd_handle_size() { return (int)sizeof(hipIpcMemHandle_t); }

// A device allocation outside any pool: its IPC handle names exactly this
// buffer.
void *sd_malloc(size_t n) {
  void *p = nullptr;
  if (hip_ok(hipMalloc(&p, n), "malloc"))
    return nullptr;
  return p;
}

int sd_free(void *p) {
  if (!p)
    return 0;
  return hip_ok(hipFree(p), "free");
}

int sd_ipc_get(void *p, void *handle) {
  return hip_ok(hipIpcGetMemHandle((hipIpcMemHandle_t *)handle, p), "ipc_get");
}

void *sd_ipc_open(const void *handle) {
  void *p = nullptr;
  hipIpcMemHandle_t h;
  memcpy(&h, handle, sizeof(h));
  if (hip_ok(hipIpcOpenMemHandle(&p, h, hipIpcMemLazyEnablePeerAccess),
             "ipc_open"))
    return nullptr;
  return p;
}

int sd_ipc_close(void *p) {
  return hip_ok(hipIpcCloseMemHandle(p), "ipc_close");
}

// Start of the allocation that holds `p` (an IPC handle names the whole
// allocation); 0 on failure.
uint64_t sd_alloc_base(void *p) {
  void *base = nullptr;
  size_t size = 0;
  if (hip_ok(hipMemGetAddressRange(&base, &size, p), "address_range"))
    return 0;
  return (uint64_t)base;
}

// Write `v` to *addr when `stream` reaches this point.
int sd_stream_write(void *stream, void *addr, int64_t v) {
  return hip_ok(
      hipStreamWriteValue64((hipStream_t)stream, addr, (uint64_t)v, 0),
      "write_value");
}

// Block `stream` until all n conditions hold (see sd_wait_values).
int sd_stream_wait(void *stream, int n, const uint64_t *addr,
                   const int64_t *val, const int32_t *eq, uint64_t fault_addr,
                   uint64_t timeout_ticks) {
  if (n > SD_MAX_WAITS)
    return -1;
  WaitArgs a;
  memset(&a, 0, sizeof(a));
  a.n = n;
  a.fault_addr = fault_addr;
  a.timeout_ticks = timeout_ticks;
  for (int i = 0; i < n; ++i) {
    a.addr[i] = addr[i];
    a.val[i] = val[i];
    a.eq[i] = eq[i];
  }
  hipLaunchKernelGGL(sd_wait_values, dim3(1), dim3(64), 0, (hipStream_t)stream,
                     a);
  return hip_ok(hipGetLastError(), "wait_kernel");
}

} // extern "C"
