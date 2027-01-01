// GPU-submitted batched O_DIRECT file I/O between SSD files and pinned host memory.
//
// A one-CTA kernel copies requests into a ring in host-mapped memory and rings a
// doorbell; a CPU poller hands them to a pool of threads that serve them with
// pread/pwrite, and the kernel waits until all of them are counted done. The call
// is one fixed-argument kernel launch, so it can be captured in a CUDA graph.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ffi/string.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace sglang {
namespace {

// Three int64 words; the layout is shared with IO_REQ_WORDS and the request
// writers in sglang/kernels/ops/kvcache/hisparse_ssd.py and srt/mem_cache/hisparse_ssd.py.
struct IoReq {
  uint64_t file_off;
  uint64_t host_addr;
  uint32_t len;
  uint16_t op;
  uint16_t file_idx;
};
static_assert(sizeof(IoReq) == 24);

constexpr uint16_t kWrite = 1;
constexpr uint32_t kRingCapacity = 16384;
constexpr uint32_t kCopyThreads = 256;
// Arbitrary; far longer than any healthy drive takes to finish one request.
constexpr unsigned long long kStallNs = 10ull * 1000 * 1000 * 1000;
// Arbitrary; long enough to stay awake across the layers of one decode step.
constexpr auto kPollSpin = std::chrono::milliseconds(2);
constexpr auto kPollSleep = std::chrono::microseconds(20);

// Sticky; mirrored by SSD_IO_ERRORS in sglang/kernels/ops/kvcache/hisparse_ssd.py.
enum ErrorCode : uint32_t {
  kOk = 0,
  kIoFailed = 1,
  kBadAddress = 2,
  kBadFile = 3,
  kStalled = 4,
};

// Host-mapped pinned memory, shared by the kernel and the CPU threads.
struct alignas(64) Shared {
  volatile uint64_t doorbell;  // GPU -> CPU: requests published so far
  uint64_t pad0[7];
  volatile uint64_t completed;  // CPU -> GPU: requests served so far
  volatile uint32_t error;
  uint32_t pad1[13];
  IoReq ring[kRingCapacity];
};

__device__ __forceinline__ unsigned long long global_timer_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// False on an error, or when no request completes for kStallNs.
__device__ bool wait_completed(Shared* s, uint64_t target) {
  uint64_t seen = s->completed;
  unsigned long long since = global_timer_ns();
  while (seen < target) {
    if (s->error != kOk) return false;
    __nanosleep(256);
    const uint64_t now = s->completed;
    if (now != seen) {
      seen = now;
      since = global_timer_ns();
    } else if (global_timer_ns() - since > kStallNs) {
      s->error = kStalled;
      return false;
    }
  }
  return true;
}

__global__ void
ssd_io_kernel(const IoReq* __restrict__ reqs, const int32_t* __restrict__ count, uint32_t max_count, Shared* s) {
  __shared__ uint64_t s_base;
  __shared__ uint32_t s_n;
  __shared__ bool s_ok;
  if (threadIdx.x == 0) {
    s_base = s->doorbell;
    s_n = min(static_cast<uint32_t>(max(*count, 0)), max_count);
    // The previous batch must be done before its ring entries are reused.
    s_ok = wait_completed(s, s_base);
  }
  __syncthreads();
  const uint32_t n = s_n;
  // A batch larger than the ring goes through it in chunks.
  for (uint32_t start = 0; start < n && s_ok; start += kRingCapacity) {
    const uint64_t base = s_base;
    const uint32_t m = min(n - start, kRingCapacity);
    for (uint32_t i = threadIdx.x; i < m; i += blockDim.x) {
      s->ring[(base + i) % kRingCapacity] = reqs[start + i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      // The ring, and payload this stream wrote to host memory, before the doorbell.
      __threadfence_system();
      s->doorbell = base + m;
      s_ok = wait_completed(s, base + m);
      // The completion count before this stream's later reads of the payload.
      __threadfence_system();
      s_base = base + m;
    }
    __syncthreads();
  }
}

struct Region {
  uint64_t base;
  uint64_t bytes;
};

}  // namespace

class SSDIoEngineObj : public tvm::ffi::Object {
 public:
  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("sgl.SSDIoEngine", SSDIoEngineObj, tvm::ffi::Object);
  static constexpr bool _type_mutable = true;

  /// \brief Open `paths` (O_DIRECT) and start `num_threads` I/O threads.
  /// \param region_addrs, region_bytes Pinned host ranges requests may address.
  SSDIoEngineObj(
      tvm::ffi::Array<tvm::ffi::String> paths,
      bool writable,
      int64_t num_threads,
      tvm::ffi::Array<int64_t> region_addrs,
      tvm::ffi::Array<int64_t> region_bytes) {
    using namespace host;
    RuntimeCheck(num_threads > 0, "num_threads must be positive, got ", num_threads);
    RuntimeCheck(region_addrs.size() == region_bytes.size(), "one size per region");
    for (size_t i = 0; i < region_addrs.size(); ++i) {
      regions_.push_back({static_cast<uint64_t>(region_addrs[i]), static_cast<uint64_t>(region_bytes[i])});
    }
    for (const auto& path : paths) {
      const int fd = open(path.c_str(), (writable ? O_RDWR : O_RDONLY) | O_DIRECT);
      if (fd < 0) {
        const std::string reason = std::strerror(errno);
        close_files();
        Panic("cannot open ", std::string(path), " with O_DIRECT: ", reason);
      }
      fds_.push_back(fd);
    }
    void* shared = nullptr;
    RuntimeDeviceCheck(cudaHostAlloc(&shared, sizeof(Shared), cudaHostAllocMapped | cudaHostAllocPortable));
    shared_ = static_cast<Shared*>(shared);
    std::memset(shared, 0, sizeof(Shared));
    RuntimeDeviceCheck(cudaHostGetDevicePointer(reinterpret_cast<void**>(&shared_dev_), shared, 0));
    poller_ = std::thread([this] { poll_loop(); });
    for (int64_t i = 0; i < num_threads; ++i) {
      workers_.emplace_back([this] { work_loop(); });
    }
  }

  ~SSDIoEngineObj() {
    running_.store(false, std::memory_order_release);
    poller_.join();
    for (auto& worker : workers_)
      worker.join();
    close_files();
    cudaFreeHost(shared_);
  }

  /// \brief Serve reqs[:count] and make the current stream wait until they are done.
  /// \param reqs CUDA int64 [N, 3] IoReq rows.
  /// \param count CUDA int32 [1], read on the device.
  void run(tvm::ffi::TensorView reqs, tvm::ffi::TensorView count) {
    using namespace host;
    auto N = SymbolicSize{"num_reqs"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({N, 3}).with_dtype<int64_t>().with_device(device).verify(reqs);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(count);
    LaunchKernel(1, kCopyThreads, device.unwrap())(
        ssd_io_kernel,
        static_cast<const IoReq*>(reqs.data_ptr()),
        static_cast<const int32_t*>(count.data_ptr()),
        static_cast<uint32_t>(N.unwrap()),
        shared_dev_);
  }

  /// \brief The sticky error code; nonzero once any request failed.
  int64_t error() const {
    return shared_->error;
  }

 private:
  void close_files() {
    for (int fd : fds_)
      close(fd);
    fds_.clear();
  }

  // Turns doorbell rings into work for the I/O threads.
  void poll_loop() {
    using Clock = std::chrono::steady_clock;
    uint64_t seen = 0;
    auto last_ring = Clock::now();
    while (true) {
      const bool stopping = !running_.load(std::memory_order_acquire);
      const uint64_t bell = __atomic_load_n(const_cast<uint64_t*>(&shared_->doorbell), __ATOMIC_ACQUIRE);
      if (bell != seen || stopping) {
        {
          std::lock_guard<std::mutex> lock(mu_);
          published_ = bell;
          stopping_ = stopping;
        }
        cv_.notify_all();
        if (stopping) return;
        seen = bell;
        last_ring = Clock::now();
      } else if (Clock::now() - last_ring > kPollSpin) {
        std::this_thread::sleep_for(kPollSleep);
      } else {
        std::this_thread::yield();
      }
    }
  }

  void work_loop() {
    while (true) {
      uint64_t seq;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] { return next_ < published_ || stopping_; });
        if (next_ >= published_) return;
        seq = next_++;
      }
      const uint32_t err = serve(shared_->ring[seq % kRingCapacity]);
      if (err != kOk) shared_->error = err;
      __atomic_fetch_add(const_cast<uint64_t*>(&shared_->completed), 1, __ATOMIC_RELEASE);
    }
  }

  uint32_t serve(const IoReq& req) const {
    if (req.file_idx >= fds_.size()) return kBadFile;
    bool inside = false;
    for (const auto& r : regions_) {
      inside |= req.host_addr >= r.base && req.host_addr + req.len <= r.base + r.bytes;
    }
    if (!inside) return kBadAddress;
    void* buf = reinterpret_cast<void*>(req.host_addr);
    const int fd = fds_[req.file_idx];
    const off_t off = static_cast<off_t>(req.file_off);
    ssize_t done;
    do {
      done = req.op == kWrite ? pwrite(fd, buf, req.len, off) : pread(fd, buf, req.len, off);
    } while (done < 0 && errno == EINTR);
    return done == static_cast<ssize_t>(req.len) ? kOk : kIoFailed;
  }

  std::vector<Region> regions_;
  std::vector<int> fds_;
  Shared* shared_ = nullptr;
  Shared* shared_dev_ = nullptr;

  std::mutex mu_;
  std::condition_variable cv_;
  uint64_t published_ = 0;  // guarded by mu_
  uint64_t next_ = 0;       // guarded by mu_
  bool stopping_ = false;   // guarded by mu_

  std::atomic<bool> running_{true};
  std::thread poller_;
  std::vector<std::thread> workers_;
};

void register_ssd_io_engine() {
  namespace refl = tvm::ffi::reflection;
  refl::ObjectDef<SSDIoEngineObj>()
      .def(
          refl::init<
              tvm::ffi::Array<tvm::ffi::String>,
              bool,
              int64_t,
              tvm::ffi::Array<int64_t>,
              tvm::ffi::Array<int64_t>>(),
          "__init__")
      .def("run", &SSDIoEngineObj::run)
      .def("error", &SSDIoEngineObj::error);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(register_once, register_ssd_io_engine);

}  // namespace sglang
