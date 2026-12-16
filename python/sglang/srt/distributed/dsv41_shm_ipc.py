"""Lock-free single-node POSIX shared-memory CPU collectives for DeepSeek-V4.1.

Replaces latency-sensitive small CPU Gloo collectives (`MLPSyncBatchInfo`
`exchange_sync_rows` and PD disaggregation `all_reduce_flags` /
`poll_and_all_reduce_attn_cp_tp_group`) with a zero-dependency C++17 `/dev/shm`
lock-free ring channel.

Design invariants:
- Single-node verification at group bind time: gathers `(hostname, boot_id, shm_dev)`
  once via `dist.all_gather_object(..., group=group)`. Multi-node groups cache
  `None` and fall back transparently to Gloo.
- Zero-leak `/dev/shm` lifecycle: group rank 0 creates a unique POSIX shared
  memory segment (`O_CREAT | O_EXCL | O_RDWR`, `0600`), `ftruncate`s + `mmap`s,
  broadcasts the segment name once, peers `shm_open` + `mmap`, `dist.barrier`
  synchronizes attach completion, and rank 0 immediately `shm_unlink`s so
  `SIGKILL` / pod teardown leaves zero `/dev/shm` files behind.
- Lock-free 4-slot monotonic-epoch ring (`slot = epoch & 3`): each rank owns a
  dedicated 256-byte (`4 x 64B` cacheline) slot per ring entry (`seq`, `count`,
  `int64_t data[24]`). Because no rank can complete `epoch + 1` until every peer
  publishes `epoch + 1` (after finishing all reads of `epoch`), no rank can ever
  lead any peer by more than 1 epoch; thus a 4-slot ring is 100% race-free with
  zero extra ack barrier.
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import logging
import os
import platform
import socket
import stat
import subprocess
import sys
import sysconfig
import uuid
import weakref
from contextlib import suppress
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on

logger = logging.getLogger(__name__)

SHM_MAX_RANKS = 16
SHM_RING_SLOTS = 4
SHM_SLOT_INT64_CAP = 24

SHM_OP_SUM = 0
SHM_OP_MIN = 1
SHM_OP_MAX = 2

_DEFAULT_TIMEOUT_SEC = 300.0


def shm_collectives_enabled() -> bool:
    """Whether `SGLANG_OPT_DSV41_SHM_COLLECTIVES` is active."""
    raw = os.environ.get("SGLANG_OPT_DSV41_SHM_COLLECTIVES")
    if raw is None or raw.strip() == "":
        return dsv41_sm90_on("runtime")
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _resolve_timeout_sec() -> float:
    raw = os.environ.get("SGLANG_DSV41_SHM_IPC_TIMEOUT_SEC")
    if raw is None or raw.strip() == "":
        return _DEFAULT_TIMEOUT_SEC
    return float(raw)


_CPP_SOURCE = r"""
#include <pybind11/pybind11.h>

#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace py = pybind11;

namespace {

constexpr int kMaxRanks = 16;
constexpr size_t kRingSlots = 4;
constexpr uint64_t kRingMask = kRingSlots - 1;
constexpr size_t kMaxElems = 24;
constexpr int kSpinItersBeforeSleep = 2000;
constexpr int kSleepCheckInterval = 20000;

constexpr int kOpSum = 0;
constexpr int kOpMin = 1;
constexpr int kOpMax = 2;

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
    asm volatile("yield" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

static inline uint64_t current_pid_ns_ino() {
#ifdef __linux__
    struct stat ns_st {};
    if (stat("/proc/self/ns/pid", &ns_st) == 0) {
        return static_cast<uint64_t>(ns_st.st_ino);
    }
    return 0;
#else
    return 1;
#endif
}

struct alignas(64) ShmHeader {
    std::atomic<int32_t> owner_pids[kMaxRanks];
    std::atomic<uint64_t> owner_pid_ns[kMaxRanks];
};

static_assert(sizeof(ShmHeader) == 192, "ShmHeader must be 192 bytes");
static_assert(
    std::atomic<int32_t>::is_always_lock_free,
    "Cross-process shared memory requires lock-free std::atomic<int32_t>");

struct alignas(64) RankSlot {
    std::atomic<uint64_t> seq;
    uint64_t count;
    int64_t data[kMaxElems];
    char pad[256 - sizeof(std::atomic<uint64_t>) - sizeof(uint64_t) - kMaxElems * sizeof(int64_t)];
};

static_assert(sizeof(RankSlot) == 256, "RankSlot must be 256 bytes");
static_assert(alignof(RankSlot) == 64, "RankSlot must be 64-byte cacheline aligned");
static_assert(
    std::atomic<uint64_t>::is_always_lock_free,
    "Cross-process shared memory requires lock-free std::atomic<uint64_t>");

struct alignas(64) ShmSegment {
    ShmHeader header;
    RankSlot ring[kRingSlots][kMaxRanks];
};

static_assert(
    sizeof(ShmSegment) == sizeof(ShmHeader) + kRingSlots * kMaxRanks * sizeof(RankSlot),
    "Unexpected ShmSegment padding");

class ShmInt64Channel {
public:
    ShmInt64Channel(
        const std::string& name,
        int rank,
        int world_size,
        bool is_creator,
        double timeout_sec)
        : name_(name),
          rank_(rank),
          world_size_(world_size),
          is_creator_(is_creator) {
        if (world_size < 2 || world_size > kMaxRanks) {
            throw std::runtime_error(
                "ShmInt64Channel: world_size must be in [2, " +
                std::to_string(kMaxRanks) + "], got " + std::to_string(world_size));
        }
        if (rank < 0 || rank >= world_size) {
            throw std::runtime_error("ShmInt64Channel: rank out of range");
        }
        if (name.empty() || name[0] != '/') {
            throw std::runtime_error("ShmInt64Channel: POSIX shm name must start with '/'");
        }
        if (!(timeout_sec > 0.0)) {
            throw std::runtime_error("ShmInt64Channel: timeout_sec must be > 0");
        }
        timeout_ns_ = static_cast<int64_t>(timeout_sec * 1e9);

        const int flags = is_creator ? (O_CREAT | O_EXCL | O_RDWR) : O_RDWR;
        const int fd = shm_open(name.c_str(), flags, 0600);
        if (fd < 0) {
            const int err = errno;
            throw std::runtime_error(
                "ShmInt64Channel: shm_open(" + name + ") failed: " + std::strerror(err));
        }
        struct CloseFd {
            int fd;
            ~CloseFd() { close(fd); }
        } close_fd{fd};

        constexpr size_t kSegBytes = sizeof(ShmSegment);
        if (is_creator && ftruncate(fd, static_cast<off_t>(kSegBytes)) != 0) {
            const int err = errno;
            shm_unlink(name.c_str());
            throw std::runtime_error(
                "ShmInt64Channel: ftruncate failed: " + std::string(std::strerror(err)));
        }

        struct stat st {};
        if (fstat(fd, &st) != 0) {
            const int err = errno;
            if (is_creator) {
                shm_unlink(name.c_str());
            }
            throw std::runtime_error(
                "ShmInt64Channel: fstat failed: " + std::string(std::strerror(err)));
        }
        if (static_cast<size_t>(st.st_size) < kSegBytes) {
            if (is_creator) {
                shm_unlink(name.c_str());
            }
            throw std::runtime_error(
                "ShmInt64Channel: segment too small (" + std::to_string(st.st_size) +
                " < " + std::to_string(kSegBytes) + ")");
        }

        void* ptr = mmap(nullptr, kSegBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (ptr == MAP_FAILED) {
            const int err = errno;
            if (is_creator) {
                shm_unlink(name.c_str());
            }
            throw std::runtime_error(
                "ShmInt64Channel: mmap failed: " + std::string(std::strerror(err)));
        }

        mmap_ptr_ = ptr;
        seg_ = reinterpret_cast<ShmSegment*>(ptr);
        if (is_creator) {
            std::memset(ptr, 0, kSegBytes);
        }
        self_pid_ns_ = current_pid_ns_ino();
        seg_->header.owner_pid_ns[rank_].store(
            self_pid_ns_, std::memory_order_release);
        seg_->header.owner_pids[rank_].store(
            static_cast<int32_t>(getpid()), std::memory_order_release);
        std::atomic_thread_fence(std::memory_order_release);
    }

    ~ShmInt64Channel() {
        close_channel();
    }

    ShmInt64Channel(const ShmInt64Channel&) = delete;
    ShmInt64Channel& operator=(const ShmInt64Channel&) = delete;

    void unlink_name() {
        if (is_creator_ && !unlinked_) {
            shm_unlink(name_.c_str());
            unlinked_ = true;
        }
    }

    void close_channel() {
        if (mmap_ptr_ != nullptr) {
            munmap(mmap_ptr_, sizeof(ShmSegment));
            mmap_ptr_ = nullptr;
            seg_ = nullptr;
        }
        unlink_name();
    }

    int rank() const { return rank_; }
    int world_size() const { return world_size_; }
    uint64_t epoch() const { return next_epoch_ - 1; }
    const std::string& name() const { return name_; }

    void all_gather_raw(const int64_t* src, int64_t* dst, size_t count_per_rank) {
        ensure_open();
        if (count_per_rank == 0) {
            return;
        }
        for (size_t offset = 0; offset < count_per_rank; offset += kMaxElems) {
            const size_t chunk = std::min(kMaxElems, count_per_rank - offset);
            const uint64_t ep = next_epoch_++;
            const size_t slot = static_cast<size_t>(ep & kRingMask);

            RankSlot& my_slot = seg_->ring[slot][rank_];
            my_slot.count = chunk;
            std::memcpy(my_slot.data, src + offset, chunk * sizeof(int64_t));
            my_slot.seq.store(ep, std::memory_order_release);

            wait_peers(ep, chunk);

            for (int p = 0; p < world_size_; ++p) {
                const int64_t* peer_data = seg_->ring[slot][p].data;
                std::memcpy(
                    dst + static_cast<size_t>(p) * count_per_rank + offset,
                    peer_data,
                    chunk * sizeof(int64_t));
            }
        }
    }

    void all_reduce_raw(int64_t* io, size_t count, int op_code) {
        ensure_open();
        if (op_code != kOpSum && op_code != kOpMin && op_code != kOpMax) {
            throw std::invalid_argument(
                "ShmInt64Channel::all_reduce_raw: unsupported op_code=" +
                std::to_string(op_code));
        }
        if (count == 0) {
            return;
        }
        for (size_t offset = 0; offset < count; offset += kMaxElems) {
            const size_t chunk = std::min(kMaxElems, count - offset);
            const uint64_t ep = next_epoch_++;
            const size_t slot = static_cast<size_t>(ep & kRingMask);

            RankSlot& my_slot = seg_->ring[slot][rank_];
            my_slot.count = chunk;
            std::memcpy(my_slot.data, io + offset, chunk * sizeof(int64_t));
            my_slot.seq.store(ep, std::memory_order_release);

            wait_peers(ep, chunk);

            const RankSlot* slots = seg_->ring[slot];
            if (op_code == kOpSum) {
                for (size_t i = 0; i < chunk; ++i) {
                    uint64_t acc = static_cast<uint64_t>(slots[0].data[i]);
                    for (int p = 1; p < world_size_; ++p) {
                        acc += static_cast<uint64_t>(slots[p].data[i]);
                    }
                    io[offset + i] = static_cast<int64_t>(acc);
                }
            } else if (op_code == kOpMin) {
                for (size_t i = 0; i < chunk; ++i) {
                    int64_t acc = slots[0].data[i];
                    for (int p = 1; p < world_size_; ++p) {
                        acc = std::min(acc, slots[p].data[i]);
                    }
                    io[offset + i] = acc;
                }
            } else {
                for (size_t i = 0; i < chunk; ++i) {
                    int64_t acc = slots[0].data[i];
                    for (int p = 1; p < world_size_; ++p) {
                        acc = std::max(acc, slots[p].data[i]);
                    }
                    io[offset + i] = acc;
                }
            }
        }
    }

    static bool shm_exists(const std::string& name) {
        const int fd = shm_open(name.c_str(), O_RDONLY, 0);
        if (fd >= 0) {
            close(fd);
            return true;
        }
        return false;
    }

private:
    void ensure_open() const {
        if (seg_ == nullptr) {
            throw std::runtime_error("ShmInt64Channel is closed");
        }
    }

    uint64_t spin_wait_peer(
        const std::atomic<uint64_t>& seq_atom,
        uint64_t target_epoch,
        int peer,
        bool& has_deadline,
        std::chrono::steady_clock::time_point& deadline) const {
        for (int iter = 0; iter < kSpinItersBeforeSleep; ++iter) {
            cpu_relax();
            const uint64_t v = seq_atom.load(std::memory_order_acquire);
            if (v >= target_epoch) {
                return v;
            }
        }
        const auto init_now = std::chrono::steady_clock::now();
        if (!has_deadline) {
            deadline = init_now + std::chrono::nanoseconds(timeout_ns_);
            has_deadline = true;
        }
        auto next_check = init_now + std::chrono::milliseconds(100);
        int sleep_iters = 0;
        while (true) {
            const uint64_t v = seq_atom.load(std::memory_order_acquire);
            if (v >= target_epoch) {
                return v;
            }
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                throw std::runtime_error(
                    "ShmInt64Channel timeout waiting for peer rank " +
                    std::to_string(peer) + " on rank " + std::to_string(rank_) +
                    " at epoch " + std::to_string(target_epoch) +
                    " (shm=" + name_ + ")");
            }
            if (++sleep_iters >= kSleepCheckInterval || now >= next_check) {
                sleep_iters = 0;
                next_check = now + std::chrono::milliseconds(100);
                const int32_t peer_pid =
                    seg_->header.owner_pids[peer].load(std::memory_order_acquire);
                const uint64_t peer_pid_ns =
                    seg_->header.owner_pid_ns[peer].load(std::memory_order_acquire);
                if (peer_pid > 0 &&
                    self_pid_ns_ != 0 &&
                    peer_pid_ns == self_pid_ns_ &&
                    kill(static_cast<pid_t>(peer_pid), 0) == -1 &&
                    errno == ESRCH) {
                    const uint64_t final_v =
                        seq_atom.load(std::memory_order_acquire);
                    if (final_v >= target_epoch) {
                        return final_v;
                    }
                    throw std::runtime_error(
                        "ShmInt64Channel peer rank died: peer=" +
                        std::to_string(peer) + " (pid=" +
                        std::to_string(peer_pid) + ") on rank " +
                        std::to_string(rank_) + " at epoch " +
                        std::to_string(target_epoch) + " (shm=" + name_ + ")");
                }
                {
                    py::gil_scoped_acquire gil;
                    if (PyErr_CheckSignals() != 0) {
                        throw py::error_already_set();
                    }
                }
            }
            std::this_thread::sleep_for(std::chrono::microseconds(5));
        }
    }

    void wait_peers(uint64_t ep, size_t expected_count) const {
        const size_t slot = static_cast<size_t>(ep & kRingMask);
        bool has_deadline = false;
        std::chrono::steady_clock::time_point deadline{};
        for (int p = 0; p < world_size_; ++p) {
            if (p == rank_) {
                continue;
            }
            const RankSlot& peer_slot = seg_->ring[slot][p];
            uint64_t observed = peer_slot.seq.load(std::memory_order_acquire);
            if (observed < ep) {
                observed = spin_wait_peer(
                    peer_slot.seq, ep, p, has_deadline, deadline);
            }
            if (observed != ep) {
                throw std::runtime_error(
                    "ShmInt64Channel epoch desync: rank=" + std::to_string(rank_) +
                    " peer=" + std::to_string(p) + " expected=" +
                    std::to_string(ep) + " got=" + std::to_string(observed));
            }
            if (peer_slot.count != expected_count) {
                throw std::runtime_error(
                    "ShmInt64Channel element count mismatch: rank=" +
                    std::to_string(rank_) + " peer=" + std::to_string(p) +
                    " expected=" + std::to_string(expected_count) +
                    " got=" + std::to_string(peer_slot.count));
            }
        }
    }

    std::string name_;
    int rank_ = 0;
    int world_size_ = 0;
    bool is_creator_ = false;
    bool unlinked_ = false;
    int64_t timeout_ns_ = 0;
    uint64_t self_pid_ns_ = 0;
    uint64_t next_epoch_ = 1;
    void* mmap_ptr_ = nullptr;
    ShmSegment* seg_ = nullptr;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("MAX_RANKS") = kMaxRanks;
    m.attr("RING_SLOTS") = kRingSlots;
    m.attr("MAX_ELEMS") = kMaxElems;
    m.attr("OP_SUM") = kOpSum;
    m.attr("OP_MIN") = kOpMin;
    m.attr("OP_MAX") = kOpMax;

    py::class_<ShmInt64Channel> cls(m, "ShmInt64Channel");
    cls.def(
        py::init<const std::string&, int, int, bool, double>(),
        py::arg("name"),
        py::arg("rank"),
        py::arg("world_size"),
        py::arg("is_creator"),
        py::arg("timeout_sec") = 300.0);
    cls.def("unlink_name", &ShmInt64Channel::unlink_name);
    cls.def("close", &ShmInt64Channel::close_channel);
    cls.def_property_readonly("rank", &ShmInt64Channel::rank);
    cls.def_property_readonly("world_size", &ShmInt64Channel::world_size);
    cls.def_property_readonly("epoch", &ShmInt64Channel::epoch);
    cls.def_property_readonly("name", &ShmInt64Channel::name);
    cls.def_static("shm_exists", &ShmInt64Channel::shm_exists, py::arg("name"));

    cls.def(
        "all_gather_ptr",
        [](ShmInt64Channel& self, uintptr_t src_ptr, uintptr_t dst_ptr, size_t count_per_rank) {
            const auto* src = reinterpret_cast<const int64_t*>(src_ptr);
            auto* dst = reinterpret_cast<int64_t*>(dst_ptr);
            py::gil_scoped_release no_gil;
            self.all_gather_raw(src, dst, count_per_rank);
        },
        py::arg("src_ptr"),
        py::arg("dst_ptr"),
        py::arg("count_per_rank"));

    cls.def(
        "all_reduce_ptr",
        [](ShmInt64Channel& self, uintptr_t io_ptr, size_t count, int op_code) {
            auto* io = reinterpret_cast<int64_t*>(io_ptr);
            py::gil_scoped_release no_gil;
            self.all_reduce_raw(io, count, op_code);
        },
        py::arg("io_ptr"),
        py::arg("count"),
        py::arg("op_code"));

    cls.def(
        "all_reduce_list",
        [](ShmInt64Channel& self, py::sequence seq, int op_code) {
            const size_t n = py::len(seq);
            int64_t stack_buf[kMaxElems];
            std::vector<int64_t> heap_buf;
            int64_t* buf = stack_buf;
            if (n > kMaxElems) {
                heap_buf.resize(n);
                buf = heap_buf.data();
            }
            for (size_t i = 0; i < n; ++i) {
                buf[i] = py::cast<int64_t>(seq[i]);
            }
            {
                py::gil_scoped_release no_gil;
                self.all_reduce_raw(buf, n, op_code);
            }
            py::list out(n);
            for (size_t i = 0; i < n; ++i) {
                out[i] = py::int_(buf[i]);
            }
            return out;
        },
        py::arg("values"),
        py::arg("op_code"));
}
"""

_EXT_MODULE = None


def _load_cached_so(mod_name: str, so_path: str):
    spec = importlib.util.spec_from_file_location(mod_name, so_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to create module spec for {so_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compile_without_ninja(mod_name: str, build_dir: str, so_path: str) -> None:
    """Fallback direct compiler invocation when `ninja` is absent (e.g. macOS dev)."""
    from torch.utils import cpp_extension

    cpp_path = os.path.join(build_dir, f"{mod_name}.cpp")
    with open(cpp_path, "w", encoding="utf-8") as f:
        f.write(_CPP_SOURCE)

    cxx = os.environ.get("CXX") or ("clang++" if sys.platform == "darwin" else "g++")
    py_inc = sysconfig.get_paths().get("include")
    includes = []
    if py_inc:
        includes.append(f"-I{py_inc}")
    for inc in cpp_extension.include_paths():
        includes.append(f"-I{inc}")

    tmp_so = f"{so_path}.tmp.{os.getpid()}"
    cmd = [
        cxx,
        "-O3",
        "-std=c++17",
        "-fPIC",
        f"-DTORCH_EXTENSION_NAME={mod_name}",
        *includes,
        cpp_path,
        "-o",
        tmp_so,
    ]
    if sys.platform == "darwin":
        cmd.extend(["-dynamiclib", "-undefined", "dynamic_lookup"])
    else:
        cmd.extend(["-shared"])
        if sys.platform.startswith("linux"):
            cmd.append("-lrt")

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        with suppress(OSError):
            os.remove(tmp_so)
        raise RuntimeError(
            f"Failed to compile {mod_name} with {cxx} (rc={proc.returncode}):\n"
            f"{proc.stderr}"
        )
    os.replace(tmp_so, so_path)


def _ensure_trusted_dir(path: str, uid: int) -> None:
    os.makedirs(path, mode=0o700, exist_ok=True)
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(
            f"Untrusted dsv41_shm_ipc cache path (not a directory): {path}"
        )
    if st.st_uid != uid:
        raise RuntimeError(
            f"Untrusted dsv41_shm_ipc cache directory owner uid={st.st_uid} != {uid}: {path}"
        )
    if stat.S_IMODE(st.st_mode) != 0o700:
        os.chmod(path, 0o700)


def load_shm_ipc_extension():
    """Compile (once per UID/ABI under flock) and load the C++ `/dev/shm` extension."""
    global _EXT_MODULE
    if _EXT_MODULE is not None:
        return _EXT_MODULE

    uid = os.getuid()
    cache_root = f"/tmp/sglang_dsv41_shm_ipc_u{uid}"
    _ensure_trusted_dir(cache_root, uid)

    abi_key = f"{sys.implementation.cache_tag}_{platform.system()}_{platform.machine()}"
    digest = hashlib.sha256((_CPP_SOURCE + abi_key).encode("utf-8")).hexdigest()[:12]
    mod_name = f"sgl_dsv41_shm_ipc_{digest}"
    build_dir = os.path.join(cache_root, mod_name)
    _ensure_trusted_dir(build_dir, uid)

    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    so_path = os.path.join(build_dir, f"{mod_name}{ext_suffix}")
    ninja_so_path = os.path.join(build_dir, f"{mod_name}.so")
    probe_paths = (
        [so_path] if ninja_so_path == so_path else [so_path, ninja_so_path]
    )
    lock_path = os.path.join(cache_root, "build.lock")
    open_flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    lock_fd = os.open(lock_path, open_flags, 0o600)

    with os.fdopen(lock_fd, "a+", encoding="utf-8") as lock_file:
        lock_st = os.fstat(lock_file.fileno())
        if lock_st.st_uid != uid or not stat.S_ISREG(lock_st.st_mode):
            raise RuntimeError(f"Untrusted dsv41_shm_ipc lock file: {lock_path}")
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            for cand in probe_paths:
                if os.path.isfile(cand) and not os.path.islink(cand):
                    _EXT_MODULE = _load_cached_so(mod_name, cand)
                    return _EXT_MODULE

            from torch.utils import cpp_extension

            if cpp_extension.is_ninja_available():
                extra_ldflags = ["-lrt"] if sys.platform.startswith("linux") else []
                _EXT_MODULE = cpp_extension.load_inline(
                    name=mod_name,
                    cpp_sources=[_CPP_SOURCE],
                    extra_cflags=["-O3", "-std=c++17"],
                    extra_ldflags=extra_ldflags,
                    build_directory=build_dir,
                    with_cuda=False,
                    no_implicit_headers=True,
                    verbose=False,
                )
                return _EXT_MODULE

            _compile_without_ninja(mod_name, build_dir, so_path)
            _EXT_MODULE = _load_cached_so(mod_name, so_path)
            return _EXT_MODULE
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _boot_id() -> str:
    if sys.platform.startswith("linux"):
        with suppress(OSError):
            with open("/proc/sys/kernel/random/boot_id", "r", encoding="utf-8") as f:
                return f.read().strip()
    elif sys.platform == "darwin":
        with suppress(Exception):
            out = subprocess.check_output(
                ["/usr/sbin/sysctl", "-n", "kern.bootsessionuuid"],
                text=True,
                timeout=2.0,
            )
            return out.strip()
    return ""


def _shm_dev_id() -> int:
    if os.path.isdir("/dev/shm"):
        with suppress(OSError):
            return int(os.stat("/dev/shm").st_dev)
    return 0


def _get_node_identity() -> Tuple[str, str, int]:
    """Host identity tuple gathered once per ProcessGroup to verify co-location."""
    return (socket.gethostname(), _boot_id(), _shm_dev_id())


def _make_unique_shm_name() -> str:
    """POSIX shm name <= 30 chars (macOS XNU PSHMNAMLEN is 31 chars incl. '/')."""
    return f"/sgl_ipc_{uuid.uuid4().hex[:20]}"


def _validate_cpu_int64_contiguous(tensor: torch.Tensor, arg_name: str) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{arg_name} must be a torch.Tensor, got {type(tensor)}")
    if tensor.device.type != "cpu":
        raise ValueError(f"{arg_name} must be on CPU, got {tensor.device}")
    if tensor.dtype != torch.int64:
        raise ValueError(f"{arg_name} must have dtype torch.int64, got {tensor.dtype}")
    if not tensor.is_contiguous():
        raise ValueError(f"{arg_name} must be contiguous")


def _map_reduce_op(op) -> Optional[int]:
    if op == dist.ReduceOp.SUM:
        return SHM_OP_SUM
    if op == dist.ReduceOp.MIN:
        return SHM_OP_MIN
    if op == dist.ReduceOp.MAX:
        return SHM_OP_MAX
    if isinstance(op, int) and op in (SHM_OP_SUM, SHM_OP_MIN, SHM_OP_MAX):
        return op
    return None


class ShmProcessGroupCommunicator:
    """Single-node `/dev/shm` int64 collectives bound to one `ProcessGroup`."""

    def __init__(self, channel) -> None:
        self._channel = channel
        self.rank: int = int(channel.rank)
        self.world_size: int = int(channel.world_size)
        self.shm_name: str = str(channel.name)

    @classmethod
    def create_from_process_group(
        cls,
        group: dist.ProcessGroup,
        *,
        timeout_sec: Optional[float] = None,
    ) -> Optional[ShmProcessGroupCommunicator]:
        """Bind a `/dev/shm` communicator across `group`, or return `None` if multi-node."""
        world_size = dist.get_world_size(group)
        if world_size < 2 or world_size > SHM_MAX_RANKS:
            return None

        rank = dist.get_rank(group)
        node_ids: List[Optional[Tuple[str, str, int]]] = [None] * world_size
        dist.all_gather_object(node_ids, _get_node_identity(), group=group)
        if len(set(node_ids)) != 1:
            if rank == 0:
                logger.info(
                    "dsv41_shm_ipc: group spans multiple nodes (%d unique hosts); "
                    "keeping Gloo collectives.",
                    len(set(node_ids)),
                )
            return None

        is_creator = rank == 0
        channel = None
        local_ok = 0
        local_err: Optional[BaseException] = None
        shm_name: Optional[str] = None

        if is_creator:
            try:
                ext = load_shm_ipc_extension()
                resolved_timeout = (
                    _resolve_timeout_sec() if timeout_sec is None else float(timeout_sec)
                )
                for _ in range(4):
                    candidate = _make_unique_shm_name()
                    if not ext.ShmInt64Channel.shm_exists(candidate):
                        shm_name = candidate
                        break
                if shm_name is None:
                    shm_name = _make_unique_shm_name()
                channel = ext.ShmInt64Channel(
                    shm_name, rank, world_size, True, resolved_timeout
                )
                local_ok = 1
            except Exception as exc:
                local_err = exc
                shm_name = None
                if channel is not None:
                    with suppress(Exception):
                        channel.close()
                    channel = None

        holder = [shm_name]
        dist.broadcast_object_list(
            holder, src=dist.get_global_rank(group, 0), group=group
        )
        shm_name = holder[0]

        if not is_creator and shm_name is not None:
            try:
                ext = load_shm_ipc_extension()
                resolved_timeout = (
                    _resolve_timeout_sec() if timeout_sec is None else float(timeout_sec)
                )
                channel = ext.ShmInt64Channel(
                    shm_name, rank, world_size, False, resolved_timeout
                )
                local_ok = 1
            except Exception as exc:
                local_err = exc
                if channel is not None:
                    with suppress(Exception):
                        channel.close()
                    channel = None

        # Group-wide consensus vote: also acts as post-attach synchronization
        # barrier so rank 0 can immediately unlink the POSIX shm name.
        ok_tensor = torch.tensor([local_ok], dtype=torch.int64, device="cpu")
        dist.all_reduce(ok_tensor, op=dist.ReduceOp.MIN, group=group)
        min_ok = int(ok_tensor.item())

        if channel is not None:
            with suppress(Exception):
                channel.unlink_name()

        if min_ok == 0:
            if local_err is not None:
                logger.warning(
                    "dsv41_shm_ipc setup failed on group rank %d (%s); "
                    "all %d ranks falling back to Gloo.",
                    rank,
                    local_err,
                    world_size,
                )
            if channel is not None:
                with suppress(Exception):
                    channel.close()
            dist.barrier(group=group)
            return None

        dist.barrier(group=group)
        return cls(channel)

    def all_gather_int64(
        self, in_tensor: torch.Tensor, out_tensor: torch.Tensor
    ) -> None:
        """Gather `k` contiguous CPU `int64` elements per rank into `out_tensor`."""
        _validate_cpu_int64_contiguous(in_tensor, "in_tensor")
        _validate_cpu_int64_contiguous(out_tensor, "out_tensor")
        k = in_tensor.numel()
        expected_out = self.world_size * k
        if out_tensor.numel() != expected_out:
            raise ValueError(
                f"out_tensor.numel() ({out_tensor.numel()}) != "
                f"world_size * in_tensor.numel() ({expected_out})"
            )
        if k == 0:
            return
        self._channel.all_gather_ptr(in_tensor.data_ptr(), out_tensor.data_ptr(), k)

    def all_reduce_int64(self, io_tensor: torch.Tensor, op) -> None:
        """In-place all-reduce (`SUM` / `MIN` / `MAX`) of a CPU `int64` tensor."""
        _validate_cpu_int64_contiguous(io_tensor, "io_tensor")
        op_code = _map_reduce_op(op)
        if op_code is None:
            raise ValueError(f"Unsupported reduce op for dsv41_shm_ipc: {op!r}")
        n = io_tensor.numel()
        if n == 0:
            return
        self._channel.all_reduce_ptr(io_tensor.data_ptr(), n, op_code)

    def all_reduce_int64_list(self, values: Sequence[int], op) -> List[int]:
        """All-reduce a Python sequence of ints without allocating CPU tensors."""
        op_code = _map_reduce_op(op)
        if op_code is None:
            raise ValueError(f"Unsupported reduce op for dsv41_shm_ipc: {op!r}")
        if not values:
            return list(values)
        return self._channel.all_reduce_list(values, op_code)

    def close(self) -> None:
        self._channel.close()


# Per-ProcessGroup cache keyed by `id(group)` with weakref cleanup so destroyed
# temporary ProcessGroups never leak channels or collide on reused object ids.
_GROUP_CACHE: Dict[int, Tuple[weakref.ref, Optional[ShmProcessGroupCommunicator]]] = {}


def get_or_create_shm_communicator(
    group: dist.ProcessGroup,
) -> Optional[ShmProcessGroupCommunicator]:
    """Return the cached `ShmProcessGroupCommunicator` for `group`, or `None`."""
    if (
        group is None
        or not dist.is_initialized()
        or not isinstance(group, dist.ProcessGroup)
    ):
        return None

    key = id(group)
    entry = _GROUP_CACHE.get(key)
    if entry is not None:
        ref, comm = entry
        if ref() is group:
            return comm

    world_size = dist.get_world_size(group)
    if world_size < 2 or world_size > SHM_MAX_RANKS:
        return None

    try:
        comm = ShmProcessGroupCommunicator.create_from_process_group(group)
    except Exception:
        logger.warning(
            "dsv41_shm_ipc initialization failed for ProcessGroup; "
            "falling back to Gloo.",
            exc_info=True,
        )
        comm = None

    def _on_group_gc(_dead_ref, cached_key=key, cached_comm=comm):
        cur = _GROUP_CACHE.get(cached_key)
        if cur is not None and cur[0] is _dead_ref:
            _GROUP_CACHE.pop(cached_key, None)
        if cached_comm is not None:
            with suppress(Exception):
                cached_comm.close()

    try:
        group_ref = weakref.ref(group, _on_group_gc)
        _GROUP_CACHE[key] = (group_ref, comm)
    except TypeError:
        # Fallback if a custom ProcessGroup subclass lacks weakref support.
        _GROUP_CACHE[key] = (lambda g=group: g, comm)  # type: ignore[assignment]
    return comm


def try_shm_all_reduce_flags(
    flags: Sequence[int], group: dist.ProcessGroup, op
) -> Optional[List[int]]:
    """Run `all_reduce_flags` over `/dev/shm`, or return `None` to fall back to Gloo."""
    op_code = _map_reduce_op(op)
    if op_code is None:
        return None
    comm = get_or_create_shm_communicator(group)
    if comm is None:
        return None
    return comm.all_reduce_int64_list(flags, op_code)
