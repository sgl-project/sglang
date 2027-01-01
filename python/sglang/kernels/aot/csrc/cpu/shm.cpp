#include "shm.h"
#if defined(__x86_64__)
#include "x86_64/shm.h"
#elif defined(__aarch64__)
#include "aarch64/shm.h"
#else
#error "unsupported architecture"
#endif

#include <ATen/ATen.h>
#include <errno.h>
#include <fcntl.h>
#include <omp.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <vector>

// states for collectives
enum coll_state {
  coll_begin = 0,
  coll_allreduce_naive__copy_in_done,
  coll_allreduce_naive__reduce_done,
  // alternative state when allreduce is working on alternative buffer
  // of the double buffer.
  coll_alt1_allreduce_naive__copy_in_done,
  coll_alt2_allreduce_naive__copy_in_done,
  coll_alt1_allreduce_naive__reduce_done,
  coll_allgather_naive__copy_in_done,
  coll_alt1_allgather_naive__copy_in_done,
  coll_alt2_allgather_naive__copy_in_done,
  coll_reduce_scatter_naive__copy_in_done,
  coll_reduce_scatter_naive__reduce_done,
  coll_alt1_reduce_scatter_naive__copy_in_done,
  coll_alt2_reduce_scatter_naive__copy_in_done,
};

// SHM building blocks
struct SharedData {
  const char* name;
  int descriptor;
  void* bytes;
  size_t nbytes;
};

void shared_open(SharedData* data, const char* name, size_t nbytes) {
  int d = shm_open(name, O_RDWR, S_IRUSR | S_IWUSR);
  if (d != -1) {
    struct stat status;
    fstat(d, &status);
    if (status.st_size < static_cast<off_t>(nbytes)) {
      close(d);
      data->descriptor = -1;
      errno = ENOENT;
      return;
    }
    void* bytes = mmap(NULL, nbytes, PROT_READ | PROT_WRITE, MAP_SHARED, d, 0);
    data->name = name;
    data->descriptor = d;
    data->bytes = bytes;
    data->nbytes = nbytes;
  } else {
    if (errno != ENOENT) {
      // don't print if shm can not be found because we want to loop over from
      // caller again until the other ranks created the shm
      printf("shared_open %s failed, errno=%d\n", name, errno);
    }
    data->descriptor = -1;
  }
}

void shared_create(SharedData* data, const char* name, void* bytes, size_t nbytes) {
  int d = shm_open(name, O_CREAT | O_RDWR, S_IRUSR | S_IWUSR);
  if (d != -1) {
    nbytes = write(d, bytes, nbytes);
    if (nbytes > 0) {
      shared_open(data, name, nbytes);
    }
  } else {
    printf("shared_create %s failed\n", name);
  }
}

// SHM based allreduce helper functions
// buffer that holds shm name
#define NAME_BUF_SIZE 1000
#define MAX_BUF_SIZE 1048576 * 32
#define NAIVE_ALLREDUCE_THRESHOLD 1048576
#define SHM_BUFFER_NAME "deepspeed_allreduce_buffer"
constexpr int kNumCollectiveStates = STATE_GROUP_ALL_TO_ALL + 1;
// idx=0 -- state for symmetric_naive_all_reduce
// idx=1 -- state for distributed_naive_all_reduce
// idx=2 -- state for all_gather
// idx=3 -- state for all_gather_into_tensor
// idx=4 -- state for reduce_scatter
// idx=5 -- state for all_to_all
constexpr int kMaxShmGroupSize = 64;
constexpr int kMaxShmThreads = 256;
// Single-thread fallback only for tiny payloads (<= 1 KiB); larger payloads use per-thread sync to hide cross-SNC/UPI
// latency.
constexpr size_t kShmSingleThreadMaxBytes = 1024;

struct alignas(64) ThreadStateSlot {
  enum coll_state states[2];  // 0: symmetric allreduce, 1: distributed allreduce
};

struct allreduce_workspace {
  alignas(64) enum coll_state states[kNumCollectiveStates];
  alignas(64) enum coll_state small_state;
  alignas(64) char small_buffer[2 * kShmSingleThreadMaxBytes];
  alignas(64) ThreadStateSlot thread_states[kMaxShmThreads];
  // double buffer to avoid syncing between rounds
  // offset=0 -- 2*NAIVE_ALLREDUCE_THRESHOLD : buffer for
  // symmetric_naive_all_reduce after that : buffer for
  // distributed_naive_reduce
  alignas(64) char buffer
      [2 * NAIVE_ALLREDUCE_THRESHOLD +  // symmetric allreduce
       2 * MAX_BUF_SIZE +               // distributed naive reduce
       2 * MAX_BUF_SIZE +               // allgather
       2 * MAX_BUF_SIZE +               // allgather_into_tensor
       2 * MAX_BUF_SIZE +               // reduce_scatter
       2 * MAX_BUF_SIZE                 // all_to_all

  ];
  alignas(64) int mapped;
  int init_num_threads;
};

#define BUFFER0_OFFSET(current_buffer) current_buffer* NAIVE_ALLREDUCE_THRESHOLD
#define BUFFER1_OFFSET(current_buffer) 2 * NAIVE_ALLREDUCE_THRESHOLD + current_buffer* MAX_BUF_SIZE
#define BUFFER2_OFFSET(current_buffer) \
  (2 * NAIVE_ALLREDUCE_THRESHOLD + 2 * MAX_BUF_SIZE + current_buffer * MAX_BUF_SIZE)  // allgather
#define BUFFER3_OFFSET(current_buffer) \
  (2 * NAIVE_ALLREDUCE_THRESHOLD + 4 * MAX_BUF_SIZE + current_buffer * MAX_BUF_SIZE)  // allgather_into_tensor
#define BUFFER4_OFFSET(current_buffer) \
  (2 * NAIVE_ALLREDUCE_THRESHOLD + 6 * MAX_BUF_SIZE + current_buffer * MAX_BUF_SIZE)  // reduce_scatter
#define BUFFER5_OFFSET(current_buffer) \
  (2 * NAIVE_ALLREDUCE_THRESHOLD + 8 * MAX_BUF_SIZE + current_buffer * MAX_BUF_SIZE)  // all_to_all

struct shm_context {
  int group_size;
  int group_rank;

  struct allreduce_workspace** workspace;

  char** small_buffer[2];
  char** symmetric_buffer[2];
  char** distributed_buffer[2];
  char** allgather_buffer[2];
  char** allgather_into_tensor_buffer[2];
  char** reduce_scatter_buffer[2];
  char** alltoall_buffer[2];

  int small_current_buffer;
  int small_state_idx;

  int symmetric_current_buffer;
  int symmetric_state_idx;

  int distributed_current_buffer;
  int distributed_state_idx;

  int allgather_current_buffer;
  int allgather_state_idx;

  int allgather_into_tensor_current_buffer;
  int allgather_into_tensor_state_idx;

  int reduce_scatter_current_buffer;
  int reduce_scatter_state_idx;

  int alltoall_current_buffer;
  int alltoall_state_idx;

  int uniform_num_threads;
};

static struct shm_context* default_shm_context = nullptr;
static std::vector<struct shm_context*> shm_contexts;

static struct shm_context* get_shm_context(int64_t handle) {
  if (handle == -1) {
    TORCH_CHECK(default_shm_context != nullptr, "Default SHM context is not initialized");
    return default_shm_context;
  }
  TORCH_CHECK(handle >= 0 && handle < static_cast<int64_t>(shm_contexts.size()), "Invalid SHM context handle: ");

  auto* ctx = shm_contexts[handle];
  TORCH_CHECK(ctx != nullptr, "SHM context is null");
  return ctx;
}

int64_t shm_get_group_size(int64_t handle) {
  return get_shm_context(handle)->group_size;
}

void wait_buffer_state_until_2(
    struct shm_context* ctx, int index, enum coll_state state0, enum coll_state state1, int state_group) {
  enum coll_state* state_ptr = &(ctx->workspace[index]->states[state_group]);

  while (1) {
    enum coll_state cur_state = __atomic_load_n(state_ptr, __ATOMIC_ACQUIRE);
    if (cur_state == state0 || cur_state == state1) break;
#if defined(__x86_64__)
    cpu_pause();
#endif
  }
}

#if defined(__x86_64__)
static inline void publish_buffer_state(struct shm_context* ctx, int state_group, enum coll_state state) {
  __atomic_store_n(&(ctx->workspace[ctx->group_rank]->states[state_group]), state, __ATOMIC_RELEASE);
}

static inline void publish_thread_state(struct shm_context* ctx, int tid, int slot, enum coll_state state) {
  __atomic_store_n(&(ctx->workspace[ctx->group_rank]->thread_states[tid].states[slot]), state, __ATOMIC_RELEASE);
}

static inline void wait_thread_state_until_2(
    struct shm_context* ctx, int peer, int tid, int slot, enum coll_state state0, enum coll_state state1) {
  enum coll_state* state_ptr = &(ctx->workspace[peer]->thread_states[tid].states[slot]);
  while (1) {
    enum coll_state cur_state = __atomic_load_n(state_ptr, __ATOMIC_ACQUIRE);
    if (cur_state == state0 || cur_state == state1) break;
    cpu_pause();
  }
}

template <bool HasSecondDst = false>
static inline void reduce_range_dispatch(
    c10::ScalarType scalar_type,
    char* dst,
    char* dst2,
    const char* const* srcs,
    int num_srcs,
    size_t byte_offset,
    size_t num_elements) {
  switch (scalar_type) {
    case c10::ScalarType::BFloat16:
      reduce_bf16_range<HasSecondDst>(dst, dst2, srcs, num_srcs, byte_offset, num_elements);
      break;
    case c10::ScalarType::Half:
      reduce_fp16_range<HasSecondDst>(dst, dst2, srcs, num_srcs, byte_offset, num_elements);
      break;
    case c10::ScalarType::Float:
      reduce_fp32_range<HasSecondDst>(dst, dst2, srcs, num_srcs, byte_offset, num_elements);
      break;
    default:
      assert(!"Should not get here");
  }
}
#endif

void reduce_all_buffers(
    int start_elements,
    int num_elements,
    c10::ScalarType scalar_type,
    char* to_buffer,
    char** buffers,
    int group_size) {
  switch (scalar_type) {
    case c10::ScalarType::BFloat16:
      reduce_bf16_buffers(start_elements, num_elements, to_buffer, buffers, group_size);
      break;
    case c10::ScalarType::Half:
      reduce_fp16_buffers(start_elements, num_elements, to_buffer, buffers, group_size);
      break;
    case c10::ScalarType::Float:
      reduce_fp32_buffers(start_elements, num_elements, to_buffer, buffers, group_size);
      break;
    default:
      assert(!"Should not get here");
  }
}

int64_t shm_initialize(int size, int rank, const char* addr_string, const char* port_string, const char* group_name) {
  TORCH_CHECK(
      size > 0 && size <= kMaxShmGroupSize, "SHM group size must be in [1, ", kMaxShmGroupSize, "], got ", size);
  auto* ctx = (struct shm_context*)malloc(sizeof(struct shm_context));
  ctx->group_size = size;
  ctx->group_rank = rank;
  ctx->small_current_buffer = 0;
  ctx->small_state_idx = 0;
  ctx->symmetric_current_buffer = 0;
  ctx->symmetric_state_idx = 0;
  ctx->distributed_current_buffer = 0;
  ctx->distributed_state_idx = 0;
  ctx->allgather_current_buffer = 0;
  ctx->allgather_state_idx = 0;
  ctx->allgather_into_tensor_current_buffer = 0;
  ctx->allgather_into_tensor_state_idx = 0;
  ctx->reduce_scatter_current_buffer = 0;
  ctx->reduce_scatter_state_idx = 0;
  ctx->alltoall_current_buffer = 0;
  ctx->alltoall_state_idx = 0;

  char shm_name_prefix[NAME_BUF_SIZE];
  char shm_name[NAME_BUF_SIZE];
  snprintf(
      shm_name_prefix,
      NAME_BUF_SIZE,
      "%s_%d_%s_%s_%s",
      SHM_BUFFER_NAME,
      getuid(),
      addr_string,
      port_string,
      group_name);
  // create shared workspace for SHM based collectives
  SharedData allreduce_buffer;
  // allocate workspace_buf for current rank
  struct allreduce_workspace* workspace_buf;
  struct allreduce_workspace* workspace_buf_other;
  workspace_buf = (struct allreduce_workspace*)malloc(sizeof(struct allreduce_workspace));
  workspace_buf->mapped = 0;
  snprintf(shm_name, NAME_BUF_SIZE, "%.900s_%d", shm_name_prefix, rank);
  shared_create(&allreduce_buffer, shm_name, workspace_buf, sizeof(struct allreduce_workspace));
  free(workspace_buf);
  workspace_buf = (struct allreduce_workspace*)allreduce_buffer.bytes;
  workspace_buf->states[STATE_GROUP_SYMMETRIC_ALLREDUCE] =
      coll_alt2_allreduce_naive__copy_in_done;                            // symmetric_naive_all_reduce
  workspace_buf->states[STATE_GROUP_DISTRIBUTED_ALLREDUCE] = coll_begin;  // distributed_naive_reduce
  workspace_buf->states[STATE_GROUP_ALL_GATHER] = coll_alt2_allgather_naive__copy_in_done;  // all_gather
  workspace_buf->states[STATE_GROUP_ALL_GATHER_INTO_TENSOR] =
      coll_alt2_allgather_naive__copy_in_done;                                              // all_gather_into_tensor
  workspace_buf->states[STATE_GROUP_REDUCE_SCATTER] = coll_begin;                           // reduce_scatter
  workspace_buf->states[STATE_GROUP_ALL_TO_ALL] = coll_alt2_allgather_naive__copy_in_done;  // all_to_all
  workspace_buf->small_state = coll_alt2_allreduce_naive__copy_in_done;
  for (int t = 0; t < kMaxShmThreads; ++t) {
    workspace_buf->thread_states[t].states[0] = coll_alt2_allreduce_naive__copy_in_done;
    workspace_buf->thread_states[t].states[1] = coll_begin;
  }
  const int max_nth = omp_get_max_threads();
  const bool can_use_per_thread =
      max_nth > 0 && max_nth <= kMaxShmThreads && !omp_get_dynamic() && omp_get_thread_limit() >= max_nth;
  workspace_buf->init_num_threads = can_use_per_thread ? max_nth : 0;

  // create the workspace pointer list
  ctx->workspace = (struct allreduce_workspace**)malloc(size * sizeof(struct allreduce_workspace*));
  ctx->small_buffer[0] = (char**)malloc(size * sizeof(char*));
  ctx->small_buffer[1] = (char**)malloc(size * sizeof(char*));
  ctx->symmetric_buffer[0] = (char**)malloc(size * sizeof(char*));
  ctx->symmetric_buffer[1] = (char**)malloc(size * sizeof(char*));
  ctx->distributed_buffer[0] = (char**)malloc(size * sizeof(char*));
  ctx->distributed_buffer[1] = (char**)malloc(size * sizeof(char*));
  ctx->allgather_buffer[0] = (char**)malloc(size * sizeof(char*));
  ctx->allgather_buffer[1] = (char**)malloc(size * sizeof(char*));

  ctx->allgather_into_tensor_buffer[0] = (char**)malloc(size * sizeof(char*));
  ctx->allgather_into_tensor_buffer[1] = (char**)malloc(size * sizeof(char*));

  ctx->reduce_scatter_buffer[0] = (char**)malloc(size * sizeof(char*));
  ctx->reduce_scatter_buffer[1] = (char**)malloc(size * sizeof(char*));

  ctx->alltoall_buffer[0] = (char**)malloc(size * sizeof(char*));
  ctx->alltoall_buffer[1] = (char**)malloc(size * sizeof(char*));

  // map shm of all ranks
  for (int i = 0; i < size; i++) {
    if (i != rank) {
      snprintf(shm_name, NAME_BUF_SIZE, "%.900s_%d", shm_name_prefix, i);
      // printf("open %s, %d\n", shm_name, rank);
      do {
        shared_open(&allreduce_buffer, shm_name, sizeof(struct allreduce_workspace));
      } while (allreduce_buffer.descriptor == -1 && errno == ENOENT);
      workspace_buf_other = (struct allreduce_workspace*)allreduce_buffer.bytes;
      ctx->workspace[i] = workspace_buf_other;
    } else {
      ctx->workspace[i] = workspace_buf;
    }

    ctx->small_buffer[0][i] = ctx->workspace[i]->small_buffer;
    ctx->small_buffer[1][i] = ctx->workspace[i]->small_buffer + kShmSingleThreadMaxBytes;

    ctx->symmetric_buffer[0][i] = ctx->workspace[i]->buffer + BUFFER0_OFFSET(0);
    ctx->symmetric_buffer[1][i] = ctx->workspace[i]->buffer + BUFFER0_OFFSET(1);

    ctx->distributed_buffer[0][i] = ctx->workspace[i]->buffer + BUFFER1_OFFSET(0);
    ctx->distributed_buffer[1][i] = ctx->workspace[i]->buffer + BUFFER1_OFFSET(1);

    ctx->allgather_buffer[0][i] = ctx->workspace[i]->buffer + BUFFER2_OFFSET(0);
    ctx->allgather_buffer[1][i] = ctx->workspace[i]->buffer + BUFFER2_OFFSET(1);

    ctx->allgather_into_tensor_buffer[0][i] = ctx->workspace[i]->buffer + BUFFER3_OFFSET(0);
    ctx->allgather_into_tensor_buffer[1][i] = ctx->workspace[i]->buffer + BUFFER3_OFFSET(1);

    ctx->reduce_scatter_buffer[0][i] = ctx->workspace[i]->buffer + BUFFER4_OFFSET(0);
    ctx->reduce_scatter_buffer[1][i] = ctx->workspace[i]->buffer + BUFFER4_OFFSET(1);

    ctx->alltoall_buffer[0][i] = ctx->workspace[i]->buffer + BUFFER5_OFFSET(0);
    ctx->alltoall_buffer[1][i] = ctx->workspace[i]->buffer + BUFFER5_OFFSET(1);
  }

  __atomic_store_n(&workspace_buf->mapped, 1, __ATOMIC_RELEASE);
  for (int i = 0; i < size; i++) {
    while (!__atomic_load_n(&ctx->workspace[i]->mapped, __ATOMIC_ACQUIRE)) {
#if defined(__x86_64__)
      cpu_pause();
#endif
    }
  }
  int expected_nth = workspace_buf->init_num_threads;
  bool uniform = expected_nth > 0 && expected_nth <= kMaxShmThreads;
  for (int i = 0; i < size && uniform; ++i) {
    if (ctx->workspace[i]->init_num_threads != expected_nth) {
      uniform = false;
    }
  }
  ctx->uniform_num_threads = uniform ? expected_nth : 0;
  snprintf(shm_name, NAME_BUF_SIZE, "%.900s_%d", shm_name_prefix, rank);
  shm_unlink(shm_name);

  const int64_t handle = static_cast<int64_t>(shm_contexts.size());
  shm_contexts.push_back(ctx);
  return handle;
}
void shm_default_initialize(int size, int rank, const char* addr_string, const char* port_string) {
  int64_t handle = shm_initialize(size, rank, addr_string, port_string, "default");

  default_shm_context = shm_contexts[handle];
}

int64_t shm_group_initialize(const std::string& group_name, int64_t group_size, int64_t group_rank) {
  const char* addr_string = getenv("MASTER_ADDR");
  const char* port_string = getenv("MASTER_PORT");

  TORCH_CHECK(addr_string != nullptr, "MASTER_ADDR is not set");
  TORCH_CHECK(port_string != nullptr, "MASTER_PORT is not set");

  return shm_initialize(group_size, group_rank, addr_string, port_string, group_name.c_str());
}

size_t slice_size(size_t chunk_el, int slice_idx, int group_size) {
  size_t slice_size = chunk_el / group_size;
  return slice_idx == group_size - 1 ? slice_size + (chunk_el % group_size) : slice_size;
}

char* slice_data(char* data_ptr, size_t chunk_el, int el_size, int slice_idx, int group_size) {
  size_t slice_size = chunk_el / group_size;
  size_t el_offset = slice_size * slice_idx;
  return data_ptr + el_offset * el_size;
}

size_t slice_el_start(size_t chunk_el, int slice_idx, int group_size) {
  size_t slice_size = chunk_el / group_size;
  return slice_size * slice_idx;
}

#if defined(__x86_64__)
void symmetric_naive_all_reduce(
    struct shm_context* ctx, char* data_ptr, c10::ScalarType scalar_type, size_t chunk_size, size_t chunk_el) {
  const int group_size = ctx->group_size;
  const int group_rank = ctx->group_rank;

  if (chunk_size <= kShmSingleThreadMaxBytes) {
    int& current_buffer = ctx->small_current_buffer;
    int& state_idx = ctx->small_state_idx;
    enum coll_state copy_current = coll_allreduce_naive__copy_in_done;
    enum coll_state copy_next = coll_alt1_allreduce_naive__copy_in_done;
    switch (state_idx) {
      case 0:
        copy_current = coll_allreduce_naive__copy_in_done;
        copy_next = coll_alt1_allreduce_naive__copy_in_done;
        break;
      case 1:
        copy_current = coll_alt1_allreduce_naive__copy_in_done;
        copy_next = coll_alt2_allreduce_naive__copy_in_done;
        break;
      case 2:
        copy_current = coll_alt2_allreduce_naive__copy_in_done;
        copy_next = coll_allreduce_naive__copy_in_done;
        break;
      default:
        assert(!"Should not get here.");
    }
    state_idx = (state_idx + 1) % 3;

    const char* srcs[kMaxShmGroupSize];
    for (int i = 0; i < group_size; ++i) {
      srcs[i] = (i == group_rank) ? data_ptr : ctx->small_buffer[current_buffer][i];
    }

    copy_bytes_range(ctx->small_buffer[current_buffer][group_rank], data_ptr, chunk_size);
    __atomic_store_n(&(ctx->workspace[group_rank]->small_state), copy_current, __ATOMIC_RELEASE);
    for (int i = 0; i < group_size; ++i) {
      if (i != group_rank) {
        enum coll_state* state_ptr = &(ctx->workspace[i]->small_state);
        while (1) {
          enum coll_state cur_state = __atomic_load_n(state_ptr, __ATOMIC_ACQUIRE);
          if (cur_state == copy_current || cur_state == copy_next) break;
          cpu_pause();
        }
      }
    }
    reduce_range_dispatch<false>(scalar_type, data_ptr, nullptr, srcs, group_size, 0, chunk_el);
    current_buffer = 1 - current_buffer;
    return;
  }

  const int state_group = STATE_GROUP_SYMMETRIC_ALLREDUCE;
  int& current_buffer = ctx->symmetric_current_buffer;
  int& state_idx = ctx->symmetric_state_idx;

  // init states to case 0 to get rid of "maybe-uninitialized" warning.
  enum coll_state copy_current = coll_allreduce_naive__copy_in_done;
  enum coll_state copy_next = coll_alt1_allreduce_naive__copy_in_done;

  switch (state_idx) {
    case 0:
      copy_current = coll_allreduce_naive__copy_in_done;
      copy_next = coll_alt1_allreduce_naive__copy_in_done;
      break;
    case 1:
      copy_current = coll_alt1_allreduce_naive__copy_in_done;
      copy_next = coll_alt2_allreduce_naive__copy_in_done;
      break;
    case 2:
      copy_current = coll_alt2_allreduce_naive__copy_in_done;
      copy_next = coll_allreduce_naive__copy_in_done;
      break;
    default:
      assert(!"Should not get here.");
  }
  state_idx = (state_idx + 1) % 3;

  char* local_shm = ctx->symmetric_buffer[current_buffer][group_rank];
  const char* srcs[kMaxShmGroupSize];
  for (int i = 0; i < group_size; ++i) {
    srcs[i] = (i == group_rank) ? data_ptr : ctx->symmetric_buffer[current_buffer][i];
  }

  const size_t el_size = chunk_size / chunk_el;
  const size_t align_el = 64 / el_size;
  const int uniform_nth = ctx->uniform_num_threads;

  if (uniform_nth > 0) {
    // All ranks share uniform_nth: each thread syncs only with peer tid, avoiding any OMP barrier.
    int actual_nth = uniform_nth;
#pragma omp parallel num_threads(uniform_nth)
    {
      const int nth = omp_get_num_threads();
      if (nth != uniform_nth) {
        if (omp_get_thread_num() == 0) {
          actual_nth = nth;
        }
      } else {
        const int tid = omp_get_thread_num();
        const size_t chunk_el_per_t = ((chunk_el + uniform_nth - 1) / uniform_nth + align_el - 1) & ~(align_el - 1);
        const size_t el_begin = std::min(static_cast<size_t>(tid) * chunk_el_per_t, chunk_el);
        const size_t el_end = std::min(el_begin + chunk_el_per_t, chunk_el);
        const size_t byte_begin = el_begin * el_size;
        const size_t byte_len = (el_end - el_begin) * el_size;

        if (byte_len > 0) {
          copy_bytes_range(local_shm + byte_begin, data_ptr + byte_begin, byte_len);
        }
        publish_thread_state(ctx, tid, 0, copy_current);
        for (int i = 0; i < group_size; ++i) {
          if (i != group_rank) {
            wait_thread_state_until_2(ctx, i, tid, 0, copy_current, copy_next);
          }
        }
        if (el_begin < el_end) {
          reduce_range_dispatch<false>(scalar_type, data_ptr, nullptr, srcs, group_size, byte_begin, el_end - el_begin);
        }
      }
    }
    TORCH_CHECK(
        actual_nth == uniform_nth, "SHM allreduce expected ", uniform_nth, " OpenMP threads but got ", actual_nth);
  } else {
#pragma omp parallel
    {
      const int tid = omp_get_thread_num();
      const int nth = omp_get_num_threads();
      const size_t chunk_el_per_t = ((chunk_el + nth - 1) / nth + align_el - 1) & ~(align_el - 1);
      const size_t el_begin = std::min(static_cast<size_t>(tid) * chunk_el_per_t, chunk_el);
      const size_t el_end = std::min(el_begin + chunk_el_per_t, chunk_el);
      const size_t byte_begin = el_begin * el_size;
      const size_t byte_len = (el_end - el_begin) * el_size;

      if (byte_len > 0) {
        copy_bytes_range(local_shm + byte_begin, data_ptr + byte_begin, byte_len);
      }
#pragma omp barrier
      if (tid == 0) {
        publish_buffer_state(ctx, state_group, copy_current);
      }
      for (int i = 0; i < group_size; ++i) {
        if (i != group_rank) {
          wait_buffer_state_until_2(ctx, i, copy_current, copy_next, state_group);
        }
      }
      if (el_begin < el_end) {
        reduce_range_dispatch<false>(scalar_type, data_ptr, nullptr, srcs, group_size, byte_begin, el_end - el_begin);
      }
    }
  }

  // switch buffer
  current_buffer = 1 - current_buffer;
}

void distributed_naive_reduce(
    struct shm_context* ctx, char* data_ptr, c10::ScalarType scalar_type, size_t chunk_size, size_t chunk_el) {
  const int state_group = STATE_GROUP_DISTRIBUTED_ALLREDUCE;
  int& current_buffer = ctx->distributed_current_buffer;
  int& state_idx = ctx->distributed_state_idx;
  // init states to case 0 to get rid of "maybe-uninitialized" warning.
  enum coll_state copy_current = coll_allreduce_naive__copy_in_done;
  enum coll_state reduce_current = coll_allreduce_naive__reduce_done;
  enum coll_state copy_next = coll_alt1_allreduce_naive__copy_in_done;

  // similar to symmetric_naive_allreduce, but here we only need two sets of
  // states, because distributed naive reduce has two barriers in the algorithm
  switch (state_idx) {
    case 0:
      copy_current = coll_allreduce_naive__copy_in_done;
      reduce_current = coll_allreduce_naive__reduce_done;
      copy_next = coll_alt1_allreduce_naive__copy_in_done;
      break;
    case 1:
      copy_current = coll_alt1_allreduce_naive__copy_in_done;
      reduce_current = coll_alt1_allreduce_naive__reduce_done;
      copy_next = coll_allreduce_naive__copy_in_done;
      break;
    default:
      assert(!"Should not get here.");
  }
  state_idx = (state_idx + 1) % 2;

  const int group_size = ctx->group_size;
  const int group_rank = ctx->group_rank;
  const size_t el_size = chunk_size / chunk_el;
  const size_t align_el = 64 / el_size;
  // 64B-aligned slice boundaries prevent cross-rank false sharing between Pass 2 writes and peer reads.
  const size_t base_slice_el = ((chunk_el / group_size) / align_el) * align_el;
  auto get_slice = [&](int r, size_t& start_el, size_t& len_el) {
    start_el = static_cast<size_t>(r) * base_slice_el;
    len_el = (r == group_size - 1) ? (chunk_el - start_el) : base_slice_el;
  };

  size_t own_start_el = 0, own_len_el = 0;
  get_slice(group_rank, own_start_el, own_len_el);

  char* local_shm = ctx->distributed_buffer[current_buffer][group_rank];
  const char* srcs[kMaxShmGroupSize];
  for (int i = 0; i < group_size; ++i) {
    srcs[i] = (i == group_rank) ? data_ptr : ctx->distributed_buffer[current_buffer][i];
  }

  const int uniform_nth = ctx->uniform_num_threads;
  if (uniform_nth > 0) {
    int actual_nth = uniform_nth;
#pragma omp parallel num_threads(uniform_nth)
    {
      const int nth = omp_get_num_threads();
      if (nth != uniform_nth) {
        if (omp_get_thread_num() == 0) {
          actual_nth = nth;
        }
      } else {
        const int tid = omp_get_thread_num();

        for (int i = 1; i < group_size; ++i) {
          const int r = (group_rank + i) % group_size;
          size_t s_el = 0, l_el = 0;
          get_slice(r, s_el, l_el);
          const size_t per_t = ((l_el + uniform_nth - 1) / uniform_nth + align_el - 1) & ~(align_el - 1);
          const size_t b_el = std::min(static_cast<size_t>(tid) * per_t, l_el);
          const size_t e_el = std::min(b_el + per_t, l_el);
          if (b_el < e_el) {
            const size_t off = (s_el + b_el) * el_size;
            copy_bytes_range(local_shm + off, data_ptr + off, (e_el - b_el) * el_size);
          }
        }

        publish_thread_state(ctx, tid, 1, copy_current);
        for (int i = 0; i < group_size; ++i) {
          if (i != group_rank) {
            wait_thread_state_until_2(ctx, i, tid, 1, copy_current, reduce_current);
          }
        }

        {
          const size_t per_t = ((own_len_el + uniform_nth - 1) / uniform_nth + align_el - 1) & ~(align_el - 1);
          const size_t b_el = std::min(static_cast<size_t>(tid) * per_t, own_len_el);
          const size_t e_el = std::min(b_el + per_t, own_len_el);
          if (b_el < e_el) {
            reduce_range_dispatch<true>(
                scalar_type, data_ptr, local_shm, srcs, group_size, (own_start_el + b_el) * el_size, e_el - b_el);
          }
        }

        publish_thread_state(ctx, tid, 1, reduce_current);
        for (int i = 0; i < group_size; ++i) {
          if (i != group_rank) {
            wait_thread_state_until_2(ctx, i, tid, 1, reduce_current, copy_next);
          }
        }

        for (int i = 1; i < group_size; ++i) {
          const int r = (group_rank + i) % group_size;
          size_t s_el = 0, l_el = 0;
          get_slice(r, s_el, l_el);
          const size_t per_t = ((l_el + uniform_nth - 1) / uniform_nth + align_el - 1) & ~(align_el - 1);
          const size_t b_el = std::min(static_cast<size_t>(tid) * per_t, l_el);
          const size_t e_el = std::min(b_el + per_t, l_el);
          if (b_el < e_el) {
            const size_t off = (s_el + b_el) * el_size;
            copy_bytes_range(data_ptr + off, ctx->distributed_buffer[current_buffer][r] + off, (e_el - b_el) * el_size);
          }
        }
      }
    }
    TORCH_CHECK(
        actual_nth == uniform_nth, "SHM allreduce expected ", uniform_nth, " OpenMP threads but got ", actual_nth);
  } else {
#pragma omp parallel
    {
      const int tid = omp_get_thread_num();
      const int nth = omp_get_num_threads();

      for (int i = 1; i < group_size; ++i) {
        const int r = (group_rank + i) % group_size;
        size_t s_el = 0, l_el = 0;
        get_slice(r, s_el, l_el);
        const size_t per_t = ((l_el + nth - 1) / nth + align_el - 1) & ~(align_el - 1);
        const size_t b_el = std::min(static_cast<size_t>(tid) * per_t, l_el);
        const size_t e_el = std::min(b_el + per_t, l_el);
        if (b_el < e_el) {
          const size_t off = (s_el + b_el) * el_size;
          copy_bytes_range(local_shm + off, data_ptr + off, (e_el - b_el) * el_size);
        }
      }

#pragma omp barrier
      if (tid == 0) {
        publish_buffer_state(ctx, state_group, copy_current);
      }
      for (int i = 0; i < group_size; ++i) {
        if (i != group_rank) {
          wait_buffer_state_until_2(ctx, i, copy_current, reduce_current, state_group);
        }
      }

      {
        const size_t per_t = ((own_len_el + nth - 1) / nth + align_el - 1) & ~(align_el - 1);
        const size_t b_el = std::min(static_cast<size_t>(tid) * per_t, own_len_el);
        const size_t e_el = std::min(b_el + per_t, own_len_el);
        if (b_el < e_el) {
          reduce_range_dispatch<true>(
              scalar_type, data_ptr, local_shm, srcs, group_size, (own_start_el + b_el) * el_size, e_el - b_el);
        }
      }

#pragma omp barrier
      if (tid == 0) {
        publish_buffer_state(ctx, state_group, reduce_current);
      }
      for (int i = 0; i < group_size; ++i) {
        if (i != group_rank) {
          wait_buffer_state_until_2(ctx, i, reduce_current, copy_next, state_group);
        }
      }

      for (int i = 1; i < group_size; ++i) {
        const int r = (group_rank + i) % group_size;
        size_t s_el = 0, l_el = 0;
        get_slice(r, s_el, l_el);
        const size_t per_t = ((l_el + nth - 1) / nth + align_el - 1) & ~(align_el - 1);
        const size_t b_el = std::min(static_cast<size_t>(tid) * per_t, l_el);
        const size_t e_el = std::min(b_el + per_t, l_el);
        if (b_el < e_el) {
          const size_t off = (s_el + b_el) * el_size;
          copy_bytes_range(data_ptr + off, ctx->distributed_buffer[current_buffer][r] + off, (e_el - b_el) * el_size);
        }
      }
    }
  }

  current_buffer = 1 - current_buffer;
}
#else
void symmetric_naive_all_reduce(
    struct shm_context* ctx, char* data_ptr, c10::ScalarType scalar_type, size_t chunk_size, size_t chunk_el) {
  const int state_group = STATE_GROUP_SYMMETRIC_ALLREDUCE;
  int& current_buffer = ctx->symmetric_current_buffer;
  int& state_idx = ctx->symmetric_state_idx;

  enum coll_state copy_current = coll_allreduce_naive__copy_in_done;
  enum coll_state copy_next = coll_alt1_allreduce_naive__copy_in_done;

  switch (state_idx) {
    case 0:
      copy_current = coll_allreduce_naive__copy_in_done;
      copy_next = coll_alt1_allreduce_naive__copy_in_done;
      break;
    case 1:
      copy_current = coll_alt1_allreduce_naive__copy_in_done;
      copy_next = coll_alt2_allreduce_naive__copy_in_done;
      break;
    case 2:
      copy_current = coll_alt2_allreduce_naive__copy_in_done;
      copy_next = coll_allreduce_naive__copy_in_done;
      break;
    default:
      assert(!"Should not get here.");
  }
  state_idx = (state_idx + 1) % 3;

  parallel_memcpy(ctx->symmetric_buffer[current_buffer][ctx->group_rank], data_ptr, chunk_size);
  std::atomic_thread_fence(std::memory_order_release);
  ctx->workspace[ctx->group_rank]->states[state_group] = copy_current;

  for (int i = 0; i < ctx->group_size; i++) {
    if (i != ctx->group_rank) {
      wait_buffer_state_until_2(ctx, i, copy_current, copy_next, state_group);
    }
  }

  reduce_all_buffers(0, chunk_el, scalar_type, data_ptr, ctx->symmetric_buffer[current_buffer], ctx->group_size);
  current_buffer = 1 - current_buffer;
}

void distributed_naive_reduce(
    struct shm_context* ctx, char* data_ptr, c10::ScalarType scalar_type, size_t chunk_size, size_t chunk_el) {
  const int state_group = STATE_GROUP_DISTRIBUTED_ALLREDUCE;
  int& current_buffer = ctx->distributed_current_buffer;
  int& state_idx = ctx->distributed_state_idx;
  enum coll_state copy_current = coll_allreduce_naive__copy_in_done;
  enum coll_state reduce_current = coll_allreduce_naive__reduce_done;
  enum coll_state copy_next = coll_alt1_allreduce_naive__copy_in_done;

  switch (state_idx) {
    case 0:
      copy_current = coll_allreduce_naive__copy_in_done;
      reduce_current = coll_allreduce_naive__reduce_done;
      copy_next = coll_alt1_allreduce_naive__copy_in_done;
      break;
    case 1:
      copy_current = coll_alt1_allreduce_naive__copy_in_done;
      reduce_current = coll_alt1_allreduce_naive__reduce_done;
      copy_next = coll_allreduce_naive__copy_in_done;
      break;
    default:
      assert(!"Should not get here.");
  }
  state_idx = (state_idx + 1) % 2;

  int data_size = chunk_size / chunk_el;
  parallel_memcpy(ctx->distributed_buffer[current_buffer][ctx->group_rank], data_ptr, chunk_size);
  std::atomic_thread_fence(std::memory_order_release);
  ctx->workspace[ctx->group_rank]->states[state_group] = copy_current;

  for (int i = 0; i < ctx->group_size; i++) {
    if (i != ctx->group_rank) {
      wait_buffer_state_until_2(ctx, i, copy_current, reduce_current, state_group);
    }
  }

  reduce_all_buffers(
      slice_el_start(chunk_el, ctx->group_rank, ctx->group_size),
      slice_size(chunk_el, ctx->group_rank, ctx->group_size),
      scalar_type,
      ctx->distributed_buffer[current_buffer][ctx->group_rank],
      ctx->distributed_buffer[current_buffer],
      ctx->group_size);

  std::atomic_thread_fence(std::memory_order_release);
  ctx->workspace[ctx->group_rank]->states[state_group] = reduce_current;

  for (int i = 0; i < ctx->group_size; i++) {
    if (i != ctx->group_rank) {
      wait_buffer_state_until_2(ctx, i, reduce_current, copy_next, state_group);
    }
  }

  for (int i = 0; i < ctx->group_size; i++) {
    int rank = (i + ctx->group_rank) % ctx->group_size;
    parallel_memcpy(
        slice_data(data_ptr, chunk_el, data_size, rank, ctx->group_size),
        slice_data(
            ctx->distributed_buffer[current_buffer][rank], chunk_el, chunk_size / chunk_el, rank, ctx->group_size),
        slice_size(chunk_el, rank, ctx->group_size) * data_size);
  }

  current_buffer = 1 - current_buffer;
}
#endif

void all_reduce_outer_loop(torch::Tensor& data, size_t numel, int data_size, int64_t handle) {
  auto* ctx = get_shm_context(handle);
  // For TP > 2, distributed reduce-scatter + allgather cuts cross-rank traffic from (P-1)*N to 2*(P-1)/P*N.
  const size_t sym_threshold = ctx->group_size > 2 ? (NAIVE_ALLREDUCE_THRESHOLD / 4) : NAIVE_ALLREDUCE_THRESHOLD;
  for (int offset = 0; offset < data_size; offset += MAX_BUF_SIZE) {
    auto data_ptr = ((char*)(data.data_ptr()) + offset);
    size_t chunk_size = data_size - offset > MAX_BUF_SIZE ? MAX_BUF_SIZE : data_size - offset;
    size_t chunk_el = chunk_size / (data_size / numel);
    if (chunk_size < sym_threshold) {
      symmetric_naive_all_reduce(ctx, data_ptr, data.scalar_type(), chunk_size, chunk_el);
    } else {
      distributed_naive_reduce(ctx, data_ptr, data.scalar_type(), chunk_size, chunk_el);
    }
  }
}

template <int STATE_GROUP>
void naive_all_gather(
    struct shm_context* ctx, char* result_ptr, char* data_ptr, size_t res_stride, size_t chunk_size, size_t chunk_el) {
  int& current_buffer =
      STATE_GROUP == STATE_GROUP_ALL_GATHER ? ctx->allgather_current_buffer : ctx->allgather_into_tensor_current_buffer;
  int& state_idx =
      STATE_GROUP == STATE_GROUP_ALL_GATHER ? ctx->allgather_state_idx : ctx->allgather_into_tensor_state_idx;

  char*** buffer = nullptr;
  if constexpr (STATE_GROUP == STATE_GROUP_ALL_GATHER) {
    buffer = ctx->allgather_buffer;
  } else if constexpr (STATE_GROUP == STATE_GROUP_ALL_GATHER_INTO_TENSOR) {
    buffer = ctx->allgather_into_tensor_buffer;
  } else {
    static_assert(
        STATE_GROUP == STATE_GROUP_ALL_GATHER || STATE_GROUP == STATE_GROUP_ALL_GATHER_INTO_TENSOR,
        "Unsupported STATE_GROUP");
  }

  // init states to case 0 to get rid of "maybe-uninitialized" warning.
  enum coll_state copy_current = coll_allgather_naive__copy_in_done;
  enum coll_state copy_next = coll_alt1_allgather_naive__copy_in_done;

  switch (state_idx) {
    case 0:
      copy_current = coll_allgather_naive__copy_in_done;
      copy_next = coll_alt1_allgather_naive__copy_in_done;
      break;
    case 1:
      copy_current = coll_alt1_allgather_naive__copy_in_done;
      copy_next = coll_alt2_allgather_naive__copy_in_done;
      break;
    case 2:
      copy_current = coll_alt2_allgather_naive__copy_in_done;
      copy_next = coll_allgather_naive__copy_in_done;
      break;
    default:
      assert(!"Should not get here.");
  }
  state_idx = (state_idx + 1) % 3;

  parallel_memcpy(buffer[current_buffer][ctx->group_rank], data_ptr, chunk_size);
  std::atomic_thread_fence(std::memory_order_release);
  ctx->workspace[ctx->group_rank]->states[STATE_GROUP] = copy_current;

  for (int i = 0; i < ctx->group_size; i++) {
    // wait until all the other ranks copy the buffer
    if (i != ctx->group_rank) {
      wait_buffer_state_until_2(ctx, i, copy_current, copy_next, STATE_GROUP);
    }
  }
  for (int i = 0; i < ctx->group_size; i++) {
    parallel_memcpy(result_ptr + i * res_stride, buffer[current_buffer][i], chunk_size);
  }
  current_buffer = 1 - current_buffer;
}

template <int STATE_GROUP>
torch::Tensor&
all_gather(torch::Tensor& result, torch::Tensor& data, int dim, size_t numel, int data_size, int64_t handle) {
  auto* ctx = get_shm_context(handle);
  size_t dim_el = data.stride(dim) * data.size(dim);
  int dtype_size = data_size / numel;
  size_t dim_size = dim_el * dtype_size;
  int dim_count = data_size / dim_size;
  auto data_ptr = (char*)(data.data_ptr());
  auto result_ptr = (char*)(result.data_ptr());
  for (int i = 0; i < dim_count; i++) {
    for (size_t offset = 0; offset < dim_size; offset += MAX_BUF_SIZE) {
      size_t chunk_size = dim_size - offset > MAX_BUF_SIZE ? MAX_BUF_SIZE : dim_size - offset;
      size_t chunk_el = chunk_size / dtype_size;
      naive_all_gather<STATE_GROUP>(
          ctx,
          result_ptr + i * dim_size * ctx->group_size + offset,
          data_ptr + i * dim_size + offset,
          dim_size,
          chunk_size,
          chunk_el);
    }
  }
  return result;
}
template torch::Tensor& all_gather<STATE_GROUP_ALL_GATHER>(torch::Tensor&, torch::Tensor&, int, size_t, int, int64_t);
template torch::Tensor&
all_gather<STATE_GROUP_ALL_GATHER_INTO_TENSOR>(torch::Tensor&, torch::Tensor&, int, size_t, int, int64_t);
void naive_reduce_scatter(
    struct shm_context* ctx,
    char* output_ptr,
    char* data_ptr,
    c10::ScalarType scalar_type,
    size_t chunk_n,
    size_t rank_stride_el,
    int element_size) {
  const int state_group = STATE_GROUP_REDUCE_SCATTER;
  int& current_buffer = ctx->reduce_scatter_current_buffer;
  int& state_idx = ctx->reduce_scatter_state_idx;

  enum coll_state copy_current = coll_reduce_scatter_naive__copy_in_done;
  enum coll_state copy_next = coll_alt1_reduce_scatter_naive__copy_in_done;

  switch (state_idx) {
    case 0:
      copy_current = coll_reduce_scatter_naive__copy_in_done;
      copy_next = coll_alt1_reduce_scatter_naive__copy_in_done;
      break;
    case 1:
      copy_current = coll_alt1_reduce_scatter_naive__copy_in_done;
      copy_next = coll_alt2_reduce_scatter_naive__copy_in_done;
      break;
    case 2:
      copy_current = coll_alt2_reduce_scatter_naive__copy_in_done;
      copy_next = coll_reduce_scatter_naive__copy_in_done;
      break;
    default:
      assert(!"Should not get here.");
  }
  state_idx = (state_idx + 1) % 3;

  // Step 1: copy chunk_n elements of every rank's slice into the shared buffer, packed by destination rank
  const size_t piece_bytes = chunk_n * element_size;
  char* local_buffer = ctx->reduce_scatter_buffer[current_buffer][ctx->group_rank];
  if (chunk_n == rank_stride_el) {
    // Single chunk: the packed layout is the contiguous input, so copy it in one pass.
    parallel_memcpy(local_buffer, data_ptr, ctx->group_size * piece_bytes);
  } else {
    for (int r = 0; r < ctx->group_size; r++) {
      parallel_memcpy(local_buffer + r * piece_bytes, data_ptr + r * rank_stride_el * element_size, piece_bytes);
    }
  }
  std::atomic_thread_fence(std::memory_order_release);
  ctx->workspace[ctx->group_rank]->states[state_group] = copy_current;

  // Step 2: wait for all ranks to copy in
  for (int i = 0; i < ctx->group_size; i++) {
    if (i != ctx->group_rank) {
      wait_buffer_state_until_2(ctx, i, copy_current, copy_next, state_group);
    }
  }

  // Step 3: do local reduce on this rank's piece only
  int start_el = chunk_n * ctx->group_rank;

  // each rank reduce its slice of buffer independently so there is no need for
  // synchronization afterward
  reduce_all_buffers(
      start_el,
      chunk_n,
      scalar_type,
      output_ptr - start_el * element_size,
      ctx->reduce_scatter_buffer[current_buffer],
      ctx->group_size);

  // done
  current_buffer = 1 - current_buffer;
}

void reduce_scatter_outer_loop(torch::Tensor& output, torch::Tensor& data, size_t numel, int64_t handle) {
  auto* ctx = get_shm_context(handle);
  TORCH_CHECK(
      static_cast<size_t>(output.numel()) * ctx->group_size == numel,
      "SHM reduce-scatter expects input numel == output numel * group size");
  TORCH_CHECK(output.scalar_type() == data.scalar_type(), "SHM reduce-scatter expects input and output of same dtype");
  TORCH_CHECK(data.is_contiguous() && output.is_contiguous(), "SHM reduce-scatter expects contiguous tensors");

  const size_t element_size = data.element_size();
  const size_t per_rank_el = numel / ctx->group_size;
  // The buffer holds one piece per destination rank, so a chunk is MAX_BUF_SIZE / group_size.
  const size_t max_chunk_n = MAX_BUF_SIZE / (ctx->group_size * element_size);

  for (size_t offset = 0; offset < per_rank_el; offset += max_chunk_n) {
    size_t chunk_n = std::min(max_chunk_n, per_rank_el - offset);
    auto data_ptr = (char*)data.data_ptr() + offset * element_size;
    auto output_ptr = (char*)output.data_ptr() + offset * element_size;

    naive_reduce_scatter(ctx, output_ptr, data_ptr, data.scalar_type(), chunk_n, per_rank_el, element_size);
  }
}

void all_to_all(char* output_ptr, char* input_ptr, size_t data_size, int64_t handle) {
  auto* ctx = get_shm_context(handle);

  TORCH_CHECK(data_size <= MAX_BUF_SIZE, "SHM all-to-all input size exceeds maximum buffer size");
  TORCH_CHECK(data_size % ctx->group_size == 0, "SHM all-to-all input size must be divisible by group size");

  int& current_buffer = ctx->alltoall_current_buffer;
  int& state_idx = ctx->alltoall_state_idx;

  enum coll_state copy_current = coll_allgather_naive__copy_in_done;
  enum coll_state copy_next = coll_alt1_allgather_naive__copy_in_done;

  switch (state_idx) {
    case 0:
      copy_current = coll_allgather_naive__copy_in_done;
      copy_next = coll_alt1_allgather_naive__copy_in_done;
      break;
    case 1:
      copy_current = coll_alt1_allgather_naive__copy_in_done;
      copy_next = coll_alt2_allgather_naive__copy_in_done;
      break;
    case 2:
      copy_current = coll_alt2_allgather_naive__copy_in_done;
      copy_next = coll_allgather_naive__copy_in_done;
      break;
    default:
      assert(!"Should not get here.");
  }

  state_idx = (state_idx + 1) % 3;
  // copy local input to shared buffer
  parallel_memcpy(ctx->alltoall_buffer[current_buffer][ctx->group_rank], input_ptr, data_size);
  std::atomic_thread_fence(std::memory_order_release);
  ctx->workspace[ctx->group_rank]->states[STATE_GROUP_ALL_TO_ALL] = copy_current;

  // wait until all ranks copy the buffer
  for (int i = 0; i < ctx->group_size; i++) {
    if (i != ctx->group_rank) {
      wait_buffer_state_until_2(ctx, i, copy_current, copy_next, STATE_GROUP_ALL_TO_ALL);
    }
  }

  size_t chunk_size = data_size / ctx->group_size;

  // read the chunk addressed to this rank from every source rank
  for (int i = 0; i < ctx->group_size; i++) {
    parallel_memcpy(
        output_ptr + i * chunk_size,
        ctx->alltoall_buffer[current_buffer][i] + ctx->group_rank * chunk_size,
        chunk_size);
  }
  current_buffer = 1 - current_buffer;
}
