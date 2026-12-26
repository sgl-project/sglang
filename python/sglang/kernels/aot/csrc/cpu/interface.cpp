#include <torch/all.h>

#include "shm.h"

// Communication settings
static int world_rank = -1;
static int world_size = -1;

static bool is_initialized = false;

static bool all_ranks_local_p = false;

void initialize(int64_t size, int64_t rank) {
  if (is_initialized) {
    return;
  }

  // Check whether all ranks is on the same physical machine.
  // If true, we will use an SHM based low latency allreduce

  auto ls_string = std::getenv("LOCAL_SIZE");
  int ls = 0;
  if (ls_string != NULL) {
    ls = std::stoi(std::getenv("LOCAL_SIZE"));
  }

  if (size >= 1 && size == ls) {
    all_ranks_local_p = true;
  }

  world_size = size;
  world_rank = rank;
  is_initialized = true;

  const char* addr_string = std::getenv("MASTER_ADDR");
  if (addr_string == NULL) {
    addr_string = "";
  }
  const char* port_string = std::getenv("MASTER_PORT");
  if (port_string == NULL) {
    port_string = "";
  }

  if (all_ranks_local_p) {
    shm_default_initialize(size, rank, addr_string, port_string);
  }
}

void shm_allreduce(torch::Tensor& data, int64_t op, int64_t handle) {
  TORCH_CHECK(op == c10d::ReduceOp::SUM, "Only torch.distributed.ReduceOp.SUM is supported");

  auto numel = data.numel();
  int data_size = numel * data.element_size();

  all_reduce_outer_loop(data, numel, data_size, handle);
}

torch::Tensor shm_allgather(torch::Tensor& data, int64_t dim, int64_t handle) {
  auto numel = data.numel();
  int data_size = numel * data.element_size();
  if (dim < 0) {
    dim += data.dim();
  }
  int64_t group_size = handle == -1 ? world_size : shm_get_group_size(handle);
  std::vector<int64_t> result_shape = data.sizes().vec();
  result_shape[dim] *= group_size;
  torch::Tensor result_tensor = torch::empty(result_shape, data.options());
  return all_gather<STATE_GROUP_ALL_GATHER>(result_tensor, data, dim, numel, data_size, handle);
}

void shm_allgather_into_tensor(torch::Tensor& output_tensor, torch::Tensor& data, int64_t handle) {
  auto numel = data.numel();
  TORCH_CHECK(
      output_tensor.numel() == numel * shm_get_group_size(handle),
      "SHM all-gather expects output numel == input numel * group size");
  TORCH_CHECK(
      output_tensor.scalar_type() == data.scalar_type(), "SHM all-gather expects input and output of same dtype");
  TORCH_CHECK(data.is_contiguous() && output_tensor.is_contiguous(), "SHM all-gather expects contiguous tensors");

  int data_size = numel * data.element_size();
  int64_t dim = 0;
  all_gather<STATE_GROUP_ALL_GATHER_INTO_TENSOR>(output_tensor, data, dim, numel, data_size, handle);
}

void shm_reduce_scatter_tensor(at::Tensor& output_tensor, at::Tensor& data, int64_t op, int64_t handle) {
  TORCH_CHECK(op == c10d::ReduceOp::SUM, "Only torch.distributed.ReduceOp.SUM is supported");

  reduce_scatter_outer_loop(output_tensor, data, data.numel(), handle);
}

void shm_alltoall(torch::Tensor& output_tensor, torch::Tensor& input_tensor, int64_t handle) {
  TORCH_CHECK(output_tensor.numel() == input_tensor.numel(), "SHM all-to-all expects output numel == input numel");
  TORCH_CHECK(
      output_tensor.scalar_type() == input_tensor.scalar_type(),
      "SHM all-to-all expects input and output of same dtype");
  TORCH_CHECK(
      input_tensor.is_contiguous() && output_tensor.is_contiguous(), "SHM all-to-all expects contiguous tensors");

  size_t data_size = input_tensor.numel() * input_tensor.element_size();
  all_to_all(
      static_cast<char*>(output_tensor.data_ptr()), static_cast<char*>(input_tensor.data_ptr()), data_size, handle);
}
