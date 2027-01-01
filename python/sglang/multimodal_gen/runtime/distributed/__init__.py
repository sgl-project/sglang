# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

from sglang.multimodal_gen.runtime.distributed.communication_op import *
from sglang.multimodal_gen.runtime.distributed.group_coordinator import (
    get_local_torch_device,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    cleanup_dist_env_and_memory,
    get_cfg_sequence_parallel_group,
    get_decode_parallel_group_coordinator,
    get_decode_parallel_rank,
    get_decode_parallel_world_size,
    get_dp_group,
    get_dp_rank,
    get_dp_world_size,
    get_encoder_data_parallel_group,
    get_fsdp_device_mesh,
    get_replica_group,
    get_sp_group,
    get_sp_parallel_rank,
    get_sp_world_size,
    get_tp_group,
    get_tp_rank,
    get_tp_sp_group,
    get_tp_world_size,
    get_world_group,
    get_world_rank,
    get_world_size,
    init_distributed_environment,
    initialize_model_parallel,
    maybe_init_distributed_environment_and_model_parallel,
    model_parallel_is_initialized,
    use_sequence_parallel_group,
)
from sglang.multimodal_gen.runtime.distributed.utils import *

# SPDX-License-Identifier: Apache-2.0


__all__ = [
    # Initialization
    "init_distributed_environment",
    "initialize_model_parallel",
    "cleanup_dist_env_and_memory",
    "model_parallel_is_initialized",
    "maybe_init_distributed_environment_and_model_parallel",
    # World group
    "get_world_group",
    "get_world_rank",
    "get_world_size",
    # Data parallel group
    "get_dp_group",
    "get_replica_group",
    "get_encoder_data_parallel_group",
    "get_dp_rank",
    "get_dp_world_size",
    # Sequence parallel group
    "get_sp_group",
    "get_sp_parallel_rank",
    "get_sp_world_size",
    "get_cfg_sequence_parallel_group",
    "use_sequence_parallel_group",
    # FSDP orthogonal device mesh
    "get_fsdp_device_mesh",
    # Tensor parallel group
    "get_tp_group",
    "get_tp_rank",
    "get_tp_world_size",
    "get_tp_sp_group",
    # Decode parallel group
    "get_decode_parallel_group_coordinator",
    "get_decode_parallel_rank",
    "get_decode_parallel_world_size",
    # Get torch device
    "get_local_torch_device",
]
