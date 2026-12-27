# SPDX-License-Identifier: Apache-2.0
"""
KT Expert Parallelism Wrapper for MoE layers.

This module provides a generic wrapper that enables CPU-GPU expert parallelism
for any MoE quantization method. It coordinates parallel execution of GPU experts
(using any quantization method) and CPU experts (using AMX/AVX instructions).
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.arg_groups.model_override_base import model_config_of
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_schedule,
)
from sglang.srt.utils import get_compiler_backend, is_cuda_alike

if TYPE_CHECKING:
    from sglang.srt.layers.moe import MoeRunnerConfig
    from sglang.srt.layers.moe.kt_adaptive_placement import PlacementEngine
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.server_args import ServerArgs

try:
    from kt_kernel import KTMoEWrapper

    KTRANSFORMERS_AVAILABLE = True
except ImportError:
    KTRANSFORMERS_AVAILABLE = False


@dataclass
class KTConfig:
    """Configuration for KTransformers heterogeneous computing CPU part.

    Args:
        layer_idx: Layer index in the model
        num_gpu_experts: Number of experts to run on GPU
        cpuinfer_threads: Number of CPU inference threads
        threadpool_count: Number of thread pools for CPU computation
        weight_path: Path to CPU quantized weights
        chunked_prefill_size: Chunk size for prefill computation
        method: CPU computation method (e.g., "int4")
        num_layers: Total number of layers in the model (optional)
    """

    layer_idx: int
    num_gpu_experts: int
    cpuinfer_threads: int
    threadpool_count: int
    weight_path: str
    chunked_prefill_size: int
    max_deferred_experts_per_token: int
    method: str
    num_layers: Optional[int] = None


def create_kt_config_from_server_args(
    server_args: "ServerArgs", layer_idx: int
) -> Optional[KTConfig]:
    """Create KTConfig from ServerArgs if KT is configured.

    Args:
        server_args: Global server arguments
        layer_idx: Layer index in the model

    Returns:
        KTConfig if KT is configured, None otherwise
    """
    if get_exec().moe.kt_weight_path is None:
        return None

    num_layers = getattr(
        model_config_of(server_args).hf_config, "num_hidden_layers", None
    )

    return KTConfig(
        layer_idx=layer_idx,
        num_gpu_experts=get_exec().moe.kt_num_gpu_experts,
        cpuinfer_threads=get_exec().moe.kt_cpuinfer,
        threadpool_count=get_exec().moe.kt_threadpool_count,
        weight_path=get_exec().moe.kt_weight_path,
        chunked_prefill_size=get_schedule().chunked_prefill_size,
        method=get_exec().moe.kt_method,
        max_deferred_experts_per_token=get_exec().moe.kt_max_deferred_experts_per_token,
        num_layers=num_layers,
    )


@torch.compile(dynamic=True, backend=get_compiler_backend())
def mask_cpu_expert_ids(topk_ids: torch.Tensor, num_gpu_experts: int) -> torch.Tensor:
    """Mask CPU expert IDs by setting them to -1.

    This function masks expert IDs that should be computed on CPU (IDs >= num_gpu_experts)
    so they won't be computed on GPU. The masked IDs are set to -1, which causes the
    GPU MoE kernel to skip those experts.

    Args:
        topk_ids: Tensor of shape [num_tokens, top_k] containing expert IDs
        num_gpu_experts: Number of experts that should run on GPU (experts 0 to num_gpu_experts-1)

    Returns:
        Modified topk_ids tensor with CPU expert IDs masked as -1
    """
    topk_ids[topk_ids >= num_gpu_experts] = -1
    return topk_ids


def _current_stream_handle(device: torch.device) -> int:
    # kt-kernel orders its CPU work on this raw handle: a sycl::queue* on XPU,
    # a cudaStream_t on CUDA and ROCm.
    stream = torch.get_device_module(device).current_stream(device)
    if device.type == "xpu":
        return stream.sycl_queue
    return stream.cuda_stream


class KTEPWrapperMethod(FusedMoEMethodBase):
    """Wrapper for any MoE quantization method to enable CPU-GPU expert parallelism.

    This wrapper coordinates parallel execution of:
    - GPU experts (0 to num_gpu_experts-1) using any quantization method
    - CPU experts (num_gpu_experts to total_experts-1) using AMX/AVX instructions

    The wrapper implements the submit-compute-sync pattern:
    1. Submit CPU expert computation (non-blocking)
    2. Execute GPU expert computation in parallel
    3. Synchronize and merge CPU+GPU results

    Example:
        # Wrap any GPU method with AMX/AVX CPU expert support
        gpu_method = CompressedTensorsWNA16MoE(quant_config, prefix)
        kt_config = KTConfig(layer_idx=0, num_gpu_experts=4, ...)
        method = KTEPWrapperMethod(gpu_method, kt_config)
    """

    def __init__(
        self,
        gpu_method: FusedMoEMethodBase,
        kt_config: KTConfig,
    ):
        """Initialize the KT EP wrapper.

        Args:
            gpu_method: The quantization method to use for GPU experts
            kt_config: Configuration for KT CPU expert computation
        """
        if not KTRANSFORMERS_AVAILABLE:
            raise ImportError(
                "kt_kernel is not installed. To use KTransformers EP wrapper, please install kt_kernel."
            )

        self.gpu_method = gpu_method
        self.kt_config = kt_config
        self.num_gpu_experts = kt_config.num_gpu_experts
        self.override_num_local_experts = True
        self.gpu_method.num_gpu_experts = self.num_gpu_experts
        self.tp_rank = get_parallel().tp_rank
        # CUDA and HIP graphs record kt-kernel's stream host callbacks; XPU graphs reject SYCL host
        # tasks, so there the hybrid step runs as an eager break of a breakable graph.
        self.host_callbacks_capturable = is_cuda_alike()

        # KT wrapper will be initialized in create_weights
        self.wrapper: Optional[KTMoEWrapper] = None

        # GPU-initiated hand-off (XPU): steps of at most this many tokens use kt-kernel's
        # mailbox; the mailbox is created on the first such step.
        self.gi_max_tokens = envs.SGLANG_KT_GPU_INITIATED_MAX_TOKENS.get()
        self.gi_max_polls = envs.SGLANG_KT_GPU_INITIATED_MAX_POLLS.get()
        self.gi_mailbox: Optional[int] = None

        # Adaptive placement: the CPU holds every expert and a process-wide engine moves
        # experts in and out of the GPU slots (layers/moe/kt_adaptive_placement.py).
        self.placement_enabled = envs.SGLANG_ENABLE_KT_ADAPTIVE_PLACEMENT.get()
        if self.placement_enabled and self.gi_max_tokens > 0:
            raise ValueError(
                "SGLANG_ENABLE_KT_ADAPTIVE_PLACEMENT changes the slot tables from the host "
                "every forward, which a recorded GPU-initiated step would skip; unset "
                "SGLANG_KT_GPU_INITIATED_MAX_TOKENS"
            )
        self.placement: Optional[PlacementEngine] = None

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        """Create weights for both GPU and CPU experts.

        Args:
            layer: The MoE layer module
            num_experts: Total number of experts (GPU + CPU)
            hidden_size: Hidden dimension size
            intermediate_size_per_partition: Intermediate size per TP partition
            params_dtype: Data type for parameters
            **extra_weight_attrs: Additional weight attributes
        """
        self.global_num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size_per_partition = intermediate_size_per_partition

        # Get required parameters from layer object
        # top_k: number of experts selected per token
        num_experts_per_tok = layer.top_k

        # intermediate_size_full: full intermediate size before TP partitioning
        intermediate_size_full = (
            layer.intermediate_size_per_partition * layer.moe_tp_size
        )

        layer_max_deferred = self.kt_config.max_deferred_experts_per_token or 0
        if (
            self.kt_config.max_deferred_experts_per_token is not None
            and self.kt_config.num_layers is not None
            and self.kt_config.layer_idx == self.kt_config.num_layers - 1
        ):
            layer_max_deferred = 0

        # 1. Create weights for GPU experts using the wrapped method
        # GPU experts: 0 to num_gpu_experts-1
        self.gpu_method.create_weights(
            layer=layer,
            num_experts=self.num_gpu_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=params_dtype,
            **extra_weight_attrs,
        )

        # 2. Initialize KT wrapper for CPU experts
        # CPU experts: num_gpu_experts to num_experts-1
        if self.tp_rank == 0:
            # True for the experts the GPU computes. With adaptive placement the CPU holds
            # every expert and is handed -1 for the pairs the GPU computes.
            gpu_experts_mask = torch.zeros(num_experts, dtype=torch.bool)
            if not self.placement_enabled:
                gpu_experts_mask[: self.num_gpu_experts] = True
            self.wrapper = KTMoEWrapper(
                layer_idx=self.kt_config.layer_idx,
                num_experts=num_experts,
                num_experts_per_tok=num_experts_per_tok,
                hidden_size=hidden_size,
                moe_intermediate_size=intermediate_size_full,
                gpu_experts_mask=gpu_experts_mask,
                cpuinfer_threads=self.kt_config.cpuinfer_threads,
                threadpool_count=self.kt_config.threadpool_count,
                weight_path=self.kt_config.weight_path,
                chunked_prefill_size=self.kt_config.chunked_prefill_size,
                method=self.kt_config.method,
                max_deferred_experts_per_token=layer_max_deferred,
            )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Process weights after loading from checkpoint.

        Args:
            layer: The MoE layer module
        """
        # 1. Process GPU weights
        if hasattr(self.gpu_method, "process_weights_after_loading"):
            self.gpu_method.process_weights_after_loading(layer)

        # 2. Load CPU weights using KT wrapper
        if self.tp_rank == 0 and self.wrapper is not None:
            current_platform.synchronize()

            # Get expert location metadata for CPU expert mapping
            from sglang.srt.eplb.expert_location import (
                get_global_expert_location_metadata,
            )

            physical_to_logical_map_cpu = (
                get_global_expert_location_metadata()
                .physical_to_logical_map_cpu[self.kt_config.layer_idx]
                .contiguous()
            )
            self.wrapper.load_weights(physical_to_logical_map_cpu)

        # Every TP rank holds its shard of the GPU slots and its own slot tables.
        if self.placement_enabled:
            self.placement = self._register_placement(layer)

    def _register_placement(self, layer: torch.nn.Module) -> "PlacementEngine":
        from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
        from sglang.srt.layers.moe.kt_adaptive_placement import get_engine
        from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod

        if not isinstance(self.gpu_method, UnquantizedFusedMoEMethod):
            raise ValueError(
                "KT adaptive placement copies unquantized expert weights into the GPU slots; "
                f"the GPU experts use {type(self.gpu_method).__name__}"
            )
        if layer.moe_ep_size != 1:
            raise ValueError("KT adaptive placement does not support --ep-size > 1")
        physical_to_logical = (
            get_global_expert_location_metadata()
            .physical_to_logical_map_cpu[self.kt_config.layer_idx]
            .tolist()
        )
        if physical_to_logical != list(range(len(physical_to_logical))):
            raise ValueError(
                "KT adaptive placement needs the trivial expert location "
                "(no --init-expert-location)"
            )
        engine = get_engine(model_dir=self.kt_config.weight_path)
        engine.register_layer(
            layer=self.kt_config.layer_idx,
            w13=layer.w13_weight.data,
            w2=layer.w2_weight.data,
            num_experts=self.global_num_experts,
        )
        return engine

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: "MoeRunnerConfig"
    ):
        """Create MoE runner for computation.

        Args:
            layer: The MoE layer module
            moe_runner_config: Configuration for MoE runner
        """
        self.moe_runner_config = moe_runner_config
        if self.override_num_local_experts:
            moe_runner_config.num_local_experts = self.num_gpu_experts
        # Delegate to GPU method to create its runner
        self.gpu_method.create_moe_runner(layer, moe_runner_config)

    def get_moe_runner_backend(self, layer):
        return self.gpu_method.get_moe_runner_backend(layer)

    def get_moe_routing_method_type(self, layer, requested_method):
        return self.gpu_method.get_moe_routing_method_type(layer, requested_method)

    def submit(
        self,
        layer: torch.nn.Module,
        dispatch_output: "StandardDispatchOutput",
    ) -> None:
        """Submit CPU expert computation asynchronously (non-blocking).

        This method submits the CPU expert computation to AMX/AVX without waiting
        for completion, allowing GPU computation to proceed in parallel.

        Args:
            layer: The MoE layer module
            dispatch_output: Dispatched tokens and routing information
        """
        assert self.moe_runner_config.activation == "silu", (
            "Only SiLU activation is supported."
        )

        if self.tp_rank != 0 or self.wrapper is None:
            return

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        topk_weights, topk_ids, _ = topk_output

        # Submit forward task to CPU (non-blocking)
        self.wrapper.submit_forward(
            x, topk_ids, topk_weights, _current_stream_handle(x.device)
        )

    def sync(self, x: torch.Tensor) -> torch.Tensor:
        """Synchronize and retrieve CPU expert computation results.

        This method waits for the CPU computation to complete and returns the results.

        Args:
            x: Reference tensor for shape and device information

        Returns:
            CPU expert computation results
        """
        if self.tp_rank != 0 or self.wrapper is None:
            return torch.zeros_like(x)

        # Wait for CPU computation and retrieve results
        return self.wrapper.sync_forward(x, _current_stream_handle(x.device))

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: "StandardDispatchOutput",
    ) -> "CombineInput":
        """Execute hybrid CPU+GPU MoE forward pass with parallelism.

        This is the main computation method that coordinates:
        1. Submit CPU expert computation (non-blocking)
        2. Execute GPU expert computation in parallel
        3. Synchronize CPU results and merge with GPU results

        Args:
            layer: The MoE layer module
            dispatch_output: Dispatched tokens and routing information

        Returns:
            Combined computation results from CPU and GPU experts
        """
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
        from sglang.srt.layers.moe.topk import TopKOutputChecker

        if TopKOutputChecker.format_is_bypassed(dispatch_output.topk_output):
            dispatch_output = dispatch_output._replace(
                topk_output=dispatch_output.topk_output.to_standard()
            )

        if self._use_gpu_initiated(dispatch_output):
            # Plain queue work: records into full and breakable graphs alike.
            return StandardCombineInput(
                hidden_states=self._forward_gpu_initiated(layer, dispatch_output)
            )

        # The placement engine's routing is host work too, so it also needs the eager break.
        if is_in_breakable_cuda_graph() and (
            not self.host_callbacks_capturable or self.placement is not None
        ):
            assert (
                dispatch_output.hidden_states_scale is None
                and dispatch_output.hidden_states_pre_quant is None
            ), "KT EP: breakable graphs need unquantized MoE inputs"
            topk_output = dispatch_output.topk_output
            out = torch.empty_like(dispatch_output.hidden_states)
            self._run_eager_into(
                layer,
                dispatch_output.hidden_states,
                topk_output.topk_weights,
                topk_output.topk_ids,
                topk_output.router_logits,
                out,
            )
            return StandardCombineInput(hidden_states=out)

        return StandardCombineInput(
            hidden_states=self._forward_hybrid(layer, dispatch_output)
        )

    def _run_eager_into_impl(
        self, layer, hidden_states, topk_weights, topk_ids, router_logits, out
    ) -> None:
        # A break replays with the flat tensors it was captured with; rebuild the dispatch
        # output from them and fill the captured output buffer in place.
        from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        dispatch_output = StandardDispatchOutput(
            hidden_states=hidden_states,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                router_logits=router_logits,
            ),
        )
        out.copy_(self._forward_hybrid(layer, dispatch_output))

    _run_eager_into = eager_on_graph(True)(_run_eager_into_impl)

    def _forward_hybrid(
        self, layer: torch.nn.Module, dispatch_output: "StandardDispatchOutput"
    ) -> torch.Tensor:
        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output

        if self.placement is not None:
            # One read of the layer's slot table gives both sides their ids: GPU slot ids,
            # and expert ids for the CPU, each -1 where the other side computes the pair.
            masked_topk_ids, cpu_topk_ids = self.placement.route(
                self.kt_config.layer_idx, topk_output.topk_ids
            )
            if self.tp_rank == 0:
                self.submit(
                    layer,
                    dispatch_output._replace(
                        topk_output=topk_output._replace(topk_ids=cpu_topk_ids)
                    ),
                )
        else:
            # Step 1: Submit CPU expert computation (non-blocking)
            if self.tp_rank == 0:
                self.submit(layer, dispatch_output)

            # Step 2: Prepare GPU computation by masking CPU expert IDs
            # CPU expert IDs (>= num_gpu_experts) are set to -1 so GPU kernel skips them
            topk_ids = topk_output.topk_ids
            masked_topk_ids = mask_cpu_expert_ids(topk_ids, self.num_gpu_experts)

        # Create modified dispatch output for GPU computation
        masked_topk_output = topk_output._replace(topk_ids=masked_topk_ids)
        masked_dispatch_output = dispatch_output._replace(
            topk_output=masked_topk_output
        )

        # Step 3: Execute GPU expert computation (any quantization method)
        # This runs in parallel with CPU computation
        gpu_combine_input = self.gpu_method.apply(layer, masked_dispatch_output)

        # Step 4: Synchronize CPU results and merge with GPU results
        output = gpu_combine_input.hidden_states
        if self.tp_rank == 0:
            cpu_output = self.sync(x)
            output = output + cpu_output
        return output

    def _use_gpu_initiated(self, dispatch_output: "StandardDispatchOutput") -> bool:
        x = dispatch_output.hidden_states
        return (
            self.gi_max_tokens > 0
            and self.tp_rank == 0
            and self.wrapper is not None
            and x.device.type == "xpu"
            and x.dtype == torch.bfloat16
            and dispatch_output.hidden_states_scale is None
            and dispatch_output.hidden_states_pre_quant is None
            and x.numel() // x.shape[-1] <= self.gi_max_tokens
        )

    def _forward_gpu_initiated(
        self, layer: torch.nn.Module, dispatch_output: "StandardDispatchOutput"
    ) -> torch.Tensor:
        # GPU kernels hand the CPU experts over and collect their output through a mailbox
        # in host memory, served by a kt-kernel CPU thread. There is no host callback, event
        # or copy command, so the step is plain queue work and records into a full graph.
        from kt_kernel import kt_xpu_mailbox

        x = dispatch_output.hidden_states.contiguous()
        topk_output = dispatch_output.topk_output
        topk_ids = topk_output.topk_ids.contiguous()
        topk_weights = topk_output.topk_weights.to(torch.float32).contiguous()
        num_tokens = x.numel() // x.shape[-1]
        queue = _current_stream_handle(x.device)
        if self.gi_mailbox is None:
            self.gi_mailbox = kt_xpu_mailbox.create(
                queue, self.gi_max_tokens, x.shape[-1], topk_ids.shape[-1]
            )
            kt_xpu_mailbox.register_layer(
                self.gi_mailbox,
                self.kt_config.layer_idx,
                *self.wrapper.moe.forward_entry(),
            )

        # The dispatch kernel copies the ids before mask_cpu_expert_ids rewrites them in
        # place: both run in order on the same queue.
        assert topk_ids.dtype in (torch.int32, torch.int64)
        kt_xpu_mailbox.dispatch(
            queue,
            self.gi_mailbox,
            self.kt_config.layer_idx,
            x.data_ptr(),
            topk_ids.data_ptr(),
            8 * topk_ids.element_size(),
            topk_weights.data_ptr(),
            num_tokens,
        )

        masked_topk_ids = mask_cpu_expert_ids(topk_ids, self.num_gpu_experts)
        masked_dispatch_output = dispatch_output._replace(
            hidden_states=x,
            topk_output=topk_output._replace(topk_ids=masked_topk_ids),
        )
        output = self.gpu_method.apply(layer, masked_dispatch_output).hidden_states
        if output.dtype != torch.bfloat16 or not output.is_contiguous():
            output = output.to(torch.bfloat16).contiguous()

        # Waits (bounded) for the CPU experts and adds their output in place.
        kt_xpu_mailbox.combine(
            queue, self.gi_mailbox, output.data_ptr(), num_tokens, self.gi_max_polls
        )
        return output

    def __getattr__(self, name: str):
        """Delegate attribute access to the wrapped GPU method.

        This allows the wrapper to transparently expose attributes and methods
        from the wrapped GPU quantization method.

        Args:
            name: Attribute name

        Returns:
            Attribute value from gpu_method
        """
        # Avoid infinite recursion for internal attributes
        if name in ("gpu_method", "wrapper", "kt_config"):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )

        return getattr(self.gpu_method, name)
