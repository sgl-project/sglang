"""
Benchmark the latency of running a single static batch without a server.

This script does not launch a server and uses the low-level APIs.
It accepts server arguments (the same as launch_server.py) and benchmark arguments (e.g., batch size, input lengths).

# Usage (latency test)
## one batch with a different input length for each request:
python -m sglang.benchmark.model_batch --model-path meta-llama/Meta-Llama-3-8B-Instruct --batch-size 4 --skewed-input-lens 128 512 1024 2048
## with dummy weights:
python -m sglang.benchmark.model_batch --model-path meta-llama/Meta-Llama-3-8B-Instruct --load-format dummy
## sweep through multiple data points and store (append) the results in a jsonl file:
python -m sglang.benchmark.model_batch --model-path meta-llama/Meta-Llama-3-8B-Instruct --batch-size 1 12 14 --input-len 256 512 --output-len 32 256 --run-name test_run
## run with profiling:
python -m sglang.benchmark.model_batch --model-path meta-llama/Meta-Llama-3-8B-Instruct --batch-size 1 12 14 --input-len 256 512 --profile
## run with profiling to custom directory:
export SGLANG_TORCH_PROFILER_DIR=/root/sglang/profile_log
python -m sglang.benchmark.model_batch --model-path meta-llama/Meta-Llama-3-8B-Instruct --batch-size 1 --input-len 256 --profile
## run with CUDA profiler (nsys):
nsys profile --force-overwrite=true -o model_batch python -m sglang.benchmark.model_batch --model-path meta-llama/Meta-Llama-3-8B-Instruct --batch-size 1 --input-len 256 --profile --profile-activities CUDA_PROFILER
# Usage (correctness test):
python -m sglang.benchmark.model_batch --model-path TinyLlama/TinyLlama-1.1B-Chat-v0.4 --correct

## Reference output (of the correctness test above, can be gpu dependent):
input_ids=[[1, 450, 7483, 310, 3444, 338], [1, 450, 7483, 310, 278, 3303, 13187, 290, 338], [1, 20628, 338, 263, 6575, 1460, 2462, 322, 306, 763]]

prefill logits (first half): tensor([[-10.0312,  -9.5000,   0.8931,  ...,  -4.9414,  -3.2422,  -3.3633],
        [-10.0312,  -9.5000,   0.8931,  ...,  -4.9414,  -3.2422,  -3.3633],
        [ -9.1875, -10.2500,   2.7129,  ...,  -4.3359,  -4.0664,  -4.1328]],
       device='cuda:0')

prefill logits (final): tensor([[-8.3125, -7.1172,  3.3457,  ..., -4.9570, -4.1328, -3.4141],
        [-8.9141, -9.0156,  4.1445,  ..., -4.9922, -4.4961, -4.0781],
        [-9.6328, -9.0547,  4.0195,  ..., -5.3047, -4.7148, -4.4570]],
       device='cuda:0')

========== Prompt 0 ==========
<s> The capital of France is Paris.
The capital of the United States is Washington, D.C.


========== Prompt 1 ==========
<s> The capital of the United Kindom is London.
The capital of the United Kingdom is London.
The capital of the

========== Prompt 2 ==========
<s> Today is a sunny day and I like to go for a walk in the park.
I'm going to the park
"""

import argparse
import contextlib
import copy
import dataclasses
import itertools
import json
import logging
import multiprocessing
import os
import time
from array import array
from types import SimpleNamespace
from typing import Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist

from sglang.benchmark.options import PROFILE_ACTIVITIES, BatchRunArgs
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution, resolution_result
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.configs.model_execution import (
    ModelRole,
    model_role_scope,
    resolve_model_execution_configs,
)
from sglang.srt.distributed import bootstrap
from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
)
from sglang.srt.entrypoints.engine import _set_envs_and_config
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.mlx.runtime import use_mlx
from sglang.srt.hf_transformers import get_tokenizer
from sglang.srt.layers.dp_attention import require_mlp_sync, require_mlp_tp_gather
from sglang.srt.layers.moe import initialize_moe_config
from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
from sglang.srt.layers.quantization.unquant import initialize_bf16_gemm_config
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.dp_attn import prepare_mlp_sync_batch_raw
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.model_executor.cuda_graph_config import (
    CudaGraphConfig,
    Phase,
    cuda_graph_fully_disabled,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import (
    SpawnRanks,
    get_device,
    get_model,
    get_schedule,
    install_model_execution_configs,
    publish,
    spawn_world_rank,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import (
    configure_logger,
    get_bool_env_var,
    kill_process_tree,
    maybe_reindex_device_id,
    set_gpu_proc_affinity,
    suppress_other_loggers,
)

# Selects the benchmarked model for the rest of the process, once loaded.
_SERVED_MODEL_SCOPE = contextlib.ExitStack()


def _init_process_global_configs() -> None:
    """Process-global config both benchmark modes need before the model loads.

    The Mamba SSU backend is not here: `load_model` installs it for the models
    that have one.
    """
    initialize_moe_config()
    initialize_fp8_gemm_config()
    initialize_bf16_gemm_config()
    initialize_fp4_gemm_config()


def _should_profile_rank(profile: bool, profile_activities, tp_rank: int) -> bool:
    """Return True if this TP rank should run start_profile/stop_profile."""
    if not profile:
        return False
    if tp_rank == 0:
        return True
    from sglang.srt.observability.roctx_profiler import uses_roctx_profiler

    return uses_roctx_profiler(profile_activities)


def start_profile(
    profile_activities,
    profile_record_shapes=False,
    rank_print=print,
    trace_filename=None,
):
    """
    Abstracted function to start profiling based on profile_activities.
    Returns profiler object (or None).
    """
    if use_mlx():
        import mlx.core as mx

        if trace_filename:
            mlx_trace_filename = trace_filename.replace(".trace.json.gz", ".gputrace")
            mx.metal.start_capture(mlx_trace_filename)
            rank_print(f"MLX Metal capture started directly to {mlx_trace_filename}")
        return "mlx"

    if "ROCPROF" in profile_activities:
        from sglang.srt.observability.roctx_profiler import roctx_profiler_resume

        try:
            roctx_profiler_resume(0)
            rank_print(
                "ROCPROF started (rocprofv3 --selected-regions will begin capturing)"
            )
            return "rocprof"
        except Exception as e:
            logging.error(f"Failed to start ROCPROF: {e}")
            return None

    if "CUDA_PROFILER" in profile_activities:
        from sglang.srt.observability.roctx_profiler import start_native_profiler

        try:
            start_native_profiler(first_rank_in_node=True)
            rank_print("CUDA Profiler started (nsys/rocprofv3 will begin capturing)")
            return "cuda_profiler"
        except Exception as e:
            logging.error(f"Failed to start CUDA profiler: {e}")
            return None
    else:
        activities = []
        if "CPU" in profile_activities:
            activities.append(torch.profiler.ProfilerActivity.CPU)
        if "GPU" in profile_activities:
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        if "XPU" in profile_activities:
            activities.append(torch.profiler.ProfilerActivity.XPU)
        if "MLU" in profile_activities:
            activities.append(torch.profiler.ProfilerActivity.MLU)
        if activities:
            profiler = torch.profiler.profile(
                activities=activities,
                with_stack=True,
                record_shapes=profile_record_shapes,
            )
            profiler.start()
            return profiler
        return None


def stop_profile(
    profiler,
    profile_activities,
    *,
    trace_filename,
    stage,
    rank_print=print,
):
    """
    Abstracted function to stop profiling based on profile_activities.
    Saves trace results and prints completion messages.
    """
    if profiler == "mlx":
        import mlx.core as mx

        mx.metal.stop_capture()

        # Change SGLang's default torch extension to Apple's .gputrace extension
        mlx_trace_filename = trace_filename.replace(".trace.json.gz", ".gputrace")
        rank_print(f"MLX Metal gputrace for {stage} saved to {mlx_trace_filename}")
        return

    native_stopped = False
    if profiler == "rocprof":
        from sglang.srt.observability.roctx_profiler import roctx_profiler_pause

        try:
            roctx_profiler_pause(0)
            native_stopped = True
            rank_print("ROCPROF stopped (rocprofv3 --selected-regions paused)")
        except Exception as e:
            logging.error(f"Failed to stop ROCPROF: {e}")
    elif profiler == "cuda_profiler":
        from sglang.srt.observability.roctx_profiler import stop_native_profiler

        try:
            stop_native_profiler(first_rank_in_node=True)
            native_stopped = True
            rank_print("CUDA Profiler stopped (nsys/rocprofv3 should dump traces)")
        except Exception as e:
            logging.error(f"Failed to stop CUDA profiler: {e}")
    elif profiler is not None:
        profiler.stop()

    if profiler == "rocprof":
        if native_stopped:
            rank_print(f"ROCPROF trace for {stage} completed")
    elif profiler == "cuda_profiler":
        if native_stopped:
            rank_print(f"CUDA profiler trace for {stage} completed")
    elif profiler is not None:
        _save_profile_trace_results(profiler, profile_activities, trace_filename)
        rank_print(f"torch profiler chrome trace for {stage} saved to {trace_filename}")


@dataclasses.dataclass
class ModelBatchArgs(BatchRunArgs):
    prompt_filename: str = ""
    correctness_test: bool = False
    # This is only used for correctness test
    cut_len: int = 4
    log_decode_step: int = 0
    profile: bool = False
    profile_record_shapes: bool = False
    profile_activities: Tuple[str] = ("CPU", "GPU")
    profile_stage: str = "all"
    profile_prefix: str = "profile"
    profile_start_step: Optional[int] = None
    profile_steps: Optional[int] = None
    skewed_input_lens: Optional[Tuple[int, ...]] = None

    def __post_init__(self):
        lens = self.skewed_input_lens
        if lens is None:
            return
        if self.prompt_filename or self.correctness_test:
            raise ValueError("--skewed-input-lens requires synthetic latency inputs")
        if tuple(self.batch_size) != (len(lens),) or not lens or min(lens) <= 0:
            raise ValueError(
                "Provide one positive length per request for one batch size"
            )
        if self.input_len != BatchRunArgs.input_len:
            raise ValueError("Do not combine --input-len with --skewed-input-lens")
        self.skewed_input_lens = tuple(lens)

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser):
        super().add_cli_args(parser)
        parser.add_argument(
            "--skewed-input-lens",
            type=int,
            nargs="+",
            help="Synthetic lengths in request order for a single --batch-size. "
            "Omit --input-len. Results report the maximum as input_len and each length in input_lens.",
        )
        parser.add_argument("--prompt-filename", type=str, default=cls.prompt_filename)
        parser.add_argument("--correctness-test", action="store_true")
        parser.add_argument("--cut-len", type=int, default=cls.cut_len)
        parser.add_argument(
            "--log-decode-step",
            type=int,
            default=cls.log_decode_step,
            help="Log decode latency by step, default is set to zero to disable.",
        )
        parser.add_argument("--profile", action="store_true", help="Enable profiling.")
        parser.add_argument(
            "--profile-record-shapes",
            action="store_true",
            help="Record tensor shapes in profiling results.",
        )
        parser.add_argument(
            "--profile-activities",
            type=str,
            nargs="+",
            default=list(cls.profile_activities),
            choices=list(PROFILE_ACTIVITIES),
            help="Profiler activities: CPU, GPU, XPU, MLU, CUDA_PROFILER, ROCPROF. If CPU/GPU/XPU/MLU, use torch profiler. If CUDA_PROFILER/ROCPROF, use native profiler (nsys/rocprofv3).",
        )
        parser.add_argument(
            "--profile-stage",
            type=str,
            default=cls.profile_stage,
            choices=["all", "prefill", "decode"],
            help="Which stage to profile: all, prefill, or decode only.",
        )
        parser.add_argument(
            "--profile-prefix",
            dest="profile_prefix",
            type=str,
            default=cls.profile_prefix,
            help="Prefix of the profiling file names. The full profiling result file(s) be "
            '"[profile_prefix]_batch[batch_size]_input[input_len]_output[output_len].trace.json.gz"',
        )
        parser.add_argument(
            "--profile-start-step",
            type=int,
            default=None,
            help="Decode step at which to start profiling (0-indexed). If not specified, defaults to output_len // 2.",
        )
        parser.add_argument(
            "--profile-steps",
            type=int,
            default=None,
            help="Number of decode steps to profile starting from profile-start-step. If not specified, profiles only one step.",
        )


# The old name, kept for callers outside the repo for one release.
BenchArgs = ModelBatchArgs


def load_model(server_args, port_args, gpu_id, tp_rank):
    cfg = resolving_view(server_args)
    suppress_other_loggers()
    rank_print = print if tp_rank == 0 else lambda *args, **kwargs: None

    model_config = ModelConfig.from_server_args(server_args)
    runner_kwargs = dict(
        model_config=model_config,
        mem_fraction_static=cfg.mem_fraction_static,
        gpu_id=gpu_id,
        nccl_port=port_args.nccl_port,
        server_args=server_args,
    )

    bootstrap.init_parallel_runtime(
        server_args=server_args,
        device=get_device().device,
        dist_port=port_args.nccl_port,
    )
    bootstrap.init_layer_runtime(model_config=model_config)
    # model_batch bypasses the Scheduler, which resolves these per process.
    install_model_execution_configs(
        resolve_model_execution_configs({ModelRole.TARGET: model_config})
    )
    # Its batch preparation around the runner's forwards describes this model.
    _SERVED_MODEL_SCOPE.enter_context(model_role_scope(ModelRole.TARGET))

    _use_mlx = use_mlx()
    if _use_mlx:
        from sglang.srt.hardware_backend.mlx.model_runner_stub import (
            MlxModelRunnerStub,
        )

        model_runner = MlxModelRunnerStub(**runner_kwargs)
    else:
        model_runner = ModelRunner(**runner_kwargs)
        if get_model().is_startup_weight_load_overlap:
            model_runner.start_startup_weight_load()
        from sglang.srt.mem_cache.kv_cache_configurator import (
            allocate_runner_memory_pool,
        )

        model_runner.bind_memory_pool(allocate_runner_memory_pool(model_runner))
        model_runner.init_attention_backends()
        # model_batch bypasses the Scheduler, so the Mamba SSU backend that
        # Scheduler.init_mamba_backend() would set up is never initialized. Do it
        # here (per tp_rank, i.e. per worker process) for mamba/linear-attn models.
        if mambaish_config(model_runner.model_config) is not None:
            from sglang.kernels.ops.mamba.triton_ops import (
                initialize_mamba_selective_state_update_backend,
            )

            initialize_mamba_selective_state_update_backend(server_args)
        model_runner.init_cuda_graphs()
        if get_model().is_startup_weight_load_overlap:
            model_runner.finalize_startup_weight_load()
    rank_print(f"max_total_num_tokens={model_runner.max_total_num_tokens}")
    tokenizer = get_tokenizer(
        cfg.tokenizer_path,
        tokenizer_mode=cfg.tokenizer_mode,
        trust_remote_code=cfg.trust_remote_code,
    )
    if cfg.tp_size > 1:
        dist.barrier()

    if _use_mlx:
        model_runner = _MlxBenchRunner(model_runner, server_args)
    else:
        model_runner = _TorchBenchRunner(model_runner)

    return model_runner, tokenizer


def prepare_inputs_for_correctness_test(bench_args, tokenizer, custom_prompts):
    if custom_prompts:
        custom_input_len = len(custom_prompts)
        bs = bench_args.batch_size[0]
        if custom_input_len > bs:
            logging.warning(
                f"Custom input size ({custom_input_len}) is larger than batch_size ({bs}). "
                f"Using the first {bs} prompts."
            )
            custom_prompts = custom_prompts[:bs]

    prompts = (
        custom_prompts
        if custom_prompts
        else [
            "The capital of France is",
            "The capital of the United Kindom is",
            "Today is a sunny day and I like",
        ]
    )
    input_ids = [tokenizer.encode(p) for p in prompts]
    sampling_params = SamplingParams(
        temperature=0,
        max_new_tokens=bench_args.output_len[0],
    )

    reqs = []
    for i in range(len(prompts)):
        assert len(input_ids[i]) > bench_args.cut_len

        tmp_input_ids = input_ids[i][: bench_args.cut_len]
        req = Req(
            rid=i,
            origin_input_text=prompts[i],
            origin_input_ids=array("q", tmp_input_ids),
            sampling_params=sampling_params,
        )
        req.full_untruncated_fill_ids = req.origin_input_ids
        req.logprob_start_len = -1
        req.extend_end = len(req.origin_input_ids)
        reqs.append(req)

    return input_ids, reqs


def prepare_extend_inputs_for_correctness_test(
    bench_args, input_ids, reqs, model_runner
):
    for i in range(len(reqs)):
        req: Req = reqs[i]
        req.full_untruncated_fill_ids.extend(input_ids[i][bench_args.cut_len :])
        if model_runner is not None:
            # The cut prefix is already in the request's row from the first extend.
            req.prefix_len = bench_args.cut_len
            req.logprob_start_len = -1
        req.extend_end = len(req.full_untruncated_fill_ids)
    return reqs


def prepare_synthetic_inputs_for_latency_test(
    batch_size,
    input_len,
    custom_inputs=None,
    output_len=ModelBatchArgs.output_len[0],
    skewed_input_lens=None,
):
    if skewed_input_lens is not None:
        custom_inputs = [
            np.random.randint(0, 10000, length, dtype=np.int32)
            for length in skewed_input_lens
        ]
    input_ids = (
        custom_inputs
        if custom_inputs
        else np.random.randint(0, 10000, (batch_size, input_len), dtype=np.int32)
    )
    sampling_params = SamplingParams(
        temperature=0,
        max_new_tokens=output_len,
    )

    reqs = []
    for i in range(len(input_ids)):
        req = Req(
            rid=i,
            origin_input_text="",
            origin_input_ids=array("q", input_ids[i]),
            sampling_params=sampling_params,
        )
        req.full_untruncated_fill_ids = req.origin_input_ids
        req.logprob_start_len = -1
        req.extend_end = len(req.origin_input_ids)
        reqs.append(req)

    return reqs


class TreeCacheNamespace(SimpleNamespace):
    def supports_swa(self) -> bool:
        return False

    def supports_mamba(self) -> bool:
        return False

    def supports_prefix_sharing(self) -> bool:
        return True

    def evict(self, params: EvictParams):
        pass

    def maybe_hand_to_session(self, req):
        pass


@torch.no_grad
def extend(reqs, model_runner):
    # Create dummy tree_cache for benchmarks (no prefix caching, just allocation)
    dummy_tree_cache = TreeCacheNamespace(
        page_size=get_schedule().page_size,
        device=model_runner.device,
        req_to_token_pool=model_runner.req_to_token_pool,
        token_to_kv_pool_allocator=model_runner.token_to_kv_pool_allocator,
    )

    batch = ScheduleBatch.init_new(
        reqs=reqs,
        req_to_token_pool=model_runner.req_to_token_pool,
        token_to_kv_pool_allocator=model_runner.token_to_kv_pool_allocator,
        tree_cache=dummy_tree_cache,
        model_config=model_runner.model_config,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        device=model_runner.device,
    )
    batch.prepare_for_extend()
    model_runner.sampling_params_pool.write(reqs)
    _set_sampling_launch_state(batch, model_runner)
    _maybe_prepare_mlp_sync_batch(batch, model_runner)
    if batch.input_ids is None and batch.prefill_input_ids_cpu is not None:
        batch.input_ids = batch.prefill_input_ids_cpu.to(
            batch.device, non_blocking=True
        )
        batch.prefill_input_ids_cpu = None

    forward_batch = ForwardBatch.init_new(
        batch,
        model_runner,
        return_hidden_states_before_norm=False,
    )
    logits_output = model_runner.forward(forward_batch).logits_output
    next_token_ids = model_runner.sample(logits_output, forward_batch)
    return next_token_ids, logits_output.next_token_logits, batch


@torch.no_grad
def decode(input_token_ids, batch, model_runner):
    batch.input_ids = input_token_ids.to(torch.int64)
    batch.prepare_for_decode()
    _set_sampling_launch_state(batch, model_runner)
    _maybe_prepare_mlp_sync_batch(batch, model_runner)
    forward_batch = ForwardBatch.init_new(
        batch,
        model_runner,
        return_hidden_states_before_norm=False,
    )
    logits_output = model_runner.forward(forward_batch).logits_output
    next_token_ids = model_runner.sample(logits_output, forward_batch)
    return next_token_ids, logits_output.next_token_logits


def _set_sampling_launch_state(batch: ScheduleBatch, model_runner):
    """As the scheduler does at each launch."""
    batch.sampling_info = model_runner.sampling_params_pool.gather(
        batch.reqs,
        batch.req_pool_indices,
        batch.req_pool_indices_cpu,
        num_prefill_rows=batch.num_prefill_rows(),
    )


def _maybe_prepare_mlp_sync_batch(batch: ScheduleBatch, model_runner):
    if require_mlp_sync():
        prepare_mlp_sync_batch_raw(
            batch,
            model_runner=model_runner,
            get_idle_batch=None,
            disable_cuda_graph=cuda_graph_fully_disabled(),
            require_mlp_tp_gather=require_mlp_tp_gather(),
            offload_tags=set(),
        )


class _TorchBenchRunner:
    """Wraps ModelRunner for the standard PyTorch benchmark path."""

    def __init__(self, model_runner):
        self.torch_runner = model_runner

    def clear(self):
        self.torch_runner.req_to_token_pool.clear()
        self.torch_runner.token_to_kv_pool_allocator.clear()

    def extend(self, reqs):
        return extend(reqs, self.torch_runner)

    def decode(self, next_token_ids, batch):
        return decode(next_token_ids, batch, self.torch_runner)

    def cleanup(self, batch):
        pass

    def synchronize(self):
        synchronize(self.torch_runner.device)

    def max_batch_size(self, input_len, output_len):
        return self.torch_runner.max_total_num_tokens // (input_len + output_len)


class _MlxBenchRunner:
    """Wraps MlxModelRunner for the MLX benchmark path."""

    def __init__(self, model_runner, server_args):
        cfg = resolving_view(server_args)
        from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner

        # Radix cache requires the scheduler's allocator/trie; disable in
        # standalone bench mode where no scheduler is present.
        init_kwargs = dict(
            model_path=cfg.model_path,
            trust_remote_code=cfg.trust_remote_code,
            disable_radix_cache=True,
            mem_fraction_static=cfg.mem_fraction_static,
            quantization=cfg.quantization,
        )
        if cfg.max_total_tokens is not None:
            init_kwargs["pool_size"] = cfg.max_total_tokens
        self.mlx_runner = MlxModelRunner(**init_kwargs)
        self.mlx_runner.init_cache_pools(req_to_token_pool=None)
        self.fake_torch_runner = model_runner

    def clear(self):
        self.mlx_runner.clear()

    def extend(self, reqs):
        req_ids = [str(req.rid) for req in reqs]
        results = []
        for rid, req in zip(req_ids, reqs):
            token_ids = [int(t) for t in req.get_fill_ids()]
            next_token = self.mlx_runner.prefill(
                req_id=rid,
                new_token_ids=token_ids,
                full_token_ids=token_ids,
                prefix_slot_ids=[],
                new_slot_ids=[],
                req_pool_idx=0,
            )
            results.append(next_token)
        return torch.tensor(results), None, req_ids

    def decode(self, next_token_ids, req_ids):
        next_token_ids = self.mlx_runner.decode_batch(req_ids)
        return torch.tensor(next_token_ids), None

    def cleanup(self, batch):
        if isinstance(batch, list):
            for req_id in batch:
                self.mlx_runner.remove_request(req_id)

    def synchronize(self):
        pass

    def max_batch_size(self, input_len, output_len):
        return self.fake_torch_runner.max_total_num_tokens // (input_len + output_len)


def _read_prompts_from_file(prompt_file, rank_print):
    """Read custom prompts from the file specified by `--prompt-filename`."""
    if not prompt_file:
        return []
    if not os.path.exists(prompt_file):
        rank_print(
            f"Custom prompt file {prompt_file} not found. Using default inputs..."
        )
        return []
    with open(prompt_file, "r") as pf:
        return pf.readlines()


def _create_torch_profiler_filename(
    profile_prefix, batch_size, input_len, output_len, stage
):
    output_dir = envs.SGLANG_TORCH_PROFILER_DIR.get()
    filename = f"{profile_prefix}_batch{batch_size}_input{input_len}_output{output_len}_{stage}.trace.json.gz"
    return os.path.join(output_dir, filename)


def _save_profile_trace_results(profiler, profile_activities, filename):
    parent_dir = os.path.dirname(os.path.abspath(filename))
    os.makedirs(parent_dir, exist_ok=True)
    profiler.export_chrome_trace(filename)
    if "GPU" in profile_activities:
        sort_by = "self_cuda_time_total"
    elif "XPU" in profile_activities:
        sort_by = "self_xpu_time_total"
    elif "MLU" in profile_activities:
        sort_by = "self_mlu_time_total"
    else:
        sort_by = "self_cpu_time_total"
    print(profiler.key_averages(group_by_input_shape=True).table(sort_by=sort_by))


def _load_rank_model(server_args, port_args, gpu_id, tp_rank, set_cpu_affinity):
    """This rank's model runner, tokenizer and printer, its process set up."""
    # `main` runs a test inline for tp_size == 1 and spawns it per rank otherwise;
    # a spawned child arrives with nothing published.
    publish(
        server_args,
        role="scheduler",
        ranks=SpawnRanks(
            world_rank=spawn_world_rank(server_args, tp_rank=tp_rank, pp_rank=0),
            gpu_id=gpu_id,
        ),
    )
    _init_process_global_configs()

    if set_cpu_affinity:
        set_gpu_proc_affinity(tp_rank)

    # Configure the logger
    configure_logger(server_args, prefix=f" TP{tp_rank}")
    rank_print = print if tp_rank == 0 else lambda *args, **kwargs: None

    # Load the model
    model_runner, tokenizer = load_model(server_args, port_args, gpu_id, tp_rank)
    return model_runner, tokenizer, rank_print


def correctness_test(
    server_args,
    port_args,
    bench_args,
    gpu_id,
    tp_rank,
):
    model_runner, tokenizer, rank_print = _load_rank_model(
        server_args, port_args, gpu_id, tp_rank, set_cpu_affinity=False
    )

    # Prepare inputs
    custom_prompts = _read_prompts_from_file(bench_args.prompt_filename, rank_print)
    input_ids, reqs = prepare_inputs_for_correctness_test(
        bench_args, tokenizer, custom_prompts
    )
    rank_print(f"\n{input_ids=}\n")

    if bench_args.cut_len > 0:
        # Prefill
        next_token_ids, next_token_logits, batch = model_runner.extend(reqs)
        rank_print(f"prefill logits (first half): {next_token_logits} \n")

        # Prepare extend inputs
        torch_runner = (
            model_runner.torch_runner
            if isinstance(model_runner, _TorchBenchRunner)
            else None
        )
        reqs = prepare_extend_inputs_for_correctness_test(
            bench_args, input_ids, reqs, torch_runner
        )

    # Extend (prefill w/ KV cache)
    next_token_ids, next_token_logits, batch = model_runner.extend(reqs)
    rank_print(f"prefill logits (final): {next_token_logits} \n")

    # Decode
    output_ids = [input_ids[i] + [next_token_ids[i]] for i in range(len(input_ids))]
    for _ in range(bench_args.output_len[0] - 1):
        next_token_ids, _ = model_runner.decode(next_token_ids, batch)
        next_token_ids_list = next_token_ids.tolist()
        for i in range(len(reqs)):
            output_ids[i].append(next_token_ids_list[i])

    # Clean up
    model_runner.cleanup(batch)

    # Print output texts
    for i in range(len(reqs)):
        rank_print(f"========== Prompt {i} ==========")
        rank_print(tokenizer.decode(output_ids[i]), "\n")


def synchronize(device):
    torch.get_device_module(device).synchronize()


def latency_test_run_once(
    bench_args,
    model_runner,
    rank_print,
    reqs,
    batch_size,
    input_len,
    output_len,
    profile,
):
    input_lens = None
    if bench_args.skewed_input_lens or bench_args.prompt_filename:
        input_lens = [len(req.origin_input_ids) for req in reqs]
        total_input_tokens = sum(input_lens)
        input_len = max(input_lens)
        # Check the entire batch as one reservation against the token budget.
        fits = (
            model_runner.max_batch_size(total_input_tokens, batch_size * output_len)
            >= 1
        )
    else:
        total_input_tokens = input_len * batch_size
        fits = batch_size <= model_runner.max_batch_size(input_len, output_len)
    if not fits:
        rank_print(
            f"skipping ({batch_size}, {input_len}, {output_len}) due to max batch size limit"
        )
        return

    model_runner.clear()

    measurement_results = {
        "run_name": bench_args.run_name,
        "batch_size": batch_size,
        "input_len": input_len,
        "output_len": output_len,
    }

    if input_lens is not None:
        measurement_results.update(
            input_lens=input_lens, total_input_tokens=total_input_tokens
        )

    tot_latency = 0

    profiler = None
    enable_profile_prefill = profile and bench_args.profile_stage in ["all", "prefill"]
    trace_filename_prefill = None
    if enable_profile_prefill:
        trace_filename_prefill = _create_torch_profiler_filename(
            bench_args.profile_prefix, batch_size, input_len, output_len, "prefill"
        )
        profiler = start_profile(
            bench_args.profile_activities,
            profile_record_shapes=bench_args.profile_record_shapes,
            rank_print=rank_print,
            trace_filename=trace_filename_prefill,  # pass it in here for the MLX path only
        )

    model_runner.synchronize()
    tic = time.perf_counter()
    next_token_ids, _, batch = model_runner.extend(reqs)
    model_runner.synchronize()
    prefill_latency = time.perf_counter() - tic

    if enable_profile_prefill:
        stop_profile(
            profiler,
            bench_args.profile_activities,
            rank_print=rank_print,
            trace_filename=trace_filename_prefill,
            stage="prefill",
        )

    tot_latency += prefill_latency
    throughput = total_input_tokens / prefill_latency
    rank_print(
        f"Prefill. latency: {prefill_latency:6.5f} s, throughput: {throughput:9.2f} token/s"
    )
    measurement_results["prefill_latency"] = prefill_latency
    measurement_results["prefill_throughput"] = throughput

    decode_latencies = []
    # Determine profiling start step and end step
    profile_start = (
        bench_args.profile_start_step
        if bench_args.profile_start_step is not None
        else (output_len // 2)
    )
    profile_end = profile_start + (
        bench_args.profile_steps if bench_args.profile_steps is not None else 1
    )
    enable_profile_decode = profile and bench_args.profile_stage in ["all", "decode"]
    trace_filename_decode = None
    profiler = None
    for i in range(output_len - 1):
        model_runner.synchronize()
        # Start profiler at the specified step
        if enable_profile_decode and i == profile_start:
            trace_filename_decode = _create_torch_profiler_filename(
                bench_args.profile_prefix, batch_size, input_len, output_len, "decode"
            )
            profiler = start_profile(
                bench_args.profile_activities,
                profile_record_shapes=bench_args.profile_record_shapes,
                rank_print=rank_print,
                trace_filename=trace_filename_decode,
            )

        tic = time.perf_counter()
        next_token_ids, _ = model_runner.decode(next_token_ids, batch)
        model_runner.synchronize()
        latency = time.perf_counter() - tic

        # Stop profiler after the specified number of steps
        if enable_profile_decode and profiler is not None and i >= profile_end - 1:
            stop_profile(
                profiler,
                bench_args.profile_activities,
                rank_print=rank_print,
                trace_filename=trace_filename_decode,
                stage="decode",
            )
            profiler = None

        tot_latency += latency
        throughput = batch_size / latency
        decode_latencies.append(latency)
        if i < 5 or (
            bench_args.log_decode_step > 0 and i % bench_args.log_decode_step == 0
        ):
            rank_print(
                f"Decode {i}. Batch size: {batch_size}, latency: {latency:6.5f} s, throughput: {throughput:9.2f} token/s"
            )

    if enable_profile_decode and profiler is not None:
        stop_profile(
            profiler,
            bench_args.profile_activities,
            rank_print=rank_print,
            trace_filename=trace_filename_decode,
            stage="decode",
        )
        profiler = None

    # Record decode timing from 2nd output
    if output_len > 1:
        med_decode_latency = np.median(decode_latencies)
        med_decode_throughput = batch_size / med_decode_latency
        rank_print(
            f"Decode.  median latency: {med_decode_latency:6.5f} s, median throughput: {med_decode_throughput:9.2f} token/s"
        )
        measurement_results["median_decode_latency"] = med_decode_latency
        measurement_results["median_decode_throughput"] = med_decode_throughput

    throughput = (total_input_tokens + output_len * batch_size) / tot_latency
    rank_print(
        f"Total. latency: {tot_latency:6.3f} s, throughput: {throughput:9.2f} token/s"
    )
    measurement_results["total_latency"] = tot_latency
    measurement_results["overall_throughput"] = throughput

    model_runner.cleanup(batch)
    return measurement_results


def latency_test(
    server_args,
    port_args,
    bench_args,
    gpu_id,
    tp_rank,
):
    cfg = resolving_view(server_args)
    model_runner, tokenizer, rank_print = _load_rank_model(
        server_args,
        port_args,
        gpu_id,
        tp_rank,
        set_cpu_affinity=get_bool_env_var("SGLANG_SET_CPU_AFFINITY"),
    )

    # Prepare inputs for warm up
    # Shorter decoding to speed up the warmup.
    warmup_output_len = min(32, bench_args.output_len[0])
    reqs = prepare_synthetic_inputs_for_latency_test(
        bench_args.batch_size[0],
        bench_args.input_len[0],
        output_len=warmup_output_len,
        skewed_input_lens=bench_args.skewed_input_lens,
    )

    # Warm up
    rank_print("Warmup ...")
    latency_test_run_once(
        dataclasses.replace(bench_args, log_decode_step=0),
        model_runner,
        rank_print,
        reqs,
        bench_args.batch_size[0],
        bench_args.input_len[0],
        warmup_output_len,
        profile=False,
    )

    rank_print("Benchmark ...")

    custom_inputs = _read_prompts_from_file(bench_args.prompt_filename, rank_print)
    custom_inputs = [tokenizer.encode(p.strip()) for p in custom_inputs]
    custom_input_len = len(custom_inputs)

    # Run the sweep
    result_list = []
    for bs, il, ol in itertools.product(
        bench_args.batch_size, bench_args.input_len, bench_args.output_len
    ):
        bs_aligned_inputs = []
        if custom_inputs:
            if custom_input_len == bs:
                bs_aligned_inputs = custom_inputs
            elif custom_input_len > bs:
                rank_print(
                    f"Custom input size ({custom_input_len}) is larger than batch_size ({bs}). "
                    f"Using the first {bs} prompts."
                )
                bs_aligned_inputs = copy.deepcopy(custom_inputs[:bs])
            else:
                rank_print(
                    f"Custom input size ({custom_input_len}) is smaller than batch_size ({bs}). "
                    f"Pad to the desired batch_size with the last prompt."
                )
                bs_aligned_inputs = copy.deepcopy(custom_inputs)
                bs_aligned_inputs.extend(
                    [bs_aligned_inputs[-1]] * (bs - custom_input_len)
                )

        reqs = prepare_synthetic_inputs_for_latency_test(
            bs,
            il,
            bs_aligned_inputs,
            output_len=ol,
            skewed_input_lens=bench_args.skewed_input_lens,
        )
        ret = latency_test_run_once(
            bench_args,
            model_runner,
            rank_print,
            reqs,
            bs,
            il,
            ol,
            profile=_should_profile_rank(
                bench_args.profile, bench_args.profile_activities, tp_rank
            ),
        )
        if ret is not None:
            result_list.append(ret)

    # Write results in jsonlines format on rank 0.
    if tp_rank == 0 and bench_args.result_filename:
        with open(bench_args.result_filename, "a") as fout:
            for result in result_list:
                fout.write(json.dumps(result) + "\n")

    if cfg.tp_size > 1:
        destroy_model_parallel()
        destroy_distributed_environment()


def main(server_args, bench_args):
    # The decode phase has to capture the batch sizes this run benchmarks, and
    # the per-phase convenience knob loses to an explicit --cuda-graph-config
    # JSON (resolution applies that last), so the size is merged into that JSON.
    resolved = getattr(server_args, "_resolution_finished", False)
    explicit = (
        resolution_result(server_args, "cuda_graph_config")
        if resolved
        else server_args.cuda_graph_config
    )
    if isinstance(explicit, CudaGraphConfig):
        explicit = explicit.to_dict()
    graph_config = dict(explicit or {})
    decode = dict(graph_config.get(Phase.DECODE) or {})
    decode["max_bs"] = max(bench_args.batch_size)
    graph_config[Phase.DECODE] = decode
    if resolved:
        # A record the caller already resolved: nothing will parse a raw dict
        # again, so the declaration has to be the finished typed config.
        graph_config = CudaGraphConfig.from_dict(graph_config)
    declare_resolution(
        server_args, "benchmark.model_batch", cuda_graph_config=graph_config
    )
    server_args.resolve_once()

    _set_envs_and_config(server_args)

    if bench_args.correctness_test:
        work_func = correctness_test
    else:
        work_func = latency_test

    port_args = PortArgs.init_new(server_args)

    # Calculate local ranks for multi-node setup
    nranks_per_node = server_args.tp_size // server_args.nnodes
    local_rank_start = server_args.node_rank * nranks_per_node
    local_rank_end = local_rank_start + nranks_per_node

    if server_args.tp_size == 1:
        work_func(server_args, port_args, bench_args, 0, 0)
    else:
        workers = []
        for tp_rank in range(local_rank_start, local_rank_end):
            with maybe_reindex_device_id(tp_rank - local_rank_start) as gpu_id:
                proc = multiprocessing.Process(
                    target=work_func,
                    args=(
                        server_args,
                        port_args,
                        bench_args,
                        gpu_id,
                        tp_rank,
                    ),
                )
                proc.start()
                workers.append(proc)

        for proc in workers:
            proc.join()
        for tp_rank, proc in enumerate(workers, start=local_rank_start):
            if proc.exitcode != 0:
                raise RuntimeError(
                    f"Model batch worker on TP rank {tp_rank} exited with code {proc.exitcode}"
                )


def cli_main():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    ModelBatchArgs.add_cli_args(parser)
    args = parser.parse_args()
    server_args = ServerArgs.from_cli_args(args)
    bench_args = ModelBatchArgs.from_cli_args(args)

    logging.basicConfig(
        level=getattr(logging, server_args.log_level.upper()),
        format="%(message)s",
    )

    try:
        main(server_args, bench_args)
    finally:
        if server_args.tp_size != 1:
            kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    cli_main()
