"""
Benchmark the throughput in the offline mode.
It accepts server arguments (the same as launch_server.py) and benchmark arguments (the same as serving.py).

# Usage
## Sharegpt dataset with default args
python -m sglang.benchmark.offline_throughput --model-path meta-llama/Meta-Llama-3.1-8B-Instruct --num-prompts 10

## Random dataset with default args
python -m sglang.benchmark.offline_throughput --model-path meta-llama/Meta-Llama-3.1-8B-Instruct --dataset-name random --random-input 1024 --random-output 1024

## Random dataset with profiling args
SGLANG_TORCH_PROFILER_DIR=/tmp python -m sglang.benchmark.offline_throughput --model-path meta-llama/Meta-Llama-3.1-8B-Instruct --dataset-name random --random-input 128 --random-output 128 --num-prompts 4 --max-running-requests 4 --profile-steps 3 --profile --profile-activities "CPU" "XPU"
"""

import argparse
import asyncio
import dataclasses
import inspect
import json
import logging
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from sglang.benchmark.datasets import DatasetRow, get_dataset
from sglang.benchmark.datasets.random import sample_random_requests
from sglang.benchmark.utils import get_tokenizer, set_ulimit
from sglang.lang.backend.runtime_endpoint import Runtime
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.environ import envs
from sglang.srt.server_args import ServerArgs


@dataclasses.dataclass
class BenchArgs:
    backend: str = "engine"
    result_filename: str = ""
    dataset_name: str = "sharegpt"
    dataset_path: str = ""
    num_prompts: int = 1000
    sharegpt_output_len: Optional[int] = None
    sharegpt_context_len: Optional[int] = None
    random_input_len: int = 1024
    random_output_len: int = 1024
    random_range_ratio: float = 0.0
    gsp_num_groups: int = 64
    gsp_prompts_per_group: int = 16
    gsp_system_prompt_len: int = 2048
    gsp_question_len: int = 128
    gsp_output_len: int = 256
    seed: int = 42
    disable_ignore_eos: bool = False
    extra_request_body: Optional[str] = None
    apply_chat_template: bool = False
    profile: bool = False
    profile_activities: Tuple[str] = ("CPU", "GPU")
    profile_steps: Optional[int] = None
    skip_warmup: bool = False
    do_not_exit: bool = False
    prompt_suffix: str = ""
    return_logprob: bool = False
    logprob_start_len: int = -1

    @staticmethod
    def add_cli_args(parser: argparse.ArgumentParser):
        parser.add_argument("--backend", type=str, default=BenchArgs.backend)
        parser.add_argument(
            "--result-filename", type=str, default=BenchArgs.result_filename
        )
        parser.add_argument(
            "--dataset-name",
            type=str,
            default="sharegpt",
            choices=["sharegpt", "random", "generated-shared-prefix"],
            help="Name of the dataset to benchmark on.",
        )
        parser.add_argument(
            "--dataset-path", type=str, default="", help="Path to the dataset."
        )
        parser.add_argument(
            "--num-prompts",
            type=int,
            default=BenchArgs.num_prompts,
            help="Number of prompts to process. Default is 1000.",
        )
        parser.add_argument(
            "--sharegpt-output-len",
            type=int,
            default=BenchArgs.sharegpt_output_len,
            help="Output length for each request. Overrides the output length from the ShareGPT dataset.",
        )
        parser.add_argument(
            "--sharegpt-context-len",
            type=int,
            default=BenchArgs.sharegpt_context_len,
            help="The context length of the model for the ShareGPT dataset. Requests longer than the context length will be dropped.",
        )
        parser.add_argument(
            "--random-input-len",
            type=int,
            default=BenchArgs.random_input_len,
            help="Number of input tokens per request, used only for random dataset.",
        )
        parser.add_argument(
            "--random-output-len",
            type=int,
            default=BenchArgs.random_output_len,
            help="Number of output tokens per request, used only for random dataset.",
        )
        parser.add_argument(
            "--random-range-ratio",
            type=float,
            default=BenchArgs.random_range_ratio,
            help="Range of sampled ratio of input/output length, "
            "used only for random dataset.",
        )
        parser.add_argument(
            "--gsp-num-groups",
            type=int,
            default=BenchArgs.gsp_num_groups,
            help="Number of groups with shared prefix, used"
            "only for generate-shared-prefix",
        )
        parser.add_argument(
            "--gsp-prompts-per-group",
            type=int,
            default=BenchArgs.gsp_prompts_per_group,
            help="Number of prompts per group of shared prefix, used"
            "only for generate-shared-prefix",
        )
        parser.add_argument(
            "--gsp-system-prompt-len",
            type=int,
            default=BenchArgs.gsp_system_prompt_len,
            help="System prompt length, usedonly for generate-shared-prefix",
        )
        parser.add_argument(
            "--gsp-question-len",
            type=int,
            default=BenchArgs.gsp_question_len,
            help="Question length, usedonly for generate-shared-prefix",
        )
        parser.add_argument(
            "--gsp-output-len",
            type=int,
            default=BenchArgs.gsp_output_len,
            help="Target length in tokens for outputs in generated-shared-prefix dataset",
        )
        parser.add_argument("--seed", type=int, default=42, help="The random seed.")
        parser.add_argument(
            "--disable-ignore-eos",
            action="store_true",
            help="Disable ignore EOS token",
        )
        parser.add_argument(
            "--extra-request-body",
            metavar='{"key1": "value1", "key2": "value2"}',
            type=str,
            default=BenchArgs.extra_request_body,
            help="Append given JSON object to the request payload. You can use this to specify"
            "additional generate params like sampling params.",
        )
        parser.add_argument(
            "--apply-chat-template",
            action="store_true",
            help="Apply chat template",
        )
        parser.add_argument(
            "--profile",
            action="store_true",
            help="Use Torch Profiler. The endpoint must be launched with "
            "SGLANG_TORCH_PROFILER_DIR to enable profiler.",
        )
        parser.add_argument(
            "--profile-activities",
            type=str,
            nargs="+",
            default=["CPU", "GPU"],
            choices=["CPU", "GPU", "CUDA_PROFILER", "XPU", "MLU"],
            help="Profiler activities: CPU, GPU, XPU, MLU, CUDA_PROFILER. If CPU/GPU/XPU/MLU, use torch profiler. If CUDA_PROFILER, use CUDA profiler.",
        )
        parser.add_argument(
            "--profile-steps",
            type=int,
            default=None,
            help="Number of steps to profile. If not specified, profiles all steps.",
        )
        parser.add_argument(
            "--skip-warmup",
            action="store_true",
            help="Skip the warmup batches.",
        )
        parser.add_argument(
            "--do-not-exit",
            action="store_true",
            help="Do not exit the program. This is useful for nsys profile with --duration and --delay.",
        )
        parser.add_argument(
            "--prompt-suffix",
            type=str,
            default="",
            help="Suffix applied to the end of all user prompts, followed by assistant prompt suffix.",
        )
        parser.add_argument(
            "--return-logprob",
            action="store_true",
            help="Enable returning log probabilities.",
        )
        parser.add_argument(
            "--logprob-start-len",
            type=int,
            default=-1,
            help="Start length for logprob. -1 means only return logprobs for output tokens (default). 0 means return logprobs for all tokens including input.",
        )

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace):
        attrs = [attr.name for attr in dataclasses.fields(cls)]
        return cls(**{attr: getattr(args, attr) for attr in attrs})


def _offline_metrics(backend_name, reqs, outputs, latency, is_embedding):
    if is_embedding:
        if not isinstance(outputs, list) or not outputs or len(outputs) != len(reqs):
            raise ValueError(
                f"Incomplete embedding batch: expected {len(reqs)} results"
            )
        if any(
            row.get("embedding") is None or len(row["embedding"]) == 0
            for row in outputs
        ):
            raise ValueError("Missing or empty embedding in the benchmark response")
        # Count tokens after tokenization, including the encoder's special tokens.
        input_tokens = sum(row["meta_info"]["prompt_tokens"] for row in outputs)
    else:
        input_tokens = sum(r.prompt_len for r in reqs)

    result = {
        "backend": backend_name,
        "successful_requests": len(reqs),
        "total_latency": latency,
        "total_input_tokens": input_tokens,
        "request_throughput": len(reqs) / latency,
        "input_throughput": input_tokens / latency,
    }
    if is_embedding:
        result["task"] = "embedding"
    else:
        output_tokens = sum(row["meta_info"]["completion_tokens"] for row in outputs)
        result.update(
            total_output_tokens=output_tokens,
            output_throughput=output_tokens / latency,
            total_throughput=(input_tokens + output_tokens) / latency,
        )
    return result


def throughput_test_once(
    backend_name: str,
    backend,
    reqs: List[DatasetRow],
    ignore_eos: bool,
    extra_request_body: Dict,
    profile: bool,
    profile_activities=None,
    profile_steps=None,
    return_logprob: bool = False,
    logprob_start_len: int = -1,
    is_embedding: bool = False,
):
    prompt = [r.prompt for r in reqs]
    if is_embedding and return_logprob:
        raise ValueError("Embedding benchmarks do not produce generation logprobs")
    if not is_embedding:
        sampling_params = [
            {
                "temperature": 0,
                "max_new_tokens": r.output_len,
                "ignore_eos": ignore_eos,
                **extra_request_body,
            }
            for r in reqs
        ]

    if profile:
        assert envs.SGLANG_TORCH_PROFILER_DIR.is_set(), (
            "Please set SGLANG_TORCH_PROFILER_DIR."
        )
        os.makedirs(envs.SGLANG_TORCH_PROFILER_DIR.get(), exist_ok=True)
        known_files = None
        backend.start_profile(
            num_steps=profile_steps,
            activities=profile_activities,
        )
        if profile_steps:
            dir = envs.SGLANG_TORCH_PROFILER_DIR.get()
            known_files = set(os.listdir(dir))

    st = time.perf_counter()
    if is_embedding:
        gen_out = backend.encode(prompt=prompt, **extra_request_body)
    else:
        gen_out = backend.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            return_logprob=return_logprob,
            logprob_start_len=logprob_start_len,
        )
    latency = time.perf_counter() - st

    if profile:
        dir = envs.SGLANG_TORCH_PROFILER_DIR.get()
        if not profile_steps:
            known_files = set(os.listdir(dir))
        # With --profile-steps the scheduler auto-stops mid-run after N steps, so
        # a second stop here raises "not in progress"; a run shorter than N steps
        # never hit the target and still needs this explicit stop. Either way we
        # must stop before monitor_trace_file, which loops forever waiting for a
        # trace that would otherwise never be finalized.
        try:
            backend.stop_profile()
        except RuntimeError:
            pass
        monitor_trace_file(known_files, dir)

    if backend_name == "runtime":
        gen_out = json.loads(gen_out)

    result = _offline_metrics(backend_name, reqs, gen_out, latency, is_embedding)
    if not is_embedding:
        server_info = backend.get_server_info()
        if inspect.isawaitable(server_info):
            server_info = asyncio.run(server_info)
        result["last_gen_throughput"] = server_info["internal_states"][0][
            "last_gen_throughput"
        ]
    return result


def monitor_trace_file(known_files, directory, interval=1):
    print(f"Monitoring {directory} for new trace files...")

    while True:
        flag = False
        time.sleep(interval)
        current_files = set(os.listdir(directory))

        new_files = current_files - known_files
        for new_file in new_files:
            new_file_path = os.path.join(directory, new_file)
            print(f"New file detected: {new_file}")

            previous_size = 0
            while True:
                try:
                    current_size = os.path.getsize(new_file_path)
                except FileNotFoundError:
                    print(f"File {new_file} is no longer accessible.")
                    break

                if current_size > previous_size:
                    previous_size = current_size
                else:
                    flag = True
                    break

                time.sleep(interval)
        if flag:
            break


def _create_ray_engine_backend(server_args: ServerArgs):
    """Create a RayEngine inside a Ray actor on a placement group.

    RayEngine requires a placement group, so we launch it inside a Ray actor
    and return a lightweight proxy that forwards calls via ray.get().
    """
    cfg = resolving_view(server_args)
    import ray
    from ray.runtime_env import RuntimeEnv
    from ray.util.placement_group import placement_group
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

    env_vars = {"RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1"}
    if os.environ.get("HF_TOKEN"):
        env_vars["HF_TOKEN"] = os.environ["HF_TOKEN"]
    if not ray.is_initialized():
        ray.init(runtime_env=RuntimeEnv(env_vars=env_vars))

    total_gpus = cfg.tp_size * cfg.pp_size
    pg = placement_group([{"CPU": 1, "GPU": total_gpus}], strategy="STRICT_PACK")
    ray.get(pg.ready())

    @ray.remote
    class _EngineActor:
        def __init__(self, **kwargs):
            from sglang.srt.ray.engine import RayEngine

            self.engine = RayEngine(**kwargs)

        def call(self, method, **kwargs):
            return getattr(self.engine, method)(**kwargs)

    actor = _EngineActor.options(
        num_cpus=1,
        num_gpus=0,
        scheduling_strategy=PlacementGroupSchedulingStrategy(
            placement_group=pg,
            placement_group_bundle_index=0,
        ),
    ).remote(**dict(cfg._raw_input))

    class _Proxy:
        """Forwards method calls to the remote RayEngine actor."""

        def generate(self, **kwargs):
            return ray.get(actor.call.remote("generate", **kwargs))

        def encode(self, **kwargs):
            return ray.get(actor.call.remote("encode", **kwargs))

        def flush_cache(self):
            return ray.get(actor.call.remote("flush_cache"))

        def get_server_info(self, **kwargs):
            return ray.get(actor.call.remote("get_server_info", **kwargs))

        def start_profile(self, **kwargs):
            return ray.get(actor.call.remote("start_profile", **kwargs))

        def stop_profile(self, **kwargs):
            return ray.get(actor.call.remote("stop_profile", **kwargs))

        def shutdown(self):
            try:
                ray.get(actor.call.remote("shutdown"), timeout=60)
            except Exception:
                pass
            try:
                ray.util.remove_placement_group(pg)
            except Exception:
                pass

    return _Proxy()


def throughput_test(
    server_args: ServerArgs,
    bench_args: BenchArgs,
):
    # A programmatic caller may hand over a freshly constructed record, and
    # the backends below read the resolved paths and the raw snapshot.
    cfg = resolving_view(server_args)
    cfg.resolve_once()
    if cfg.is_embedding and bench_args.return_logprob:
        raise ValueError("Embedding benchmarks do not produce generation logprobs")
    if bench_args.backend == "engine":
        if cfg.use_ray:
            backend = _create_ray_engine_backend(server_args)
        else:
            backend = Engine(server_args=server_args)
    elif bench_args.backend == "runtime":
        backend = Runtime(**dict(cfg._raw_input))
    else:
        raise ValueError('Please set backend to either "engine" or "runtime"')

    tokenizer_id = cfg.tokenizer_path or cfg.model_path
    tokenizer = get_tokenizer(tokenizer_id)

    # Set global environments
    set_ulimit()
    random.seed(bench_args.seed)
    np.random.seed(bench_args.seed)

    # Parse args
    extra_request_body = {}
    if bench_args.extra_request_body:
        extra_request_body = json.loads(bench_args.extra_request_body)

    # Read dataset
    input_requests = get_dataset(bench_args, tokenizer)

    if not bench_args.skip_warmup:
        if cfg.is_embedding:
            warmup_requests = input_requests[:16]
        else:
            warmup_requests = sample_random_requests(
                input_len=256,
                output_len=16,
                num_prompts=min(bench_args.num_prompts, 16),
                range_ratio=1.0,
                tokenizer=tokenizer,
                dataset_path=bench_args.dataset_path,
            )
        logging.info("\nWarmup...")
        throughput_test_once(
            backend_name=bench_args.backend,
            backend=backend,
            reqs=warmup_requests,
            ignore_eos=not bench_args.disable_ignore_eos,
            extra_request_body=extra_request_body,
            profile=False,
            return_logprob=bench_args.return_logprob,
            logprob_start_len=bench_args.logprob_start_len,
            is_embedding=cfg.is_embedding,
        )
        if cfg.is_embedding:
            # Warm the kernels on representative lengths without timing prefix hits.
            backend.flush_cache()
        time.sleep(0.5)

    logging.info("\nBenchmark...")
    result = throughput_test_once(
        backend_name=bench_args.backend,
        backend=backend,
        reqs=input_requests,
        ignore_eos=not bench_args.disable_ignore_eos,
        extra_request_body=extra_request_body,
        profile=bench_args.profile,
        profile_activities=bench_args.profile_activities,
        profile_steps=bench_args.profile_steps,
        return_logprob=bench_args.return_logprob,
        logprob_start_len=bench_args.logprob_start_len,
        is_embedding=cfg.is_embedding,
    )
    backend.shutdown()

    if bench_args.result_filename:
        with open(bench_args.result_filename, "a") as fout:
            fout.write(json.dumps(result) + "\n")

    print(
        "\n{s:{c}^{n}}".format(s=" Offline Throughput Benchmark Result ", n=50, c="=")
    )
    for label, key, fmt in (
        ("Backend", "backend", ""),
        ("Successful requests", "successful_requests", ""),
        ("Benchmark duration (s)", "total_latency", ".2f"),
        ("Total input tokens", "total_input_tokens", ""),
        ("Total generated tokens", "total_output_tokens", ""),
        ("Last generation throughput (tok/s)", "last_gen_throughput", ".2f"),
        ("Request throughput (req/s)", "request_throughput", ".2f"),
        ("Input token throughput (tok/s)", "input_throughput", ".2f"),
        ("Output token throughput (tok/s)", "output_throughput", ".2f"),
        ("Total token throughput (tok/s)", "total_throughput", ".2f"),
    ):
        if key in result:
            print(f"{label + ':':<40} {result[key]:<10{fmt}}")
    print("=" * 50)

    return result


def cli_main():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    BenchArgs.add_cli_args(parser)
    args = parser.parse_args()

    # handling ModelScope model downloads
    if envs.SGLANG_USE_MODELSCOPE.get():
        if os.path.exists(args.model_path):
            print(f"Using local model path: {args.model_path}")
        else:
            try:
                from modelscope import snapshot_download

                print(f"Using ModelScope to download model: {args.model_path}")

                # download the model and replace args.model_path
                args.model_path = snapshot_download(
                    args.model_path,
                )
                print(f"Model downloaded to: {args.model_path}")
            except Exception as e:
                print(f"ModelScope download failed: {str(e)}")
                raise e

    server_args = ServerArgs.from_cli_args(args)
    server_args.resolve_once()
    bench_args = BenchArgs.from_cli_args(args)

    logging.basicConfig(
        level=getattr(logging, server_args.log_level.upper()),
        format="%(message)s",
    )

    throughput_test(server_args, bench_args)

    while bench_args.do_not_exit:
        pass


if __name__ == "__main__":
    cli_main()
