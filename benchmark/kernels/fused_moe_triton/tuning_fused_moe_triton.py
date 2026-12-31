# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/main/benchmarks/kernels/benchmark_moe.py
import argparse
import json
import time
from contextlib import nullcontext
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import ray
import torch
import triton
from common_utils import (
    BenchmarkConfig,
    get_config_filename,
    get_config_n,
    get_configs_compute_bound,
    get_default_batch_sizes,
    get_interval_validation_points,
    get_model_config,
    save_configs,
    select_best_config_over_interval,
    sort_config,
    validate_interval_candidates,
)
from ray.experimental.tqdm_ray import tqdm

from sglang.kernels.ops.moe.fused_moe_triton_kernels import clear_b_tma_desc_cache
from sglang.srt.hf_transformers import get_config
from sglang.srt.layers.moe.fused_moe_triton import override_config
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import (
    get_config_dtype_str,
    get_default_config,
    get_moe_configs,
)
from sglang.srt.layers.moe.topk import TopKConfig, select_experts
from sglang.srt.server_args import (
    ServerArgs,
    set_global_server_args_for_scheduler,
)
from sglang.srt.utils import get_device, is_hip, is_xpu

_is_hip = is_hip()
_is_xpu = is_xpu()


def get_runtime_down_config(
    num_tokens: int,
    num_experts: int,
    shard_intermediate_size: int,
    dtype_str: Optional[str],
    per_channel_quant: bool,
    block_shape: Optional[List[int]],
    is_gated: bool,
    use_int4_w4a16: bool,
) -> Optional[Dict[str, Any]]:
    """The `_down` config the server pairs with any up config at this batch size, or
    None when no `_down` config file exists and the server reuses the up config."""
    down_configs = get_moe_configs(
        num_experts,
        get_config_n(shard_intermediate_size, is_gated, use_int4_w4a16),
        dtype_str,
        block_shape[0] if block_shape else 0,
        block_shape[1] if block_shape else 0,
        per_channel_quant=per_channel_quant,
        down_moe=True,
        reuse_up_config=False,
    )
    if down_configs is None:
        return None
    return down_configs[min(down_configs.keys(), key=lambda x: abs(x - num_tokens))]


def get_runtime_existing_up_config(
    num_tokens: int,
    num_experts: int,
    shard_intermediate_size: int,
    dtype_str: Optional[str],
    per_channel_quant: bool,
    block_shape: Optional[List[int]],
    is_gated: bool,
    use_int4_w4a16: bool,
) -> Optional[Dict[str, Any]]:
    """The currently shipped up config at this batch size, if a config file exists."""
    up_configs = get_moe_configs(
        num_experts,
        get_config_n(shard_intermediate_size, is_gated, use_int4_w4a16),
        dtype_str,
        block_shape[0] if block_shape else 0,
        block_shape[1] if block_shape else 0,
        per_channel_quant=per_channel_quant,
        down_moe=False,
    )
    if up_configs is None:
        return None
    return up_configs[min(up_configs.keys(), key=lambda x: abs(x - num_tokens))]


def benchmark_config(
    config: BenchmarkConfig,
    num_tokens: int,
    num_experts: int,
    shard_intermediate_size: int,
    hidden_size: int,
    topk: int,
    dtype: torch.dtype,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    per_channel_quant: bool,
    block_shape: List[int] = None,
    num_iters: int = 100,
    activation: str = "silu",
    is_gated: bool = True,
    down_config: Optional[Dict[str, Any]] = None,
) -> float:
    # Weights here are per-call, so a cached TMA descriptor only pins the
    # previous candidate's dead w1/w2; drop them before allocating new ones.
    clear_b_tma_desc_cache()
    init_dtype = torch.float16 if use_fp8_w8a8 else dtype
    # w2 takes the activation output: half of w1's rows when gated, all of them otherwise
    down_size = shard_intermediate_size // 2 if is_gated else shard_intermediate_size
    x = torch.randn(num_tokens, hidden_size, dtype=dtype)
    if use_int8_w8a16 or use_int8_w8a8:
        w1 = torch.randint(
            -127,
            127,
            (
                num_experts,
                shard_intermediate_size,
                hidden_size,
            ),
            dtype=torch.int8,
        )
        w2 = torch.randint(
            -127,
            127,
            (
                num_experts,
                hidden_size,
                down_size,
            ),
            dtype=torch.int8,
        )
    elif use_int4_w4a16:
        w1 = torch.randint(
            0,
            255,
            (
                num_experts,
                shard_intermediate_size,
                hidden_size // 2,
            ),
            dtype=torch.uint8,
        )
        w2 = torch.randint(
            0,
            255,
            (
                num_experts,
                hidden_size,
                down_size // 2,
            ),
            dtype=torch.uint8,
        )
    else:
        w1 = torch.randn(
            num_experts, shard_intermediate_size, hidden_size, dtype=init_dtype
        )
        w2 = torch.randn(num_experts, hidden_size, down_size, dtype=init_dtype)
    gating_output = torch.randn(num_iters, num_tokens, num_experts, dtype=torch.float32)

    w1_scale = None
    w2_scale = None
    a1_scale = None
    a2_scale = None
    if use_int8_w8a16:
        w1_scale = torch.randn(
            (num_experts, 2 * shard_intermediate_size), dtype=torch.float32
        )
        w2_scale = torch.randn((hidden_size, num_experts), dtype=torch.float32)
    if use_int4_w4a16:
        block_n = 1 if (block_shape[0] == 0) else block_shape[0]
        block_k = block_shape[1]
        n_tiles_w1 = (shard_intermediate_size + block_n - 1) // block_n
        n_tiles_w2 = (hidden_size + block_n - 1) // block_n
        k_tiles_w1 = (hidden_size + block_k - 1) // block_k
        k_tiles_w2 = (down_size + block_k - 1) // block_k
        w1_scale = torch.randn(
            (num_experts, n_tiles_w1, k_tiles_w1), dtype=torch.bfloat16
        )
        w2_scale = torch.randn(
            (num_experts, n_tiles_w2, k_tiles_w2), dtype=torch.bfloat16
        )
    if use_fp8_w8a8 or use_int8_w8a8:
        if use_int8_w8a8 and block_shape is None:
            w1_scale = torch.randn(
                num_experts, shard_intermediate_size, dtype=torch.float32
            )
            w2_scale = torch.randn(num_experts, hidden_size, dtype=torch.float32)
        elif block_shape is None:
            w1_scale = torch.randn(num_experts, dtype=torch.float32)
            w2_scale = torch.randn(num_experts, dtype=torch.float32)
            a1_scale = torch.randn(1, dtype=torch.float32)
            a2_scale = torch.randn(1, dtype=torch.float32)
        else:
            block_n, block_k = block_shape[0], block_shape[1]
            n_tiles_w1 = (shard_intermediate_size + block_n - 1) // block_n
            n_tiles_w2 = (hidden_size + block_n - 1) // block_n
            k_tiles_w1 = (hidden_size + block_k - 1) // block_k
            k_tiles_w2 = (down_size + block_k - 1) // block_k
            w1_scale = torch.rand(
                (num_experts, n_tiles_w1, k_tiles_w1), dtype=torch.float32
            )
            w2_scale = torch.rand(
                (num_experts, n_tiles_w2, k_tiles_w2), dtype=torch.float32
            )

    if use_fp8_w8a8:
        w1 = w1.to(torch.float8_e4m3fnuz if _is_hip else torch.float8_e4m3fn)
        w2 = w2.to(torch.float8_e4m3fnuz if _is_hip else torch.float8_e4m3fn)

    input_gating = torch.randn(num_tokens, num_experts, dtype=torch.float32)
    topk_config = TopKConfig(
        top_k=topk,
        renormalize=True,
    )
    topk_output = select_experts(x, input_gating, topk_config)

    def prepare(i: int):
        input_gating = gating_output[i]
        new_topk_output = select_experts(x, input_gating, topk_config)
        topk_output.topk_weights.copy_(new_topk_output.topk_weights)
        topk_output.topk_ids.copy_(new_topk_output.topk_ids)
        topk_output.router_logits.copy_(new_topk_output.router_logits)

    def run():
        model_config = get_config(args.model, trust_remote_code=True)
        architecture = model_config.architectures[0]
        is_dsv4 = architecture == "DeepseekV4ForCausalLM"
        moe_runner_config = MoeRunnerConfig(
            activation=activation,
            is_gated=is_gated,
            inplace=True,
            swiglu_limit=10.0 if is_dsv4 else None,
        )

        with override_config(config, down_config=down_config):
            fused_moe(
                x,
                w1,
                w2,
                topk_output,
                moe_runner_config=moe_runner_config,
                use_fp8_w8a8=use_fp8_w8a8,
                use_int8_w8a8=use_int8_w8a8,
                use_int8_w8a16=use_int8_w8a16,
                use_int4_w4a16=use_int4_w4a16,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                a1_scale=a1_scale,
                a2_scale=a2_scale,
                per_channel_quant=per_channel_quant,
                block_shape=block_shape,
            )

    device_module = torch.get_device_module()
    graph_cls = torch.xpu.XPUGraph if _is_xpu else torch.cuda.CUDAGraph

    # JIT compilation & warmup
    run()
    device_module.synchronize()

    # Capture 10 invocations with a device graph
    graph = graph_cls()
    with device_module.graph(graph):
        for _ in range(10):
            run()
    device_module.synchronize()

    # Warmup
    for _ in range(5):
        graph.replay()
    device_module.synchronize()

    # Flush L2 cache with 256 MB data
    cache_flush = torch.empty(int(256e6 // 4), dtype=torch.int, device=get_device())
    cache_flush.zero_()

    start_events = [device_module.Event(enable_timing=True) for _ in range(num_iters)]
    end_events = [device_module.Event(enable_timing=True) for _ in range(num_iters)]

    for i in range(num_iters):
        prepare(i)
        start_events[i].record()
        graph.replay()
        end_events[i].record()
    device_module.synchronize()

    latencies: List[float] = []
    for i in range(num_iters):
        latencies.append(start_events[i].elapsed_time(end_events[i]))
    avg = sum(latencies) / (num_iters * 10) * 1000  # us
    graph.reset()
    return avg


@ray.remote(num_gpus=1)
class BenchmarkWorker:
    def __init__(self, seed: int, server_args: ServerArgs) -> None:
        torch.set_default_device(get_device())
        torch.get_device_module().manual_seed_all(0)
        self.seed = seed
        # Get the device ID to allocate tensors and kernels
        # on the respective GPU. Ray isolates each worker to a single visible
        # GPU via CUDA_VISIBLE_DEVICES, so the local ordinal is always 0. On
        # ROCm and XPU using the global ray gpu id here raises an out-of-range
        # device ordinal.
        self.device_id = 0 if (is_hip() or _is_xpu) else int(ray.get_gpu_ids()[0])
        set_global_server_args_for_scheduler(server_args)

    def benchmark(
        self,
        num_tokens: int,
        num_experts: int,
        shard_intermediate_size: int,
        hidden_size: int,
        topk: int,
        dtype: torch.dtype,
        use_fp8_w8a8: bool,
        use_int8_w8a8: bool,
        use_int8_w8a16: bool,
        use_int4_w4a16: bool,
        per_channel_quant: bool,
        block_shape: List[int],
        activation: str = "silu",
        is_gated: bool = True,
    ) -> Tuple[Dict[str, int], float]:
        torch.get_device_module().manual_seed_all(0)
        dtype_str = get_config_dtype_str(
            dtype,
            use_int8_w8a16=use_int8_w8a16,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
            use_int4_w4a16=use_int4_w4a16,
        )
        block_n = block_shape[0] if block_shape else 0
        block_k = block_shape[1] if block_shape else 0
        op_config = get_moe_configs(
            num_experts,
            get_config_n(shard_intermediate_size, is_gated, use_int4_w4a16),
            dtype_str,
            block_n,
            block_k,
            per_channel_quant,
        )
        if op_config is None:
            config = get_default_config(
                num_tokens,
                num_experts,
                shard_intermediate_size,
                hidden_size,
                topk,
                dtype_str,
                False,
                block_shape,
            )
        else:
            config = op_config[min(op_config.keys(), key=lambda x: abs(x - num_tokens))]
        down_config = get_runtime_down_config(
            num_tokens,
            num_experts,
            shard_intermediate_size,
            dtype_str,
            per_channel_quant,
            block_shape,
            is_gated=is_gated,
            use_int4_w4a16=use_int4_w4a16,
        )
        with torch.cuda.device(self.device_id) if is_hip() else nullcontext():
            kernel_time = benchmark_config(
                config,
                num_tokens,
                num_experts,
                shard_intermediate_size,
                hidden_size,
                topk,
                dtype,
                use_fp8_w8a8,
                use_int8_w8a8,
                use_int8_w8a16,
                use_int4_w4a16,
                per_channel_quant,
                block_shape,
                activation=activation,
                is_gated=is_gated,
                # With no `_down` file the server runs down with the up config,
                # USE_TMA included, so time exactly that.
                down_config=down_config if down_config is not None else config,
            )
        return config, kernel_time

    def tune(
        self,
        num_tokens: int,
        num_experts: int,
        shard_intermediate_size: int,
        hidden_size: int,
        topk: int,
        dtype: torch.dtype,
        use_fp8_w8a8: bool,
        use_int8_w8a8: bool,
        use_int8_w8a16: bool,
        use_int4_w4a16: bool,
        per_channel_quant: bool,
        block_shape: List[int],
        search_space: List[Dict[str, int]],
        activation: str = "silu",
        is_gated: bool = True,
        validation_batch_sizes: Optional[List[int]] = None,
        validate_top_k: int = 8,
        interval_objective: str = "minimax",
    ) -> Dict[str, int]:
        best_config = None
        best_time = float("inf")
        scored_candidates: List[Tuple[float, Dict[str, int]]] = []
        dtype_str = get_config_dtype_str(
            dtype,
            use_int8_w8a16=use_int8_w8a16,
            use_int4_w4a16=use_int4_w4a16,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
        )
        # Each candidate is an up config; the down GEMM keeps the config the server will
        # pair it with, so the measured time is the one serving will see.
        down_config = get_runtime_down_config(
            num_tokens,
            num_experts,
            shard_intermediate_size,
            dtype_str,
            per_channel_quant,
            block_shape,
            is_gated=is_gated,
            use_int4_w4a16=use_int4_w4a16,
        )
        print(
            f"Tuning batch_size={num_tokens} against down config "
            f"{down_config if down_config is not None else '(none; down reuses each candidate)'}"
        )
        with (
            torch.get_device_module().device(self.device_id)
            if _is_xpu or _is_hip
            else nullcontext()
        ):
            for config in tqdm(search_space):
                try:
                    kernel_time = benchmark_config(
                        config,
                        num_tokens,
                        num_experts,
                        shard_intermediate_size,
                        hidden_size,
                        topk,
                        dtype,
                        use_fp8_w8a8,
                        use_int8_w8a8,
                        use_int8_w8a16,
                        use_int4_w4a16,
                        per_channel_quant,
                        block_shape,
                        num_iters=10,
                        activation=activation,
                        is_gated=is_gated,
                        # With no `_down` file the server runs down with the
                        # up config, USE_TMA included, so time exactly that.
                        down_config=(
                            down_config if down_config is not None else config
                        ),
                    )
                except (triton.runtime.autotuner.OutOfResources, RuntimeError):
                    # Some configurations may be invalid and fail to compile.
                    continue

                scored_candidates.append((kernel_time, config))
                if kernel_time < best_time:
                    best_time = kernel_time
                    best_config = config

            assert best_config is not None
            extra_probes = [
                m for m in (validation_batch_sizes or []) if m != num_tokens
            ]
            if extra_probes and validate_top_k > 0:
                scored_candidates.sort(key=lambda item: item[0])
                ranked_candidates = [
                    (cfg, {num_tokens: key_time}) for key_time, cfg in scored_candidates
                ]
                existing_cfg = get_runtime_existing_up_config(
                    num_tokens,
                    num_experts,
                    shard_intermediate_size,
                    dtype_str,
                    per_channel_quant,
                    block_shape,
                    is_gated=is_gated,
                    use_int4_w4a16=use_int4_w4a16,
                )
                extra_candidates = (
                    [(existing_cfg, {})] if existing_cfg is not None else []
                )
                probe_points = [num_tokens, *extra_probes]
                probe_down_configs = {
                    m: get_runtime_down_config(
                        m,
                        num_experts,
                        shard_intermediate_size,
                        dtype_str,
                        per_channel_quant,
                        block_shape,
                        is_gated=is_gated,
                        use_int4_w4a16=use_int4_w4a16,
                    )
                    for m in probe_points
                }

                def _bench_probe(cfg: Dict[str, int], m: int) -> float:
                    probe_down = probe_down_configs[m]
                    return benchmark_config(
                        cfg,
                        m,
                        num_experts,
                        shard_intermediate_size,
                        hidden_size,
                        topk,
                        dtype,
                        use_fp8_w8a8,
                        use_int8_w8a8,
                        use_int8_w8a16,
                        use_int4_w4a16,
                        per_channel_quant,
                        block_shape,
                        num_iters=10,
                        activation=activation,
                        is_gated=is_gated,
                        down_config=(probe_down if probe_down is not None else cfg),
                    )

                validated, num_tried, retried = validate_interval_candidates(
                    ranked_candidates,
                    probe_points=probe_points,
                    benchmark_fn=_bench_probe,
                    top_k=validate_top_k,
                    extra_candidates=extra_candidates,
                    catch_exceptions=(
                        triton.runtime.autotuner.OutOfResources,
                        RuntimeError,
                    ),
                )

                if retried and validated:
                    print(
                        f"[Interval validation key={num_tokens}, probes={sorted(probe_points)}] "
                        f"All initial top-{validate_top_k} finalists failed boundary validation; "
                        f"recovered {len(validated)} valid candidate(s) after trying {num_tried} total"
                    )

                if validated:
                    best_config, summary = select_best_config_over_interval(
                        validated,
                        key=num_tokens,
                        objective=interval_objective,
                    )
                    if summary["changed"]:
                        print(
                            f"[Interval validation key={num_tokens}, probes={summary['probe_points']}, "
                            f"objective={interval_objective}] Replaced key-only pick "
                            f"(times={summary['key_only_times_us']}, ratios={summary['key_only_ratios']}) "
                            f"with interval winner (times={summary['winner_times_us']}, "
                            f"ratios={summary['winner_ratios']})"
                        )
                else:
                    print(
                        f"[Interval validation key={num_tokens}, probes={sorted(probe_points)}] "
                        f"All {num_tried} candidate(s) failed interval boundary validation; "
                        f"leaving batch_size={num_tokens} untuned"
                    )
                    best_config = None

        now = datetime.now()
        print(f"{now.ctime()}] Completed tuning for batch_size={num_tokens}")
        return best_config


def main(args: argparse.Namespace):
    server_args = ServerArgs(
        model_path=args.model, tp_size=args.tp_size, ep_size=args.ep_size
    )

    model_config = get_model_config(
        args.model, args.tp_size, args.ep_size, args.disable_shared_experts_fusion
    )

    E = model_config["num_experts"]
    topk = model_config["topk"]
    hidden_size = model_config["hidden_size"]
    shard_intermediate_size = model_config["shard_intermediate_size"]
    activation = model_config["activation"]
    is_gated = model_config["is_gated"]
    dtype = model_config["dtype"]
    block_shape = model_config["block_shape"]

    use_fp8_w8a8 = args.dtype == "fp8_w8a8"
    use_int8_w8a8 = args.dtype == "int8_w8a8"
    use_int8_w8a16 = args.dtype == "int8_w8a16"
    use_int4_w4a16 = args.dtype == "int4_w4a16"
    per_channel_quant = args.per_channel_quant

    if args.batch_sizes is not None:
        batch_sizes = args.batch_sizes
    elif args.batch_size is not None:
        batch_sizes = [args.batch_size]
    else:
        batch_sizes = get_default_batch_sizes()

    ray.init()
    num_gpus = int(ray.available_resources()["GPU"])
    workers = [BenchmarkWorker.remote(args.seed, server_args) for _ in range(num_gpus)]

    def _distribute(method: str, inputs: List[Any]) -> List[Any]:
        outputs = []
        worker_idx = 0
        for input_args in inputs:
            worker = workers[worker_idx]
            worker_method = getattr(worker, method)
            output = worker_method.remote(*input_args)
            outputs.append(output)
            worker_idx = (worker_idx + 1) % num_gpus
        return ray.get(outputs)

    if args.tune:
        if args.search_space_file:
            with open(args.search_space_file) as f:
                search_space = json.load(f)
            if not isinstance(search_space, list) or not all(
                isinstance(config, dict) for config in search_space
            ):
                raise ValueError(
                    "--search-space-file must contain a JSON list of configs"
                )
        else:
            search_space = get_configs_compute_bound()
        if block_shape is not None:
            block_k = block_shape[1]
            search_space = [
                config
                for config in search_space
                if block_k % config["BLOCK_SIZE_K"] == 0
            ]

        filename = get_config_filename(
            E,
            shard_intermediate_size,
            hidden_size,
            topk,
            dtype,
            use_fp8_w8a8,
            use_int8_w8a8,
            use_int8_w8a16,
            use_int4_w4a16,
            per_channel_quant,
            block_shape,
            is_gated=is_gated,
        )
        print(
            f"Start tuning over {len(search_space)} configurations to create {filename}..."
        )

        start = time.perf_counter()
        configs = _distribute(
            "tune",
            [
                (
                    batch_size,
                    E,
                    shard_intermediate_size,
                    hidden_size,
                    topk,
                    dtype,
                    use_fp8_w8a8,
                    use_int8_w8a8,
                    use_int8_w8a16,
                    use_int4_w4a16,
                    per_channel_quant,
                    block_shape,
                    search_space,
                    activation,
                    is_gated,
                    (
                        get_interval_validation_points(batch_size, batch_sizes)
                        if args.validate_interval_top_k > 0 and len(batch_sizes) > 1
                        else None
                    ),
                    args.validate_interval_top_k,
                    args.interval_objective,
                )
                for batch_size in batch_sizes
            ],
        )
        best_configs = {
            M: sort_config(config)
            for M, config in zip(batch_sizes, configs)
            if config is not None
        }
        untuned = [M for M, config in zip(batch_sizes, configs) if config is None]
        if untuned:
            print(
                f"Warning: {len(untuned)} batch size(s) left untuned after failing "
                f"interval boundary validation: {untuned}"
            )
        if best_configs:
            save_configs(
                best_configs,
                filename,
            )
        else:
            print(
                f"Warning: No valid configs survived interval validation; skipping save to {filename}"
            )
        end = time.perf_counter()
        print(f"Tuning took {end - start:.2f} seconds")
    else:
        outputs = _distribute(
            "benchmark",
            [
                (
                    batch_size,
                    E,
                    shard_intermediate_size,
                    hidden_size,
                    topk,
                    dtype,
                    use_fp8_w8a8,
                    use_int8_w8a8,
                    use_int8_w8a16,
                    use_int4_w4a16,
                    per_channel_quant,
                    block_shape,
                    activation,
                    is_gated,
                )
                for batch_size in batch_sizes
            ],
        )

        for batch_size, (config, kernel_time) in zip(batch_sizes, outputs):
            print(f"Batch size: {batch_size}, config: {config}")
            print(f"Kernel time: {kernel_time:.2f} us")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", type=str, default="mistralai/Mixtral-8x7B-Instruct-v0.1"
    )
    parser.add_argument("--tp-size", "--tp", type=int, default=2)
    parser.add_argument("--ep-size", "--ep", type=int, default=1)
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["auto", "fp8_w8a8", "int8_w8a16", "int8_w8a8", "int4_w4a16"],
        default="auto",
    )
    parser.add_argument(
        "--per-channel-quant",
        action="store_true",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, required=False)
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        help="Tune or benchmark an explicit set of token counts in parallel.",
    )
    parser.add_argument("--tune", action="store_true")
    parser.add_argument(
        "--search-space-file",
        type=str,
        help="JSON file containing an explicit list of Triton configs to evaluate with --tune.",
    )
    parser.add_argument("--disable-shared-experts-fusion", action="store_true")
    parser.add_argument(
        "--validate-interval-top-k",
        type=int,
        default=8,
        help=(
            "Re-benchmark the top-K candidates (plus any existing shipped config) "
            "at the batch-size boundaries each key serves to avoid regressions "
            "between tuned keys. Set to 0 to disable interval validation."
        ),
    )
    parser.add_argument(
        "--interval-objective",
        type=str,
        choices=["minimax", "geomean"],
        default="minimax",
        help="Selection objective across a key's served batch-size interval.",
    )
    args = parser.parse_args()

    main(args)
