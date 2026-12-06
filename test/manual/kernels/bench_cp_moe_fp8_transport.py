"""Benchmark the CP MoE input preparation: BF16 gather vs FP8 transport.

Providers:
- ``bf16``: gather BF16 rows over attention CP, then route and quantize them
- ``fp8`` : route and quantize local rows, then gather the packed FP8 payload

Covers input preparation only, not the MoE GEMMs. Usage::

    python test/manual/kernels/bench_cp_moe_fp8_transport.py
"""

import atexit
import logging
from types import SimpleNamespace

import torch
import torch.distributed as dist

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.benchmark.utils import get_benchmark_range, multigpu_bench_main
from sglang.kernels.jit.utils import cache_once
from sglang.test.cp_moe_fp8_fixtures import (
    HIDDEN,
    RouterFixture,
    bf16_gather_then_route,
    fp8_transport,
    init_attn_cp_world,
)

TOTAL_ROWS = get_benchmark_range([4096, 8192, 17408, 32768, 65536], [8192])
WORLD_SIZES = [4]


@cache_once
def _init():
    coord = init_attn_cp_world()
    atexit.register(dist.destroy_process_group)
    logging.disable(logging.INFO)
    return coord


@marker.parametrize("total_rows", TOTAL_ROWS)
@marker.benchmark("provider", ["bf16", "fp8"], gate=["fp8"])
def benchmark(total_rows: int, provider: str):
    coord = _init()
    layer = RouterFixture()
    x = torch.randn(
        total_rows // coord.world_size, HIDDEN, device="cuda", dtype=torch.bfloat16
    )
    if provider == "bf16":

        def fn(value):
            return bf16_gather_then_route(layer, value)

    else:
        batch = SimpleNamespace(
            num_token_non_padded=None, global_num_token_non_padded_cpu=None
        )

        def fn(value):
            return fp8_transport(layer, value, batch).prepared

    return marker.do_bench(
        fn,
        input_args=(x,),
        graph_context_fn=lambda: coord.pynccl_comm.change_state(enable=True),
        sync_multigpu_fn=lambda: dist.barrier(coord.device_group),
        disable_log_bandwidth=True,
    )


if __name__ == "__main__":
    multigpu_bench_main(
        name=__name__,
        file=__file__,
        num_gpus=WORLD_SIZES,
        main_fn=benchmark.run,
    )
