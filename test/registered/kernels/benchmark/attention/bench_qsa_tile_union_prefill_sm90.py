"""Benchmark: QSA sparse prefill of Qwen4-35B-A3B on SM90 (16 q / 2 KV heads, d 256).

``tile_union`` (``qsa_prefill.tile_union_sm90``) attends per 8-row tile over the union
of the tile's selected blocks and reads prefix K / V from the pool in place.
``triton`` is the path the QSA backend runs today: ``_sparse_gqa_prefill`` for a fresh
prompt, and for an extend over a prefix a bf16 copy of each request's context
(``pack_qsa_prefill_kv``) followed by ``_sparse_gqa_chunk_prefill``.

Indices follow the QSA layout (``sglang.test.kernels.qsa_tile_union``). With the
default row noise an 8-row tile's union of blocks is 1.1x / 1.7x / 2.5x / 4.1x one
row's at 4k / 16k / 32k / 128k context; indices dumped from the model give 1.2x /
2.0x / 2.3-2.9x / 3.0x, so the 128k case is pessimistic for the tile union.
Cold cache: the timed graph rotates copies of q / K / V / indices until they exceed
the L2 several times over.
"""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=120, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)

SCALE = 256**-0.5
# name: [(extend tokens, context tokens)] per request
CASES = {
    "fresh_1k": [(1024, 1024)],
    "fresh_4k": [(4096, 4096)],
    "fresh_1k_x8": [(1024, 1024)] * 8,
    "chunk_8k_at_32k": [(8192, 32768)],
    "chunk_8k_at_128k": [(8192, 131072)],
    "turn_200_at_16k_x8": [(200, 16384)] * 8,
    "extend_512_at_32k": [(512, 32768)],
}

_SCRATCH = {}


def _sm90() -> bool:
    return torch.cuda.get_device_capability() == (9, 0)


def _tile_union_scratch():
    from sglang.kernels.ops.attention.qsa_prefill import tile_union_sm90 as tu

    if not _SCRATCH:
        scratch = tu.tile_union_scratch(
            max_tokens=8192,
            max_requests=64,
            max_context_tokens=131072,
            device=torch.device("cuda"),
        )
        _SCRATCH["cute_ready"] = tu.tile_union_cute_ready(scratch.bitmap.device)
        tu.tile_union_sm90_precompile(scratch=scratch)
        _SCRATCH["scratch"] = scratch
    return _SCRATCH["scratch"], _SCRATCH["cute_ready"]


@marker.parametrize(
    "case", list(CASES), ["fresh_4k", "chunk_8k_at_32k", "extend_512_at_32k"]
)
@marker.benchmark("impl", ["tile_union", "triton"])
def benchmark(case: str, impl: str):
    if not _sm90():
        marker.skip("SM90 required")
    from sglang.test.kernels.qsa_tile_union import (
        qsa_batch,
        tile_union_plan,
        tile_union_run,
        triton_prefill,
    )

    b = qsa_batch(0, CASES[case])
    if impl == "tile_union":
        scratch, cute_ready = _tile_union_scratch()
        plan = tile_union_plan(b, scratch, cute_ready)

        def call(q, k, v, idx):
            b.q, b.k, b.v, b.idx = q, k, v, idx
            return tile_union_run(b, scratch, plan, SCALE)

    else:

        def call(q, k, v, idx):
            b.q, b.k, b.v, b.idx = q, k, v, idx
            return triton_prefill(b, SCALE)

    return marker.do_bench(
        call,
        input_kwargs=dict(q=b.q, k=b.k, v=b.v, idx=b.idx),
        disable_log_bandwidth=True,
    )


if __name__ == "__main__":
    benchmark.run()
