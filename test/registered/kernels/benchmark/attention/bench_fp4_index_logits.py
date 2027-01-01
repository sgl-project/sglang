import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention.dsv4.candidate_blocks import candidate_block_mask
from sglang.kernels.ops.attention.dsv4.candidate_table import CANDIDATE_BLOCK_SIZE
from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
    fp4_index_logits_decode,
    fp4_index_logits_paged,
)
from sglang.kernels.ops.attention.dsv4.topk import (
    plan_topk_v2,
    topk_transform_paged_v2,
)
from sglang.kernels.ops.kvcache.dsv4_fp4_index_k_cache import store_fp4_index_k_cache
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(
    est_time=15, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)
register_amd_ci(est_time=15, stage="base-a-jit-kernel-benchmark", runner_config="amd")


def index_topk(
    q: torch.Tensor,
    weights: torch.Tensor,
    req: torch.Tensor,
    req_table: torch.Tensor,
    lens: torch.Tensor,
    table: torch.Tensor,
    capacity: int,
    paged: bool,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Measure scoring and top-k only; exclude final index sorting, KV slot
    mapping, and selection writeback from both implementations.
    """
    if paged:
        plan = plan_topk_v2(lens)
        scores = fp4_index_logits_paged(
            q, weights, req, req_table, lens, table, 64, capacity, 1, mask
        )
        indices = torch.empty((q.shape[0], 512), dtype=torch.int32, device=q.device)
        topk_transform_paged_v2(scores, lens, None, indices, 1, plan)
        return indices
    positions = torch.arange(capacity, device=q.device)
    slots = req_table[req[:, None], positions[None, :]].long()
    slots.masked_fill_(positions[None, :] >= lens[:, None], 0)
    scores = fp4_index_logits_decode(q, weights, slots, lens, table, 64)
    return scores.topk(512, dim=-1, sorted=False).indices


def _make_inputs(*, batch: int, length: int, capacity: int) -> tuple[torch.Tensor, ...]:
    if torch.cuda.get_device_capability()[0] not in (9, 12):
        marker.skip("paged decode indexer (SM90 / SM120)")
    q = torch.randn(batch, 32, 128, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(batch, 32, device="cuda", dtype=torch.bfloat16)
    keys = torch.randn(batch * length, 128, device="cuda", dtype=torch.bfloat16)
    locations = torch.arange(batch * length, device="cuda", dtype=torch.int64)
    table = torch.empty(batch * length // 64, 64 * 68, device="cuda", dtype=torch.uint8)
    store_fp4_index_k_cache(keys, table, locations, page_size=64, rne=True)
    req = torch.arange(batch, device="cuda", dtype=torch.int32)
    req_table = torch.full((batch, capacity), -1, device="cuda", dtype=torch.int32)
    req_table[:, :length] = locations.view(batch, length).to(torch.int32)
    lens = torch.full((batch,), length, device="cuda", dtype=torch.int32)
    return q, weights, req, req_table, lens, table


@marker.parametrize("batch", [1, 4, 64], [4])
@marker.parametrize(
    "length,capacity",
    [(8192, 8192), (8192, 1048580), (32768, 1048580)],
    [(8192, 1048580)],
)
@marker.benchmark("impl", ["slots", "paged"])
def benchmark(batch, length, capacity, impl):
    inputs = _make_inputs(batch=batch, length=length, capacity=capacity)
    return marker.do_bench(
        index_topk,
        input_args=(*inputs, capacity, impl == "paged"),
        # Rotate layer-specific KV and query operands. The request mapping is
        # shared between layers, as in serving; cloning its unused 1M capacity
        # would incorrectly reduce the rotation count for the visible KV.
        graph_clone_args=(0, 1, 2, 4, 5),
        disable_log_bandwidth=True,
    )


@marker.parametrize("batch", [1, 16, 64], [64])
@marker.parametrize("length", [16384, 65536, 131072], [65536])
@marker.benchmark("impl", ["mask", "compact"])
def benchmark_candidates(batch: int, length: int, impl: str) -> marker.BenchResult:
    """Scoring and top-k among 2048 candidate blocks, given as a mask or as a compact
    request table. Building either one is not timed."""
    torch.manual_seed(0)
    capacity, topk_blocks = 131072, 2048
    q, weights, req, req_table, lens, table = _make_inputs(
        batch=batch, length=length, capacity=capacity
    )
    maxima = torch.rand(batch, length // CANDIDATE_BLOCK_SIZE, device="cuda")
    maxima[:, -1] = torch.inf  # the newest block is always a candidate
    blocks = maxima.topk(topk_blocks).indices
    mask = None
    if impl == "mask":
        mask = candidate_block_mask(blocks, capacity, CANDIDATE_BLOCK_SIZE)
    else:
        lanes = torch.arange(CANDIDATE_BLOCK_SIZE, device="cuda")
        positions = blocks.sort().values[:, :, None] * CANDIDATE_BLOCK_SIZE + lanes
        req_table = req_table.gather(1, positions.flatten(1))
        capacity = req_table.shape[1]
        # The lengths are multiples of 8, so the newest block has no unseen positions.
        lens = torch.full_like(lens, capacity)
    return marker.do_bench(
        index_topk,
        input_args=(q, weights, req, req_table, lens, table, capacity, True, mask),
        graph_clone_args=(0, 1, 2, 3, 4, 5, 8),
        disable_log_bandwidth=True,
    )


if __name__ == "__main__":
    benchmark.run()
    benchmark_candidates.run()
