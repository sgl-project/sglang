import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention.dsv4 import indexer_prefill_sm90 as kernels
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=60, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)


def _layer(rows, context, ratio):
    """Random operands of one request; its newest ``rows`` positions are the queries."""
    dev = torch.device("cuda")
    n = context // ratio
    pages = -(-n // kernels.INDEX_K_PAGE_SIZE) + 1
    perm = torch.randperm(pages, device=dev)
    k_slots = (perm[:, None] * 64 + torch.arange(64, device=dev)).flatten()[:n]
    table = torch.randint(0, 256, (pages, 4352), dtype=torch.uint8, device=dev)
    table[:, 4096:] = torch.randint(
        118, 124, (pages, 256), dtype=torch.uint8, device=dev
    )
    q_sf = torch.randint(124, 128, (rows, 32, 4), dtype=torch.uint8, device=dev)
    return dict(
        q_fp4=torch.randint(-128, 128, (rows, 32, 64), dtype=torch.int8, device=dev),
        q_sf=q_sf.view(torch.int32).squeeze(-1),
        weights=torch.randn(rows, 32, device=dev) * 0.02,
        positions=torch.arange(context - rows, context, device=dev),
        table=table,
        k_slots=k_slots,
        out_raw=torch.empty(rows, 512, dtype=torch.int32, device=dev),
        out_slot=torch.empty(rows, 512, dtype=torch.int32, device=dev),
    )


# A ratio-2 full layer of a 4096-row chunk at 75K tokens, its last chunk, and a
# 1M-token context; the candidate source and a consumer of the same request with
# the decoder's bounded replay of 128 rows, or every row.
@marker.parametrize(
    "rows,context",
    [(4096, 75000), (1272, 75000), (128, 75000), (2048, 1 << 20), (128, 1 << 20)],
    [(4096, 75000), (128, 75000)],
)
@marker.benchmark("mode", ["full", "source", "consume"])
def benchmark(rows, context, mode):
    if torch.cuda.get_device_capability() != (9, 0):
        marker.skip("SM90 prefill index kernels")
    mode = kernels.Mode(mode)
    ratio = 2 if mode == kernels.Mode.FULL else 1
    args = _layer(rows, context, ratio)
    plan = kernels.plan(
        rows=[rows],
        contexts=[context],
        ratio=ratio,
        late=mode != kernels.Mode.FULL,
        device=args["table"].device,
    )
    if plan is None:
        marker.skip("the block maxima of this source pass MAX_BLOCK_SCORES")
    scratch = torch.empty(plan.scratch, dtype=torch.uint8, device="cuda")
    if mode == kernels.Mode.CONSUME:
        # The consumer reads the candidates and widened keys its source left.
        kernels.run(kernels.Mode.SOURCE, plan, scratch=scratch, **args)
        args = {**args, "q_fp4": args["q_fp4"].roll(1, 1)}
    # The plan lives on the host and every call reads it, so no CUDA graph; the
    # naive loop flushes L2 before each call.
    return marker.do_bench(
        lambda: kernels.run(mode, plan, scratch=scratch, **args),
        use_cuda_graph=False,
        disable_log_bandwidth=True,
    )


if __name__ == "__main__":
    benchmark.run()
