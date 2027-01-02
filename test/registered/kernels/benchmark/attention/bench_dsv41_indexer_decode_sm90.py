import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention.dsv4 import indexer_decode_sm90 as K
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=30, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)

# req_to_token width: the longest context plus the decode headroom
COLS = (1 << 20) + 263


# Index layers of one verify step: 3 ratio-2 full, 1 source, 4 consumer layers.
FULL, CONSUMERS = 3, 4
LAYERS = FULL + 1 + CONSUMERS


def verify_step(qs, weights, tables, req, pos, req_to_token, pt1, pt2, outs, nr):
    """The 8 index layers of one verify step, each on its own query, head weights and index-K table.

    In serving every layer has its own projections, and the layers between two index layers
    evict their keys from L2 (the source and consumers read one table), so no layer reuses L2."""
    common = dict(req=req, pos=pos, req_to_token=req_to_token, rows_per_request=nr)
    for i in range(FULL):
        K.dsv41_indexer_decode_full(
            q=qs[i],
            weights=weights[i],
            table=tables[i],
            page_table=pt2,
            out=outs[0],
            **common,
        )
    published = K.dsv41_indexer_decode_source(
        q=qs[FULL],
        weights=weights[FULL],
        table=tables[FULL],
        page_table=pt1,
        out=outs[1],
        **common,
    )
    for i in range(FULL + 1, LAYERS):
        K.dsv41_indexer_decode_consume(
            published=published,
            q=qs[i],
            weights=weights[i],
            table=tables[i],
            page_table=pt1,
            out=outs[2],
            **common,
        )


@marker.parametrize("rows_per_request", [4, 6], [4])
@marker.parametrize("requests", [1, 8, 32, 64, 96], [8])
@marker.benchmark("length", [8192, 65536])
def benchmark(rows_per_request, requests, length):
    if torch.cuda.get_device_capability() != (9, 0):
        marker.skip("DeepSeek-V4.1 verify index kernels (SM90)")
    dev, nr = "cuda", rows_per_request
    rows = requests * nr
    # whole 256-token KV pages per request, as the runtime allocates them
    span = -(-(length + nr) // 256) * 256
    pages = requests * span // 64
    tables = []
    for layer in range(LAYERS):
        ratio = 2 if layer < FULL else 1
        t = torch.randint(
            0, 256, (pages // ratio + 1, 4352), dtype=torch.uint8, device=dev
        )
        t[:, 4096:] = torch.randint(
            118, 124, (t.shape[0], 256), dtype=torch.uint8, device=dev
        )
        tables.append(t)
    req_to_token = torch.zeros((requests + 1, COLS), dtype=torch.int32, device=dev)
    for i in range(requests):
        req_to_token[i + 1, :span] = (
            torch.arange(span, device=dev, dtype=torch.int32) + i * span
        )
    req = torch.arange(1, requests + 1, device=dev).repeat_interleave(nr)
    pos = (torch.arange(nr, device=dev) + length - 1).repeat(requests)
    pts = [
        (req_to_token[req][:, : (1 << 20) : 64 * r] // (64 * r))[
            :, : (1 << 20) // r // 64
        ].contiguous()
        for r in (1, 2)
    ]
    qs = [
        torch.randn(rows, 32, 128, device=dev).to(torch.bfloat16) for _ in range(LAYERS)
    ]
    weights = [
        (torch.randn(rows, 32, device=dev) * 0.02).to(torch.bfloat16)
        for _ in range(LAYERS)
    ]
    outs = [torch.empty((rows, 512), dtype=torch.int32, device=dev) for _ in range(3)]
    K.prepare(nr)
    return marker.do_bench(
        verify_step,
        input_args=(
            qs,
            weights,
            tables,
            req,
            pos,
            req_to_token,
            pts[0],
            pts[1],
            outs,
            nr,
        ),
        # Rotate the layer operands; the request mapping is shared between layers, as in serving.
        graph_clone_args=(0, 1, 2),
        disable_log_bandwidth=True,
    )


if __name__ == "__main__":
    benchmark.run()
