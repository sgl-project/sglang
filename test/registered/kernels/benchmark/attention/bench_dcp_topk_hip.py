"""Benchmark the DCP local top-2048 on gfx950 (``dcp_local_candidates_hip``).

Reports the median latency of one call in µs via ``marker.do_bench``: calls replayed in a
CUDA graph, as decode runs them. Cold L2: the calls rotate through copies of the logits.
``marker`` sizes its rotation by the whole buffer, of which a call reads only the rows'
scores, so the benchmark rotates by the bytes read instead.

Shape axes:
  - ``rows``: query rows of one call (running requests x draft tokens under target verify).
  - ``local_len``: scores per row, a DCP8 rank's share of the context (context / 8).
    A chunk is 16384 scores; rows of 3 or more chunks (> 32768) are split and merged.
  - ``width``: columns of the logits buffer. The launcher picks the single-block kernel
    for a buffer of at most 32768 columns and the chunked launch (a ``rows x chunks`` grid
    plus the merge) for a wider one, whatever the row lengths are. 0 is a buffer just
    wide enough for the rows; 131072 is a rank's share of a 1M-token page table.

Lines: the score distribution. ``uniform`` and ``normal`` are tie-free; ``relu`` has 90%
exact zeros, so the threshold of a short row falls into one large tie.

Local run:
    python test/registered/kernels/benchmark/attention/bench_dcp_topk_hip.py
"""

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention.dsa.dcp_topk_hip import dcp_local_candidates_hip
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=10, stage="base-a-jit-kernel-benchmark", runner_config="amd")

WORLD = 8
RANK = 1
DEVICE = "cuda"
# between two uses of a copy the calls read this many times L2, as marker's rotation does
_L2_MULTIPLE = 5
# the calls of one captured graph
_MAX_COPIES = 100


def _scores(kind: str, rows: int, n: int, gen: torch.Generator) -> torch.Tensor:
    if kind == "uniform":
        return torch.rand((rows, n), generator=gen, device=DEVICE)
    x = torch.randn((rows, n), generator=gen, device=DEVICE)
    if kind == "normal":
        return x
    zero = torch.rand((rows, n), generator=gen, device=DEVICE) < 0.9
    return torch.where(zero, torch.zeros_like(x), x.abs())


@marker.parametrize(
    "rows,local_len",
    [
        (5, 10944),
        (35, 2560),
        (35, 4096),
        (35, 6185),
        (35, 12288),
        (35, 16384),
        (35, 17219),
        (35, 24576),
        (35, 32768),
        (35, 36864),
        (35, 49152),
        (35, 65536),
        (35, 86608),
        (35, 131072),
        (35, 160000),
        (100, 17219),
        (260, 17219),
    ],
    [(35, 17219)],
)
@marker.parametrize("width", [0, 131072], [131072])
@marker.benchmark("scores", ["uniform", "normal", "relu"])
def benchmark(rows: int, local_len: int, width: int, scores: str):
    # The CI runner is MI300 (gfx942).
    if not is_gfx95_supported():
        marker.skip("gfx950 kernel")
    if width == 0:
        width = local_len + 64
    elif width < local_len:
        marker.skip("row longer than the buffer")
    gen = torch.Generator(device=DEVICE).manual_seed(0)
    lens = torch.full((rows,), local_len, dtype=torch.int32, device=DEVICE)
    read_bytes = rows * local_len * 4
    copies = -(-_L2_MULTIPLE * current_arch().l2_cache_bytes // read_bytes) + 1
    logits = []
    for _ in range(min(copies, _MAX_COPIES)):
        # past a row's length the buffer is undefined in serving; these would win if read
        buf = torch.full((rows, width), 1e30, device=DEVICE)
        buf[:, :local_len] = _scores(scores, rows, local_len, gen)
        logits.append(buf)
    calls = 0

    def run():
        nonlocal calls
        calls += 1
        return dcp_local_candidates_hip(logits[calls % len(logits)], lens, WORLD, RANK)

    return marker.do_bench(run, disable_log_bandwidth=True)


if __name__ == "__main__":
    benchmark.run()
