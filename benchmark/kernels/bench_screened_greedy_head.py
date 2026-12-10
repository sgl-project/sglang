"""Time single-row head selection. Pass the safetensors shard containing lm_head.weight.

Optional --hidden takes a [rows, 2048] BF16 tensor saved with torch.save.
Reports wall time through availability of the selected token on the host.
"""

import argparse
import statistics
import time

import torch
from safetensors import safe_open

from sglang.kernels.ops.activation.softcap import cast_to_float32_logits
from sglang.kernels.ops.gemm.screened_greedy_head import ScreenedGreedyHead
from sglang.kernels.ops.sampling import argmax


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard")
    parser.add_argument("--hidden")
    parser.add_argument("--rounds", type=int, default=6)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with safe_open(args.shard, framework="pt", device="cpu") as f:
        w = f.get_tensor("lm_head.weight").clone().cuda()
    assert w.dtype == torch.bfloat16 and w.shape == (248320, 2048)
    if args.hidden:
        inputs = torch.load(args.hidden, weights_only=True, map_location="cpu").cuda()
    else:
        torch.manual_seed(0)
        inputs = torch.randn(64, w.shape[1], dtype=w.dtype, device="cuda")
    assert inputs.ndim == 2 and inputs.size(1) == w.size(1) and inputs.dtype == w.dtype
    head = ScreenedGreedyHead.prepare(w)
    assert head is not None, "weight matrix is outside the supported range"
    x = torch.empty_like(inputs[:1])
    logits = torch.empty((1, w.size(0)), dtype=torch.float32, device=w.device)

    def project():
        cast_to_float32_logits(x @ w.T, logits)

    x.copy_(inputs[:1])
    project()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        project()

    def dense():
        graph.replay()
        return argmax(logits), False

    def screened():
        token = head.try_token(x)
        if token is None:
            project()
            return argmax(logits), True
        return torch.tensor([token], dtype=torch.int64, device=w.device), False

    # Compile the kernels and establish the expected native response for each input.
    expected = []
    for row in inputs:
        x.copy_(row)
        expected.append(dense()[0].item())
        screened()[0].item()
    for i in range(args.rounds):
        for select in (dense, screened) if i % 2 == 0 else (screened, dense):
            ms = []
            fallbacks = 0
            for row, reference in zip(inputs, expected):
                x.copy_(row)
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                ids, fallback = select()
                actual = ids.item()
                ms.append((time.perf_counter_ns() - start) / 1e6)
                assert actual == reference, (actual, reference)
                fallbacks += fallback
            print(
                f"{i + 1} {select.__name__}  mean={statistics.mean(ms):.3f} ms  "
                f"fallbacks={fallbacks}/{len(ms)}"
            )


if __name__ == "__main__":
    main()
