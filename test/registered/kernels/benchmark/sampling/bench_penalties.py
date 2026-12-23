import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.benchmark.utils import create_random
from sglang.kernels.ops.sampling.penalties import apply_penalties as jit_apply_penalties
from sglang.srt.sampling.penalties import (
    _compute_logit_penalties,
    apply_scaling_penalties,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=15, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)


def torch_apply_penalties(
    logits: torch.Tensor,
    batch_indices: torch.Tensor,
    penalty_indices: torch.Tensor,
    counts: torch.Tensor,
    lens: torch.Tensor,
    frequency: torch.Tensor,
    presence: torch.Tensor,
    repetition: torch.Tensor,
    min_new_tokens: torch.Tensor,
    stop_token_ids: torch.Tensor,
) -> None:
    n = penalty_indices.shape[0]
    additive, scaling = _compute_logit_penalties(
        counts[penalty_indices],
        lens[penalty_indices],
        frequency[penalty_indices].view(n, 1),
        presence[penalty_indices].view(n, 1),
        repetition[penalty_indices].view(n, 1),
        min_new_tokens[penalty_indices].view(n, 1),
        stop_token_ids[penalty_indices],
    )
    if additive is not None:
        logits.add_(additive)
    if scaling is not None:
        apply_scaling_penalties(logits, scaling)


FN_MAP = {
    "jit": jit_apply_penalties,
    "torch": torch_apply_penalties,
}


# fp32 logits with realistic ~500-token decode histories and all four penalties enabled.
@marker.parametrize("vocab_size", [32000, 129280, 152064, 262144], [152064])
@marker.parametrize("batch_size", [1, 8, 32, 128, 256], [1, 32, 128])
@marker.benchmark("impl", ["jit", "torch"], gate=["jit"])
def benchmark(vocab_size: int, batch_size: int, impl: str):
    device = "cuda"
    logits = create_random(batch_size, vocab_size, dtype=torch.float32, device=device)
    rows = torch.arange(batch_size, dtype=torch.int64, device=device)
    counts = torch.zeros((batch_size, vocab_size), dtype=torch.int32, device=device)
    gen = torch.Generator(device=device).manual_seed(0)
    history = torch.randint(
        0, vocab_size, (batch_size, 500), generator=gen, device=device
    )
    counts.scatter_add_(1, history, torch.ones_like(history, dtype=torch.int32))
    lens = torch.full((batch_size,), 500, dtype=torch.int32, device=device)
    frequency = torch.full((batch_size,), 0.25, dtype=torch.float32, device=device)
    presence = torch.full((batch_size,), 0.2, dtype=torch.float32, device=device)
    repetition = torch.full((batch_size,), 1.1, dtype=torch.float32, device=device)
    min_new_tokens = torch.full((batch_size,), 600, dtype=torch.int32, device=device)
    stop_token_ids = (
        torch.tensor([[0, 1, 2, vocab_size - 1]], dtype=torch.int64, device=device)
        .expand(batch_size, 4)
        .contiguous()
    )

    return marker.do_bench(
        FN_MAP[impl],
        input_args=(
            logits,
            rows,
            rows,
            counts,
            lens,
            frequency,
            presence,
            repetition,
            min_new_tokens,
            stop_token_ids,
        ),
        # Rotate logits and counts so L2 stays cold across CUDA-graph iterations.
        graph_clone_args=(0, 3),
        memory_args=(logits, counts),
        # Sparse ~500-token history skips >99% of logit writes, so HBM traffic is read-only.
        memory_output=None,
    )


if __name__ == "__main__":
    benchmark.run()
