"""Compare unfused FP32 post-scaling and fused rowwise GEMM on AMD FP8."""

from functools import partial
from statistics import median
from unittest.mock import patch

import torch

from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig
from sglang.srt.runtime_context import publish
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import is_gfx942_supported, is_gfx95_supported
from sglang.srt.utils.aiter import use_aiter

FORWARDS_PER_GRAPH = 32
GRAPH_REPLAYS = 25
TRIALS = 7


def capture(forward, rowwise):
    # For these unshuffled inputs with a scalar scale, disabling rowwise
    # dispatch reproduces the FP32 GEMM and post-scaling baseline.
    with patch.object(fp8_utils, "USE_ROWWISE_TORCH_SCALED_MM", rowwise):
        with patch.object(torch, "_scaled_mm", wraps=torch._scaled_mm) as scaled_mm:
            output = forward()
        scaled_mm.assert_called_once()
        expected_dtype = torch.bfloat16 if rowwise else torch.float32
        if scaled_mm.call_args.kwargs["out_dtype"] != expected_dtype:
            raise RuntimeError(f"Expected _scaled_mm output dtype {expected_dtype}")
        for _ in range(3):
            forward()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured_outputs = [forward() for _ in range(FORWARDS_PER_GRAPH)]
    return graph, output, captured_outputs


def replay_us(graph):
    graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(GRAPH_REPLAYS):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (GRAPH_REPLAYS * FORWARDS_PER_GRAPH)


def compare(forward):
    baseline, baseline_output, baseline_buffers = capture(forward, rowwise=False)
    fused, fused_output, fused_buffers = capture(forward, rowwise=True)
    torch.testing.assert_close(fused_output, baseline_output, atol=0.002, rtol=0.008)

    baseline_times, fused_times = [], []
    for trial in range(TRIALS):
        # Alternate the measurement order to reduce drift between variants.
        if trial % 2 == 0:
            baseline_times.append(replay_us(baseline))
            fused_times.append(replay_us(fused))
        else:
            fused_times.append(replay_us(fused))
            baseline_times.append(replay_us(baseline))
    torch.testing.assert_close(
        fused_buffers[-1], baseline_buffers[-1], atol=0.002, rtol=0.008
    )
    return median(baseline_times), median(fused_times)


@torch.inference_mode()
def main():
    if not (
        (is_gfx942_supported() or is_gfx95_supported())
        and use_aiter()
        and fp8_utils.USE_ROWWISE_TORCH_SCALED_MM
    ):
        raise SystemExit(
            "Requires gfx942 or gfx95 with AITER and Torch rowwise FP8 enabled"
        )

    publish(
        ServerArgs(model_path="dummy", cuda_graph_config=CudaGraphConfig()),
        role="benchmark",
    )
    arch = torch.cuda.get_device_properties(0).gcnArchName
    print(f"{arch} | PyTorch {torch.__version__} | ROCm {torch.version.hip}")
    print("Median GPU us/forward: unfused FP32 post-scaling -> fused rowwise")
    generator = torch.Generator(device="cuda").manual_seed(60327)
    scale = torch.tensor([0.125], device="cuda")
    for n, k in ((128, 272), (4096, 4096), (11008, 4096)):
        weight = torch.randint(-8, 9, (n, k), device="cuda", generator=generator)
        weight = weight.to(fp8_dtype).T
        weight_scale = torch.full((n, 1), 1 / 128, device="cuda")
        for m in (1, 32):
            x = torch.randint(-1, 2, (m, k), device="cuda", generator=generator)
            x = x.bfloat16()
            for kind, activation in (
                ("static_bf16", x),
                ("scalar_fp8", (x.float() / scale).to(fp8_dtype)),
            ):
                forward = partial(
                    fp8_utils.apply_fp8_linear,
                    activation,
                    weight,
                    weight_scale,
                    input_scale=scale,
                    use_per_token_if_dynamic=True,
                    compressed_tensor_quant=True,
                    allow_aiter_preshuffle=False,
                )
                baseline, fused = compare(forward)
                print(
                    f"N={n} K={k} M={m} {kind}: "
                    f"{baseline:.2f} -> {fused:.2f} us ({fused / baseline - 1:+.1%})"
                )


if __name__ == "__main__":
    main()
