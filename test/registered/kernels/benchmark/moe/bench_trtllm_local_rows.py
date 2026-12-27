import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.moe.trtllm_local_rows import trtllm_fp8_block_scale_local_rows
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.trtllm_local_rows import make_fp8_moe_inputs

register_cuda_ci(est_time=750, stage="nightly", runner_config="4-gpu-b200")


@marker.parametrize("rows", [1024, 2048, 8192, 16384, 65536], [1024, 8192])
@marker.parametrize("pdl", [False, True])
@marker.benchmark("implementation", ["flashinfer", "local_rows"], unit="ms")
def benchmark(rows, pdl, implementation):
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        marker.skip("TRTLLM local-row MoE requires SM100 or SM103")
    from flashinfer import autotune
    from flashinfer.fused_moe import trtllm_fp8_block_scale_routed_moe

    inputs = make_fp8_moe_inputs(rows)
    inputs["enable_pdl"] = pdl
    fn = (
        trtllm_fp8_block_scale_routed_moe
        if implementation == "flashinfer"
        else trtllm_fp8_block_scale_local_rows
    )
    with (
        torch.inference_mode(),
        autotune(tune_mode=False, skip_ops={"flashinfer::trtllm_fp8_block_scale_moe"}),
    ):
        return marker.do_bench(
            fn,
            input_kwargs=inputs,
            memory_output=(inputs["output"],),
        )


if __name__ == "__main__":
    benchmark.run()
