"""KT must apply routed_scaling_factor exactly once, as the wrapped method would.

KTEPWrapperMethod runs the wrapped method on the GPU experts and adds the
kt_kernel CPU experts' sum. On CUDA the GPU runner already applies the factor
(or top-k folds it into the weights), while the CPU experts never do. DeepSeek,
GLM and MiniCPM5 then multiplied the combined output by the factor again under
KT, so the GPU experts carried it twice. The wrapper now scales its CPU part to
match the GPU runner, and top-k fusion follows the wrapped method. The
compressed-tensors NVFP4 CUTLASS path, which never applied the factor, now
applies it through the same runner hook.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import (
    StandardCombineInput,
    StandardDispatchOutput,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="extra-test-cpu-intel")

ROUTED_SCALING_FACTOR = 2.5
NUM_GPU_EXPERTS = 4


@pytest.fixture
def tp1_rank0():
    with (
        get_context().override_server_args(model_path="dummy", device="cpu"),
        get_parallel().override(tp_size=1, tp_rank=0),
    ):
        yield


def _wrap(gpu_method):
    from sglang.srt.layers.moe import kt_ep_wrapper

    with patch.object(kt_ep_wrapper, "KTRANSFORMERS_AVAILABLE", True):
        return kt_ep_wrapper.KTEPWrapperMethod(
            gpu_method, SimpleNamespace(num_gpu_experts=NUM_GPU_EXPERTS)
        )


@pytest.mark.parametrize("fused_in_topk", [False, True])
def test_cpu_experts_get_the_scale_the_gpu_runner_applies(tp1_rank0, fused_in_topk):
    torch.manual_seed(0)
    x = torch.randn(3, 8)
    gpu_out = torch.randn(3, 8)
    cpu_out = torch.randn(3, 8)
    gpu_method = SimpleNamespace(
        apply=lambda layer, dispatch_output: StandardCombineInput(gpu_out.clone())
    )
    method = _wrap(gpu_method)
    method.moe_runner_config = MoeRunnerConfig(
        routed_scaling_factor=ROUTED_SCALING_FACTOR
    )
    layer = SimpleNamespace(should_fuse_routed_scaling_factor_in_topk=fused_in_topk)
    dispatch_output = StandardDispatchOutput(
        hidden_states=x,
        hidden_states_scale=None,
        topk_output=StandardTopKOutput(
            topk_weights=torch.rand(3, 2),
            topk_ids=torch.tensor([[0, 5], [1, 2], [6, 7]], dtype=torch.int32),
            router_logits=torch.randn(3, 8),
        ),
    )

    with (
        patch.object(method, "submit"),
        patch.object(method, "sync", return_value=cpu_out),
    ):
        output = method.apply(layer, dispatch_output).hidden_states

    # Top-k fusion already scaled the weights the CPU experts used.
    cpu_scale = 1.0 if fused_in_topk else ROUTED_SCALING_FACTOR
    torch.testing.assert_close(output, gpu_out + cpu_scale * cpu_out)


def test_topk_fusion_follows_the_wrapped_method(tp1_rank0):
    from sglang.srt.layers.moe.fused_moe_triton.layer import (
        _fuses_routed_scaling_factor_in_topk,
    )
    from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod

    gpu = Fp8MoEMethod(
        Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    )
    for backend in (MoeRunnerBackend.CUTLASS, MoeRunnerBackend.TRITON):
        assert _fuses_routed_scaling_factor_in_topk(
            _wrap(gpu), backend
        ) == _fuses_routed_scaling_factor_in_topk(gpu, backend)
    # Fp8 + CUTLASS folds the factor into top-k; it must under KT too.
    assert _fuses_routed_scaling_factor_in_topk(_wrap(gpu), MoeRunnerBackend.CUTLASS)


@pytest.mark.parametrize("fused_in_topk", [False, True])
def test_ct_nvfp4_cutlass_applies_the_scale_unless_topk_fused(fused_in_topk):
    """The wrapper assumes the GPU runner scales; this CUTLASS path never did."""
    from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_nvfp4_moe import (
        CompressedTensorsW4A4Nvfp4MoE,
    )

    # Skip __init__: it requires a Blackwell GPU.
    scheme = object.__new__(CompressedTensorsW4A4Nvfp4MoE)
    scheme.use_flashinfer_trtllm = False
    scheme.moe_runner_config = MoeRunnerConfig()
    scheme.runner = SimpleNamespace(run=lambda dispatch_output, quant_info: quant_info)
    tensor = torch.zeros(1)
    layer = SimpleNamespace(
        _cutlass_swiglu_params=(None, None, None),
        should_fuse_routed_scaling_factor_in_topk=fused_in_topk,
        **{
            name: tensor
            for name in (
                "w13_weight",
                "w2_weight",
                "w13_input_scale_quant",
                "w13_weight_scale",
                "g1_alphas",
                "w2_input_scale_quant",
                "w2_weight_scale",
                "g2_alphas",
            )
        },
    )

    quant_info = scheme.apply_weights(
        layer, SimpleNamespace(hidden_states=torch.zeros(2, 4))
    )

    assert quant_info.apply_routed_scaling_factor is (not fused_in_topk)


def test_models_leave_kt_scaling_to_the_wrapper():
    """A model-side KT multiply scales the GPU experts a second time."""
    import sglang.srt.models

    offenders = [
        path.name
        for models_dir in map(Path, sglang.srt.models.__path__)
        for path in sorted(models_dir.rglob("*.py"))
        if "KTEPWrapperMethod" in path.read_text()
    ]
    assert offenders == []


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
