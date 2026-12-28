"""Paging preserves the quantized rows and outputs of a stacked BF16 checkpoint."""

from dataclasses import replace

import pytest
import torch

from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci

register_xpu_ci(est_time=25, suite="extra-test-1-gpu-xpu")

if is_xpu():
    from sgl_kernel.utils import is_xe2_arch

    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.paged_experts.runners import SGL_KERNEL_XPU
    from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.moe.utils import initialize_moe_config
    from sglang.srt.layers.quantization.fp8 import Fp8Config
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        CudaGraphConfig,
        PhaseConfig,
    )
    from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
    from sglang.srt.server_args import ServerArgs


def _native_fp8_available():
    if not is_xpu():
        return False
    try:
        return is_xe2_arch()
    except RuntimeError as exc:
        if "Unsupported XPU architecture" not in str(exc):
            raise
        return False


pytestmark = pytest.mark.skipif(
    not _native_fp8_available(), reason="Requires Xe2 native MoE"
)

EXPERTS = 16
SLOTS = 8
HIDDEN = 256
INTERMEDIATE = 128
TOP_K = 4


def _load_layer(*, paged, graph=False):
    reset_context()
    args = ServerArgs(
        model_path="dummy",
        device="xpu",
        moe_runner_backend="auto",
        enable_paged_experts=paged,
        paged_experts_num_resident=SLOTS,
        cuda_graph_config=CudaGraphConfig(
            prefill=PhaseConfig(backend=Backend.DISABLED),
            decode=PhaseConfig(backend=Backend.FULL if graph else Backend.DISABLED),
        ),
    )
    publish(args, role="test", ranks=SpawnRanks(world_rank=0))
    initialize_moe_config()
    with torch.device("xpu"):
        layer = FusedMoE(
            num_experts=EXPERTS,
            hidden_size=HIDDEN,
            intermediate_size=INTERMEDIATE,
            layer_id=0,
            top_k=TOP_K,
            params_dtype=torch.bfloat16,
            quant_config=Fp8Config(is_checkpoint_fp8_serialized=False),
            uses_expert_location=False,
        )
    rng = torch.Generator().manual_seed(16)
    magnitudes = torch.linspace(0.01, 0.08, EXPERTS).view(-1, 1, 1)
    for name, shard, shape in (
        ("w13_weight", "w1", (INTERMEDIATE, HIDDEN)),
        ("w13_weight", "w3", (INTERMEDIATE, HIDDEN)),
        ("w2_weight", "w2", (HIDDEN, INTERMEDIATE)),
    ):
        param = getattr(layer, name)
        rows = (torch.randn((EXPERTS, *shape), generator=rng) * magnitudes).bfloat16()
        FusedMoE.load_stacked_expert_weights(
            param=param, loaded_weight=rows, weight_name=name, shard_id=shard
        )
    layer.quant_method.process_weights_after_loading(layer)
    if not paged:
        layer.quant_method.create_moe_runner(
            layer, replace(layer.moe_runner_config, inplace=False)
        )
    return layer


def _dispatch(ids):
    rng = torch.Generator().manual_seed(17)
    hidden = torch.randn((len(ids), HIDDEN), generator=rng, dtype=torch.bfloat16)
    return StandardDispatchOutput(
        hidden.to("xpu"),
        None,
        StandardTopKOutput(
            topk_weights=torch.tensor(
                [0.4, 0.3, 0.2, 0.1], dtype=torch.float32, device="xpu"
            ).repeat(len(ids), 1),
            topk_ids=torch.tensor(ids, dtype=torch.int32, device="xpu"),
            router_logits=None,
        ),
    )


@pytest.mark.parametrize("graph", [False, True], ids=["eager", "decode-graph"])
@torch.inference_mode()
def test_online_fp8_expert_paging(graph):
    try:
        _check_online_fp8_paging(graph)
    finally:
        reset_context()


def _check_online_fp8_paging(graph):
    reference = _load_layer(paged=False)
    paged = _load_layer(paged=True, graph=graph)
    method = paged.quant_method
    assert method.contract is SGL_KERNEL_XPU
    assert paged.w13_weight.shape[0] == paged.w2_weight.shape[0] == SLOTS
    assert paged.w13_weight.dtype == paged.w2_weight.dtype == torch.float8_e4m3fn
    host = method.store.host
    assert set(host) == {
        "w13_weight",
        "w2_weight",
        "w13_weight_scale",
        "w2_weight_scale",
    }
    for name, rows in host.items():
        assert rows.is_pinned()
        torch.testing.assert_close(
            rows.view(torch.uint8),
            getattr(reference, name).detach().cpu().view(torch.uint8),
            atol=0,
            rtol=0,
        )

    if graph:
        dispatch = _dispatch([[0, 1, 2, 3]])
        method.apply(paged, dispatch)
        torch.xpu.synchronize()
        capture = torch.xpu.XPUGraph()
        with torch.xpu.graph(capture):
            actual = method.apply(paged, dispatch).hidden_states
        ids = dispatch.topk_output.topk_ids
        ids.copy_(torch.tensor([[12, 13, 14, 15]], dtype=ids.dtype, device=ids.device))
        expected = reference.quant_method.apply(reference, dispatch).hidden_states
        for misses in (TOP_K, 0):
            capture.replay()
            assert method.device_executor.residency.count.item() == misses
            torch.testing.assert_close(actual, expected, atol=5e-4, rtol=0.01)
    else:
        one_wave = [[0, 3, 6, 10], [1, 3, 11, 12]]
        several_waves = [[2, 9, 12, 15], [0, 3, 11, 14], [6, 4, 5, 13]]
        for ids in (one_wave, several_waves, one_wave):
            dispatch = _dispatch(ids)
            expected = reference.quant_method.apply(reference, dispatch).hidden_states
            actual = method.apply(paged, dispatch).hidden_states
            torch.testing.assert_close(actual, expected, atol=5e-4, rtol=0.01)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
