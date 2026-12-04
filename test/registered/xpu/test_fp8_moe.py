"""Native FP8 MoE on XPU with synthetic expert weights."""

from dataclasses import replace

import pytest
import torch

from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci

register_xpu_ci(est_time=30, suite="extra-test-1-gpu-xpu")

if is_xpu():
    from sgl_kernel.utils import is_xe2_arch

    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.moe.utils import initialize_moe_config
    from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        CudaGraphConfig,
        PhaseConfig,
    )
    from sglang.srt.runtime_context import (
        SpawnRanks,
        get_parallel,
        publish,
        reset_context,
    )
    from sglang.srt.server_args import ServerArgs


def _has_native_fp8_moe():
    if not is_xpu():
        return False
    try:
        return is_xe2_arch()
    except RuntimeError as exc:
        if "Unsupported XPU architecture" not in str(exc):
            raise
        return False


pytestmark = pytest.mark.skipif(
    not _has_native_fp8_moe(), reason="Requires the Xe2 native FP8 MoE kernel"
)


@pytest.fixture(params=[False, True], ids=["online", "block"])
def block_fp8(request):
    return request.param


@pytest.fixture(autouse=True)
def _runtime_context():
    reset_context()
    yield
    reset_context()


NUM_EXPERTS = 16
HIDDEN_SIZE = 256
INTERMEDIATE_SIZE = 128
TOP_K = 4


def _checkpoint_weights(rng, block_fp8):
    weights = []
    for name, shard, shape in (
        ("w13_weight", "w1", (INTERMEDIATE_SIZE, HIDDEN_SIZE)),
        ("w13_weight", "w3", (INTERMEDIATE_SIZE, HIDDEN_SIZE)),
        ("w2_weight", "w2", (HIDDEN_SIZE, INTERMEDIATE_SIZE)),
    ):
        rows = torch.randn((NUM_EXPERTS, *shape), generator=rng, dtype=torch.bfloat16)
        if block_fp8:
            rows = (rows * 32).to(torch.float8_e4m3fn)
            blocks = tuple(dim // 128 for dim in shape)
            scales = torch.rand((NUM_EXPERTS, *blocks), generator=rng) * 0.002 + 0.0005
            weights.append((f"{name}_scale_inv", shard, scales))
        else:
            rows = rows * 0.05
        weights.append((name, shard, rows))
    return weights


def _load_layer(weights, block_fp8, *, paged=False):
    args = ServerArgs(
        model_path="dummy",
        device="xpu",
        moe_runner_backend="auto",
        enable_paged_experts=paged,
        paged_experts_num_resident=8,
        cuda_graph_config=CudaGraphConfig(
            prefill=PhaseConfig(backend=Backend.DISABLED),
            decode=PhaseConfig(backend=Backend.DISABLED),
        ),
    )
    publish(args, role="test", ranks=SpawnRanks(world_rank=0))
    initialize_moe_config()
    with torch.device("xpu"):
        layer = FusedMoE(
            num_experts=NUM_EXPERTS,
            hidden_size=HIDDEN_SIZE,
            intermediate_size=INTERMEDIATE_SIZE,
            layer_id=0,
            top_k=TOP_K,
            params_dtype=torch.bfloat16,
            quant_config=Fp8Config(
                is_checkpoint_fp8_serialized=block_fp8,
                weight_block_size=[128, 128] if block_fp8 else None,
            ),
            uses_expert_location=False,
        )
    for name, shard, rows in weights:
        param = getattr(layer, name)
        for expert, row in enumerate(rows):
            param.weight_loader(param, row, name, shard, expert_id=expert)
    layer.quant_method.process_weights_after_loading(layer)
    return layer


def _dispatch(ids, rng):
    hidden_states = torch.randn(
        (len(ids), HIDDEN_SIZE), generator=rng, dtype=torch.bfloat16
    ).to("xpu")
    topk = StandardTopKOutput(
        topk_weights=torch.tensor(
            [0.4, 0.3, 0.2, 0.1], dtype=torch.float32, device="xpu"
        ).repeat(len(ids), 1),
        topk_ids=torch.tensor(ids, dtype=torch.int32, device="xpu"),
        router_logits=None,
    )
    return StandardDispatchOutput(hidden_states, None, topk)


def _apply(layer, dispatch, **runner_options):
    method = layer.quant_method
    method.create_moe_runner(
        layer, replace(layer.moe_runner_config, inplace=False, **runner_options)
    )
    return method.apply(layer, dispatch).hidden_states


@torch.inference_mode()
def test_fp8_moe_no_combine(block_fp8):
    rng = torch.Generator().manual_seed(8)
    layer = _load_layer(_checkpoint_weights(rng, block_fp8), block_fp8)
    dispatch = _dispatch([[8, 3, 6, 10], [1, 3, -1, 10]], rng)
    topk = dispatch.topk_output
    routed_scaling_factor = 1.5
    for keep_weight in (False, True):
        weights = (
            topk.topk_weights if keep_weight else torch.ones_like(topk.topk_weights)
        )
        # One top-1 call per column checks the original token and route order.
        expected = torch.stack(
            [
                _apply(
                    layer,
                    dispatch._replace(
                        topk_output=topk._replace(
                            topk_ids=topk.topk_ids[:, route : route + 1],
                            topk_weights=weights[:, route : route + 1],
                        )
                    ),
                )
                for route in range(TOP_K)
            ],
            dim=1,
        )
        actual = _apply(
            layer,
            dispatch,
            no_combine=True,
            no_combine_keep_router_weight=keep_weight,
            routed_scaling_factor=routed_scaling_factor,
        )
        torch.testing.assert_close(actual, expected, atol=5e-4, rtol=0.01)
        if keep_weight:
            combined = _apply(
                layer, dispatch, routed_scaling_factor=routed_scaling_factor
            )
            recombined = actual.sum(dim=1, dtype=torch.float32) * routed_scaling_factor
            # Top-1 results round to BF16 before the sum.
            torch.testing.assert_close(
                combined, recombined.bfloat16(), atol=1e-3, rtol=0.01
            )

    empty = dispatch._replace(
        hidden_states=dispatch.hidden_states[:0],
        topk_output=topk._replace(
            topk_ids=topk.topk_ids[:0], topk_weights=topk.topk_weights[:0]
        ),
    )
    assert _apply(layer, empty, no_combine=True).shape == (0, TOP_K, HIDDEN_SIZE)


@torch.inference_mode()
@pytest.mark.parametrize(
    ("block_fp8", "load_time_fp8"),
    [(False, False), (True, False), (False, True)],
    ids=["online", "block", "online-with-load-time-method"],
)
def test_fp8_moe_paged(block_fp8, load_time_fp8, monkeypatch):
    rng = torch.Generator().manual_seed(16)
    weights = _checkpoint_weights(rng, block_fp8)
    reference = _load_layer(weights, block_fp8)
    if load_time_fp8:

        class LoadTimeFp8MoEMethod(Fp8MoEMethod):
            def create_weights(self, *args, **kwargs):
                raise AssertionError(
                    "Paged experts must stage checkpoint weights first"
                )

        monkeypatch.setattr(
            Fp8Config,
            "get_quant_method",
            lambda config, layer, prefix: LoadTimeFp8MoEMethod(config),
        )
    paged = _load_layer(weights, block_fp8, paged=True)

    base_method = paged.quant_method.base_method
    assert base_method.get_moe_runner_backend(paged).is_intel_xpu()
    assert base_method.moe_runner_config.num_experts == 8
    assert base_method.moe_runner_config.num_local_experts == 8
    assert paged.w13_weight.shape[0] == paged.w2_weight.shape[0] == 8
    assert paged.w13_weight.dtype == paged.w2_weight.dtype == torch.float8_e4m3fn
    host = paged.quant_method.store.host
    scale = "weight_scale_inv" if block_fp8 else "weight_scale"
    assert set(host) == {
        "w13_weight",
        "w2_weight",
        f"w13_{scale}",
        f"w2_{scale}",
    }
    for name, rows in host.items():
        assert rows.is_pinned()
        torch.testing.assert_close(
            rows.view(torch.uint8),
            getattr(reference, name).detach().cpu().view(torch.uint8),
            atol=0,
            rtol=0,
        )

    first = [[0, 3, 6, 10], [1, 3, -1, 10]]
    multiple_waves = [[2, 9, 12, 15], [0, 3, 11, 14], [6, 4, -1, 13]]
    for ids in (first, multiple_waves, first, [[-1] * TOP_K]):
        dispatch = _dispatch(ids, rng)
        entries = _apply(
            reference, dispatch, no_combine=True, no_combine_keep_router_weight=True
        )
        expected = entries.sum(dim=1, dtype=torch.float32).bfloat16()
        with get_parallel().override(tp_group=None):
            actual = paged(dispatch.hidden_states, dispatch.topk_output)
        torch.testing.assert_close(actual, expected, atol=5e-4, rtol=0.01)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
