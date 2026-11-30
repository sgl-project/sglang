"""Muse Spark's routed NVFP4 experts on SM90 (one EP 8 rank: 32 local of 256
experts, hidden 4096, top-k 8): the opt-in route-tile decode kernel (256 rows or
fewer) and the WGMMA prefill kernel (more rows) against the Marlin MoE path
(``MuseSpark1xFp4Experts._forward_marlin``), per row count.

Random NVFP4 weights and uniformly random routes, so a rank sees one eighth of
the routes, as at EP 8. Each provider runs the whole expert call: route tables,
pre-expert RMSNorm, both grouped GEMMs, SiLU(gate) * up, and the post-expert norm
with the weighted sum.
"""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.utils import cache_once
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=240, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)

HIDDEN, LOCAL_EXPERTS, NUM_EXPERTS, TOP_K, RANK = 4096, 32, 256, 8, 5


@cache_once
def _layer():
    from sglang.srt.environ import envs
    from sglang.srt.layers.muse_spark.muse_spark_fp4_marlin_decode import (
        decode_experts_enabled,
    )
    from sglang.srt.layers.muse_spark.muse_spark_fp4_marlin_prefill import (
        prefill_experts_enabled,
    )
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNorm,
        MuseSpark1xRMSNormWithInputScale,
    )
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        prepare_moe_nvfp4_layer_for_marlin,
    )
    from sglang.test.test_marlin_utils import make_nvfp4_weight_and_ref

    torch.manual_seed(1130)
    dtype = torch.bfloat16
    layer = MuseSpark1xFp4Experts.__new__(MuseSpark1xFp4Experts)
    torch.nn.Module.__init__(layer)
    layer.quant_config = SimpleNamespace(group_size=16)
    layer.moe_runner_config = SimpleNamespace(is_gated=True)
    layer.params_dtype = dtype
    layer.expert_tp_size = 1
    layer.use_marlin = True
    layer.hidden_size = HIDDEN
    layer.top_k = TOP_K
    layer.intermediate_size_per_partition = HIDDEN
    layer.num_local_experts = LOCAL_EXPERTS
    layer.global_num_experts = NUM_EXPERTS
    layer._sm_major = torch.cuda.get_device_capability()[0]
    expert_map = torch.full((NUM_EXPERTS,), -1, dtype=torch.int32, device="cuda")
    start = RANK * LOCAL_EXPERTS
    expert_map[start : start + LOCAL_EXPERTS] = torch.arange(
        LOCAL_EXPERTS, dtype=torch.int32
    )
    layer._expert_map = expert_map
    for prefix, n, k in (("w13", 2 * HIDDEN, HIDDEN), ("w2", HIDDEN, HIDDEN)):
        parts = [
            make_nvfp4_weight_and_ref(n, k, dtype)[:3] for _ in range(LOCAL_EXPERTS)
        ]
        for index, suffix in enumerate(("weight", "weight_scale", "weight_scale_2")):
            setattr(
                layer,
                f"{prefix}_{suffix}",
                torch.nn.Parameter(
                    torch.stack([part[index] for part in parts]), requires_grad=False
                ),
            )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    pre = MuseSpark1xRMSNorm(HIDDEN, eps=1e-6).to(device="cuda", dtype=dtype)
    post = MuseSpark1xRMSNormWithInputScale(HIDDEN, eps=1e-6).to(
        device="cuda", dtype=dtype
    )
    for norm in (pre, post):
        norm.weight.data.copy_(
            torch.linspace(0.5, 1.5, HIDDEN, device="cuda", dtype=dtype)
        )
    layer._post_expert_norm = post
    layer._post_expert_norm_weight = post.weight.detach()
    layer._post_expert_norm_eps = post.eps
    layer._post_expert_norm_weight_first = True
    layer._marlin_weight_overlap = True
    with (
        patch.object(
            envs.SGLANG_ENABLE_MUSE_SPARK_MARLIN_DECODE_KERNEL, "get", lambda: True
        ),
        patch.object(
            envs.SGLANG_ENABLE_MUSE_SPARK_MARLIN_PREFILL_KERNEL, "get", lambda: True
        ),
    ):
        layer._route_tile_decode = decode_experts_enabled(layer, HIDDEN, TOP_K)
        layer._wgmma_prefill = prefill_experts_enabled(layer, HIDDEN)
    return layer, pre, post


@marker.parametrize(
    "rows", [1, 8, 32, 64, 128, 256, 512, 2048, 8192, 16384], [8, 256, 2048]
)
@marker.benchmark("provider", ["marlin", "kernel"], gate=["kernel"])
def benchmark(rows, provider):
    layer, pre, post = _layer()
    x = (torch.randn(rows, HIDDEN, device="cuda") / 20).to(torch.bfloat16)
    picked = torch.rand(rows, NUM_EXPERTS, device="cuda").topk(TOP_K, dim=-1)
    ids = picked.indices.to(torch.int32).contiguous()
    scores = (picked.values / picked.values.sum(-1, keepdim=True)).float().contiguous()

    if provider == "marlin":

        def fn(x):
            return layer._forward_marlin(x, scores, ids, post, pre_expert_norm=pre)

    else:
        selected = layer._route_tile_decode if rows <= 256 else layer._wgmma_prefill
        if not selected:
            marker.skip("the kernel is not selected for this layer on this device")

        def fn(x):
            return layer(x, scores, ids, post, pre_expert_norm=pre)

    # the decode kernel forks a second CUDA stream, which a graph capture handles;
    # large prefill passes run eagerly in the server
    return marker.do_bench(
        fn, input_args=(x,), use_cuda_graph=rows <= 256, memory_args=None
    )


if __name__ == "__main__":
    if not torch.cuda.is_available() or not current_arch().is_sm(9):
        print("The routed-expert kernels require an SM90 GPU. Skipping.")
    else:
        benchmark.run()
