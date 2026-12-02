"""
Tests the two opt-in SM90 kernels for Muse Spark's routed NVFP4 experts against
the Marlin MoE path they stand in front of (``MuseSpark1xFp4Experts._forward_marlin``),
on one layer of 32 local of 256 experts with random NVFP4 weights:

- decode sizes (256 rows or fewer), ``muse_spark_fp4_marlin_decode``: the same
  bits as the Marlin path, eagerly and by replaying a CUDA graph, when routing is
  spread over the experts; with every row on the same few experts the Marlin
  path's own bits depend on its route order, so that case is compared within a
  tolerance.
- prefill sizes (more than 256 rows), ``muse_spark_fp4_marlin_prefill``: FP32
  accumulation in another order, so the output is compared within a tolerance
  and must be the same bits on a second call.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=420, stage="base-b-kernel-unit", runner_config="1-gpu-large")

HIDDEN, LOCAL_EXPERTS, NUM_EXPERTS, TOP_K, RANK = 4096, 32, 256, 8, 5
# The decode kernel takes 8 to 256 rows; fewer rows stay on the Marlin path.
DECODE_ROWS = (8, 9, 16, 17, 32, 64, 100, 128, 200, 256)
# Relative L2 bound between two FP32-accumulated, BF16-stored paths that sum in another order.
CLOSE = 5e-3


def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(
            a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
        )
    )


def _build_layer():
    """One rank's experts module, filled without the model around it."""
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
        packed, scales, global_scales = [], [], []
        for _ in range(LOCAL_EXPERTS):
            weight, scale, global_scale, _ = make_nvfp4_weight_and_ref(n, k, dtype)
            packed.append(weight)
            scales.append(scale)
            global_scales.append(global_scale)
        for suffix, tensors in (
            ("weight", packed),
            ("weight_scale", scales),
            ("weight_scale_2", global_scales),
        ):
            setattr(
                layer,
                f"{prefix}_{suffix}",
                torch.nn.Parameter(torch.stack(tensors), requires_grad=False),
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
    # Both switches are opt-in: off, neither kernel is built or selected.
    assert not decode_experts_enabled(layer, HIDDEN, TOP_K)
    assert not prefill_experts_enabled(layer, HIDDEN)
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


def _inputs(generator, rows, kind="uniform"):
    x = torch.randn(rows, HIDDEN, generator=generator, device="cuda") / 20
    picked = torch.rand(rows, NUM_EXPERTS, generator=generator, device="cuda").topk(
        TOP_K, dim=-1
    )
    ids = picked.indices.to(torch.int32)
    if kind == "hot":
        # Every row goes to the same experts, half of them on this rank.
        start = RANK * LOCAL_EXPERTS
        local = [start + (7 * j) % LOCAL_EXPERTS for j in range(TOP_K // 2)]
        ids = torch.tensor(
            local + list(range(TOP_K - len(local))), device="cuda", dtype=torch.int32
        ).repeat(rows, 1)
    elif kind == "no_local":
        ids = ids % (RANK * LOCAL_EXPERTS)
    scores = (picked.values / picked.values.sum(-1, keepdim=True)).float()
    return x.to(torch.bfloat16).contiguous(), scores.contiguous(), ids.contiguous()


@unittest.skipIf(not _is_sm90(), "the routed-expert kernels require an SM90 GPU")
class TestMuseSparkFp4MarlinSm90(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.layer, cls.pre, cls.post = _build_layer()
        cls.generator = torch.Generator(device="cuda").manual_seed(27)

    def _marlin(self, x, scores, ids, pre):
        return self.layer._forward_marlin(
            x, scores, ids, self.post, pre_expert_norm=pre
        )

    def test_switches_select_the_kernels(self):
        self.assertTrue(self.layer._route_tile_decode)
        self.assertTrue(self.layer._wgmma_prefill)

    def test_expert_tp_declines(self):
        from sglang.srt.environ import envs
        from sglang.srt.layers.muse_spark.muse_spark_fp4_marlin_decode import (
            decode_experts_enabled,
        )
        from sglang.srt.layers.muse_spark.muse_spark_fp4_marlin_prefill import (
            prefill_experts_enabled,
        )

        with (
            patch.object(
                envs.SGLANG_ENABLE_MUSE_SPARK_MARLIN_DECODE_KERNEL, "get", lambda: True
            ),
            patch.object(
                envs.SGLANG_ENABLE_MUSE_SPARK_MARLIN_PREFILL_KERNEL, "get", lambda: True
            ),
            patch.object(self.layer, "expert_tp_size", 2),
        ):
            self.assertFalse(decode_experts_enabled(self.layer, HIDDEN, TOP_K))
            self.assertFalse(prefill_experts_enabled(self.layer, HIDDEN))

    def test_decode_sizes_equal_marlin_bits(self):
        from sglang.srt.layers.muse_spark.muse_spark_fp4_marlin_decode import (
            decode_experts_forward,
            experts_supported,
        )

        wrong = []
        for rows in DECODE_ROWS:
            for kind in ("uniform", "no_local"):
                for pre in (self.pre, None):
                    x, scores, ids = _inputs(self.generator, rows, kind)
                    self.assertTrue(
                        experts_supported(self.layer, x, scores, ids, self.post)
                    )
                    out = decode_experts_forward(
                        self.layer, x, scores, ids, self.post, pre_expert_norm=pre
                    )
                    if not _same_bits(out, self._marlin(x, scores, ids, pre)):
                        wrong.append((rows, kind, pre is not None))
        self.assertEqual(wrong, [])

    def test_fewer_than_eight_rows_stay_on_marlin(self):
        from sglang.srt.layers.muse_spark.muse_spark_fp4_marlin_decode import (
            experts_supported,
        )

        for rows in (1, 2, 7):
            x, scores, ids = _inputs(self.generator, rows)
            self.assertFalse(experts_supported(self.layer, x, scores, ids, self.post))
            out = self.layer(x, scores, ids, self.post, pre_expert_norm=self.pre)
            self.assertEqual(out.shape, (rows, HIDDEN))

    def test_decode_sizes_concentrated_routes(self):
        """Every row on the same four local experts: an expert spans several route
        tiles. The Marlin path's own bits then depend on the order its table
        builder gives the routes of one expert (it can differ between two calls),
        so this compares within a tolerance and requires this kernel, whose order
        is fixed, to repeat its bits."""
        from sglang.srt.layers.muse_spark.muse_spark_fp4_marlin_decode import (
            decode_experts_forward,
        )

        for rows in DECODE_ROWS:
            for pre in (self.pre, None):
                x, scores, ids = _inputs(self.generator, rows, "hot")
                out = decode_experts_forward(
                    self.layer, x, scores, ids, self.post, pre_expert_norm=pre
                )
                again = decode_experts_forward(
                    self.layer, x, scores, ids, self.post, pre_expert_norm=pre
                )
                self.assertTrue(_same_bits(out, again), (rows, pre is not None))
                reference = self._marlin(x, scores, ids, pre).float()
                error = (out.float() - reference).norm() / reference.norm()
                self.assertLess(error.item(), CLOSE, (rows, pre is not None))

    def test_decode_sizes_replay_in_cuda_graph(self):
        wrong = []
        for rows in (8, 32, 128, 256):
            x, scores, ids = _inputs(self.generator, rows)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self.layer(x, scores, ids, self.post, pre_expert_norm=self.pre)
            for _ in range(2):
                x2, scores2, ids2 = _inputs(self.generator, rows)
                x.copy_(x2)
                scores.copy_(scores2)
                ids.copy_(ids2)
                graph.replay()
                torch.cuda.synchronize()
                if not _same_bits(out, self._marlin(x, scores, ids, self.pre)):
                    wrong.append(rows)
        self.assertEqual(wrong, [])

    def test_prefill_sizes_close_to_marlin_and_repeatable(self):
        from sglang.srt.layers.muse_spark.muse_spark_fp4_marlin_prefill import (
            prefill_experts_forward,
            prefill_experts_supported,
        )

        for rows in (257, 512, 1000, 2048, 4096):
            for kind in ("uniform", "hot"):
                for pre in (self.pre, None):
                    x, scores, ids = _inputs(self.generator, rows, kind)
                    self.assertTrue(
                        prefill_experts_supported(
                            self.layer, x, ids, self.post, None, None
                        )
                    )
                    kept = x.clone()
                    out = prefill_experts_forward(
                        self.layer, x, scores, ids, self.post, pre_expert_norm=pre
                    )
                    again = prefill_experts_forward(
                        self.layer, x, scores, ids, self.post, pre_expert_norm=pre
                    )
                    reference = self._marlin(x, scores, ids, pre)
                    self.assertTrue(_same_bits(x, kept), "the input was written")
                    self.assertTrue(_same_bits(out, again), (rows, kind))
                    self.assertTrue(torch.isfinite(out.float()).all())
                    error = (out.float() - reference.float()).norm()
                    self.assertLess(
                        (error / reference.float().norm().clamp_min(1e-30)).item(),
                        CLOSE,
                        (rows, kind, pre is not None),
                    )

    def test_module_forward_dispatches_by_row_count(self):
        x, scores, ids = _inputs(self.generator, 512)
        with patch(
            "sglang.srt.layers.muse_spark.muse_spark_fp4_marlin_prefill.prefill_experts_forward",
            return_value="prefill",
        ):
            self.assertEqual(
                self.layer(x, scores, ids, self.post, pre_expert_norm=self.pre),
                "prefill",
            )
        x, scores, ids = _inputs(self.generator, 16)
        with patch(
            "sglang.srt.layers.muse_spark.muse_spark_fp4_marlin_decode.decode_experts_forward",
            return_value="decode",
        ):
            self.assertEqual(
                self.layer(x, scores, ids, self.post, pre_expert_norm=self.pre),
                "decode",
            )
        with (
            patch.object(self.layer, "_route_tile_decode", False),
            patch.object(self.layer, "_wgmma_prefill", False),
        ):
            for rows in (16, 512):
                x, scores, ids = _inputs(self.generator, rows)
                out = self.layer(x, scores, ids, self.post, pre_expert_norm=self.pre)
                self.assertTrue(_same_bits(out, self._marlin(x, scores, ids, self.pre)))


if __name__ == "__main__":
    unittest.main()
