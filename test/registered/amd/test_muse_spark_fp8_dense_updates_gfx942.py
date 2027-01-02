"""Muse Spark's FP8 weight copies on gfx942: refilled in place by a weight reload, refused for a direct update, not
used under a LoRA wrapper or in batch-invariant mode, and not allocated when no GEMM reads them."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton
from torch import nn

from sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm import rowmajor_gemm_partials
from sglang.srt.configs.muse_spark import MuseSparkTextConfig
from sglang.srt.layers.linear import RowParallelLinear
from sglang.srt.layers.quantization import unquant
from sglang.srt.lora.layers import RowParallelLinearWithLoRA
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.rocm_muse_spark import model as muse
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils import is_gfx942_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd")

_QKV_SHAPES = {(4608, 8192), (2304, 8192)}
_O_SHAPES = {(8192, 2048), (8192, 1024)}


def _tp(size):
    """Rank 0 of an attention TP group of ``size``; these tests stop before any collective."""
    group = SimpleNamespace(rank_in_group=0, world_size=size, cpu_group=None)
    return get_parallel().override(
        tp_size=size,
        tp_rank=0,
        tp_group=group,
        attn_tp_size=size,
        attn_tp_rank=0,
        attn_tp_group=group,
        moe_ep_size=size,
        moe_ep_rank=0,
        moe_tp_size=1,
        pp_size=1,
        pp_rank=0,
    )


def _o_proj(tp_size):
    """The attention O projection of one rank, its FP8 copy made by the weight loader's post-processing."""
    unquant.register_gfx950_unquantized_gemm_shapes(
        fp8_weights=muse._fp8_weight_shapes()
    )
    with torch.device("cuda"):
        proj = RowParallelLinear(
            8192,
            8192,
            bias=False,
            params_dtype=torch.bfloat16,
            parallel_group="attn_tp",
        )
    proj.weight.data.normal_(std=0.02)
    proj.quant_method.process_weights_after_loading(proj)
    return proj


def _project(o_proj, x, tp_size):
    """The attention's O projection of ``x`` in a decode or verify batch, before the TP reduction."""
    attention = SimpleNamespace(o_proj=o_proj, tp_size=tp_size)
    prefill_fp8 = muse._prefill_fp8_rows(None, x.shape[0])
    return muse.MuseSpark1xAttention._project_output(
        attention, x, prefill_fp8, reduce=False
    )


@unittest.skipUnless(torch.cuda.is_available() and is_gfx942_supported(), "gfx942 only")
class TestMuseSparkFp8DenseUpdatesGfx942(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        shapes = patch.object(unquant, "_gfx950_fp8w_weight_shapes", set())
        shapes.start()
        self.addCleanup(shapes.stop)

    def _assert_reload_reaches_graph(self, run, x, weight, reload):
        run(x)  # load the kernels before the capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run(x)
        for value in (1.0, -2.0):
            weight.fill_(value)
            reload()
            graph.replay()
            torch.cuda.synchronize()
            # x is one-hot, so every output element is the weight itself.
            self.assertTrue(bool((out == value).all()), value)

    @torch.no_grad()
    def test_reload_reaches_captured_graph(self):
        with torch.device("cuda"):
            pooler = nn.Linear(8192, 4096, bias=False, dtype=torch.bfloat16)
            unpooler = nn.Linear(4096, 8192, bias=False, dtype=torch.bfloat16)
        pooler.small_m_fp8_weight = unpooler.small_m_fp8_weight = None
        moe = SimpleNamespace(
            pre_expert_proj=pooler,
            post_expert_proj=unpooler,
            router_pooler_fp8_weight=None,
        )

        def reload_moe():
            muse._prepare_prefill_fp8_projections(moe)

        reload_moe()
        for proj in (pooler, unpooler):
            with self.subTest(shape=tuple(proj.weight.shape)):
                self.assertIsNotNone(proj.small_m_fp8_weight)
                x = torch.eye(24, proj.in_features, device="cuda", dtype=torch.bfloat16)
                self._assert_reload_reaches_graph(
                    lambda x: muse._unpool(x, proj, True),
                    x,
                    proj.weight.data,
                    reload_moe,
                )
        for tp_size, rows in ((4, 24), (8, 96)):
            with self.subTest(o_proj_tp=tp_size), _tp(tp_size):
                proj = _o_proj(tp_size)
                self.assertIsNotNone(proj.small_m_fp8_weight)
                x = torch.eye(
                    rows, 8192 // tp_size, device="cuda", dtype=torch.bfloat16
                )
                self._assert_reload_reaches_graph(
                    lambda x: _project(proj, x, tp_size),
                    x,
                    proj.weight.data,
                    lambda: proj.quant_method.process_weights_after_loading(proj),
                )

    def test_direct_update_is_refused_before_writing(self):
        with published_topology(tp_size=4), _tp(4), torch.device("meta"):
            model = muse.MuseSparkTextForCausalLM(
                MuseSparkTextConfig(num_hidden_layers=1)
            )
        unpooler = model.model.layers[0].mlp.post_expert_proj.to_empty(device="cuda")
        unpooler.weight.data.fill_(1)
        name = next(n for n, p in model.named_parameters() if p is unpooler.weight)
        updater = WeightUpdater(
            tp_rank=0,
            device="cuda",
            gpu_id=0,
            model_config=None,
            custom_weight_loaders={},
            get_model=lambda: model,
            update_model_fields=lambda **_: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: None,
            weight_scope=nullcontext,
        )
        new = [(name, torch.full_like(unpooler.weight.data, -2))]
        ok, message = updater.update_weights_from_tensor(new, load_format="direct")
        self.assertFalse(ok)
        self.assertIn("direct", message)
        self.assertTrue(bool((unpooler.weight == 1).all()))

    @torch.no_grad()
    def test_lora_wrapped_o_proj_runs_the_wrapper(self):
        backend = SimpleNamespace(get_batch_info=lambda: None)
        for tp_size in (4, 8):
            with _tp(tp_size):
                proj = _o_proj(tp_size)
                wrapped = RowParallelLinearWithLoRA(proj, backend)
                for rows in (16, 17, 24, 95, 96):
                    with self.subTest(tp_size=tp_size, rows=rows):
                        x = torch.randn(rows, 8192 // tp_size, device="cuda").to(
                            torch.bfloat16
                        )
                        with patch.object(
                            wrapped, "forward", wraps=wrapped.forward
                        ) as forward:
                            out = _project(wrapped, x, tp_size)
                        forward.assert_called_once()
                        expected, _ = proj(x, skip_all_reduce=True)
                        self.assertTrue(torch.equal(out, expected))

    @torch.no_grad()
    def test_batch_invariant_mode_keeps_one_precision(self):
        for tp_size in (4, 8):
            with self.subTest(tp_size=tp_size), _tp(tp_size):
                proj = _o_proj(tp_size)
                # Every output is the first coordinate, which FP8 rounds next to the larger second one.
                weight = torch.zeros_like(proj.weight.data)
                weight[:, 0] = 1
                proj.weight.data.copy_(weight)
                proj.quant_method.process_weights_after_loading(proj)
                token = torch.zeros(8192 // tp_size, device="cuda")
                token[0], token[1] = 0.30078125, 1.0

                def outputs(rows):
                    x = token.to(torch.bfloat16).expand(rows, -1).contiguous()
                    return _project(proj, x, tp_size)

                threshold = 17 if tp_size == 4 else 96
                self.assertFalse(bool((outputs(threshold) == token[0]).any()))
                with patch.object(
                    muse, "is_batch_invariant_mode_enabled", return_value=True
                ):
                    for rows in (16, 17, 95, 96):
                        self.assertTrue(bool((outputs(rows) == token[0]).all()), rows)

    def test_copies_are_made_only_for_a_consumer(self):
        # (dense FP8, prefill FP8, batch-invariant) -> shapes with a copy
        cases = {
            (True, True, False): _QKV_SHAPES | _O_SHAPES,
            (True, True, True): set(),
            (True, False, False): set(),
            (False, False, False): set(),
        }
        for (dense, prefill, invariant), expected in cases.items():
            with (
                self.subTest(dense=dense, prefill=prefill, invariant=invariant),
                patch.object(muse, "_GFX942_DENSE_FP8", dense),
                patch.object(muse, "_PREFILL_DENSE_FP8", prefill),
                patch.object(
                    muse, "is_batch_invariant_mode_enabled", return_value=invariant
                ),
                patch.object(unquant, "_gfx950_fp8w_weight_shapes", set()),
            ):
                unquant.register_gfx950_unquantized_gemm_shapes(
                    fp8_weights=muse._fp8_weight_shapes()
                )
                made = set()
                for shape in _QKV_SHAPES | _O_SHAPES:
                    layer = nn.Module()
                    layer.weight = nn.Parameter(
                        torch.zeros(shape, device="cuda", dtype=torch.bfloat16),
                        requires_grad=False,
                    )
                    before = torch.cuda.memory_allocated()
                    unquant.UnquantizedLinearMethod().process_weights_after_loading(
                        layer
                    )
                    grown = torch.cuda.memory_allocated() - before
                    if layer.small_m_fp8_weight is not None:
                        made.add(shape)
                    else:
                        self.assertEqual(grown, 0)
                self.assertEqual(made, expected)
                # What is allocated is what decode and verify read.
                self.assertEqual(muse._prefill_fp8_rows(None, 4096), bool(expected))

    def test_deterministic_flag_stops_the_copies_at_load(self):
        """The weights load before the runner turns batch-invariant mode on, so the server flag has to decide."""
        with published_topology(tp_size=4):
            self.assertEqual(set(muse._fp8_weight_shapes()), _QKV_SHAPES | _O_SHAPES)
            with get_exec().deterministic.override(enable_deterministic_inference=True):
                self.assertEqual(muse._fp8_weight_shapes(), ())

    @torch.no_grad()
    def test_row_major_gemm_fits_lds_with_async_copy(self):
        packed = torch.randn(4608, 8192, device="cuda").to(torch.bfloat16)
        for rows in (64, 128):
            with self.subTest(rows=rows):
                x = torch.randn(rows, 8192, device="cuda").to(torch.bfloat16)
                expected = rowmajor_gemm_partials(x, packed)
                with patch.dict("os.environ", {"TRITON_HIP_USE_ASYNC_COPY": "1"}):
                    self.assertTrue(triton.knobs.amd.use_async_copy)
                    out = rowmajor_gemm_partials(x, packed)
                self.assertTrue(torch.equal(out, expected))


if __name__ == "__main__":
    unittest.main()
