"""The gfx950 one-launch mHC boundary against AITER's chain (hc_post, then hc_pre with
the fused norm)."""

import functools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.layernorm import mhc
from sglang.kernels.ops.layernorm import mhc_post_pre_norm_gfx950 as kernel
from sglang.srt.configs.glm5_next import Glm5NextConfig
from sglang.srt.environ import envs
from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner_components.load_model_utils import (
    maybe_precompile_model_kernels_after_loading,
)
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

HC, HIDDEN = 4, 4096
MIX = (2 + HC) * HC
# Every team shape of the kernel, with a last set of 4 rows that is not full
ROWS = (1, 54, 121, 246, 318, 490, 638, 2050)
SETTINGS = dict(
    rms_eps=1e-5,
    hc_eps=1e-6,
    sinkhorn_iters=20,
    post_mult_value=2.0,
    out_norm_eps=1e-5,
)


def _operands(rows, seed):
    """hc_fn, and the kernel's operands with it packed: a sublayer output, the streams
    and coefficients of its read, and the parameters of the next read."""
    torch.manual_seed(seed)
    randn = functools.partial(torch.randn, device="cuda")
    hc_fn = (randn(MIX, HC * HIDDEN) * 0.01).to(torch.bfloat16).float()
    return hc_fn, SimpleNamespace(
        x=randn(rows, HIDDEN, dtype=torch.bfloat16),
        residual=randn(rows, HC * HIDDEN, dtype=torch.bfloat16),
        h_post=2.0 * torch.sigmoid(randn(rows, HC)),
        h_res=torch.softmax(randn(rows, HC, HC), dim=-1).flatten(1),
        hc_fn_packed=kernel.pack_hc_fn(hc_fn),
        hc_scale=torch.tensor([0.5, 0.25, 0.25], device="cuda"),
        # comb logits so far apart that the last step of the sinkhorn still moves h_res
        hc_base=torch.cat([randn(2 * HC) * 0.5, randn(HC * HC) * 4]),
        out_norm_weight=(torch.rand(HIDDEN, device="cuda") + 0.5).to(torch.bfloat16),
    )


def _boundary(ops):
    return kernel.mhc_post_pre_norm(**vars(ops), **SETTINGS)


def _two_boundaries(ops):
    """A boundary, and the next one with the first read for its sublayer output."""
    first = _boundary(ops)
    read = dict(zip(("x", "residual", "h_res", "h_post"), first, strict=True))
    return *first, *_boundary(SimpleNamespace(**{**vars(ops), **read}))


def _model():
    """GLM-5.3-Flash with two small dense layers and random weights, hc_fn not packed."""
    config = Glm5NextConfig(
        text_config=dict(
            vocab_size=64,
            num_hidden_layers=2,
            first_k_dense_replace=2,
            intermediate_size=64,
            linear_num_heads=2,
            linear_head_dim=16,
            mhc=True,
        ),
        vision_config=dict(hidden_size=64, num_heads=4, swiglu_limit=1.0),
        language_only=True,
    )
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        model = Glm5NextForConditionalGeneration(config)
    for param in model.parameters():
        param.data.normal_(std=0.1)
    return model


@torch.inference_mode()
def _run_boundaries(model):
    """The output of the model's layers with a stand-in for each sublayer."""
    torch.manual_seed(0)
    hidden = torch.randn(54, HIDDEN, device="cuda", dtype=torch.bfloat16)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE, residual_stream=ResidualStream()
    )
    for layer in model.model.layers:
        for boundary in (layer.attn_boundary, layer.ffn_boundary):
            hidden = boundary.finish(boundary.prepare(hidden, batch) / 2, batch)
    return hidden


@unittest.skipUnless(
    torch.cuda.is_available() and is_hip() and is_gfx95_supported(),
    "requires one gfx950 GPU",
)
class TestMhcPostPreNormGfx950(CustomTestCase):
    def setUp(self):
        mhc._AITER_MHC_RUNTIME_DISABLED = False
        aiter = envs.SGLANG_USE_AITER.override(True)
        aiter.__enter__()
        self.addCleanup(aiter.__exit__, None, None, None)
        # A kernel that does not build would silently leave a model on the chain.
        self.assertTrue(
            kernel.supported(hc_mult=HC, hidden_size=HIDDEN, dtype=torch.bfloat16)
            and kernel.load()
        )

    def test_matches_the_chain(self):
        """The streams must be the chain's bit for bit, since the two write them in
        turn; the read differs in fp32 summation order and in the sinkhorn's eps."""
        for rows in ROWS:
            with self.subTest(rows=rows):
                hc_fn, ops = _operands(rows, seed=rows)
                want_streams = mhc.hc_post(
                    ops.x, ops.residual, ops.h_post, ops.h_res, HC
                )
                *want_read, norm_fused = mhc.hc_pre(
                    want_streams,
                    hc_fn,
                    ops.hc_scale,
                    ops.hc_base,
                    HC,
                    out_norm_weight=ops.out_norm_weight,
                    **SETTINGS,
                )
                self.assertTrue(norm_fused, "the chain did not run in AITER")
                layer_input, streams, *coefficients = _boundary(ops)
                self.assertTrue(torch.equal(streams, want_streams))
                want_input, *want_coefficients = want_read
                torch.testing.assert_close(
                    layer_input, want_input, atol=2e-2, rtol=2e-2
                )
                # the RMSNorm's factor, whose error bf16 hides in single values
                torch.testing.assert_close(
                    layer_input.float().norm(dim=1),
                    want_input.float().norm(dim=1),
                    atol=0,
                    rtol=1e-4,
                )
                torch.testing.assert_close(
                    coefficients, want_coefficients, atol=5e-6, rtol=0
                )

    def test_equal_rows_get_equal_results(self):
        """The teams of a launch start with different columns. Their sums must not follow
        that order, or equal requests of a batch drift apart."""
        for rows in ROWS:
            with self.subTest(rows=rows):
                _, ops = _operands(1, seed=3)
                for name in ("x", "residual", "h_post", "h_res"):
                    setattr(ops, name, getattr(ops, name).repeat(rows, 1))
                for got in _boundary(ops):
                    self.assertTrue(torch.equal(got, got[:1].expand_as(got)))

    def test_streams_that_cancel_give_no_nan(self):
        """The square sum of a collapsed row that is zero comes out of the Gram matrix as
        rounding noise of either sign."""
        _, ops = _operands(64, seed=4)
        a, b = torch.randint(-8, 9, (2, 64, HIDDEN), device="cuda") * 64
        ops.x.zero_()
        ops.residual.copy_(torch.stack([a, b, -a - b, 0 * a], dim=1).flatten(1))
        ops.h_res.copy_(torch.eye(HC, device="cuda").flatten())
        for weight in (ops.hc_fn_packed, ops.hc_base):
            weight.zero_()  # the same factor for each stream
        self.assertTrue(_boundary(ops)[0].isfinite().all())

    def test_a_model_without_packed_weights_runs_the_chain(self):
        """A presharded dump restores the parameters alone, and CPU offload packs hc_fn on
        the host. Each boundary then has to run the chain, also the one for which the first
        layer deferred its write-back. After a dump the runner's hook packs hc_fn."""
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cuda", tp_size=1), role="test")
        group = SimpleNamespace(
            rank_in_group=0,
            world_size=1,
            is_first_rank=True,
            is_last_rank=True,
            all_gather_object=lambda obj: [obj],
        )
        get_parallel().override_permanently(tp_group=group, pp_group=group)
        with patch.object(kernel, "supported", return_value=False):
            chain = _model()
        want = _run_boundaries(chain)
        model = _model()
        model.load_state_dict(chain.state_dict())
        with self.subTest("restored from a dump"):
            self.assertTrue(torch.equal(_run_boundaries(model), want))
        with self.subTest("packed by the hook"):
            maybe_precompile_model_kernels_after_loading(model, "cuda")
            got = _run_boundaries(model)
            # the kernel's reads, which differ from the chain's in the last bits
            self.assertFalse(torch.equal(got, want))
            torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)
            # Captured graphs hold the packed copies: later loads must rewrite them.
            layer = model.model.layers[0]
            for name in ("hc_attn_fn", "hc_ffn_fn"):
                packed = getattr(layer, f"_{name}_packed")
                weight = getattr(layer, name).data.clone()
                for loaded in (-weight, weight):
                    model.load_weights([(f"model.layers.0.{name}", loaded)])
                    pointer = getattr(layer, f"_{name}_packed").data_ptr()
                    self.assertEqual(pointer, packed.data_ptr())
                    self.assertTrue(torch.equal(packed, kernel.pack_hc_fn(loaded)))
        with self.subTest("packed on the host"):
            for layer in model.model.layers:
                layer._hc_attn_fn_packed = layer._hc_attn_fn_packed.cpu()
                layer._hc_ffn_fn_packed = layer._hc_ffn_fn_packed.cpu()
            self.assertTrue(torch.equal(_run_boundaries(model), want))

    def test_graph_replay_reads_the_current_operands_and_weights(self):
        """A launch geometry, operand or message key fixed at capture would repeat the
        captured batch, and a weight load rewrites the packed hc_fn a graph holds."""
        for rows in (54, 246):
            with self.subTest(rows=rows):
                (_, live), (_, new) = _operands(rows, seed=1), _operands(rows, seed=2)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    got = _two_boundaries(live)
                for name, value in vars(new).items():
                    getattr(live, name).copy_(value)
                # Each boundary finds the messages of the one before it in its scratch.
                for _ in range(2):
                    graph.replay()
                for got_value, want in zip(got, _two_boundaries(new), strict=True):
                    self.assertTrue(torch.equal(got_value, want))


if __name__ == "__main__":
    unittest.main()
