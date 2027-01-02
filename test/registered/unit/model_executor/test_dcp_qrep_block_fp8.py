"""Which block-FP8 linears the DCP owned route takes: --dcp-replicate-q-proj
gathers q_b_proj only when an aiter-preshuffled weight can be unshuffled, and
project-before-merge admits the same block-FP8 o_proj (not Marlin or MXFP8).
A model with a replica on any PP stage refuses online weight updates."""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

import unittest  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest import mock  # noqa: E402

import torch  # noqa: E402

from sglang.srt.layers.quantization import unquant_hip  # noqa: E402
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod  # noqa: E402
from sglang.srt.layers.quantization.fp8_utils import is_block_fp8_linear  # noqa: E402
from sglang.srt.layers.quantization.unquant import (  # noqa: E402
    UnquantizedLinearMethod,
)
from sglang.srt.model_executor import model_runner  # noqa: E402
from sglang.srt.model_executor.model_runner import _is_block_fp8  # noqa: E402
from sglang.srt.model_executor.model_runner_components.weight_updater import (  # noqa: E402
    _unsupported_derived_weight_cache_error,
)


def _method(*, marlin=False, mxfp8=False):
    method = Fp8LinearMethod(
        Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    )
    # __init__ resolves these two from the running platform, which a CPU test
    # cannot vary; is_block_fp8_linear reads them plus weight_block_size.
    method.use_marlin = marlin
    method.use_mxfp8 = mxfp8
    return method


def _layer(
    n=256,
    k=512,
    *,
    preshuffled=False,
    marlin=False,
    mxfp8=False,
    scale_dtype=torch.float32,
):
    layer = SimpleNamespace(
        quant_method=_method(marlin=marlin, mxfp8=mxfp8),
        weight=torch.empty(n, k, dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.empty(
            (n + 127) // 128, (k + 127) // 128, dtype=scale_dtype
        ),
    )
    if preshuffled:
        layer.aiter_bpreshuffled = True
    return layer


class TestDcpQrepBlockFp8(CustomTestCase):
    def test_block_fp8_linear(self):
        self.assertTrue(is_block_fp8_linear(_layer()))
        self.assertFalse(is_block_fp8_linear(_layer(marlin=True)))
        self.assertFalse(is_block_fp8_linear(_layer(mxfp8=True)))
        bf16 = _layer()
        bf16.weight = torch.empty(256, 512, dtype=torch.bfloat16)
        self.assertFalse(is_block_fp8_linear(bf16))

    def test_preshuffled_q_b_proj_needs_the_aiter_tile(self):
        self.assertTrue(_is_block_fp8(_layer(preshuffled=True)))
        self.assertTrue(_is_block_fp8(_layer(n=136, k=512)))
        self.assertFalse(_is_block_fp8(_layer(n=136, k=512, preshuffled=True)))
        self.assertFalse(_is_block_fp8(_layer(n=256, k=528, preshuffled=True)))
        self.assertFalse(_is_block_fp8(_layer(preshuffled=True, marlin=True)))
        # gfx1250 preshuffles with an e8m0 scale the replica cannot re-prepare.
        self.assertFalse(
            _is_block_fp8(_layer(preshuffled=True, scale_dtype=torch.float8_e8m0fnu))
        )

    def _update_error(self, layers, peers=(), draft=False):
        """Prepare a model of ``layers`` and ask the updater whether it may write;
        ``peers`` is how many layers each other PP stage replicated."""
        model = torch.nn.Module()
        for i, layer in enumerate(layers):
            model.add_module(str(i), layer)
        parallel = SimpleNamespace(
            dcp_group=SimpleNamespace(
                world_size=2,
                rank_in_group=0,
                all_gather=lambda t, dim: torch.cat([t, t], dim=dim),
            ),
            pp_group=SimpleNamespace(all_gather_object=lambda n: [n, *peers]),
        )
        if draft:
            # Only the last stage builds a draft, so asking the others would hang.
            parallel.pp_group = None
        runner = SimpleNamespace(model=model, is_draft_worker=draft)
        with (
            mock.patch.object(model_runner, "get_parallel", return_value=parallel),
            mock.patch.object(unquant_hip, "a16w16_bmm_uses_gluon", return_value=False),
        ):
            model_runner.ModelRunner._prepare_replicated_q_proj(runner)
        return _unsupported_derived_weight_cache_error(model)

    @staticmethod
    def _mla(*, replicable):
        q_b_proj = torch.nn.Module()
        dtype = torch.bfloat16 if replicable else torch.float8_e4m3fn
        q_b_proj.weight = torch.nn.Parameter(
            torch.zeros(4, 8, dtype=dtype), requires_grad=False
        )
        # Per-tensor FP8 Q is one of the layouts that keep the Q all-gather.
        q_b_proj.quant_method = UnquantizedLinearMethod() if replicable else object()
        mla = torch.nn.Module()
        mla.supports_dcp_replicated_q_proj = True
        mla.has_q_b_proj = True
        mla.q_b_proj = q_b_proj
        mla.w_kc = torch.zeros(2, 4, 4, dtype=torch.bfloat16)
        mla.w_vc = torch.zeros(2, 4, 4, dtype=torch.bfloat16)
        mla.w_scale = 1.0
        return mla

    def test_a_replica_refuses_online_updates(self):
        for draft in (False, True):
            with self.subTest(draft=draft):
                error = self._update_error(
                    [self._mla(replicable=False), self._mla(replicable=True)],
                    draft=draft,
                )
                self.assertIn("--no-dcp-replicate-q-proj", error)

    def test_no_replica_keeps_online_updates(self):
        skipped = self._mla(replicable=False)
        self.assertIsNone(self._update_error([skipped]))
        self.assertIsNone(self._update_error([skipped], peers=(0, 0)))
        self.assertIsNone(self._update_error([skipped], draft=True))
        self.assertIsNone(self._update_error([]))

    def test_every_stage_refuses_when_one_replicates(self):
        for layers in ([], [self._mla(replicable=False)]):
            self.assertIn(
                "--no-dcp-replicate-q-proj", self._update_error(layers, peers=(0, 3))
            )


if __name__ == "__main__":
    unittest.main()
