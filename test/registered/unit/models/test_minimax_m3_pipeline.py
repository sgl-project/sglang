"""MiniMax-M3.1 DSpark on a pipeline-parallel PD prefill server."""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.model_overrides import minimax_m3_hip
from sglang.srt.arg_groups.model_overrides.minimax_m3 import _minimax_m3_overrides
from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.model_runner_components.misc_utils import (
    resolve_pp_proxy_dspark_hidden_size,
)
from sglang.srt.models import minimax_m3
from sglang.srt.models.minimax_m3_vl import MiniMaxM3SparseForConditionalGeneration
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

# M3.1-Flash: 60 layers; the DSpark draft reads these target layers.
NUM_LAYERS = 60
DSPARK_TARGET_LAYERS = [3, 17, 31, 45, 59]


class _Layer:
    """Captures its input when asked and outputs input + 1, so layer i outputs i + 1."""

    attn_boundary = SimpleNamespace(
        from_pp=lambda proxy, forward_batch: proxy["hidden_states"]
    )

    def __call__(
        self, *, hidden_states, forward_batch, captured_last_layer_outputs, **_
    ):
        forward_batch.trace.append("layer")
        if captured_last_layer_outputs is not None:
            captured_last_layer_outputs.capture(hidden_states)
        return hidden_states + 1


def _final_norm(hidden_states, forward_batch, norm, *, capture, **_):
    if capture is not None:
        capture(hidden_states)
    forward_batch.trace.append("norm")
    return hidden_states


class _DeferredProxy(dict):
    """Model an unfinished SDMA copy without a GPU or a stream."""

    def __init__(self, tensors, trace):
        super().__init__(tensors)
        self._source = self["dspark_hidden_states"]
        self["dspark_hidden_states"] = torch.full_like(self._source, float("nan"))
        self._trace = trace
        self.sdma_aux_ready = SimpleNamespace(wait=self._publish)

    def _publish(self):
        self._trace.append("wait")
        self["dspark_hidden_states"].copy_(self._source)


class TestMiniMaxM3DSparkPipeline(CustomTestCase):
    def test_pp_stages_relay_dspark_captures_to_the_draft(self):
        """Bug regression: under PP4 only the last stage captured its DSpark
        layers, so the draft got 2 of the 5 captures and the first prefill failed
        with "DSpark target hidden features do not match checkpoint projection".
        Every stage now captures its share and relays it downstream, and the PP
        proxy buffers are sized for what a stage receives."""
        for boundaries in ((0, 15, 30, 45, 60), (0, 16, 32, 48, 60)):
            with self.subTest(boundaries=boundaries):
                self._check_relay(boundaries)

    def test_deferred_sdma_relay_waits_after_local_work(self):
        """All three receiving ranks must wait once, just before reading the relay."""
        for boundaries in ((0, 15, 30, 45, 60), (0, 16, 32, 48, 60)):
            with self.subTest(boundaries=boundaries):
                expected = self._check_relay(boundaries)
                actual = self._check_relay(boundaries, deferred=True)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def _check_relay(self, boundaries, *, deferred=False):
        hidden = 2
        residual = SimpleNamespace(
            start=lambda forward_batch: None,
            to_pp=lambda hidden_states, forward_batch: PPProxyTensors(
                {"hidden_states": hidden_states}
            ),
            final_norm=_final_norm,
        )
        proxy = None
        with (
            patch.object(minimax_m3, "residual_batch", residual),
            patch.object(minimax_m3, "check_cuda_graph_backend", return_value=True),
            envs.SGLANG_PP_SDMA_TIMING.override(False),
        ):
            for pp_rank, start in enumerate(boundaries[:-1]):
                forward_batch = SimpleNamespace(can_run_tbo=False, trace=[])
                pp_group = SimpleNamespace(
                    is_first_rank=pp_rank == 0, is_last_rank=pp_rank == 3
                )
                stage = SimpleNamespace(
                    config=SimpleNamespace(
                        text_config=SimpleNamespace(hidden_size=hidden)
                    ),
                    pp_group=pp_group,
                    model=SimpleNamespace(
                        layers=[_Layer() for _ in range(NUM_LAYERS)],
                        start_layer=start,
                        end_layer=boundaries[pp_rank + 1],
                        layers_to_capture=[],
                        pp_group=pp_group,
                        norm=None,
                        finalize_norm=None,
                    ),
                )
                stage.get_pp_proxy_dspark_hidden_size = partial(
                    MiniMaxM3SparseForConditionalGeneration.get_pp_proxy_dspark_hidden_size,
                    stage,
                )
                MiniMaxM3SparseForConditionalGeneration.set_dspark_layers_to_capture(
                    stage, DSPARK_TARGET_LAYERS
                )
                relayed = (
                    None if proxy is None else proxy.tensors.get("dspark_hidden_states")
                )
                self.assertEqual(
                    resolve_pp_proxy_dspark_hidden_size(
                        model=stage, pp_size=4, pp_rank=pp_rank
                    ),
                    0 if relayed is None else relayed.shape[-1],
                )
                if deferred and pp_rank:
                    proxy = PPProxyTensors(
                        _DeferredProxy(proxy.tensors, forward_batch.trace)
                    )
                proxy = minimax_m3.MiniMaxM3Model.forward(
                    stage.model,
                    input_ids=None,
                    positions=None,
                    forward_batch=forward_batch,
                    input_embeds=torch.zeros(3, hidden) if pp_rank == 0 else None,
                    pp_proxy_tensors=proxy,
                )
                expected = ["layer"] * (stage.model.end_layer - start)
                if pp_group.is_last_rank:
                    expected.append("norm")
                if deferred and pp_rank:
                    expected.append("wait")
                self.assertEqual(forward_batch.trace, expected)
        _, aux_hidden_states = proxy
        self.assertEqual(len(aux_hidden_states), len(DSPARK_TARGET_LAYERS))
        self.assertEqual(
            torch.cat(aux_hidden_states, dim=-1)[0].tolist(),
            [layer + 1.0 for layer in DSPARK_TARGET_LAYERS for _ in range(hidden)],
        )
        return torch.cat(aux_hidden_states, dim=-1)

    def test_nvfp4_dspark_allows_pp_only_on_a_pd_prefill(self):
        """Bug regression: the M3.1 NVFP4 override refused DSPARK at PP > 1 even
        on a PD prefill server, which the generic DSpark gate admits. Colocated
        serving and a PD decode still require PP=1."""
        hf_config = SimpleNamespace(
            architectures=["MiniMaxM3SparseForConditionalGeneration"],
            quantization_config={
                "quant_method": "mxfp8",
                "moe_quant_algo": "NVFP4",
                "moe_quant_format": "nvfp4-pack-quantized",
            },
        )

        def server_args(**kwargs):
            fields = dict(
                quantization=None,
                _quantization_explicitly_unset=False,
                speculative_algorithm="DSPARK",
                speculative_draft_kv_cache_dtype=None,
                speculative_draft_attention_backend=None,
                speculative_draft_model_quantization=None,
                page_size=None,
                tp_size=1,
                pp_size=4,
                disaggregation_mode="prefill",
            )
            fields.update(kwargs)
            return SimpleNamespace(**fields)

        with (
            override_platform(is_cuda=False, is_hip=True, is_gfx95=True),
            envs.SGLANG_RAGGED_VERIFY_MODE.override("static"),
            patch.object(
                minimax_m3_hip, "nvfp4_overrides", side_effect=lambda cfg, ov: ov
            ),
        ):
            self.assertEqual(
                _minimax_m3_overrides(server_args(), hf_config)["quantization"],
                "minimax_m3_nvfp4",
            )
            for mode in ("null", "decode"):
                with (
                    self.subTest(disaggregation_mode=mode),
                    self.assertRaisesRegex(ValueError, "PP=1"),
                ):
                    _minimax_m3_overrides(
                        server_args(disaggregation_mode=mode), hf_config
                    )


if __name__ == "__main__":
    unittest.main()
