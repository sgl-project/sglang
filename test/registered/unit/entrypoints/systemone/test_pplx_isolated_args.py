"""Exercise isolated serving restrictions against the real ServerArgs schema."""

import unittest
from types import SimpleNamespace

from sglang.srt.arg_groups.model_hook import handle_model_specific_adjustments
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from transformers import LlamaConfig

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class PplxIsolatedArgsTests(unittest.TestCase):
    def resolve_model(self, **fields):
        args = ServerArgs(
            model_path="local-decision-fixture",
            cuda_graph_config=CudaGraphConfig(
                prefill=PhaseConfig(backend=Backend.BREAKABLE)
            ),
            **fields,
        )
        # Avoid checkpoint downloads and weight loading. Keep the real argument
        # record and resolution hook so removed fields cannot hide in a mock.
        args._model_config = SimpleNamespace(
            hf_config=LlamaConfig(architectures=["LlamaForCausalLM"]),
            decision_config={
                "inference_mode": "isolated",
                "attention_mode": "noncausal_full_attention",
            },
        )
        handle_model_specific_adjustments(args)
        return resolving_view(args)

    def test_eager_tp_disables_both_graph_phases_and_unsafe_prefix_reuse(self):
        for tp_size in (1, 2):
            with self.subTest(tp_size=tp_size):
                cfg = self.resolve_model(tp_size=tp_size)
                self.assertTrue(cfg.disable_radix_cache)
                self.assertEqual(cfg.chunked_prefill_size, -1)
                self.assertTrue(cfg.disable_cuda_graph)
                self.assertTrue(cfg.skip_server_warmup)
                self.assertEqual(
                    cfg.cuda_graph_config.prefill.backend, Backend.DISABLED
                )
                self.assertEqual(cfg.cuda_graph_config.decode.backend, Backend.DISABLED)

    def test_unsupported_execution_modes_have_an_actionable_error(self):
        for fields in (
            {"tp_size": 2, "attn_dp_size": 2},
            {"ep_join_mode": "scale"},
            {"enable_torch_compile": True},
            {"speculative_algorithm": "EAGLE"},
        ):
            with (
                self.subTest(**fields),
                self.assertRaisesRegex(
                    ValueError, "PPLX isolated currently requires eager TP"
                ),
            ):
                self.resolve_model(**fields)


if __name__ == "__main__":
    unittest.main()
