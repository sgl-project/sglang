"""Deterministic inference must not capture a DSA prefill graph without indexer metadata."""

import unittest
from types import SimpleNamespace

from sglang.srt.arg_groups.cuda_graph_hook import apply_cuda_graph_compatibility
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    default_cuda_graph_config,
    with_phase,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from transformers import PretrainedConfig

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _server_args(*, dsa, deterministic, locked):
    hf_config = PretrainedConfig(
        architectures=["DeepseekV32ForCausalLM" if dsa else "LlamaForCausalLM"]
    )
    if dsa:
        hf_config.index_topk = 64
    cuda_graph_config = with_phase(
        default_cuda_graph_config(), Phase.PREFILL, backend=Backend.BREAKABLE
    )
    return SimpleNamespace(
        model_path="unused",
        disable_hybrid_swa_memory=False,
        enable_deterministic_inference=deterministic,
        cuda_graph_config=cuda_graph_config,
        _cuda_graph_config_locked={(Phase.PREFILL, "backend")} if locked else set(),
        pp_size=1,
        dcp_size=1,
        enable_two_batch_overlap=False,
        moe_a2a_backend=None,
        attn_cp_size=1,
        _model_config=SimpleNamespace(
            hf_config=hf_config,
            is_multimodal=False,
            is_multimodal_breakable_cuda_graph_supported=False,
        ),
        _resolved_overrides=[],
    )


class TestDeterministicDsaPrefillGraphGuard(CustomTestCase):
    def test_explicit_breakable_is_rejected(self):
        server_args = _server_args(dsa=True, deterministic=True, locked=True)
        with self.assertRaisesRegex(ValueError, "indexer metadata"):
            apply_cuda_graph_compatibility(server_args)

    def test_default_breakable_falls_back_to_eager(self):
        server_args = _server_args(dsa=True, deterministic=True, locked=False)
        apply_cuda_graph_compatibility(server_args)
        self.assertEqual(
            resolved_view(server_args).cuda_graph_config.prefill.backend,
            Backend.DISABLED,
        )

    def test_non_deterministic_dsa_keeps_breakable(self):
        server_args = _server_args(dsa=True, deterministic=False, locked=False)
        apply_cuda_graph_compatibility(server_args)
        self.assertEqual(
            resolved_view(server_args).cuda_graph_config.prefill.backend,
            Backend.BREAKABLE,
        )

    def test_non_dsa_deterministic_keeps_breakable(self):
        server_args = _server_args(dsa=False, deterministic=True, locked=False)
        apply_cuda_graph_compatibility(server_args)
        self.assertEqual(
            resolved_view(server_args).cuda_graph_config.prefill.backend,
            Backend.BREAKABLE,
        )


if __name__ == "__main__":
    unittest.main()
