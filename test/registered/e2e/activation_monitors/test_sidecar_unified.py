"""Unified hybrid KV: cached score history, graph replay and TP identity parity."""

import unittest

import test_sidecar_tp as _tp

from sglang.srt.configs.beam import BeamConfig
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=180, stage="extra-a", runner_config="2-gpu-large")


class TestSidecarUnified(_tp.TestSidecarTP):
    extra_engine_options = {
        "tp_size": 2,
        "enable_unified_memory": True,
        "page_size": 16,
        "swa_full_tokens_ratio": 0.5,
    }

    @classmethod
    def model_config(cls):
        # Same small deterministic fixture and scorers; use a real hybrid model
        # so --enable-unified-memory cannot silently exercise a static pool.
        return BeamConfig(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=12,
            num_key_value_heads=2,
            head_dim=64,
            max_position_embeddings=256,
            sliding_window=32,
            layer_types=["sliding_attention", "full_attention"],
            mlp_layer_types=["dense", "dense"],
        )


if __name__ == "__main__":
    unittest.main()
