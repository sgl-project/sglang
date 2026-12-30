"""gfx942 defaults of the MiniMax-M3.1 Quark export: custom all-reduce and KV dtype."""

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=2, stage="base-b", runner_config="1-gpu-small-amd")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups.model_overrides import minimax_m3_hip
from sglang.srt.runtime_context import override_platform
from sglang.test.test_utils import CustomTestCase

M31_QUARK = {
    "quant_method": "quark",
    "layer_quant_config": {
        "*self_attn*": {
            "weight": {
                "dtype": "fp8_e4m3",
                "block_size": [1, 32],
                "scale_type": "e8m0",
            }
        }
    },
}
M3_QUARK = {"quant_method": "quark"}


def _resolve(
    tp_size,
    quant_config,
    attn_dp_size=1,
    quantization="quark",
    kv_cache_dtype="auto",
    speculative_algorithm="DSPARK",
    draft_kv_cache_dtype=None,
    gpu_mem_gib=192,
):
    """(keeps custom all-reduce, the overrides) for one server configuration."""
    cfg = SimpleNamespace(
        tp_size=tp_size,
        attn_cp_size=1,
        attn_dp_size=attn_dp_size,
        kv_cache_dtype=kv_cache_dtype,
        speculative_algorithm=speculative_algorithm,
        speculative_draft_kv_cache_dtype=draft_kv_cache_dtype,
        device="cuda",
    )
    hf_config = SimpleNamespace(num_key_value_heads=4, quantization_config=quant_config)
    overrides = {}
    with (
        override_platform(is_hip=True, is_gfx95=False, is_gfx942=True),
        patch.object(
            minimax_m3_hip,
            "get_device_memory_capacity",
            return_value=gpu_mem_gib * 1024,
        ),
    ):
        keeps = minimax_m3_hip.rocm_overrides(cfg, hf_config, quantization, overrides)
    return keeps, overrides


def _keeps_custom_all_reduce(*args, **kwargs):
    return _resolve(*args, **kwargs)[0]


def _kv_overrides(*args, **kwargs):
    return _resolve(*args, **kwargs)[1]


class TestMiniMaxM3Gfx942CustomAllReduce(CustomTestCase):
    def test_m31_quark_keeps_custom_all_reduce_within_kv_heads(self):
        for tp_size in (2, 4):
            with self.subTest(tp_size=tp_size):
                self.assertTrue(_keeps_custom_all_reduce(tp_size, M31_QUARK))

    def test_attention_tp_past_kv_heads_keeps_nccl(self):
        self.assertFalse(_keeps_custom_all_reduce(8, M31_QUARK))
        self.assertTrue(_keeps_custom_all_reduce(8, M31_QUARK, attn_dp_size=2))

    def test_other_quark_exports_keep_nccl(self):
        self.assertFalse(_keeps_custom_all_reduce(2, M3_QUARK))
        self.assertFalse(
            _keeps_custom_all_reduce(2, M31_QUARK, quantization="quark_mxfp4")
        )


class TestMiniMaxM3Gfx942KvDtype(CustomTestCase):
    def test_draft_keeps_bf16_when_the_main_kv_becomes_fp8(self):
        # the algorithm is upper-cased only after the model overrides ran
        for algorithm in ("DSPARK", "dspark"):
            with self.subTest(algorithm=algorithm):
                self.assertEqual(
                    _kv_overrides(2, M31_QUARK, speculative_algorithm=algorithm),
                    {
                        "kv_cache_dtype": "fp8_e4m3",
                        "speculative_draft_kv_cache_dtype": "bf16",
                    },
                )

    def test_tp4_256gb_gpus_and_dtypes_the_user_set_are_unchanged(self):
        self.assertEqual(_kv_overrides(4, M31_QUARK), {})
        self.assertEqual(_kv_overrides(2, M31_QUARK, gpu_mem_gib=256), {})
        self.assertEqual(
            _kv_overrides(
                2, M31_QUARK, kv_cache_dtype="bf16", draft_kv_cache_dtype="fp8_e4m3"
            ),
            {},
        )


if __name__ == "__main__":
    unittest.main()
