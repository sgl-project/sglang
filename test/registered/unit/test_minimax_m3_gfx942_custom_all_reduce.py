"""gfx942 defaults of the MiniMax-M3.1 Quark export: custom all-reduce and KV dtype."""

import dataclasses
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.arg_groups.model_overrides import minimax_m3_hip
from sglang.srt.disaggregation.common.conn import CommonKVManager, PrefillServerInfo
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=2, stage="base-b", runner_config="1-gpu-small-amd")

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


# one node, workers on GPUs 0 .. tp_size - 1, no prefill/decode split
PLACEMENT = dict(
    nnodes=1,
    node_rank=0,
    pp_size=1,
    dp_size=1,
    base_gpu_id=0,
    gpu_id_step=1,
    use_ray=False,
    ep_join_mode=None,
    ep_join_rank_offset=0,
    disaggregation_mode="null",
)


def _resolve(
    tp_size,
    quant_config,
    attn_dp_size=1,
    quantization="quark",
    kv_cache_dtype="auto",
    speculative_algorithm="DSPARK",
    draft_kv_cache_dtype=None,
    gpu_mem_gib=(192, 192),
    **placement,
):
    """(keeps custom all-reduce, the overrides) for one server configuration on a node
    with GPUs of these sizes."""
    cfg = SimpleNamespace(
        tp_size=tp_size,
        attn_cp_size=1,
        attn_dp_size=attn_dp_size,
        kv_cache_dtype=kv_cache_dtype,
        speculative_algorithm=speculative_algorithm,
        speculative_draft_kv_cache_dtype=draft_kv_cache_dtype,
        **{**PLACEMENT, **placement},
    )
    hf_config = SimpleNamespace(num_key_value_heads=4, quantization_config=quant_config)
    overrides = {}
    with (
        override_platform(is_hip=True, is_gfx95=False, is_gfx942=True),
        patch("torch.cuda.device_count", return_value=len(gpu_mem_gib)),
        patch(
            "torch.cuda.get_device_properties",
            side_effect=lambda i: SimpleNamespace(total_memory=gpu_mem_gib[i] << 30),
        ),
    ):
        keeps = minimax_m3_hip.rocm_overrides(cfg, hf_config, quantization, overrides)
    return keeps, overrides


def _keeps_custom_all_reduce(*args, **kwargs):
    return _resolve(*args, **kwargs)[0]


def _kv_overrides(*args, **kwargs):
    return _resolve(*args, **kwargs)[1]


def _decode_accepts(*, prefill_dtype, decode_dtype):
    """A TP2 decode server's check of a TP2 prefill server's bootstrap reply."""
    info = PrefillServerInfo(
        attn_tp_size=2,
        attn_cp_size=1,
        dp_size=1,
        pp_size=1,
        page_size=128,
        kv_cache_dtype=prefill_dtype,
        follow_bootstrap_room=True,
    )
    reply = MagicMock(status_code=200)
    reply.json.return_value = dataclasses.asdict(info)
    with patch.object(CommonKVManager, "__init__", return_value=None):
        decode = CommonKVManager()
    decode.prefill_info_table = {}
    decode.kv_args = SimpleNamespace(
        page_size=128, engine_rank=0, watermark_policy=None
    )
    decode.kv_cache_dtype_str = decode_dtype
    decode.kv_layout = decode.dsv41_spec_layout = decode.spec_kv_layout = None
    decode.attn_tp_size, decode.attn_cp_size, decode.pp_size = 2, 1, 1
    decode.dcp_size = 1
    decode.attn_cp_rank = decode.pp_rank = 0
    decode.is_mla_backend = decode.is_hybrid_mla_backend = False
    with patch(
        "sglang.srt.disaggregation.common.conn.requests.get", return_value=reply
    ):
        return decode.try_ensure_parallel_info("prefill:8998")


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
        self.assertEqual(_kv_overrides(4, M31_QUARK, gpu_mem_gib=(192,) * 4), {})
        self.assertEqual(_kv_overrides(2, M31_QUARK, gpu_mem_gib=(256, 256)), {})
        self.assertEqual(
            _kv_overrides(
                2, M31_QUARK, kv_cache_dtype="bf16", draft_kv_cache_dtype="fp8_e4m3"
            ),
            {},
        )

    def test_only_the_gpus_of_the_workers_count(self):
        mixed = (192, 192, 256, 256)
        fp8 = {
            "kv_cache_dtype": "fp8_e4m3",
            "speculative_draft_kv_cache_dtype": "bf16",
        }
        for placement, want in (
            (dict(base_gpu_id=0), fp8),
            (dict(base_gpu_id=2), {}),
            (dict(base_gpu_id=1), fp8),  # one rank on each kind
            (dict(base_gpu_id=1, gpu_id_step=2), fp8),  # GPUs 1 and 3
            (dict(dp_size=2), fp8),  # the first replica is on the small GPUs
            # GPUs this process cannot name: the default stays BF16
            (dict(use_ray=True), {}),
            (dict(nnodes=2), {}),
            (dict(base_gpu_id=3), {}),
        ):
            with self.subTest(placement=placement):
                self.assertEqual(
                    _kv_overrides(2, M31_QUARK, gpu_mem_gib=mixed, **placement), want
                )

    def test_prefill_and_decode_on_different_gpus_agree(self):
        def kv_dtype(mode, gib):
            overrides = _kv_overrides(
                2,
                M31_QUARK,
                speculative_algorithm=None,
                gpu_mem_gib=(gib, gib),
                disaggregation_mode=mode,
            )
            # what the model runner publishes for "auto" with a BF16 model
            return overrides.get("kv_cache_dtype", "bf16")

        for prefill_gib, decode_gib in ((192, 256), (256, 192), (192, 192)):
            with self.subTest(prefill=prefill_gib, decode=decode_gib):
                self.assertTrue(
                    _decode_accepts(
                        prefill_dtype=kv_dtype("prefill", prefill_gib),
                        decode_dtype=kv_dtype("decode", decode_gib),
                    )
                )
        with self.assertRaisesRegex(RuntimeError, "KV cache dtype mismatch"):
            _decode_accepts(prefill_dtype="fp8_e4m3", decode_dtype="bf16")


if __name__ == "__main__":
    unittest.main()
