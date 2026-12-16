"""Indexer top-k capturer backend selection tests."""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.state_capturer import indexer_topk as indexer_topk_mod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _model_config(architecture, **attrs):
    text_config = SimpleNamespace(
        architectures=[architecture],
        index_topk=8,
        num_hidden_layers=4,
        compress_ratios=[4, 0, 4, 128],
        **attrs,
    )
    return SimpleNamespace(hf_text_config=text_config)


class TestIndexerTopkNpuSupport(CustomTestCase):
    def _enabled_exec(self):
        return SimpleNamespace(
            features=SimpleNamespace(enable_return_indexer_topk=True)
        )

    def test_npu_dsa_uses_common_capturer(self):
        config = _model_config("GlmMoeDsaForCausalLM")
        sentinel = object()
        with (
            mock.patch.object(
                indexer_topk_mod, "get_exec", return_value=self._enabled_exec()
            ),
            mock.patch.object(
                indexer_topk_mod,
                "_create_indexer_capturer_raw",
                return_value=sentinel,
            ) as create,
        ):
            result = indexer_topk_mod.create_indexer_capturer(
                model_config=config,
                num_tokens=32,
                max_running_requests=4,
                device="npu",
            )

        self.assertIs(result, sentinel)
        self.assertEqual(create.call_args.kwargs["num_indexer_layers"], 4)
        self.assertEqual(create.call_args.kwargs["index_topk"], 8)

    def test_npu_v4_uses_compressed_layer_count(self):
        config = _model_config("DeepseekV4ForCausalLM")
        sentinel = object()
        with (
            mock.patch.object(
                indexer_topk_mod, "get_exec", return_value=self._enabled_exec()
            ),
            mock.patch.object(
                indexer_topk_mod,
                "_create_indexer_capturer_raw",
                return_value=sentinel,
            ) as create,
        ):
            result = indexer_topk_mod.create_indexer_capturer(
                model_config=config,
                num_tokens=32,
                max_running_requests=4,
                device="npu",
            )

        self.assertIs(result, sentinel)
        self.assertEqual(create.call_args.kwargs["num_indexer_layers"], 2)

    def test_non_indexer_npu_is_disabled_by_zero_layer_count(self):
        config = _model_config("LlamaForCausalLM")
        with (
            mock.patch.object(
                indexer_topk_mod, "get_exec", return_value=self._enabled_exec()
            ),
            mock.patch.object(
                indexer_topk_mod,
                "_create_indexer_capturer_raw",
                wraps=indexer_topk_mod._create_indexer_capturer_raw,
            ) as create,
        ):
            result = indexer_topk_mod.create_indexer_capturer(
                model_config=config,
                num_tokens=32,
                max_running_requests=4,
                device="npu",
            )

        self.assertIsNone(result)
        create.assert_called_once()
        self.assertEqual(create.call_args.kwargs["num_indexer_layers"], 0)

    def test_invalid_topk_disables_raw_capturer(self):
        self.assertIsNone(
            indexer_topk_mod._create_indexer_capturer_raw(
                enable=True,
                num_indexer_layers=2,
                index_topk=0,
                num_tokens=32,
                max_running_requests=4,
                device="npu",
            )
        )

    def test_kpool_rejects_indexer_topk_capture(self):
        config = _model_config("GlmMoeDsaForCausalLM", index_kpool=4)
        with mock.patch.object(
            indexer_topk_mod, "get_exec", return_value=self._enabled_exec()
        ):
            with self.assertRaisesRegex(ValueError, "IndexerKPool"):
                indexer_topk_mod.create_indexer_capturer(
                    model_config=config,
                    num_tokens=32,
                    max_running_requests=4,
                    device="cuda",
                )

    def test_rocm_rejects_plain_tp_indexer_topk_capturer(self):
        parallel = SimpleNamespace(
            attn_tp_size=2,
            attn_dp_enabled=False,
            attn_dcp_size=1,
            attn_cp_size=1,
        )
        with (
            mock.patch.object(indexer_topk_mod, "get_parallel", return_value=parallel),
            mock.patch.object(indexer_topk_mod, "is_hip", return_value=True),
        ):
            with self.assertRaisesRegex(AssertionError, "plain CUDA TP"):
                indexer_topk_mod.IndexerTopkCapturer(
                    num_tokens=32,
                    num_indexer_layers=1,
                    index_topk=8,
                    max_running_requests=4,
                    device="cuda",
                )

    def test_cp_gt_1_rejects_indexer_topk_capturer_even_at_attn_tp_1(self):
        parallel = SimpleNamespace(
            attn_tp_size=1,
            attn_dp_enabled=False,
            attn_dcp_size=1,
            attn_cp_size=2,
        )
        with (
            mock.patch.object(indexer_topk_mod, "get_parallel", return_value=parallel),
            mock.patch.object(indexer_topk_mod, "is_hip", return_value=False),
        ):
            with self.assertRaisesRegex(AssertionError, "attn_cp_size 1"):
                indexer_topk_mod.IndexerTopkCapturer(
                    num_tokens=32,
                    num_indexer_layers=1,
                    index_topk=8,
                    max_running_requests=4,
                    device="cuda",
                )

    def test_non_dsa_model_rejects_plain_tp_indexer_topk_capturer(self):
        config = _model_config("DeepseekV4ForCausalLM")
        parallel = SimpleNamespace(
            attn_tp_size=2,
            attn_dp_enabled=False,
            attn_dcp_size=1,
            attn_cp_size=1,
        )
        with (
            mock.patch.object(
                indexer_topk_mod, "get_exec", return_value=self._enabled_exec()
            ),
            mock.patch.object(indexer_topk_mod, "get_parallel", return_value=parallel),
            mock.patch.object(indexer_topk_mod, "is_hip", return_value=False),
        ):
            with self.assertRaisesRegex(AssertionError, "rank-0 top-k broadcast"):
                indexer_topk_mod.create_indexer_capturer(
                    model_config=config,
                    num_tokens=32,
                    max_running_requests=4,
                    device="cuda",
                )

    def test_disabled_chunked_prefill_rejects_indexer_topk_capturer(self):
        parallel = SimpleNamespace(
            attn_tp_size=1,
            attn_dp_enabled=True,
            attn_dcp_size=1,
            attn_cp_size=1,
        )
        with (
            mock.patch.object(indexer_topk_mod, "get_parallel", return_value=parallel),
            mock.patch.object(indexer_topk_mod, "is_hip", return_value=False),
            mock.patch.object(
                indexer_topk_mod,
                "get_schedule",
                return_value=SimpleNamespace(chunked_prefill_size=-1),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "chunked_prefill_size > 0"):
                indexer_topk_mod.IndexerTopkCapturer(
                    num_tokens=32,
                    num_indexer_layers=1,
                    index_topk=8,
                    max_running_requests=64,
                    device="cuda",
                )


class TestKimiIndexerSlots(CustomTestCase):
    def test_capture_and_output_store_splits_use_compact_slots(self):
        from sglang.srt.configs.kimi_linear import KimiLinearConfig
        from sglang.srt.configs.model_config import (
            get_num_indexer_layers,
            indexer_slots_at,
            kimi_indexer_layer_ids,
        )

        config = KimiLinearConfig(
            num_hidden_layers=8,
            linear_attn_config={
                "full_attn_layers": [4, 8, 12],
                "kda_layers": [1, 2, 3, 5, 6, 7],
            },
            dsa_config={
                "dsa_layers": [4, 8, 12],
                "index_topk": 8,
                "index_num_heads": 2,
                "index_head_dim": 128,
            },
        )
        self.assertEqual(kimi_indexer_layer_ids(config), [3, 7])
        self.assertEqual(get_num_indexer_layers(config), 2)
        self.assertEqual(indexer_slots_at(config, [0, 3, 4, 7, 8]), [0, 0, 1, 1, 2])


if __name__ == "__main__":
    unittest.main()
