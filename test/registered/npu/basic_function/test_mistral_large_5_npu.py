# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit and Ascend NPU contract tests for Mistral 5 on Ascend."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3")


class TestMistralLarge5NpuContracts(unittest.TestCase):
    def test_sparse_mqa_select_kernels_uses_triton_on_npu(self):
        from sglang.srt.layers.attention import sparse_mqa_backend

        with (
            patch.object(sparse_mqa_backend, "is_npu", return_value=True),
            patch.object(
                torch.cuda,
                "get_device_capability",
                side_effect=AssertionError("unexpected CUDA capability probe on NPU"),
            ),
        ):
            self.assertEqual(sparse_mqa_backend._select_kernels(), "triton")

    def test_nemotron_shortcut_hook_defaults_and_mxfp4_guard_on_npu(self):
        from sglang.srt.arg_groups import nemotron_shortcut_hook

        def _make_cfg(**overrides):
            base = dict(
                device="npu",
                quantization=None,
                _quantization_explicitly_unset=False,
                moe_runner_backend="auto",
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                enable_fp32_lm_head=False,
                kv_cache_dtype="auto",
                reasoning_parser=None,
                tool_call_parser=None,
                speculative_algorithm="NEXTN",
                speculative_draft_model_path=None,
                speculative_draft_kv_cache_dtype=None,
                speculative_moe_runner_backend=None,
                speculative_num_steps=None,
                speculative_eagle_topk=None,
                speculative_num_draft_tokens=None,
                speculative_draft_attention_backend=None,
                model_path="/tmp/mistral5",
                page_size=None,
                disable_radix_cache=False,
                enable_mixed_chunk=False,
                chunked_prefill_size=None,
                cuda_graph_max_bs=None,
                max_running_requests=None,
                disable_cuda_graph=False,
            )
            base.update(overrides)
            return SimpleNamespace(**base)

        text_cfg = SimpleNamespace(
            model_type=nemotron_shortcut_hook.MISTRAL_LARGE_5_TEXT_MODEL_TYPE,
            lm_head_in_fp32=True,
            dsa_fp8_kv_cache=True,
            mtp_fp8_kv_cache=False,
            num_nextn_predict_layers=1,
        )
        model_cfg = SimpleNamespace(hf_text_config=text_cfg, quantization=None)
        declared = {}

        def _capture(_args, _source, **kwargs):
            declared.update(kwargs)

        cfg = _make_cfg()
        with (
            patch.object(
                nemotron_shortcut_hook, "model_config_of", return_value=model_cfg
            ),
            patch.object(nemotron_shortcut_hook, "resolving_view", return_value=cfg),
            patch.object(
                nemotron_shortcut_hook, "declare_resolution", side_effect=_capture
            ),
            patch.object(nemotron_shortcut_hook, "is_npu", return_value=True),
        ):
            nemotron_shortcut_hook.apply_nemotron_shortcut_launch_defaults(object())
        self.assertEqual(declared["attention_backend"], "sparse_mqa")
        self.assertEqual(declared["moe_runner_backend"], "triton")
        self.assertEqual(declared["speculative_moe_runner_backend"], "triton")
        self.assertNotIn("kv_cache_dtype", declared)

        # Native MXFP4 experts require flashinfer_cutedsl and must fail fast on NPU.
        mx_cfg = _make_cfg(quantization="mistral5_mx")
        with (
            patch.object(
                nemotron_shortcut_hook, "model_config_of", return_value=model_cfg
            ),
            patch.object(nemotron_shortcut_hook, "resolving_view", return_value=mx_cfg),
            patch.object(nemotron_shortcut_hook, "is_npu", return_value=True),
            self.assertRaisesRegex(NotImplementedError, "flashinfer_cutedsl"),
        ):
            nemotron_shortcut_hook.apply_nemotron_shortcut_launch_defaults(object())

        # Missing `device` attribute on test fixtures must not raise AttributeError.
        no_dev_cfg = _make_cfg(speculative_algorithm=None)
        delattr(no_dev_cfg, "device")
        declared.clear()
        with (
            patch.object(
                nemotron_shortcut_hook, "model_config_of", return_value=model_cfg
            ),
            patch.object(
                nemotron_shortcut_hook, "resolving_view", return_value=no_dev_cfg
            ),
            patch.object(
                nemotron_shortcut_hook, "declare_resolution", side_effect=_capture
            ),
            patch.object(nemotron_shortcut_hook, "is_npu", return_value=False),
        ):
            nemotron_shortcut_hook.apply_nemotron_shortcut_launch_defaults(object())
        self.assertEqual(declared["attention_backend"], "sparse_mqa")

    def test_set_default_server_args_preserves_sparse_mqa_on_npu(self):
        from sglang.srt.hardware_backend.npu import utils as npu_utils

        cfg = SimpleNamespace(
            attention_backend="sparse_mqa",
            prefill_attention_backend=None,
            decode_attention_backend=None,
            page_size=64,
            chunked_prefill_size=8192,
            cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(max_bs=64)),
            tp_size=1,
            enable_hierarchical_cache=False,
            disaggregation_decode_enable_offload_kvcache=False,
            disaggregation_mode="null",
            disaggregation_decode_retraction_backup=None,
        )
        declared = {}

        def _capture(_args, _source, **kwargs):
            declared.update(kwargs)

        with (
            patch.object(npu_utils, "resolving_view", return_value=cfg),
            patch.object(npu_utils, "declare_resolution", side_effect=_capture),
            patch.object(npu_utils, "get_npu_memory_capacity", return_value=64 * 1024),
        ):
            npu_utils.set_default_server_args(object())
        self.assertEqual(declared["attention_backend"], "sparse_mqa")
        self.assertEqual(declared["prefill_attention_backend"], "sparse_mqa")
        self.assertEqual(declared["decode_attention_backend"], "sparse_mqa")

    def test_sparse_mqa_topk_slots_npu_2048_and_bounds(self):
        from sglang.srt.layers.attention import sparse_mqa_backend

        pool = Mock(spec=sparse_mqa_backend.SparseMqaTokenToKVPool)
        pool.is_fp8 = False
        pool.get_index_k_with_scale_buffer.return_value = None
        # 2100 real columns are padded to 2112 for scoring.
        tokens = torch.arange(2100, dtype=torch.int32, device="npu").unsqueeze(0) + 10
        runner = SimpleNamespace(
            model_config=SimpleNamespace(
                head_dim=sparse_mqa_backend.SPARSE_MQA_HEAD_DIM,
                hf_text_config=SimpleNamespace(index_topk=2048),
            ),
            token_to_kv_pool=pool,
            req_to_token_pool=SimpleNamespace(req_to_token=tokens),
            kv_cache_dtype=torch.bfloat16,
        )
        with (
            patch.object(sparse_mqa_backend, "get_exec") as execution,
            patch.object(sparse_mqa_backend, "get_memory") as memory,
        ):
            execution.return_value.deterministic.enable_deterministic_inference = False
            memory.return_value.enable_hierarchical_cache = False
            backend = sparse_mqa_backend.SparseMqaAttnBackend(runner)
        self.assertEqual(backend.score_width, 2112)
        rows = sparse_mqa_backend.SparseMqaRows(
            requests=torch.tensor([0], dtype=torch.int64, device="npu"),
            context_lens=torch.tensor([2100], dtype=torch.int32, device="npu"),
        )
        batch = SimpleNamespace(
            req_pool_indices=torch.tensor([0], dtype=torch.int64, device="npu"),
            seq_lens_cpu=torch.tensor([2100], dtype=torch.int32),
            forward_mode=SimpleNamespace(is_decode=lambda: False),
        )
        layer = SimpleNamespace(layer_id=0)
        # Put highest score on padded OOB column 2111 to verify masking before gather.
        fake_scores = torch.linspace(0.0, 1.0, 2112, device="npu").unsqueeze(0)
        fake_scores[0, 2100:] = 100.0
        with (
            patch.object(
                sparse_mqa_backend, "fp8_mqa_scores", return_value=fake_scores
            ),
        ):
            out = backend._topk_slots(
                layer,
                batch,
                rows,
                2100,
                index_q=torch.zeros(1, 1, 1, device="npu"),
                index_weights=torch.zeros(1, 1, device="npu"),
            )
        self.assertEqual(out.shape, (1, 2048))
        torch.testing.assert_close(
            out.sort().values.cpu(), torch.arange(62, 2110).view(1, -1)
        )

    def test_triton_sparse_mqa_num_sms_handles_npu(self):
        from sglang.kernels.ops.attention.dsa import triton_sparse_mqa

        triton_sparse_mqa._num_sms.cache_clear()
        fake_npu = SimpleNamespace(
            get_device_properties=lambda idx: SimpleNamespace(cube_core_num=24)
        )
        with (
            patch.object(torch, "npu", fake_npu, create=True),
            patch.object(
                torch.cuda,
                "get_device_properties",
                side_effect=AssertionError("unexpected CUDA properties query on NPU"),
            ),
        ):
            self.assertEqual(triton_sparse_mqa._num_sms("npu", 0), 24)
        triton_sparse_mqa._num_sms.cache_clear()


if __name__ == "__main__":
    unittest.main()
