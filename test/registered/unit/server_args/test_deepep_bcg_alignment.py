# Copyright 2023-2026 SGLang Team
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
# ==============================================================================
"""Unit tests for DeepEP breakable prefill CUDA graph bucket alignment."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import msgspec

from sglang.srt.arg_groups.cuda_graph_hook import (
    apply_deepep_adjustments,
    handle_cuda_graph_config,
)
from sglang.srt.arg_groups.memory_hook import handle_gpu_memory_settings
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestDeepEPBcgBucketAlignment(unittest.TestCase):
    @staticmethod
    def _make_server_args(
        *,
        moe_a2a_backend="none",
        speculative_moe_a2a_backend=None,
        prefill_bs=None,
        prefill_max_bs=None,
        prefill_backend=Backend.BREAKABLE,
    ):
        sa = ServerArgs(model_path="dummy")
        cg = CudaGraphConfig(
            prefill=PhaseConfig(
                backend=prefill_backend,
                bs=prefill_bs,
                max_bs=prefill_max_bs,
            ),
            decode=PhaseConfig(backend=Backend.FULL),
        )
        for name, value in {
            "moe_a2a_backend": moe_a2a_backend,
            "speculative_moe_a2a_backend": speculative_moe_a2a_backend,
            "cuda_graph_config": cg,
        }.items():
            msgspec.Struct.__setattr__(sa, name, value)
        return sa

    def test_speculative_deepep_aligns_buckets_from_explicit_max_bs(self):
        sa = self._make_server_args(
            moe_a2a_backend="none",
            speculative_moe_a2a_backend="deepep",
            prefill_bs=None,
            prefill_max_bs=64,
        )
        apply_deepep_adjustments(sa)
        resolved_cg = resolution_result(sa, "cuda_graph_config")
        self.assertEqual(resolved_cg.prefill.bs, [8, 16, 24, 32, 48, 64])
        self.assertEqual(resolved_cg.prefill.max_bs, 64)

    def test_speculative_deepep_aligns_explicit_unaligned_buckets(self):
        sa = self._make_server_args(
            moe_a2a_backend="none",
            speculative_moe_a2a_backend="deepep",
            prefill_bs=[1, 4, 8, 12, 16],
        )
        apply_deepep_adjustments(sa)
        resolved_cg = resolution_result(sa, "cuda_graph_config")
        self.assertEqual(resolved_cg.prefill.bs, [8, 16])
        self.assertEqual(resolved_cg.prefill.max_bs, 16)

    def test_speculative_deepep_keeps_already_aligned_buckets(self):
        sa = self._make_server_args(
            moe_a2a_backend="none",
            speculative_moe_a2a_backend="deepep",
            prefill_bs=[8, 16, 32],
            prefill_max_bs=32,
        )
        apply_deepep_adjustments(sa)
        resolved_cg = resolution_result(sa, "cuda_graph_config")
        self.assertEqual(resolved_cg.prefill.bs, [8, 16, 32])
        self.assertEqual(resolved_cg.prefill.max_bs, 32)

    def test_non_deepep_leaves_unaligned_buckets_untouched(self):
        sa = self._make_server_args(
            moe_a2a_backend="none",
            speculative_moe_a2a_backend="none",
            prefill_bs=[4, 8, 12],
        )
        apply_deepep_adjustments(sa)
        resolved_cg = resolution_result(sa, "cuda_graph_config")
        self.assertEqual(resolved_cg.prefill.bs, [4, 8, 12])

    def test_target_deepep_aligns_buckets(self):
        sa = self._make_server_args(
            moe_a2a_backend="deepep",
            speculative_moe_a2a_backend=None,
            prefill_bs=[4, 8, 12],
        )
        apply_deepep_adjustments(sa)
        resolved_cg = resolution_result(sa, "cuda_graph_config")
        self.assertEqual(resolved_cg.prefill.bs, [8, 16])
        self.assertEqual(resolved_cg.prefill.max_bs, 16)

    @staticmethod
    def _attach_dummy_model_config(sa: ServerArgs) -> None:
        sa._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["DeepseekV3ForCausalLM"],
                model_type="deepseek_v3",
            ),
            context_len=131072,
            is_multimodal=False,
            is_multimodal_breakable_cuda_graph_supported=False,
        )

    def test_defers_when_bs_and_max_bs_unresolved_then_preserves_default_max_bs(self):
        for moe_a2a, spec_a2a in [("megamoe", "deepep"), ("deepep", None)]:
            with self.subTest(moe_a2a=moe_a2a, spec_a2a=spec_a2a):
                sa = ServerArgs(
                    model_path="dummy",
                    pp_size=4,
                    chunked_prefill_size=8192,
                    moe_a2a_backend=moe_a2a,
                    speculative_moe_a2a_backend=spec_a2a,
                    cuda_graph_backend_prefill="breakable",
                )
                self._attach_dummy_model_config(sa)
                with patch("sglang.srt.utils.is_cuda", return_value=True):
                    handle_cuda_graph_config(sa)
                mid_cg = resolution_result(sa, "cuda_graph_config")
                self.assertEqual(mid_cg.prefill.backend, Backend.BREAKABLE)
                self.assertIsNone(mid_cg.prefill.bs)
                self.assertIsNone(mid_cg.prefill.max_bs)

                with (
                    patch(
                        "sglang.srt.arg_groups.memory_hook.use_mla_backend",
                        return_value=True,
                    ),
                    patch(
                        "sglang.srt.arg_groups.memory_hook.auto_kv_sizing_candidate",
                        return_value=SimpleNamespace(active=False),
                    ),
                    patch(
                        "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
                        return_value=180 * 1024,
                    ),
                ):
                    handle_gpu_memory_settings(sa)

                final_cg = resolution_result(sa, "cuda_graph_config")
                self.assertEqual(final_cg.prefill.max_bs, 8192)
                self.assertIsNotNone(final_cg.prefill.bs)
                self.assertTrue(all(b % 8 == 0 for b in final_cg.prefill.bs))
                self.assertEqual(final_cg.prefill.bs[0], 8)
                self.assertEqual(final_cg.prefill.bs[-1], 8192)

    def test_disabled_prefill_graph_not_modified_for_speculative_deepep(self):
        sa = ServerArgs(
            model_path="dummy",
            moe_a2a_backend="megamoe",
            speculative_moe_a2a_backend="deepep",
            disable_prefill_cuda_graph=True,
        )
        self._attach_dummy_model_config(sa)
        with patch("sglang.srt.utils.is_cuda", return_value=True):
            handle_cuda_graph_config(sa)
        resolved_cg = resolution_result(sa, "cuda_graph_config")
        self.assertEqual(resolved_cg.prefill.backend, Backend.DISABLED)


if __name__ == "__main__":
    unittest.main()
