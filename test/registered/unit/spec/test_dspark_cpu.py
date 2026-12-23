"""DSPARK speculative decoding on the CPU device."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import _handle_dspark
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dspark_components import dspark_worker_v2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_READ_DRAFT_CONFIG = (
    "sglang.srt.speculative.dspark_components.dspark_config"
    ".read_draft_checkpoint_config"
)


class TestDSparkCPUAdmission(CustomTestCase):
    def _handle(self, *, mla_draft=False, **overrides):
        fields = dict(
            model_path="dummy",
            device="cpu",
            attention_backend="intel_amx",
            speculative_algorithm="DSPARK",
            speculative_draft_model_path="draft",
            speculative_dspark_block_size=7,
        )
        args = ServerArgs(**(fields | overrides))
        args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["Qwen3ForCausalLM"])
        )
        draft_config = SimpleNamespace(is_mla=mla_draft)
        with patch(_READ_DRAFT_CONFIG, return_value=draft_config):
            _handle_dspark(args)
        return args

    def test_cpu_runs_synchronously(self):
        args = self._handle()
        self.assertTrue(resolution_result(args, "disable_overlap_schedule"))
        self.assertEqual(resolution_result(args, "speculative_num_draft_tokens"), 8)

    def test_other_cpu_attention_backends_fail_at_startup(self):
        for fields in (
            {"attention_backend": "torch_native"},
            {"decode_attention_backend": "torch_native"},
            {"speculative_draft_attention_backend": "triton"},
        ):
            with (
                self.subTest(fields=fields),
                self.assertRaisesRegex(ValueError, "intel_amx attention backend"),
            ):
                self._handle(**fields)

    def test_torch_compile_fails_at_startup(self):
        with self.assertRaisesRegex(ValueError, "--enable-torch-compile"):
            self._handle(enable_torch_compile=True)

    def test_mla_draft_fails_at_startup(self):
        with self.assertRaisesRegex(ValueError, "MLA drafts"):
            self._handle(mla_draft=True)

    def test_compact_verify_fails_at_startup(self):
        with (
            envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"),
            self.assertRaisesRegex(ValueError, "SGLANG_RAGGED_VERIFY_MODE=static"),
        ):
            self._handle()

    def test_cuda_keeps_the_overlap_schedule_and_compact_verify(self):
        with envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"):
            args = self._handle(
                device="cuda",
                attention_backend=None,
                speculative_draft_attention_backend="flashinfer",
            )
        self.assertFalse(resolution_result(args, "disable_overlap_schedule"))


class TestDSparkCPUWorker(CustomTestCase):
    def test_compressed_kv_draft_fails_at_startup(self):
        target_worker = SimpleNamespace(model_runner=SimpleNamespace(), device="cpu")
        with (
            get_parallel().override(
                pp_group=SimpleNamespace(world_size=1, is_last_rank=True)
            ),
            patch.object(
                dspark_worker_v2,
                "get_schedule",
                return_value=SimpleNamespace(page_size=1),
            ),
            patch.object(dspark_worker_v2, "_is_cpu", True),
            patch.object(
                dspark_worker_v2,
                "draft_uses_compressed_kv_attention",
                return_value=True,
            ),
            self.assertRaisesRegex(ValueError, "DeepSeek-V4 or ERNIE 5.5 drafts"),
        ):
            dspark_worker_v2.DSparkWorkerV2(SimpleNamespace(), 0, 0, target_worker)


if __name__ == "__main__":
    unittest.main()
