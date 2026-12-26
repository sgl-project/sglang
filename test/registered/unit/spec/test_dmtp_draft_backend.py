import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import (
    _resolve_dflash_draft_attention_backend,
)
from sglang.srt.platforms.interface import SRTPlatform
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HOOK_MODULE = "sglang.srt.arg_groups.speculative_hook"
DMTP = {"mtp_t1_residual": True}


class TestDMTPDraftBackend(CustomTestCase):
    def _resolve(
        self,
        draft_backend,
        *,
        mla=False,
        is_causal=False,
        dflash_config=None,
        page_size,
        sm=100,
    ):
        args = ServerArgs(
            model_path="dummy",
            device="custom",
            speculative_algorithm="DFLASH",
            speculative_draft_model_path="draft",
            speculative_num_draft_tokens=4,
            speculative_draft_attention_backend=draft_backend,
        )
        args.page_size = page_size
        platform = Mock(spec=SRTPlatform)
        platform.is_out_of_tree.return_value = False
        config = SimpleNamespace(
            num_hidden_layers=1,
            is_causal=is_causal,
            dflash_config={"attention_mode": "mla" if mla else "gqa"}
            | (dflash_config or {}),
        )
        with (
            patch(f"{HOOK_MODULE}.current_platform", platform),
            override_platform(
                is_xpu=False,
                is_hip=False,
                is_gfx95=False,
                is_sm100=sm == 100,
                is_sm90=sm == 90,
                is_sm120=sm == 120,
            ),
            patch(f"{HOOK_MODULE}.attention_backends_of", return_value=("fa3", "fa3")),
            patch("sglang.srt.hf_transformers.get_config", return_value=config),
        ):
            _resolve_dflash_draft_attention_backend(args)
        return resolution_result(args, "speculative_draft_attention_backend")

    def test_dmtp_draft_takes_trtllm_mha(self):
        for draft_backend, page_size, expected in (
            (None, 64, "trtllm_mha"),
            (None, 1, "fa3"),
            (None, 128, "fa3"),
            ("trtllm_mha", 64, "trtllm_mha"),
            ("flashinfer", 64, "flashinfer"),
        ):
            with self.subTest(draft_backend=draft_backend, page_size=page_size):
                self.assertEqual(
                    self._resolve(
                        draft_backend, dflash_config=DMTP, page_size=page_size
                    ),
                    expected,
                )

    def test_trtllm_mha_requires_a_supported_gpu(self):
        for sm, expected in (
            (86, "flashinfer"),
            (90, "trtllm_mha"),
            (120, "trtllm_mha"),
        ):
            with self.subTest(sm=sm):
                self.assertEqual(
                    self._resolve("trtllm_mha", is_causal=True, page_size=64, sm=sm),
                    expected,
                )

    def test_other_drafts_keep_their_backend(self):
        self.assertEqual(self._resolve("trtllm_mha", page_size=None), "fa4")
        self.assertEqual(self._resolve(None, page_size=64), "fa3")
        self.assertEqual(
            self._resolve(
                None, mla=True, is_causal=True, dflash_config=DMTP, page_size=64
            ),
            "fa3",
        )


if __name__ == "__main__":
    unittest.main()
