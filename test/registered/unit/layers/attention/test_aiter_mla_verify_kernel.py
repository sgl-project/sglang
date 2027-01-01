"""Which AITER MLA decode kernel the backend picks when a step carries several tokens."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention import aiter_backend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestAiterMlaVerifyKernel(CustomTestCase):
    def _persistent(self, num_heads, num_draft_tokens, gfx950=False, **backends):
        runner = MagicMock(device=torch.device("cpu"), kv_cache_dtype=torch.bfloat16)
        runner.token_to_kv_pool = SimpleNamespace(mla_seg_page_layout=False)
        runner.decode_attention_backend_str = backends.get("decode", "aiter")
        runner.prefill_attention_backend_str = backends.get("prefill", "aiter")
        runner.model_config = SimpleNamespace(
            attention_arch=AttentionArch.MLA,
            dtype=torch.bfloat16,
            get_num_kv_heads=lambda _tp: num_heads,
            head_dim=576,
            hf_config=SimpleNamespace(model_type="deepseek_v3"),
            is_multimodal=False,
            num_attention_heads=num_heads,
            qk_rope_head_dim=64,
            v_head_dim=512,
        )
        runner.req_to_token_pool = SimpleNamespace(
            req_to_token=None, row_width=128, size=2
        )
        spec = SimpleNamespace(
            speculative_algorithm="EAGLE" if num_draft_tokens else None,
            speculative_attention_mode="decode",
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=num_draft_tokens,
            speculative_num_steps=num_draft_tokens and num_draft_tokens - 1,
        )
        parallel = SimpleNamespace(
            attn_dcp_size=1, attn_dp_enabled=False, attn_tp_size=1
        )
        deterministic = SimpleNamespace(enable_deterministic_inference=False)
        schedule = SimpleNamespace(
            chunked_prefill_size=None, enable_mixed_chunk=False, page_size=1
        )
        for name, value in (
            ("get_exec", lambda: SimpleNamespace(deterministic=deterministic)),
            ("get_parallel", lambda: parallel),
            ("get_schedule", lambda: schedule),
            ("get_spec", lambda: spec),
            ("is_dp_attention_enabled", lambda: False),
            ("is_gfx1250_supported", lambda: False),
            ("is_gfx95_supported", lambda: gfx950),
            ("resolve_window_kv_pool", lambda _runner: None),
            ("resolve_window_id_space", lambda *_args: None),
            ("_kv_cache_is_vectorized_5d", lambda _pool: False),
            ("_require_untranslated_storage", lambda *_args: None),
            # The backend rewrites these globals; patching them restores them.
            ("_use_mla_ps_kernel", True),
            ("fast_mode", False),
            ("intra_batch_mode", True),
        ):
            patcher = patch.object(aiter_backend, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        aiter_backend.AiterAttnBackend(runner, skip_prefill=True)
        return aiter_backend._use_mla_ps_kernel, aiter_backend.fast_mode

    def test_128_heads_verify_on_the_masked_kernel(self):
        self.assertEqual(self._persistent(128, 4), (True, True))

    def test_more_than_4_draft_tokens_fail_at_startup(self):
        with self.assertRaisesRegex(ValueError, "at most 4 draft tokens"):
            self._persistent(128, 5)

    def test_startup_check_is_only_for_aiter_verify_on_mi300(self):
        self._persistent(128, 5, decode="triton")
        self._persistent(16, 5)
        with self.assertRaises(ValueError):
            self._persistent(128, 5, prefill="triton")

    def test_gfx950_keeps_its_kernel(self):
        for tokens in (4, 5):
            self.assertEqual(self._persistent(128, tokens, gfx950=True), (False, False))

    def test_one_token_steps_keep_their_kernel(self):
        self.assertEqual(self._persistent(128, None), (False, False))
        self.assertEqual(self._persistent(128, 1), (False, False))

    def test_16_heads_keep_their_kernel(self):
        self.assertEqual(self._persistent(16, 4), (False, False))


if __name__ == "__main__":
    unittest.main()
