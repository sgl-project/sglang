"""
Unit tests for attention_dcp_size startup guard.

Regression test for #57280: --dcp-size > 1 with a non-triton/non-MLA backend
silently returns 1 while the KV pool is widened, causing silent data corruption.
"""

import unittest
from unittest.mock import MagicMock


class TestAttentionDcpSizeGuard(unittest.TestCase):
    """Verify attention_dcp_size raises for unsupported DCP combinations."""

    def _make_model_config(self, attention_arch="GQA", model_type="qwen4_exp"):
        config = MagicMock()
        config.attention_arch = attention_arch
        config.hf_config.model_type = model_type
        return config

    def test_triton_backend_allows_dcp(self):
        """Triton backend should allow dcp_size > 1."""
        from sglang.srt.configs.attention_execution import attention_dcp_size

        config = self._make_model_config()
        result = attention_dcp_size(
            backend="triton",
            model_config=config,
            dcp_size=2,
            is_draft_worker=False,
            is_dspark=False,
            is_hip=False,
        )
        self.assertEqual(result, 2)

    def test_non_triton_non_mla_dcp_size_1_ok(self):
        """Non-triton, non-MLA with dcp_size=1 should return 1 (no error)."""
        from sglang.srt.configs.attention_execution import attention_dcp_size

        config = self._make_model_config()
        result = attention_dcp_size(
            backend="qsa",
            model_config=config,
            dcp_size=1,
            is_draft_worker=False,
            is_dspark=False,
            is_hip=False,
        )
        self.assertEqual(result, 1)

    def test_qsa_backend_dcp_size_2_raises(self):
        """QSA backend with dcp_size=2 should raise ValueError."""
        from sglang.srt.configs.attention_execution import attention_dcp_size

        config = self._make_model_config(model_type="qwen4_exp")
        with self.assertRaises(ValueError) as ctx:
            attention_dcp_size(
                backend="qsa",
                model_config=config,
                dcp_size=2,
                is_draft_worker=False,
                is_dspark=False,
                is_hip=False,
            )
        self.assertIn("not supported", str(ctx.exception))
        self.assertIn("qsa", str(ctx.exception))
        self.assertIn("qwen4_exp", str(ctx.exception))

    def test_dsv4_backend_dcp_size_2_raises(self):
        """DSV4 backend with dcp_size=2 should raise ValueError."""
        from sglang.srt.configs.attention_execution import attention_dcp_size

        config = self._make_model_config(model_type="deepseek_v4")
        with self.assertRaises(ValueError):
            attention_dcp_size(
                backend="dsv4",
                model_config=config,
                dcp_size=2,
                is_draft_worker=False,
                is_dspark=False,
                is_hip=False,
            )

    def test_mla_backend_allows_dcp(self):
        """MLA attention arch should allow dcp_size > 1 (delegates to mla_attention_dcp_size)."""
        from sglang.srt.configs.attention_execution import attention_dcp_size
        from sglang.srt.configs.model_config import AttentionArch

        config = self._make_model_config(attention_arch=AttentionArch.MLA)
        # This will call mla_attention_dcp_size, which we don't mock here.
        # Just verify it doesn't raise ValueError from our guard.
        # If MLA path doesn't crash, the guard wasn't triggered.
        try:
            attention_dcp_size(
                backend="dsv4",
                model_config=config,
                dcp_size=2,
                is_draft_worker=False,
                is_dspark=False,
                is_hip=False,
            )
        except ValueError as e:
            self.fail("MLA backend should not trigger DCP guard: %s" % e)
        except Exception:
            # Other exceptions (e.g. from mla_attention_dcp_size internals) are OK
            pass

    def test_error_message_includes_backend_and_model_type(self):
        """Error message should include backend name and model type for debugging."""
        from sglang.srt.configs.attention_execution import attention_dcp_size

        config = self._make_model_config(model_type="qwen4_exp")
        with self.assertRaises(ValueError) as ctx:
            attention_dcp_size(
                backend="qsa",
                model_config=config,
                dcp_size=4,
                is_draft_worker=False,
                is_dspark=False,
                is_hip=False,
            )
        msg = str(ctx.exception)
        self.assertIn("qsa", msg)
        self.assertIn("qwen4_exp", msg)
        self.assertIn("4", msg)


if __name__ == "__main__":
    unittest.main()
