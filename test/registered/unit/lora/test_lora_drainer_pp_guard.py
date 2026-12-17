"""
Unit tests for LoRA drainer + pipeline parallelism startup guard.

Regression test for #57645: --lora-drain-wait-threshold > 0 with --pp-size > 1
causes pipeline stages to make different drain decisions (due to per-process
clock differences), leading to batch mismatches and tensor shape errors.

The fix rejects this combination at startup in check_lora_server_args().
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock


def make_server_args(**kwargs):
    """Create a minimal server_args-like object for check_lora_server_args."""
    defaults = dict(
        enable_lora=True,
        lora_paths=[],
        max_lora_rank=64,
        lora_target_modules={"q_proj", "v_proj"},
        max_device_loras=2,
        max_host_loras=4,
        lora_backend="triton",
        moe_runner_backend="cuda",
        enable_lora_overlap_loading=False,
        lora_use_virtual_experts=False,
        lora_drain_wait_threshold=0.0,
        pp_size=1,
        tp_size=1,
        enable_dp_attention=False,
        lora_speculative_algorithm=None,
        speculative_algorithm=None,
        model_path="test-model",
    )
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


class TestLoraDrainerPpGuard(unittest.TestCase):
    """Verify check_lora_server_args rejects lora_drain_wait_threshold > 0 + pp_size > 1."""

    def test_drainer_off_with_pp_ok(self):
        """lora_drain_wait_threshold=0 with pp_size=2 should be accepted."""
        from sglang.srt.arg_groups.lora_hook import check_lora_server_args
        # Should not raise
        check_lora_server_args(make_server_args(
            lora_drain_wait_threshold=0.0,
            pp_size=2,
        ))

    def test_drainer_on_single_gpu_ok(self):
        """lora_drain_wait_threshold > 0 with pp_size=1 should be accepted."""
        from sglang.srt.arg_groups.lora_hook import check_lora_server_args
        # Should not raise
        check_lora_server_args(make_server_args(
            lora_drain_wait_threshold=3.0,
            pp_size=1,
        ))

    def test_drainer_on_with_tp_ok(self):
        """lora_drain_wait_threshold > 0 with tp_size=2 (no PP) should be accepted."""
        from sglang.srt.arg_groups.lora_hook import check_lora_server_args
        # Should not raise
        check_lora_server_args(make_server_args(
            lora_drain_wait_threshold=0.2,
            pp_size=1,
            tp_size=2,
        ))

    def test_drainer_on_with_pp_raises(self):
        """lora_drain_wait_threshold > 0 with pp_size=2 should raise ValueError."""
        from sglang.srt.arg_groups.lora_hook import check_lora_server_args
        with self.assertRaises(ValueError) as ctx:
            check_lora_server_args(make_server_args(
                lora_drain_wait_threshold=3.0,
                pp_size=2,
            ))
        msg = str(ctx.exception)
        self.assertIn("lora-drain-wait-threshold", msg.lower())
        self.assertIn("pp-size", msg.lower())

    def test_drainer_small_threshold_with_pp_raises(self):
        """Even a small threshold > 0 with pp_size > 1 should raise."""
        from sglang.srt.arg_groups.lora_hook import check_lora_server_args
        with self.assertRaises(ValueError):
            check_lora_server_args(make_server_args(
                lora_drain_wait_threshold=0.001,
                pp_size=2,
            ))

    def test_drainer_on_with_pp4_raises(self):
        """lora_drain_wait_threshold > 0 with pp_size=4 should raise."""
        from sglang.srt.arg_groups.lora_hook import check_lora_server_args
        with self.assertRaises(ValueError):
            check_lora_server_args(make_server_args(
                lora_drain_wait_threshold=1.0,
                pp_size=4,
            ))

    def test_error_message_includes_remediation(self):
        """Error message should mention tp-size as an alternative."""
        from sglang.srt.arg_groups.lora_hook import check_lora_server_args
        with self.assertRaises(ValueError) as ctx:
            check_lora_server_args(make_server_args(
                lora_drain_wait_threshold=3.0,
                pp_size=2,
            ))
        msg = str(ctx.exception)
        self.assertIn("tp-size", msg.lower())


if __name__ == "__main__":
    unittest.main()
