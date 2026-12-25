"""Unit tests for NPU fused top_k_top_p_renorm_prob dispatch in EAGLE verify (#55557)."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=5, suite="extra-a-test-npu")


class TestNpuEagleTopKTopP(unittest.TestCase):
    def _make_sampling_info(self, *, max_top_k, need_top_k=True, need_top_p=True):
        return SimpleNamespace(
            facts=SimpleNamespace(
                max_top_k=max_top_k,
                need_top_k=need_top_k,
                need_top_p=need_top_p,
            ),
            top_ks=torch.tensor([16, 20], dtype=torch.int32),
            top_ps=torch.tensor([0.9, 0.95], dtype=torch.float32),
        )

    def test_npu_fused_top_k_top_p_dispatch_and_fallbacks(self):
        from sglang.srt.speculative import eagle_utils as eu

        fake_probs = MagicMock()
        fake_probs.device = SimpleNamespace(type="npu", index=0)
        fake_probs.dtype = torch.float32
        fake_probs.ndim = 2
        fake_probs.shape = (8, 1024)

        fused_out = torch.full((8, 1024), 0.1, dtype=torch.float32)
        mock_fused = MagicMock(return_value=fused_out)

        with (
            patch.object(eu, "_is_npu", True),
            patch.object(eu, "_npu_top_k_top_p_renorm_prob", mock_fused),
            patch.object(eu, "maybe_detect_nan"),
        ):
            # 1. Both top_k and top_p enabled -> passes repeated top_ks and top_ps.
            info = self._make_sampling_info(max_top_k=20, need_top_p=True)
            out = eu._apply_joint_top_k_top_p(
                fake_probs,
                info,
                draft_token_num=4,
                top_k_renorm_prob=eu._DEFAULT_TOP_K_RENORM_PROB,
                top_p_renorm_prob=eu._DEFAULT_TOP_P_RENORM_PROB,
            )
            self.assertIs(out, fused_out)
            mock_fused.assert_called_once()
            args, kwargs = mock_fused.call_args
            self.assertEqual(args[1].tolist(), [16, 16, 16, 16, 20, 20, 20, 20])
            self.assertEqual(len(args[2]), 8)
            self.assertEqual(kwargs["max_keep"], 20)

            # 2. Only top_k enabled (need_top_p=False) -> passes scalar 1.0 for top_ps.
            mock_fused.reset_mock()
            info_k_only = self._make_sampling_info(max_top_k=20, need_top_p=False)
            eu._apply_joint_top_k_top_p(
                fake_probs,
                info_k_only,
                draft_token_num=4,
                top_k_renorm_prob=eu._DEFAULT_TOP_K_RENORM_PROB,
                top_p_renorm_prob=eu._DEFAULT_TOP_P_RENORM_PROB,
            )
            mock_fused.assert_called_once()
            self.assertEqual(mock_fused.call_args.args[2], 1.0)

            # 3. max_top_k > 2048 -> falls back to separate top_p / top_k path.
            mock_fused.reset_mock()
            fallback_k = MagicMock(return_value=fused_out)
            fallback_p = MagicMock(return_value=fused_out)
            info_big_k = self._make_sampling_info(max_top_k=4096, need_top_p=True)
            with (
                patch.object(eu, "_DEFAULT_TOP_K_RENORM_PROB", fallback_k),
                patch.object(eu, "_DEFAULT_TOP_P_RENORM_PROB", fallback_p),
            ):
                eu._apply_joint_top_k_top_p(
                    fake_probs,
                    info_big_k,
                    draft_token_num=4,
                    top_k_renorm_prob=fallback_k,
                    top_p_renorm_prob=fallback_p,
                )
            mock_fused.assert_not_called()
            fallback_p.assert_called_once()
            fallback_k.assert_called_once()


if __name__ == "__main__":
    unittest.main()
