"""Check the small-batch handoff in the dense GGUF runtime."""

import unittest
from unittest.mock import patch

import torch
from gguf import GGMLQuantizationType as Q

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.gemm.gguf_mmq_few import gguf_mmq_few
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.gguf import packed_weight

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(
    torch.cuda.is_available()
    and current_arch().cuda is not None
    and (8, 0) <= current_arch().cuda.capability <= (12, 1),
    "Ampere through Blackwell required",
)
class TestGGUFDenseDispatch(unittest.TestCase):
    @torch.inference_mode()
    def test_dispatch(self):
        """Use MMQ-Few for eligible inputs and preserve the stock paths outside the window."""
        from sglang.srt.layers.quantization import gguf as runtime

        weight = torch.from_numpy(packed_weight(Q.Q4_K, 1024, 2048, 11)).cuda()
        x = torch.randn(25, 2048, device="cuda", dtype=torch.bfloat16)
        with patch.object(runtime, "gguf_mmq_few", wraps=gguf_mmq_few) as few:
            y = runtime.fused_mul_mat_gguf(x[:8], weight, Q.Q4_K)
            few.assert_called_once()
            torch.testing.assert_close(
                y, gguf_mmq_few(x[:8], weight, Q.Q4_K), atol=0, rtol=0
            )
            for a in (x[:0], x[:1], x):
                result = runtime.fused_mul_mat_gguf(a, weight, Q.Q4_K)
                self.assertEqual(result.shape, (len(a), 1024))
                self.assertEqual(result.dtype, a.dtype)
            few.assert_called_once()


if __name__ == "__main__":
    unittest.main()
