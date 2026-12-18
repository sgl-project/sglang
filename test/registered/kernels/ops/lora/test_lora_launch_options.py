"""csgmv LoRA expand kernel with an NVIDIA-tuned config, on any GPU.

The packaged csgmv tuning tables were made on an H200, and the expand tables
set maxnreg, a Triton launch option only the NVIDIA backend has. Triton on
other backends (e.g. Intel XPU) rejects an unknown launch option with
"Keyword argument maxnreg was specified but unrecognised", so the kernel must
pass only the options the current backend accepts.
"""

import unittest
from unittest import mock

import torch
import triton
from triton.backends.compiler import GPUTarget

from sglang.kernels.ops.lora.dense import chunked_sgmv_expand, lora_tuning_config
from sglang.srt.lora.utils import LoRABatchInfo
from sglang.srt.utils import get_device
from sglang.test.ci.ci_register import register_cuda_ci, register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# backend-specific: CUDA accepts maxnreg, so only a non-NVIDIA backend fails if
# chunked_sgmv_expand passes the tuned launch options through unfiltered again.
register_xpu_ci(est_time=10, suite="extra-test-1-gpu-xpu")

# One entry of csgmv_configs/triton_3_5_1/lora_expand,K=4096,R=64,S=3,device=NVIDIA_H200.json
H200_EXPAND_CONFIG = {
    "BLOCK_N": 64,
    "BLOCK_K": 32,
    "num_warps": 4,
    "num_stages": 3,
    "maxnreg": 160,
}


class TestLoRALaunchOptions(CustomTestCase):
    def setUp(self):
        lora_tuning_config._backend_launch_options.cache_clear()

    tearDown = setUp

    def test_expand_kernel_runs_with_h200_config(self):
        """The real expand kernel, given the H200 config, runs and is correct."""
        device = get_device()
        tokens, rank, out_dim, scaling = 32, 16, 256, 2.0
        torch.manual_seed(0)
        x = torch.randn(tokens, rank, dtype=torch.bfloat16, device=device)
        weights = torch.randn(2, out_dim, rank, dtype=torch.bfloat16, device=device)
        # One segment of all tokens on adapter slot 1 (slot 0 is unused).
        batch_info = LoRABatchInfo(
            use_cuda_graph=False,
            bs=1,
            num_segments=1,
            seg_indptr=torch.tensor([0, tokens], dtype=torch.int32, device=device),
            weight_indices=torch.tensor([1], dtype=torch.int32, device=device),
            lora_ranks=torch.tensor([0, rank], dtype=torch.int32, device=device),
            scalings=torch.tensor([0.0, scaling], device=device),
            max_len=tokens,
            seg_lens=torch.tensor([tokens], dtype=torch.int32, device=device),
            permutation=torch.arange(tokens, dtype=torch.int64, device=device),
        )
        slice_offsets = torch.tensor([0, out_dim], dtype=torch.int32, device=device)

        with mock.patch.object(
            chunked_sgmv_expand,
            "get_lora_expand_config",
            return_value=dict(H200_EXPAND_CONFIG),
        ):
            out = chunked_sgmv_expand.chunked_sgmv_lora_expand_forward(
                x, weights, batch_info, slice_offsets, out_dim, None
            )

        expected = scaling * (x.float() @ weights[1].float().T)
        torch.testing.assert_close(out.float(), expected, atol=0.5, rtol=0.02)

    def test_launch_options_match_the_backend(self):
        """Each backend gets the tuned options it supports: NVIDIA keeps maxnreg
        (unchanged behaviour); AMD and the current device get only what they
        accept. The Triton builds for CUDA and XPU both ship the NVIDIA and AMD
        backends, so these targets can be checked without that hardware."""
        current = triton.runtime.driver.active.get_current_target()
        for target in (
            GPUTarget("cuda", 90, 32),
            GPUTarget("hip", "gfx942", 64),
            current,
        ):
            with self.subTest(backend=target.backend):
                lora_tuning_config._backend_launch_options.cache_clear()
                with mock.patch.object(
                    triton.runtime.driver.active,
                    "get_current_target",
                    return_value=target,
                ):
                    kwargs = lora_tuning_config.get_lora_launch_kwargs(
                        H200_EXPAND_CONFIG
                    )
                expected = {"num_warps": 4, "num_stages": 3}
                if target.backend == "cuda":
                    expected["maxnreg"] = 160
                self.assertEqual(kwargs, expected)


if __name__ == "__main__":
    unittest.main()
