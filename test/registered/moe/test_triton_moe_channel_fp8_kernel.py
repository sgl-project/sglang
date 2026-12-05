import itertools
import json
import os
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
import triton

from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.moe.fused_moe_triton import override_config
from sglang.srt.layers.moe.moe_runner.triton_utils import (
    fused_moe_triton_config as moe_config,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import (
    get_config_file_name,
    get_moe_configs,
)
from sglang.srt.layers.moe.topk import TopKConfig, select_experts
from sglang.srt.runtime_context import get_context, get_exec
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=40, stage="base-b", runner_config="1-gpu-small")


def native_w8a8_per_token_matmul(A, B, As, Bs, output_dtype=torch.float16):
    """Matrix multiplication function that supports per-token input quantization and per-column weight quantization"""
    A = A.to(torch.float32)
    B = B.to(torch.float32)

    assert A.shape[-1] == B.shape[-1], "Dimension mismatch"
    assert B.ndim == 2 and B.is_contiguous(), "B must be a 2D contiguous tensor"

    # Reshape input
    M = A.numel() // A.shape[-1]
    B = B.t()  # Transpose weight matrix
    N, K = B.shape
    origin_C_shape = A.shape[:-1] + (K,)
    A = A.reshape(M, N)

    # As is per-token [M, 1], Bs is per-column [1, K]
    C = torch.matmul(A, B)  # [M, K]
    C = As * C * Bs.view(1, -1)  # Broadcast per-column scale

    return C.reshape(origin_C_shape).to(output_dtype)


def fp8_mask(a, mask):
    dtype = a.dtype
    return a.view(torch.int8)[mask].view(dtype)


def torch_w8a8_per_column_moe(a, w1, w2, w1_s, w2_s, score, topk):
    """This function performs fused moe with per-column int8 quantization using native torch."""

    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    B, D = a.shape
    # Perform per-token quantization
    a_q, a_s = scaled_fp8_quant(a, use_per_token_if_dynamic=True)
    # Repeat tokens to match topk
    a_q = a_q.view(B, -1, D).repeat(1, topk, 1).reshape(-1, D)
    # Also repeat the scale
    a_s = a_s.view(B, -1, 1).repeat(1, topk, 1).reshape(-1, 1)  # [B*topk, 1]

    out = torch.zeros(B * topk, w2.shape[1], dtype=a.dtype, device=a.device)

    # Calculate routing
    score = torch.softmax(score, dim=-1, dtype=torch.float32)
    topk_weight, topk_ids = torch.topk(score, topk)
    topk_weight = topk_weight.view(-1)
    topk_ids = topk_ids.view(-1)
    # Process each expert
    for i in range(w1.shape[0]):
        mask = topk_ids == i
        if mask.sum():
            # First MLP layer: note that a_s is now per-token
            inter_out = native_w8a8_per_token_matmul(
                fp8_mask(a_q, mask),
                w1[i],
                fp8_mask(a_s, mask),
                w1_s[i],
                output_dtype=a.dtype,
            )
            # Activation function
            act_out = SiluAndMul().forward_native(inter_out)
            # Quantize activation output with per-token
            act_out_q, act_out_s = scaled_fp8_quant(
                act_out, use_per_token_if_dynamic=True
            )

            # Second MLP layer
            out[mask] = native_w8a8_per_token_matmul(
                act_out_q, w2[i], act_out_s, w2_s[i], output_dtype=a.dtype
            )
    # Apply routing weights and sum
    return (
        out.view(B, -1, w2.shape[1]) * topk_weight.view(B, -1, 1).to(out.dtype)
    ).sum(dim=1)


def _read_tuned_profile_payload():
    """Read the actual packaged profiles, without duplicating their tile values."""
    configured = os.environ.get("SGLANG_MOE_CONFIG_DIR")
    root = (
        Path(configured) / "configs"
        if configured
        else Path(moe_config.__file__).parent / "configs"
    )
    profile_stem = (
        "E=256,N=512,device_name=NVIDIA_L20X," "dtype=fp8_w8a8,per_channel_quant=True"
    )
    candidates = list(root.glob(f"triton_*/{profile_stem}.json"))

    def version_key(path):
        version = path.parent.name.removeprefix("triton_")
        return tuple(int(part) for part in version.split("_"))

    for up_path in sorted(candidates, key=version_key, reverse=True):
        down_path = up_path.with_name(f"{up_path.stem}_down.json")
        if down_path.is_file():
            up = json.loads(up_path.read_text())
            down = json.loads(down_path.read_text())
            # Match get_moe_configs(), which normalizes JSON string keys to int.
            return (
                {int(key): value for key, value in up.items()},
                {int(key): value for key, value in down.items()},
            )
    raise AssertionError(f"Missing tuned gate/up and down profiles under {root}")


class TestW8A8FP8FusedMoE(CustomTestCase):
    DTYPES = [torch.half, torch.bfloat16]
    M = [1, 33]
    N = [128, 1024]
    K = [256, 4096]
    E = [8]
    TOP_KS = [2, 6]
    BLOCK_SIZE = [[64, 64], [64, 128], [128, 64], [128, 128]]
    BLOCK_SIZE = [[128, 128]]
    SEEDS = [0]

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available")
        torch.set_default_device("cuda")

    def _w8a8_fp8_fused_moe(
        self, M, N, K, E, topk, block_size, dtype, seed, tile_config=None
    ):
        with get_context().override_server_args(
            model_path="dummy", tp_size=1, ep_size=1
        ):
            return self._w8a8_fp8_fused_moe_impl(
                M, N, K, E, topk, block_size, dtype, seed, tile_config
            )

    def _w8a8_fp8_fused_moe_impl(
        self, M, N, K, E, topk, block_size, dtype, seed, tile_config=None
    ):
        torch.manual_seed(seed)
        # Initialize int8 quantization parameters
        factor_for_scale = 1e-2
        finfo = torch.finfo(torch.float8_e4m3fn)
        fp8_max = finfo.max
        fp8_min = finfo.min

        # Input tensor
        # M * K
        a = torch.randn((M, K), dtype=dtype) / 10

        # Generate int8 weights
        w1_fp32 = (torch.rand((E, 2 * N, K), dtype=torch.float32) - 0.5) * 2
        w1 = (w1_fp32 * fp8_max).clamp(min=fp8_min, max=fp8_max).to(torch.float8_e4m3fn)

        w2_fp32 = (torch.rand((E, K, N), dtype=torch.float32) - 0.5) * 2
        w2 = (w2_fp32 * fp8_max).clamp(min=fp8_min, max=fp8_max).to(torch.float8_e4m3fn)

        # Generate scale for each column (per-column quantization)
        w1_s = torch.rand(E, 2 * N, device=w1_fp32.device) * factor_for_scale
        w2_s = torch.rand(E, K, device=w2_fp32.device) * factor_for_scale
        score = torch.randn((M, E), dtype=dtype)

        with torch.inference_mode():
            ref_out = torch_w8a8_per_column_moe(a, w1, w2, w1_s, w2_s, score, topk)
            topk_output = select_experts(
                hidden_states=a,
                router_logits=score,
                topk_config=TopKConfig(top_k=topk, renormalize=False),
            )
            with (
                override_config(tile_config)
                if tile_config is not None
                else nullcontext()
            ):
                out = fused_moe(
                    a,
                    w1,
                    w2,
                    topk_output,
                    use_fp8_w8a8=True,  # using fp8
                    use_int8_w8a16=False,
                    use_int8_w8a8=False,
                    per_channel_quant=True,
                    w1_scale=w1_s,
                    w2_scale=w2_s,
                    block_shape=None,  # Not using block quantization
                )

        # Check results
        self.assertTrue(
            torch.mean(torch.abs(out.to(torch.float32) - ref_out.to(torch.float32)))
            / torch.mean(torch.abs(ref_out.to(torch.float32)))
            < 0.05
        )

    def test_w8a8_fp8_fused_moe(self):
        for params in itertools.product(
            self.M,
            self.N,
            self.K,
            self.E,
            self.TOP_KS,
            self.BLOCK_SIZE,
            self.DTYPES,
            self.SEEDS,
        ):
            with self.subTest(
                M=params[0],
                N=params[1],
                K=params[2],
                E=params[3],
                topk=params[4],
                block_size=params[5],
                dtype=params[6],
                seed=params[7],
            ):
                self._w8a8_fp8_fused_moe(*params)

    def test_tuned_per_channel_tile_profiles(self):
        profiles, _ = _read_tuned_profile_payload()
        for m in (1, 16, 256, 768):
            with self.subTest(m=m, tile_config=profiles[m]):
                self._w8a8_fp8_fused_moe(
                    m,
                    512,
                    2048,
                    256,
                    8,
                    None,
                    torch.bfloat16,
                    0,
                    tile_config=profiles[m],
                )

    def test_tuned_profile_selection_and_fallback(self):
        """Profiles are matched narrowly and do not bypass deterministic fallback."""
        profile_up, profile_down = _read_tuned_profile_payload()
        # This sentinel exists only in the test's temporary down file. It
        # distinguishes the dedicated down lookup from the up fallback.
        profile_down[1]["num_stages"] = 3
        get_moe_configs.cache_clear()
        self.addCleanup(get_moe_configs.cache_clear)

        with tempfile.TemporaryDirectory() as config_root:
            version_dir = (
                Path(config_root)
                / "configs"
                / f"triton_{triton.__version__.replace('.', '_')}"
            )
            version_dir.mkdir(parents=True)
            shared = {
                "E": 256,
                "N": 512,
                "dtype": "fp8_w8a8",
                "per_channel_quant": True,
            }
            up_path = version_dir / get_config_file_name(**shared)
            down_path = version_dir / get_config_file_name(**shared, down_moe=True)
            up_path.write_text(json.dumps(profile_up))
            down_path.write_text(json.dumps(profile_down))

            with (
                patch.dict(os.environ, {"SGLANG_MOE_CONFIG_DIR": config_root}),
                get_context().override_server_args(
                    model_path="dummy", tp_size=1, ep_size=1
                ),
            ):
                up = get_moe_configs(**shared)
                self.assertIsNotNone(up)
                self.assertEqual(up[1], profile_up[1])
                self.assertEqual(up[16], profile_up[16])
                self.assertEqual(up[256], profile_up[256])
                self.assertEqual(up[768], profile_up[768])

                down = get_moe_configs(**shared, down_moe=True)
                self.assertIsNotNone(down)
                self.assertEqual(down[1]["num_stages"], 3)
                self.assertEqual(down[16], profile_down[16])

                self.assertIsNone(get_moe_configs(**{**shared, "dtype": "bf16"}))
                self.assertIsNone(
                    get_moe_configs(**{**shared, "per_channel_quant": False})
                )
                with get_exec().deterministic.override(
                    enable_deterministic_inference=True
                ):
                    # Config/environment changes require a fresh lookup: the
                    # runtime flag is deliberately not part of the LRU cache key.
                    get_moe_configs.cache_clear()
                    self.assertTrue(
                        get_exec().deterministic.enable_deterministic_inference
                    )
                    self.assertIsNone(get_moe_configs(**shared))


if __name__ == "__main__":
    unittest.main(verbosity=2)
