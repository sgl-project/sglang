"""Bitwise, zero-sync, and in-place peak-memory unit tests for WNA16 Marlin MoE helpers."""

import gc
import unittest

import numpy as np
import torch

from sglang.srt.layers.quantization.marlin_utils import (
    awq_to_marlin_zero_points,
    marlin_moe_permute_scales,
    marlin_permute_scales,
    marlin_zero_points,
    moe_awq_to_marlin_zero_points,
)
from sglang.srt.layers.quantization.utils import replace_parameter, unpack_cols
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _legacy_awq_to_marlin_zero_points_ref(
    q_zp_packed: torch.Tensor, size_k: int, size_n: int, num_bits: int
) -> torch.Tensor:
    q_zp = unpack_cols(q_zp_packed, num_bits, size_k, size_n)
    if num_bits == 4:
        undo_interleave = np.argsort(np.array([0, 2, 4, 6, 1, 3, 5, 7]))
    elif num_bits == 8:
        undo_interleave = np.argsort(np.array([0, 2, 1, 3]))
    else:
        raise ValueError(f"Unsupported num_bits={num_bits}")
    q_zp = q_zp.reshape((-1, len(undo_interleave)))[:, undo_interleave].ravel()
    q_zp = q_zp.reshape((-1, size_n)).contiguous()
    return marlin_zero_points(q_zp, size_k, size_n, num_bits)


def _legacy_moe_awq_to_marlin_zero_points_ref(
    q_zp_packed: torch.Tensor, size_k: int, size_n: int, num_bits: int
) -> torch.Tensor:
    num_experts = q_zp_packed.shape[0]
    output = torch.empty_like(q_zp_packed)
    for e in range(num_experts):
        output[e] = _legacy_awq_to_marlin_zero_points_ref(
            q_zp_packed[e], size_k, size_n, num_bits
        )
    return output


class TestWna16MarlinMoeRepackAndZp(CustomTestCase):
    def _check_permute_scales(self, device: str) -> None:
        torch.manual_seed(101)
        E, size_k, size_n = 8, 512, 128
        for group_size in (128, 512, -1):
            groups = 1 if group_size == -1 else size_k // group_size
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                with self.subTest(device=device, group_size=group_size, dtype=dtype):
                    s = torch.randn((E, groups, size_n), dtype=dtype, device=device)
                    ref = torch.stack(
                        [
                            marlin_permute_scales(s[e], size_k, size_n, group_size)
                            for e in range(E)
                        ]
                    )
                    got = marlin_moe_permute_scales(s, size_k, size_n, group_size)
                    self.assertTrue(got.is_contiguous())
                    self.assertTrue(torch.equal(ref, got))

    def _check_zero_points(self, device: str) -> None:
        torch.manual_seed(202)
        E, size_k, size_n = 6, 4, 128
        for num_bits in (4, 8):
            pack_factor = 32 // num_bits
            with self.subTest(device=device, num_bits=num_bits):
                # Cover full 32-bit int32 range including high-bit 0x8..0xF nibbles / 0x80..0xFF bytes.
                packed = torch.randint(
                    -(2**31),
                    2**31 - 1,
                    (E, size_k, size_n // pack_factor),
                    dtype=torch.int32,
                    device=device,
                )
                # Ensure negative int32 inputs are definitely present.
                packed[0, 0, 0] = -1
                packed[-1, -1, -1] = -(2**31)

                ref_moe = _legacy_moe_awq_to_marlin_zero_points_ref(
                    packed, size_k, size_n, num_bits
                )
                got_moe = moe_awq_to_marlin_zero_points(
                    packed, size_k, size_n, num_bits
                )
                self.assertTrue(got_moe.is_contiguous())
                self.assertEqual(got_moe.dtype, torch.int32)
                self.assertTrue(torch.equal(ref_moe, got_moe))

                single_ref = _legacy_awq_to_marlin_zero_points_ref(
                    packed[0], size_k, size_n, num_bits
                )
                single_got = awq_to_marlin_zero_points(
                    packed[0], size_k, size_n, num_bits
                )
                self.assertTrue(torch.equal(single_ref, single_got))

    def test_cpu_bitwise_equivalence(self):
        self._check_permute_scales("cpu")
        self._check_zero_points("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_bitwise_and_zero_sync(self):
        self._check_permute_scales("cuda")
        self._check_zero_points("cuda")

        E, size_k, size_n = 8, 4, 128
        scales = torch.randn((E, 4, size_n), dtype=torch.float16, device="cuda")
        packed_4 = torch.randint(
            -(2**31),
            2**31 - 1,
            (E, size_k, size_n // 8),
            dtype=torch.int32,
            device="cuda",
        )
        packed_8 = torch.randint(
            -(2**31),
            2**31 - 1,
            (E, size_k, size_n // 4),
            dtype=torch.int32,
            device="cuda",
        )

        # Verify zero host-device synchronizations on CUDA.
        torch.cuda.synchronize()
        prev = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            _ = marlin_moe_permute_scales(scales, 512, size_n, 128)
            _ = moe_awq_to_marlin_zero_points(packed_4, size_k, size_n, 4)
            _ = moe_awq_to_marlin_zero_points(packed_8, size_k, size_n, 8)
            _ = awq_to_marlin_zero_points(packed_4[0], size_k, size_n, 4)
        finally:
            torch.cuda.set_sync_debug_mode(prev)
        torch.cuda.synchronize()

        # Confirm the legacy reference would trigger syncs on CUDA because of .cpu().numpy().
        with self.assertRaises(RuntimeError):
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
            try:
                _ = _legacy_moe_awq_to_marlin_zero_points_ref(
                    packed_4, size_k, size_n, 4
                )
            finally:
                torch.cuda.set_sync_debug_mode(prev)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_gptq_and_awq_inplace_repack_parity_and_memory(self):
        from sglang.kernels.ops.quantization.awq_marlin_repack import (
            awq_marlin_moe_repack,
        )
        from sglang.srt.hardware_backend.gpu.quantization.gptq_kernels import (
            gptq_marlin_moe_repack,
        )

        device = torch.device("cuda")
        E, size_k, size_n = 32, 1024, 1024

        # 1. GPTQ 4-bit (no actorder) & 8-bit (with actorder perm)
        for num_bits, use_actorder in ((4, False), (8, True)):
            pack_factor = 32 // num_bits
            src = torch.randint(
                -(2**31),
                2**31 - 1,
                (E, size_k // pack_factor, size_n),
                dtype=torch.int32,
                device=device,
            )
            src_snapshot = src.clone()
            if use_actorder:
                perm = torch.stack(
                    [
                        torch.randperm(size_k, dtype=torch.int32, device=device)
                        for _ in range(E)
                    ]
                )
            else:
                perm = torch.empty((E, 0), dtype=torch.int32, device=device)

            # Out-of-place plain tensor path must keep src unmodified.
            ref_out = gptq_marlin_moe_repack(src, perm, size_k, size_n, num_bits)
            self.assertTrue(torch.equal(src, src_snapshot))

            # In-place Parameter path (replace_parameter style).
            layer = torch.nn.Module()
            layer.w = torch.nn.Parameter(src.clone(), requires_grad=False)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            base_alloc = torch.cuda.memory_allocated(device)
            repacked = gptq_marlin_moe_repack(layer.w, perm, size_k, size_n, num_bits)
            replace_parameter(layer, "w", repacked)
            peak_delta = torch.cuda.max_memory_allocated(device) - base_alloc

            self.assertTrue(torch.equal(layer.w.data, ref_out))
            single_expert_bytes = ref_out[0].numel() * ref_out.element_size()
            self.assertLessEqual(peak_delta, 4 * single_expert_bytes)

            # In-place Parameter path (CompressedTensors resize_ + copy_ self-alias pattern).
            layer2 = torch.nn.Module()
            layer2.w = torch.nn.Parameter(src.clone(), requires_grad=False)
            repacked2 = gptq_marlin_moe_repack(layer2.w, perm, size_k, size_n, num_bits)
            layer2.w.resize_(repacked2.shape)
            layer2.w.copy_(repacked2)
            self.assertTrue(torch.equal(layer2.w.data, ref_out))

            del src, src_snapshot, perm, ref_out, layer, repacked, layer2, repacked2
            torch.cuda.empty_cache()

        # 2. AWQ 4-bit
        awq_src = torch.randint(
            -(2**31),
            2**31 - 1,
            (E, size_k, size_n // 8),
            dtype=torch.int32,
            device=device,
        )
        awq_snap = awq_src.clone()
        awq_perm = torch.empty((E, 0), dtype=torch.int32, device=device)

        ref_awq = awq_marlin_moe_repack(awq_src, awq_perm, size_k, size_n, 4)
        self.assertTrue(torch.equal(awq_src, awq_snap))

        layer_awq = torch.nn.Module()
        layer_awq.w = torch.nn.Parameter(awq_src.clone(), requires_grad=False)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        base_alloc = torch.cuda.memory_allocated(device)
        awq_rep = awq_marlin_moe_repack(layer_awq.w, awq_perm, size_k, size_n, 4)
        replace_parameter(layer_awq, "w", awq_rep)
        peak_delta = torch.cuda.max_memory_allocated(device) - base_alloc

        self.assertTrue(torch.equal(layer_awq.w.data, ref_awq))
        single_expert_bytes = ref_awq[0].numel() * ref_awq.element_size()
        self.assertLessEqual(peak_delta, 4 * single_expert_bytes)


if __name__ == "__main__":
    unittest.main()
