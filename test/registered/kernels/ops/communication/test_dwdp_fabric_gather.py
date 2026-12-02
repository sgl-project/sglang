"""Single-GPU correctness coverage for ``dwdp_fabric_gather`` (TMA and VECTOR)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.communication.dwdp_fabric_gather import (
    MAX_GATHER_OPS,
    TMA_SMEM_BYTES,
    DwdpGatherMode,
    can_use_dwdp_fabric_gather,
    dwdp_fabric_gather,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")

requires_cuda = unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")


class TestDwdpFabricGather(CustomTestCase):
    def _run_gather_case(
        self,
        mode: DwdpGatherMode,
        op_sizes: list[int],
        num_ctas: int,
    ) -> None:
        if not can_use_dwdp_fabric_gather(mode, len(op_sizes), all_16b_aligned=True):
            self.skipTest(f"{mode.name} not supported on this device")

        device = torch.device("cuda")
        # Align each slice offset to 32 B so both 16 B and 32 B vector paths are exercised.
        aligned_offsets = []
        total_bytes = 0
        for nb in op_sizes:
            aligned_offsets.append(total_bytes)
            total_bytes += (nb + 31) // 32 * 32

        g = torch.Generator(device=device).manual_seed(42)
        src = torch.randint(
            0, 256, (total_bytes,), dtype=torch.uint8, device=device, generator=g
        )
        dst = torch.zeros_like(src)

        # Permute destination order relative to source offsets to verify pointer routing.
        n = len(op_sizes)
        perm = [(i * 7 + 3) % n for i in range(n)]
        dst_offsets = [0] * n
        cur = 0
        for idx in perm:
            dst_offsets[idx] = cur
            cur += (op_sizes[idx] + 31) // 32 * 32

        src_ptrs = torch.tensor(
            [src.data_ptr() + aligned_offsets[i] for i in range(n)],
            dtype=torch.int64,
            device="cpu",
        )
        dst_ptrs = torch.tensor(
            [dst.data_ptr() + dst_offsets[i] for i in range(n)],
            dtype=torch.int64,
            device="cpu",
        )
        nbytes = torch.tensor(op_sizes, dtype=torch.int64, device="cpu")

        stream = torch.cuda.Stream(device=device)
        torch.cuda.current_stream(device).synchronize()
        dwdp_fabric_gather(
            dst_ptrs,
            src_ptrs,
            nbytes,
            num_ctas=num_ctas,
            device_id=device.index,
            stream=stream,
            mode=mode,
        )
        stream.synchronize()

        for i, nb in enumerate(op_sizes):
            got = dst[dst_offsets[i] : dst_offsets[i] + nb]
            ref = src[aligned_offsets[i] : aligned_offsets[i] + nb]
            self.assertTrue(
                torch.equal(got, ref),
                f"mismatch on op {i} (nbytes={nb}, mode={mode.name}, ctas={num_ctas})",
            )

    @requires_cuda
    def test_partial_tiles_and_non_dividing_ctas(self) -> None:
        # Mix sub-tile, exact 48 KiB tile, 48 KiB + 16 B, and multi-tile sizes;
        # use CTA counts (7, 13) that do not divide total tile count.
        op_sizes = [
            16,
            32,
            4096,
            49136,
            49152,
            49168,
            98304 + 64,
            262144 + 16,
            512 * 1024 + 48,
        ]
        for mode in (DwdpGatherMode.VECTOR, DwdpGatherMode.TMA):
            for num_ctas in (7, 13):
                self._run_gather_case(mode, op_sizes, num_ctas=num_ctas)

    @requires_cuda
    def test_max_ops_128(self) -> None:
        # Full MAX_GATHER_OPS (128) batch with mixed partial and multi-tile ops.
        op_sizes = [49152 + ((i * 1024 + 16) % 65536) for i in range(MAX_GATHER_OPS)]
        for mode in (DwdpGatherMode.VECTOR, DwdpGatherMode.TMA):
            self._run_gather_case(mode, op_sizes, num_ctas=19)

    def test_admission_helper(self) -> None:
        self.assertFalse(can_use_dwdp_fabric_gather(DwdpGatherMode.VECTOR, 0, True))
        self.assertFalse(
            can_use_dwdp_fabric_gather(DwdpGatherMode.VECTOR, MAX_GATHER_OPS + 1, True)
        )
        self.assertFalse(can_use_dwdp_fabric_gather(DwdpGatherMode.VECTOR, 8, False))
        self.assertTrue(
            can_use_dwdp_fabric_gather(DwdpGatherMode.VECTOR, MAX_GATHER_OPS, True)
        )

        # SM120 has 99 KiB opt-in shared memory (< 192 KiB required by TMA kernel).
        sm120 = SimpleNamespace(
            is_sm_at_least=lambda major: True,
            smem_per_block_optin=99 * 1024,
        )
        with patch(
            "sglang.kernels.ops.communication.dwdp_fabric_gather.current_arch",
            return_value=sm120,
        ):
            self.assertFalse(can_use_dwdp_fabric_gather(DwdpGatherMode.TMA, 8, True))
            self.assertTrue(can_use_dwdp_fabric_gather(DwdpGatherMode.VECTOR, 8, True))

        sm100 = SimpleNamespace(
            is_sm_at_least=lambda major: True,
            smem_per_block_optin=TMA_SMEM_BYTES,
        )
        with patch(
            "sglang.kernels.ops.communication.dwdp_fabric_gather.current_arch",
            return_value=sm100,
        ):
            self.assertTrue(can_use_dwdp_fabric_gather(DwdpGatherMode.TMA, 8, True))


if __name__ == "__main__":
    unittest.main()
