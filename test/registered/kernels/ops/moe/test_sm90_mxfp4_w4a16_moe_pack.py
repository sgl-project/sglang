"""CPU unit tests for SM90 W4A16 MXFP4 weight packing, GF(2) code inversion,
UE8M0 scale shifting, slab permutation, input validation, and expert-capacity
selection.

Note: these CPU tests prove pack/unpack invertibility and algebraic invariants
against ``_decoded``; device-layout equivalence with the SM90 kernels is
verified by the Hopper GPU tests in ``test_sm90_mxfp4_w4a16_moe.py``."""

from __future__ import annotations

import random
import unittest

import torch

from sglang.kernels.ops.moe.sm90_mxfp4_w4a16_moe import (
    _code_encode_table_cpu,
    _decoded,
    pack_mxfp4_weights,
    select_expert_cap,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

_E2M1_LUT = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


def _unpack_sm90_mxfp4_to_f32(
    packed: torch.Tensor, gs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert pack_mxfp4_weights layout into ``(codes [E, R, K], values [E, R, K])``."""
    E, kc, r_blk, block_bytes = packed.shape
    assert block_bytes == 34816
    R = r_blk * 256
    K = kc * 256

    pairs_i64 = packed[..., :32768].contiguous().view(torch.int64).reshape(E, -1)
    # Build decoded 64-bit code words in Python, then extract 16 nibbles vectorized.
    decoded_u64 = [
        [_decoded(val & 0xFFFFFFFFFFFFFFFF) for val in row]
        for row in pairs_i64.tolist()
    ]
    nibble_rows = [
        [(c64 >> (4 * nib)) & 0xF for c64 in row for nib in range(16)]
        for row in decoded_u64
    ]
    decoded_codes = torch.tensor(nibble_rows, dtype=torch.uint8)

    # Invert codes.view(E, R//16, 2, 8, kc, 4, 4, 4, 2, 2).permute(0, 4, 1, 5, 3, 6, 7, 8, 2, 9)
    codes = (
        decoded_codes.reshape(E, kc, R // 16, 4, 8, 4, 4, 2, 2, 2)
        .permute(0, 2, 8, 4, 1, 3, 5, 6, 7, 9)
        .reshape(E, R, K)
    )

    # Invert scales.reshape(E, R//32, 2, 2, 8, kc, 4, 2).permute(0, 5, 1, 4, 7, 2, 6, 3)
    e_stored = (
        packed[..., 32768:]
        .reshape(E, kc, R // 32, 8, 2, 2, 4, 2)
        .permute(0, 2, 5, 7, 3, 1, 6, 4)
        .reshape(E, R, K // 32)
    )

    # Device decoder reconstructs scale_f32 = 2^(e_stored - 253) * gs[e] = 2^(e_orig - 127).
    scale_f32 = (
        torch.pow(2.0, (e_stored.to(torch.int32) - 253).to(torch.float32))
        * gs.view(E, 1, 1)
    ).repeat_interleave(32, dim=2)
    vals = _E2M1_LUT[codes.long()] * scale_f32
    return codes, vals


def _ref_dequant_mxfp4(weight_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    E, R, half_k = weight_u8.shape
    codes = torch.stack((weight_u8 & 15, weight_u8 >> 4), dim=-1).reshape(
        E, R, half_k * 2
    )
    vals = _E2M1_LUT[codes.long()]
    scales = (
        (scale_u8.to(torch.int32) << 23)
        .view(torch.float32)
        .repeat_interleave(32, dim=2)
    )
    return vals * scales


class TestSm90Mxfp4W4A16MoePack(CustomTestCase):
    def test_gf2_encode_decode_roundtrip(self):
        enc = _code_encode_table_cpu()
        self.assertEqual(enc.shape, (8, 256))

        def encode_u64(codes_u64: int) -> int:
            pair = 0
            for i in range(8):
                b = (codes_u64 >> (8 * i)) & 0xFF
                pair ^= int(enc[i, b].item()) & 0xFFFFFFFFFFFFFFFF
            return pair

        # All 64 basis vectors (every single nibble bit).
        for bit in range(64):
            target = 1 << bit
            self.assertEqual(_decoded(encode_u64(target)), target)

        # 256 pseudo-random 64-bit code words.
        rng = random.Random(42)
        for _ in range(256):
            target = rng.getrandbits(64)
            self.assertEqual(_decoded(encode_u64(target)), target)

    def test_pack_mxfp4_weights_exact_reconstruction_multiblock(self):
        # Exercise kc=2, r_blk=2 cross-block ordering and distinct per-expert max_e / gs.
        g = torch.Generator().manual_seed(7)
        E, R, K = 2, 512, 512
        w_u8 = torch.randint(0, 256, (E, R, K // 2), dtype=torch.uint8, generator=g)
        s0 = torch.randint(115, 135, (1, R, K // 32), dtype=torch.uint8, generator=g)
        s1 = torch.randint(100, 112, (1, R, K // 32), dtype=torch.uint8, generator=g)
        s_u8 = torch.cat([s0, s1], dim=0)

        packed, gs = pack_mxfp4_weights(weight_u8=w_u8, scale_u8=s_u8, batch_size=1)
        self.assertEqual(packed.shape, (E, 2, 2, 34816))
        self.assertEqual(gs.shape, (E,))
        self.assertNotEqual(gs[0].item(), gs[1].item())

        _, unpacked_vals = _unpack_sm90_mxfp4_to_f32(packed, gs)
        ref_vals = _ref_dequant_mxfp4(w_u8, s_u8)
        self.assertEqual((unpacked_vals - ref_vals).abs().max().item(), 0.0)

    def test_pack_mxfp4_weights_zero_scale_masking(self):
        g = torch.Generator().manual_seed(11)
        E, R, K = 1, 256, 256
        # Non-zero FP4 codes everywhere (0x77 = +6.0, +6.0).
        w_u8 = torch.full((E, R, K // 2), 0x77, dtype=torch.uint8)
        s_u8 = torch.randint(120, 128, (E, R, K // 32), dtype=torch.uint8, generator=g)
        # Zero out selected UE8M0 blocks; packed codes must be masked to 0.
        s_u8[0, 3, 2] = 0
        s_u8[0, 129, 7] = 0

        packed, gs = pack_mxfp4_weights(weight_u8=w_u8, scale_u8=s_u8)
        codes, unpacked_vals = _unpack_sm90_mxfp4_to_f32(packed, gs)

        self.assertTrue((codes[0, 3, 64:96] == 0).all().item())
        self.assertTrue((codes[0, 129, 224:256] == 0).all().item())
        ref_vals = _ref_dequant_mxfp4(w_u8, s_u8)
        self.assertEqual((unpacked_vals - ref_vals).abs().max().item(), 0.0)

    def test_pack_mxfp4_weights_permute_g1_slab_bijection(self):
        g = torch.Generator().manual_seed(19)
        E, R, K = 1, 256, 256
        w_u8 = torch.randint(0, 256, (E, R, K // 2), dtype=torch.uint8, generator=g)
        s_u8 = torch.randint(120, 128, (E, R, K // 32), dtype=torch.uint8, generator=g)

        packed_perm, gs_perm = pack_mxfp4_weights(
            weight_u8=w_u8, scale_u8=s_u8, permute_g1_slab=True
        )
        _, vals_perm = _unpack_sm90_mxfp4_to_f32(packed_perm, gs_perm)

        # Invert the 64-row slab permutation pi = 16*(wq&1) + 4*wa + (wq>>1).
        s = torch.arange(32)
        wq, wa = s >> 2, s & 3
        pi = 16 * (wq & 1) + 4 * wa + (wq >> 1)
        vals_unperm = vals_perm.view(E, R // 64, 32, 2, K)[:, :, pi].reshape(E, R, K)

        ref_vals = _ref_dequant_mxfp4(w_u8, s_u8)
        self.assertEqual((vals_unperm - ref_vals).abs().max().item(), 0.0)

    def test_pack_mxfp4_weights_validation_errors(self):
        w_ok = torch.zeros((1, 256, 128), dtype=torch.uint8)
        s_ok = torch.full((1, 256, 8), 127, dtype=torch.uint8)

        with self.assertRaises(ValueError):
            pack_mxfp4_weights(
                weight_u8=torch.zeros((1, 128, 128), dtype=torch.uint8),
                scale_u8=torch.full((1, 128, 8), 127, dtype=torch.uint8),
            )
        with self.assertRaises(ValueError):
            pack_mxfp4_weights(
                weight_u8=w_ok,
                scale_u8=torch.full((1, 256, 4), 127, dtype=torch.uint8),
            )
        s_nan = s_ok.clone()
        s_nan[0, 0, 0] = 255
        with self.assertRaises(ValueError):
            pack_mxfp4_weights(weight_u8=w_ok, scale_u8=s_nan)

    def test_select_expert_cap_tiers(self):
        self.assertEqual(select_expert_cap(1), (64, 1024))
        self.assertEqual(select_expert_cap(64), (64, 1024))
        self.assertEqual(select_expert_cap(65), (128, 1024))
        self.assertEqual(select_expert_cap(128), (128, 1024))
        self.assertEqual(select_expert_cap(129), (512, 512))
        self.assertEqual(select_expert_cap(512), (512, 512))


if __name__ == "__main__":
    unittest.main()
