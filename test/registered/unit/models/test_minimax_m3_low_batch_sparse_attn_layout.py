"""Layout test of the MiniMax-M3 low-batch sparse attention's page reads.

Checks the byte offsets the attention kernel uses (``shapes.py``, plain
integers, no ``cutlass``) against the NVFP4 pool's page slot: the code byte of
(token, dim) is ``token * 64 + dim // 2`` and the scale of (token, 16-dim
group) is byte ``8192 + token * 8 + group``, both linear, with the V slot right
after the K slot in a main page row.

It also checks that the lanes of a warp cover each of its 32 tokens' key and
value bytes exactly once, each with the scale of its own token and group.
"""

import unittest

from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import (
    main_page_components,
    page_row_layout,
)
from sglang.srt.models.minimax_common.nvidia.low_batch_sparse_attn import shapes
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE, DIM = 128, 128


def pool_code_byte(token: int, dim: int) -> int:
    return token * (DIM // 2) + dim // 2


def pool_scale_byte(token: int, group: int) -> int:
    return PAGE * DIM // 2 + token * (DIM // 16) + group


class TestSlotLayout(CustomTestCase):
    def test_slot_size(self):
        self.assertEqual(shapes.CODE_BYTES, PAGE * DIM // 2)
        self.assertEqual(shapes.SLOT_BYTES, pool_scale_byte(PAGE - 1, 7) + 1)

    def test_pool_page_row(self):
        """One KV head's main page row as the pool lays it out: K codes, K
        scales, V codes, V scales, each slot's scales right after its codes."""
        offsets, row_bytes = page_row_layout(main_page_components(1, DIM, PAGE))
        self.assertEqual(
            offsets,
            [
                0,
                shapes.CODE_BYTES,
                shapes.SLOT_BYTES,
                shapes.SLOT_BYTES + shapes.CODE_BYTES,
            ],
        )
        self.assertEqual(row_bytes, 2 * shapes.SLOT_BYTES)
        self.assertEqual(row_bytes % 16, 0)

    def test_keys(self):
        """Lane (g, t) loads 16 code bytes and a 2-byte scale word per tile:
        dims 32t .. 32t + 31 of one token, with that token's groups 2t and
        2t + 1."""
        for first in range(0, PAGE, 32):
            seen = set()
            for n in range(4):
                for g in range(8):
                    token = shapes.k_token(first, n, g)
                    self.assertTrue(first <= token < first + 32)
                    for t in range(4):
                        at = shapes.k_code_at(token, t)
                        self.assertEqual(at % 16, 0)  # ld.v4.b32
                        for byte in range(16):
                            dim = 32 * t + 2 * byte
                            self.assertEqual(at + byte, pool_code_byte(token, dim))
                            seen.add((token, dim))
                        scale = shapes.k_scale_at(token, t)
                        self.assertEqual(scale % 2, 0)  # ld.u16
                        for half in range(2):
                            self.assertEqual(
                                scale + half, pool_scale_byte(token, 2 * t + half)
                            )
            self.assertEqual(len(seen), 32 * DIM // 2)

    def test_key_tiles_match_logit_columns(self):
        """The token a lane group loads as tile n's B column g is the token
        the kernel masks for that tile's accumulator column: lanes with
        ``t = g // 2`` hold columns 2t and 2t + 1, tokens
        ``first + 16 (n // 2) + 4t + 2 (n % 2) + e``."""
        for first in range(0, PAGE, 32):
            for n in range(4):
                for t in range(4):
                    for e in range(2):
                        column = 2 * t + e
                        masked = first + 16 * (n // 2) + 4 * t + 2 * (n % 2) + e
                        self.assertEqual(shapes.k_token(first, n, column), masked)

    def test_values(self):
        """Lane (g, t) loads 8 code bytes of each of four consecutive tokens
        per 16-token step, dims 16g .. 16g + 15, and one scale byte a token:
        group g of that same token."""
        self.assertEqual(shapes.V_SCALE_STEP, 8)
        for first in range(0, PAGE, 32):
            seen = set()
            for step in range(2):
                for t in range(4):
                    token0 = shapes.v_token(first, step, t)
                    self.assertEqual(token0, first + 16 * step + 4 * t)
                    for g in range(8):
                        scale = shapes.v_scale_at(token0, g)
                        for i in range(4):
                            token = token0 + i
                            at = shapes.v_code_at(token, g)
                            self.assertEqual(at % 8, 0)  # ld.v2.b32
                            for byte in range(8):
                                dim = 16 * g + 2 * byte
                                self.assertEqual(at + byte, pool_code_byte(token, dim))
                                seen.add((token, dim))
                            # Byte i of ptx.ld_u8x4_every8.
                            self.assertEqual(
                                scale + shapes.V_SCALE_STEP * i,
                                pool_scale_byte(token, g),
                            )
            self.assertEqual(len(seen), 32 * DIM // 2)

    def test_swizzled_scales_would_differ(self):
        """A quad-swizzled V scale word (4 bytes at ``quad * 32 + 4g``) is a
        different set of bytes: it must not be read from this layout."""
        token0, g = shapes.v_token(0, 0, 1), 3
        linear = {shapes.v_scale_at(token0, g) + 8 * i for i in range(4)}
        swizzled = {
            shapes.CODE_BYTES + (token0 // 4) * 32 + 4 * g + i for i in range(4)
        }
        self.assertNotEqual(linear, swizzled)

    def test_buffers(self):
        self.assertEqual(shapes.RECORD_BYTES, 128)
        self.assertGreaterEqual(shapes.RECORD_BYTES, 4 * (shapes.TOPK + 2))
        self.assertEqual(shapes.TOPK % shapes.ATTENTION_CTAS, 0)
        self.assertEqual(shapes.SLOT_BYTES % 16, 0)  # TMA bulk copy
        self.assertEqual(
            shapes.work_entries(608), 1 + shapes.MAX_REQS * 8192 + 32 * 608
        )


if __name__ == "__main__":
    unittest.main()
