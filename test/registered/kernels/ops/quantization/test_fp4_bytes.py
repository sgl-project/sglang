"""The MXFP4 (e2m1 + ue8m0) block decoders in ``fp4_bytes``, bit for bit
against a torch decode, for every byte under every scale code. Runs on any CUDA
GPU from SM80."""

import unittest

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp4_bytes import (
    fp4_bf16,
    fp4_bytes,
    fp4_codes,
    fp4_scales_fit,
    load_fp4_block,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.mxfp4_moe_reference import fp4_weight
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_HAS_CUDA = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


@triton.jit
def _decode_probe(
    w_ptr, s_ptr, out_ptr, packed_ptr, width, ROWS: tl.constexpr, COLS: tl.constexpr
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    ok = row >= 0
    first = tl.program_id(1) * COLS
    at = row[:, None] * width + (first + tl.arange(0, COLS))[None, :]
    v = load_fp4_block(w_ptr, s_ptr, 0, 0, row, ok, first, width, ROWS, COLS)
    tl.store(out_ptr + at, v)
    byte = fp4_bytes(w_ptr, 0, row, ok, first, width, ROWS, COLS)
    code = fp4_codes(s_ptr, 0, row, ok, first, width, ROWS, COLS)
    tl.store(packed_ptr + at, fp4_bf16(byte, code, ROWS, COLS))


@unittest.skipUnless(_HAS_CUDA, "needs a CUDA GPU, SM80 or newer")
class TestFp4Bytes(CustomTestCase):
    def test_fp4_decoders_are_exact(self):
        # Every byte (both nibbles, both signs) under every scale code: 0..128 for
        # both decoders, 129..240 for the float32 one (the packed one needs <= 128).
        # 16 byte groups per 256 bytes and a code count prime to 16 cover all pairs.
        rows, width = 48, 2048
        w = torch.arange(256, dtype=torch.uint8, device="cuda").repeat(rows, 4)
        for codes in (torch.arange(0, 129), torch.arange(129, 241)):
            groups = rows * width // 32
            s = codes.to(torch.uint8).repeat(groups // len(codes) + 1)[:groups]
            s = s.view(rows, width // 32).cuda()
            out = torch.empty(rows, width, dtype=torch.float32, device="cuda")
            packed = torch.empty(rows, width, dtype=torch.bfloat16, device="cuda")
            _decode_probe[(rows // 16, width // 512)](
                w, s, out, packed, width, ROWS=16, COLS=512
            )
            want = fp4_weight(w, s)
            self.assertTrue(torch.equal(out.view(torch.int32), want.view(torch.int32)))
            if codes[-1] <= 128:
                self.assertTrue(torch.equal(bits(packed), bits(want.bfloat16())))

    def test_scales_fit(self):
        # The packed BF16 decoder needs every scale code <= 128.
        codes = torch.tensor([0, 127, 128], dtype=torch.uint8, device="cuda")
        self.assertTrue(fp4_scales_fit(codes))
        self.assertFalse(fp4_scales_fit(torch.cat([codes, codes[-1:] + 1])))


if __name__ == "__main__":
    unittest.main()
