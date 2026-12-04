"""MXFP4 Triton MoE (the triton_mxfp4 runner backend): exact, batch invariant.

Against the torch oracle bit for bit on inputs whose GEMM sums are exact, so
any summation order gives the same bits; on random inputs within a tolerance.
A token's output must not change with the other tokens in the batch, nor with
the batch size (from three tokens up, or at any size with batch_invariant).
"""

import itertools
import unittest

import torch

from sglang.kernels.ops.moe import mxfp4_triton_moe as moe
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.mxfp4_moe_reference import (
    exact_case,
    mxfp4_moe_reference,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_HAS_CUDA = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)
HIDDEN, TOPK, EXPERTS, LIMIT = 5120, 6, 24, 10.0


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def random_case(tokens, inter, gen, scale_lo=116, scale_hi=127, experts=EXPERTS):
    def ints(lo, hi, *shape):
        return torch.randint(lo, hi, shape, generator=gen, device="cuda")

    x = torch.randn(tokens, HIDDEN, generator=gen, device="cuda").to(torch.bfloat16)
    w13 = ints(0, 256, experts, 2 * inter, HIDDEN // 2).to(torch.uint8)
    w2 = ints(0, 256, experts, HIDDEN, inter // 2).to(torch.uint8)
    s13 = ints(scale_lo, scale_hi + 1, experts, 2 * inter, HIDDEN // 32).to(torch.uint8)
    s2 = ints(scale_lo, scale_hi + 1, experts, HIDDEN, inter // 32).to(torch.uint8)
    ids = torch.rand(tokens, experts, generator=gen, device="cuda").topk(TOPK).indices
    route = torch.rand(tokens, TOPK, generator=gen, device="cuda")
    return x, w13, s13, w2, s2, route, ids.int()


def run(case, experts=EXPERTS, **kwargs):
    return moe.mxfp4_triton_moe(*case, experts, swiglu_limit=LIMIT, **kwargs)


@unittest.skipUnless(_HAS_CUDA, "needs a CUDA GPU, SM80 or newer")
class TestMxfp4TritonMoe(CustomTestCase):
    def test_matches_reference_bit_exact(self):
        gen = torch.Generator(device="cuda").manual_seed(1)
        for inter, tokens in itertools.product([576, 288], [1, 2, 3, 33, 300]):
            case = exact_case(tokens, EXPERTS, HIDDEN, inter, TOPK, gen)
            ids = case[-1]
            # Experts another EP rank owns come as -1.
            drop = torch.rand(ids.shape, generator=gen, device="cuda") < 0.1
            ids.masked_fill_(drop, -1)
            want = mxfp4_moe_reference(*case[:-1], ids, LIMIT)
            for packed, invariant in itertools.product([True, False], [True, False]):
                with self.subTest(
                    inter=inter, tokens=tokens, packed=packed, invariant=invariant
                ):
                    got = run(case, packed=packed, batch_invariant=invariant)
                    self.assertTrue(torch.equal(bits(got), bits(want)))

    def test_close_to_reference(self):
        gen = torch.Generator(device="cuda").manual_seed(2)
        for inter, tokens in itertools.product([576, 288], [1, 5, 300]):
            case = random_case(tokens, inter, gen)
            want = mxfp4_moe_reference(*case, LIMIT, out_dtype=torch.float32)
            got = run(case, out_dtype=torch.float32)
            err = (got - want).norm() / want.norm()
            self.assertLess(err.item(), 2e-3, (inter, tokens))

    def test_packed_decoder_gives_the_same_bits(self):
        gen = torch.Generator(device="cuda").manual_seed(3)
        for (lo, hi), tokens in itertools.product(
            [(0, 128), (115, 128), (0, 20)], [3, 33, 1100]
        ):
            case = random_case(tokens, 576, gen, lo, hi)
            with self.subTest(scales=(lo, hi), tokens=tokens):
                self.assertTrue(
                    torch.equal(run(case, packed=True), run(case, packed=False))
                )

    def test_batch_invariance(self):
        # Probe tokens alone, then among companions of other batch sizes (both
        # row tiles: 16 below 8 * EXPERTS slots, 32 above) at random positions.
        gen = torch.Generator(device="cuda").manual_seed(4)
        for inter in (576, 288):
            pool = random_case(4200, inter, gen)
            x, route, ids = pool[0], pool[5], pool[6]

            def rows(index, **kwargs):
                case = (x[index], *pool[1:5], route[index], ids[index])
                return run(case, **kwargs)

            for invariant, sizes in (
                (False, [3, 8, 24, 40, 300, 4096]),
                (True, [1, 2, 3, 24, 300, 4096]),
            ):
                probes = torch.arange(min(sizes), device="cuda")
                alone = rows(probes, batch_invariant=invariant)
                for size in sizes:
                    for _ in range(2):
                        others = torch.randperm(
                            4200 - len(probes), generator=gen, device="cuda"
                        )[: size - len(probes)] + len(probes)
                        index = torch.cat([probes, others])
                        order = torch.randperm(size, generator=gen, device="cuda")
                        out = rows(index[order], batch_invariant=invariant)
                        where = torch.argsort(order)[: len(probes)]
                        with self.subTest(inter=inter, invariant=invariant, size=size):
                            self.assertTrue(torch.equal(bits(out[where]), bits(alone)))
            # Without batch_invariant 1-2 tokens take the GEMV path, which is
            # batch invariant among those sizes.
            one = rows(torch.tensor([7], device="cuda"))
            two = rows(torch.tensor([9, 7], device="cuda"))
            self.assertTrue(torch.equal(bits(two[1:]), bits(one)))

    def test_deterministic(self):
        gen = torch.Generator(device="cuda").manual_seed(5)
        for tokens in (1, 6, 300):
            case = random_case(tokens, 576, gen)
            first = run(case)
            for _ in range(20):
                self.assertTrue(torch.equal(bits(run(case)), bits(first)))


if __name__ == "__main__":
    unittest.main()
