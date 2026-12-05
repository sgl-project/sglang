"""Humming's WGMMA expert GEMM on the Marlin NVFP4 weights (inkling2_humming_sm90):
the shared bytes against Humming's own transform, every kernel of the stream-K-free
table against the Marlin MoE GEMM, and the Marlin routing at any block size."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-large")

# One EP rank's experts [START, START + LOCAL) of GLOBAL.
GLOBAL, LOCAL, START, N, K, TOP_K = 64, 16, 16, 512, 1024, 8


def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


def _raw_weights(scale_bytes):
    generator = torch.Generator().manual_seed(0)
    codes = torch.randint(
        0, 256, (LOCAL, N, K // 2), dtype=torch.uint8, generator=generator
    )
    scales = scale_bytes(generator, (LOCAL, N, K // 16))
    return codes.cuda(), scales.cuda().view(torch.float8_e4m3fn)


def _metadata(tokens):
    """_forward_source's metadata of a skewed route: four hot local experts and
    four empty ones."""
    probs = torch.ones(GLOBAL)
    probs[START : START + 4] = 20
    probs[START + LOCAL - 4 : START + LOCAL] = 0
    generator = torch.Generator().manual_seed(tokens)
    flat = torch.multinomial(probs.expand(tokens, GLOBAL), TOP_K, generator=generator)
    flat = flat.flatten().cuda()
    counts = torch.bincount(flat, minlength=GLOBAL).to(torch.int32)
    offsets = torch.zeros(GLOBAL + 1, dtype=torch.int32, device="cuda")
    offsets[1:] = torch.cumsum(counts, 0)
    dst2src = torch.sort(flat, stable=True)[1].to(torch.int32)
    local = counts[START : START + LOCAL], offsets[START : START + LOCAL + 1]
    return flat, *local, dst2src


def _ordered_bits(x):
    """BF16 bit patterns as integers ordered like their values, so adjacent values
    differ by 1."""
    bits = x.contiguous().view(torch.int16).int()
    return torch.where(bits < 0, -(bits & 0x7FFF), bits)


@unittest.skipIf(not _is_sm90(), "Humming's WGMMA GEMM requires an SM90 GPU")
class TestInkling2HummingSm90(unittest.TestCase):
    def test_marlin_bytes_are_humming_layout(self):
        """Humming reads the Marlin weight bytes as they are and the swapped Marlin
        scale bytes as float8e5m3 of 128 x every E4M3 scale code, zero and
        subnormals included."""
        from humming.transform import transform_humming_tensors
        from humming.utils.weight import encode_e5m3_scale

        from sglang.kernels.ops.gemm import inkling2_humming_sm90 as h
        from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as m

        codes, scales = _raw_weights(
            lambda g, shape: torch.randint(
                0, 127, shape, dtype=torch.uint8, generator=g
            )
        )
        self.assertEqual(torch.unique(scales.view(torch.uint8)).numel(), 127)
        weights = h.pack(m.repack(codes, scales), N, K)
        ref = transform_humming_tensors(
            h._layer_config(N, K, LOCAL, codes.device),
            {
                "weight": codes.clone().view(torch.int32),
                "weight_scale": encode_e5m3_scale(scales.float() * 128).contiguous(),
                "weight_scale_2": weights.scale_2.clone(),
            },
        )
        for got, want in (
            (weights.weight, ref["weight"]),
            (h._swapped_scales(weights), ref["weight_scale"]),
        ):
            self.assertTrue(
                torch.equal(
                    got.view(torch.uint8).flatten(), want.view(torch.uint8).flatten()
                )
            )

    def test_every_kernel_matches_marlin(self):
        """Each interval's kernel, picked at its upper bound (the launcher takes
        min_m < m <= max_m) with routing at its tile M, gives the Marlin GEMM's
        result on both projections: at most one BF16 ulp apart and almost never
        apart, whatever valid_m says about the actual rows."""
        from sglang.kernels.ops.gemm import inkling2_humming_sm90 as h
        from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as m
        from sglang.kernels.ops.moe.inkling2_experts_sm90 import fake_quantize

        codes, scales = _raw_weights(
            lambda g, shape: (torch.rand(shape, generator=g) * 4 + 0.25).to(
                torch.float8_e4m3fn
            )
        )
        marlin = m.repack(codes, scales)
        weights = h.pack(marlin, N, K)
        tokens = 512
        flat, counts, offsets, dst2src = _metadata(tokens)
        routed = (flat >= START) & (flat < START + LOCAL)
        rows = flat.numel()
        for top_k, inputs in ((TOP_K, tokens), (1, rows)):
            xq = fake_quantize(
                torch.randn(inputs, K, dtype=torch.bfloat16, device="cuda")
            )[0]
            ref = m.gemm(
                xq, marlin, N, m.route(counts, offsets, rows, tokens, dst2src), top_k
            )
            ref = _ordered_bits(ref[routed])
            for lo, hi, block_m in weights.tiles:
                valid_m = hi if hi > 0 else lo + 1
                routings = h.route((weights,), counts, offsets, rows, dst2src, valid_m)
                out = h.gemm(xq, weights, N, routings, top_k, valid_m)
                ulps = (_ordered_bits(out[routed]) - ref).abs()
                case = (top_k, valid_m, block_m)
                self.assertLessEqual(int(ulps.max()), 1, case)
                self.assertLessEqual(int((ulps > 0).sum()), 8, case)

    def test_route_any_block_size(self):
        """Every local expert's rows (source positions, in order) fill whole blocks
        padded with `rows`, and the blocks past them are -1, also for block sizes
        that are not powers of 2."""
        from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as m

        tokens = 300
        _, counts, offsets, dst2src = _metadata(tokens)
        rows = tokens * TOP_K
        for size in (8, 24, 40, 64, 96):
            sorted_ids, expert_ids, num_padded, _ = m.route(
                counts, offsets, rows, tokens, dst2src, block_size=size
            )
            want_ids, want_experts = [], []
            for expert, (count, offset) in enumerate(
                zip(counts.tolist(), offsets.tolist())
            ):
                blocks = -(-count // size)
                want_ids += dst2src[offset : offset + count].tolist()
                want_ids += [rows] * (blocks * size - count)
                want_experts += [expert] * blocks
            padded = len(want_ids)
            self.assertEqual(int(num_padded), padded, size)
            self.assertEqual(sorted_ids[:padded].tolist(), want_ids, size)
            self.assertTrue(bool((sorted_ids[padded:] == rows).all()), size)
            self.assertEqual(
                expert_ids[: len(want_experts)].tolist(), want_experts, size
            )
            self.assertTrue(bool((expert_ids[len(want_experts) :] == -1).all()), size)


if __name__ == "__main__":
    unittest.main()
