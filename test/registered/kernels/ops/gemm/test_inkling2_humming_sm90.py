"""Humming's WGMMA expert GEMM on the Marlin NVFP4 weights (inkling2_humming_sm90):
the shared bytes against Humming's own transform, every kernel of the stream-K-free
table against the Marlin MoE GEMM, the Marlin routing at any block size, and where
Inkling2Experts switches to it."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=240, stage="base-b-kernel-unit", runner_config="1-gpu-large")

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

    def test_experts_switch_at_the_row_threshold(self):
        """Inkling2Experts runs both NVFP4 GEMMs on Humming once tokens x top-k reaches
        32 rows per global expert and the local rows x hidden reach MIN_LOCAL_WORK,
        matching Marlin's output, and keeps Marlin below either and under
        batch-invariant mode."""
        from sglang.kernels.ops.gemm import inkling2_humming_sm90 as h
        from sglang.srt.layers.quantization.inkling2 import Inkling2QuantConfig
        from sglang.srt.model_loader.utils import set_default_torch_dtype
        from sglang.srt.models.inkling_common import inkling2_moe as moe
        from sglang.test.inkling2_test_utils import precision_group

        experts, top_k, hidden = 8, 2, 512
        threshold = 32 * experts // top_k
        # One rank on one GPU: inkling2_comm returns a world-size-1 group's own sums.
        parallel = SimpleNamespace(
            moe_tp_rank=0,
            moe_tp_size=1,
            moe_ep_rank=0,
            moe_ep_size=1,
            moe_dp_size=1,
            moe_ep_group=SimpleNamespace(world_size=1),
        )
        prefix = "model.llm.layers.0.mlp.experts."
        names = [prefix + name + "_weight" for name in ("w13", "w2")]
        quant = Inkling2QuantConfig(
            {"model": {"parameter_groups": [precision_group("nvfp4", names)]}}
        )
        config = SimpleNamespace(
            hidden_size=hidden,
            intermediate_size=512,
            mlp_gate_softcap=4,
            mlp_up_softcap=25,
            num_experts_per_tok=top_k,
            route_scale=8.0,
        )
        gemm = mock.Mock(wraps=h.gemm)
        # The threshold's local work: one rank holds every expert.
        work = threshold * top_k * hidden
        torch.manual_seed(0)
        with (
            mock.patch.object(moe, "get_parallel", lambda: parallel),
            mock.patch.object(h, "gemm", gemm),
            torch.device("cuda"),
            set_default_torch_dtype(torch.bfloat16),
        ):
            layer = moe.Inkling2Experts(config, experts, prefix, quant)
            for name, value in layer.named_parameters():
                if name.endswith("outer_scale_denominator"):
                    value.fill_(2688)
                elif value.dtype == torch.uint8:
                    value.copy_(torch.randint(0, 256, value.shape, dtype=torch.uint8))
                else:
                    value.copy_((torch.rand(value.shape) + 0.125).to(value.dtype))
            layer.swizzle_nvfp4_scales()
            for tokens, min_work, invariant, calls in (
                (threshold - 1, work, False, 0),
                (threshold, work + 1, False, 0),
                (threshold, work, True, 0),
                (threshold, work, False, 2),
            ):
                x = torch.randn(tokens, hidden)
                ids = torch.stack(
                    [torch.randperm(experts)[:top_k] for _ in range(tokens)]
                )
                weights = torch.rand(tokens, top_k, dtype=torch.float32)
                gemm.reset_mock()
                with (
                    mock.patch.object(h, "MIN_LOCAL_WORK", min_work),
                    mock.patch.object(
                        moe, "is_batch_invariant_mode_enabled", lambda: invariant
                    ),
                ):
                    out = layer(x, weights, ids)
                self.assertEqual(gemm.call_count, calls, (tokens, min_work, invariant))
            packs, layer._humming = layer._humming, {}
            ref = layer(x, weights, ids)
            layer._humming = packs
        ulps = (_ordered_bits(out) - _ordered_bits(ref)).abs()
        self.assertLessEqual(int((ulps > 0).sum()), out.numel() // 100)


if __name__ == "__main__":
    unittest.main()
