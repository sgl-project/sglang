"""PR336: real channelwise W8A8 SwiGLU, with a one-PPU numerical oracle.

No router implementation is substituted: routes are explicit operator inputs.
"""

import json
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.kernels.fp8_mega_moe import (
    SingleRankGroup,
    check_output,
    load_deep_gemm,
    make_weights,
    native,
    record_mega_moe_counts,
    reference,
)
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=210, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(
    is_sail()
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (8, 9),
    "Channelwise FP8 MegaMoE requires SAIL SM89, not SM80 or a non-SAIL device",
)
class TestFP8MegaMoEPPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.dg = load_deep_gemm()
        cls.previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        cls.addClassCleanup(
            setattr, torch.backends.cuda.matmul, "allow_tf32", cls.previous_tf32
        )
        torch.backends.cuda.matmul.allow_tf32 = False
        cls.distributed = SingleRankGroup()
        cls.addClassCleanup(cls.distributed.close)
        cls.group = cls.distributed.open()

    @torch.inference_mode()
    def test_eplb_counts_valid_routes_and_idle_rank(self):
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.sail.moe import mega_moe

        count, hidden, intermediate = 8, 512, 256
        rng = torch.Generator(device="cuda").manual_seed(53316)
        raw1 = make_weights(count, 2 * intermediate, hidden, rng)
        raw2 = make_weights(count, hidden, intermediate, rng)
        l1, l2 = self.dg.transform_weights_for_fp8_mega_moe(
            raw1, raw2, quantization="channelwise"
        )
        experts = SimpleNamespace(
            num_experts=count,
            _mega_moe_weights_built=True,
            _mega_moe_mma_type="fp8xfp8",
            mega_l1_weights=l1,
            mega_l2_weights=l2,
        )
        moe = SimpleNamespace(experts=experts, num_fused_shared_experts=0)
        x = torch.randn((3, hidden), device="cuda", dtype=torch.bfloat16, generator=rng)
        ids = torch.tensor([[0, 1], [1, 7], [-1, -1]], device="cuda")
        weights = (ids >= 0).float() / 2
        cache = mega_moe._MEGA_MOE_SYMM_BUFFER
        previous = set(cache)
        try:
            with (
                envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(64),
                record_mega_moe_counts(self.group, count) as recorder,
            ):
                counts = mega_moe._local_eplb_load_row(moe)
                self.assertIsNotNone(counts)
                for rows in (3, 0, 3):
                    y = mega_moe.run_mega_routed_experts(
                        experts,
                        x[:rows],
                        ids[:rows],
                        weights[:rows],
                        hidden_size=hidden,
                        intermediate_size=intermediate,
                        top_k=2,
                        num_tokens=rows,
                        activation_clamp=10.0,
                        eplb_load_row=counts,
                    )
                    expected = reference(
                        x[None, :rows],
                        ids[None, :rows],
                        weights[None, :rows],
                        raw1,
                        raw2,
                    )[0]
                    check_output(y, expected)
                self.assertEqual(
                    recorder.get_current_pass_count_buffer().tolist(),
                    [2, 4, 0, 0, 0, 0, 0, 2],
                )
        finally:
            torch.cuda.synchronize()
            for key in set(cache) - previous:
                cache.pop(key).destroy()

    @torch.inference_mode()
    def test_channelwise_swiglu_numerics(self):
        # Supported upstream smoke geometry, plus cached/tail quantization shapes.
        for experts, hidden, intermediate in (
            (8, 512, 256),
            (8, 512, 640),
            (16, 1024, 512),
        ):
            with self.subTest(E=experts, H=hidden, I=intermediate):
                rng = torch.Generator(device="cuda").manual_seed(336 + intermediate)
                capacity, topk = 129, 2
                raw1 = make_weights(experts, 2 * intermediate, hidden, rng)
                raw2 = make_weights(experts, hidden, intermediate, rng)
                l1, l2 = self.dg.transform_weights_for_fp8_mega_moe(
                    raw1, raw2, quantization="channelwise"
                )
                try:
                    buffer = self.dg.get_symm_buffer_for_mega_moe(
                        self.group,
                        experts,
                        capacity,
                        topk,
                        hidden,
                        intermediate,
                        mma_type="fp8xfp8",
                        quantization="channelwise",
                    )
                except (RuntimeError, ValueError, AssertionError) as exc:
                    # A build that only supports EP4/8 is a blocker, NOT a skip or
                    # a four-rank test mislabeled as one-GPU CI.
                    raise RuntimeError(
                        "FP8 MegaMoE one-PPU CI blocker: real single-rank workspace "
                        "construction failed; EP4/8 cannot satisfy the one-GPU lane"
                    ) from exc
                try:
                    self.assertEqual(buffer.num_ranks, 1)
                    self.assertEqual(buffer.mma_type, "fp8xfp8")
                    self.assertEqual(buffer.quantization, "channelwise")
                    source = (
                        torch.randn(
                            (capacity, hidden),
                            device="cuda",
                            dtype=torch.bfloat16,
                            generator=rng,
                        )
                        * 0.1
                    )
                    for iteration, tokens in enumerate((1, 33, 129, 0, 8)):
                        with self.subTest(tokens=tokens):
                            x = source[:tokens].clone()
                            if tokens > 1:
                                x[0].zero_()
                            if iteration == 2:
                                x.mul_(128)
                            rows = torch.arange(tokens, device="cuda")[:, None]
                            slots = torch.arange(topk, device="cuda")[None, :]
                            ids = (
                                ((rows + slots + iteration) % experts)
                                .long()
                                .contiguous()
                            )
                            if iteration == 2:
                                ids[:] = slots
                            weights = torch.rand(
                                (tokens, topk), device="cuda", generator=rng
                            )
                            if tokens > 1:
                                ids[1] = -1
                                weights[-1, 0] = 0
                            out = torch.full(
                                (tokens, hidden),
                                float("nan"),
                                device="cuda",
                                dtype=torch.bfloat16,
                            )
                            actual = native(
                                self.dg, buffer, x, ids, weights, l1, l2, out=out
                            )
                            expected = reference(
                                x[None], ids[None], weights[None], raw1, raw2
                            )[0]
                            torch.cuda.synchronize()
                            report = check_output(actual, expected)
                            if tokens:
                                self.assertGreater(
                                    expected.float().square().sum().item(), 0
                                )
                            if tokens > 1:
                                self.assertEqual(actual[0].count_nonzero().item(), 0)
                                self.assertEqual(actual[1].count_nonzero().item(), 0)
                            print(
                                json.dumps(
                                    dict(
                                        E=experts,
                                        H=hidden,
                                        I=intermediate,
                                        tokens=tokens,
                                        **report,
                                    )
                                ),
                                flush=True,
                            )
                finally:
                    buffer.destroy()


if __name__ == "__main__":
    unittest.main()
