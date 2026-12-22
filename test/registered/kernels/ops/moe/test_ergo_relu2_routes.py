"""Ergo on gfx950: AITER ReLU² MXFP4 route rows and the per-route finalize that follows them.

Each expert output is RMS-normalized with that expert's own scale and only then weighted and summed, so the
experts return one row per route and the model combines them. The tests check that chain against a plain torch
evaluation: ranks that do not start at expert 0, local and remote ids in one batch, CUDA-graph padding rows
(expert 0 repeated, weight 0) and an empty batch.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

H, I, TOPK, EPS = (
    8192,
    4096,
    8,
    1e-12,
)  # Ergo: hidden, expert intermediate, top-k, norm eps
E_ALL, E_LOC = 32, 8  # routes tests: an EP4 world, each rank owns 8 experts


def _distinct_ids(num_tokens: int, num_experts: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    rows = [torch.randperm(num_experts, generator=g)[:TOPK] for _ in range(num_tokens)]
    return torch.stack(rows).to(torch.int32).cuda()


def _finalize_reference(routes, ids, weights, scales, first):
    """Per local route: RMSNorm with the expert's scale (bf16 like the kernel), weight, sum in fp32."""
    out = torch.zeros(ids.shape[0], H, dtype=torch.float32, device=ids.device)
    for t in range(ids.shape[0]):
        for k in range(TOPK):
            slot = int(ids[t, k]) - first
            if 0 <= slot < scales.shape[0]:
                y = routes[t, k].float()
                y = y * torch.rsqrt(y.pow(2).mean() + EPS) * scales[slot]
                out[t] += y.to(torch.bfloat16).float() * weights[t, k]
    return out


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestErgoFinalizeLocalIds(CustomTestCase):
    """`_local_expert_ids` + `expert_rmsnorm_weighted_sum` on every rank of EP4 and EP8."""

    def test_every_rank(self):
        from sglang.kernels.ops.moe import ep_moe_kernels as ep
        from sglang.srt.models.ergo import ErgoMoEFeedForward

        for ep_size in (4, 8):
            n_loc = 256 // ep_size
            for rank in range(ep_size):
                first = rank * n_loc
                with self.subTest(ep_size=ep_size, rank=rank):
                    torch.manual_seed(1000 * ep_size + rank)
                    ids = _distinct_ids(24, 256, seed=ep_size * 100 + rank)
                    # Edge ids: first/last local expert and the ids just outside on both sides.
                    for t, e in enumerate(
                        (first, first + n_loc - 1, first - 1, first + n_loc)
                    ):
                        if 0 <= e < 256:
                            ids[t] = torch.tensor(
                                [e] + [i for i in range(256) if i != e][: TOPK - 1]
                            )
                    weights = (
                        torch.rand(24, TOPK, device="cuda") + 0.1
                    )  # unequal route weights
                    scales = (
                        torch.rand(n_loc, H, device="cuda") + 0.5
                    )  # distinct per expert
                    raw = torch.randn(24, TOPK, H, device="cuda").to(torch.bfloat16)
                    is_local = (ids >= first) & (ids < first + n_loc)
                    raw = raw * is_local.unsqueeze(
                        -1
                    )  # AITER leaves other ranks' routes at zero

                    layer = SimpleNamespace(
                        first_local_expert_id=first, keeps_global_expert_ids=True
                    )
                    local_ids = ErgoMoEFeedForward._local_expert_ids(layer, ids)
                    ref = _finalize_reference(raw, ids, weights, scales, first)
                    # The kernel normalizes its input in place.
                    got = ep.expert_rmsnorm_weighted_sum(
                        raw.clone(), local_ids, weights, scales, EPS
                    )
                    torch.testing.assert_close(got.float(), ref, atol=3e-2, rtol=2e-2)

    def test_other_runners_keep_ids(self):
        from sglang.srt.models.ergo import ErgoMoEFeedForward

        ids = torch.arange(8, dtype=torch.int64).view(1, 8)
        layer = SimpleNamespace(first_local_expert_id=64, keeps_global_expert_ids=False)
        self.assertTrue(
            torch.equal(ErgoMoEFeedForward._local_expert_ids(layer, ids), ids.int())
        )

    @unittest.skipUnless(is_gfx95_supported(), "needs gfx950")
    def test_token_major_finalize(self):
        from sglang.kernels.ops.moe import ep_moe_kernels as ep
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
        from sglang.srt.models import ergo

        torch.manual_seed(137)
        first, end = 64, 96
        scales = torch.randn(256, H, device="cuda")
        layer = SimpleNamespace(
            allreduce_ep=True,
            first_local_expert_id=first,
            end_local_expert_id=end,
            expert_output_norm=SimpleNamespace(scale=scales),
            rms_norm_eps=EPS,
        )
        # Cover empty, decode, verify and all column split widths on a nonzero rank.
        for n in (0, 1, 9, 64, 128, 256):
            ids = torch.rand(n, 256, device="cuda").topk(TOPK).indices.int()
            weights = torch.rand(n, TOPK, device="cuda")
            if n:
                ids[0] = torch.tensor([63, 64, 65, 83, 95, 96, 127, 255], device="cuda")
            if n > 1:
                ids[-1].fill_(-1)
                ids[-2].fill_(first)
                weights[-2].zero_()
            local = torch.where((ids >= first) & (ids < end), ids - first, -1)
            rows = torch.randn(n, TOPK, H, device="cuda", dtype=torch.bfloat16)
            rows.masked_fill_((local < 0).unsqueeze(-1), float("nan"))
            ref = ep.expert_rmsnorm_weighted_sum(
                rows.clone(), local, weights, scales[first:end], EPS
            )
            for global_ids in (True, False):
                layer.keeps_global_expert_ids = global_ids
                topk = SimpleNamespace(
                    topk_ids=ids if global_ids else local, topk_weights=weights
                )
                with (
                    self.subTest(n=n, global_ids=global_ids),
                    patch.object(
                        ergo, "finalize_local_routes", wraps=ergo.finalize_local_routes
                    ) as fused,
                ):
                    got = ergo.ErgoMoEFeedForward._finalize_routes(
                        layer,
                        SimpleNamespace(topk_output=topk),
                        StandardCombineInput(rows),
                    )
                    fused.assert_called_once()
                    torch.testing.assert_close(got.hidden_states, ref, atol=0, rtol=0)


@unittest.skipUnless(is_hip() and is_gfx95_supported(), "needs gfx950 (MI350X/MI355X)")
class TestErgoRelu2Routes(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.layers.quantization.mxfp4 import (
            Mxfp4MoEMethod,
            _dequant_mxfp4_to_bf16_torch,
        )

        torch.manual_seed(0)
        u8 = dict(dtype=torch.uint8, device="cuda")
        up = torch.randint(0, 256, (E_LOC, I, H // 2), **u8)
        down = torch.randint(0, 256, (E_LOC, H, I // 2), **u8)
        up_s = torch.randint(121, 127, (E_LOC, I, H // 32), **u8)  # E8M0 2^-6 .. 2^-1
        down_s = torch.randint(121, 127, (E_LOC, H, I // 32), **u8)
        cls.w_up = _dequant_mxfp4_to_bf16_torch(up, up_s)
        cls.w_down = _dequant_mxfp4_to_bf16_torch(down, down_s)

        # The same preshuffle the model applies after loading the checkpoint.
        cls.layer = torch.nn.Module()
        for name, t in (
            ("w13_weight", up),
            ("w2_weight", down),
            ("w13_weight_scale", up_s),
            ("w2_weight_scale", down_s),
        ):
            p = torch.nn.Parameter(t.clone(), requires_grad=False)
            cls.layer.register_parameter(name, p)
        Mxfp4MoEMethod._shuffle_aiter_non_gated_weights(cls.layer)

    def _routes(self, x, ids, first):
        from sglang.kernels.ops.moe.ergo_relu2_routes import relu2_mxfp4_routes

        mask = torch.zeros(E_ALL, dtype=torch.int32, device="cuda")
        mask[first : first + E_LOC] = 1
        L = self.layer
        routes = relu2_mxfp4_routes(
            x,
            L.w13_weight,
            L.w2_weight,
            L.w13_weight_scale,
            L.w2_weight_scale,
            ids,
            mask,
        )
        return routes.view(ids.shape[0], TOPK, H)

    def _assert_routes(self, routes, x, ids, first, tokens):
        """Local routes match relu(x @ up)^2 @ down; routes of other ranks' experts are exactly zero."""
        for t in tokens:
            for k in range(TOPK):
                slot = int(ids[t, k]) - first
                if not 0 <= slot < E_LOC:
                    self.assertTrue((routes[t, k] == 0).all(), (t, k))
                    continue
                act = torch.relu(self.w_up[slot].float() @ x[t].float()).square()
                ref = self.w_down[slot].float() @ act.to(torch.bfloat16).float()
                rel = (routes[t, k].float() - ref).norm() / ref.norm()
                self.assertLess(rel.item(), 2e-2, (t, k, slot))

    def test_nonzero_rank(self):
        first = 2 * E_LOC  # rank 2 of EP4: owns experts 16..23, the others are remote
        x = (torch.randn(16, H, device="cuda") * 0.5).to(torch.bfloat16)
        ids = _distinct_ids(16, E_ALL, seed=1)
        routes = self._routes(x, ids, first)
        self._assert_routes(routes, x, ids, first, range(16))

    def test_graph_padding_rows_after_stale_nan(self):
        # Padding rows route to expert 0 eight times with weight 0. The stage-1 activations of
        # such a row are only partly written; stale NaN left in the allocator must not leak out.
        from sglang.kernels.ops.moe import ep_moe_kernels as ep

        valid, total = 4, 8
        x = (torch.randn(total, H, device="cuda") * 0.5).to(torch.bfloat16)
        ids = torch.cat(
            [
                _distinct_ids(valid, E_ALL, seed=2),
                torch.zeros(total - valid, TOPK, dtype=torch.int32, device="cuda"),
            ]
        )
        weights = torch.cat(
            [
                torch.rand(valid, TOPK, device="cuda") + 0.1,
                torch.zeros(total - valid, TOPK, device="cuda"),
            ]
        )
        scales = torch.rand(E_LOC, H, device="cuda") + 0.5

        stale = torch.full(
            (total, TOPK, I), float("nan"), dtype=torch.bfloat16, device="cuda"
        )
        del stale  # the allocator hands this block to the next same-sized allocation

        routes = self._routes(x, ids, first=0)
        self.assertTrue(torch.isfinite(routes).all())
        self._assert_routes(routes, x, ids, 0, range(valid))
        out = ep.expert_rmsnorm_weighted_sum(routes, ids, weights, scales, EPS)
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue((out[valid:] == 0).all())

    def test_empty_batch(self):
        from sglang.srt.layers.moe.moe_runner.aiter import (
            AiterMoeQuantInfo,
            AiterQuantType,
            AiterRunnerCore,
            AiterRunnerInput,
        )
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

        config = MoeRunnerConfig(activation="relu2", is_gated=False, no_combine=True)
        quant = AiterQuantType.PER_1X32
        runner_input = AiterRunnerInput(
            hidden_states=torch.empty(0, H, dtype=torch.bfloat16, device="cuda"),
            topk_ids=torch.empty(0, TOPK, dtype=torch.int32, device="cuda"),
            topk_weights=torch.empty(0, TOPK, dtype=torch.float32, device="cuda"),
            quant_type=quant,
        )
        quant_info = AiterMoeQuantInfo(
            w13_weight=self.layer.w13_weight,
            w2_weight=self.layer.w2_weight,
            quant_type=quant,
        )
        out = AiterRunnerCore(config).run(runner_input, quant_info, {})
        self.assertEqual(tuple(out.hidden_states.shape), (0, TOPK, H))


if __name__ == "__main__":
    unittest.main()
