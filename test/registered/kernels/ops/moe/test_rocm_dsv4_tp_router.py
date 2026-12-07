"""DeepSeek-V4 TP router (sglang.kernels.ops.moe.rocm_dsv4_tp_router) vs the stock chain, for
gate and hash layers: the routes bit for bit (rocm_router_gate, or the fused hash top-k), and
through the aiter wrappers the stock sort of those routes and aiter's stage1 MXFP8 quant of the
sorted rows: fp8 rows bit for bit, e8m0 scales on every real sorted row."""

import contextlib
import unittest
import unittest.mock

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=150, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

# DeepSeek-V4-Pro TP8: 384 routed experts + the fused shared one, top-6 + shared slot
NUM_ROUTED, TOPK, HIDDEN = 384, 6, 7168
NUM_EXPERTS = NUM_ROUTED + 1
ROUTED_SCALING = 2.5


def _gfx950():
    return (
        bool(torch.version.hip)
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    )


def _scale_rows(scale):
    """[rows, groups] e8m0 bytes of a scale in aiter's swizzled MX GEMM tile layout."""
    from aiter.ops.shuffle import shuffle_scale

    rows, groups = scale.shape
    ids = torch.arange(-(-rows // 256) * 256 * groups, device=scale.device)
    swizzled = shuffle_scale(ids.to(torch.int32).view(-1, groups)).view(-1).long()
    address = torch.empty_like(ids)
    address[swizzled] = ids
    return scale.view(torch.uint8).view(-1)[address[: rows * groups]].view(rows, groups)


@unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
class TestRocmDsv4TpRouter(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        import aiter.fused_moe as fm

        from sglang.kernels.ops.moe import moe_sorting_small as S
        from sglang.kernels.ops.moe import rocm_dsv4_tp_router as R

        orig_sort = fm._moe_sorting_impl
        orig_quant = fm.fused_dynamic_mxfp8_quant_moe_sort
        if not S.apply_aiter_small_moe_sort_patch():
            raise unittest.SkipTest("the pinned aiter keeps its own MoE sort")
        if fm._moe_sorting_impl is orig_sort:
            # an earlier import already patched aiter; recover the originals
            orig_sort = fm._moe_sorting_impl.__wrapped__
            orig_quant = fm.fused_dynamic_mxfp8_quant_moe_sort.__wrapped__
        cls.fm, cls.R = fm, R
        cls.orig_sort = staticmethod(orig_sort)
        cls.orig_quant = staticmethod(orig_quant)
        cls.dev = torch.device("cuda", 0)

    def _inputs(self, m, seed, hot=None):
        g = torch.Generator(device=self.dev).manual_seed(seed)
        x = (torch.randn(m, HIDDEN, device=self.dev, generator=g) * 2).bfloat16()
        logits = torch.randn(m, NUM_ROUTED, device=self.dev, generator=g).bfloat16()
        bias = torch.randn(NUM_ROUTED, device=self.dev, generator=g) * 0.1
        if hot is not None:  # skewed routing: every row picks among `hot` experts
            bias[:hot] += 20.0
        return x, logits, bias.bfloat16()

    def _gate(self, x, logits, bias):
        return self.R.router_gate_quant(
            logits,
            bias,
            TOPK,
            True,
            ROUTED_SCALING,
            sort_input=self.R.RouterSortInput(hidden_states=x),
            num_shared=1,
            num_token_non_padded=None,
        )

    def _assert_same_quant(self, ours, ref, sort, m, msg):
        sid, nv = sort[0], sort[3]
        self.assertTrue(
            torch.equal(ours[0].view(torch.uint8), ref[0].view(torch.uint8)), msg
        )
        # padding rows of a block hold no pair and are never read
        real = sid[: int(nv[0])]
        real = torch.nonzero((real & 0xFFFFFF) < m).flatten()
        self.assertEqual(real.numel(), m * (TOPK + 1), msg)
        # only the groups of a row are compared; a padded scale tile's pad is never read
        groups = ref[0].shape[-1] // 32
        self.assertTrue(
            torch.equal(
                _scale_rows(ref[1])[real, :groups], _scale_rows(ours[1])[real, :groups]
            ),
            msg,
        )

    def test_gate_matches_rocm_router_gate(self):
        from sglang.kernels.ops.moe.rocm_router_gate import rocm_router_gate

        for m in (1, 2, 7, 36, 37, 200, 256, 292, 293, 1300, 4096):
            x, logits, bias = self._inputs(m, seed=m)
            # few distinct levels: many ties, broken as aiter breaks them
            tied = (logits.float() * 2).round().bfloat16()
            for name, lg, b in (
                ("random", logits, bias),
                ("ties", tied, bias),
                ("no bias", logits, None),
            ):
                msg = f"m={m} {name}"
                with self.R.router_sort_scope(torch.nn.Identity()):
                    w, ids = self._gate(x, lg, b)
                ref_w, ref_ids = rocm_router_gate(
                    lg, b, TOPK, True, ROUTED_SCALING, num_shared=1
                )
                self.assertTrue(torch.equal(ids, ref_ids), "ids " + msg)
                self.assertTrue(torch.equal(w, ref_w), "weights " + msg)

    def test_gate_clamps_positive_infinity(self):
        """A +inf logit with a bias scores FLT_MAX as in rocm_router_gate: finite weights, no NaN."""
        from sglang.kernels.ops.moe.rocm_router_gate import rocm_router_gate

        for dtype in (torch.bfloat16, torch.float32):
            x, logits, _ = self._inputs(3, seed=11)
            lg = logits.to(dtype)
            lg[0] = 0.0
            lg[0, 0] = float("inf")
            lg[2, 5] = float("inf")
            bias = torch.zeros(NUM_ROUTED, device=self.dev).bfloat16()
            msg = f"dtype={dtype}"
            with self.R.router_sort_scope(torch.nn.Identity()):
                w, ids = self._gate(x, lg, bias)
            ref_w, ref_ids = rocm_router_gate(
                lg, bias, TOPK, True, ROUTED_SCALING, num_shared=1
            )
            self.assertTrue(bool(torch.isfinite(w).all()), "finite " + msg)
            self.assertTrue(torch.equal(ids, ref_ids), "ids " + msg)
            self.assertTrue(torch.equal(w, ref_w), "weights " + msg)

    def _check_route_lane_chain(self, x, w, ids, m, bs, msg):
        """!sort_self / !a1_self / !a1_scale_self: the routes' sort and quant equal the stock
        sort of the same routes (sglang's small sort or aiter's) and aiter's quant on it."""
        fm = self.fm
        ref_sort = fm._moe_sorting_impl(
            ids.clone(), w.clone(), NUM_EXPERTS, HIDDEN, torch.bfloat16, bs,
            None, None, 0, True,
        )  # fmt: skip
        sort = fm._moe_sorting_impl(
            ids, w, NUM_EXPERTS, HIDDEN, torch.bfloat16, bs, None, None, 0, True
        )  # fmt: skip
        self.assertIsNone(self.R._routes.get(), msg)
        nv = int(ref_sort[3][0])
        self.assertTrue(torch.equal(sort[3], ref_sort[3]), "num_valid " + msg)
        for i, name in ((0, "sorted_ids"), (1, "sorted_weights")):
            self.assertTrue(torch.equal(sort[i][:nv], ref_sort[i][:nv]), name + msg)
        self.assertTrue(
            torch.equal(sort[2][: nv // bs], ref_sort[2][: nv // bs]), "eids " + msg
        )
        self.assertTrue(bool((sort[4] == 0).all()), "moe_buf " + msg)
        sid, sw, _, nvt, _ = sort
        quant_kw = dict(
            sorted_ids=sid,
            num_valid_ids=nvt,
            token_num=m,
            topk=TOPK + 1,
            block_size=bs,
            sorted_weights=sw,
            num_experts_upper_bound=NUM_EXPERTS,
        )
        a1 = fm.fused_dynamic_mxfp8_quant_moe_sort(x, **quant_kw)
        ref_a1 = self.orig_quant(x, **quant_kw)
        self._assert_same_quant(a1, ref_a1, sort, m, "a1 " + msg)

    def test_route_lane_sort_and_quant_through_the_aiter_wrappers(self):
        """K2 (HIP and Triton) up to 292 rows, the prefill sort above. The HIP kernel must build
        here and take exactly block size 32 up to 292 rows, so a broken HIP source cannot pass
        on the Triton fallback."""
        from sglang.kernels.ops.moe.rocm_dsv4_tp_router import route_k2_hip

        self.assertTrue(route_k2_hip.load(), "HIP K2 failed to build or load")
        for hip_k2 in (True, False):
            for bs in (32, 64):
                for m in (1, 2, 7, 28, 29, 36, 37, 140, 200, 292, 293, 1300, 4096):
                    for hot in (None, 12):
                        msg = f" hip_k2={hip_k2} bs={bs} m={m} hot={hot}"
                        x, logits, bias = self._inputs(m, seed=m * 5 + bs, hot=hot)
                        with (
                            (
                                unittest.mock.patch.object(
                                    route_k2_hip, "load", lambda: False
                                )
                                if not hip_k2
                                else contextlib.nullcontext()
                            ),
                            unittest.mock.patch.object(
                                route_k2_hip, "launch", wraps=route_k2_hip.launch
                            ) as launch,
                        ):
                            with self.R.router_sort_scope(torch.nn.Identity()):
                                w, ids = self._gate(x, logits, bias)
                                self._check_route_lane_chain(x, w, ids, m, bs, msg)
                        expect_hip = hip_k2 and bs == 32 and m <= route_k2_hip.MAX_M
                        self.assertEqual(launch.called, expect_hip, "HIP launch" + msg)

    def test_hash_lane(self):
        """The fused hash top-k equals sglang's hash top-k with the shared slot, and its
        sort and quant equal the stock ones."""
        from sglang.kernels.ops.moe.dsv4 import hash_topk

        vocab = 1000
        for m in (1, 7, 140, 292, 293, 1300, 4096):
            msg = f" m={m}"
            x, logits, _ = self._inputs(m, seed=m * 3)
            g = torch.Generator(device=self.dev).manual_seed(m)
            tid2eid = torch.stack(
                [
                    torch.randperm(NUM_ROUTED, device=self.dev, generator=g)[:TOPK]
                    for _ in range(vocab)
                ]
            ).to(torch.int32)
            input_ids = torch.randint(
                0, vocab, (m,), device=self.dev, generator=g, dtype=torch.int64
            )
            # log(1 + exp(x)) rounds to 0 at -20 in fp32.
            logits[0, tid2eid[input_ids[0]].long()] = -20.0
            ref_w, ref_ids = hash_topk(
                router_logits=logits,
                input_ids=input_ids,
                tid2eid=tid2eid,
                num_fused_shared_experts=1,
                routed_scaling_factor=ROUTED_SCALING,
                scoring_func="sqrtsoftplus",
            )
            layer = torch.nn.Identity()
            with self.R.router_sort_scope(layer):
                w, ids = self.R.hash_router_quant(
                    layer, x, logits, input_ids, tid2eid, ROUTED_SCALING
                )
                self.assertTrue(torch.equal(ids, ref_ids.to(torch.int32)), "ids" + msg)
                self.assertTrue(torch.equal(w, ref_w.float()), "weights" + msg)
                self._check_route_lane_chain(x, w, ids, m, 32, msg)


if __name__ == "__main__":
    unittest.main()
