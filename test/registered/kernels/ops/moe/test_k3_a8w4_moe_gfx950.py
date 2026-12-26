"""Kimi-K3's gfx950 A8W4 MoE must match AITER's A8W4 fused MoE."""

import csv
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

# backend-specific: gfx950 HIP kernels on AITER's preshuffled MXFP4 weights.
register_amd_ci(est_time=49, suite="base-b-test-1-gpu-small-amd-mi35x")


def _gfx950():
    return (
        bool(torch.version.hip)
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    )


# K3.1's TP8 shard (hidden 3584, expert width 384, top-16) at its own expert count: AITER
# only has tuned A8W4 kernels for it (other shapes fall back to a CK path this image cannot
# build). Random bytes in the preshuffled layout serve both sides alike.
E, TOPK, K, I, N = 896, 16, 3584, 384, 3584
BETA, LBETA = 4.0, 25.0


def _weights(g):
    u8 = dict(dtype=torch.uint8, device="cuda", generator=g)
    w13 = torch.randint(0, 256, (E, 2 * I, K // 2), **u8)
    w13s = torch.randint(118, 124, (E * 2 * I, K // 32), **u8)
    w2 = torch.randint(0, 256, (E, N, I // 2), **u8)
    w2s = torch.randint(118, 124, (E * N, (I // 32 + 7) // 8 * 8), **u8)
    return w13, w13s, w2, w2s


def _routes(g, num_tokens, num_experts, *, hot_experts=0):
    """Top-k ids [T, TOPK] int32 and normalized weights; hot_experts > 0 sends every
    token to the first hot_experts experts, the rest of its slots at random."""
    scores = torch.rand(num_tokens, num_experts, device="cuda", generator=g)
    scores[:, :hot_experts] += 2.0
    wt, ids = scores.topk(TOPK, dim=1)
    return ids.to(torch.int32).contiguous(), (wt / wt.sum(1, keepdim=True)).contiguous()


def _aiter_sort_routes(topk_ids, *, num_experts, block_m):
    """AITER moe_sorting's (sorted_ids, expert_ids, num_valid), the counting sort's reference."""
    from aiter.fused_moe import moe_sorting

    weights = torch.ones(topk_ids.shape, dtype=torch.float32, device=topk_ids.device)
    sorted_ids, _, expert_ids, num_valid, _ = moe_sorting(
        topk_ids,
        weights,
        num_experts,
        K,
        torch.bfloat16,
        block_size=block_m,
        accumulate=False,
    )
    return sorted_ids, expert_ids, num_valid


def _expert_rows(sorted_ids, expert_ids, num_valid, block_m):
    """Expert of each block, and per expert its sorted rows (routes and padding); which
    of an expert's blocks a route lands in is unspecified."""
    num_blocks = num_valid[0].item() // block_m
    experts = expert_ids[:num_blocks]
    rows = sorted_ids[: num_blocks * block_m].view(num_blocks, block_m)
    per_expert = {
        e: rows[experts == e].flatten().sort().values.tolist()
        for e in experts.unique().tolist()
    }
    return experts.tolist(), per_expert


@unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
class TestK3A8W4MoeGfx950(CustomTestCase):
    def test_matches_aiter_a8w4(self):
        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe
        from aiter.ops.flydsl.moe_common import GateMode

        from sglang.kernels.ops.moe.k3_a8w4_gfx950 import k3_a8w4_moe
        from sglang.srt.utils.common import temp_set_env

        T = 128
        g = torch.Generator(device="cuda").manual_seed(2)
        w13, w13s, w2, w2s = _weights(g)
        x = torch.randn(T, K, device="cuda", generator=g).to(torch.bfloat16)
        ids, wt = _routes(g, T, E)

        a13, a2 = w13.view(torch.float4_e2m1fn_x2), w2.view(torch.float4_e2m1fn_x2)
        a13.is_shuffled = True
        a2.is_shuffled = True
        # AITER picks MXFP8 activations for SiTUv2 from this env, read per call; bf16 stage-2 partials
        with temp_set_env(AITER_SITUV2_A8W4="1", AITER_OPUS_STAGE2_FP8="0"):
            ref = fused_moe(
                x,
                a13,
                a2,
                wt,
                ids,
                quant_type=QuantType.per_1x32,
                activation=ActivationType.Situv2,
                w1_scale=w13s,
                w2_scale=w2s,
                gate_mode=GateMode.INTERLEAVE.value,  # w13 is GU-interleaved (#49152)
                beta=BETA,
                linear_beta=LBETA,
            )
        # the output is a row-strided view, as the latent half of K3's [latent | shared]
        buf = torch.zeros(T, N + 64, dtype=torch.bfloat16, device="cuda")
        out = k3_a8w4_moe(
            x, ids, wt, w13, w13s, w2, w2s, beta=BETA, linear_beta=LBETA, out=buf[:, :N]
        )
        rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        # measured 3.2e-3 vs AITER's bf16-partials path on MI350X
        self.assertLess(rel, 2e-2, f"vs AITER A8W4: rel_l2={rel:.3e}")
        self.assertEqual(buf[:, N:].abs().max().item(), 0.0, "wrote past the view")

    def test_count_sort_matches_aiter_moe_sorting(self):
        """The counting sort must give AITER moe_sorting's layout: the same expert per
        block and padded row count, and per expert the same routes and padding rows."""
        from sglang.kernels.ops.moe.k3_a8w4_gfx950 import _sort_routes

        g = torch.Generator(device="cuda").manual_seed(3)
        # decode-sized, one prefill chunk, all-gathered K3.1 TP8 prefill; a skewed case
        # where one expert fills hundreds of blocks; 384 experts at the 64-row block
        cases = [
            (1, E, 16, 0),
            (1000, E, 32, 0),
            (32768, E, 64, 0),
            (4096, E, 64, 4),
            (2048, 384, 64, 0),
        ]
        for num_tokens, num_experts, block_m, hot in cases:
            with self.subTest(T=num_tokens, E=num_experts, block_m=block_m, hot=hot):
                ids, _ = _routes(g, num_tokens, num_experts, hot_experts=hot)
                ref = _aiter_sort_routes(ids, num_experts=num_experts, block_m=block_m)
                got = _sort_routes(ids, num_experts=num_experts, block_m=block_m)
                self.assertEqual(got[0].shape, ref[0].shape)
                self.assertEqual(got[1].shape, ref[1].shape)
                self.assertEqual(got[2][0].item(), ref[2][0].item())
                self.assertEqual(
                    _expert_rows(*got, block_m), _expert_rows(*ref, block_m)
                )

    def test_count_sort_output_bitwise_equal_to_aiter_sort(self):
        """Rows of one expert land in another order, which must not change any bit of
        the output: gate/up and down are per row and the reduce gathers by (token, slot)."""
        from sglang.kernels.ops.moe import k3_a8w4_gfx950

        g = torch.Generator(device="cuda").manual_seed(4)
        w13, w13s, w2, w2s = _weights(g)
        for num_tokens, hot in ((128, 0), (4096, 4)):
            with self.subTest(T=num_tokens, hot=hot):
                x = torch.randn(num_tokens, K, device="cuda", generator=g)
                x = x.to(torch.bfloat16)
                ids, wt = _routes(g, num_tokens, E, hot_experts=hot)
                args = (x, ids, wt, w13, w13s, w2, w2s)
                kwargs = dict(beta=BETA, linear_beta=LBETA, allow_aiter_stage1=False)
                got = k3_a8w4_gfx950.k3_a8w4_moe(*args, **kwargs)
                with mock.patch.object(
                    k3_a8w4_gfx950, "_sort_routes", _aiter_sort_routes
                ):
                    ref = k3_a8w4_gfx950.k3_a8w4_moe(*args, **kwargs)
                self.assertTrue(torch.equal(got, ref))

    def test_down_shuffled_scale_matches_natural(self):
        """_down(shuffled_scale=True) must match _down(shuffled_scale=False) bit-for-bit
        for every supported (block_m, inter_dim) combination."""
        from aiter.utility.fp4_utils import e8m0_shuffle

        from sglang.kernels.ops.moe.k3_a8w4_gfx950 import (
            _DOWN_SEG_BLOCKS,
            _Y_CHUNK_COLS,
            _down,
            _sort_routes,
        )

        E, TOPK, N, T = 32, 16, 1024, 64
        g = torch.Generator(device="cuda").manual_seed(11)
        u8 = dict(dtype=torch.uint8, device="cuda", generator=g)
        wt, ids = torch.rand(T, E, device="cuda", generator=g).topk(TOPK, dim=1)
        ids = ids.to(torch.int32).contiguous()
        wt = (wt / wt.sum(1, keepdim=True)).contiguous()

        for inter_dim in (384, 512):
            ig = inter_dim // 32
            ig_pad = (ig + 7) // 8 * 8
            w2 = torch.randint(0, 256, (E, N, inter_dim // 2), **u8)
            w2s = torch.randint(118, 124, (E * N, ig_pad), **u8)
            for block_m in (32, 64):
                sids, eids, nv = _sort_routes(ids, num_experts=E, block_m=block_m)
                rows = eids.shape[0] * block_m
                # Keep FP8 bytes below 0x7F so random inputs contain no NaN.
                inter = torch.randint(0, 120, (rows, inter_dim), **u8)
                inter_s = torch.randint(118, 124, (rows, ig), **u8)
                inter_s_pad = torch.full(
                    (rows, ig_pad), 127, dtype=torch.uint8, device="cuda"
                )
                inter_s_pad[:, :ig] = inter_s
                inter_s_shuf = e8m0_shuffle(inter_s_pad).contiguous()

                y_nat, pos_nat = _down(
                    inter,
                    inter_s,
                    w2,
                    w2s,
                    sids,
                    eids,
                    nv,
                    wt,
                    block_m=block_m,
                    seg_blocks=_DOWN_SEG_BLOCKS,
                    shuffled_scale=False,
                )
                y_shuf, pos_shuf = _down(
                    inter,
                    inter_s_shuf,
                    w2,
                    w2s,
                    sids,
                    eids,
                    nv,
                    wt,
                    block_m=block_m,
                    seg_blocks=_DOWN_SEG_BLOCKS,
                    shuffled_scale=True,
                )
                torch.testing.assert_close(pos_shuf, pos_nat, rtol=0, atol=0)
                # y is [N // _Y_CHUNK_COLS, rows, _Y_CHUNK_COLS]; select only live sorted rows via pos
                # and compare raw int16 bit patterns directly before reduction.
                y_nat_c = y_nat.view(N // _Y_CHUNK_COLS, rows, _Y_CHUNK_COLS).view(
                    torch.int16
                )
                y_shuf_c = y_shuf.view(N // _Y_CHUNK_COLS, rows, _Y_CHUNK_COLS).view(
                    torch.int16
                )
                live = pos_nat.to(torch.int64)
                self.assertTrue(torch.equal(y_shuf_c[:, live, :], y_nat_c[:, live, :]))

    @staticmethod
    def _make_prefill_weights(E=896, K=3584, I=384, N=3584, seed=7):
        g = torch.Generator(device="cuda").manual_seed(seed)
        u8 = dict(dtype=torch.uint8, device="cuda", generator=g)
        w13 = torch.randint(0, 256, (E, 2 * I, K // 2), **u8)
        w13s = torch.randint(118, 124, (E * 2 * I, K // 32), **u8)
        w2 = torch.randint(0, 256, (E, N, I // 2), **u8)
        w2s = torch.randint(118, 124, (E * N, (I // 32 + 7) // 8 * 8), **u8)
        return g, w13, w13s, w2, w2s

    def test_aiter_stage1_eligibility_guards(self):
        """Input shape/device checks, fuse_quant/skip_inter_quant gates, and capture-mode disablement reject invalid launches."""
        import functools
        from types import SimpleNamespace

        from sglang.kernels.ops.moe import k3_a8w4_gfx950 as mod

        E, T, K, I, N, TOPK = 4, 2048, 256, 384, 256, 16
        x = torch.empty((T, K), dtype=torch.bfloat16, device="meta")
        ids = torch.empty((T, TOPK), dtype=torch.int32, device="meta")
        wt = torch.empty((T, TOPK), dtype=torch.float32, device="meta")
        w13 = torch.empty((E, 2 * I, K // 2), dtype=torch.uint8, device="meta")
        w13s = torch.empty((E * 2 * I, K // 32), dtype=torch.uint8, device="meta")
        w2 = torch.empty((E, N, I // 2), dtype=torch.uint8, device="meta")
        w2s = torch.empty(
            (E * N, (I // 32 + 7) // 8 * 8), dtype=torch.uint8, device="meta"
        )
        a_mx_ok = (
            torch.empty((T, K), dtype=torch.uint8, device="meta"),
            torch.empty((T, K // 32), dtype=torch.uint8, device="meta"),
        )
        base = dict(
            hidden_states=x,
            topk_ids=ids,
            topk_weights=wt,
            w13=w13,
            w13_scale=w13s,
            w2=w2,
            w2_scale=w2s,
            a_mx=a_mx_ok,
        )
        self.assertTrue(mod._aiter_stage1_inputs_ok(**base))
        self.assertFalse(
            mod._aiter_stage1_inputs_ok(**{**base, "w13_scale": w13s[:-1].contiguous()})
        )
        self.assertFalse(
            mod._aiter_stage1_inputs_ok(
                **{**base, "w13_scale": torch.empty_like(w13s, device="cpu")}
            )
        )
        self.assertFalse(
            mod._aiter_stage1_inputs_ok(
                **{**base, "topk_weights": wt[:-1].contiguous()}
            )
        )
        self.assertFalse(
            mod._aiter_stage1_inputs_ok(
                **{
                    **base,
                    "w2": torch.empty(
                        (E - 1, N, I // 2), dtype=torch.uint8, device="meta"
                    ),
                }
            )
        )
        self.assertFalse(
            mod._aiter_stage1_inputs_ok(
                **{
                    **base,
                    "w13": torch.empty(
                        (E, 2 * I + 1, K // 2), dtype=torch.uint8, device="meta"
                    ),
                }
            )
        )
        with self.assertRaises(ValueError):
            mod.k3_a8w4_moe(
                x,
                ids,
                wt[:-1].contiguous(),
                w13,
                w13s,
                w2,
                w2s,
                beta=4.0,
                linear_beta=25.0,
            )
        self.assertFalse(
            mod._aiter_stage1_inputs_ok(
                **{
                    **base,
                    "a_mx": (
                        torch.empty((T, K), dtype=torch.bfloat16, device="meta"),
                        a_mx_ok[1],
                    ),
                }
            )
        )
        self.assertFalse(
            mod._aiter_stage1_inputs_ok(
                **{
                    **base,
                    "a_mx": (
                        torch.empty((T, K), dtype=torch.uint8, device="cpu"),
                        a_mx_ok[1],
                    ),
                }
            )
        )
        # Metadata gate requires fuse_quant=="fp8" and skip_inter_quant for flydsl_moe1_afp8_.
        fn = functools.partial(lambda: None, kernelName1="flydsl_moe1_afp8_wfp4")
        meta_base = dict(
            run_1stage=False,
            full_impl=None,
            stage2=object(),
            ksplit=1,
            block_m=64,
            fuse_quant="fp8",
            skip_inter_quant=True,
            stage1=fn,
        )
        self.assertTrue(mod._aiter_stage1_meta_ok(SimpleNamespace(**meta_base)))
        self.assertFalse(
            mod._aiter_stage1_meta_ok(
                SimpleNamespace(**{**meta_base, "fuse_quant": ""})
            )
        )
        self.assertFalse(
            mod._aiter_stage1_meta_ok(
                SimpleNamespace(**{**meta_base, "skip_inter_quant": False})
            )
        )
        self.assertIsNone(
            mod._aiter_stage1_shuffled(
                x,
                ids,
                wt,
                w13,
                w13s,
                w2,
                w2s,
                beta=4.0,
                linear_beta=25.0,
                a_mx=None,
                allow_aiter_stage1=False,
            )
        )

    def test_prefill_aiter_stage1_shuffled_scale(self):
        """Prefill sizes (>= 2048 tokens) dispatch AITER FlyDSL stage-1 with shuffled scales and honor a_mx."""
        from unittest import mock

        from aiter import ActivationType, QuantType

        try:
            from aiter.fused_moe import (  # noqa: F401
                fused_moe,
                fused_moe_prepare_stage2,
            )
        except ImportError:
            self.skipTest("AITER build does not export fused_moe_prepare_stage2")
        from aiter.ops.flydsl.moe_common import GateMode

        from sglang.kernels.ops.moe import k3_a8w4_gfx950 as mod
        from sglang.srt.utils.common import temp_set_env

        E, TOPK, K, I, N = 896, 16, 3584, 384, 3584
        BETA, LBETA = 4.0, 25.0
        g, w13, w13s, w2, w2s = self._make_prefill_weights(E, K, I, N)
        a13, a2 = w13.view(torch.float4_e2m1fn_x2), w2.view(torch.float4_e2m1fn_x2)
        a13.is_shuffled = True
        a2.is_shuffled = True

        # T=2048 selects bm=64 (flydsl_moe1); T=4096 selects bm=32 (flydsl_mxmoe_g1).
        for T in (2048, 4096):
            x = torch.randn(T, K, device="cuda", generator=g).to(torch.bfloat16)
            wt, ids = torch.rand(T, E, device="cuda", generator=g).topk(TOPK, dim=1)
            ids = ids.to(torch.int32).contiguous()
            wt = (wt / wt.sum(1, keepdim=True)).contiguous()
            with temp_set_env(
                AITER_SITUV2_A8W4="1",
                AITER_SITUV2_A4W4="0",
                AITER_OPUS_STAGE2_FP8="0",
                AITER_FLYDSL_FORCE="1",
            ):
                ref = fused_moe(
                    x,
                    a13,
                    a2,
                    wt,
                    ids,
                    quant_type=QuantType.per_1x32,
                    activation=ActivationType.Situv2,
                    w1_scale=w13s,
                    w2_scale=w2s,
                    gate_mode=GateMode.INTERLEAVE.value,
                    beta=BETA,
                    linear_beta=LBETA,
                )
                buf = torch.zeros(T, N + 64, dtype=torch.bfloat16, device="cuda")
                with mock.patch.object(mod, "_down", wraps=mod._down) as spy_down:
                    out = mod.k3_a8w4_moe(
                        x,
                        ids,
                        wt,
                        w13,
                        w13s,
                        w2,
                        w2s,
                        beta=BETA,
                        linear_beta=LBETA,
                        out=buf[:, :N],
                    )
                    self.assertTrue(
                        spy_down.call_args.kwargs["shuffled_scale"],
                        f"T={T}: expected shuffled_scale=True fast path",
                    )
                rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
                self.assertLess(rel, 2e-2, f"T={T} bf16: rel_l2={rel:.3e}")
                self.assertEqual(buf[:, N:].abs().max().item(), 0.0)

                a_mx = mod.quant_mxfp8(x)
                # Pass zeros as hidden_states so ignoring a_mx fails parity.
                dummy_x = torch.zeros_like(x)
                with mock.patch.object(mod, "_down", wraps=mod._down) as spy_down:
                    out_amx = mod.k3_a8w4_moe(
                        dummy_x,
                        ids,
                        wt,
                        w13,
                        w13s,
                        w2,
                        w2s,
                        beta=BETA,
                        linear_beta=LBETA,
                        a_mx=a_mx,
                    )
                    self.assertTrue(spy_down.call_args.kwargs["shuffled_scale"])
                rel_amx = (
                    (out_amx.float() - ref.float()).norm() / ref.float().norm()
                ).item()
                self.assertLess(rel_amx, 2e-2, f"T={T} a_mx: rel_l2={rel_amx:.3e}")

    def test_prefill_aiter_stage1_rectangular_fallback(self):
        """K != N prefill shapes fall back cleanly to gateup_kernel without raising."""
        from unittest import mock

        from sglang.kernels.ops.moe import k3_a8w4_gfx950 as mod
        from sglang.srt.utils.common import temp_set_env

        E, TOPK, K, I, N, T = 896, 16, 3584, 384, 3584, 2048
        g, w13, w13s, w2, w2s = self._make_prefill_weights(E, K, I, N)
        x = torch.randn(T, K, device="cuda", generator=g).to(torch.bfloat16)
        wt, ids = torch.rand(T, E, device="cuda", generator=g).topk(TOPK, dim=1)
        ids = ids.to(torch.int32).contiguous()
        wt = (wt / wt.sum(1, keepdim=True)).contiguous()
        w2_rect = w2[:, :3072, :].contiguous()
        w2s_rect = w2s.view(E, N, -1)[:, :3072, :].contiguous().view(E * 3072, -1)
        with (
            temp_set_env(AITER_SITUV2_A8W4="1"),
            mock.patch.object(mod, "_down", wraps=mod._down) as spy_down,
        ):
            out_rect = mod.k3_a8w4_moe(
                x,
                ids,
                wt,
                w13,
                w13s,
                w2_rect,
                w2s_rect,
                beta=4.0,
                linear_beta=25.0,
            )
            self.assertFalse(spy_down.call_args.kwargs["shuffled_scale"])
        self.assertEqual(tuple(out_rect.shape), (T, 3072))

    def test_prefill_a_mx_with_mxmoe_stage1_and_opus_stage2(self):
        """A tuned row pairing an MXMOE stage 1 with an OPUS stage 2 must take a_mx:
        AITER rejects FP8 input for that pair unless told its scales come with it."""
        import aiter
        from aiter import fused_moe

        if not hasattr(fused_moe, "fused_moe_prepare_stage2"):
            self.skipTest("AITER build does not export fused_moe_prepare_stage2")
        tuned = os.path.join(
            os.path.dirname(aiter.__file__),
            "configs/model_configs/kimik3_a8w4_tuned_fmoe.csv",
        )
        with open(tuned, newline="") as f:
            rows = [
                row
                for row in csv.DictReader(f)
                if (row["token"], row["inter_dim"]) == (str(_PAIR_TOKENS), "384")
                and row["kernelName1"].startswith("flydsl_mxmoe_g1_a8w4_")
            ]
        if not rows:
            self.skipTest("AITER has no MXMOE stage-1 row for this shape")
        row = dict(
            rows[0],
            kernelName2="opus_moe2_layout_afp8_wfp4_fp8_t64x256x256_sbm64_rbn3584",
        )
        with tempfile.TemporaryDirectory() as tmp:
            config_file = os.path.join(tmp, "mxmoe_opus.csv")
            with open(config_file, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
            # AITER resolves its tuned table when imported, so the row needs a new process.
            child = subprocess.run(
                [sys.executable, os.path.abspath(__file__), _PAIR_CHILD_FLAG],
                env={
                    **os.environ,
                    "AITER_CONFIG_FMOE": config_file,
                    "AITER_SITUV2_A8W4": "1",
                    "AITER_FLYDSL_FORCE": "1",
                },
                capture_output=True,
                text=True,
            )
        self.assertEqual(
            child.returncode, 0, child.stdout[-2000:] + child.stderr[-2000:]
        )


_PAIR_TOKENS = 8192
_PAIR_CHILD_FLAG = "--a-mx-mxmoe-opus-child"


def _a_mx_matches_bf16_through_aiter_stage1():
    from unittest import mock

    from sglang.kernels.ops.moe import k3_a8w4_gfx950 as mod

    E, TOPK, K, I, T = 896, 16, 3584, 384, _PAIR_TOKENS
    g = torch.Generator(device="cuda").manual_seed(3)
    u8 = dict(dtype=torch.uint8, device="cuda", generator=g)
    w13 = torch.randint(0, 256, (E, 2 * I, K // 2), **u8)
    w13s = torch.randint(118, 124, (E * 2 * I, K // 32), **u8)
    w2 = torch.randint(0, 256, (E, K, I // 2), **u8)
    w2s = torch.randint(118, 124, (E * K, (I // 32 + 7) // 8 * 8), **u8)
    x = torch.randn(T, K, device="cuda", generator=g).to(torch.bfloat16)
    wt, ids = torch.rand(T, E, device="cuda", generator=g).topk(TOPK, dim=1)
    ids = ids.to(torch.int32).contiguous()
    wt = (wt / wt.sum(1, keepdim=True)).contiguous()
    args = (ids, wt, w13, w13s, w2, w2s)
    betas = dict(beta=4.0, linear_beta=25.0)
    with mock.patch.object(mod, "_down", wraps=mod._down) as spy_down:
        ref = mod.k3_a8w4_moe(x, *args, **betas)
        out = mod.k3_a8w4_moe(
            torch.zeros_like(x), *args, **betas, a_mx=mod.quant_mxfp8(x)
        )
    assert spy_down.call_args.kwargs["shuffled_scale"], "AITER stage 1 was not taken"
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


if __name__ == "__main__":
    if _PAIR_CHILD_FLAG in sys.argv:
        _a_mx_matches_bf16_through_aiter_stage1()
    else:
        unittest.main()
