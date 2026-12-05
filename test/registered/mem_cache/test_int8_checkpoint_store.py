"""Tests for Int8CheckpointStore (int8-compressed cached linear-attn states).

CPU tests cover the codec error bound, store/load round-trip, and the active-pool
copy-on-write helpers. The CUDA test reproduces the validated decode-output error
(int8 checkpoint loaded once then decoded continues bf16) ~ 0.5%, far below the
bf16-baseline-relative threshold that GSM8K showed is quality-safe.

    python -m pytest test/registered/mem_cache/test_int8_checkpoint_store.py -v
"""

import unittest

import torch

from sglang.srt.mem_cache.mamba_checkpoint_pool import (
    Int8CheckpointStore,
    MambaCheckpointPool,
)
from sglang.test.ci.ci_register import register_cpu_ci

# These are CPU codec / store / pool unit tests (the single CUDA decode-error
# case self-skips when no GPU is present), so they run on the cheapest CI tier.
# The int8 GPU decode path is covered end-to-end by
# test_int8_mamba_checkpoint_e2e (now in the extra stage).
register_cpu_ci(est_time=6, suite="base-a-test-cpu")

H, V, K = 32, 128, 128
L = 4


def _rand_state(n, device="cpu"):
    # KDA-like state magnitudes (see fp8_checkpoint_probe: |S| mean ~6e-2)
    return torch.randn(L, n, H, V, K, device=device) * 6e-2


class TestInt8CheckpointCodec(unittest.TestCase):
    def test_quantize_dequantize_error_bound(self):
        s = _rand_state(8)
        q, scale = Int8CheckpointStore.quantize(s)
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(scale.shape, (L, 8, H, 1, K))  # per (layer,slot,head,k-chan)
        deq = Int8CheckpointStore.dequantize(q, scale, torch.float32)
        rel = (deq - s).norm() / s.norm()
        # uniform int8 per-channel on a ~uniform state: well under 1%
        self.assertLess(rel.item(), 1e-2, f"int8 codec rel err too high: {rel}")

    def test_store_load_roundtrip(self):
        store = Int8CheckpointStore(
            num_layers=L,
            num_slots=16,
            num_heads=H,
            head_v_dim=V,
            head_k_dim=K,
            device="cpu",
        )
        s = _rand_state(4)
        slots = torch.tensor([1, 3, 5, 7])
        store.store(slots, s)
        out = store.load(slots, torch.float32)
        # load == dequant of stored
        q, scale = Int8CheckpointStore.quantize(s, scale_dtype=store.scale.dtype)
        ref = Int8CheckpointStore.dequantize(q, scale, torch.float32)
        self.assertLess((out - ref).abs().max().item(), 1e-3)

    def test_cow_helpers(self):
        store = Int8CheckpointStore(
            num_layers=L,
            num_slots=16,
            num_heads=H,
            head_v_dim=V,
            head_k_dim=K,
            device="cpu",
        )
        active = torch.zeros(L, 10, H, V, K)  # bf16/fp32 active pool
        active[:, 2] = _rand_state(1).squeeze(1)
        # store active slot 2 -> ckpt slot 4
        store.store_from_pool(active, torch.tensor([2]), torch.tensor([4]))
        # load ckpt slot 4 -> active slot 6 (cache-hit COW)
        store.copy_to_pool(active, torch.tensor([4]), torch.tensor([6]))
        rel = (active[:, 6] - active[:, 2]).norm() / active[:, 2].norm()
        self.assertLess(rel.item(), 1e-2)

    def test_float16_small_and_zero_states_no_scale_underflow(self):
        """float16 scales must not underflow to zero on small or all-zero states."""
        zeros = torch.zeros(L, 2, H, V, K, dtype=torch.float16)
        q_zero, s_zero = Int8CheckpointStore.quantize(zeros)
        self.assertTrue((s_zero > 0).all())
        self.assertTrue((q_zero == 0).all())
        deq_zero = Int8CheckpointStore.dequantize(q_zero, s_zero, torch.float16)
        self.assertTrue(torch.equal(deq_zero, zeros))

        # Values around 2e-6 previously underflowed (amax / 127) to 0.0 in float16,
        # producing inf before clamp and zeroing the entire channel on dequantize.
        small = torch.full((L, 2, H, V, K), 2e-6, dtype=torch.float16)
        q_small, s_small = Int8CheckpointStore.quantize(small)
        self.assertTrue((s_small > 0).all())
        deq_small = Int8CheckpointStore.dequantize(q_small, s_small, torch.float16)
        rel = (deq_small.float() - small.float()).norm() / small.float().norm()
        self.assertLess(rel.item(), 5e-2)

        # Storing fp32 into an fp16-scaled store must also avoid scale underflow.
        store = Int8CheckpointStore(
            num_layers=L,
            num_slots=4,
            num_heads=H,
            head_v_dim=V,
            head_k_dim=K,
            device="cpu",
            scale_dtype=torch.float16,
        )
        slots = torch.tensor([1, 2])
        store.store(slots, small.float())
        self.assertTrue((store.scale[:, slots] > 0).all())
        loaded = store.load(slots, torch.float16)
        rel_store = (loaded.float() - small.float()).norm() / small.float().norm()
        self.assertLess(rel_store.item(), 5e-2)

        # Finite float16 max (65504) and large fp32 -> fp16 scales must stay finite
        # without overflowing scale to inf (0 * inf = NaN) or dequantize to inf.
        max_fp16 = torch.full(
            (L, 2, H, V, K), torch.finfo(torch.float16).max, dtype=torch.float16
        )
        q_max, s_max = Int8CheckpointStore.quantize(max_fp16)
        deq_max = Int8CheckpointStore.dequantize(q_max, s_max, torch.float16)
        self.assertTrue(torch.isfinite(deq_max).all())

        huge_fp32 = torch.full((L, 2, H, V, K), 1e7, dtype=torch.float32)
        q_huge, s_huge = Int8CheckpointStore.quantize(
            huge_fp32, scale_dtype=torch.float16
        )
        self.assertTrue(torch.isfinite(s_huge).all())
        deq_huge = Int8CheckpointStore.dequantize(q_huge, s_huge, torch.float32)
        self.assertTrue(torch.isfinite(deq_huge).all())

    def test_estimate_matches_actual_mem(self):
        # the pre-allocation estimate (used to fit-check HBM before building the
        # pool) must equal the real allocated footprint, for any temporal dtype
        for tdt in (torch.bfloat16, torch.float32):
            kw = dict(
                num_layers=L,
                num_slots=64,
                num_heads=H,
                head_v_dim=V,
                head_k_dim=K,
                conv_shapes=[(4, K)],
                conv_dtype=torch.bfloat16,
                temporal_dtype=tdt,
            )
            est = MambaCheckpointPool.estimate_mem_usage_bytes(**kw)
            pool = MambaCheckpointPool(**kw, device="cpu")
            self.assertEqual(est["qdata"] + est["scale"] + est["conv"], est["total"])
            self.assertEqual(est["total"], pool.mem_usage_bytes())


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA + fla kernels")
class TestInt8CheckpointDecodeError(unittest.TestCase):
    def test_decode_error_within_bound(self):
        try:
            from sglang.kernels.ops.attention.fla.kda import fused_recurrent_kda
        except (ImportError, ModuleNotFoundError) as e:
            self.skipTest(f"fla kernels unavailable: {e}")

        dev = "cuda"
        torch.manual_seed(0)

        def synth(T, s):
            torch.manual_seed(s)
            q = torch.randn(1, T, H, K, device=dev, dtype=torch.bfloat16) * 0.5
            k = torch.randn(1, T, H, K, device=dev, dtype=torch.bfloat16) * 0.5
            v = (torch.randn(1, T, H, V, device=dev) * 0.5).bfloat16()
            beta = torch.rand(1, T, H, device=dev, dtype=torch.bfloat16)
            g = -torch.rand(1, T, H, K, device=dev, dtype=torch.float32) * 0.1 - 0.005
            return q, k, v, g, beta

        def decode(state, inp):
            st = state.clone()
            o, _ = fused_recurrent_kda(
                q=inp[0],
                k=inp[1],
                v=inp[2],
                g=inp[3],
                beta=inp[4],
                scale=K**-0.5,
                initial_state=st,
                inplace_final_state=True,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=None,
            )
            return o.float()

        S = torch.zeros(1, H, V, K, device=dev, dtype=torch.float32)
        pre = synth(512, 0)
        fused_recurrent_kda(
            q=pre[0],
            k=pre[1],
            v=pre[2],
            g=pre[3],
            beta=pre[4],
            scale=K**-0.5,
            initial_state=S,
            inplace_final_state=True,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=None,
        )
        dec = synth(128, 1)
        o_ref = decode(S, dec)
        q, scale = Int8CheckpointStore.quantize(S)  # [1,H,V,K]
        S_int8 = Int8CheckpointStore.dequantize(q, scale, torch.float32)
        o_int8 = decode(S_int8, dec)
        rel = (o_int8 - o_ref).norm() / o_ref.norm()
        self.assertLess(rel.item(), 1.5e-2, f"int8 decode err {rel} too high")


if __name__ == "__main__":
    unittest.main()
