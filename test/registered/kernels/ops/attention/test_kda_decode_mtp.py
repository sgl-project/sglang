import unittest
from unittest import mock

import torch

from sglang.kernels.ops.attention import kda_decode_mtp
from sglang.kernels.ops.attention.kda_decode_mtp import fused_kda_decode_mtp_dspark
from sglang.srt.utils import get_device_sm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=50, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


def _make_inputs(num_requests, num_spec, key_dim=128, num_heads=2):
    num_tokens = num_requests * (1 + num_spec)
    num_slots, conv_width = num_requests + 2, 4
    torch.manual_seed(5)
    x_q = torch.randn(
        1,
        num_tokens,
        num_heads,
        key_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    x_k = torch.randn_like(x_q)
    x_v = torch.randn_like(x_q)
    gate = torch.randn_like(x_q)
    beta = torch.randn(
        1,
        num_tokens,
        num_heads,
        device="cuda",
        dtype=torch.bfloat16,
    )
    conv_weight = [
        torch.randn(
            num_heads * key_dim,
            conv_width,
            device="cuda",
        )
        * 0.1
        for _ in range(3)
    ]
    conv_state = [
        torch.randn(
            num_slots,
            num_heads * key_dim,
            conv_width - 1,
            device="cuda",
            dtype=torch.bfloat16,
        )
        for _ in range(3)
    ]
    slots = torch.arange(1, num_requests + 1, device="cuda", dtype=torch.int32)
    scratch = torch.arange(num_requests, device="cuda", dtype=torch.int32)
    state = torch.randn(
        num_slots,
        num_heads,
        key_dim,
        key_dim,
        device="cuda",
    )
    intermediate_conv = torch.zeros(
        num_requests,
        1 + num_spec,
        num_heads * key_dim,
        conv_width - 1,
        device="cuda",
        dtype=torch.bfloat16,
    )
    return dict(
        x_q=x_q,
        x_k=x_k,
        x_v=x_v,
        w_q=conv_weight[0],
        w_k=conv_weight[1],
        w_v=conv_weight[2],
        cs_q=conv_state[0],
        cs_k=conv_state[1],
        cs_v=conv_state[2],
        g=gate,
        beta=beta,
        A_log=torch.randn(num_heads, device="cuda"),
        dt_bias=torch.randn(num_heads * key_dim, device="cuda"),
        recurrent_state=state,
        intermediate_state_indices=scratch,
        intermediate_conv_q=intermediate_conv.clone(),
        intermediate_conv_k=intermediate_conv.clone(),
        intermediate_conv_v=intermediate_conv.clone(),
        ssm_state_indices=slots,
        cu_seqlens=torch.arange(
            0,
            num_tokens + 1,
            1 + num_spec,
            device="cuda",
            dtype=torch.int32,
        ),
        lower_bound=-5.0,
    )


def _stride2_view(tensor):
    backing = torch.zeros(
        *tensor.shape[:-1], 2 * tensor.shape[-1], device="cuda", dtype=tensor.dtype
    )
    backing[..., ::2] = tensor
    return backing[..., ::2]


class TestKdaDecodeMtp(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available")
        if get_device_sm() < 90:
            raise unittest.SkipTest("Kimi K3 compute kernels require SM90a+")

    def _run(self, num_requests, num_spec, *, onorm, block_threads=None, strided=False):
        kwargs = _make_inputs(num_requests, num_spec)
        _, num_tokens, num_heads, key_dim = kwargs["x_v"].shape
        intermediate = torch.zeros(
            num_requests,
            1 + num_spec,
            num_heads,
            key_dim,
            key_dim,
            device="cuda",
        )
        gate = torch.randn(
            1, num_tokens, num_heads, key_dim, device="cuda", dtype=torch.bfloat16
        )
        weight = torch.rand(key_dim, device="cuda") + 0.5
        if strided:
            # Same values through views whose last mode has stride 2.
            kwargs["beta"] = _stride2_view(kwargs["beta"])
            gate = _stride2_view(gate)
        if onorm:
            kwargs.update(onorm_gate=gate, onorm_weight=weight, onorm_eps=1e-6)
        with mock.patch.object(
            kda_decode_mtp,
            "_block_threads",
            (lambda **_: block_threads)
            if block_threads
            else kda_decode_mtp._block_threads,
        ):
            output = fused_kda_decode_mtp_dspark(
                intermediate_ssm=intermediate, **kwargs
            )
        return output, intermediate, gate, weight

    def test_output_norm(self):
        for num_spec in (0, 2):
            with self.subTest(num_spec=num_spec):
                raw, raw_states, gate, weight = self._run(4, num_spec, onorm=False)
                fused, fused_states, _, _ = self._run(4, num_spec, onorm=True)
                raw = raw.float()
                expected = (
                    raw
                    * torch.rsqrt(raw.pow(2).mean(-1, keepdim=True) + 1e-6)
                    * weight
                    * torch.sigmoid(gate.float())
                )
                torch.testing.assert_close(
                    fused.float(), expected, atol=3e-2, rtol=3e-2
                )
                torch.testing.assert_close(fused_states, raw_states, atol=0, rtol=0)

    def test_strided_inputs_match_contiguous(self):
        for block_threads in (
            kda_decode_mtp.BLOCK_THREADS_NARROW,
            kda_decode_mtp.BLOCK_THREADS_WIDE,
        ):
            with self.subTest(block_threads=block_threads):
                dense = self._run(4, 5, onorm=True, block_threads=block_threads)
                strided = self._run(
                    4, 5, onorm=True, block_threads=block_threads, strided=True
                )
                torch.testing.assert_close(strided[0], dense[0], atol=0, rtol=0)
                torch.testing.assert_close(strided[1], dense[1], atol=0, rtol=0)

    def test_request_scratch_rows_past_int32_elements(self):
        """Scratch whose rows are a whole request entry apart, the last past
        2**31 elements, is written at request units that are not batch
        positions exactly as compact scratch."""
        if torch.cuda.mem_get_info()[0] < 14 * 2**30:
            self.skipTest("needs 14 GiB of free device memory")
        num_requests, num_spec, rows = 3, 5, 4
        steps = 1 + num_spec

        def run(intermediate):
            kwargs = _make_inputs(num_requests, num_spec)
            kwargs["intermediate_state_indices"] = torch.tensor(
                [1, 3, 0], device="cuda", dtype=torch.int32
            )
            conv = kwargs["intermediate_conv_q"]
            for name in (
                "intermediate_conv_q",
                "intermediate_conv_k",
                "intermediate_conv_v",
            ):
                kwargs[name] = conv.new_zeros(rows, *conv.shape[1:])
            return fused_kda_decode_mtp_dspark(intermediate_ssm=intermediate, **kwargs)

        _, _, heads, key_dim = _make_inputs(1, num_spec)["x_v"].shape
        state_elems = heads * key_dim * key_dim
        entry = ((2**31 // (rows - 1)) // state_elems + 1) * state_elems
        compact = torch.zeros(rows, steps, heads, key_dim, key_dim, device="cuda")
        expected = run(compact)
        raw = torch.zeros(rows * entry, device="cuda")
        strided = raw.as_strided(
            compact.shape, (entry, state_elems, key_dim * key_dim, key_dim, 1)
        )
        self.assertGreater(3 * strided.stride(0), 2**31)
        out = run(strided)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        for unit in (0, 1, 3):
            torch.testing.assert_close(strided[unit], compact[unit], atol=0, rtol=0)

    def test_streaming_state_matches_resident(self):
        for onorm in (False, True):
            with self.subTest(onorm=onorm):
                resident = self._run(
                    4, 0, onorm=onorm, block_threads=kda_decode_mtp.BLOCK_THREADS_WIDE
                )
                streaming = self._run(
                    4, 0, onorm=onorm, block_threads=kda_decode_mtp.BLOCK_THREADS_NARROW
                )
                torch.testing.assert_close(
                    streaming[0], resident[0], atol=2e-2, rtol=2e-2
                )
                torch.testing.assert_close(
                    streaming[1], resident[1], atol=1e-4, rtol=1e-4
                )


_K = 128
_W = 4  # conv kernel width
_RING_LEN = 16


def _make_bf16_state_inputs(num_requests, num_spec, num_heads, seed):
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)

    def randn(*shape, dtype=torch.float32, scale=1.0):
        return (
            torch.randn(*shape, device="cuda", generator=gen, dtype=torch.float32)
            * scale
        ).to(dtype)

    T = num_requests * (1 + num_spec)
    num_slots = num_requests + 3
    dim = num_heads * _K
    # Non-trivial slot ids (slot 0 left unused, as in the pool).
    slots = (
        torch.randperm(num_slots - 1, device="cuda", generator=gen)[:num_requests].to(
            torch.int32
        )
        + 1
    )
    return dict(
        x_q=randn(1, T, num_heads, _K, dtype=torch.bfloat16),
        x_k=randn(1, T, num_heads, _K, dtype=torch.bfloat16),
        x_v=randn(1, T, num_heads, _K, dtype=torch.bfloat16),
        w_q=randn(dim, _W, scale=0.1),
        w_k=randn(dim, _W, scale=0.1),
        w_v=randn(dim, _W, scale=0.1),
        cs_q=randn(num_slots, dim, _W - 1, dtype=torch.bfloat16),
        cs_k=randn(num_slots, dim, _W - 1, dtype=torch.bfloat16),
        cs_v=randn(num_slots, dim, _W - 1, dtype=torch.bfloat16),
        g=randn(1, T, num_heads, _K, dtype=torch.bfloat16),
        beta=randn(1, T, num_heads, dtype=torch.bfloat16),
        A_log=randn(num_heads),
        dt_bias=randn(dim),
        intermediate_state_indices=torch.arange(
            num_requests, device="cuda", dtype=torch.int32
        ),
        ssm_state_indices=slots,
        cu_seqlens=torch.arange(
            0, T + 1, 1 + num_spec, device="cuda", dtype=torch.int32
        ),
        lower_bound=-5.0,
        # Recurrent state with a realistic magnitude, rounded to bf16 so the
        # fp32 and bf16 arms start from the same values.
        h0=randn(num_slots, num_heads, _K, _K, scale=0.05).bfloat16().float(),
        onorm_gate=randn(1, T, num_heads, _K, dtype=torch.bfloat16),
        onorm_weight=torch.rand(_K, device="cuda", generator=gen) + 0.5,
    )


def _run_state_dtype(inp, state_dtype, *, ring, onorm, block_threads=None):
    """One verify call; returns (output, recurrent_state, side buffers)."""
    num_requests = inp["intermediate_state_indices"].numel()
    T = inp["x_v"].shape[1]
    t_req = T // num_requests
    num_heads = inp["x_v"].shape[2]
    num_slots = inp["h0"].shape[0]
    state = inp["h0"].to(state_dtype).clone()
    kwargs = {
        k: (v.clone() if torch.is_tensor(v) else v)
        for k, v in inp.items()
        if k not in ("h0", "onorm_gate", "onorm_weight")
    }
    for name in ("q", "k", "v"):
        kwargs[f"intermediate_conv_{name}"] = torch.zeros(
            num_requests,
            t_req,
            num_heads * _K,
            _W - 1,
            device="cuda",
            dtype=torch.bfloat16,
        )
    if onorm:
        kwargs.update(
            onorm_gate=inp["onorm_gate"],
            onorm_weight=inp["onorm_weight"],
            onorm_eps=1e-6,
        )
    side = {}
    if ring:
        side = dict(
            replayssm_rawv=torch.zeros(
                num_slots, num_heads, _RING_LEN, _K, device="cuda", dtype=torch.bfloat16
            ),
            replayssm_rawk=torch.zeros(
                num_slots, num_heads, _RING_LEN, _K, device="cuda", dtype=torch.bfloat16
            ),
            replayssm_g=torch.zeros(num_slots, num_heads, _RING_LEN, _K, device="cuda"),
            replayssm_beta=torch.zeros(num_slots, num_heads, _RING_LEN, device="cuda"),
        )
        kwargs.update(side)
        kwargs["intermediate_ssm"] = None
    else:
        side["intermediate_ssm"] = torch.zeros(
            num_requests, t_req, num_heads, _K, _K, device="cuda", dtype=state_dtype
        )
        kwargs["intermediate_ssm"] = side["intermediate_ssm"]
    with mock.patch.object(
        kda_decode_mtp,
        "_block_threads",
        (lambda **_: block_threads) if block_threads else kda_decode_mtp._block_threads,
    ):
        out = fused_kda_decode_mtp_dspark(recurrent_state=state, **kwargs)
    torch.cuda.synchronize()
    side["intermediate_conv"] = [kwargs[f"intermediate_conv_{n}"] for n in "qkv"]
    return out, state, side


class TestKdaDecodeMtpBf16State(CustomTestCase):
    """bf16 recurrent state (--mamba-ssm-dtype bfloat16).

    The kernel stages a bf16 state in smem, widens it to fp32 on load, runs the
    recurrence in fp32 and narrows only the intermediate_ssm store. So on a
    bf16-representable state it must reproduce the fp32 kernel bit for bit:
    outputs, fused output norm, conv windows and ReplaySSM rings equal, and
    snapshots equal to the fp32 snapshots rounded to bf16.
    """

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available")
        if get_device_sm() < 100:
            raise unittest.SkipTest("Kimi K3 compute kernels require SM100a+")

    def _assert_bf16_matches_fp32(self, ref, got, *, ring):
        out32, state32, side32 = ref
        out16, state16, side16 = got
        # Same fp32 math on the same (bf16-representable) state values.
        torch.testing.assert_close(out16, out32, rtol=0, atol=0)
        # Verify never writes the persistent state.
        torch.testing.assert_close(state16.float(), state32, rtol=0, atol=0)
        for c16, c32 in zip(side16["intermediate_conv"], side32["intermediate_conv"]):
            torch.testing.assert_close(c16, c32, rtol=0, atol=0)
        if ring:
            for name in (
                "replayssm_rawv",
                "replayssm_rawk",
                "replayssm_g",
                "replayssm_beta",
            ):
                torch.testing.assert_close(side16[name], side32[name], rtol=0, atol=0)
        else:
            snap16 = side16["intermediate_ssm"]
            self.assertEqual(snap16.dtype, torch.bfloat16)
            # Only the snapshot store narrows (round-to-nearest-even).
            torch.testing.assert_close(
                snap16, side32["intermediate_ssm"].to(torch.bfloat16), rtol=0, atol=0
            )

    def test_bf16_state_matches_fp32_kernel(self):
        cases = [
            # (num_requests, num_spec, num_heads)
            (4, 4, 2),
            (32, 4, 12),  # Kimi-K3.1 at TP8: 12 KDA heads per rank, 5 tokens
            (16, 6, 12),  # 7 tokens
            (3, 7, 2),  # 8 tokens, the gate's upper bound
        ]
        for n, num_spec, h in cases:
            for ring in (False, True):
                for onorm in (False, True):
                    with self.subTest(
                        n=n, num_spec=num_spec, h=h, ring=ring, onorm=onorm
                    ):
                        inp = _make_bf16_state_inputs(
                            n, num_spec, h, seed=n * 100 + num_spec
                        )
                        ref = _run_state_dtype(
                            inp, torch.float32, ring=ring, onorm=onorm
                        )
                        got = _run_state_dtype(
                            inp, torch.bfloat16, ring=ring, onorm=onorm
                        )
                        self._assert_bf16_matches_fp32(ref, got, ring=ring)

    def test_bf16_state_streaming_path(self):
        # Single-token step with the narrow block streams state tiles one at a time.
        inp = _make_bf16_state_inputs(4, 0, 2, seed=7)
        for onorm in (False, True):
            with self.subTest(onorm=onorm):
                ref = _run_state_dtype(
                    inp,
                    torch.float32,
                    ring=False,
                    onorm=onorm,
                    block_threads=kda_decode_mtp.BLOCK_THREADS_NARROW,
                )
                got = _run_state_dtype(
                    inp,
                    torch.bfloat16,
                    ring=False,
                    onorm=onorm,
                    block_threads=kda_decode_mtp.BLOCK_THREADS_NARROW,
                )
                self._assert_bf16_matches_fp32(ref, got, ring=False)

    def _make_wy_inputs(
        self,
        *,
        num_requests: int,
        num_spec: int,
        num_heads: int,
        state_dtype: torch.dtype,
        onorm: bool,
        separate_ring: bool = False,
        lower_bound: float = -5.0,
    ):
        base = _make_inputs(num_requests, num_spec, num_heads=num_heads)
        base["lower_bound"] = lower_bound
        base["recurrent_state"] = base["recurrent_state"].to(state_dtype)
        base["ssm_state_indices"][-1] = -1  # CUDA-graph padding row
        num_slots = base["recurrent_state"].shape[0]
        ring_slots = num_slots + 2 if separate_ring else num_slots
        ring_len = 1 + num_spec
        rings = dict(
            replayssm_rawv=torch.zeros(
                ring_slots,
                num_heads,
                ring_len,
                128,
                device="cuda",
                dtype=torch.bfloat16,
            ),
            replayssm_rawk=torch.zeros(
                ring_slots,
                num_heads,
                ring_len,
                128,
                device="cuda",
                dtype=torch.bfloat16,
            ),
            replayssm_g=torch.zeros(
                ring_slots,
                num_heads,
                ring_len,
                128,
                device="cuda",
                dtype=torch.float32,
            ),
            replayssm_beta=torch.zeros(
                ring_slots,
                num_heads,
                ring_len,
                device="cuda",
                dtype=torch.float32,
            ),
        )
        if separate_ring:
            base["replayssm_ring_indices"] = torch.arange(
                1, 1 + num_requests, device="cuda", dtype=torch.int32
            )
        if onorm:
            base["onorm_gate"] = torch.randn_like(base["x_v"])
            base["onorm_weight"] = torch.randn(128, device="cuda")
            base["onorm_eps"] = 1e-6
        return base, rings

    def test_wy_verify_matches_cuda_core(self):
        from sglang.kernels.arch import current_arch

        if not current_arch().is_sm(10, 7):
            self.skipTest("tcgen05 WY verify path is SM107")

        from sglang.kernels.ops.attention.kda_decode_mtp_wy import (
            _fused_kda_decode_mtp_wy,
        )

        cases = [
            (7, torch.float32, False, False),
            (7, torch.float32, True, False),
            (7, torch.bfloat16, False, False),
            (7, torch.bfloat16, True, True),
            (1, torch.float32, False, False),
            (2, torch.bfloat16, True, True),
            (15, torch.float32, False, False),
            (15, torch.bfloat16, True, False),
        ]
        for num_spec, state_dtype, onorm, separate_ring in cases:
            with self.subTest(
                num_spec=num_spec,
                state_dtype=state_dtype,
                onorm=onorm,
                separate_ring=separate_ring,
            ):
                num_requests, num_heads = 4, 4
                base, rings = self._make_wy_inputs(
                    num_requests=num_requests,
                    num_spec=num_spec,
                    num_heads=num_heads,
                    state_dtype=state_dtype,
                    onorm=onorm,
                    separate_ring=separate_ring,
                )
                ref_in = {**base, **{k: v.clone() for k, v in rings.items()}}
                wy_in = {
                    **{
                        k: (v.clone() if isinstance(v, torch.Tensor) else v)
                        for k, v in base.items()
                    },
                    **{k: v.clone() for k, v in rings.items()},
                }
                o_ref = fused_kda_decode_mtp_dspark(intermediate_ssm=None, **ref_in)
                o_wy = _fused_kda_decode_mtp_wy(**wy_in)

                diff = o_wy.float() - o_ref.float()
                ref_rms = max(o_ref.float().pow(2).mean().sqrt().item(), 1e-6)
                rel_rms = diff.pow(2).mean().sqrt().item() / ref_rms
                self.assertLess(rel_rms, 5e-3)
                self.assertLess(diff.abs().max().item(), 0.05 * max(ref_rms, 1.0))
                # Padding row must be zeroed.
                pad_start = (num_requests - 1) * (1 + num_spec)
                self.assertTrue(torch.all(o_wy[:, pad_start:] == 0))
                # Conv windows and gate/beta rings match bit-for-bit; bf16
                # rawk/rawv rings allow at most 1 bf16 ULP (2^-7 rel) from
                # compiler FMA contraction order between the two kernels.
                for key in (
                    "replayssm_g",
                    "replayssm_beta",
                    "intermediate_conv_q",
                    "intermediate_conv_k",
                    "intermediate_conv_v",
                ):
                    torch.testing.assert_close(wy_in[key], ref_in[key], rtol=0, atol=0)
                for key in ("replayssm_rawv", "replayssm_rawk"):
                    torch.testing.assert_close(
                        wy_in[key], ref_in[key], rtol=8e-3, atol=1e-3
                    )

    def test_wy_dispatch_and_multi_cta(self):
        from sglang.kernels.arch import current_arch

        if not current_arch().is_sm(10, 7):
            self.skipTest("tcgen05 WY verify path is SM107")

        import sglang.kernels.ops.attention.kda_decode_mtp_wy as kda_wy

        base, rings = self._make_wy_inputs(
            num_requests=4,
            num_spec=7,
            num_heads=4,
            state_dtype=torch.bfloat16,
            onorm=True,
        )
        real_arch = current_arch()
        fake_arch = mock.MagicMock(num_sms=8, cuda=real_arch.cuda)
        fake_arch.is_sm.side_effect = real_arch.is_sm

        with (
            mock.patch.object(kda_decode_mtp, "current_arch", return_value=fake_arch),
            mock.patch.object(
                kda_wy,
                "_fused_kda_decode_mtp_wy",
                wraps=kda_wy._fused_kda_decode_mtp_wy,
            ) as spy_wy,
        ):
            # H*N = 16 > fake num_sms=8 -> dispatches to WY.
            fused_kda_decode_mtp_dspark(
                intermediate_ssm=None,
                **base,
                **{k: v.clone() for k, v in rings.items()},
            )
            self.assertEqual(spy_wy.call_count, 1)

            # Extreme lower_bound that could hit the exp subnormal/clamp guard falls back.
            extreme_base = {**base, "lower_bound": -20.0}
            fused_kda_decode_mtp_dspark(
                intermediate_ssm=None,
                **extreme_base,
                **{k: v.clone() for k, v in rings.items()},
            )
            self.assertEqual(spy_wy.call_count, 1)

        # Real multi-wave launch (H*N > 2*num_sms -> 2 CTAs/SM sharing TMEM
        # via relinquish_tmem_alloc_permit and PDL overlap) with unmocked arch.
        big_base, big_rings = self._make_wy_inputs(
            num_requests=64,
            num_spec=7,
            num_heads=8,
            state_dtype=torch.bfloat16,
            onorm=True,
        )
        wy_rings = {k: v.clone() for k, v in big_rings.items()}
        fb_rings = {k: v.clone() for k, v in big_rings.items()}
        o_big_wy = fused_kda_decode_mtp_dspark(
            intermediate_ssm=None, **big_base, **wy_rings
        )
        non_sm107 = mock.MagicMock(num_sms=real_arch.num_sms, cuda=real_arch.cuda)
        non_sm107.is_sm.return_value = False
        with mock.patch.object(kda_decode_mtp, "current_arch", return_value=non_sm107):
            o_big_fb = fused_kda_decode_mtp_dspark(
                intermediate_ssm=None, **big_base, **fb_rings
            )
        diff = o_big_wy.float() - o_big_fb.float()
        ref_rms = max(o_big_fb.float().pow(2).mean().sqrt().item(), 1e-6)
        self.assertLess(diff.pow(2).mean().sqrt().item() / ref_rms, 5e-3)
        self.assertLess(diff.abs().max().item(), 0.05 * max(ref_rms, 1.0))
        for key in ("replayssm_g", "replayssm_beta"):
            torch.testing.assert_close(wy_rings[key], fb_rings[key], rtol=0, atol=0)
        for key in ("replayssm_rawv", "replayssm_rawk"):
            torch.testing.assert_close(
                wy_rings[key], fb_rings[key], rtol=8e-3, atol=1e-3
            )


if __name__ == "__main__":
    unittest.main()
