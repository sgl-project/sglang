"""Correctness of the CuTe DSL gated causal conv1d (LFM3) against a PyTorch reference."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

requires_sm90_plus = unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9,
    "requires SM90 or newer",
)

DIM, K, SLOTS = 256, 7, 16
CHUNKS = (None, 16, 32, 64, 128, 256)


def _make(lens, dtype, seed, bias, k=K):
    g = torch.Generator(device="cuda").manual_seed(seed)
    proj = torch.randn(sum(lens), 3 * DIM, device="cuda", dtype=dtype, generator=g)
    weight = torch.randn(DIM, k, device="cuda", dtype=dtype, generator=g) * 0.3
    state = torch.randn(SLOTS, DIM, k - 1, device="cuda", dtype=dtype, generator=g)
    b = torch.randn(DIM, device="cuda", dtype=dtype, generator=g) if bias else None
    qsl = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], device="cuda")
    slots = torch.randperm(SLOTS, device="cuda", generator=g)[: len(lens)]
    return proj, weight, state, b, qsl.to(torch.int32), slots


def _ref_prefill(proj, state, weight, bias, qsl, slots, has_init):
    """fp32 conv over [initial window | B*x] per request; state keeps the last K-1."""
    out = torch.empty(proj.shape[0], DIM, device=proj.device, dtype=proj.dtype)
    w = weight.float()
    k = weight.shape[-1]
    starts = qsl.tolist()
    for i, slot in enumerate(slots.tolist()):
        s, e = starts[i], starts[i + 1]
        if s == e:
            continue
        seg = proj[s:e].float()
        bx = seg[:, :DIM] * seg[:, 2 * DIM :]
        init = state[slot].float().t() if has_init[i] else bx.new_zeros(k - 1, DIM)
        win = torch.cat([init, bx])  # (K-1+T, DIM)
        y = sum(win[j : j + e - s] * w[:, j] for j in range(k))
        if bias is not None:
            y = y + bias.float()
        out[s:e] = (y * seg[:, DIM : 2 * DIM]).to(out.dtype)
        state[slot] = win[-(k - 1) :].t().to(state.dtype)
    return out


def _ref_decode(proj, state, weight, bias, slots):
    seg = proj.float()
    bx = seg[:, :DIM] * seg[:, 2 * DIM :]
    win = torch.cat([state[slots].float(), bx.unsqueeze(-1)], dim=-1)  # (B, DIM, K)
    y = (win * weight.float()).sum(-1)
    if bias is not None:
        y = y + bias.float()
    state[slots] = win[..., 1:].to(state.dtype)
    return (y * seg[:, DIM : 2 * DIM]).to(proj.dtype)


@requires_sm90_plus
class TestCuteDslGatedConv(CustomTestCase):
    def _prefill(
        self, proj, state, weight, bias, qsl, slots, has_init, chunk, unroll=None
    ):
        from sglang.kernels.ops.mamba.cutedsl_gated_conv import (
            gated_causal_conv1d_prefill,
        )

        lens = (qsl[1:] - qsl[:-1]).tolist()
        kwargs = {} if chunk is None else {"chunk": chunk}
        if unroll is not None:
            kwargs["unroll"] = unroll
        return gated_causal_conv1d_prefill(
            proj,
            state,
            weight,
            bias,
            qsl,
            slots,
            has_init.to(device="cuda", dtype=torch.int32),
            max_seq_len=max(lens),
            **kwargs,
        )

    def _check(self, lens, *, has_init, chunk, dtype=torch.bfloat16, bias=False):
        proj, weight, state, b, qsl, slots = _make(
            lens, dtype, seed=len(lens), bias=bias
        )
        has_init = torch.tensor(has_init)
        state_ref = state.clone()
        out_ref = _ref_prefill(proj, state_ref, weight, b, qsl, slots, has_init)
        out = self._prefill(proj, state, weight, b, qsl, slots, has_init, chunk)
        nonempty = torch.repeat_interleave(
            torch.tensor([n > 0 for n in lens], device="cuda"),
            torch.tensor(lens, device="cuda"),
        )
        torch.testing.assert_close(
            out[nonempty], out_ref[nonempty], atol=2e-2, rtol=2e-2
        )
        # Bx = B*x is exact in fp32 for bf16/fp16 operands, so the state must match bitwise.
        self.assertTrue(torch.equal(state, state_ref))

    def test_fixed_lengths(self):
        for chunk in CHUNKS:
            with self.subTest(chunk=chunk):
                self._check([512, 512, 512], has_init=[1, 1, 1], chunk=chunk)

    def test_variable_lengths_and_short_requests(self):
        # T % chunk != 0, lengths below K-1 and K, an empty request, one long request.
        lens = [1, 3, 6, 7, 100, 0, 257, 1031]
        for chunk in CHUNKS:
            with self.subTest(chunk=chunk):
                self._check(lens, has_init=[1, 0, 1, 0, 1, 1, 0, 1], chunk=chunk)

    def test_auto_chunk_matches_unbatched_kernel_bitwise(self):
        """The batched loads and chosen chunk match the per-token loop (unroll=1) bitwise."""
        lens = [1, 6, 7, 100, 0, 257, 1031]
        has_init = torch.tensor([1, 0, 1, 1, 1, 0, 1])
        proj, weight, state0, b, qsl, slots = _make(lens, torch.bfloat16, 5, True)
        # Same chunk with unroll 1 vs 8 (separate compiled kernels), and a 256-token
        # per-token run vs the automatic chunk at the default unroll.
        for base, cand in (((16, 1), (16, 8)), ((256, 1), (None, None))):
            with self.subTest(base=base, cand=cand):
                state_base, state = state0.clone(), state0.clone()
                out_base = self._prefill(
                    proj,
                    state_base,
                    weight,
                    b,
                    qsl,
                    slots,
                    has_init,
                    base[0],
                    unroll=base[1],
                )
                out = self._prefill(
                    proj,
                    state,
                    weight,
                    b,
                    qsl,
                    slots,
                    has_init,
                    cand[0],
                    unroll=cand[1],
                )
                self.assertTrue(torch.equal(out, out_base))
                self.assertTrue(torch.equal(state, state_base))

    def test_auto_chunk_fits_grid_limit_for_long_max_seq_len(self):
        """Even a 128-token chunk needs 65536 chunks here; the auto chunk must grow."""
        lens = [64, 9]
        has_init = torch.tensor([1, 0])
        proj, weight, state0, _, qsl, slots = _make(lens, torch.bfloat16, 4, False)
        state_ref, state = state0.clone(), state0.clone()
        out_ref = self._prefill(proj, state_ref, weight, None, qsl, slots, has_init, 16)
        from sglang.kernels.ops.mamba.cutedsl_gated_conv import (
            gated_causal_conv1d_prefill,
        )

        out = gated_causal_conv1d_prefill(
            proj,
            state,
            weight,
            None,
            qsl,
            slots,
            has_init.to(device="cuda", dtype=torch.int32),
            max_seq_len=8_388_481,
        )
        self.assertTrue(torch.equal(out, out_ref))
        self.assertTrue(torch.equal(state, state_ref))

    def test_pick_chunk_thresholds(self):
        """Measured on B300 (148 SMs) at LFM3-1.7B's conv width: >= 3 CTAs per SM."""
        from sglang.kernels.ops.mamba import cutedsl_gated_conv as m

        device = torch.device("cuda", 0)
        saved = m._sm_count_cache.get(device)
        m._sm_count_cache[device] = 148
        try:
            for tokens, chunk in (
                (512, 16),
                (3520, 16),
                (3521, 32),
                (7040, 32),
                (7041, 64),
                (14080, 64),
                (14081, 128),
            ):
                with self.subTest(tokens=tokens):
                    got = m._pick_chunk(
                        total_tokens=tokens, dim=2048, block_d=512, device=device
                    )
                    self.assertEqual(got, chunk)
        finally:
            if saved is None:
                m._sm_count_cache.pop(device)
            else:
                m._sm_count_cache[device] = saved

    def test_rejects_bad_arguments_and_skips_empty_batch(self):
        from sglang.kernels.ops.mamba.cutedsl_gated_conv import (
            gated_causal_conv1d_prefill,
        )

        proj, weight, state, _, qsl, slots = _make([64], torch.bfloat16, 2, False)
        has_init = torch.ones(1, device="cuda", dtype=torch.int32)
        # chunk K-2 lets chunk 1 read the initial state chunk 0 overwrites.
        for kwargs in ({"unroll": 0}, {"chunk": 0}, {"chunk": K - 2}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                gated_causal_conv1d_prefill(
                    proj, state, weight, None, qsl, slots, has_init, **kwargs
                )
        with self.assertRaises(ValueError):  # 65536 chunks exceed CUDA's grid.y cap
            gated_causal_conv1d_prefill(
                proj,
                state,
                weight,
                None,
                qsl,
                slots,
                has_init,
                chunk=K - 1,
                max_seq_len=(K - 1) * 65536,
            )
        # The compiled descriptors take compact proj rows with a 16-byte aligned base.
        shifted = torch.empty(proj.numel() + 1, device="cuda", dtype=proj.dtype)
        shifted = shifted[1:].view_as(proj).copy_(proj)
        for bad in (shifted, proj.t().contiguous().t()):
            with self.assertRaises(ValueError):
                gated_causal_conv1d_prefill(
                    bad, state, weight, None, qsl, slots, has_init
                )
        empty = (
            proj[:0],
            state,
            weight,
            None,
            torch.zeros(3, device="cuda", dtype=torch.int32),
            slots.repeat(2)[:2],
            torch.ones(2, device="cuda", dtype=torch.int32),
        )
        with self.assertRaises(ValueError):  # checked before the empty-batch return
            gated_causal_conv1d_prefill(*empty, chunk=0)
        before = state.clone()
        out = gated_causal_conv1d_prefill(*empty)
        self.assertEqual(tuple(out.shape), (0, DIM))
        self.assertTrue(torch.equal(state, before))

    def test_wide_window_clamps_auto_chunk(self):
        """With K-1 above the smallest picked chunk, short multi-chunk requests stay exact."""
        k = 24
        lens = [100, 20, 5, 23, 24, 30]  # 20 tokens span two 16-token chunks
        proj, weight, state, _, qsl, slots = _make(lens, torch.bfloat16, 12, False, k=k)
        has_init = torch.tensor([0, 1, 1, 0, 1, 1])
        state_ref = state.clone()
        out_ref = _ref_prefill(proj, state_ref, weight, None, qsl, slots, has_init)
        out = self._prefill(proj, state, weight, None, qsl, slots, has_init, None)
        torch.testing.assert_close(out, out_ref, atol=2e-2, rtol=2e-2)
        self.assertTrue(torch.equal(state, state_ref))

    def test_strided_state_compiles_its_own_kernel(self):
        """A conv state with another layout must not reuse a kernel compiled for the first."""
        lens = [40, 7, 300]
        has_init = torch.tensor([1, 0, 1])
        proj, weight, state, _, qsl, slots = _make(lens, torch.bfloat16, 13, False)
        state_ref = state.clone()
        out_ref = _ref_prefill(proj, state_ref, weight, None, qsl, slots, has_init)
        # Same (slots, dim, K-1) shape, tap-major storage.
        strided = state.transpose(1, 2).contiguous().transpose(1, 2)
        self._prefill(proj, state.clone(), weight, None, qsl, slots, has_init, None)
        out = self._prefill(proj, strided, weight, None, qsl, slots, has_init, None)
        torch.testing.assert_close(out, out_ref, atol=2e-2, rtol=2e-2)
        self.assertTrue(torch.equal(strided, state_ref))

    def test_fresh_requests_ignore_state(self):
        for chunk in (None, 16):
            with self.subTest(chunk=chunk):
                self._check([5, 40, 300], has_init=[0, 0, 0], chunk=chunk)

    def test_bias_and_fp16(self):
        for dtype in (torch.bfloat16, torch.float16):
            for bias in (False, True):
                with self.subTest(dtype=dtype, bias=bias):
                    self._check(
                        [9, 130, 600],
                        has_init=[1, 0, 1],
                        chunk=None,
                        dtype=dtype,
                        bias=bias,
                    )

    def test_chunked_continuation(self):
        """A prefix and its continuation in two calls equal the reference run the same way."""
        lens_a, lens_b = [200, 3, 640], [77, 5, 1]
        for chunk in CHUNKS:
            with self.subTest(chunk=chunk):
                proj_a, weight, state, _, qsl_a, slots = _make(
                    lens_a, torch.bfloat16, 7, False
                )
                proj_b, _, _, _, qsl_b, _ = _make(lens_b, torch.bfloat16, 8, False)
                fresh = torch.zeros(len(lens_a), dtype=torch.int32)
                state[slots] = 0  # MambaPool zeroes a slot at allocation
                state_ref = state.clone()
                ref_a = _ref_prefill(
                    proj_a, state_ref, weight, None, qsl_a, slots, fresh
                )
                out_a = self._prefill(
                    proj_a, state, weight, None, qsl_a, slots, fresh, chunk
                )
                carried = torch.ones(len(lens_b), dtype=torch.int32)
                ref_b = _ref_prefill(
                    proj_b, state_ref, weight, None, qsl_b, slots, carried
                )
                out_b = self._prefill(
                    proj_b, state, weight, None, qsl_b, slots, carried, chunk
                )
                torch.testing.assert_close(out_a, ref_a, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(out_b, ref_b, atol=2e-2, rtol=2e-2)
                self.assertTrue(torch.equal(state, state_ref))

    def test_one_call_equals_split_calls_without_rounding(self):
        """Splitting a request changes only the carried window's dtype rounding."""
        proj, weight, state, _, _, slots = _make([300], torch.float32, 3, False)
        slot = slots[:1]
        state32 = state.float()
        state32[slot] = 0
        full = state32.clone()
        one = self._prefill(
            proj,
            full,
            weight,
            None,
            torch.tensor([0, 300], device="cuda", dtype=torch.int32),
            slot,
            torch.ones(1),
            None,
        )
        split = state32.clone()
        first = self._prefill(
            proj[:123],
            split,
            weight,
            None,
            torch.tensor([0, 123], device="cuda", dtype=torch.int32),
            slot,
            torch.ones(1),
            None,
        )
        second = self._prefill(
            proj[123:],
            split,
            weight,
            None,
            torch.tensor([0, 177], device="cuda", dtype=torch.int32),
            slot,
            torch.ones(1),
            None,
        )
        torch.testing.assert_close(
            torch.cat([first, second]), one, atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(split, full, atol=0, rtol=0)

    def test_decode_after_prefill(self):
        from sglang.kernels.ops.mamba.cutedsl_gated_conv import (
            gated_causal_conv1d_decode,
        )

        proj, weight, state, b, qsl, slots = _make([20, 2, 9], torch.bfloat16, 11, True)
        has_init = torch.tensor([1, 0, 1])
        state_ref = state.clone()
        _ref_prefill(proj, state_ref, weight, b, qsl, slots, has_init)
        self._prefill(proj, state, weight, b, qsl, slots, has_init, None)
        for step in range(3):
            g = torch.Generator(device="cuda").manual_seed(100 + step)
            tok = torch.randn(
                3, 3 * DIM, device="cuda", dtype=torch.bfloat16, generator=g
            )
            ref = _ref_decode(tok, state_ref, weight, b, slots)
            out = gated_causal_conv1d_decode(tok, state, weight, b, slots)
            torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
            self.assertTrue(torch.equal(state, state_ref))
        with self.assertRaises(ValueError):  # same compact, aligned proj contract
            gated_causal_conv1d_decode(
                tok.t().contiguous().t(), state, weight, b, slots
            )


if __name__ == "__main__":
    unittest.main()
