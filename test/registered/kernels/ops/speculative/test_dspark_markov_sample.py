from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")

import unittest
from unittest import mock

import torch

from sglang.kernels.ops.speculative.dspark.draft_params import (
    resolve_draft_params_by_slot_triton,
)
from sglang.kernels.ops.speculative.dspark.markov_sample import MarkovSampleStep
from sglang.kernels.ops.speculative.dspark.sharded_accept_hip import (
    accept_sampling_sharded,
)
from sglang.test.test_utils import CustomTestCase

DEVICE = torch.device("cuda")
_SEED_ZERO_DRAFT_KEY = 0x2D2A9C317E44B1F3


def _offset(value: int) -> torch.Tensor:
    return torch.tensor([value], dtype=torch.int64, device=DEVICE)


def _call(impl, *, base, bias, temps, step_dtype, offset=7, step=2, **kwargs):
    return impl(
        base_logits=base,
        bias=bias,
        temperatures=temps,
        key=12345,
        offset=_offset(offset),
        step=step,
        step_dtype=step_dtype,
        **kwargs,
    )


class TestMarkovSampleStep(CustomTestCase):
    def test_single_supported_token_at_philox_endpoint(self):
        # For token 1 this counter draws 0xffff_ff9f, which rounds to 2**32 in FP32.
        for device in ("cpu", "cuda"):
            with self.subTest(device=device):
                logits = torch.tensor([[-torch.inf, 0.0]], device=device)
                token = MarkovSampleStep.execute(
                    base_logits=logits,
                    bias=torch.zeros_like(logits),
                    temperatures=torch.ones(1, device=device),
                    key=_SEED_ZERO_DRAFT_KEY,
                    offset=torch.tensor([4_757_896], device=device),
                    step=0,
                    step_dtype=torch.float32,
                )
                self.assertEqual(token.item(), 1)

    def test_single_supported_bonus_at_philox_endpoint(self):
        # The bonus uses a different Philox step. Token 1 draws 0xffff_ffe5.
        logits = torch.tensor([[-torch.inf, 0.0], [-torch.inf, 0.0]], device=DEVICE)
        accepted, bonus, _ = accept_sampling_sharded(
            candidates=torch.tensor([[0, 1]], device=DEVICE),
            target_logits=logits,
            draft_logits=logits[:1].unsqueeze(0),
            temperatures=torch.ones(1, device=DEVICE),
            vocab_start=0,
            width=2,
            gather_stacked=lambda local: local,
            key=_SEED_ZERO_DRAFT_KEY,
            offset=_offset(1_781_785),
        )
        self.assertEqual(accepted.item(), 1)
        self.assertEqual(bonus.item(), 1)

    def test_triton_matches_torch_reference(self):
        g = torch.Generator(device=DEVICE).manual_seed(0)
        rows, padded, width = 64, 9000, 8990
        for base_dtype, bias_dtype, step_dtype in [
            (torch.bfloat16, torch.bfloat16, torch.bfloat16),
            (torch.bfloat16, torch.bfloat16, torch.float32),
            (torch.float32, torch.float32, torch.float32),
        ]:
            base = torch.randn(rows, padded, generator=g, device=DEVICE) * 4
            base = base.to(base_dtype)
            bias = torch.randn(rows, width, generator=g, device=DEVICE).to(bias_dtype)
            # Half greedy rows, half sampled at mixed temperatures.
            temps = torch.rand(rows, generator=g, device=DEVICE) * 1.5 + 0.1
            temps[::2] = 0.0
            out = {}
            for name, impl in [
                ("triton", MarkovSampleStep.triton),
                ("torch", MarkovSampleStep.torch),
            ]:
                logits = torch.empty(rows, padded, dtype=step_dtype, device=DEVICE)
                tokens = _call(
                    impl,
                    base=base,
                    bias=bias,
                    temps=temps,
                    step_dtype=step_dtype,
                    vocab_start=100,
                    logits_out=logits,
                )
                out[name] = (tokens, logits)
            (t_tok, t_log), (r_tok, r_log) = out["triton"], out["torch"]
            self.assertTrue(torch.equal(t_log, r_log))
            expected_log = base.float()
            expected_log[:, :width] += bias.float()
            self.assertTrue(torch.equal(t_log, expected_log.to(step_dtype)))
            greedy = temps == 0
            expected_greedy = t_log.float()[:, :width].argmax(dim=1) + 100
            self.assertTrue(torch.equal(t_tok[greedy], expected_greedy[greedy]))
            # Same Philox bits on both sides; only a last-ulp log difference on a
            # near tie could split them.
            agree = (t_tok[~greedy] == r_tok[~greedy]).float().mean().item()
            self.assertGreaterEqual(agree, 0.95)
            self.assertTrue(((t_tok >= 100) & (t_tok < 100 + width)).all())

    def test_greedy_only_variant_matches_mixed_kernel(self):
        g = torch.Generator(device=DEVICE).manual_seed(3)
        base = torch.randn(16, 9000, generator=g, device=DEVICE).to(torch.bfloat16)
        bias = torch.randn(16, 8990, generator=g, device=DEVICE).to(torch.bfloat16)
        temps = torch.zeros(16, device=DEVICE)
        kwargs = dict(base=base, bias=bias, temps=temps, step_dtype=torch.bfloat16)
        mixed = _call(MarkovSampleStep.triton, **kwargs)
        for impl in (MarkovSampleStep.triton, MarkovSampleStep.torch):
            greedy_only = _call(impl, has_sampled_rows=False, **kwargs)
            self.assertTrue(torch.equal(greedy_only, mixed))

    def test_special_values_follow_argmax(self):
        base = torch.zeros(4, 16, device=DEVICE)
        base[0, 3] = float("nan")
        base[0, 9] = float("nan")
        base[1, :] = -float("inf")
        base[2, 5] = 2.0
        base[2, 11] = 2.0
        base[3, 15] = 100.0
        bias = torch.zeros(4, 15, device=DEVICE)
        temps = torch.zeros(4, device=DEVICE)
        for impl in (MarkovSampleStep.triton, MarkovSampleStep.torch):
            tokens = _call(
                impl, base=base, bias=bias, temps=temps, step_dtype=torch.float32
            )
            # Lowest NaN, then lowest index of a tie; column 15 is padding.
            self.assertEqual(tokens.tolist(), [3, 0, 5, 0])

    def test_greedy_tie_across_blocks_takes_the_lower_index(self):
        base = torch.zeros(2, 9000, device=DEVICE)
        base[:, 1000] = base[:, 5000] = 5.0
        bias = torch.zeros(2, 9000, device=DEVICE)
        for impl in (MarkovSampleStep.triton, MarkovSampleStep.torch):
            tokens = _call(
                impl,
                base=base,
                bias=bias,
                temps=torch.zeros(2, device=DEVICE),
                step_dtype=torch.float32,
            )
            self.assertEqual(tokens.tolist(), [1000, 1000])

    def test_strided_rows_match_contiguous(self):
        # The draft passes one step of a [bs, gamma, vocab] block, rows strided.
        g = torch.Generator(device=DEVICE).manual_seed(2)
        block = torch.randn(8, 5, 6000, generator=g, device=DEVICE)
        bias = torch.randn(8, 5990, generator=g, device=DEVICE)
        temps = torch.rand(8, generator=g, device=DEVICE)
        temps[:3] = 0.0
        logits_block = torch.empty(8, 5, 6000, device=DEVICE)
        strided = _call(
            MarkovSampleStep.triton,
            base=block[:, 2],
            bias=bias,
            temps=temps,
            step_dtype=torch.float32,
            logits_out=logits_block[:, 2],
        )
        logits = torch.empty(8, 6000, device=DEVICE)
        contiguous = _call(
            MarkovSampleStep.triton,
            base=block[:, 2].contiguous(),
            bias=bias,
            temps=temps,
            step_dtype=torch.float32,
            logits_out=logits,
        )
        self.assertTrue(torch.equal(strided, contiguous))
        self.assertTrue(torch.equal(logits_block[:, 2], logits))

    def test_sampling_follows_tempered_softmax(self):
        vocab, rows = 32, 1 << 16
        logits = torch.linspace(-3, 3, vocab, device=DEVICE)
        base = logits.expand(rows, vocab).contiguous()
        bias = torch.zeros(rows, vocab, device=DEVICE)
        for temperature in (0.5, 1.0, 2.0):
            temps = torch.full((rows,), temperature, device=DEVICE)
            tokens = _call(
                MarkovSampleStep.triton,
                base=base,
                bias=bias,
                temps=temps,
                step_dtype=torch.float32,
            )
            freq = torch.bincount(tokens, minlength=vocab).float() / rows
            expected = torch.softmax(logits / temperature, dim=0)
            self.assertLess((freq - expected).abs().max().item(), 0.01)

    def test_noise_changes_with_offset_row_and_step(self):
        rows, vocab = 256, 4096
        base = torch.zeros(rows, vocab, device=DEVICE)
        bias = torch.zeros(rows, vocab, device=DEVICE)
        temps = torch.ones(rows, device=DEVICE)
        first = _call(
            MarkovSampleStep.triton,
            base=base,
            bias=bias,
            temps=temps,
            step_dtype=torch.float32,
        )
        self.assertGreater(first.unique().numel(), rows // 2)
        for kwargs in ({"offset": 8}, {"step": 3}):
            other = _call(
                MarkovSampleStep.triton,
                base=base,
                bias=bias,
                temps=temps,
                step_dtype=torch.float32,
                **kwargs,
            )
            self.assertLess((other == first).float().mean().item(), 0.01)

    def test_sharded_vocab_matches_full_vocab(self):
        # Every rank must pick the full vocab's token: the noise is keyed by
        # global token id, so the shards draw what the full vocab draws.
        g = torch.Generator(device=DEVICE).manual_seed(1)
        rows, shard = 32, 5000
        base = torch.randn(rows, 3 * shard, generator=g, device=DEVICE)
        bias = torch.randn(rows, 2 * shard - 7, generator=g, device=DEVICE)
        temps = torch.rand(rows, generator=g, device=DEVICE)
        temps[:8] = 0.0
        full = _call(
            MarkovSampleStep.triton,
            base=base[:, : bias.shape[1]].contiguous(),
            bias=bias,
            temps=temps,
            step_dtype=torch.float32,
        )
        # The last shard is empty: all its columns are padding.
        shards = [
            (rank * shard, base[:, rank * shard : (rank + 1) * shard].contiguous())
            for rank in range(3)
        ]
        partials = {}

        def run(rank, gather):
            start, shard_base = shards[rank]
            return _call(
                MarkovSampleStep.triton,
                base=shard_base,
                bias=bias[:, start : start + shard].contiguous(),
                temps=temps,
                step_dtype=torch.float32,
                vocab_start=start,
                gather=gather,
            )

        for rank in range(3):
            run(rank, lambda partial, rank=rank: partials.setdefault(rank, partial))
        stacked = torch.cat([partials[rank] for rank in range(3)])
        for rank in range(3):
            self.assertTrue(torch.equal(run(rank, lambda _: stacked), full))

    def test_kept_sharded_logits_match_full_vocab(self):
        # Kept logits are gathered whole and every rank picks from them: the
        # same tokens and the same logits as the full vocab, both backends.
        g = torch.Generator(device=DEVICE).manual_seed(2)
        rows, shard = 32, 5000
        vocab = 2 * shard - 7
        base = torch.randn(rows, 3 * shard, generator=g, device=DEVICE)
        bias = torch.randn(rows, vocab, generator=g, device=DEVICE)
        temps = torch.rand(rows, generator=g, device=DEVICE)
        temps[:8] = 0.0
        full_logits = torch.empty(rows, vocab, device=DEVICE)
        full = _call(
            MarkovSampleStep.triton,
            base=base[:, :vocab].contiguous(),
            bias=bias,
            temps=temps,
            step_dtype=torch.float32,
            logits_out=full_logits,
        )
        for impl in (MarkovSampleStep.triton, MarkovSampleStep.torch):
            locals_ = {}

            def run(rank, gather_logits):
                start = rank * shard
                logits_out = torch.empty(rows, vocab, device=DEVICE)
                tokens = _call(
                    impl,
                    base=base[:, start : start + shard].contiguous(),
                    bias=bias[:, start : start + shard].contiguous(),
                    temps=temps,
                    step_dtype=torch.float32,
                    vocab_start=start,
                    gather=lambda _: self.fail("candidates gathered"),
                    gather_logits=gather_logits,
                    logits_out=logits_out,
                )
                return tokens, logits_out

            for rank in range(3):
                run(
                    rank,
                    lambda local, rank=rank: locals_.setdefault(
                        rank, local.clone()
                    ).repeat(1, 3),
                )
            stacked = torch.cat([locals_[rank] for rank in range(3)], dim=1)
            for rank in range(3):
                tokens, logits_out = run(rank, lambda _: stacked)
                self.assertTrue(torch.equal(tokens, full))
                self.assertTrue(torch.equal(logits_out, full_logits))

    def test_resolve_draft_params_by_slot_triton_matches_torch(self):
        num_slots = 8
        # Non-contiguous row stride (backing columns > num_slots).
        backing = torch.zeros((4, num_slots + 4), dtype=torch.int32, device=DEVICE)
        table_vals = backing[:, :num_slots]
        temps_in = torch.tensor(
            [0.0, 1e-7, 1e-5, 0.7, 1.0, 2.5, -1.0, float("inf")],
            dtype=torch.float32,
            device=DEVICE,
        )
        topks_in = torch.tensor(
            [1, 50, 0, 20, -1, 1 << 30, 1, 2], dtype=torch.int32, device=DEVICE
        )
        table_vals[0].copy_(temps_in.view(torch.int32))
        table_vals[2].copy_(topks_in)

        slot_cases = [
            torch.empty((0,), dtype=torch.int64, device=DEVICE),
            torch.tensor(
                [0, 1, 2, 3, 4, 5, 6, 7, -1], dtype=torch.int64, device=DEVICE
            ),
            torch.tensor([0, 7, 1, 4, 4, 2], dtype=torch.int32, device=DEVICE),
            torch.arange(300, dtype=torch.int64, device=DEVICE) % num_slots,
        ]
        fg_buf = torch.tensor([False, True], dtype=torch.bool, device=DEVICE)
        for slots in slot_cases:
            n = slots.numel()
            for fg_idx in (0, 1):
                fg = fg_buf[fg_idx : fg_idx + 1]
                ref_t = torch.clamp(temps_in[slots.long()], min=1e-5).masked_fill(
                    fg, 1.0
                )
                ref_g = (topks_in[slots.long()] <= 1) | fg
                ref_st = torch.where(ref_g, torch.zeros_like(ref_t), ref_t)

                got_t = torch.full((n,), -1.0, dtype=torch.float32, device=DEVICE)
                got_g = torch.zeros((n,), dtype=torch.bool, device=DEVICE)
                got_st = torch.full((n,), -1.0, dtype=torch.float32, device=DEVICE)
                resolve_draft_params_by_slot_triton(
                    table_vals,
                    slots,
                    force_greedy=fg,
                    temperatures=got_t,
                    greedy_mask=got_g,
                    step_temperatures=got_st,
                    temp_row=0,
                    topk_row=2,
                )
                self.assertTrue(torch.equal(got_t, ref_t))
                self.assertTrue(torch.equal(got_g, ref_g))
                self.assertTrue(torch.equal(got_st, ref_st))

                got_t2 = torch.full((n,), -1.0, dtype=torch.float32, device=DEVICE)
                got_g2 = torch.zeros((n,), dtype=torch.bool, device=DEVICE)
                resolve_draft_params_by_slot_triton(
                    table_vals,
                    slots,
                    force_greedy=fg,
                    temperatures=got_t2,
                    greedy_mask=got_g2,
                    step_temperatures=None,
                    temp_row=0,
                    topk_row=2,
                )
                self.assertTrue(torch.equal(got_t2, ref_t))
                self.assertTrue(torch.equal(got_g2, ref_g))

        # Out-of-range slots must stay in-bounds and resolve safely as greedy.
        oob_slots = torch.tensor(
            [num_slots + 3, -(num_slots + 2)], dtype=torch.int64, device=DEVICE
        )
        got_t = torch.full((2,), -1.0, dtype=torch.float32, device=DEVICE)
        got_g = torch.zeros((2,), dtype=torch.bool, device=DEVICE)
        got_st = torch.full((2,), -1.0, dtype=torch.float32, device=DEVICE)
        resolve_draft_params_by_slot_triton(
            table_vals,
            oob_slots,
            force_greedy=fg_buf[:1],
            temperatures=got_t,
            greedy_mask=got_g,
            step_temperatures=got_st,
            temp_row=0,
            topk_row=2,
        )
        self.assertTrue(torch.equal(got_t, torch.full((2,), 1e-5, device=DEVICE)))
        self.assertTrue(
            torch.equal(got_g, torch.ones((2,), dtype=torch.bool, device=DEVICE))
        )
        self.assertTrue(torch.equal(got_st, torch.zeros((2,), device=DEVICE)))

    def test_resolve_draft_params_by_slot_cuda_dispatch(self):
        from sglang.srt.sampling import sampling_params_pool as sp_pool
        from sglang.srt.sampling.sampling_params_pool import SamplingParamsTable
        from sglang.srt.speculative.dspark_components.dspark_draft import (
            DraftParams,
            resolve_draft_params_by_slot,
            resolve_greedy_rows_by_slot,
        )

        with mock.patch.object(sp_pool, "num_watermark_fields", return_value=0):
            table = SamplingParamsTable(num_rows=8, device=DEVICE)
        temps_in = torch.tensor(
            [0.0, 1e-7, 0.5, 1.0, 2.0, 0.25, 0.75, 1.5],
            dtype=torch.float32,
            device=DEVICE,
        )
        topks_in = torch.tensor(
            [1, 5, -1, 1, 20, 0, 2, 1], dtype=torch.int32, device=DEVICE
        )
        table.values[table.TEMPERATURE] = temps_in.view(torch.int32)
        table.values[table.TOP_K] = topks_in

        slots = torch.tensor([0, 2, 4, 6, 7], dtype=torch.int64, device=DEVICE)
        bs = slots.numel()
        fg = torch.zeros(1, dtype=torch.bool, device=DEVICE)

        def guarded_outputs():
            return DraftParams(
                temperatures=torch.full(
                    (bs + 2,), -1.0, dtype=torch.float32, device=DEVICE
                ),
                greedy_mask=torch.zeros((bs + 2,), dtype=torch.bool, device=DEVICE),
                step_temperatures=torch.full(
                    (bs + 2,), -1.0, dtype=torch.float32, device=DEVICE
                ),
            )

        storage = guarded_outputs()
        out = DraftParams(*(buf[1:] for buf in storage))
        got_t = torch.full_like(storage.temperatures, -1.0)
        got_g = torch.zeros_like(storage.greedy_mask)

        def resolve():
            resolve_draft_params_by_slot(table, slots, force_greedy=fg, out=out)
            resolve_greedy_rows_by_slot(
                table,
                slots,
                force_greedy=fg,
                temperatures=got_t[1:-1],
                greedy_mask=got_g[1:-1],
            )

        resolve()  # Warm both kernel variants before capture.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            resolve()

        for fg_val in (False, True, False):
            # Update the contents at the captured addresses between replays.
            slots.add_(1).remainder_(temps_in.numel())
            temps_in.add_(0.25)
            topks_in.copy_(topks_in.roll(-1))
            table.values[table.TEMPERATURE].copy_(temps_in.view(torch.int32))
            table.values[table.TOP_K].copy_(topks_in)
            fg.fill_(fg_val)
            graph.replay()

            ref_t = temps_in[slots].clamp_min(1e-5).masked_fill(fg, 1.0)
            ref_g = (topks_in[slots] <= 1) | fg
            expected = guarded_outputs()
            expected.temperatures[1:-1].copy_(ref_t)
            expected.greedy_mask[1:-1].copy_(ref_g)
            expected.step_temperatures[1:-1].copy_(ref_t.masked_fill(ref_g, 0.0))
            for actual, reference in zip(storage, expected):
                self.assertTrue(torch.equal(actual, reference))
            self.assertTrue(torch.equal(got_t, expected.temperatures))
            self.assertTrue(torch.equal(got_g, expected.greedy_mask))


if __name__ == "__main__":
    unittest.main()
