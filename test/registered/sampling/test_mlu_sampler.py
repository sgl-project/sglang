"""MLU probability filtering, seeded draws and sampling masks."""

import unittest
from itertools import product
from unittest.mock import patch

import msgspec
import torch

from sglang.kernels.ops.sampling.murmur_hash import murmur_hash32
from sglang.srt.hardware_backend.mlu.sampling.gumbel import multinomial_with_seed
from sglang.srt.hardware_backend.mlu.sampling.renorm import top_k_top_p_renorm_prob
from sglang.srt.hardware_backend.mlu.sampling.sampler import prepare_sampling
from sglang.srt.layers import sampling_renorm
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.sampler import Sampler
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=20, suite="extra-test-1-mlu")


def _sample(sampler, logits, info, positions, *, return_logprob=False):
    bs = logits.shape[0]
    out = LogitsProcessorOutput(next_token_logits=logits)
    ids = sampler(out, info, return_logprob, [0] * bs, [None] * bs, positions)
    return ids, out


class TestMLUSampler(CustomTestCase):
    def test_seeded_sampler_uses_token_ids_in_mixed_batches(self):
        distinct = torch.tensor([[0.2, -1, 0.1, 0.5, -0.3, 0, 0.4, 0.3]], device="mlu")
        all_ids = range(distinct.shape[1])
        # Token 7 ties with the last token at the top-2 cutoff. It must stay
        # in the mask and win the seeded draw regardless of the other request.
        tied = torch.full((1, 151936), -torch.inf, device="mlu")
        tied[0, 3] = 0.5
        tied[0, [7, -1]] = 0.3
        tied_support = [3, 7, tied.shape[1] - 1]
        with (
            get_context().override_server_args(
                device="mlu",
                tp_size=1,
                sampling_backend="pytorch",
                sampling_mask_max_tokens=8,
            ),
            patch("sglang.srt.layers.sampler.get_parallel"),
        ):
            sampler = Sampler()
            for row, ks, ps, supports in (
                (distinct, [TOP_K_ALL], [1.0], [all_ids]),
                (distinct, [TOP_K_ALL, 2], [1.0, 1.0], [all_ids, [3, 6]]),
                (distinct, [4, 2], [0.9, 1.0], [[3, 6, 7, 0], [3, 6]]),
                (distinct, [TOP_K_ALL, TOP_K_ALL], [1.0, 0.5], [all_ids, [3, 6, 7]]),
                (tied, [2], [1.0], [[3, 7]]),
                (tied, [2, 3], [1.0, 1.0], [[3, 7], tied_support]),
                (tied, [2, TOP_K_ALL], [1.0, 1.0], [[3, 7], tied_support]),
            ):
                bs = len(ks)
                seeds = torch.full((bs,), 42, dtype=torch.int64, device="mlu")
                info = SamplingBatchInfo(
                    vocab_size=row.shape[1],
                    device="mlu",
                    temperatures=row.new_ones(bs, 1),
                    min_ps=row.new_zeros(bs),
                    top_ks=seeds.new_tensor(ks, dtype=torch.int32),
                    top_ps=row.new_tensor(ps),
                    sampling_seeds=seeds,
                    facts=SamplingFacts.from_top_ks(
                        min(ks), max(ks), need_top_p=min(ps) < 1, need_min_p=False
                    ),
                )
                positions = torch.full_like(seeds, 7)
                mask_cases = [[], list(range(bs))]
                if bs > 1:
                    mask_cases.append([1])
                for mask_rows in mask_cases:
                    step_info = (
                        msgspec.structs.replace(
                            info,
                            sampling_mask_batch_indices=seeds.new_tensor(mask_rows),
                            sampling_support_logprobs_capture_indices=torch.arange(
                                len(mask_rows), device="mlu"
                            ),
                        )
                        if mask_rows
                        else info
                    )
                    ids, out = _sample(sampler, row.repeat(bs, 1), step_info, positions)
                    self.assertEqual(ids[0].item(), 7, f"top_ks={ks}")
                    if not mask_rows:
                        self.assertIsNone(out.sampling_mask_output)
                        ids_without_mask = ids
                        continue
                    torch.testing.assert_close(ids, ids_without_mask)
                    mask = out.sampling_mask_output
                    self.assertEqual(len(mask.lengths), len(mask_rows))
                    for i, batch_row in enumerate(mask_rows):
                        kept = mask.token_ids[i, : mask.lengths[i].item()].long()
                        self.assertCountEqual(kept.tolist(), supports[batch_row])
                        logprobs = row[0, kept].log_softmax(0)
                        torch.testing.assert_close(
                            mask.support_logprobs[i, : len(kept)], logprobs
                        )
                        torch.testing.assert_close(
                            mask.selected_logprobs[i],
                            logprobs[kept == ids[batch_row]].squeeze(0),
                        )

    def test_seeded_min_p_is_batch_invariant(self):
        """Batch size must preserve the sampled token and the min-p support."""
        row = torch.randn(4096, generator=torch.Generator().manual_seed(2)).to("mlu")
        # The third token is exactly on the FP32 min-p cutoff on MLU590.
        min_p = 0.7474013566970825
        for deterministic in (False, True):
            with (
                get_context().override_server_args(
                    device="mlu",
                    tp_size=1,
                    sampling_backend="pytorch",
                    sampling_mask_max_tokens=4,
                    enable_deterministic_inference=deterministic,
                ),
                patch("sglang.srt.layers.sampler.get_parallel"),
            ):
                sampler = Sampler()
                for bs in (1, 32):
                    seeds = torch.zeros(bs, dtype=torch.int64, device="mlu")
                    info = SamplingBatchInfo(
                        vocab_size=row.numel(),
                        device="mlu",
                        temperatures=row.new_ones(bs, 1),
                        top_ks=seeds.new_full((bs,), TOP_K_ALL, dtype=torch.int32),
                        top_ps=row.new_ones(bs),
                        min_ps=row.new_full((bs,), min_p),
                        sampling_seeds=seeds,
                        facts=SamplingFacts(need_min_p=True, seeded=True),
                    )
                    positions = torch.full_like(seeds, 19)
                    for capture in (False, True):
                        with self.subTest(
                            deterministic=deterministic, bs=bs, capture=capture
                        ):
                            step_info = (
                                msgspec.structs.replace(
                                    info,
                                    sampling_mask_batch_indices=seeds.new_tensor([0]),
                                    sampling_support_logprobs_capture_indices=(
                                        seeds.new_tensor([0])
                                    ),
                                )
                                if capture
                                else info
                            )
                            ids, out = _sample(
                                sampler, row.repeat(bs, 1), step_info, positions
                            )
                            self.assertEqual(ids.tolist(), [2900] * bs)
                            if capture:
                                mask = out.sampling_mask_output
                                kept = mask.token_ids[0, : mask.lengths[0].item()]
                                self.assertCountEqual(kept.tolist(), [1426, 2282, 2900])

    def test_greedy_rows_in_sampled_batch(self):
        # The greedy rows tie in logits or only after FP32 softmax. The two
        # uniform rows exercise top-k and top-p at a tied cutoff.
        logits = torch.tensor(
            [[-1, 0, 0, -1], [-1, 0, 1e-10, -1], [0] * 4, [0] * 4], device="mlu"
        )
        probs = logits.softmax(1)
        torch.testing.assert_close(probs[1, 1], probs[1, 2], atol=0, rtol=0)
        ks = torch.tensor([1, 1, 2, TOP_K_ALL], dtype=torch.int32, device="mlu")
        ps = torch.tensor([1.0, 1.0, 1.0, 0.5], device="mlu")
        info = SamplingBatchInfo(
            vocab_size=4,
            device="mlu",
            temperatures=torch.ones_like(ps[:, None]),
            min_ps=torch.zeros_like(ps),
            top_ks=ks,
            top_ps=ps,
        )
        with (
            get_context().override_server_args(
                device="mlu",
                tp_size=1,
                sampling_backend="pytorch",
                sampling_mask_max_tokens=4,
            ),
            patch("sglang.srt.layers.sampler.get_parallel"),
        ):
            positions = torch.zeros_like(ks, dtype=torch.int64)
            sampler = Sampler()
            for seeded, mask_rows in product((False, True), ([], [0, 1, 2, 3], [0, 2])):
                step_info = msgspec.structs.replace(
                    info,
                    sampling_seeds=(torch.full_like(positions, 42) if seeded else None),
                    facts=SamplingFacts(
                        any_greedy=True,
                        need_top_k=True,
                        need_top_p=True,
                        seeded=seeded,
                    ),
                    sampling_mask_batch_indices=(
                        torch.tensor(mask_rows, device="mlu") if mask_rows else None
                    ),
                    sampling_support_logprobs_capture_indices=(
                        torch.arange(len(mask_rows), device="mlu")
                        if mask_rows
                        else None
                    ),
                )
                ids, out = _sample(
                    sampler, logits.clone(), step_info, positions, return_logprob=True
                )
                self.assertEqual(ids.shape, (4,))
                if seeded:
                    self.assertEqual(ids[:2].tolist(), [1, 2])
                else:
                    # PyTorch top-k may select either tied maximum after softmax.
                    for token in ids[:2].tolist():
                        self.assertIn(token, (1, 2))
                torch.testing.assert_close(
                    out.next_token_logprobs,
                    probs.log().gather(1, ids.long()[:, None]).squeeze(1),
                )
                if mask_rows:
                    mask = out.sampling_mask_output
                    lengths = [1, 1, 2, 3]
                    self.assertEqual(
                        mask.lengths.tolist(), [lengths[i] for i in mask_rows]
                    )
                    torch.testing.assert_close(
                        mask.selected_logprobs, -mask.lengths.float().log()
                    )
                    for i, batch_row in enumerate(mask_rows):
                        kept = mask.token_ids[i, : mask.lengths[i].item()]
                        self.assertIn(ids[batch_row].item(), kept.tolist())

    def test_seed_hash_uses_both_words(self):
        seeds = torch.tensor(
            [1, 0x123456789ABCDEF0, 1 << 63], dtype=torch.uint64, device="mlu"
        )
        positions = torch.tensor([7, 456, 7], device="mlu")
        columns = torch.tensor([0, 1, 2, 17], device="mlu")
        # Ordinary sampling uses signed seeds and verify uses unsigned seeds.
        expected = [
            [3755322398, 4196701286, 1002451629, 183234019],
            [3746406971, 2891010872, 104055988, 3372550890],
            [481783108, 2496278326, 2288875638, 3429220718],
        ]
        for dtype in (torch.int64, torch.uint64):
            with self.subTest(dtype=dtype):
                self.assertEqual(
                    murmur_hash32(seeds.view(dtype), positions, columns).tolist(),
                    expected,
                )
        # Non-contiguous 1D slices must produce the same hashes as contiguous inputs.
        strided_seeds = torch.stack([seeds, torch.zeros_like(seeds)], dim=1).reshape(
            -1
        )[::2]
        strided_positions = torch.stack(
            [positions, torch.zeros_like(positions)], dim=1
        ).reshape(-1)[::2]
        strided_columns = torch.stack(
            [columns, torch.zeros_like(columns)], dim=1
        ).reshape(-1)[::2]
        self.assertEqual(
            murmur_hash32(strided_seeds, strided_positions, strided_columns).tolist(),
            expected,
        )
        # Narrow integer seeds widen with the same sign-extension as non-MLU `.to(tl.uint64)`.
        narrow_seeds = torch.tensor([1, -1, 42], dtype=torch.int32, device="mlu")
        self.assertEqual(
            murmur_hash32(narrow_seeds, positions, columns).tolist(),
            murmur_hash32(narrow_seeds.to(torch.int64), positions, columns).tolist(),
        )
        with self.assertRaises(TypeError):
            murmur_hash32(
                torch.ones(3, dtype=torch.float32, device="mlu"), positions, columns
            )

    def test_public_renorm_scalar_and_per_row(self):
        """Scalar cutoffs preserve ties and each row honors its own cutoff."""
        tied = torch.tensor([[0.25] * 4, [0.25, 0.375, 0.125, 0.25]], device="mlu")
        kept_ties = [[0.25] * 4, [2 / 7, 3 / 7, 0, 2 / 7]]
        row = [0.6, 0.3, 0.1]
        # FP32 softmax can put the first two tokens just above unit mass.
        # With top-p disabled, the last token must still be selectable.
        rounded = [0.6, 0.40000007, 1e-8]
        mixed = torch.tensor([row, rounded], device="mlu")
        for fn, scalar, per_row, filtered in (
            (sampling_renorm.top_k_renorm_prob, 2, [1, TOP_K_ALL], [1.0, 0.0, 0.0]),
            (sampling_renorm.top_p_renorm_prob, 0.5, [0.8, 1.0], [2 / 3, 1 / 3, 0.0]),
        ):
            for case, probs, value, expected in (
                ("scalar", tied, scalar, kept_ties),
                ("0d", tied, torch.tensor(scalar, device="mlu"), kept_ties),
                (
                    "per_row",
                    mixed,
                    torch.tensor(per_row, device="mlu"),
                    [filtered, rounded],
                ),
            ):
                with self.subTest(op=fn.__name__, case=case):
                    got = fn(probs, value, deterministic=False)
                    torch.testing.assert_close(
                        got, probs.new_tensor(expected), rtol=1e-6, atol=0
                    )

    def test_top_p_cutoff_with_large_tied_groups(self):
        """Rounding at the top-p cutoff must not admit the next group of ties."""
        p = torch.tensor(0.9, dtype=torch.float32).item()
        # The first two groups exceed p by 2**-20, spread over 65536 tied tokens.
        excess = 2**-20
        head = (p - 0.125) / 1024
        cutoff = (0.125 + excess) / 65536
        tail = (1 - p - excess) / 65536
        probs = torch.tensor(
            [[head] * 1024 + [cutoff] * 65536 + [tail] * 65536], dtype=torch.float32
        )
        filtered = sampling_renorm.top_p_renorm_prob(
            probs.to("mlu"), p, deterministic=False
        )
        torch.testing.assert_close(filtered.cpu() > 0, probs >= cutoff)

    def test_deterministic_top_k_renorm_is_batch_invariant(self):
        """Deterministic renorm must preserve probabilities across batch sizes."""
        for vocab_size, bs, global_deterministic, deterministic in (
            (4096, 2, False, True),
            (8193, 9, True, None),
        ):
            with (
                self.subTest(vocab_size=vocab_size, bs=bs),
                get_context().override_server_args(
                    enable_deterministic_inference=global_deterministic
                ),
            ):
                row = torch.randn(
                    1, vocab_size, generator=torch.Generator().manual_seed(0)
                )
                if vocab_size == 8193:
                    # Keep the final token so an incomplete reduction tail changes the mass.
                    row[0, -1] = 4.0
                row = row.softmax(1).to("mlu")
                expected = sampling_renorm.top_k_renorm_prob(
                    row, 128, deterministic=deterministic
                )
                actual = sampling_renorm.top_k_renorm_prob(
                    row.repeat(bs, 1), 128, deterministic=deterministic
                )
                torch.testing.assert_close(
                    expected.cpu().sum(1), torch.ones(1), rtol=1e-6, atol=0
                )
                torch.testing.assert_close(
                    actual, expected.expand_as(actual), rtol=0, atol=0
                )

    def test_public_renorm_scalar_graph_replay(self):
        probs = torch.tensor([[0.625, 0.25, 0.125], [0.25, 0.25, 0.5]], device="mlu")
        for fn, scalar in (
            (sampling_renorm.top_k_renorm_prob, 2),
            (sampling_renorm.top_p_renorm_prob, 0.5),
        ):
            for deterministic in (False, True):
                with self.subTest(fn=fn.__name__, deterministic=deterministic):
                    graph = torch.mlu.MLUGraph()
                    with torch.mlu.graph(graph):
                        output = fn(probs, scalar, deterministic=deterministic)
                    probs.copy_(probs.flip([1]))
                    graph.replay()
                    expected = fn(probs, scalar, deterministic=deterministic)
                    torch.testing.assert_close(output, expected, rtol=0, atol=0)

    def test_top_k_per_request(self):
        probs = torch.tensor(
            [[0.5, 0.375, 0.125], [0.25, 0.625, 0.125]], device="mlu"
        ).repeat(2, 1)
        ks = torch.tensor([2, 3], dtype=torch.int32, device="mlu")
        actual = top_k_top_p_renorm_prob(probs, ks, rows_per_request=2)
        expected = probs.clone()
        expected[:2] = probs.new_tensor([[4 / 7, 3 / 7, 0], [2 / 7, 5 / 7, 0]])
        torch.testing.assert_close(actual, expected)

    def test_renorm_preserves_input_without_filters(self):
        probs = torch.tensor([[2.0, 2.0], [0.0, 0.0]], device="mlu")
        original = probs.clone()
        normalized = top_k_top_p_renorm_prob(probs)
        torch.testing.assert_close(normalized, probs.new_tensor([[0.5, 0.5], [0, 0]]))
        torch.testing.assert_close(probs, original, rtol=0, atol=0)

    def test_pivot_cache_reuse_across_top_k(self):
        from sglang.srt.hardware_backend.mlu.sampling.renorm import _cached_pivot_kernel

        probs = torch.arange(64, 0, -1, dtype=torch.float32, device="mlu")[None, :]
        probs /= probs.sum()
        with patch.object(_cached_pivot_kernel, "kernel_cache", {}) as cache:
            for k in (10, 16):
                top_k_top_p_renorm_prob(probs, k, 0.9)
            warmed_size = len(cache)
            self.assertGreater(warmed_size, 0)
            for k in (20, 32):
                # The first 32 tokens carry less than 0.9 of the probability mass.
                actual = top_k_top_p_renorm_prob(probs, k, 0.9)
                expected = sampling_renorm.top_k_renorm_prob(
                    probs, k, deterministic=False
                )
                torch.testing.assert_close(actual, expected)
            self.assertEqual(len(cache), warmed_size)

    def test_bounded_top_k_at_top_p_boundary(self):
        """Bounded descending top-k/top-p must match full sort at exact CDF boundaries."""
        g = torch.Generator().manual_seed(42)
        probs = torch.randn(32, 4097, generator=g).softmax(1).to("mlu")
        cdf = probs.sort(1, descending=True).values.cumsum(1)
        for top_k, rank_start in ((40, 0), (1500, 1010)):
            with self.subTest(top_k=top_k):
                ranks = torch.arange(rank_start, rank_start + 32, device="mlu")
                boundary = cdf.gather(1, ranks[:, None]).flatten().cpu()
                ks = torch.full((32,), top_k, dtype=torch.int32, device="mlu")
                for ps in (
                    boundary,
                    torch.nextafter(boundary, torch.zeros_like(boundary)),
                    torch.nextafter(boundary, torch.ones_like(boundary)),
                ):
                    ps = ps.to("mlu")
                    full = top_k_top_p_renorm_prob(probs, ks, ps)
                    bounded = top_k_top_p_renorm_prob(probs, ks, ps, max_top_k=top_k)
                    torch.testing.assert_close(bounded, full, atol=0, rtol=0)

    def test_bounded_top_k_top_p_graph_replay(self):
        row = (
            torch.randn(1, 1024, generator=torch.Generator().manual_seed(17))
            .softmax(1)
            .to("mlu")
        )
        rows = torch.cat([row.roll(i, 1) for i in range(4)])
        initial_ks = [40, 39, 38, 40]
        probs = rows.clone()
        ks = torch.tensor(initial_ks, dtype=torch.int32, device="mlu")
        ps = probs.new_ones(4)
        graph = torch.mlu.MLUGraph()
        with torch.mlu.graph(graph):
            captured = top_k_top_p_renorm_prob(probs, ks, ps, max_top_k=40)

        # Move the top-p boundary between rows, then replay with new probabilities and top-k.
        boundary = 0.20586419105529785
        sparse = torch.zeros_like(rows)
        sparse[:, -3:] = rows.new_tensor([0.8, 0.1, 0.1])
        updates = (
            (rows, initial_ks, [boundary, 1, 1, 1]),
            (rows, initial_ks, [1, boundary, 1, boundary]),
            (rows, initial_ks, [boundary] * 4),
            (rows, initial_ks, [1] * 4),
            (torch.full_like(rows, 1 / row.numel()), [1, 3, 2, 4], [1, 0.25, 0.5, 0.6]),
            (sparse, [1, 2, 3, 2], [1] * 4),
        )
        for step, (next_probs, next_ks, next_ps) in enumerate(updates):
            with self.subTest(step=step):
                probs.copy_(next_probs)
                ks.copy_(ks.new_tensor(next_ks))
                ps.copy_(ps.new_tensor(next_ps))
                graph.replay()
                eager = top_k_top_p_renorm_prob(probs, ks, ps, max_top_k=40)
                full = top_k_top_p_renorm_prob(probs, ks, ps)
                torch.testing.assert_close(eager, full, rtol=0, atol=0)
                torch.testing.assert_close(captured, eager, rtol=0, atol=0)

    def test_seeded_sampler_hash_endpoints(self):
        # At position 7, token 0 hashes to 0, UINT32_MAX and UINT32_MAX - 64.
        seeds = torch.tensor([1548520980, 4152235459, 2885376318], device="mlu")
        positions = torch.tensor([7, 0, 7, 0, 7, 0], device="mlu")[::2]
        logprobs = torch.tensor(
            [[0.0, -torch.inf], [-torch.inf, 0.0], [-20.0, 0.0]], device="mlu"
        )
        hashes = murmur_hash32(
            seeds, positions.contiguous(), torch.arange(2, device="mlu")
        ).cpu()
        log_u = (
            (hashes.double() / (2**32 - 1))
            .log()
            .clamp_(min=torch.finfo(torch.float64).min, max=-(2.0**-32))
        )
        expected = (logprobs.cpu().double() - (-log_u).log()).argmax(1, keepdim=True)
        actual = multinomial_with_seed(logprobs, seeds, positions)
        torch.testing.assert_close(actual.cpu(), expected)
        # 32-bit seeds must widen cleanly instead of reading adjacent words.
        narrow_seeds = torch.tensor([1, -1, 42], dtype=torch.int32, device="mlu")
        torch.testing.assert_close(
            multinomial_with_seed(logprobs, narrow_seeds, positions),
            multinomial_with_seed(logprobs, narrow_seeds.to(torch.int64), positions),
        )

    def test_seeded_sampler_tiled_graph_replay(self):
        """Preserve close Gumbel winners, cross-block ties and updated graph inputs."""
        seed = 2**50 + 32 + 2 * (2**32 + 37)
        seeds = torch.tensor([seed, seed, 42], device="mlu")
        positions = torch.tensor([123, 123, 7], device="mlu")
        logprobs = torch.full((3, 154881), -torch.inf, device="mlu")
        # Row 0 has nearly equal Gumbel scores; token 135153 must win.
        logprobs[0, 81965] = 0.9920738935470581
        logprobs[0, 135153] = 1.151761531829834
        # The two scores cancel their Gumbel noise exactly; choose the lower ID.
        logprobs[1, 81965] = -12.402130126953125
        logprobs[1, 135153] = -12.243925094604492
        logprobs[2, -1] = 0
        expected = torch.tensor([[135153], [81965], [154880]], device="mlu")
        # Sorting reverses the two tied scores' token IDs in row 1.
        top_logprobs, token_ids = logprobs.topk(2, dim=1)
        torch.testing.assert_close(
            multinomial_with_seed(top_logprobs, seeds, positions, token_ids=token_ids),
            expected,
        )
        for row in range(3):
            torch.testing.assert_close(
                multinomial_with_seed(
                    logprobs[row : row + 1],
                    seeds[row : row + 1],
                    positions[row : row + 1],
                ),
                expected[row : row + 1],
            )
        graph = torch.mlu.MLUGraph()
        with torch.mlu.graph(graph):
            output = multinomial_with_seed(logprobs, seeds, positions)
        for _ in range(3):
            logprobs.copy_(logprobs.roll(1, dims=0))
            seeds.copy_(seeds.roll(1))
            positions.copy_(positions.roll(1))
            expected = expected.roll(1, dims=0)
            graph.replay()
            torch.testing.assert_close(output, expected)

    def test_seeded_logprobs_preserve_low_probability_tokens(self):
        """Logprobs stay finite even when the sampling probability underflows."""
        logits = torch.tensor([[0.0, -125.0, -5.0]], device="mlu")
        info = SamplingBatchInfo(
            vocab_size=logits.shape[1],
            device="mlu",
            temperatures=logits.new_full((1, 1), 0.5),
            sampling_seeds=torch.tensor([42], device="mlu"),
        )
        expected = (logits / info.temperatures).log_softmax(dim=-1)
        _, logprobs = prepare_sampling(
            logits, info, enable_deterministic=False, return_logprob=True
        )
        torch.testing.assert_close(logprobs, expected)

    def test_deterministic_prepare_sampling_is_batch_invariant(self):
        """Deterministic softmax and log_softmax must not drift with batch size."""
        # (vocab=1000, bs=128) drifts in raw F.log_softmax; (vocab=4096, bs=32) drifts in raw torch.softmax.
        for vocab_size, bs in ((1000, 128), (4096, 32)):
            with self.subTest(vocab_size=vocab_size, bs=bs):
                row = torch.randn(
                    1, vocab_size, generator=torch.Generator().manual_seed(7)
                ).to("mlu")
                results = []
                for n in (1, bs):
                    info = SamplingBatchInfo(
                        vocab_size=vocab_size,
                        device="mlu",
                        temperatures=row.new_ones(n, 1),
                        sampling_seeds=torch.zeros(n, dtype=torch.int64, device="mlu"),
                    )
                    probs, logprobs = prepare_sampling(
                        row.repeat(n, 1),
                        info,
                        enable_deterministic=True,
                        return_logprob=True,
                    )
                    results.append((probs, logprobs))
                (ref_probs, ref_logprobs), (batched_probs, batched_logprobs) = results
                torch.testing.assert_close(
                    batched_probs, ref_probs.expand_as(batched_probs), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    batched_logprobs,
                    ref_logprobs.expand_as(batched_logprobs),
                    rtol=0,
                    atol=0,
                )


if __name__ == "__main__":
    unittest.main()
