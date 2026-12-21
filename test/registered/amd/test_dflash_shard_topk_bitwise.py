"""Bitwise parity tests for the DFlash dense selector verify whose top-k is taken
from the target's vocab shards (DFlashShardTopK):
1. The shards' merged top-k is the dense top-k of the gathered softcapped rows
2. Target probabilities, accept and RNG stream equal the dense verify's
3. The start-up check opens the path at every verify row count of this device

The file is registered for AMD: the kernels' only caller is HIP's,
and so is the torch.topk whose tied ids they have to match.
"""

import time
import types
import unittest
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kernels.dflash_shard_topk import SimulatedTpGroup
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")


def _same_bits(a, b):
    return torch.equal(
        a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)
    )


def _same_ids(a, b):
    return torch.equal(a.sort(dim=-1).values, b.sort(dim=-1).values)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA/HIP GPU required")
class TestDFlashShardTopKBitwise(CustomTestCase):
    """DFlashShardTopK against the dense verify it stands in for: the rank-major
    gather of the shards, softcapped, then radix_topk and the selector accept."""

    # Muse Spark Open's head under TP8, a softcap of 20, 8 verify tokens,
    # selector top_k 16 and the generation-config top_k of 64.
    vocab = 202048
    world = 8
    block = 8
    softcap = 20.0
    selector_top_k = 16
    k = 64
    # Verify reads the first rows of a larger graph bucket's buffer.
    bucket_pad_rows = 8
    batch_sizes = (1, 2, 3, 4, 8)
    # (requests, their top_k, temperature)
    accept_cases = (
        (1, 64, 1.0),
        (2, 64, 0.6),
        (3, 20, 1.0),
        (4, 64, 1.3),
        (8, 64, 1.0),
    )
    # (ranks, requests): shards of 25256, 50512 and 101024 columns,
    # walked by the shortlist kernel in chunks of 1024, 2048 and 4096.
    geometries = ((8, (1, 2, 3, 4, 8)), (4, (1, 2)), (2, (1, 2)))
    # Requests the start-up check goes through: rows up to twice MI355X's CU count.
    server_batch_size = 64

    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(cls.device)
        cls._opened = {}
        # The torch.topk these results hold for.
        print(
            f"torch {torch.__version__}, hip {torch.version.hip}, {props.name}, "
            f"{props.multi_processor_count} CUs"
        )

    def _hard_rows(self, gen, world=None):
        """Raw logit rows whose softcapped top-k sits on a hard case, as
        (name, row [vocab], how the shard top-k may differ from torch.topk's)."""
        dev, vocab, k = self.device, self.vocab, self.k
        shard = vocab // (world or self.world)

        def randperm(n):
            return torch.randperm(vocab, generator=gen, device=dev)[:n]

        def base(fill, num_top):
            row = torch.full((vocab,), fill, device=dev)
            top = randperm(num_top)
            row[top] = 9.0 + torch.arange(num_top, device=dev) * 0.125
            return row

        def nans(n):
            # Both signs and n payloads, a signaling one among them.
            bits = 0x7F800001 + 4099 * torch.arange(n, dtype=torch.int64, device=dev)
            bits = torch.where(bits % 3 == 0, bits - (1 << 31), bits)
            return bits.to(torch.int32).view(torch.float32)

        rows = []

        # One place left, three equal candidates inside the last shard.
        row = base(-5.0, k - 1)
        first = vocab - shard
        row[torch.tensor([first + 7, first + shard // 2, vocab - 1], device=dev)] = 3.5
        rows.append(("tie at the k-th place inside one shard", row, "exact"))

        rows.append(
            ("one value everywhere", torch.full((vocab,), 1.25, device=dev), "exact")
        )

        # Two places left for two +0.0 at high ids and two -0.0 at low ids.
        row = base(-3.0, k - 2)
        row[torch.tensor([5, 6], device=dev)] = -0.0
        row[torch.tensor([shard + 1, vocab - 3], device=dev)] = 0.0
        rows.append(("+0.0 against -0.0 at the k-th place", row, "exact"))

        # Three places left: both +0.0, then the lower of the two -0.0.
        row = base(-3.0, k - 3)
        row[torch.tensor([shard - 2, vocab - 9], device=dev)] = -0.0
        row[torch.tensor([shard + 1, vocab - 3], device=dev)] = 0.0
        rows.append(("-0.0 ties behind +0.0 at the k-th place", row, "exact"))

        # Signed zeros strictly inside the top-k, the k-th value negative:
        # torch.topk orders equal floats by id, the shard top-k puts +0.0 first.
        row = torch.full((vocab,), -3.0, device=dev)
        top = randperm(k - 2)
        row[top[: k - 8]] = 2.0 + torch.arange(k - 8, device=dev)
        row[top[k - 8 :]] = -1.0 - torch.arange(6, device=dev) * 0.25
        row[torch.tensor([3, shard + 2], device=dev)] = -0.0
        row[torch.tensor([9, vocab - 2], device=dev)] = 0.0
        rows.append(("signed zeros inside the top-k", row, "zero order"))

        # Raw logits far past the cap all softcap to one float; +-inf too.
        row = torch.randn(vocab, generator=gen, device=dev)
        big = randperm(200)
        row[big] = 400.0 + torch.arange(200, device=dev)
        row[big[:3]] = float("inf")
        row[big[3]] = float("-inf")
        rows.append(("softcap collapses distinct logits", row, "exact"))

        # More NaNs than k: whatever its sign and payload, every one outranks +inf,
        # and the lowest ids among them are kept.
        row = torch.randn(vocab, generator=gen, device=dev)
        row[randperm(k + 9)] = nans(k + 9)
        rows.append(("more NaNs than k", row, "nan"))

        # bf16-rounded logits tie often, also at the k-th place.
        row = (torch.randn(vocab, generator=gen, device=dev) * 3.0).bfloat16().float()
        rows.append(("bf16-rounded logits", row, "exact"))
        rows.append(
            (
                "random logits",
                torch.randn(vocab, generator=gen, device=dev) * 3.0,
                "exact",
            )
        )
        return rows

    def _batches(self, bs, gen, world=None):
        """Batches of bs * block raw rows that put every hard row in every batch
        size, as (names, raw [rows, vocab], kinds)."""
        hard = self._hard_rows(gen, world)
        rows = bs * self.block
        for start in range(0, len(hard), rows):
            picked = [hard[(start + r) % len(hard)] for r in range(rows)]
            yield (
                [name for name, _, _ in picked],
                torch.stack([row for _, row, _ in picked]),
                [kind for _, _, kind in picked],
            )

    def _dense_full_logits(self, raw, world=None):
        """finish_deferred_gather: the rank-major gather of the shards, softcapped."""
        from sglang.kernels.ops.activation.softcap import gathered_softcap_logits

        world = world or self.world
        shard = self.vocab // world
        gathered = torch.stack(
            [raw[:, r * shard : (r + 1) * shard] for r in range(world)]
        ).contiguous()
        full = torch.empty(raw.shape, dtype=torch.float32, device=raw.device)
        return gathered_softcap_logits(gathered, self.softcap, full)

    def _sampling_info(self, bs, top_k, temperature):
        from sglang.srt.sampling.sampling_batch_info import (
            SamplingBatchInfo,
            SamplingFacts,
        )

        dev = self.device
        return SamplingBatchInfo(
            temperatures=torch.full((bs, 1), temperature, device=dev),
            top_ps=torch.ones(bs, device=dev),
            top_ks=torch.full((bs,), top_k, dtype=torch.int32, device=dev),
            min_ps=torch.zeros(bs, device=dev),
            facts=SamplingFacts.from_top_ks(
                top_k, top_k, need_top_p=False, need_min_p=False
            ),
            vocab_size=self.vocab,
        )

    def _prewarmed(self, world, max_batch_size):
        """A DFlashShardTopK after its start-up check on this device, standing in
        for every rank of the group."""
        from sglang.srt.speculative import dflash_sparse_verify as sparse_mod

        shard_topk = sparse_mod.DFlashShardTopK(
            softcap=self.softcap, vocab_size=self.vocab, tp_size=world
        )
        start = time.perf_counter()
        with mock.patch.object(
            sparse_mod, "_group_min", lambda value, cpu_group: value
        ):
            shard_topk.prewarm(
                device=self.device,
                block_size=self.block,
                max_batch_size=max_batch_size,
                tp_group=types.SimpleNamespace(rank_in_group=0, cpu_group=None),
            )
        # What the check adds to a start-up; a geometry's first call also compiles.
        print(
            f"start-up check, {world} ranks, up to {max_batch_size} requests: "
            f"{time.perf_counter() - start:.2f} s"
        )
        return shard_topk

    def _eligible(self, shard_topk, sampling_info, top_k, rows, world=None):
        from sglang.srt.sampling.sampling_pipeline import SamplingPipeline
        from sglang.srt.sampling.verify_rows import VerifyRows

        batch = types.SimpleNamespace(return_logprob=False, sampling_info=sampling_info)
        bs = sampling_info.temperatures.shape[0]
        return shard_topk.eligible(
            verify=SamplingPipeline(sampler=None, watermark=None).bind_verify(
                batch, VerifyRows.block(torch.zeros(bs, self.block, dtype=torch.long))
            ),
            max_top_k=top_k,
            uniform_top_k_value=top_k,
            num_rows=rows,
            shard_width=self.vocab // (world or self.world),
        )

    def _shard_topk(self, raw, sampling_info, top_k, world=None):
        """Every simulated rank's DFlashShardTopK.topk on its own shard of raw."""
        world = world or self.world
        rows = raw.shape[0]
        shard = self.vocab // world
        if world not in self._opened:
            self._opened[world] = self._prewarmed(world, self.server_batch_size)
        shard_topk = self._opened[world]
        self.assertTrue(self._eligible(shard_topk, sampling_info, top_k, rows, world))
        shards = []
        for rank in range(world):
            bucket = torch.zeros(rows + self.bucket_pad_rows, shard, device=raw.device)
            bucket[:rows] = raw[:, rank * shard : (rank + 1) * shard]
            shards.append(bucket[:rows])
        packed = {}
        # Pass 1 records every rank's shortlist; pass 2 gathers them all.
        for _ in range(2):
            topks = [
                shard_topk.topk(
                    tp_group=SimulatedTpGroup(world, rank, packed),
                    logits_shard=shards[rank],
                )
                for rank in range(world)
            ]
        for other in topks[1:]:
            self.assertTrue(_same_bits(other.logits, topks[0].logits))
            self.assertTrue(torch.equal(other.ids, topks[0].ids))
        return topks[0]

    def test_shard_topk_is_the_dense_topk_of_the_gathered_rows(self):
        from sglang.kernels.ops.sampling.topk import radix_topk

        gen = torch.Generator(device=self.device).manual_seed(23)
        for world, batch_sizes in self.geometries:
            for bs in batch_sizes:
                sampling_info = self._sampling_info(bs, self.k, 1.0)
                for names, raw, kinds in self._batches(bs, gen, world):
                    full = self._dense_full_logits(raw, world)
                    # On the batch, as the verify calls it: a lone row is sorted.
                    want_vals, want_ids = radix_topk(full, self.k)
                    less_vals, less_ids = radix_topk(full, 20)
                    got = self._shard_topk(raw, sampling_info, self.k, world)
                    self.assertEqual(got.ids.dtype, torch.int64)
                    self.assertEqual(got.logits.dtype, torch.float32)
                    for r, (name, kind) in enumerate(zip(names, kinds)):
                        msg = f"{name}, {world} ranks, bs {bs}, row {r}"
                        got_v, got_i = got.logits[r], got.ids[r]
                        want_v, want_i = want_vals[r], want_ids[r]
                        self.assertTrue(
                            _same_ids(got_i, want_i), f"other ids selected: {msg}"
                        )
                        if kind == "exact":
                            self.assertTrue(_same_bits(got_v, want_v), msg)
                            self.assertTrue(
                                torch.equal(got_i, want_i),
                                f"same ids, the tied ones in another order: {msg}",
                            )
                            # The top 20 are a prefix of the candidates.
                            # Ids as a set: torch.topk's small sort is not stable.
                            self.assertTrue(_same_bits(got_v[:20], less_vals[r]), msg)
                            self.assertTrue(
                                _same_ids(got_i[:20], less_ids[r]),
                                f"other ids in the top 20: {msg}",
                            )
                        elif kind == "zero order":
                            self.assertTrue(torch.equal(got_v, want_v), msg)
                            self.assertTrue(_same_bits(got_v, full[r][got_i]), msg)
                        else:
                            # The NaNs lead; their payloads and order carry nothing.
                            nan = want_v.isnan()
                            self.assertTrue(torch.equal(got_v.isnan(), nan), msg)
                            self.assertTrue(_same_bits(got_v[~nan], want_v[~nan]), msg)
                            self.assertTrue(torch.equal(got_i[~nan], want_i[~nan]), msg)

    def _selector_draft(self, full, bs, gen):
        """A selector-like draft of the softcapped rows: per slot, 16 candidate ids
        with q, and the token drawn from q (the root in slot 0)."""
        dev, block, vocab = self.device, self.block, self.vocab
        capped = torch.nan_to_num(full).view(bs, block, vocab)
        q_ids = torch.empty(
            (bs, block - 1, self.selector_top_k), dtype=torch.int64, device=dev
        )
        q_rows = torch.empty((bs, block - 1, self.selector_top_k), device=dev)
        candidates = torch.empty((bs, block), dtype=torch.int64, device=dev)
        candidates[:, 0] = torch.randint(0, vocab, (bs,), device=dev, generator=gen)
        for slot in range(block - 1):
            noisy = capped[:, slot] + 0.02 * torch.randn(
                (bs, vocab), device=dev, generator=gen
            )
            vals, ids = torch.topk(noisy, self.selector_top_k, dim=-1)
            q = torch.softmax(vals * 1.3, dim=-1)
            q_ids[:, slot] = ids
            q_rows[:, slot] = q
            pick = torch.multinomial(q, 1, generator=gen).squeeze(1)
            candidates[:, slot + 1] = ids.gather(1, pick[:, None]).squeeze(1)
        return candidates, q_ids, q_rows

    def _peaked_draft(self, bs, gen):
        """Rows with one dominant logit, drafted exactly, with q below p: every draft
        is accepted, except that odd requests first draft a token of no mass."""
        dev, block, vocab = self.device, self.block, self.vocab
        rows = bs * block
        raw = torch.randn((rows, vocab), generator=gen, device=dev)
        peaks = torch.randint(0, vocab, (rows,), generator=gen, device=dev)
        raw[torch.arange(rows, device=dev), peaks] = 14.0
        full = self._dense_full_logits(raw)
        top_ids = torch.topk(full, self.selector_top_k, dim=-1).indices
        q_ids = top_ids.view(bs, block, -1)[:, :-1].contiguous()
        q_rows = torch.full(q_ids.shape, 0.5 / (self.selector_top_k - 1), device=dev)
        q_rows[..., 0] = 0.5
        candidates = torch.empty((bs, block), dtype=torch.int64, device=dev)
        candidates[:, 0] = torch.randint(0, vocab, (bs,), device=dev, generator=gen)
        candidates[:, 1:] = q_ids[..., 0]
        candidates[1::2, 1] = full.view(bs, block, vocab)[1::2, 0].argmin(dim=-1)
        want_num_correct_drafts = [0 if b % 2 else block - 1 for b in range(bs)]
        return raw, full, (candidates, q_ids, q_rows), want_num_correct_drafts

    def _accept(self, *, candidates, draft_probs, sampling_info, top_k, seed, **target):
        """accept_sampling_triton's outputs, copied out of its reused buffers, and
        the next draw of the sampler's RNG stream."""
        from sglang.kernels.ops.speculative.dspark.dspark_accept import (
            accept_sampling_triton,
        )

        torch.manual_seed(seed)
        outs = accept_sampling_triton(
            candidates=candidates,
            draft_probs=draft_probs,
            sampling_info=sampling_info,
            draft_input=types.SimpleNamespace(
                max_top_k=top_k, uniform_top_k_value=top_k
            ),
            gamma=self.block - 1,
            verify_num_draft_tokens=self.block,
            **target,
        )
        probe = torch.rand(4, device=self.device)
        return [out.clone() for out in outs], probe

    def _check_accept(self, *, raw, full, draft, sampling_info, top_k, seed, msg):
        """Target probabilities and accept of the shard top-k against the dense
        ones; returns the dense num_correct_drafts."""
        from sglang.srt.speculative.dflash_utils import (
            build_speculative_verify_target_probs,
        )

        bs = raw.shape[0] // self.block
        target_topk = self._shard_topk(raw, sampling_info, top_k)
        probs = dict(
            sampling_info=sampling_info,
            draft_token_num=self.block,
            bs=bs,
            max_top_k=top_k,
            uniform_top_k_value=top_k,
        )
        dense_p = build_speculative_verify_target_probs(next_token_logits=full, **probs)
        shard_p = build_speculative_verify_target_probs(
            next_token_logits=None, target_topk=target_topk, **probs
        )
        nan = dense_p.isnan()
        self.assertTrue(torch.equal(shard_p.isnan(), nan), msg)
        self.assertTrue(_same_bits(shard_p[~nan], dense_p[~nan]), msg)

        candidates, q_ids, q_rows = draft
        draft_probs = torch.zeros((bs, self.block - 1, self.vocab), device=self.device)
        draft_probs.scatter_(-1, q_ids, q_rows)
        accept = dict(
            candidates=candidates,
            draft_probs=draft_probs,
            sampling_info=sampling_info,
            top_k=top_k,
            seed=seed,
        )
        dense, dense_probe = self._accept(target_logits=full, **accept)
        shard, shard_probe = self._accept(
            target_logits=None, target_topk=target_topk, **accept
        )
        for name, a, b in zip(
            ("num_correct_drafts", "bonus_tokens", "cap_trim_lens"), dense, shard
        ):
            self.assertEqual(a.dtype, b.dtype, f"{name}: {msg}")
            self.assertTrue(torch.equal(a, b), f"{name}: {msg}")
        # Same draws in the same order: the sampler's RNG stream continues.
        self.assertTrue(torch.equal(dense_probe, shard_probe), msg)
        return dense[0].tolist()

    def test_accept_on_the_shard_topk_is_the_dense_accept(self):
        gen = torch.Generator(device=self.device).manual_seed(37)
        seed = 1000
        for bs, top_k, temperature in self.accept_cases:
            sampling_info = self._sampling_info(bs, top_k, temperature)
            case = dict(sampling_info=sampling_info, top_k=top_k)
            for names, raw, _ in self._batches(bs, gen):
                full = self._dense_full_logits(raw)
                seed += 1
                self._check_accept(
                    raw=raw,
                    full=full,
                    draft=self._selector_draft(full, bs, gen),
                    seed=seed,
                    msg=f"bs {bs}, top_k {top_k}, T {temperature}, rows {names}",
                    **case,
                )
            # Both ends of the accept: no draft and every draft accepted.
            raw, full, draft, want_num_correct_drafts = self._peaked_draft(bs, gen)
            seed += 1
            num_correct_drafts = self._check_accept(
                raw=raw,
                full=full,
                draft=draft,
                seed=seed,
                msg=f"bs {bs}, top_k {top_k}, T {temperature}, peaked rows",
                **case,
            )
            self.assertEqual(num_correct_drafts, want_num_correct_drafts)

    def test_startup_check_opens_the_path_at_every_verify_row_count(self):
        """The path stays shut until prewarm has compared it with the dense top-k;
        on this device they must agree at every row count of up to 64 requests."""
        from sglang.srt.speculative import dflash_sparse_verify as sparse_mod

        info = self._sampling_info(2, self.k, 1.0)
        block, most = self.block, self.server_batch_size
        shut = sparse_mod.DFlashShardTopK(
            softcap=self.softcap, vocab_size=self.vocab, tp_size=self.world
        )
        self.assertFalse(self._eligible(shut, info, self.k, 2 * block))
        shard_topk = self._prewarmed(self.world, most)
        not_opened = [
            bs
            for bs in range(1, most + 1)
            if not self._eligible(shard_topk, info, self.k, bs * block)
        ]
        self.assertEqual(not_opened, [], "requests whose row count stayed shut")
        self.assertFalse(self._eligible(shard_topk, info, self.k, (most + 1) * block))
        self.assertFalse(self._eligible(shard_topk, info, self.k, 1))


if __name__ == "__main__":
    unittest.main()
