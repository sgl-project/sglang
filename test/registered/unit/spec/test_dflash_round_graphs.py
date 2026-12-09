"""The DFLASH round's accept and KDA commit graphs (dflash_round_graphs.py) read
every per-round input from static buffers, keep the double-buffered accept
outputs, and capture the commit on null rows."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.speculative import dflash as dflash_ops
from sglang.srt.environ import envs
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.speculative import dflash_round_graphs
from sglang.srt.speculative.dflash_round_graphs import DFlashRoundGraphs
from sglang.srt.speculative.dflash_worker_v2 import AcceptCore, DFlashWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

BLOCK = 3
VOCAB = 7


class _ReplayGraph:
    """Stands in for a CUDA graph: a replay reruns the captured function, which
    reads the static buffers it closed over, as a graph's kernels would."""

    def __init__(self, fn):
        self.fn = fn
        self.replays = 0

    def replay(self):
        self.replays += 1
        self.fn()


@contextmanager
def _fake_cuda(captures):
    def capture(self, fn, pool, *, warmup):
        if warmup:
            fn()
        out = fn()  # the capture itself: its outputs are the graph's outputs
        captures.append((fn, pool, warmup))
        self.num_captures += 1
        return _ReplayGraph(fn), out

    stream = SimpleNamespace(wait_stream=lambda other: None)
    with (
        patch.object(DFlashRoundGraphs, "_capture", capture),
        patch.object(torch.cuda, "graph_pool_handle", object),
        patch.object(torch.cuda, "Stream", lambda device: stream),
    ):
        yield


def _worker():
    worker = object.__new__(DFlashWorkerV2)
    worker.device = "cpu"
    worker.block_size = BLOCK
    worker._accept_bonus_buffer_cap = 0
    worker._accept_bonus_buffer_slot = 0
    worker._selector_sample = None
    worker._draft_probs_buf = None
    worker._target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(attn_backend=SimpleNamespace(), model=None)
    )
    return worker


class TestAcceptGraph(CustomTestCase):
    def _core(self, worker, calls):
        """A stand-in accept: greedy over the logits, with a fresh bonus tensor
        as the sampled accept returns; writes the slot buffers like the real one."""

        def core(
            *,
            candidates,
            next_token_logits,
            sampling_info,
            draft_input,
            prefix_lens,
            bs,
            target_predict,
            selector_sample,
        ):
            calls.append(bs)
            num_correct_drafts, accept_lens, _, accept_tokens, new_seq_lens = (
                worker._next_accept_bonus_buffers(bs)
            )
            pred = next_token_logits.view(bs, BLOCK, -1).argmax(-1)
            match = (candidates[:, 1:] == pred[:, :-1]).int().cumprod(-1)
            num_correct_drafts.copy_(match.sum(-1))
            accept_lens.copy_(num_correct_drafts + 1)
            bonus = pred.gather(1, num_correct_drafts.long()[:, None]).squeeze(1)
            # The temperature reaches the graph through its static copy.
            bonus = bonus + (sampling_info.temperatures.view(-1) * 100).long()
            accept_tokens.copy_(candidates)
            new_seq_lens.copy_(prefix_lens + accept_lens)
            return AcceptCore(
                num_correct_drafts=num_correct_drafts,
                accept_lens=accept_lens,
                bonus_tokens=bonus,
                accept_tokens=accept_tokens,
                new_seq_lens=new_seq_lens,
                cap_trim_lens=None,
                target_predict=None,
            )

        return core

    def _round(self, graphs, worker, *, candidates, logits, temps, prefix):
        bs = candidates.shape[0]
        static_logits = graphs.static_logits(bs * BLOCK, VOCAB)
        static_logits.copy_(logits)
        return graphs.accept(
            candidates=candidates,
            next_token_logits=static_logits,
            sampling_info=SimpleNamespace(
                facts=SimpleNamespace(
                    all_greedy=False,
                    need_top_k=False,
                    need_top_p=True,
                    need_min_p=False,
                ),
                sampling_seeds=None,
                temperatures=temps,
                top_ps=torch.full((bs,), 0.95),
                top_ks=None,
                min_ps=None,
            ),
            draft_input=SimpleNamespace(max_top_k=None, uniform_top_k_value=None),
            prefix_lens=prefix,
            bs=bs,
            target_predict=None,
        )

    def _expected(self, *, candidates, logits, temps, prefix):
        bs = candidates.shape[0]
        pred = logits.view(bs, BLOCK, -1).argmax(-1)
        match = (candidates[:, 1:] == pred[:, :-1]).int().cumprod(-1)
        accept = match.sum(-1)
        bonus = pred.gather(1, accept[:, None]).squeeze(1)
        bonus = bonus + (temps.view(-1) * 100).long()
        return accept + 1, bonus, prefix + accept + 1

    def test_replays_read_this_rounds_inputs_and_keep_the_slots(self):
        worker = _worker()
        calls, captures = [], []
        candidate_buf = torch.zeros((4, BLOCK), dtype=torch.int64)
        gen = torch.Generator().manual_seed(0)
        with (
            _fake_cuda(captures),
            patch.object(worker, "_accept_block_core", self._core(worker, calls)),
        ):
            graphs = DFlashRoundGraphs(worker, max_bs=4)
            worker._ensure_accept_bonus_buffers(4)
            outputs = []
            for step in range(6):
                bs = 2 if step < 4 else 3
                candidates = candidate_buf[:bs]
                candidates.copy_(torch.randint(0, VOCAB, (bs, BLOCK), generator=gen))
                logits = torch.randn((bs * BLOCK, VOCAB), generator=gen)
                temps = torch.rand((bs, 1), generator=gen)
                prefix = torch.randint(10, 100, (bs,), generator=gen)
                slot = worker._accept_bonus_buffer_slot
                out = self._round(
                    graphs,
                    worker,
                    candidates=candidates,
                    logits=logits,
                    temps=temps,
                    prefix=prefix,
                )
                commit, bonus, new_seq = self._expected(
                    candidates=candidates, logits=logits, temps=temps, prefix=prefix
                )
                torch.testing.assert_close(out[1], commit.int())
                torch.testing.assert_close(out[2], bonus)
                torch.testing.assert_close(out[4], new_seq)
                # The outputs that leave the round are this slot's buffers.
                self.assertEqual(
                    out[2].data_ptr(), worker._bonus_tokens_bufs[slot].data_ptr()
                )
                self.assertEqual(
                    out[1].data_ptr(), worker._accept_lens_bufs[slot].data_ptr()
                )
                self.assertEqual(worker._accept_bonus_buffer_slot, 1 - slot)
                outputs.append((slot, out[2].clone()))
            # One graph per (batch size, slot): bs 2 in both slots, then bs 3.
            self.assertEqual(len(captures), 4)
            self.assertTrue(all(warmup for _, _, warmup in captures))
            # The other slot's outputs survive the next round's replay.
            slot, bonus = outputs[-2]
            torch.testing.assert_close(worker._bonus_tokens_bufs[slot][:3], bonus)

    def test_selector_samples_at_new_addresses_reuse_the_graph(self):
        """Eager selector paths allocate a new sample every round: the graph must
        read it through a static copy, not be captured again per address."""
        worker = _worker()
        captures, samples = [], []

        def core(*, candidates, prefix_lens, bs, selector_sample, **_):
            # The graph hands the accept its static copy of the sample.
            candidate_ids, q_rows = selector_sample
            num_correct, accept_lens, _, accept_tokens, new_seq_lens = (
                worker._next_accept_bonus_buffers(bs)
            )
            num_correct.copy_(candidate_ids[:, 0, 0])
            accept_lens.copy_(num_correct + 1)
            bonus = (q_rows[:, 0, 0] * 100).long()
            accept_tokens.copy_(candidates)
            new_seq_lens.copy_(prefix_lens + accept_lens)
            return AcceptCore(
                num_correct_drafts=num_correct,
                accept_lens=accept_lens,
                bonus_tokens=bonus,
                accept_tokens=accept_tokens,
                new_seq_lens=new_seq_lens,
                cap_trim_lens=None,
                target_predict=None,
            )

        gen = torch.Generator().manual_seed(1)
        with (
            _fake_cuda(captures),
            patch.object(worker, "_accept_block_core", core),
        ):
            graphs = DFlashRoundGraphs(worker, max_bs=2)
            worker._ensure_accept_bonus_buffers(2)
            candidates = torch.zeros((2, BLOCK), dtype=torch.int64)
            for _ in range(4):
                sample = (
                    torch.randint(0, BLOCK - 1, (2, BLOCK - 1, 2), generator=gen),
                    torch.rand((2, BLOCK - 1, 2), generator=gen),
                )
                samples.append(sample)  # alive, so every round has a new address
                worker._selector_sample = sample
                out = self._round(
                    graphs,
                    worker,
                    candidates=candidates,
                    logits=torch.randn((2 * BLOCK, VOCAB), generator=gen),
                    temps=torch.rand((2, 1), generator=gen),
                    prefix=torch.zeros(2, dtype=torch.int64),
                )
                torch.testing.assert_close(out[1], (sample[0][:, 0, 0] + 1).int())
                torch.testing.assert_close(out[2], (sample[1][:, 0, 0] * 100).long())
                self.assertIs(worker._selector_sample, sample)
        # One graph per accept slot.
        self.assertEqual(len(captures), 2)

    def test_failed_capture_raises_only_when_strict(self):
        """Outside CI a failed capture turns the graphs off and the round runs
        eagerly; in CI (strict) it raises, so a broken capture cannot pass a
        server test on the eager fallback."""

        def capture(self, fn, pool, *, warmup):
            raise RuntimeError("capture failed")

        for strict in (True, False):
            worker = _worker()
            with (
                _fake_cuda([]),
                patch.object(DFlashRoundGraphs, "_capture", capture),
            ):
                graphs = DFlashRoundGraphs(worker, max_bs=2, strict=strict)
                worker._ensure_accept_bonus_buffers(2)
                run = lambda: self._round(
                    graphs,
                    worker,
                    candidates=torch.zeros((2, BLOCK), dtype=torch.int64),
                    logits=torch.zeros((2 * BLOCK, VOCAB)),
                    temps=torch.ones((2, 1)),
                    prefix=torch.zeros(2, dtype=torch.int64),
                )
                if strict:
                    with self.assertRaisesRegex(RuntimeError, "accept capture"):
                        run()
                else:
                    self.assertIsNone(run())
                    self.assertFalse(graphs.enabled)

    def test_unservable_rounds_return_none(self):
        worker = _worker()
        with _fake_cuda([]):
            graphs = DFlashRoundGraphs(worker, max_bs=2)
            worker._ensure_accept_bonus_buffers(2)
            logits = graphs.static_logits(3 * BLOCK, VOCAB)
            kwargs = dict(
                next_token_logits=logits,
                sampling_info=None,
                draft_input=None,
                target_predict=None,
            )
            # Past the largest graph batch.
            self.assertIsNone(
                graphs.accept(
                    candidates=torch.zeros((3, BLOCK), dtype=torch.int64),
                    prefix_lens=torch.zeros(3, dtype=torch.int64),
                    bs=3,
                    **kwargs,
                )
            )
            # Non-fp32 logits.
            kwargs["next_token_logits"] = logits[: 2 * BLOCK].half()
            self.assertIsNone(
                graphs.accept(
                    candidates=torch.zeros((2, BLOCK), dtype=torch.int64),
                    prefix_lens=torch.zeros(2, dtype=torch.int64),
                    bs=2,
                    **kwargs,
                )
            )
            # Logits outside the static buffer (a sampling stage that returns new
            # logits): a graph keyed on their address would be captured again on
            # every round.
            kwargs["next_token_logits"] = logits[: 2 * BLOCK].clone()
            self.assertIsNone(
                graphs.accept(
                    candidates=torch.zeros((2, BLOCK), dtype=torch.int64),
                    prefix_lens=torch.zeros(2, dtype=torch.int64),
                    bs=2,
                    **kwargs,
                )
            )
        self.assertEqual(worker._accept_bonus_buffer_slot, 0)


class TestCommitGraph(CustomTestCase):
    SLOTS = 8

    def _setup(self):
        worker = _worker()
        state = torch.zeros(self.SLOTS, dtype=torch.int64)
        tracked = torch.zeros(self.SLOTS, dtype=torch.int64)
        folds = []

        def fold(
            *,
            last_correct_step_indices,
            mamba_track_indices,
            mamba_steps_to_track,
            model,
            req_pool_indices,
            state_slots,
        ):
            # Not idempotent, like the ReplaySSM fold: each call adds the
            # accepted steps; slot -1 and step -1 are skipped.
            folds.append(state_slots.working.clone())
            for i, slot in enumerate(state_slots.working.tolist()):
                if slot < 0 or last_correct_step_indices[i] < 0:
                    continue
                state[slot] += last_correct_step_indices[i] + 1
                step = int(mamba_steps_to_track[i])
                track = int(state_slots.track[i])
                if step >= 0 and track >= 0:
                    tracked[track] = 1000 * slot + step

        metadata = SimpleNamespace(
            mamba_cache_indices=torch.arange(4, dtype=torch.int64) + 2,
            mamba_track_indices=torch.arange(4, dtype=torch.int64) + 5,
            replayssm_ring_indices=None,
        )

        def forward_state_slots(n, track_ids):
            from sglang.srt.layers.attention.mamba.mamba2_metadata import (
                ForwardStateSlots,
            )

            return ForwardStateSlots(
                metadata.mamba_cache_indices[:n],
                None if track_ids is None else metadata.mamba_track_indices[:n],
                None,
            )

        backend = object.__new__(HybridLinearAttnBackend)
        backend.update_mamba_state_after_mtp_verify = fold
        backend.forward_state_slots = forward_state_slots
        backend.linear_attn_backend = SimpleNamespace(
            state_pool=SimpleNamespace(replayssm_is_kda=True)
        )
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=backend, model=None)
        )
        return worker, state, tracked, folds, metadata

    @staticmethod
    def _prepare(prefix, commit, last, steps, interval, has_track):
        last.copy_(commit.long() - 1)
        post = prefix + commit
        crossed = prefix // interval != post // interval
        step = torch.clamp(post // interval * interval - prefix - 1, min=0)
        steps.copy_(torch.where(crossed & (step < commit), step, -1))

    def test_null_row_capture_then_one_fold_per_round(self):
        worker, state, tracked, folds, metadata = self._setup()
        batch = SimpleNamespace(
            mamba_track_indices=torch.zeros(2),
            req_pool_indices=torch.tensor([0, 1]),
            tree_cache=SimpleNamespace(page_size=4),
        )
        captures = []
        with (
            _fake_cuda(captures),
            patch.object(dflash_ops, "_prepare_dflash_mamba_commit", self._prepare),
            patch("sglang.srt.runtime_context.mamba_track_grid", lambda page: 4),
        ):
            graphs = DFlashRoundGraphs(worker, max_bs=4)
            for step, (seq_lens, commit) in enumerate(
                (([6, 9], [3, 1]), ([9, 10], [2, 2]), ([13, 12], [1, 3]))
            ):
                pre = graphs.stash_pre_verify(torch.tensor(seq_lens))
                served = graphs.kda_commit(
                    batch=batch,
                    seq_lens_pre_verify=pre,
                    commit_lens=torch.tensor(commit, dtype=torch.int32),
                )
                self.assertTrue(served)
            # Captured once: the warm-up and the capture ran on null rows.
            self.assertEqual(len(captures), 1)
            self.assertEqual([f.tolist() for f in folds[:2]], [[-1, -1], [-1, -1]])
            # Then one fold per round on the round's own slots.
            self.assertEqual([f.tolist() for f in folds[2:]], [[2, 3]] * 3)
            # Slot 2 committed 3 + 2 + 1 steps, slot 3 committed 1 + 2 + 3.
            self.assertEqual(state[2].item(), 6)
            self.assertEqual(state[3].item(), 6)
            self.assertTrue(torch.all(state[[0, 1, 4, 5, 6, 7]] == 0))
            # Round 1: slot 2 crossed 8 (6 + 3) at step 1, from the live prefix
            # the capture's null rows must not have overwritten.
            self.assertEqual(tracked[5].item(), 2001)

    def test_other_commits_run_eagerly(self):
        worker, *_ = self._setup()
        backend = worker._target_worker.model_runner.attn_backend
        backend.linear_attn_backend.state_pool.replayssm_is_kda = False
        with _fake_cuda([]):
            graphs = DFlashRoundGraphs(worker, max_bs=4)
            self.assertFalse(
                graphs.kda_commit(
                    batch=SimpleNamespace(
                        mamba_track_indices=None,
                        req_pool_indices=torch.tensor([0]),
                        tree_cache=SimpleNamespace(page_size=4),
                    ),
                    seq_lens_pre_verify=torch.tensor([3]),
                    commit_lens=torch.tensor([1], dtype=torch.int32),
                )
            )


class TestRoundGraphSwitch(CustomTestCase):
    _AUX = (
        envs.SGLANG_OPT_DFLASH_AUX_GRAPH,
        envs.SGLANG_OPT_DFLASH_AUX_OVERLAP,
        envs.SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY,
    )

    def test_off_by_default_and_one_switch_turns_on_the_aux_defaults(self):
        with envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION.override(False):
            self.assertFalse(envs.SGLANG_OPT_DFLASH_ROUND_GRAPH.get())
            self.assertFalse(any(flag.get() for flag in self._AUX))
            with envs.SGLANG_OPT_DFLASH_ROUND_GRAPH.override(True):
                self.assertTrue(all(flag.get() for flag in self._AUX))
                # An explicit setting still wins.
                with envs.SGLANG_OPT_DFLASH_AUX_OVERLAP.override(False):
                    self.assertFalse(envs.SGLANG_OPT_DFLASH_AUX_OVERLAP.get())
        with envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION.override(True):
            self.assertTrue(envs.SGLANG_OPT_DFLASH_ROUND_GRAPH.get())
            self.assertTrue(all(flag.get() for flag in self._AUX))


class TestCopyIntoStatic(CustomTestCase):
    def test_skips_aliases_and_copies_the_rest(self):
        alias = torch.zeros(4)
        small = [torch.zeros(3), torch.zeros(5)]
        small_src = [torch.arange(3.0), torch.arange(5.0)]
        large, large_src = torch.zeros(10000), torch.arange(10000.0)
        batched = []

        def try_small_copy(dsts, srcs):
            batched.append([d.data_ptr() for d in dsts])
            return False  # the per-pair fallback copies them

        with patch.object(dflash_round_graphs, "try_small_copy", try_small_copy):
            dflash_round_graphs.copy_into_static(
                [alias, *small, large], [alias, *small_src, large_src]
            )
        # One batched launch for the small pairs; the alias is not in it.
        self.assertEqual(batched, [[d.data_ptr() for d in small]])
        for dst, src in zip([*small, large], [*small_src, large_src]):
            torch.testing.assert_close(dst, src)


if __name__ == "__main__":
    unittest.main()
