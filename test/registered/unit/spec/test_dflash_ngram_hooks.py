"""The DFLASH worker's n-gram draft hooks: when the drafts object is built, and
what each hook hands it."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

from sglang.srt.speculative import dflash_worker_v2
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2


class _Recorder:
    def __init__(self):
        self.calls = []

    def note_prefill(self, reqs, next_token_ids):
        self.calls.append(("note_prefill", reqs, next_token_ids))

    def propose(self, req_pool_indices, prefix_lens, draft_tokens, replace=True):
        self.calls.append(("propose", req_pool_indices, prefix_lens, replace))

    def note_commit(self, out_tokens, commit_lens):
        self.calls.append(("note_commit", out_tokens, commit_lens))


def _worker(**attrs) -> DFlashWorkerV2:
    # skip __init__: only the attributes the hooks read are set
    worker = object.__new__(DFlashWorkerV2)
    for name, value in attrs.items():
        setattr(worker, name, value)
    return worker


def _batch(all_greedy=True, has_grammar=False, sampling_info=True):
    info = SimpleNamespace(facts=SimpleNamespace(all_greedy=all_greedy))
    return SimpleNamespace(
        reqs=["r0", "r1"],
        req_pool_indices=torch.tensor([3, 5]),
        sampling_info=info if sampling_info else None,
        has_grammar=has_grammar,
    )


class TestDFlashNgramHooks(CustomTestCase):
    def _alloc(self, hosts_draft: bool):
        built = []

        def build(**kwargs):
            built.append(kwargs)
            return "drafts"

        worker = _worker(
            _hosts_draft=hosts_draft,
            _draft_worker=SimpleNamespace(alloc_memory_pool=lambda **kwargs: None),
            draft_parallel_layout=None,
            use_compact_draft_cache=False,
            block_size=8,
            device="cuda:0",
            model_runner=SimpleNamespace(
                req_to_token_pool=SimpleNamespace(req_to_token=torch.empty(33, 4))
            ),
        )
        spec = SimpleNamespace(speculative_dflash_draft_kv_ring=False)
        with (
            patch.object(dflash_worker_v2, "build_prompt_lookup", build),
            patch.object(dflash_worker_v2, "draft_tp_context", lambda _: nullcontext()),
            patch.object(dflash_worker_v2, "get_spec", lambda: spec),
        ):
            worker.alloc_memory_pool()
        return worker, built

    def test_built_once_per_hosting_worker_with_the_target_slot_count(self):
        worker, built = self._alloc(hosts_draft=True)
        self.assertEqual(worker._ngram_drafts, "drafts")
        self.assertEqual(built, [dict(block_size=8, num_slots=33, device="cuda:0")])

    def test_worker_without_the_draft_builds_nothing(self):
        worker, built = self._alloc(hosts_draft=False)
        self.assertIsNone(worker._ngram_drafts)
        self.assertEqual(built, [])

    def test_hooks_are_no_ops_when_switched_off(self):
        worker = _worker(_ngram_drafts=None)
        worker._ngram_note_prefill(_batch(), torch.tensor([1, 2]))
        worker._ngram_propose(_batch(), torch.tensor([9, 9]), torch.zeros(2, 8))
        worker._ngram_note_commit(torch.zeros(2, 8), torch.tensor([1, 1]))

    def test_propose_replaces_only_on_greedy_grammar_free_batches(self):
        for kwargs, replace in (
            (dict(), True),
            (dict(sampling_info=False), True),
            (dict(all_greedy=False), False),
            (dict(has_grammar=True), False),
            (dict(all_greedy=False, has_grammar=True), False),
        ):
            with self.subTest(**kwargs):
                drafts = _Recorder()
                worker = _worker(_ngram_drafts=drafts)
                batch, prefix = _batch(**kwargs), torch.tensor([9, 9])
                worker._ngram_propose(batch, prefix, torch.zeros(2, 8))
                ((name, slots, lens, got),) = drafts.calls
                self.assertEqual(name, "propose")
                self.assertIs(slots, batch.req_pool_indices)
                self.assertIs(lens, prefix)
                self.assertEqual(got, replace)

    def test_prefill_and_commit_are_forwarded(self):
        drafts = _Recorder()
        worker = _worker(_ngram_drafts=drafts)
        batch, follow = _batch(), torch.tensor([1, 2])
        out, lens = torch.zeros(2, 8), torch.tensor([1, 1])
        worker._ngram_note_prefill(batch, follow)
        worker._ngram_note_commit(out, lens)
        self.assertEqual(
            [call[0] for call in drafts.calls], ["note_prefill", "note_commit"]
        )
        self.assertIs(drafts.calls[0][1], batch.reqs)
        self.assertIs(drafts.calls[0][2], follow)
        self.assertIs(drafts.calls[1][1], out)
        self.assertIs(drafts.calls[1][2], lens)


if __name__ == "__main__":
    unittest.main()
