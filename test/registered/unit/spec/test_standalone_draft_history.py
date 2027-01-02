"""The STANDALONE draft is a plain language model: before every round its KV must
hold token i of the request in slot i, from the first prompt token to the bonus
token, and every slot it writes must be allocated to the request."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.runtime_context import get_schedule, get_spec, reset_context
from sglang.srt.speculative import eagle_utils
from sglang.srt.speculative.standalone_utils import (
    decode_batch_past_bonus,
    prefill_batch_with_bonus,
    reserve_prefill_bonus_slots,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import setup_allocator_context

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_NUM_STEPS = 3
_NUM_DRAFT_TOKENS = _NUM_STEPS + 1
_REJECT = -1


class _Kv(SimpleNamespace):
    def allocate_spec_decode(self, end):
        self.kv_allocated_len = max(self.kv_allocated_len, end)


class _DraftKV:
    """Request rows over slots handed out once each (0: not allocated), and the
    token the draft last wrote into each slot."""

    def __init__(self, num_rows: int):
        self.req_to_token = torch.zeros((num_rows, 128), dtype=torch.int32)
        self.num_slots = 0
        self.tokens = {}

    def alloc(self, _tree_cache, _pool, *, reqs, cur_kv_lens_cpu, nxt_kv_lens_cpu, **_):
        lens = zip(cur_kv_lens_cpu.tolist(), nxt_kv_lens_cpu.tolist(), strict=True)
        for row, (start, end) in enumerate(lens):
            slots = torch.arange(self.num_slots, self.num_slots + end - start) + 1
            self.req_to_token[row, start:end] = slots
            self.num_slots += end - start
            reqs[row].kv.allocate_spec_decode(end)

    def write(self, slots, tokens):
        assert (slots > 0).all(), "the draft writes a slot that is not allocated"
        self.tokens.update(zip(slots.tolist(), tokens.tolist(), strict=True))

    def read(self, row: int, length: int) -> list:
        return [self.tokens.get(s) for s in self.req_to_token[row, :length].tolist()]


class TestStandaloneDraftHistory(CustomTestCase):
    def setUp(self):
        super().setUp()
        setup_allocator_context()
        self.addCleanup(reset_context)
        self.enterContext(
            get_spec().override(
                speculative_algorithm="STANDALONE",
                speculative_num_steps=_NUM_STEPS,
                speculative_eagle_topk=1,
                speculative_num_draft_tokens=_NUM_DRAFT_TOKENS,
            )
        )

    def _new_batch(self, prompts, *, page_size, chunked):
        """A prefill batch as ScheduleBatch.prepare_for_extend leaves it before the
        bonus slots; the prompt in row ``chunked`` continues in a later batch."""
        lens = [len(prompt) for prompt in prompts]
        draft_kv = _DraftKV(len(prompts))
        reqs = [
            SimpleNamespace(
                kv=_Kv(kv_allocated_len=0, kv_committed_len=n), decode_batch_idx=0
            )
            for n in lens
        ]
        draft_kv.alloc(
            None,
            None,
            reqs=reqs,
            cur_kv_lens_cpu=torch.zeros(len(lens), dtype=torch.int32),
            nxt_kv_lens_cpu=torch.tensor(lens),
        )
        rows = draft_kv.req_to_token
        return draft_kv, SimpleNamespace(
            reqs=reqs,
            chunked_req=None if chunked is None else reqs[chunked],
            tree_cache=None,
            token_to_kv_pool_allocator=SimpleNamespace(page_size=page_size),
            req_to_token_pool=draft_kv,
            req_pool_indices=torch.arange(len(prompts)),
            seq_lens=torch.tensor(lens),
            seq_lens_cpu=torch.tensor(lens),
            seq_lens_sum=sum(lens),
            input_ids=torch.tensor(sum(prompts, [])),
            out_cache_loc=torch.cat([rows[i, :n] for i, n in enumerate(lens)]),
            extend_lens=lens,
            extend_num_tokens=sum(lens),
            global_num_tokens=None,
            draft_global_num_tokens=None,
            maybe_evict_swa=lambda: None,
            device="cpu",
        )

    def _run(self, prompts, *, page_size, chunked, accept_lens):
        """One prefill, then one round per entry of ``accept_lens``. After each
        forward the draft's KV is compared with the tokens of the request."""
        draft_kv, batch = self._new_batch(prompts, page_size=page_size, chunked=chunked)
        histories = [list(prompt) for prompt in prompts]
        self.enterContext(get_schedule().override(page_size=page_size))
        self.enterContext(
            patch.object(eagle_utils, "alloc_for_spec_decode", draft_kv.alloc)
        )

        reserve_prefill_bonus_slots(batch)
        bonus_tokens = torch.tensor([900 + i for i in range(len(prompts))])
        draft_batch = prefill_batch_with_bonus(
            batch, bonus_tokens=bonus_tokens, req_to_token=draft_kv.req_to_token
        )
        draft_kv.write(draft_batch.out_cache_loc, draft_batch.input_ids)
        for row, history in enumerate(histories):
            if row != chunked:
                history.append(900 + row)
            self.assertEqual(draft_kv.read(row, len(history)), history)
        self.assertEqual(draft_batch.seq_lens.tolist(), [len(h) for h in histories])
        self.assertEqual(len(draft_kv.tokens), sum(len(h) for h in histories))

        token = 1000
        for accepts in accept_lens:
            committed = batch.seq_lens.tolist()
            eagle_utils.eagle_prepare_for_decode(batch)
            verified = torch.full((len(prompts), _NUM_DRAFT_TOKENS), _REJECT)
            for row, num_accept_tokens in enumerate(accepts):
                accept_tokens = list(range(token, token + num_accept_tokens))
                verified[row, :num_accept_tokens] = torch.tensor(accept_tokens)
                histories[row] += accept_tokens
                token += num_accept_tokens
            start = decode_batch_past_bonus(batch).seq_lens
            columns = start[:, None] + torch.arange(_NUM_DRAFT_TOKENS)
            slots = draft_kv.req_to_token[batch.req_pool_indices[:, None], columns]
            draft_kv.write(slots.flatten(), verified.flatten())
            batch.seq_lens = batch.seq_lens + torch.tensor(accepts)
            batch.seq_lens_cpu = batch.seq_lens.clone()
            for row, history in enumerate(histories):
                # Overlap: allocation follows the length of the round before.
                batch.reqs[row].kv.kv_committed_len = committed[row]
                self.assertEqual(draft_kv.read(row, len(history)), history)

    def test_draft_kv_holds_the_whole_request(self):
        prompts = [[2, 11, 12, 13], [2, 21, 22]]
        # Row 0 accepts every draft, the most a request can outrun its allocation.
        rounds = ([4, 1], [4, 4], [4, 2], [4, 3])
        for page_size in (1, 4):
            with self.subTest(page_size=page_size):
                self._run(
                    prompts, page_size=page_size, chunked=None, accept_lens=rounds
                )
        with self.subTest("the second prompt continues in a later batch"):
            self._run(prompts, page_size=1, chunked=1, accept_lens=())


if __name__ == "__main__":
    unittest.main()
