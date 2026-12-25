"""Multi-layer EAGLE's draft step k writes row p from the token at p + k + 1.
The last k committed rows of each window it writes from its own guesses, and
no later forward writes them again. Their labels record the token as unknown,
so the token check skips them and compares every other row's token."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.kv_canary.consts import UNKNOWN_TOKEN
from sglang.srt.kv_canary.api import _attach_to_model_runner
from sglang.srt.kv_canary.config import CanaryMode
from sglang.srt.kv_canary.draft_guesses import label_tokens
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kv_canary.fixtures import (
    bind_iteration,
    make_band,
    make_req_to_token_pool,
)
from sglang.test.kv_canary.runner_test_base import make_config, make_manager
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="extra-a", runner_config="1-gpu-small")

_U = UNKNOWN_TOKEN


def _extend(*, prefix: int, lens: list[int], known: list[int]):
    positions = torch.cat([torch.arange(prefix, prefix + n) for n in lens])
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        extend_prefix_lens=torch.tensor([prefix] * len(lens)),
        extend_seq_lens=torch.tensor(lens),
        req_all_ids_lens=torch.tensor(known),
    ), positions


class TestLabelTokens(CustomTestCase):
    """Step 1 (row p reads the token at p + 2)."""

    def _labels(self, forward_batch, positions, num_draft_tokens=4):
        ids = torch.arange(100, 100 + positions.shape[0])
        return label_tokens(
            ids,
            positions,
            forward_batch=forward_batch,
            token_offset=2,
            num_draft_tokens=num_draft_tokens,
        ).tolist()

    def test_a_whole_prompt_knows_the_sample_and_guesses_past_it(self):
        # Six prompt tokens and the target's sample at position 6 are known.
        batch, positions = _extend(prefix=0, lens=[6], known=[6])
        self.assertEqual(self._labels(batch, positions), [100, 101, 102, 103, 104, _U])

    def test_a_non_final_chunk_knows_the_prompt_past_it(self):
        batch, positions = _extend(prefix=0, lens=[6], known=[20])
        self.assertEqual(self._labels(batch, positions), list(range(100, 106)))

    def test_a_chunk_near_the_prompt_s_end_does_not_know_its_sample(self):
        # A non-final chunk ending one token before the prompt does: position 7
        # lies past the prompt, and the chunk's sample is no token.
        batch, positions = _extend(prefix=0, lens=[6], known=[7])
        self.assertEqual(self._labels(batch, positions), [100, 101, 102, 103, 104, _U])

    def test_a_draft_extend_knows_the_accepted_tokens(self):
        # Windows of four rows past 100 and 50; two and four tokens accepted.
        positions = torch.tensor([100, 101, 102, 103, 50, 51, 52, 53])
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            seq_lens=torch.tensor([104, 54]),
            spec_info=SimpleNamespace(num_accept_tokens=torch.tensor([2, 4])),
        )
        self.assertEqual(
            self._labels(batch, positions),
            [100, _U, _U, _U, 104, 105, 106, _U],
        )

    def test_another_forward_knows_none_of_its_rows(self):
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        self.assertEqual(self._labels(batch, torch.tensor([7, 9])), [_U, _U])


class _Model:
    def forward(self, input_ids, positions, forward_batch):
        return SimpleNamespace(auxiliary_device_output=None)


_ROW = 1
_SLOTS = (5, 6, 7, 8, 9, 10, 11)
# The request's tokens: a six-token prompt, then the sample and two decoded.
_TOKENS = (11, 12, 13, 14, 15, 16, 17, 18, 19)
_GUESS = 99


@unittest.skipUnless(torch.cuda.is_available(), "real canary kernels")
class _OnRealKernels(CustomTestCase):
    """A manager on real kernels, wired as install_canary wires it, over one
    band whose row p holds the token at p + OFFSET."""

    OFFSET = 0

    def setUp(self) -> None:
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        device = torch.device("cuda")
        self.band = make_band(
            device=device, num_slots=16, kv_token_id_vs_position_offset=self.OFFSET
        )
        self.pool = make_req_to_token_pool(device=device, max_reqs=4, max_seq_len=8)
        self.pool.req_to_token[_ROW, : len(_SLOTS)] = torch.tensor(
            _SLOTS, dtype=torch.int32
        )
        self.manager = make_manager(
            device=device,
            config=make_config(mode=CanaryMode.LOG, enable_verify_token_assert=True),
            group=self.band,
            req_pool=self.pool,
        )
        self.model_runner = SimpleNamespace(
            model=_Model(),
            capture_head_hooks=[],
            canary_manager=self.manager,
            shared_read_done_event=None,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            attn_backend=None,
            kv_offload_fenced_on_forward_stream=False,
        )
        _attach_to_model_runner(model_runner=self.model_runner, manager=self.manager)

    def _forward(self, *, prefix: int, input_ids, num_known: int, tokens=_TOKENS):
        """One extend of the request, whose known tokens are ``tokens``'s first
        ``num_known``; returns the violations it reported."""
        device = torch.device("cuda")
        n = len(input_ids)
        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.tensor(input_ids, dtype=torch.int64, device=device),
            req_pool_indices=torch.tensor([_ROW], dtype=torch.int64, device=device),
            seq_lens=torch.tensor([prefix + n], device=device),
            out_cache_loc=torch.tensor(
                _SLOTS[prefix : prefix + n], dtype=torch.int64, device=device
            ),
            seq_lens_sum=prefix + n,
            positions=torch.arange(
                prefix, prefix + n, dtype=torch.int64, device=device
            ),
            extend_prefix_lens=torch.tensor([prefix], device=device),
            extend_seq_lens=torch.tensor([n], device=device),
            global_num_token_non_padded_cpu=n,
            req_all_ids_flat=torch.tensor(tokens[:num_known], dtype=torch.int64),
            req_all_ids_lens=torch.tensor([num_known], dtype=torch.int64),
        )
        bind_iteration(batch, self.pool.req_to_token)
        violations = self.manager._device_state.violation_log.violation_write_index
        before = int(violations.item())
        with (
            self.manager.with_ops_outside_graph(
                single_forward_indices=[0], maybe_inaccurate_forward_batch=batch
            ),
            self.manager.with_active_single_forward_manager(0),
        ):
            self.model_runner.model.forward(batch.input_ids, batch.positions, batch)
        torch.cuda.synchronize()
        return int(violations.item()) - before

    def _label_token(self, slot: int) -> int:
        return int(self.band.labels.view(torch.int64)[slot, 0].item())


class TestTheTargetsTokenCheck(_OnRealKernels):
    """A target labels no guesses, so none of its rows skips the token check."""

    def test_a_known_row_whose_label_says_unknown_is_reported(self):
        self.assertEqual(
            self._forward(prefix=0, input_ids=list(_TOKENS[:6]), num_known=6), 0
        )
        # The last row's label loses its token and nothing else: its KV,
        # position and predecessor's hash are intact, so only the token check
        # can see it, and the next forward reads the row.
        self.band.labels.view(torch.int64)[_SLOTS[5], 0] = UNKNOWN_TOKEN
        self.assertGreater(
            self._forward(prefix=6, input_ids=[_TOKENS[6]], num_known=7), 0
        )


class TestTheTokenCheckOfALaterDraftStep(_OnRealKernels):
    """A step-1 draft manager: its prefill's last row holds the draft's guess, a
    later forward reads every row of the prefix."""

    OFFSET = 2

    def _prefill(self) -> None:
        # Row p reads token p + 2: the prompt's, the sample at 6, then a guess.
        self.assertEqual(
            self._forward(prefix=0, input_ids=[*_TOKENS[2:7], _GUESS], num_known=6), 0
        )

    def test_the_guess_is_recorded_unknown_and_skipped(self):
        self._prefill()
        self.assertEqual(
            [self._label_token(slot) for slot in _SLOTS[:6]],
            [*_TOKENS[2:7], UNKNOWN_TOKEN],
        )
        # Position 7's token is known now, and is not the guess.
        self.assertEqual(
            self._forward(prefix=6, input_ids=[_TOKENS[8]], num_known=9), 0
        )

    def test_a_wrong_interior_token_is_reported(self):
        """Row 2 holds token 4's KV; the request now says token 4 is another."""
        self._prefill()
        tokens = list(_TOKENS)
        tokens[4] = 42
        self.assertGreater(
            self._forward(
                prefix=6, input_ids=[_TOKENS[8]], num_known=9, tokens=tuple(tokens)
            ),
            0,
        )


if __name__ == "__main__":
    unittest.main()
