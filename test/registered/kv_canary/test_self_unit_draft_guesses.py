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
        global_num_token_non_padded_cpu=sum(lens),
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
            spec_info=SimpleNamespace(
                num_accept_tokens=torch.tensor([2, 4]), num_tokens_per_req=4
            ),
        )
        self.assertEqual(
            self._labels(batch, positions),
            [100, _U, _U, _U, 104, 105, 106, _U],
        )

    def test_another_forward_knows_none_of_its_rows(self):
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        self.assertEqual(self._labels(batch, torch.tensor([7, 9])), [_U, _U])

    def test_dp_padded_extend_expands_live_rows_and_pads_tail_unknown(self):
        # 5 live tokens padded to 6 physical rows (attention DP padding).
        unpadded_batch, unpadded_pos = _extend(prefix=0, lens=[5], known=[5])
        expected_live = self._labels(unpadded_batch, unpadded_pos)
        self.assertEqual(expected_live, [100, 101, 102, 103, _U])

        padded_pos = torch.tensor([0, 1, 2, 3, 4, 0])
        padded_batch = unpadded_batch
        self.assertEqual(self._labels(padded_batch, padded_pos), [*expected_live, _U])

        # Extra padded dummy lane in extend_seq_lens beyond req_all_ids_lens.
        padded_lane_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_prefix_lens=torch.tensor([0, 0]),
            extend_seq_lens=torch.tensor([5, 1]),
            global_num_token_non_padded_cpu=5,
            req_all_ids_lens=torch.tensor([5]),
        )
        self.assertEqual(
            self._labels(padded_lane_batch, padded_pos), [*expected_live, _U]
        )

        # Idle DP rank: zero live requests with padded rows -> all UNKNOWN_TOKEN.
        idle_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_prefix_lens=torch.tensor([0]),
            extend_seq_lens=torch.tensor([2]),
            global_num_token_non_padded_cpu=0,
            req_all_ids_lens=torch.tensor([], dtype=torch.int64),
        )
        self.assertEqual(self._labels(idle_batch, torch.tensor([0, 0])), [_U, _U])

        # Never silently clamp if live extend_seq_lens exceeds input_ids rows.
        short_pos = torch.tensor([0, 1, 2, 3])
        with self.assertRaisesRegex(ValueError, "exceeds input rows"):
            self._labels(padded_batch, short_pos)

    def test_dp_padded_draft_extend_v2_pads_tail_unknown(self):
        # 1 live request + 1 DP padded dummy request, 4 rows per request.
        positions = torch.tensor([100, 101, 102, 103, 0, 0, 0, 0])
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            seq_lens=torch.tensor([104, 4]),
            spec_info=SimpleNamespace(
                num_accept_tokens=torch.tensor([2, 0]),
                num_tokens_per_req=4,
            ),
            _original_batch_size=1,
        )
        self.assertEqual(
            self._labels(batch, positions),
            [100, _U, _U, _U, _U, _U, _U, _U],
        )

    def test_draft_extend_v2_separates_tp_alignment_from_req_width(self):
        # 1. Two draft steps -> 3 tokens/req; ranks with 2 and 3 reqs, MAX_LEN,
        #    attn TP 2 -> 9 block rows align to 10 physical rows.
        for live_reqs in (2, 3):
            with self.subTest(case="tp2_10rows", live_reqs=live_reqs):
                pos = torch.tensor([6, 7, 8, 6, 7, 8, 6, 7, 8, 0])
                ids = torch.arange(1, 11)
                accepted = torch.tensor([3 if i < live_reqs else 0 for i in range(3)])
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.DRAFT_EXTEND_V2,
                    seq_lens=torch.tensor([9, 9, 9]),
                    spec_info=SimpleNamespace(
                        num_accept_tokens=accepted, num_tokens_per_req=3
                    ),
                    _original_batch_size=live_reqs,
                )
                got = label_tokens(
                    ids, pos, forward_batch=batch, token_offset=2, num_draft_tokens=3
                ).tolist()
                if live_reqs == 2:
                    self.assertEqual(got, [1, 2, _U, 4, 5, _U, _U, _U, _U, _U])
                else:
                    self.assertEqual(got, [1, 2, _U, 4, 5, _U, 7, 8, _U, _U])

        # 2. Two requests, 3 tokens/req, attn TP 4 -> 6 rows align to 8 rows;
        #    positions [6, 7, 8] per req, accept=[1, 3], input_ids 1..6, offset 2
        #    must produce [?, ?, ?, 4, 5, ?, ?, ?] (never hiding token 4!).
        tp4_batch = SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            seq_lens=torch.tensor([9, 9]),
            spec_info=SimpleNamespace(
                num_accept_tokens=torch.tensor([1, 3]), num_tokens_per_req=3
            ),
            _original_batch_size=2,
        )
        tp4_got = label_tokens(
            torch.tensor([1, 2, 3, 4, 5, 6, 0, 0]),
            torch.tensor([6, 7, 8, 6, 7, 8, 0, 0]),
            forward_batch=tp4_batch,
            token_offset=2,
            num_draft_tokens=3,
        ).tolist()
        self.assertEqual(tp4_got, [_U, _U, _U, 4, 5, _U, _U, _U])

        # 3. Idle rank (_original_batch_size=0) padded to 3 dummy reqs / 10 rows.
        idle_batch = SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            seq_lens=torch.tensor([1, 1, 1]),
            spec_info=SimpleNamespace(
                num_accept_tokens=torch.tensor([0, 0, 0]), num_tokens_per_req=3
            ),
            _original_batch_size=0,
        )
        self.assertEqual(
            label_tokens(
                torch.arange(1, 11),
                torch.zeros(10, dtype=torch.int64),
                forward_batch=idle_batch,
                token_offset=2,
                num_draft_tokens=3,
            ).tolist(),
            [_U] * 10,
        )

        # 4. Widened window (num_front_tokens=2 -> num_tokens_per_req=5 while
        #    verify window num_draft_tokens=3): front rows stay known, tail masked.
        widened_batch = SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            seq_lens=torch.tensor([9]),
            spec_info=SimpleNamespace(
                num_accept_tokens=torch.tensor([2]),
                num_tokens_per_req=5,
                num_front_tokens=2,
            ),
            _original_batch_size=1,
        )
        # known = 9 - 3 + 2 + 1 = 9; positions [4,5,6,7,8] + offset 2 = [6,7,8,9,10].
        self.assertEqual(
            label_tokens(
                torch.tensor([11, 12, 13, 14, 15, 0]),
                torch.tensor([4, 5, 6, 7, 8, 0]),
                forward_batch=widened_batch,
                token_offset=2,
                num_draft_tokens=3,
            ).tolist(),
            [11, 12, 13, _U, _U, _U],
        )

        # 5. CUDA-graph bucket (_original_batch_size=None) masks padded lanes
        #    (num_accept_tokens == -1) purely on device even with large seq_len_fill.
        cg_batch = SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            seq_lens=torch.tensor([9, 100]),
            spec_info=SimpleNamespace(
                num_accept_tokens=torch.tensor([3, -1]), num_tokens_per_req=3
            ),
        )
        self.assertEqual(
            label_tokens(
                torch.tensor([1, 2, 3, 91, 92, 93]),
                torch.tensor([6, 7, 8, 0, 1, 2]),
                forward_batch=cg_batch,
                token_offset=2,
                num_draft_tokens=3,
            ).tolist(),
            [1, 2, _U, _U, _U, _U],
        )

        # 6. Strict validation on invalid width, live extent, and metadata.
        with self.assertRaisesRegex(ValueError, "num_tokens_per_req"):
            label_tokens(
                torch.arange(6),
                torch.arange(6),
                forward_batch=SimpleNamespace(
                    forward_mode=ForwardMode.DRAFT_EXTEND_V2,
                    seq_lens=torch.tensor([9, 9]),
                    spec_info=SimpleNamespace(
                        num_accept_tokens=torch.tensor([2, 2]), num_tokens_per_req=-1
                    ),
                ),
                token_offset=2,
                num_draft_tokens=3,
            )
        with self.assertRaisesRegex(ValueError, "exceeds input rows"):
            label_tokens(
                torch.arange(5),
                torch.arange(5),
                forward_batch=tp4_batch,
                token_offset=2,
                num_draft_tokens=3,
            )
        with self.assertRaisesRegex(ValueError, "_original_batch_size"):
            label_tokens(
                torch.arange(8),
                torch.arange(8),
                forward_batch=SimpleNamespace(
                    forward_mode=ForwardMode.DRAFT_EXTEND_V2,
                    seq_lens=torch.tensor([9, 9]),
                    spec_info=SimpleNamespace(
                        num_accept_tokens=torch.tensor([1, 3]), num_tokens_per_req=3
                    ),
                    _original_batch_size=3,
                ),
                token_offset=2,
                num_draft_tokens=3,
            )

    def test_zero_live_tokens_and_inconsistent_host_lengths(self):
        # Zero live tokens with padded rows -> all UNKNOWN_TOKEN.
        zero_live_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_prefix_lens=torch.tensor([0]),
            extend_seq_lens=torch.tensor([0]),
            extend_seq_lens_cpu=[0],
            global_num_token_non_padded_cpu=0,
            req_all_ids_lens=torch.tensor([5]),
        )
        self.assertEqual(self._labels(zero_live_batch, torch.tensor([0, 0])), [_U, _U])
        self.assertEqual(
            self._labels(zero_live_batch, torch.tensor([], dtype=torch.int64)), []
        )

        batch, _ = _extend(prefix=0, lens=[5], known=[5])
        batch.extend_seq_lens_cpu = [4]
        with self.assertRaisesRegex(ValueError, "inconsistent live extend"):
            self._labels(batch, torch.tensor([0, 1, 2, 3, 4, 0]))

        # Non-zero live count with zero live requests.
        bad_zero_reqs = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_prefix_lens=torch.tensor([0]),
            extend_seq_lens=torch.tensor([2]),
            global_num_token_non_padded_cpu=2,
            req_all_ids_lens=torch.tensor([], dtype=torch.int64),
        )
        with self.assertRaisesRegex(ValueError, "zero live requests"):
            self._labels(bad_zero_reqs, torch.tensor([0, 0]))

        # Empty input_ids with non-zero live tokens raises instead of returning [].
        with self.assertRaisesRegex(ValueError, "exceeds input rows"):
            self._labels(batch, torch.tensor([], dtype=torch.int64))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for D2H sync test")
    def test_cuda_eager_extend_avoids_d2h_sync(self):
        from unittest import mock

        device = torch.device("cuda")
        real_item = torch.Tensor.item

        def _forbid_cuda_item(tensor_self, *args, **kwargs):
            if tensor_self.is_cuda:
                raise AssertionError("unexpected CUDA D2H sync via Tensor.item()")
            return real_item(tensor_self, *args, **kwargs)

        # 5 live tokens padded to 6 physical rows on CUDA, with host live count.
        padded_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_prefix_lens=torch.tensor([0, 0], device=device),
            extend_seq_lens=torch.tensor([5, 1], device=device),
            extend_seq_lens_cpu=[5, 1],
            global_num_token_non_padded_cpu=5,
            req_all_ids_lens=torch.tensor([5], dtype=torch.int64),
        )
        ids = torch.arange(100, 106, device=device)
        pos = torch.tensor([0, 1, 2, 3, 4, 0], device=device)
        with mock.patch.object(torch.Tensor, "item", _forbid_cuda_item):
            out = label_tokens(
                ids,
                pos,
                forward_batch=padded_batch,
                token_offset=2,
                num_draft_tokens=4,
            )
            # Zero live tokens padded to 2 rows also runs with zero D2H sync.
            idle_batch = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                extend_prefix_lens=torch.tensor([0], device=device),
                extend_seq_lens=torch.tensor([2], device=device),
                global_num_token_non_padded_cpu=0,
                req_all_ids_lens=torch.tensor([], dtype=torch.int64),
            )
            out_idle = label_tokens(
                torch.tensor([100, 101], device=device),
                torch.tensor([0, 0], device=device),
                forward_batch=idle_batch,
                token_offset=2,
                num_draft_tokens=4,
            )
        self.assertEqual(out.cpu().tolist(), [100, 101, 102, 103, _U, _U])
        self.assertEqual(out_idle.cpu().tolist(), [_U, _U])

        padded_batch.global_num_token_non_padded_cpu = None
        with self.assertRaisesRegex(ValueError, "invalid live extend token count"):
            label_tokens(
                ids, pos, forward_batch=padded_batch, token_offset=2, num_draft_tokens=4
            )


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

    def test_dp_padded_prefill_matches_unpadded_labels_and_catches_wrong_token(self):
        """P1-06: 5 live tokens padded to 6 rows yields the same 5 labels as an
        unpadded run, keeps the padding sentinel untouched, and still reports a
        deliberately wrong known token."""
        device = torch.device("cuda")
        live_ids = [*_TOKENS[2:6], _GUESS]  # 5 live tokens
        padded_ids = [*live_ids, 0]  # 6 physical rows (DP padding)
        pad_slot = 14
        self.band.labels[pad_slot] = 0x5A
        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.tensor(padded_ids, dtype=torch.int64, device=device),
            req_pool_indices=torch.tensor([_ROW], dtype=torch.int64, device=device),
            seq_lens=torch.tensor([5], device=device),
            out_cache_loc=torch.tensor(
                [*_SLOTS[:5], pad_slot], dtype=torch.int64, device=device
            ),
            seq_lens_sum=5,
            positions=torch.tensor(
                [0, 1, 2, 3, 4, 0], dtype=torch.int64, device=device
            ),
            extend_prefix_lens=torch.tensor([0], device=device),
            extend_seq_lens=torch.tensor([5], device=device),
            global_num_token_non_padded_cpu=5,
            req_all_ids_flat=torch.tensor(_TOKENS[:5], dtype=torch.int64),
            req_all_ids_lens=torch.tensor([5], dtype=torch.int64),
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
        self.assertEqual(int(violations.item()) - before, 0)
        self.assertEqual(
            [self._label_token(slot) for slot in _SLOTS[:5]],
            [*_TOKENS[2:6], UNKNOWN_TOKEN],
        )
        self.assertTrue(torch.all(self.band.labels[pad_slot] == 0x5A))
        # Deliberately corrupt a known interior token -> violation reported.
        bad_tokens = list(_TOKENS)
        bad_tokens[3] = 777
        self.assertGreater(
            self._forward(
                prefix=5, input_ids=[_TOKENS[7]], num_known=8, tokens=tuple(bad_tokens)
            ),
            0,
        )


if __name__ == "__main__":
    unittest.main()
