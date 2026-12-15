import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.speculative import dflash_verify_epilogue as ve
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")

_BLOCK = 3
_BUCKET = 4
_ACCEPT_LENS = (3, 2, 3, 1)
_WORKING = (5, 6, -1, -1)
_UNITS = (11, 12, -1, -1)
_CHECKPOINT_IDS = torch.arange(8)


class _Backend:
    def __init__(self):
        self.calls = []

    def forward_state_slots(self, bs, track_ids):
        track = None if track_ids is None else track_ids[:bs] + 7
        return ForwardStateSlots(
            torch.tensor(_WORKING[:bs]), track, torch.tensor(_UNITS[:bs])
        )

    def update_mamba_state_after_mtp_verify(self, **kwargs):
        steps = kwargs["mamba_steps_to_track"]
        self.calls.append(
            (
                kwargs["state_slots"],
                kwargs["req_pool_indices"],
                None if steps is None else steps.tolist(),
            )
        )


def _fake_accept(**kw):
    kw["num_accept_tokens_out"].copy_(torch.tensor(_ACCEPT_LENS, dtype=torch.int32))
    kw["new_seq_lens_out"].copy_(kw["prefix_lens"] + kw["num_accept_tokens_out"])


def _fake_prepare(prefix_lens, commit_lens, last_steps, track_steps, interval, track):
    track_steps.fill_(int(interval))


def _runner():
    return SimpleNamespace(
        model_runner=SimpleNamespace(is_draft_worker=False),
        ragged_verify_mode=False,
        _verify_checkpoint_ids=_CHECKPOINT_IDS,
    )


def _verify_batch():
    return SimpleNamespace(
        batch_size=_BUCKET,
        forward_mode=SimpleNamespace(is_target_verify=lambda: True),
        seq_lens=torch.full((_BUCKET,), 10, dtype=torch.int64),
        input_ids=torch.zeros(_BUCKET * _BLOCK, dtype=torch.int64),
        req_pool_indices=torch.tensor([3, 4, 0, 0]),
    )


class TestDFlashVerifyEpilogue(CustomTestCase):
    def setUp(self):
        self.backend = _Backend()
        self.epilogue = ve.DFlashVerifyEpilogue(
            max_bs=8,
            block_size=_BLOCK,
            device="cpu",
            logits_processor=None,
            commit_backend=self.backend,
            model=None,
        )
        self.out = LogitsProcessorOutput(
            next_token_logits=torch.zeros(_BUCKET * _BLOCK, 5)
        )
        for name, fake in (
            ("_compute_dflash_accept_bonus_triton_unchecked", _fake_accept),
            ("_prepare_dflash_mamba_commit", _fake_prepare),
        ):
            patcher = patch.object(ve, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _captured(self, checkpoints=True):
        self.epilogue.captured_bs.add(_BUCKET)
        self.epilogue.folds_commit = True
        self.epilogue.folds_checkpoint = checkpoints

    def _commit(self):
        self.epilogue._record(self.out, _verify_batch(), checkpoint_ids=_CHECKPOINT_IDS)
        slots, rows, steps = self.backend.calls[-1]
        self.assertEqual(slots.track.tolist(), [7, 8, 9, 10])
        return (
            slots.working.tolist(),
            slots.request_units.tolist(),
            rows.tolist(),
            steps,
        )

    def test_only_armed_live_rows_commit(self):
        self._captured()
        self.epilogue.begin_step(armed=True, track_interval=64)
        self.assertEqual(
            self._commit(),
            ([5, 6, -1, -1], [11, 12, 0, 0], [3, 4, 0, 0], [64, 64, -1, -1]),
        )

        self.epilogue.begin_step(armed=True, track_interval=None)
        self.assertEqual(self._commit()[3], [-1] * 4)

        self.epilogue.begin_step(armed=False, track_interval=64)
        self.assertEqual(self._commit(), ([-1] * 4, [0] * 4, [0] * 4, [-1] * 4))

    def test_graph_never_captured_never_arms(self):
        """A graph restored from a persisted archive ran no capture hook; arming it
        would commit in the graph and again on the eager path."""
        self.epilogue.begin_step(armed=True, track_interval=None)
        self.assertEqual(self.epilogue.gate.item(), 0)
        self.assertFalse(self.epilogue.serves(bs=2, ran_graph=True))

    def test_tracked_round_needs_captured_checkpoints(self):
        """A graph captured without checkpoint slots cannot write the checkpoint a
        boundary-crossing round publishes to the radix cache."""
        self._captured(checkpoints=False)
        self.epilogue.begin_step(armed=True, track_interval=64)
        self.assertEqual(self.epilogue.gate.item(), 0)
        self.assertFalse(self.epilogue.serves(bs=2, ran_graph=True))
        self.epilogue.begin_step(armed=True, track_interval=None)
        self.assertTrue(self.epilogue.serves(bs=2, ran_graph=True))

    def test_warmup_forward_commits_nothing(self):
        self._captured()
        self.epilogue.begin_step(armed=True, track_interval=64)
        self.epilogue.capture_hook(_runner(), self.out, _verify_batch(), 0)
        slots, _, steps = self.backend.calls[-1]
        self.assertEqual(slots.working.tolist(), [-1] * 4)
        self.assertEqual(steps, [-1] * 4)

    def test_read_accept_survives_next_replay(self):
        self._captured()
        self.epilogue.begin_step(armed=True, track_interval=None)
        self.epilogue._record(self.out, _verify_batch(), checkpoint_ids=_CHECKPOINT_IDS)
        dsts = (
            torch.empty(2, dtype=torch.int32),
            torch.empty(2, dtype=torch.int32),
            torch.empty(2, dtype=torch.int64),
            torch.empty(2, _BLOCK, dtype=torch.int64),
            torch.empty(2, dtype=torch.int64),
        )
        accept = self.epilogue.read_accept(2, dsts)
        self.epilogue.accept_lens.fill_(-7)
        self.epilogue.new_seq_lens.fill_(-7)
        self.assertEqual(accept.accept_lens.tolist(), [3, 2])
        self.assertEqual(accept.new_seq_lens.tolist(), [13, 12])


if __name__ == "__main__":
    unittest.main()
