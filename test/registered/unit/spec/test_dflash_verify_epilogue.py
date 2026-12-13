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
# Two live rows, then the bucket's padded rows: the graph pads their working
# slots and units with -1, while their checkpoint slots may hold anything.
_WORKING = (5, 6, -1, -1)
_TRACK = (7, 8, 9, 9)
_UNITS = (11, 12, -1, -1)


class _Backend:
    def __init__(self):
        self.calls = []

    def forward_state_slots(self, bs, track_ids):
        return ForwardStateSlots(
            torch.tensor(_WORKING[:bs]),
            None if track_ids is None else torch.tensor(_TRACK[:bs]),
            torch.tensor(_UNITS[:bs]),
        )

    def update_mamba_state_after_mtp_verify(self, **kwargs):
        self.calls.append((kwargs["state_slots"], kwargs["req_pool_indices"]))


def _fake_accept(**kw):
    kw["num_accept_tokens_out"].copy_(torch.tensor(_ACCEPT_LENS, dtype=torch.int32))
    kw["new_seq_lens_out"].copy_(kw["prefix_lens"] + kw["num_accept_tokens_out"])


def _verify_batch():
    return SimpleNamespace(
        batch_size=_BUCKET,
        forward_mode=SimpleNamespace(is_target_verify=lambda: True),
        seq_lens=torch.full((_BUCKET,), 10, dtype=torch.int64),
        input_ids=torch.zeros(_BUCKET * _BLOCK, dtype=torch.int64),
        req_pool_indices=torch.tensor([3, 4, 0, 0]),
        mamba_track_indices=torch.arange(_BUCKET),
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
            track_interval=4,
        )
        self.out = LogitsProcessorOutput(
            next_token_logits=torch.zeros(_BUCKET * _BLOCK, 5)
        )
        for name, fake in (
            ("_compute_dflash_accept_bonus_triton_unchecked", _fake_accept),
            ("_prepare_dflash_mamba_commit", lambda *args: None),
        ):
            patcher = patch.object(ve, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _committed_slots(self):
        slots, rows = self.backend.calls[-1]
        return (
            slots.working.tolist(),
            slots.track.tolist(),
            slots.request_units.tolist(),
            rows.tolist(),
        )

    def test_only_armed_live_rows_commit(self):
        """The commit replays on every verify; a disarmed round, a padded row and a
        round without checkpoints must reach it with the -1 slot the kernels skip,
        and with the sink row and unit 0, which fused accept indexes unguarded."""
        self.epilogue.begin_step(armed=True, tracks=True)
        self.epilogue._record(self.out, _verify_batch())
        self.assertEqual(
            self._committed_slots(),
            ([5, 6, -1, -1], [7, 8, -1, -1], [11, 12, 0, 0], [3, 4, 0, 0]),
        )

        self.epilogue.begin_step(armed=True, tracks=False)
        self.epilogue._record(self.out, _verify_batch())
        self.assertEqual(self._committed_slots()[1], [-1] * 4)

        self.epilogue.begin_step(armed=False, tracks=True)
        self.epilogue._record(self.out, _verify_batch())
        self.assertEqual(
            self._committed_slots(), ([-1] * 4, [-1] * 4, [0] * 4, [0] * 4)
        )

    def test_warmup_forward_commits_nothing(self):
        """A capture warm-up runs the forward eagerly; left armed by the last round
        (a recapture while serving), it would commit the static buffers' rows."""
        self.epilogue.begin_step(armed=True, tracks=True)
        runner = SimpleNamespace(
            model_runner=SimpleNamespace(is_draft_worker=False),
            ragged_verify_mode=False,
        )
        self.epilogue.capture_hook(runner, self.out, _verify_batch(), 0)
        self.assertEqual(self._committed_slots()[0], [-1] * 4)

    def test_read_accept_survives_next_replay(self):
        """The next verify replay overwrites the graph's buffers while this round's
        accept is still read (overlap result copy, the aux append)."""
        self.epilogue.begin_step(armed=True, tracks=True)
        self.epilogue._record(self.out, _verify_batch())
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
