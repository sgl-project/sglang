import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.speculative import dflash_verify_epilogue as ve
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")

_BLOCK = 3
_BUCKET = 4
_ACCEPT_LENS = (3, 2, 3, 1)


class _Backend:
    def __init__(self):
        self.calls = []

    def forward_state_slots(self, bs, track_ids):
        return "slots"

    def update_mamba_state_after_mtp_verify(self, **kwargs):
        self.calls.append({k: v for k, v in kwargs.items()})


def _fake_accept(**kw):
    kw["num_accept_tokens_out"].copy_(torch.tensor(_ACCEPT_LENS, dtype=torch.int32))
    kw["new_seq_lens_out"].copy_(kw["prefix_lens"] + kw["num_accept_tokens_out"])


def _fake_prepare(prefix, commit, last, steps, interval, has_track):
    last.copy_(commit.to(torch.int64) - 1)
    steps.fill_(1)


def _verify_batch():
    rows = _BUCKET * _BLOCK
    return SimpleNamespace(
        batch_size=_BUCKET,
        forward_mode=SimpleNamespace(is_target_verify=lambda: True),
        seq_lens=torch.full((_BUCKET,), 10, dtype=torch.int64),
        input_ids=torch.zeros(rows, dtype=torch.int64),
        req_pool_indices=torch.arange(_BUCKET),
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
            resolve_kda_backend=lambda: self.backend,
            model=None,
            track_interval=4,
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

    def _commit(self):
        call = self.backend.calls[-1]
        return (call["last_correct_step_indices"] + 1).tolist(), call[
            "mamba_steps_to_track"
        ].tolist()

    def test_only_armed_real_rows_commit(self):
        """The fold replays on every verify: a disarmed round, a padded bucket row
        and a round without checkpoint ids must fold and track nothing."""
        self.epilogue.begin_step(bs=2, armed=True, tracks=True)
        self.epilogue._record(self.out, _verify_batch())
        self.assertEqual(self._commit(), ([3, 2, 0, 0], [1, 1, 1, 1]))

        self.epilogue.begin_step(bs=2, armed=False, tracks=False)
        self.epilogue._record(self.out, _verify_batch())
        self.assertEqual(self._commit(), ([0, 0, 0, 0], [-1, -1, -1, -1]))

    def test_warmup_forward_commits_nothing(self):
        """A capture warm-up runs the forward eagerly; left armed by the last round
        (a recapture while serving), it would fold the static buffers' rows."""
        self.epilogue.begin_step(bs=2, armed=True, tracks=True)
        runner = SimpleNamespace(
            model_runner=SimpleNamespace(is_draft_worker=False),
            ragged_verify_mode=False,
        )
        self.epilogue.capture_hook(runner, self.out, _verify_batch(), 0)
        self.assertEqual(self._commit()[0], [0, 0, 0, 0])

    def test_read_accept_survives_next_replay(self):
        """The next verify replay overwrites the graph's buffers while this round's
        accept is still read (overlap result copy, the aux append)."""
        self.epilogue.begin_step(bs=2, armed=True, tracks=True)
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
