import json
import tempfile
import unittest
from pathlib import Path

import torch

from sglang.srt.environ import envs
from sglang.srt.speculative.dspark_components.dspark_anchor_replay import (
    AnchorReplayRecorder,
    create_anchor_replay_recorder,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_GAMMA = 5


def _make_recorder(tmp_dir: str) -> tuple[AnchorReplayRecorder, Path]:
    path = Path(tmp_dir) / "anchors.jsonl"
    recorder = AnchorReplayRecorder(path=str(path), gamma=_GAMMA, flush_every=1)
    return recorder, path


def _observe(
    recorder: AnchorReplayRecorder,
    *,
    prefix_lens,
    num_correct_drafts,
    verify_lens=None,
    forward_ct=1,
):
    bs = len(prefix_lens)
    recorder.record(
        forward_ct=forward_ct,
        rids=[f"r{i}" for i in range(bs)],
        prefix_lens=torch.tensor(prefix_lens, dtype=torch.int64),
        draft_tokens=torch.zeros((bs, _GAMMA), dtype=torch.int64),
        num_correct_drafts=torch.tensor(num_correct_drafts, dtype=torch.int32),
        accept_lens=torch.tensor(num_correct_drafts, dtype=torch.int32) + 1,
        cap_trim_lens=torch.zeros(bs, dtype=torch.int32),
        bonus_tokens=torch.zeros(bs, dtype=torch.int64),
        verify_lens=(
            None
            if verify_lens is None
            else torch.tensor(verify_lens, dtype=torch.int32)
        ),
    )


def _read(path: Path) -> list:
    with path.open() as f:
        return [json.loads(line) for line in f]


class TestAnchorReplayRecorder(CustomTestCase):
    def test_records_anchor_and_reject_positions(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            recorder, path = _make_recorder(tmp_dir)
            _observe(
                recorder,
                prefix_lens=[10, 20],
                num_correct_drafts=[2, 5],
                verify_lens=[6, 6],
                forward_ct=7,
            )
            records = _read(path)

        self.assertEqual(len(records), 2)
        first, second = records
        self.assertEqual(first["rid"], "r0")
        self.assertEqual(first["fct"], 7)
        self.assertEqual(first["anchor_pos"], 9)
        self.assertEqual(first["draft_window"], 5)
        self.assertEqual(first["num_correct_drafts"], 2)
        # First rejected draft position (prefix + accepted), the next anchor.
        self.assertEqual(first["reject_pos"], 12)
        self.assertEqual(first["next_anchor_pos"], 12)
        self.assertEqual(first["accept_len"], 3)

        self.assertEqual(second["rid"], "r1")
        self.assertEqual(second["anchor_pos"], 19)
        self.assertEqual(second["num_correct_drafts"], 5)
        self.assertEqual(second["reject_pos"], 25)
        self.assertEqual(second["next_anchor_pos"], 25)

    def test_default_window_is_gamma(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            recorder, path = _make_recorder(tmp_dir)
            _observe(recorder, prefix_lens=[4], num_correct_drafts=[1])
            record = _read(path)[0]
        self.assertEqual(record["draft_window"], _GAMMA)
        self.assertEqual(record["reject_pos"], 5)

    def test_skips_rows_without_a_committed_prefix(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            recorder, path = _make_recorder(tmp_dir)
            _observe(recorder, prefix_lens=[0], num_correct_drafts=[0])
        self.assertEqual(_read(path), [])


class TestCreateAnchorReplayRecorder(CustomTestCase):
    def test_disabled_without_path(self):
        with envs.SGLANG_DSPARK_ANCHOR_REPLAY_PATH.override(""):
            self.assertIsNone(create_anchor_replay_recorder(gamma=_GAMMA, tp_rank=0))

    def test_rank_gate(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = str(Path(tmp_dir) / "anchors.jsonl")
            with envs.SGLANG_DSPARK_ANCHOR_REPLAY_PATH.override(path):
                self.assertIsNone(
                    create_anchor_replay_recorder(gamma=_GAMMA, tp_rank=1)
                )
                recorder = create_anchor_replay_recorder(gamma=_GAMMA, tp_rank=0)
                self.assertIsNotNone(recorder)
                recorder.flush()


if __name__ == "__main__":
    unittest.main()
