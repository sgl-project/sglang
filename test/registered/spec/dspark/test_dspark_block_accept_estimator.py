import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from sglang.srt.speculative.dspark_components.dspark_block_accept_estimator import (
    BlockAcceptEstimateRecorder,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=7, stage="nightly", runner_config="cpu-intel-ut")

_GAMMA = 3
_VOCAB = 8


class _FakeLayout:
    def __init__(self, verify_lens: torch.Tensor):
        self.verify_lens = verify_lens


def _reference_logprob(
    logits_row: torch.Tensor, token: int, temperature: float
) -> float:
    scaled = logits_row.to(torch.float32) / temperature
    return float(scaled[token] - torch.logsumexp(scaled, dim=-1))


def _make_recorder(tmp_dir: str) -> tuple[BlockAcceptEstimateRecorder, Path]:
    path = Path(tmp_dir) / "estimate.jsonl"
    recorder = BlockAcceptEstimateRecorder(path=str(path), gamma=_GAMMA, device="cpu")
    return recorder, path


def _observe(
    recorder: BlockAcceptEstimateRecorder,
    *,
    forward_ct: int,
    rid: str,
    drafts: list[int],
    corrected_logits: torch.Tensor,
    target_logits: torch.Tensor,
    verify_len: int,
    correct_len: int,
    bonus: int,
    seq_len: int,
    cap_trim: int = 0,
    temperature: float = 1.0,
) -> None:
    recorder.observe_verify_step(
        forward_ct=forward_ct,
        rids=[rid],
        draft_tokens=torch.tensor([drafts], dtype=torch.int64),
        corrected_logits=corrected_logits.unsqueeze(0),
        draft_temperatures=torch.tensor([temperature], dtype=torch.float32),
        greedy_mask=torch.tensor([False]),
        target_logits=target_logits,
        target_temperatures=torch.tensor([[temperature]], dtype=torch.float32),
        truncated_sampling_mask=None,
        logits_adjustments_are_noop=True,
        correct_len=torch.tensor([correct_len], dtype=torch.int32),
        cap_trim_lens=torch.tensor([cap_trim], dtype=torch.int32),
        bonus=torch.tensor([bonus], dtype=torch.int64),
        prefix_lens=torch.tensor([seq_len], dtype=torch.int64),
        layout=_FakeLayout(torch.tensor([verify_len], dtype=torch.int32)),
    )


def _read_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


class TestBlockAcceptEstimateRecorder(CustomTestCase):
    def test_exact_block_when_rejected_inside_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder, path = _make_recorder(tmp)
            corrected = torch.randn(_GAMMA, _VOCAB)
            target = torch.randn((_GAMMA + 1), _VOCAB)
            _observe(
                recorder,
                forward_ct=1,
                rid="r0",
                drafts=[1, 2, 3],
                corrected_logits=corrected,
                target_logits=target,
                verify_len=3,
                correct_len=1,
                bonus=5,
                seq_len=10,
            )
            recorder._file.flush()

            records = _read_records(path)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["w"], 2)
            self.assertEqual(records[0]["cl"], 1)
            self.assertNotIn("q_lp", records[0])
            self.assertNotIn("pg", records[0])

    def test_censored_block_gathers_q_and_same_step_bonus_row_p(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder, path = _make_recorder(tmp)
            corrected = torch.randn(_GAMMA, _VOCAB)
            target = torch.randn((_GAMMA + 1), _VOCAB)
            drafts = [1, 2, 3]
            _observe(
                recorder,
                forward_ct=1,
                rid="r0",
                drafts=drafts,
                corrected_logits=corrected,
                target_logits=target,
                verify_len=2,
                correct_len=1,
                bonus=2,
                seq_len=10,
            )
            recorder._file.flush()

            records = _read_records(path)
            self.assertEqual(len(records), 1)
            record = records[0]
            self.assertEqual(record["w"], 1)
            self.assertEqual(record["cl"], 1)
            self.assertEqual(record["trimmed_tokens"], [2, 3])
            self.assertEqual(len(record["q_lp"]), 2)
            self.assertAlmostEqual(
                record["q_lp"][0],
                _reference_logprob(corrected[1], 2, 1.0),
                places=4,
            )
            self.assertAlmostEqual(
                record["q_lp"][1],
                _reference_logprob(corrected[2], 3, 1.0),
                places=4,
            )
            self.assertEqual(len(record["pg"]), 1)
            src_fct, offset, p_lp, draft_token, realized_token = record["pg"][0]
            self.assertEqual((src_fct, offset), (1, 2))
            self.assertEqual(draft_token, 2)
            self.assertEqual(realized_token, 2)
            self.assertAlmostEqual(
                p_lp, _reference_logprob(target[1], 2, 1.0), places=4
            )

    def test_pending_block_resolves_in_later_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder, path = _make_recorder(tmp)
            corrected1 = torch.randn(_GAMMA, _VOCAB)
            target1 = torch.randn((_GAMMA + 1), _VOCAB)
            _observe(
                recorder,
                forward_ct=1,
                rid="r0",
                drafts=[1, 2, 3],
                corrected_logits=corrected1,
                target_logits=target1,
                verify_len=2,
                correct_len=1,
                bonus=2,
                seq_len=10,
            )

            corrected2 = torch.randn(_GAMMA, _VOCAB)
            target2 = torch.randn((_GAMMA + 1), _VOCAB)
            _observe(
                recorder,
                forward_ct=2,
                rid="r0",
                drafts=[3, 6, 7],
                corrected_logits=corrected2,
                target_logits=target2,
                verify_len=4,
                correct_len=3,
                bonus=4,
                seq_len=12,
            )
            recorder._file.flush()

            records = _read_records(path)
            self.assertEqual(len(records), 2)
            step2 = records[1]
            self.assertEqual(len(step2["pg"]), 1)
            src_fct, offset, p_lp, draft_token, realized_token = step2["pg"][0]
            self.assertEqual((src_fct, offset), (1, 3))
            self.assertEqual(draft_token, 3)
            self.assertEqual(realized_token, 3)
            self.assertAlmostEqual(
                p_lp, _reference_logprob(target2[0], 3, 1.0), places=4
            )
            self.assertEqual(recorder._states["r0"].pending, [])

    def test_temperature_scales_logprobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder, path = _make_recorder(tmp)
            corrected = torch.randn(_GAMMA, _VOCAB)
            target = torch.randn((_GAMMA + 1), _VOCAB)
            _observe(
                recorder,
                forward_ct=1,
                rid="r0",
                drafts=[1, 2, 3],
                corrected_logits=corrected,
                target_logits=target,
                verify_len=2,
                correct_len=1,
                bonus=2,
                seq_len=10,
                temperature=0.7,
            )
            recorder._file.flush()

            record = _read_records(path)[0]
            self.assertAlmostEqual(
                record["q_lp"][0],
                _reference_logprob(corrected[1], 2, 0.7),
                places=4,
            )
            self.assertAlmostEqual(
                record["pg"][0][2],
                _reference_logprob(target[1], 2, 0.7),
                places=4,
            )


def _offline_estimate(path: Path, gamma: int) -> tuple[float, float, int]:
    from collections import defaultdict

    blocks: list[dict] = []
    gathers: dict[tuple, list] = defaultdict(list)
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        blocks.append(rec)
        for src_fct, offset, p_lp, draft_token, realized_token in rec.get("pg", []):
            gathers[(rec["rid"], src_fct)].append(
                [offset, p_lp, draft_token, realized_token]
            )
    los: list[float] = []
    his: list[float] = []
    for rec in blocks:
        cl, w = rec["cl"], rec["w"]
        if "q_lp" not in rec:
            los.append(cl + 1.0)
            his.append(cl + 1.0)
            continue
        q_lps = rec["q_lp"]
        entries = {e[0]: e for e in gathers.get((rec["rid"], rec["fct"]), [])}
        base, prod, lo_extra, tail = w + 1.0, 1.0, 0.0, 0.0
        for offset in range(w + 1, gamma + 1):
            entry = entries.get(offset)
            if entry is None:
                tail = prod * (gamma - offset + 1)
                break
            _, p_lp, draft_token, realized_token = entry
            a = min(1.0, math.exp(p_lp - q_lps[offset - w - 1]))
            prod *= a
            lo_extra += prod
            if draft_token != realized_token:
                if offset < gamma:
                    tail = prod * (gamma - offset)
                break
        los.append(base + lo_extra)
        his.append(base + lo_extra + tail)
    n = len(los)
    return sum(los) / n, sum(his) / n, n


class TestOnlineCeilingEstimate(CustomTestCase):
    def test_online_estimate_matches_offline_aggregation(self):
        bs, steps = 4, 14
        gen = torch.Generator().manual_seed(11)
        seq = [50 + 3 * b for b in range(bs)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "est.jsonl"
            recorder = BlockAcceptEstimateRecorder(
                path=str(path),
                gamma=_GAMMA,
                device="cpu",
                online_log_interval=3,
                online_window_steps=2,
            )
            for t in range(steps):
                verify_lens, correct_lens, drafts, bonus, prefix = [], [], [], [], []
                for b in range(bs):
                    vl = int(torch.randint(1, _GAMMA + 2, (1,), generator=gen))
                    window = vl - 1
                    cl = int(torch.randint(0, window + 1, (1,), generator=gen))
                    row = torch.randint(0, _VOCAB, (_GAMMA,), generator=gen).tolist()
                    if cl < _GAMMA and int(torch.randint(0, 2, (1,), generator=gen)):
                        bt = row[cl]
                    else:
                        bt = int(torch.randint(0, _VOCAB, (1,), generator=gen))
                    verify_lens.append(vl)
                    correct_lens.append(cl)
                    drafts.append(row)
                    bonus.append(bt)
                    prefix.append(seq[b])
                    seq[b] += cl + 1
                recorder.observe_verify_step(
                    forward_ct=t + 1,
                    rids=[f"r{b}" for b in range(bs)],
                    draft_tokens=torch.tensor(drafts, dtype=torch.int64),
                    corrected_logits=torch.randn(bs, _GAMMA, _VOCAB, generator=gen),
                    draft_temperatures=torch.ones(bs),
                    greedy_mask=torch.zeros(bs, dtype=torch.bool),
                    target_logits=torch.randn(bs * (_GAMMA + 1), _VOCAB, generator=gen),
                    target_temperatures=torch.ones(bs),
                    truncated_sampling_mask=None,
                    logits_adjustments_are_noop=True,
                    correct_len=torch.tensor(correct_lens, dtype=torch.int32),
                    cap_trim_lens=torch.tensor(
                        [_GAMMA - (v - 1) for v in verify_lens], dtype=torch.int32
                    ),
                    bonus=torch.tensor(bonus, dtype=torch.int64),
                    prefix_lens=torch.tensor(prefix, dtype=torch.int64),
                    layout=_FakeLayout(torch.tensor(verify_lens, dtype=torch.int32)),
                )
            recorder.drain_pending_online()
            recorder._file.flush()

            off_lo, off_hi, off_n = _offline_estimate(path, _GAMMA)
            snap = recorder.online_estimate()
            self.assertIsNotNone(snap)
            self.assertEqual(snap.cumulative_blocks, off_n)
            self.assertAlmostEqual(snap.cumulative_lo, off_lo, places=6)
            self.assertAlmostEqual(snap.cumulative_hi, off_hi, places=6)
            self.assertGreater(off_n, bs)
            self.assertLessEqual(snap.window_blocks, snap.cumulative_blocks)


if __name__ == "__main__":
    unittest.main()
