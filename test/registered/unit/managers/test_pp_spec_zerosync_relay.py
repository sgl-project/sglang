"""Unit tests for sync-free PP>=2 speculative tail-draft and relayed-accept."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_pp_mixin import (
    PPBatchMetadata,
    SchedulerPPMixin,
    _pp_snapshot_forward_batch,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode, PPProxyTensors
from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _batch(rids, lens, cpu_lens):
    sl = torch.tensor(lens, dtype=torch.int64)
    return ScheduleBatch(
        reqs=[NS(rid=r) for r in rids],
        forward_mode=ForwardMode.DECODE,
        spec_algorithm=SpeculativeAlgorithm.EAGLE3,
        seq_lens=sl,
        seq_lens_cpu=sl.clone() if cpu_lens else None,
        seq_lens_sum=int(sl.sum()) if cpu_lens else None,
        req_pool_indices=torch.arange(len(rids), dtype=torch.int64),
        return_logprob=False,
    )


class TestPPSpecZeroSyncRelay(CustomTestCase):
    def test_snapshot_clones_seq_lens_and_commit_accepts_none_cpu(self):
        orig = _batch(["a", "b"], [10, 20], False)
        fwd = _pp_snapshot_forward_batch(orig)
        orig.seq_lens.fill_(99)
        self.assertEqual(fwd.seq_lens.tolist(), [10, 20])
        live = _batch(["b", "c"], [20, 5], False)
        sched = SchedulerPPMixin()
        sched.pp_group = NS(is_last_rank=True)
        out = PPProxyTensors(
            {
                "spec_accept_index": torch.tensor([0, 1]),
                "spec_accept_lens": torch.tensor([2, 1]),
            }
        )
        sched._pp_spec_commit_relayed_accept(
            live, fwd, ["a", "b"], ["b", "c"], None, out
        )
        self.assertEqual(fwd.seq_lens.tolist(), [10, 20])

    def test_relayed_accept_seq_lens_and_async_d2h(self):
        m = "sglang.srt.managers.scheduler_pp_mixin"
        out = PPProxyTensors(
            {
                "next_token_ids": torch.tensor([1, 2, 3]),
                "spec_accept_lens": torch.tensor([2, 1]),
                "spec_new_seq_lens": torch.tensor([12, 21], dtype=torch.int32),
            }
        )
        cases = (
            (["a", "b"], [10, 20], [12, 21], torch.int32),
            (["b", "c"], [20, 5], [21, 5], torch.int64),
            (["c", "d"], [7, 8], [7, 8], torch.int64),
        )
        for cpu in (False, True):
            for live_rids, live_lens, want, want_dtype in cases:
                with self.subTest(cpu=cpu, live_rids=live_rids):
                    s = SchedulerPPMixin()
                    s._pp_spec_relay = True
                    s.pp_group = NS(is_first_rank=False, is_last_rank=False)
                    s.future_map = NS(needs_cpu_seq_lens=cpu)
                    s._pp_spec_adopt_relayed_tree = Mock()
                    fwd = _pp_snapshot_forward_batch(_batch(["a", "b"], [10, 20], cpu))
                    live = _batch(live_rids, live_lens, cpu)
                    meta = PPBatchMetadata(can_run_cuda_graph=False, fwd_batch=fwd)
                    d2h, h2d = [], []
                    with (
                        patch(
                            f"{m}.async_d2h",
                            side_effect=lambda t: (d2h.append(t), t)[1],
                        ),
                        patch(
                            f"{m}.async_h2d",
                            side_effect=lambda a, **kw: (
                                h2d.append(a),
                                torch.tensor(a, **kw),
                            )[1],
                        ),
                        patch(
                            f"{m}.get_spec",
                            return_value=NS(speculative_num_draft_tokens=3),
                        ),
                    ):
                        res = s._pp_prep_batch_result(live, meta, out)
                    self.assertEqual(
                        (live.seq_lens.tolist(), live.seq_lens.dtype),
                        (want, want_dtype),
                    )
                    self.assertEqual((len(d2h), res.accept_lens.tolist()), (2, [2, 1]))
                    self.assertEqual(
                        len(h2d), 2 if (not cpu and live_rids == ["b", "c"]) else 0
                    )
                    self.assertEqual(
                        live.seq_lens_cpu.tolist() if cpu else live.seq_lens_cpu,
                        want if cpu else None,
                    )
                    self.assertEqual(live.seq_lens_sum, sum(want) if cpu else None)

    def test_tail_draft_lazy_needs_cpu_seq_lens_gating(self):
        self.assertIsNone(EAGLEWorkerV2._tail_draft_needs_cpu_seq_lens)
        ew = "sglang.srt.speculative.eagle_worker_v2"
        for flag in (False, True):
            seen = {}
            att = NS(needs_cpu_seq_lens=flag)
            w = Mock(
                _tail_draft_needs_cpu_seq_lens=None,
                speculative_num_steps=1,
                _post_verify_graphs=None,
            )
            w._target_worker = NS(model_runner=NS(attn_backend=att))
            w._draft_worker = NS(draft_attn_backend=att, draft_extend_attn_backend=att)
            w.spec_v2_attn_backends = EAGLEWorkerV2.spec_v2_attn_backends.fget(w)
            w.verify.return_value = NS(
                new_seq_lens=torch.tensor([12, 21]), next_draft_input=object()
            )
            w.draft_worker.draft.side_effect = lambda b, **_kw: (
                seen.update(cpu=b.seq_lens_cpu, total=b.seq_lens_sum),
                (NS(draft_token=torch.zeros(2)), torch.zeros(2), torch.zeros(2)),
            )[1]
            batch = _batch(["a", "b"], [10, 20], True)
            batch.spec_info = Mock(is_verify_input=lambda: True, iteration_ids=None)
            with (
                patch(f"{ew}.get_parallel", return_value=NS(pp_size=2)),
                patch(f"{ew}.draft_tp_context", return_value=nullcontext()),
                patch(f"{ew}.draft_model_scope", return_value=nullcontext()),
                patch(f"{ew}.spec_stage_span", return_value=nullcontext()),
                patch(
                    "sglang.srt.managers.overlap_utils.decide_needs_cpu_seq_lens",
                    return_value=flag,
                ),
            ):
                EAGLEWorkerV2.forward_batch_generation(w, batch)
            self.assertIs(w._tail_draft_needs_cpu_seq_lens, flag)
            self.assertEqual(seen["total"], 33 if flag else None)
            self.assertEqual(
                seen["cpu"].tolist() if flag else seen["cpu"],
                [12, 21] if flag else None,
            )


if __name__ == "__main__":
    unittest.main()
