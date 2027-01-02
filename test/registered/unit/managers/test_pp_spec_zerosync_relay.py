"""PP+spec relay snapshots forward seq_lens and avoids blocking CPU syncs."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.srt.managers import scheduler_pp_mixin as pp_mod
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative import spec_utils
from sglang.srt.speculative.pp_spec_relay import PPSpecRelayTable
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
T = torch.tensor


def _batch(rids, lens, cpu_lens, slots):
    sl, idx = T(lens, dtype=torch.int64), T(slots, dtype=torch.int64)
    return ScheduleBatch(
        reqs=[NS(rid=r) for r in rids],
        forward_mode=ForwardMode.DECODE,
        spec_algorithm=SpeculativeAlgorithm.EAGLE3,
        seq_lens=sl,
        seq_lens_cpu=sl.clone() if cpu_lens else None,
        seq_lens_sum=int(sl.sum()) if cpu_lens else None,
        req_pool_indices=idx,
        req_pool_indices_cpu=idx.clone(),
    )


class TestPPSpecZeroSyncRelay(CustomTestCase):
    @patch.object(pp_mod, "get_spec", return_value=NS(speculative_num_draft_tokens=3))
    @patch.object(spec_utils, "relayed_commit_state_slots", return_value=None)
    def test_snapshot_scope_and_relayed_accept_row_values(self, *_mocks):
        orig = _batch(["a", "b"], [10, 20], False, [0, 1])
        no_clone = pp_mod._pp_snapshot_forward_batch(orig, clone_seq_lens=False)
        cloned = pp_mod._pp_snapshot_forward_batch(orig, clone_seq_lens=True)
        orig.seq_lens.fill_(99)
        self.assertIsNone(no_clone.seq_lens)
        self.assertEqual(cloned.seq_lens.tolist(), [10, 20])
        acc_d = {"spec_accept_index": T([0, 1]), "spec_accept_lens": T([2, 1])}
        acc, recomp = PPProxyTensors(acc_d), _batch(["b", "c"], [20, 5], False, [1, 2])
        s = pp_mod.SchedulerPPMixin()
        s.pp_group, s.tp_worker = NS(is_last_rank=True), NS()
        s._pp_spec_commit_relayed_accept(recomp, no_clone, None, acc)
        self.assertIsNone(no_clone.seq_lens)
        s.pp_group = NS(is_first_rank=False, is_last_rank=False)
        s._pp_spec_relay, seen, d2h = True, [], []

        def _commit(_w, fb, *_a, **_kw):
            seen.append(fb.seq_lens.tolist())

        out = PPProxyTensors(
            {
                **acc_d,
                "next_token_ids": T([1, 2, 3]),
                "spec_new_seq_lens": T([12, 21], dtype=torch.int32),
                "spec_next_chain": T([1, 2, 3, 4, 5, 6]),
                "spec_next_parents": T([[-1, 0], [-1, 0]]),
                "spec_next_top_scores": T([[0, 1], [0, 1]]),
            }
        )
        i32, i64 = torch.int32, torch.int64
        cases = (
            (["a", "b"], [0, 1], [10, 20], [12, 21], i32, [[1, 2, 3], [4, 5, 6]]),
            (["b", "c"], [1, 2], [20, 5], [21, 5], i64, [[4, 5, 6], [0, 0, 0]]),
        )
        tkw = {"req_pool_size": 4, "num_draft_tokens": 3, "num_steps": 2, "topk": 1}
        meta = pp_mod.PPBatchMetadata(False, fwd_batch=cloned)
        with (
            patch.object(spec_utils, "commit_mamba_states_after_verify", _commit),
            patch.object(pp_mod, "async_d2h", lambda t: (d2h.append(t), t)[1]),
        ):
            for cpu, c in [(b, x) for b in (False, True) for x in cases]:
                rids, slots, lens, want, dt, toks = c
                seen[:], d2h[:] = [], []
                s.future_map = NS(needs_cpu_seq_lens=cpu)
                s._pp_spec_relay_table = tbl = PPSpecRelayTable(**tkw, device="cpu")
                live = _batch(rids, lens, cpu or rids == ["a", "b"], slots)
                res = s._pp_prep_batch_result(live, meta, out)
                sl = live.seq_lens
                got_cpu = live.seq_lens_cpu.tolist() if cpu else live.seq_lens_cpu
                want_cpu = (want, sum(want)) if cpu else (None, None)
                self.assertEqual((seen, sl.tolist(), sl.dtype), ([[10, 20]], want, dt))
                self.assertEqual(tbl.tokens_buf[live.req_pool_indices].tolist(), toks)
                self.assertEqual(res.next_token_ids.tolist(), [1, 2, 3])
                self.assertEqual((len(d2h), res.accept_lens.tolist()), (2, [2, 1]))
                self.assertEqual((got_cpu, live.seq_lens_sum), want_cpu)


if __name__ == "__main__":
    unittest.main()
