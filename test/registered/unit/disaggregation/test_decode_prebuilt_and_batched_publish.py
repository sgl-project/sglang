"""Unit tests for non-blocking prebuilt decode admission and batched publish D2H."""

from __future__ import annotations

import contextlib
import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.decode import (
    DecodePreallocQueue,
    DecodeRequest,
    SchedulerDisaggregationDecodeMixin,
    _PendingPublish,
)
from sglang.srt.disaggregation.decode_schedule_batch_mixin import (
    ScheduleBatchDisaggregationDecodeMixin,
)
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.common import kv_to_page_indices
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm as SA
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
_DEC = "sglang.srt.disaggregation.decode"
_MIX = "sglang.srt.disaggregation.decode_schedule_batch_mixin"
_Z = "already_computed host_loaded_length cached_tokens cached_tokens_device cached_tokens_host cached_tokens_storage"
_N = "multimodal_inputs grammar hidden_states_tensor output_topk_p output_topk_index output_dsa_topk_indices finished_reason"


def _make_req(rid="r0", prompt_len=8, prefix_len=2, **kw):
    kv = ReqKvInfo(req_pool_idx=kw.pop("req_pool_idx", 3), kv_committed_len=prompt_len)
    kv.retraction_backup = kw.pop("retraction_backup", None)
    r = NS(**dict.fromkeys(_Z.split(), 0), **dict.fromkeys(_N.split(), None))
    r.rid, r.kv, r.prefix_len = rid, kv, prefix_len
    r.origin_input_ids = list(range(prompt_len))
    r.output_ids = [kw.pop("output_id", 42)]
    r.extend_len, r.swa_branching_seqlen = prompt_len - prefix_len, 4
    r.retracted_stain, r.is_retracted = False, True
    r.fulfilled_storage_hit_len, r.finished = lambda _n: 0, lambda: False
    r.request_finish, r.time_stats = MagicMock(), MagicMock()
    r.__dict__.update(kw)
    return r


class _DummySched(SchedulerDisaggregationDecodeMixin):
    def __init__(self, reqs, **kw):
        self.in_fwd, self.events, tok = False, [], MagicMock(name="last_tokens")
        b = MagicMock(reqs=reqs)
        b.is_empty.return_value = False
        b.prepare_prebuilt_host_and_cache.side_effect = lambda: self._log("prep", tok)
        b.seed_prebuilt_future_map.side_effect = lambda _f, _t: self._log("seed")
        self._batch, self._tok, self.spec_algorithm = b, tok, SA.NONE
        self.enable_overlap, self.enable_hisparse = True, False
        self.kv_checksum_computer = self.tree_cache = None
        self.chunked_req = self.draft_worker = None
        self.future_map, self.schedule_stream = MagicMock(), MagicMock()
        self.forward_stream = MagicMock()
        self.ngram_embedding_manager = NS(
            prepare_for_forward=lambda x, chunked_req=None: self._log("ngram", x)
        )
        self.__dict__.update(kw)

    def _log(self, tag, ret=None):
        self.events.append((tag, self.in_fwd))
        return ret

    @property
    def forward_stream_ctx(self):
        @contextlib.contextmanager
        def _ctx():
            self.in_fwd = True
            yield
            self.in_fwd = False

        return _ctx()

    def _get_new_prebuilt_batch(self, _rb):
        return self._batch


class TestDecodePrebuiltAndBatchedPublish(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def test_prepare_for_prebuilt_and_process_wrapper(self):
        gram = NS(current_token=None, accept_token=MagicMock(), finished=False)
        r0 = _make_req("r0", 10, 4, req_pool_idx=1, output_id=99, grammar=gram)
        r1 = _make_req("r1", 7, 0, req_pool_idx=2, output_id=7)
        batch, fm = ScheduleBatchDisaggregationDecodeMixin(), MagicMock()
        batch.reqs, batch.device, batch.return_logprob = [r0, r1], "cpu", False
        batch.model_config, batch.spec_algorithm = NS(vocab_size=32000), SA.NONE
        batch.tree_cache, batch.req_to_token_pool = MagicMock(), NS()
        batch.prepare_for_prebuilt()
        self.assertEqual(
            (batch.forward_mode, batch.out_cache_loc, batch.extend_num_tokens),
            (ForwardMode.PREBUILT, None, 13),
        )
        with patch(f"{_MIX}.checkpoint_kv_cache") as ckpt:
            batch.process_prebuilt(fm)
        self.assertEqual(ckpt.call_count, 2)
        gram.accept_token.assert_called_once_with(99)
        self.assertEqual(fm.stash.call_args.args[1].bonus_tokens.tolist(), [99, 7])

    def test_default_nonblocking_and_eagle_record_stream(self):
        t_h, t_p, t_i = (MagicMock(device=NS(type="cuda")) for _ in range(3))
        req = _make_req(
            hidden_states_tensor=t_h, output_topk_p=t_p, output_topk_index=t_i
        )
        exp_ev = [("prep", False), ("ngram", True), ("seed", True)]
        for algo in (SA.NONE, SA.EAGLE):
            s = _DummySched([req], spec_algorithm=algo)
            s.get_new_prebuilt_batch(NS())
            s.schedule_stream.wait_stream.assert_not_called()
            s.forward_stream.wait_stream.assert_called_once_with(s.schedule_stream)
            self.assertEqual(s.events, exp_ev)
            ts = (s._batch.req_pool_indices, s._batch.seq_lens, s._tok, t_h, t_p, t_i)
            for t in ts:
                t.record_stream.assert_called_with(s.forward_stream)

    def test_hybrid_mamba_gating_and_blocking_fallbacks(self):
        mamba_cases = ((False, True, False), (True, True, True), (False, False, True))
        for dis, sm, exp in mamba_cases:
            tc = NS(disable=dis, supports_mamba=lambda x=sm: x)
            s = _DummySched([_make_req()], tree_cache=tc)
            self.assertEqual(s._nonblocking_admit_in_scope(s._batch), exp)

        z, ek = torch.zeros(4), {"spec_algorithm": SA.EAGLE}
        ef = {"hidden_states_tensor": z, "output_topk_p": z, "output_topk_index": z}
        cases = [
            ({"enable_hisparse": True}, _make_req()),
            ({"kv_checksum_computer": object()}, _make_req()),
            ({"spec_algorithm": SA.DFLASH}, _make_req()),
            ({}, _make_req(retraction_backup=object())),
            (ek, _make_req(**ef, output_dsa_topk_indices=z)),
            *((ek, _make_req(**{**ef, k: None})) for k in ef),
        ]
        for kw, req in cases:
            s = _DummySched([req], **kw)
            with patch.object(s, "_verify_kv_checksums"):
                s.get_new_prebuilt_batch(NS())
            s.schedule_stream.wait_stream.assert_called_once_with(s.forward_stream)
            s._batch.process_prebuilt.assert_called_once_with(s.future_map)

    def _build_queue(self, state_types=()):
        q = DecodePreallocQueue.__new__(DecodePreallocQueue)
        q.pp_size, q.gloo_group, q._defer_publish = 1, object(), True
        q._pending_publish, q._num_published_destinations = [], 0
        q._publish_stream = MagicMock()
        tbl = torch.arange(128, dtype=torch.int32).reshape(8, 16)
        q.req_to_token_pool = NS(req_to_token=tbl, state_sub_pool="mamba")
        q.req_to_token_pool.req_index_to_mamba_index_mapping = torch.arange(8)
        alloc = NS(page_size=4, translate_kv_indices_for_transfer=lambda x: x)
        alloc.state_ids = lambda _s: NS(ids=lambda x: x + 200)
        q.token_to_kv_pool_allocator = alloc
        st = list(state_types)
        kv_args = NS(state_types=st, state_sub_pools=[None] * len(st))
        q.kv_manager, q.transfer_queue = NS(kv_args=kv_args), NS(enable_staging=False)
        q.scheduler = NS(enable_hisparse=False, enable_overlap=True)
        return q

    def _run_publish(self, q, specs, ev, ended=None):
        ended = [] if ended is None else ended
        st = NS(move_epoch=lambda: 0, wire_entries=lambda: ())
        st.end_receive_hold = lambda r: ended.append(r.rid)
        st.record_network_transfer = MagicMock()
        recvs, entries, tbl = [], [], q.req_to_token_pool.req_to_token
        for i, (poll, s, e) in enumerate(specs, start=1):
            recv = NS(poll=lambda p=poll: p, send_metadata=MagicMock())
            dreq = DecodeRequest(_make_req(f"r{i}", req_pool_idx=i), recv, True)
            dreq.metadata_buffer_index, dreq.awaiting_publish = i - 1, True
            recvs.append(recv)
            entries.append(_PendingPublish(ev, dreq, tbl[i, s:e], s, s, e, 0))
        q._pending_publish = entries
        with contextlib.ExitStack() as stack:
            es = stack.enter_context
            for attr in ("stream", "current_stream", "Event"):
                es(patch(f"{_DEC}.torch.cuda.{attr}"))
            es(patch(f"{_DEC}.kv_storage_of", return_value=st))
            es(patch(f"{_DEC}.all_reduce_flags", lambda flags, **_: flags))
            q.publish_pending_destinations()
        return recvs

    def test_batched_publish_filter_non_aliasing_and_single_non_mutating(self):
        q, ended, ev = self._build_queue(), [], MagicMock()
        tp, fp = KVPoll.Transferring, KVPoll.Failed
        recvs = self._run_publish(q, [(tp, 0, 12), (fp, 0, 8), (tp, 4, 15)], ev, ended)
        q._publish_stream.wait_event.assert_called_once_with(ev)
        q._publish_stream.synchronize.assert_called_once_with()
        recvs[1].send_metadata.assert_not_called()
        self.assertEqual(set(ended), {"r1", "r2", "r3"})
        tbl = q.req_to_token_pool.req_to_token
        p1 = recvs[0].send_metadata.call_args.args[0]
        exp1 = kv_to_page_indices(tbl[1, 0:12], 4).astype(np.int32)
        self.assertEqual((p1.dtype, p1.tolist()), (np.int32, exp1.tolist()))

        tbl[1, :12] = torch.arange(40, 52, dtype=torch.int32)
        recvs2 = self._run_publish(q, [(tp, 0, 12)], MagicMock())
        p2 = recvs2[0].send_metadata.call_args.args[0]
        self.assertEqual((p1.tolist(), p2.tolist()), (exp1.tolist(), [10, 11, 12]))
        self.assertFalse(np.shares_memory(p1, p2))
        self.assertEqual(tbl[1, :12].tolist(), list(range(40, 52)))

    def test_mamba_0d_scalar_single_sync_no_fallback(self):
        q = self._build_queue([StateType.MAMBA])
        ids_mock = MagicMock(side_effect=lambda x: x + 200)
        q.token_to_kv_pool_allocator.state_ids = lambda _s: NS(ids=ids_mock)
        recvs = self._run_publish(q, [(KVPoll.Transferring, 0, 8)] * 3, MagicMock())
        q._publish_stream.synchronize.assert_called_once_with()
        self.assertEqual(ids_mock.call_count, 3)
        for i, r in enumerate(recvs, start=1):
            arr = r.send_metadata.call_args.args[2][0][0]
            self.assertEqual(
                (type(arr), arr.shape, arr.item()), (np.ndarray, (), 200 + i)
            )


if __name__ == "__main__":
    unittest.main()
