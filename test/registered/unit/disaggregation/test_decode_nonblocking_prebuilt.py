"""Unit tests for non-blocking default prebuilt decode admission."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock as M
from unittest.mock import patch

import sglang.srt.disaggregation.decode_schedule_batch_mixin as prebuilt_mod
from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_disagg, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm as SA
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
_Z = "already_computed host_loaded_length cached_tokens cached_tokens_device cached_tokens_host cached_tokens_storage retracted_stain is_retracted"
_N = "multimodal_inputs grammar hidden_states_tensor output_dsa_topk_indices"


def _req(rid="r0", plen=8, pre=2, idx=3, out=7, rb=None, **kw):
    kv = NS(req_pool_idx=idx, kv_committed_len=plen, retraction_backup=rb)
    d = {**dict.fromkeys(_Z.split(), 0), **dict.fromkeys(_N.split(), None), **kw}
    r = NS(rid=rid, kv=kv, prefix_len=pre, origin_input_ids=list(range(plen)), **d)
    r.output_ids, r.extend_len, r.swa_branching_seqlen = [out], plen - pre, 4
    r.fulfilled_storage_hit_len, r.finished = lambda _n: 0, lambda: False
    return r


def _sched(reqs, **kw):
    s, b = SchedulerDisaggregationDecodeMixin(), M(reqs=reqs, is_empty=lambda: False)
    ng = NS(enabled=False, engram_hasher=None, prepare_for_forward=lambda x, **_: x)
    s._get_new_prebuilt_batch, s._batch, s.forward_stream_ctx = lambda _: b, b, object()
    s.enable_overlap, s.enable_hisparse, s.spec_algorithm = True, False, SA.NONE
    s.kv_checksum_computer = s.chunked_req = s.draft_worker = None
    s.future_map, s.schedule_stream, s.forward_stream = M(), M(), M()
    s.ngram_embedding_manager = ng
    s.__dict__.update(kw)
    return s


class TestDecodeNonblockingPrebuilt(unittest.TestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def test_prepare_and_process_prebuilt_stream_split(self):
        in_seed, ev, ctx = [False], [], M()
        ctx.__enter__.side_effect = lambda: in_seed.__setitem__(0, True)
        ctx.__exit__.side_effect = lambda *_: in_seed.__setitem__(0, False)
        gram = NS(current_token=None, accept_token=M(), finished=False)
        r0, r1 = _req("r0", 10, 4, 1, 99, grammar=gram), _req("r1", 7, 0, 2, 7)
        b, fm = prebuilt_mod.ScheduleBatchDisaggregationDecodeMixin(), M()
        b.device, b.reqs, b.return_logprob = "cpu", [r0, r1], False
        b.model_config, b.spec_algorithm = NS(vocab_size=8), SA.NONE
        b.tree_cache, b.req_to_token_pool = M(), NS()
        b.prepare_for_prebuilt()
        got = (b.forward_mode, b.out_cache_loc, b.extend_num_tokens, b.prefix_lens)
        self.assertEqual(got, (ForwardMode.PREBUILT, None, 13, [4, 0]))
        fm.stash.side_effect = lambda *_: ev.append(("stash", in_seed[0]))
        with patch.object(prebuilt_mod, "checkpoint_kv_cache") as ckpt:
            ckpt.side_effect = lambda *_: ev.append(("ckpt", in_seed[0]))
            b.process_prebuilt(fm, seed_stream_ctx=ctx)
        exp = [("ckpt", False), ("ckpt", False), ("stash", True)]
        toks = fm.stash.call_args.args[1].bonus_tokens.tolist()
        self.assertEqual((ev, r0.swa_branching_seqlen, toks), (exp, None, [99, 7]))
        gram.accept_token.assert_called_once_with(99)

    def test_default_nonblocking_and_blocking_fallbacks(self):
        s = _sched([_req()])
        s.get_new_prebuilt_batch(NS())
        s.schedule_stream.wait_stream.assert_not_called()
        s.forward_stream.wait_stream.assert_called_once_with(s.schedule_stream)
        b, ctx = s._batch, s.forward_stream_ctx
        b.process_prebuilt.assert_called_once_with(s.future_map, seed_stream_ctx=ctx)
        b.req_pool_indices.record_stream.assert_called_once_with(s.forward_stream)
        b.seq_lens.record_stream.assert_called_once_with(s.forward_stream)
        for kw, req, dkw in (
            ({"spec_algorithm": SA.EAGLE}, _req(hidden_states_tensor=object()), {}),
            ({"enable_hisparse": True}, _req(), {}),
            ({"kv_checksum_computer": object()}, _req(), {}),
            ({}, _req(grammar=object()), {}),
            ({}, _req(rb=object()), {}),
            ({}, _req(), {"disaggregation_decode_enable_radix_cache": True}),
        ):
            s = _sched([req], **kw)
            with get_disagg().override(**dkw), patch.object(s, "_verify_kv_checksums"):
                s.get_new_prebuilt_batch(NS())
            s.schedule_stream.wait_stream.assert_called_once_with(s.forward_stream)
            s._batch.process_prebuilt.assert_called_once_with(s.future_map)


if __name__ == "__main__":
    unittest.main()
