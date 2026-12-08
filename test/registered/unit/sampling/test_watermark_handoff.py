import tempfile
import unittest
from array import array
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.arg_groups.fields.exec_ import ExecFeatures
from sglang.srt.sampling.watermarking.config import WatermarkRequestConfig
from sglang.srt.sampling.watermarking.gumbel import adapter as gumbel
from sglang.srt.sampling.watermarking.handoff import (
    WatermarkHandoff,
    WatermarkHandoffError,
)
from sglang.srt.sampling.watermarking.synthid import adapter as synthid
from sglang.srt.sampling.watermarking.synthid.algorithm import SynthIDConfig
from sglang.srt.sampling.watermarking.synthid.watermark import SynthIDWatermark
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _req(slot, tokens=()):
    return SimpleNamespace(
        kv=SimpleNamespace(req_pool_idx=slot),
        bootstrap_room=19,
        origin_input_ids=array("q", [4, 3, 2, 1]),
        output_ids=array("q", tokens),
        sampling_params=SimpleNamespace(top_k=4, watermark=None),
        pd_watermark_history=None,
        pd_watermark_seeded=False,
    )


def _gumbel(**kwargs):
    features = ExecFeatures(
        enable_watermark=True,
        watermark_default_enabled=True,
        watermark_key="123",
        watermark_max_probability=0.9,
        **kwargs,
    )
    engine = gumbel.make_engine(
        features, max_num_reqs=2, max_contexts_per_req=32, vocab_size=16, device="cpu"
    )
    return WatermarkHandoff(features, engine, gumbel, 32)


def _check_tp_transfer(rank, store):
    import torch.distributed as dist

    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.disaggregation.decode import DecodeRequest
    from sglang.srt.disaggregation.utils import MetadataBuffers, poll_and_all_reduce

    dist.init_process_group(
        "gloo",
        init_method="file://" + store,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        handoff = _gumbel()
        req = _req(0)
        req.bootstrap_host = "127.0.0.1"
        buffers = MetadataBuffers(
            size=1,
            hidden_size=2,
            hidden_states_dtype=torch.float32,
            max_sampling_mask_tokens=1,
            watermark_handoff=handoff,
        )
        buffers.bootstrap_room[0, 0] = req.bootstrap_room
        token = 4
        header = handoff.encode(req)
        buffers.output_ids[0, :6] = torch.tensor([token, *header])
        for corrupt in (False, True):
            transfer = DecodeRequest(
                req=req, kv_receiver=Mock(), metadata_buffer_index=0
            )
            transfer.kv_receiver.poll.return_value = KVPoll.Success
            if corrupt and rank == 1:
                buffers.output_ids[0, 2] ^= 1
            polls = poll_and_all_reduce(
                [transfer.kv_receiver], dist.group.WORLD, [transfer], buffers
            )
            assert polls == [KVPoll.Failed if corrupt else KVPoll.Success]
            assert bool(transfer.metadata_error) == (corrupt and rank == 1)
            if not corrupt:
                assert transfer.handoff_token == token
    finally:
        dist.destroy_process_group()


class TestWatermarkHandoff(unittest.TestCase):
    def test_one_corrupt_header_fails_the_transfer_on_both_ranks(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(
                _check_tp_transfer, args=(directory + "/store",), nprocs=2
            )

    def test_all_unmarked_eagle_admissions_remain_nonblocking(self):
        from sglang.srt.disaggregation import decode
        from sglang.srt.environ import envs

        scheduler = SimpleNamespace(
            pd_watermark=_gumbel(),
            enable_hisparse=False,
            spec_algorithm=Mock(is_eagle=lambda: True),
        )
        req = SimpleNamespace(
            grammar=None,
            output_dsa_topk_indices=None,
            kv=SimpleNamespace(retraction_backup=None),
            hidden_states_tensor=torch.zeros(1),
            pd_watermark_history=None,
        )
        with (
            envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.override(True),
            envs.SGLANG_ENABLE_NV_MEGA_PDDEC_RUNTIME_OPTIMIZATION.override(True),
            patch.object(
                decode,
                "get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_enable_radix_cache=False,
                    disaggregation_decode_host_receive_threshold=1,
                ),
            ),
            patch.object(
                decode,
                "get_schedule",
                return_value=SimpleNamespace(launches_before_result=True),
            ),
        ):
            check = (
                decode.SchedulerDisaggregationDecodeMixin._nonblocking_admit_in_scope
            )
            batch = SimpleNamespace(reqs=[req])
            self.assertTrue(check(scheduler, batch))
            req.pd_watermark_history = []
            self.assertFalse(check(scheduler, batch))

    def test_gumbel_prefill_and_retract_keep_only_admitted_contexts(self):
        handoff = _gumbel()
        engine = handoff.engine
        state = engine.state
        sender, receiver = _req(0), _req(1)
        slots = torch.tensor([0])
        info = SimpleNamespace(
            facts=SimpleNamespace(max_top_k=4),
            temperatures=torch.ones(1, 1),
            top_ks=torch.tensor([4]),
            top_ps=torch.ones(1),
            min_ps=torch.zeros(1),
        )
        for peaked in (False, True):
            with self.subTest(peaked=peaked):
                state.init_from_prompt(slots, [sender.origin_input_ids])
                logits = torch.zeros(1, 16)
                logits[0, 5] = 100.0 if peaked else 0.0
                state.force(
                    logits,
                    slots,
                    info,
                    torch.tensor([0x123]),
                    torch.tensor([4]),
                    torch.tensor([True]),
                )
                token = logits.argmax(-1)
                state.append(slots, token)
                sender.output_ids = receiver.output_ids = array("q", token.tolist())
                header = handoff.encode(sender)
                self.assertEqual(header[3], 0 if peaked else 1)
                handoff.receive(receiver, handoff, header, rebootstrap=False)
                handoff.restore([receiver])
                self.assertEqual(
                    engine.snapshot_history(receiver), engine.snapshot_history(sender)
                )
                self.assertTrue(
                    torch.equal(
                        state.contexts_tail(slots)[0],
                        state.contexts_tail(torch.tensor([1]))[0],
                    )
                )

        history = [0, -4, 13]
        state.init_from_prompt(torch.tensor([1]), [[8, 7, 6, 5]], [history])
        receiver.output_ids = array("q", [8, 7, 6, 5])
        handoff.save_for_retraction(receiver)
        # A rebootstrap computes a replacement first token, but decode already
        # committed its own output and must restore it into the new slot.
        handoff.receive(receiver, handoff, header, rebootstrap=True)
        receiver.kv.req_pool_idx = 0
        handoff.restore([receiver])
        self.assertEqual(engine.snapshot_history(receiver), history)
        self.assertEqual(state.contexts_tail(slots)[0].tolist(), [[8, 7, 6, 5]])

    def test_paused_waiter_keeps_host_history_until_its_slot_is_seeded(self):
        handoff = _gumbel()
        state = handoff.engine.state
        state.init_from_prompt(torch.tensor([0, 1]), [[1], [8]], [[7], [88, 99]])
        sender, waiter = _req(0, [3]), _req(1, [3])
        handoff.receive(waiter, handoff, handoff.encode(sender), rebootstrap=False)
        handoff.save_for_retraction(waiter)
        self.assertEqual(waiter.pd_watermark_history, [7])
        handoff.restore([waiter])
        state.init_from_prompt(torch.tensor([1]), [[3]], [[7, 11]])
        handoff.save_for_retraction(waiter)
        self.assertEqual(waiter.pd_watermark_history, [7, 11])
        # The old slot is reusable as soon as retraction saves the state.
        state.init_from_prompt(torch.tensor([1]), [[9]], [[22]])
        handoff.save_for_retraction(waiter)
        self.assertEqual(waiter.pd_watermark_history, [7, 11])

    def test_policy_must_match_even_on_rebootstrap(self):
        handoff = _gumbel()
        req = _req(0)
        header = handoff.encode(req)
        for other in (None, _gumbel(watermark_key_b="bb")):
            for retry in (False, True):
                with self.assertRaisesRegex(WatermarkHandoffError, "policy"):
                    WatermarkHandoff.receive(req, other, header, rebootstrap=retry)
        req.sampling_params.watermark = WatermarkRequestConfig(key="456")
        with self.assertRaises(WatermarkHandoffError):
            handoff.receive(req, handoff, header, rebootstrap=False)
        req.sampling_params.watermark = WatermarkRequestConfig(enabled=False)
        unmarked = handoff.encode(req)
        self.assertEqual(unmarked, (0,) * 5)
        handoff.receive(req, None, unmarked, rebootstrap=False)
        self.assertIsNone(req.pd_watermark_history)
        with self.assertRaises(WatermarkHandoffError):
            handoff.receive(req, handoff, header, rebootstrap=False)

    def test_synthid_restores_generated_tokens_on_first_admission_and_retry(self):
        for skip in (False, True):
            features = ExecFeatures(
                enable_watermark=True,
                watermark_algorithm="synthid",
                watermark_keys=[1, 2],
                watermark_default_enabled=True,
                watermark_skip_first_ngram_calls=skip,
            )
            config = SynthIDConfig(
                keys=(1, 2), context_history_size=3, skip_first_ngram_calls=skip
            )
            engine = synthid.SynthIDEngine(
                SynthIDWatermark(config, 2, "cpu"), allow_fused_sample=False
            )
            handoff = WatermarkHandoff(features, engine, synthid, 0)
            state = engine.watermark.state
            sender, receiver = _req(0), _req(1)
            for token in [7, 2, 7, 2, 7, 5, 6, 2, 7]:
                state.commit(torch.tensor([0]), torch.tensor([token]))
                receiver.output_ids.append(token)
                if len(receiver.output_ids) == 1:
                    handoff.receive(
                        receiver, handoff, handoff.encode(sender), rebootstrap=False
                    )
                state.seed(torch.tensor([1]), [[99] * 11])
                handoff.restore([receiver])
                for field in (
                    "context",
                    "context_history",
                    "history_cursor",
                    "num_calls",
                ):
                    rows = getattr(state, field)
                    self.assertTrue(torch.equal(rows[0], rows[1]), field)


if __name__ == "__main__":
    unittest.main()
