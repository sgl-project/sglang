"""Commit alignment and loss handling without a model or CUDA device."""

import queue
import tempfile
import threading
import time
import unittest
import weakref
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import msgspec
import torch
import zmq
from sglang_activation_monitor_sidecar.contract import (
    VERSION,
    Envelope,
    Gap,
    RequestEnd,
    RequestStart,
    Rows,
    decoder,
    encoder,
)
from sglang_activation_monitor_sidecar.transport import Publisher
from test_features import make_checkpoint, make_linear_checkpoint

from sglang.srt.activation_monitors.base import MonitorAllocation, TapSpec
from sglang.srt.activation_monitors.sidecar_binding import (
    FeatureOutput,
    RequestSnapshot,
    SidecarBinding,
    notify_lifecycle,
    validate_configuration,
)
from sglang.srt.mem_cache.kv.layout.mha import MHAView
from sglang.srt.mem_cache.kv.routed_cache import RoutedKVCache
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def binding(role="aggregated", page_size=1):
    result = object.__new__(SidecarBinding)
    result.producer_id, result.model_id, result.role = "producer", "model", role
    result.projectors = (
        ("probe", SimpleNamespace(compatibility_id="weights", finish=lambda _: None)),
    )
    result.started = {}
    result.scheduled = weakref.WeakKeyDictionary()
    result.epochs = weakref.WeakKeyDictionary()
    result.admitted = weakref.WeakSet()
    result.next_epoch = 0
    result.public_rid = str
    result.input_scores = False
    result.input_seen = set()
    result.input_origins = ()
    result.page_size = page_size
    return result


def feature_output(binding, features, tokens, positions, lengths, **kwargs):
    return FeatureOutput(
        binding,
        features,
        tokens,
        positions,
        lengths,
        origins=torch.stack((torch.ones_like(tokens), positions + 1), dim=-1),
        history=torch.tensor([[[1, max(1, int(positions.reshape(-1)[0]))]]]),
        request_rows=torch.zeros_like(tokens),
        **kwargs,
    )


def snapshot(*, tokens=(1, 2, 3, 4, 5), committed=1, epoch=0, finished=False):
    return RequestSnapshot(
        "key",
        "rid",
        None,
        epoch,
        3,
        tokens,
        len(tokens) - 3,
        committed,
        finished,
        False,
    )


class TestExport(unittest.TestCase):
    def test_selected_cache_computation_is_snapshotted_before_forward(self):
        self._check_cache_snapshot(unified=False)

    def test_unified_cache_snapshot_uses_physical_slots(self):
        self._check_cache_snapshot(unified=True)

    def _check_cache_snapshot(self, unified):
        b = binding()
        b.input_scores = True
        request_pool = SimpleNamespace(req_to_token=torch.tensor([[1, 2, 3, 4]]))
        # Unified request rows hold virtual slots; physical pages sit `offset`
        # pages later, and the sink page 0 stays put.
        offset = 4 if unified else 0
        prefix, output_slots = (
            slice(1 + offset, 3 + offset),
            slice(3 + offset, 5 + offset),
        )
        if unified:
            pool = object.__new__(MHAView)
            pool.page_size, pool.layer_num, pool.model_layer_ids = 1, 1, (3,)
            owner = object.__new__(RoutedKVCache)
            owner._arena = SimpleNamespace(backed_after_capture=True)
            owner.start_layer, owner.layer_transfer_counter = 0, None
            page_parts = {
                "full": SimpleNamespace(
                    tensors={"token_origins": torch.zeros(21, 1, 2, dtype=torch.int64)}
                )
            }
            storage = SimpleNamespace(
                owner="full",
                view=lambda name: pool,
                allocator=SimpleNamespace(arena=SimpleNamespace(page_parts=page_parts)),
            )
            v2p = torch.arange(17) + offset
            v2p[0] = 0
            runner_ids = SimpleNamespace(full_v2p_table=v2p)
            args = (storage, runner_ids)
            with self.assertRaisesRegex(ValueError, "sized before capture"):
                b.bind_cache(owner, request_pool, *args)
            owner._arena.backed_after_capture = False
        else:
            pool = object.__new__(MHATokenToKVPool)
            pool.size, pool.page_size, pool.device = 16, 1, "cpu"
            pool.layer_num, pool.model_layer_ids = 1, (3,)
            pool.post_capture_active = False
            owner = object.__new__(SWAKVPool)
            owner.full_kv_pool, owner.start_layer = pool, 0
            owner.layer_transfer_counter = None
            pool.get_kv_size_bytes = lambda: (100, 100)
            pool.memory_saver_adapter = SimpleNamespace(region=lambda _: nullcontext())
            args = ()
        with get_parallel().override(
            tp_group=SimpleNamespace(broadcast_object=lambda _: 123 << 64)
        ):
            b.bind_cache(owner, request_pool, *args)
        if unified:
            # Adopted from the arena, not allocated: moves and resets follow it.
            origins = page_parts["full"].tensors["token_origins"]
            self.assertEqual(pool.token_origins.data_ptr(), origins.data_ptr())
        else:
            self.assertEqual(pool.host_capacity_bytes, 200 + 17 * 16)
        b.publisher, b.history_window = object(), 2
        b.buffers = (torch.ones(4, 2),)
        waited = []

        def restore(layer):
            waited.append(layer)
            pool.token_origins[prefix] = torch.tensor([[10, 1], [10, 2]])

        owner.layer_transfer_counter = SimpleNamespace(wait_until=restore)
        batch = SimpleNamespace(
            rids=["rid"],
            forward_mode=ForwardMode.EXTEND,
            input_ids=torch.tensor([3, 4]),
            positions=torch.tensor([2, 3]),
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([4]),
            extend_seq_lens=torch.tensor([2]),
            extend_seq_lens_cpu=[2],
            extend_prefix_lens_cpu=[2],
            # Write slots are already physical.
            out_cache_loc=torch.tensor([3, 4]) + offset,
        )
        b.prepare(batch)
        self.assertEqual(waited, [3])
        owner.layer_transfer_counter = None
        # The cache can choose a different canonical prefix after this forward.
        pool.token_origins[prefix] = torch.tensor([[20, 1], [20, 2]])
        output = b.result(batch, None)
        messages = list(output.messages([snapshot(committed=0)]))
        self.assertEqual(
            messages[0].input_origins,
            torch.tensor([[10, 1], [10, 2]], dtype=torch.int64).numpy().tobytes(),
        )
        self.assertTrue(messages[0].input_scores)
        self.assertEqual(messages[0].cache_page_size, pool.page_size)
        rows = messages[-1]
        self.assertEqual(rows.history_origins, ((10, 1), (10, 2)))
        self.assertEqual(rows.origins, ((123, 0), (123, 1)))
        torch.testing.assert_close(pool.token_origins[output_slots], output.origins)
        b.prepare(batch)
        recomputed = b.result(batch, None)
        self.assertEqual(recomputed.input_origins, (None,))
        self.assertFalse(torch.equal(output.origins, recomputed.origins))
        self.assertEqual(recomputed.history.tolist(), [[[20, 1], [20, 2]]])
        torch.testing.assert_close(
            pool.token_origins[0], torch.zeros(2, dtype=torch.int64)
        )
        # Nonpublishing TP ranks still stamp and restore the same KV identities.
        b.publisher = None
        b.next_origin = 123 << 64
        b.prepare(batch)
        self.assertIsNone(b.result(batch, None))
        torch.testing.assert_close(pool.token_origins[output_slots], output.origins)
        self.assertEqual(b.history.tolist(), [[[20, 1], [20, 2]]])

    def test_unbound_unified_pages_read_the_unavailable_sink(self):
        b = binding()
        b.page_size = 2
        b.history_v2p = torch.tensor([0, 3, -1])
        # Virtual page 1 maps to physical page 3; unbound page 2 maps to slot 0.
        self.assertEqual(
            b._physical_slots(torch.tensor([2, 3, 4, 5])).tolist(), [6, 7, 0, 0]
        )

    def test_new_admission_and_retraction_have_distinct_epochs(self):
        class Request:
            retraction_count = 0

        b, first, second = binding(), Request(), Request()
        old = b.epoch(first)
        self.assertEqual(b.epoch(first), old)
        self.assertGreater(b.epoch(second), old)
        first.retraction_count += 1
        self.assertGreater(b.epoch(first), b.epoch(second))

    def test_binding_validates_width_and_fingerprints_capture_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            make_checkpoint(Path(directory), hidden_size=6)
            cfg = SimpleNamespace(
                activation_monitor_sidecar_probes=[
                    {"name": "probe", "checkpoint": directory}
                ],
                activation_monitor_sidecar_endpoint="tcp://localhost:5557",
                activation_monitor_sidecar_queue_bytes=1024,
                activation_monitor_sidecar_input_scores=False,
            )
            model = SimpleNamespace(
                model_path="model",
                dtype=torch.bfloat16,
                quantization=None,
                hf_config=SimpleNamespace(),
            )
            tap = TapSpec(
                "layer.1.input", 1, "layer_input", "residual", (2, 3), torch.float32
            )
            with (
                patch(
                    "sglang.srt.activation_monitors.sidecar_binding.get_observability",
                    return_value=cfg,
                ),
                patch(
                    "sglang.srt.activation_monitors.sidecar_binding.get_disagg",
                    return_value=SimpleNamespace(disaggregation_mode="null"),
                ),
                patch(
                    "sglang.srt.activation_monitors.sidecar_binding.envs.SGLANG_RUST_SERVER.get",
                    return_value=False,
                ),
                patch("sglang.srt.activation_monitors.sidecar_binding.Publisher"),
                patch(
                    "sglang.srt.activation_monitors.sidecar_binding._active_binding",
                    None,
                ),
            ):
                identities = set()
                for changes in (
                    {},
                    {"token_shape": (3, 2)},
                    {"dtype": torch.bfloat16},
                    {"feature_order": "reversed_streams"},
                ):
                    current = msgspec.structs.replace(tap, **changes)
                    allocation = MonitorAllocation(
                        2, torch.device("cpu"), {tap.tap_id: current}, tp_rank=1
                    )
                    result = SidecarBinding(allocation, model, "revision")
                    self.assertEqual(result.tap_ids, (tap.tap_id,))
                    self.assertEqual(result.buffers, ())
                    with patch.object(
                        result.projectors[0][1], "project", side_effect=AssertionError
                    ):
                        result.on_tap(tap.tap_id, torch.ones(2, *current.token_shape))
                    publishing = SidecarBinding(
                        msgspec.structs.replace(allocation, tp_rank=0),
                        model,
                        "revision",
                    )
                    self.assertEqual(result.model_id, publishing.model_id)
                    self.assertEqual(result.history_window, publishing.history_window)
                    identities.add(result.model_id)
                self.assertEqual(len(identities), 4)
                wrong = msgspec.structs.replace(tap, token_shape=(3,))
                with self.assertRaisesRegex(ValueError, "matching replicated residual"):
                    SidecarBinding(
                        msgspec.structs.replace(
                            allocation, tap_specs={tap.tap_id: wrong}
                        ),
                        model,
                        "revision",
                    )
                make_linear_checkpoint(Path(directory), widths=(6, 5))
                final = TapSpec(
                    "model.final_residual", 4, "final", "residual", (5,), torch.float32
                )
                allocation = MonitorAllocation(
                    2, torch.device("cpu"), {tap.tap_id: tap, final.tap_id: final}
                )
                result = SidecarBinding(allocation, model, "revision")
                self.assertEqual(result.tap_ids, (final.tap_id, tap.tap_id))
                self.assertEqual(len(result.buffers), 1)
                with self.assertRaisesRegex(ValueError, "matching replicated residual"):
                    SidecarBinding(
                        msgspec.structs.replace(
                            allocation,
                            tap_specs={tap.tap_id: tap, final.tap_id: wrong},
                        ),
                        model,
                        "revision",
                    )

    def test_chunked_extend_and_retraction(self):
        b = binding()
        first = feature_output(
            b,
            (torch.tensor([[1.0, 2.0], [3.0, 4.0]]),),
            torch.tensor([1, 2]),
            torch.tensor([0, 1]),
            (2,),
        )
        events = list(first.messages([snapshot(committed=0)]))
        self.assertIsInstance(events[0], RequestStart)
        self.assertEqual(events[0].cached_prefix_len, 0)
        self.assertEqual(events[1].token_ids, (1, 2))
        last = feature_output(
            b, (torch.ones(1, 2),), torch.tensor([3]), torch.tensor([2]), (1,)
        )
        events = list(last.messages([snapshot()]))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].start_position, 2)
        events = list(last.messages([snapshot(epoch=1)]))
        self.assertEqual(events[0].reason, "retracted")
        self.assertEqual(events[1].token_ids, (1, 2))
        self.assertEqual(events[1].cached_prefix_len, 2)

    def test_verify_acceptance_and_finish_trim(self):
        b = binding()
        verify = feature_output(
            b,
            (torch.arange(12.0).view(6, 2),),
            torch.tensor([3, 9, 4, 5, 7, 8]),
            torch.tensor([2, 3, 3, 4, 3, 4]),
            None,
        )
        accepted = verify.select_rows(torch.tensor([[0, 2, 3, -1]]))
        events = list(accepted.messages([snapshot(committed=2, finished=True)]))
        self.assertEqual(events[1].token_ids, (3, 4))
        self.assertEqual(events[1].features[0].shape, (2, 2))
        self.assertEqual(events[1].origins, ((1, 3), (1, 4)))
        self.assertEqual(events[2].reason, "finished")
        self.assertNotIn(5, events[1].token_ids)

    def test_finished_verify_exports_owned_tail_but_not_overlap_or_rejected_rows(self):
        class Request:
            rid, bootstrap_room, retraction_count = "rid", None, 0
            origin_input_ids, output_ids, finished_len = [1, 2, 3], [4, 5, 99], 2
            finished_reason = SimpleNamespace(to_json=lambda: {"type": "length"})
            lora_id = input_embeds = multimodal_inputs = positional_embed_overrides = (
                None
            )

            def finished(self):
                return True

        for owned, expected in ((3, (3, 4)), (4, (3, 4)), (5, (3, 4, 5))):
            with self.subTest(owned=owned):
                req, b, jobs = Request(), binding(), []
                req.owned_kv_len = lambda: owned
                b.publisher = SimpleNamespace(
                    submit=lambda job, size, requests: jobs.append(job) or True
                )
                output = feature_output(
                    b,
                    (torch.arange(8.0).view(4, 2),),
                    torch.tensor([3, 4, 5, 99]),
                    torch.tensor([2, 3, 4, 5]),
                    None,
                ).select_rows(torch.tensor([[0, 1, 2, -1]]))
                output.consume(
                    SimpleNamespace(reqs=[req]),
                    [SimpleNamespace(output_index=0, token_ids=(4, 5))],
                )
                events = list(jobs.pop()())
                self.assertEqual(events[1].token_ids, expected)
                self.assertEqual(events[1].output_length, 2)
                self.assertEqual(events[2].reason, "finished")
                self.assertEqual(
                    decoder.decode(
                        encoder.encode(Envelope(VERSION, 0, events[1]))
                    ).message,
                    events[1],
                )
                output.consume(SimpleNamespace(reqs=[req]), [None])
                self.assertEqual(list(jobs.pop()()), [])

    def test_finished_mixed_tail_preserves_packed_prefill_rows(self):
        values = torch.arange(12.0).view(6, 2)
        output = feature_output(
            binding(),
            (values,),
            torch.tensor([99, 1, 2, 1, 2, 3]),
            torch.tensor([8, 0, 1, 0, 1, 2]),
            (1, 2, 3),
        )
        requests = [
            replace(  # Late mixed-decode result after the preceding finish.
                snapshot(committed=0, finished=True), tokens=(99,), token_offset=8
            ),
            replace(snapshot(tokens=(1, 2, 3), committed=0), key="middle"),
            replace(
                snapshot(tokens=(1, 2, 3), committed=0, finished=True), key="empty"
            ),
        ]
        events = list(output.messages(requests))
        self.assertEqual(
            [type(e) for e in events],
            [RequestStart, Rows, RequestStart, Rows, RequestEnd],
        )
        self.assertEqual([e.key for e in events], ["middle"] * 2 + ["empty"] * 3)
        for row, selection in ((events[1], slice(1, 3)), (events[3], slice(3, 6))):
            self.assertEqual(
                row.token_ids, (1, 2, 3)[: selection.stop - selection.start]
            )
            self.assertEqual(
                row.features[0].data,
                values[selection].view(torch.uint8).numpy().tobytes(),
            )
        self.assertEqual(events[3].output_length, 0)
        self.assertEqual(events[4].reason, "finished")

    def test_batched_serialization_keeps_request_and_probe_boundaries(self):
        for packed in (True, False):
            with self.subTest(packed=packed):
                b = binding()
                b.projectors += (("second", b.projectors[0][1]),)
                values = tuple(
                    torch.arange(24, dtype=dtype).view(6, 4)[:, ::2]
                    for dtype in (torch.float32, torch.bfloat16)
                )
                tokens = torch.arange(1, 7)
                positions = torch.arange(6)
                origins = torch.stack((tokens, positions), dim=-1)
                request_rows = torch.tensor([0, 0, 0, 1, 1, 1])
                output = FeatureOutput(
                    b,
                    values if packed else tuple(v.view(2, 3, 2) for v in values),
                    tokens if packed else tokens.view(2, 3),
                    positions if packed else positions.view(2, 3),
                    (3, 3) if packed else None,
                    origins=origins if packed else origins.view(2, 3, 2),
                    history=torch.tensor([[[10, 1], [10, 2]], [[20, 1], [20, 2]]]),
                    request_rows=request_rows if packed else request_rows.view(2, 3),
                )
                requests = [
                    snapshot(tokens=(1, 2, 3), committed=2),
                    replace(
                        snapshot(tokens=(1, 2, 3, 4, 5, 6), committed=1), key="other"
                    ),
                ]
                rows = [e for e in output.messages(requests) if isinstance(e, Rows)]
                self.assertEqual(len(rows), 2)
                for i, row in enumerate(rows):
                    count = 3 if packed else requests[i].committed
                    selection = slice(i * 3, i * 3 + count)
                    self.assertEqual(row.token_ids, tuple(tokens[selection].tolist()))
                    self.assertEqual(
                        row.origins, tuple(map(tuple, origins[selection].tolist()))
                    )
                    self.assertEqual(
                        row.history_origins, () if i == 0 else ((20, 1), (20, 2))
                    )
                    for feature, expected in zip(row.features, values, strict=True):
                        self.assertEqual(feature.shape, (count, 2))
                        self.assertEqual(
                            feature.data,
                            expected[selection]
                            .contiguous()
                            .view(torch.uint8)
                            .numpy()
                            .tobytes(),
                        )

    def test_decode_pd_handoff_and_wire(self):
        b = binding("prefill")
        output = feature_output(
            b, (torch.ones(1, 2),), torch.tensor([3]), torch.tensor([2]), (1,)
        )
        events = list(output.messages([snapshot()]))
        self.assertEqual(events[0].role, "prefill")
        self.assertEqual(events[-1].reason, "handed_off")
        for sequence, event in enumerate(events):
            self.assertEqual(
                decoder.decode(
                    encoder.encode(Envelope(VERSION, sequence, event))
                ).message,
                event,
            )
        decode = feature_output(
            binding("decode"),
            (torch.ones(1, 2),),
            torch.tensor([4]),
            torch.tensor([3]),
            None,
        )
        events = list(decode.messages([snapshot()]))
        self.assertEqual(events[0].cached_prefix_len, 3)
        self.assertEqual(events[1].token_ids, (4,))
        payload = msgspec.msgpack.decode(
            encoder.encode(Envelope(VERSION, 0, events[1]))
        )
        payload["message"].pop("output_length")
        self.assertEqual(decoder.decode(encoder.encode(payload)).message, events[1])
        payload["version"] = VERSION + 1
        with self.assertRaises(msgspec.ValidationError):
            decoder.decode(encoder.encode(payload))

    def test_request_start_exports_bound_page_size_for_each_role(self):
        for role in ("aggregated", "prefill", "decode"):
            for page_size in (1, 64, 128):
                with self.subTest(role=role, page_size=page_size):
                    start = next(binding(role, page_size).start(snapshot(), 3))
                    self.assertEqual(start.cache_page_size, page_size)
                    self.assertEqual(
                        decoder.decode(
                            encoder.encode(Envelope(VERSION, 0, start))
                        ).message,
                        start,
                    )

    def test_wire_version_one_accepts_optional_page_size(self):
        self.assertEqual(VERSION, 2)
        start = next(binding(page_size=64).start(snapshot(), 3))
        messages = (
            start,
            Rows("key", 3, (4,), (), 0.0, "producer"),
            RequestEnd("key", "finished", 1, "producer"),
            Gap("key", 3, "producer"),
        )
        for sequence, message in enumerate(messages):
            payload = msgspec.msgpack.decode(
                encoder.encode(Envelope(VERSION, sequence, message))
            )
            if isinstance(message, RequestStart):
                payload["message"].pop("cache_page_size")
                expected = msgspec.structs.replace(message, cache_page_size=None)
            else:
                expected = message
            self.assertEqual(decoder.decode(encoder.encode(payload)).message, expected)
            for version in (0, VERSION + 1):
                payload["version"] = version
                with self.assertRaises(msgspec.ValidationError):
                    decoder.decode(encoder.encode(payload))

    def test_wire_validates_page_size_and_still_rejects_unknown_fields(self):
        start = next(binding(page_size=64).start(snapshot(), 3))
        payload = msgspec.msgpack.decode(encoder.encode(Envelope(VERSION, 0, start)))
        for value in (0, -1, True, "64", 64.0):
            with self.subTest(page_size=value):
                payload["message"]["cache_page_size"] = value
                with self.assertRaises(msgspec.ValidationError):
                    decoder.decode(encoder.encode(payload))
        payload["message"]["cache_page_size"] = None
        self.assertIsNone(
            decoder.decode(encoder.encode(payload)).message.cache_page_size
        )
        payload["message"]["unknown_field"] = 64
        with self.assertRaises(msgspec.ValidationError):
            decoder.decode(encoder.encode(payload))

    def test_adapter_identity_scopes_prefix_history_and_pd_handoff(self):
        namespaces = []
        for adapter in (None, "adapter-a", "adapter-b", "reloaded-a"):
            req = replace(snapshot(), lora_id=adapter)
            prefill = list(binding("prefill").start(req, 3))[0]
            decode = list(binding("decode").start(req, 3))[0]
            self.assertEqual(prefill.model_id, decode.model_id)
            namespaces.append(prefill.model_id)
        self.assertEqual(namespaces[0], "model")
        self.assertEqual(len(set(namespaces)), 4)

    def test_pd_handoff_only_terminal_is_idempotent_and_retries_queue_failure(self):
        class Req:
            rid, bootstrap_room, retraction_count = "client", 42, 0
            lora_id = "adapter-a"
            origin_input_ids, output_ids, finished_len = [1, 2, 3], [4], 1
            input_embeds = multimodal_inputs = positional_embed_overrides = None
            finished_reason = SimpleNamespace(to_json=lambda: {"type": "length"})

            def finished(self):
                return True

        req, b, pending = Req(), binding("decode"), []
        b.admitted.add(req)
        b.publisher = SimpleNamespace(submit=lambda event, size, requests: False)
        with patch("sglang.srt.activation_monitors.sidecar_binding._active_binding", b):
            notify_lifecycle([req])
            self.assertNotIn(req, b.scheduled)
            b.publisher.submit = lambda event, size, requests: (
                pending.append(event) or True
            )
            notify_lifecycle([req])
            notify_lifecycle([req])  # Repeat before the publisher consumes the queue.
            events = [event for generate in pending for event in generate()]
            self.assertEqual([type(e) for e in events], [RequestStart, RequestEnd])
            self.assertEqual(events[0].token_ids, (1, 2, 3))
            self.assertEqual(events[0].cached_prefix_len, 3)
            self.assertEqual(
                events[0].model_id,
                list(binding().start(replace(snapshot(), lora_id=req.lora_id), 3))[
                    0
                ].model_id,
            )
            self.assertEqual(events[1].output_length, 1)
            pending.clear()
            notify_lifecycle([req])  # An already completed request must not reopen.
            self.assertEqual([e for generate in pending for e in generate()], [])
            normal = Req()
            b.scheduled[normal] = 0
            pending.clear()
            notify_lifecycle([normal])
            self.assertEqual([e for generate in pending for e in generate()], [])
            for field in (
                "input_embeds",
                "multimodal_inputs",
                "positional_embed_overrides",
            ):
                pending.clear()
                non_token = Req()
                b.admitted.add(non_token)
                setattr(non_token, field, object())
                notify_lifecycle([non_token])
                events = [e for generate in pending for e in generate()]
                self.assertEqual(
                    [type(e) for e in events], [RequestStart, Gap, RequestEnd]
                )

    def test_invalid_alignment_gaps(self):
        output = feature_output(
            binding(),
            (torch.ones(2, 2),),
            torch.tensor([3, 5]),
            torch.tensor([2, 4]),
            (2,),
        )
        self.assertIsInstance(list(output.messages([snapshot()]))[0], Gap)

    def test_embedding_inputs_require_uncached_aggregate_generation(self):
        for role, no_cache, speculation, retractions, field, allowed in (
            ("aggregated", True, None, 0, "input_embeds", True),
            ("aggregated", False, None, 0, "input_embeds", False),
            ("aggregated", True, "DFLASH", 0, "input_embeds", False),
            ("aggregated", True, None, 1, "input_embeds", False),
            ("prefill", True, None, 0, "input_embeds", False),
            ("decode", True, None, 0, "input_embeds", False),
            ("aggregated", True, None, 0, "multimodal_inputs", False),
            ("aggregated", True, None, 0, "positional_embed_overrides", False),
        ):
            with (
                self.subTest(
                    role=role,
                    no_cache=no_cache,
                    speculation=speculation,
                    retractions=retractions,
                    field=field,
                ),
                patch(
                    "sglang.srt.activation_monitors.sidecar_binding.get_memory",
                    return_value=SimpleNamespace(disable_radix_cache=no_cache),
                ),
                patch(
                    "sglang.srt.activation_monitors.sidecar_binding.get_spec",
                    return_value=SimpleNamespace(speculative_algorithm=speculation),
                ),
            ):
                req = SimpleNamespace(
                    input_embeds=None,
                    multimodal_inputs=None,
                    positional_embed_overrides=None,
                    retraction_count=retractions,
                )
                setattr(req, field, object())
                self.assertEqual(binding(role).supports_inputs(req), allowed)

    def test_unsupported_inputs_are_unavailable(self):
        output = feature_output(
            binding(), (torch.ones(1, 2),), torch.tensor([3]), torch.tensor([2]), (1,)
        )
        events = list(output.messages([replace(snapshot(), supported_inputs=False)]))
        self.assertIsInstance(events[0], RequestStart)
        self.assertIsInstance(events[1], Gap)
        self.assertFalse(any(isinstance(event, Rows) for event in events))

    def test_queue_overflow_never_materializes(self):
        publisher = object.__new__(Publisher)
        publisher.byte_limit = 1024
        publisher._bytes = 0
        publisher._lock = threading.Lock()
        publisher._queue = queue.Queue()
        publisher._gap = False
        publisher._gaps, publisher._gap_bytes = set(), 0
        self.assertTrue(publisher.submit(lambda: (), 1024))
        self.assertFalse(publisher.submit(lambda: (), 1, ()))
        self.assertFalse(publisher._gap)
        self.assertEqual(publisher._gaps, set())
        self.assertFalse(
            publisher.submit(
                lambda: self.fail("must not run on scheduler"), 1, (("lost", 7),)
            )
        )
        self.assertEqual(publisher._gaps, {("lost", 7)})
        self.assertFalse(publisher._gap)
        for epoch in range(20):
            self.assertFalse(publisher.submit(lambda: (), 1, (("lost", epoch),)))
        self.assertTrue(publisher._gap)
        self.assertLessEqual(publisher._gap_bytes, publisher.byte_limit)
        self.assertLessEqual(len(publisher._gaps), 4)
        self.assertEqual(publisher._bytes, 1024)

    def test_callback_failure_is_scoped_after_partial_export(self):
        context = zmq.Context()
        receiver = context.socket(zmq.PULL)
        receiver.setsockopt(zmq.RCVTIMEO, 2000)
        port = receiver.bind_to_random_port("tcp://127.0.0.1")
        publisher = Publisher(f"tcp://127.0.0.1:{port}", "producer", 1024)
        first = RequestEnd("lost", "retracted", 1, "producer", 7)

        def messages():
            yield first
            raise RuntimeError("injected export failure")

        try:
            self.assertTrue(publisher.submit(messages, 512, (("lost", 7),)))
            for sequence, expected in enumerate((first, Gap("lost", 0, "producer", 7))):
                event = decoder.decode(receiver.recv())
                self.assertEqual(event.sequence, sequence)
                self.assertEqual(event.message, expected)
            self.assertTrue(publisher.submit(lambda: (), 512, (("healthy", 8),)))
        finally:
            publisher.close()
            receiver.close(linger=0)
            context.term()

    def test_transport_preserves_healthy_terminal_bursts(self):
        context = zmq.Context()
        receiver = context.socket(zmq.PULL)
        receiver.setsockopt(zmq.RCVTIMEO, 2000)
        port = receiver.bind_to_random_port("tcp://127.0.0.1")
        publisher = Publisher(f"tcp://127.0.0.1:{port}", "producer", 1 << 20)
        b = binding()
        output = feature_output(
            b, (torch.ones(1, 2),), torch.tensor([3]), torch.tensor([2]), (1,)
        )
        events = list(output.messages([snapshot(finished=True)])) * 32
        try:
            self.assertTrue(publisher.submit(lambda: iter(events), 1 << 19))
            for sequence, expected in enumerate(events):
                actual = decoder.decode(receiver.recv())
                self.assertEqual(actual.sequence, sequence)
                self.assertEqual(actual.message, expected)
                time.sleep(0.001)
        finally:
            publisher.close()
            receiver.close(linger=0)
            context.term()

    def test_transport_outage_is_bounded_and_recovers_with_gap(self):
        context = zmq.Context()
        receiver = context.socket(zmq.PULL)
        port = receiver.bind_to_random_port("tcp://127.0.0.1")
        receiver.close(linger=0)
        publisher = Publisher(f"tcp://127.0.0.1:{port}", "producer", 1024)
        entered = threading.Event()
        release = threading.Event()

        def messages():
            entered.set()
            release.wait(2)
            yield Gap("request", 1, "producer")

        try:
            self.assertTrue(publisher.submit(messages, 1024))
            self.assertTrue(entered.wait(1))
            self.assertFalse(publisher.submit(lambda: (), 1024))
            release.set()
            time.sleep(0.15)
            self.assertEqual(publisher._bytes, 1024)
            receiver = context.socket(zmq.PULL)
            receiver.setsockopt(zmq.RCVTIMEO, 2000)
            receiver.bind(f"tcp://127.0.0.1:{port}")
            event = decoder.decode(receiver.recv())
            self.assertEqual(event.sequence, 0)
            self.assertEqual(event.message.key, "request")
            event = decoder.decode(receiver.recv())
            self.assertIsInstance(event.message, Gap)
            self.assertIsNone(event.message.key)
            self.assertGreater(event.sequence, 0)
            self.assertTrue(
                publisher.submit(lambda: iter([Gap("healthy", 0, "producer")]), 1024)
            )
            while True:
                event = decoder.decode(receiver.recv())
                if event.message.key == "healthy":
                    break
                self.assertIsNone(event.message.key)
        finally:
            release.set()
            publisher.close()
            receiver.close(linger=0)
            context.term()

    def test_transport_delay_preserves_rows_and_close_interrupts_wait(self):
        context = zmq.Context()
        receiver = context.socket(zmq.PULL)
        port = receiver.bind_to_random_port("tcp://127.0.0.1")
        receiver.close(linger=0)
        publisher = Publisher(f"tcp://127.0.0.1:{port}", "producer", 128 * 256)
        event = RequestEnd("request", "finished", 1, "producer")
        try:
            # A C128 terminal burst fits in 32 KiB; a separate job-count cap
            # must not drop it. Tiny jobs still pay the queue metadata charge.
            for _ in range(128):
                self.assertTrue(publisher.submit(lambda: iter([event]), 1))
            time.sleep(0.15)
            self.assertEqual(publisher._bytes, 128 * 256)
            self.assertFalse(publisher._gap)
            receiver = context.socket(zmq.PULL)
            receiver.setsockopt(zmq.RCVTIMEO, 2000)
            receiver.bind(f"tcp://127.0.0.1:{port}")
            for sequence in range(128):
                received = decoder.decode(receiver.recv())
                self.assertEqual(received.sequence, sequence)
                self.assertEqual(received.message, event)
        finally:
            publisher.close()
            receiver.close(linger=0)
            context.term()
        publisher = Publisher(f"tcp://127.0.0.1:{port}", "producer", 256)
        try:
            self.assertTrue(publisher.submit(lambda: iter([event]), 1))
            time.sleep(0.15)
        finally:
            publisher.close()
        self.assertFalse(publisher._thread.is_alive())

    def test_host_commit_snapshot_and_prefix_queue_accounting(self):
        class Request:
            def finished(self):
                return False

        b = binding()
        b.scheduled = weakref.WeakKeyDictionary()
        b.public_rid = lambda rid: "public-rid"
        jobs = []
        b.publisher = SimpleNamespace(
            submit=lambda job, size, requests: (
                jobs.append((job, size, requests)) or True
            )
        )
        req = Request()
        req.rid, req.bootstrap_room, req.retraction_count = "rid", None, 0
        req.origin_input_ids = [1] * 8192
        req.output_ids = [2]
        req.finished_len = req.finished_reason = None
        req.lora_id = "adapter-a"
        req.input_embeds = req.multimodal_inputs = req.positional_embed_overrides = None
        # Delivery opt-out cannot suppress features needed by later prefix hits.
        req.return_activation_monitors = False
        output = feature_output(
            b,
            (torch.ones(1, 2),),
            torch.tensor([1]),
            torch.tensor([8191]),
            (1,),
            prefixes=(8191,),
        )
        output.copy_to_host(lambda _: self.fail("scheduler must not copy features"))
        output.consume(
            SimpleNamespace(reqs=[req]),
            [SimpleNamespace(output_index=0, token_ids=(2,))],
        )
        req.lora_id = "reloaded-a"
        events = list(jobs[0][0]())
        self.assertEqual(events[0].key, req.rid)
        self.assertEqual(events[0].rid, "public-rid")
        self.assertEqual(events[1].rid, "public-rid")
        self.assertEqual(events[0].cached_prefix_len, 8191)
        self.assertEqual(
            events[0].model_id,
            list(binding().start(replace(snapshot(), lora_id="adapter-a"), 3))[
                0
            ].model_id,
        )
        self.assertGreaterEqual(jobs[0][1], 8192 * 8)
        self.assertEqual(tuple(jobs[0][2]), ((req.rid, events[0].epoch),))
        req.output_ids.append(3)
        output = feature_output(
            b, (torch.ones(1, 2),), torch.tensor([2]), torch.tensor([8192]), None
        )
        output.consume(
            SimpleNamespace(reqs=[req]),
            [SimpleNamespace(output_index=1, token_ids=(3,))],
        )
        events = list(jobs[1][0]())
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].token_ids, (2,))
        self.assertLess(jobs[1][1], 1024)

    def test_admission(self):
        config = SimpleNamespace(
            activation_monitor_sidecar_probes=[
                {"name": "probe", "checkpoint": "/probe"}
            ],
            activation_monitor_sidecar_endpoint="tcp://localhost:5557",
            activation_monitor_sidecar_queue_bytes=1024,
            activation_monitor_sidecar_input_scores=False,
            device="cuda",
            pp_size=1,
            attn_cp_size=1,
            dcp_size=1,
            enable_prefill_cp=False,
            attn_dp_size=1,
            enable_layernorm_sp=False,
            disable_attn_tp_gather=False,
            moe_a2a_backend="none",
            moe_dense_tp_size=None,
            is_embedding=False,
            enable_lora=False,
            lora_paths=None,
            dllm_algorithm=None,
            speculative_algorithm="EAGLE3",
            enable_two_batch_overlap=False,
            enable_nvidia_megakernel=False,
            enable_amd_monokernel=False,
            disaggregation_mode="prefill",
            enable_pd_role_switch=False,
            disaggregation_transfer_backend="mooncake",
            enable_unified_memory=False,
            enable_hierarchical_cache=False,
            hicache_storage_backend=None,
            kv_cache_dtype="fp8_e4m3",
            disaggregation_decode_host_receive_threshold=1,
            disaggregation_decode_enable_offload_kvcache=False,
        )
        for backend in ("mooncake", "nixl"):
            config.disaggregation_transfer_backend = backend
            validate_configuration(config)
        config.enable_lora, config.lora_paths = True, ["adapter"]
        validate_configuration(config)
        for field, value in (
            ("pp_size", 2),
            ("attn_cp_size", 2),
            ("speculative_algorithm", "UNKNOWN"),
            ("disaggregation_transfer_backend", "mori"),
            ("disaggregation_transfer_backend", "unknown"),
        ):
            original = getattr(config, field)
            setattr(config, field, value)
            with self.assertRaisesRegex(ValueError, "Unqualified"):
                validate_configuration(config)
            setattr(config, field, original)
        config.disaggregation_mode = "null"
        config.enable_unified_memory = config.enable_hierarchical_cache = True
        for algorithm, dtype in (
            ("DFLASH", "fp8_e4m3"),
            ("EAGLE3", "fp8_e4m3"),
            (None, "mxfp8"),
        ):
            config.speculative_algorithm, config.kv_cache_dtype = algorithm, dtype
            config.hicache_storage_backend = None
            validate_configuration(config)
            config.hicache_storage_backend = "file"
            with self.assertRaisesRegex(ValueError, "unified HiCache layout"):
                validate_configuration(config)


class TestMonitorOriginParallelInfo(unittest.TestCase):
    def test_layout_mismatch_preserves_the_relevant_configuration_hint(self):
        from sglang.srt.disaggregation.common.conn import CommonKVManager

        manager = object.__new__(CommonKVManager)
        manager.kv_args = SimpleNamespace(page_size=1, state_types=[])
        manager.prefill_info_table = {}
        response = Mock(status_code=200)
        for local, remote, hint in (
            ("v4", "v4-hnd", "KV layout"),
            (
                None,
                "mha-unified-origins-v1",
                "same KV representation and token metadata",
            ),
            (
                "mha-unified-origins-v1",
                "mha-nhd-origins-v1",
                "same KV representation and token metadata",
            ),
        ):
            manager.kv_layout = local
            response.json.return_value = dict(
                attn_tp_size=1,
                attn_cp_size=1,
                dp_size=1,
                pp_size=1,
                page_size=1,
                kv_cache_dtype=None,
                kv_layout=remote,
                follow_bootstrap_room=True,
            )
            with (
                self.subTest(local=local, remote=remote),
                patch(
                    "sglang.srt.disaggregation.common.conn.requests.get",
                    return_value=response,
                ),
                self.assertRaisesRegex(RuntimeError, hint),
            ):
                manager.try_ensure_parallel_info("prefill:8998")

    def test_origins_require_matching_attention_tp(self):
        from sglang.srt.disaggregation.common.conn import CommonKVManager

        for layout, prefill_tp, decode_tp in (
            ("mha-nhd-origins-v1", 2, 4),
            ("mha-nhd-origins-v1", 4, 2),
            ("mha-nhd-origins-v1", 1, 1),
            ("mha-nhd-origins-v1", 4, 4),
            ("mha-unified-origins-v1", 2, 4),
            ("mha-unified-origins-v1", 4, 2),
            ("mha-unified-origins-v1", 1, 1),
            ("mha-unified-origins-v1", 4, 4),
            (None, 2, 4),
            (None, 4, 2),
        ):
            with self.subTest(layout=layout, prefill=prefill_tp, decode=decode_tp):
                manager = object.__new__(CommonKVManager)
                manager.kv_args = SimpleNamespace(page_size=1, state_types=[])
                manager.kv_layout = layout
                manager.attn_tp_size = decode_tp
                manager.is_mla_backend = manager.is_hybrid_mla_backend = False
                manager.dcp_size = 1
                manager.prefill_info_table = {}
                manager._resolve_rank_mapping = Mock()
                response = Mock(status_code=200)
                response.json.return_value = dict(
                    attn_tp_size=prefill_tp,
                    attn_cp_size=1,
                    dp_size=1,
                    pp_size=1,
                    page_size=1,
                    kv_cache_dtype=None,
                    kv_layout=layout,
                    follow_bootstrap_room=True,
                )
                with patch(
                    "sglang.srt.disaggregation.common.conn.requests.get",
                    return_value=response,
                ):
                    if layout is not None and prefill_tp != decode_tp:
                        with self.assertRaisesRegex(
                            RuntimeError,
                            "Activation-monitor origins PD requires matching attention "
                            f"TP sizes: prefill={prefill_tp}, decode={decode_tp}",
                        ):
                            manager.try_ensure_parallel_info("prefill:8998")
                        self.assertEqual(manager.prefill_info_table, {})
                        manager._resolve_rank_mapping.assert_not_called()
                    else:
                        self.assertTrue(
                            manager.try_ensure_parallel_info("prefill:8998")
                        )
                        info = manager.prefill_info_table["prefill:8998"]
                        self.assertEqual(info.attn_tp_size, prefill_tp)
                        manager._resolve_rank_mapping.assert_called_once_with(info)


if __name__ == "__main__":
    unittest.main()
