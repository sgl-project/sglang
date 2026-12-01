"""CPU coverage of the graph runner's DSpark owner and metadata call sites."""

import unittest
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.kernel_plugins.nvidia.dspark_runtime_binding import (
    GraphMetadataPhaseAdapter,
    GraphOwner,
    GraphOwnerRegistry,
    GraphReplayPreparation,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import decode_cuda_graph_runner as mod
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner.early_verify_metadata import STAGED_SLOTS
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")


class _Metadata(GraphMetadataPhaseAdapter):
    def __init__(self, events):
        self.events = events
        self.snapshot = object()
        self.backend = None

    def capture(self, phase, stock):
        self.backend = phase.backend
        self.events.append("plugin capture")
        phase.install_metadata(self.snapshot)

    def record(self, phase, stock):
        self.events.append("plugin record")

    def post_warmup(self, phase, stock):
        self.events.append("plugin post warmup")
        phase.install_metadata(self.snapshot)

    def replay_prepare(self, phase, stock):
        assert phase.backend is self.backend
        self.events.append("plugin replay prepare")
        phase.install_metadata(self.snapshot)
        return GraphReplayPreparation(frozenset({"positions"}), metadata_ready=True)


class TestDSparkGraphMetadata(CustomTestCase):
    def _runner(self, *, plugin):
        events = []
        runner = object.__new__(DecodeCudaGraphRunner)
        owners = GraphOwnerRegistry()
        metadata = _Metadata(events)
        owners.set_stock_tail("target", lambda *args: events.append("stock tail"))
        if plugin:
            owners.set_owner_factory(
                "target",
                lambda key: GraphOwner(
                    "plugin", lambda *args: events.append("plugin tail"), metadata
                ),
            )
        runner.model_runner = SimpleNamespace(
            is_draft_worker=False,
            dspark_graph_owners=owners,
            capture_head_hooks=[],
            capture_tail_hooks=[],
            canary_manager=None,
            spec_algorithm=SimpleNamespace(is_dflash_family=lambda: False),
        )
        runner.captured_req_width = 1
        runner.capture_bs = [2, 4]
        runner.buffer_registry = object()
        runner.buffers = object()
        runner.ragged_verify_mode = False
        runner.pp_size = 1
        runner.dllm_uses_input_embeds = False
        runner.uocr_graph_io = None
        batch = SimpleNamespace(
            batch_size=2,
            lora_ids=None,
            input_ids=torch.arange(2),
            positions=torch.arange(2),
            global_dp_buffer_len=2,
            dp_padding_mode=SimpleNamespace(is_max_len=lambda: True),
            global_num_tokens_cpu=[2],
        )
        capture_backend = SimpleNamespace(
            forward_metadata=None,
            init_forward_metadata_out_graph=lambda *a, **kw: events.append(
                "stock capture"
            ),
            on_after_cuda_graph_warmup=lambda: events.append("stock post warmup"),
        )
        runner.attn_backend = object()
        runner.capture_prepare = lambda *a, **kw: (batch, capture_backend, None)
        runner.tbo_plugin = SimpleNamespace(
            capture_one_batch_size=lambda *a, **kw: None
        )
        runner.deepep_adapter = SimpleNamespace(capture=lambda **kw: None)
        runner._run_in_graph_metadata_prep = lambda *a: events.append("stock record")
        outputs = {}

        def capture_one(key, run_once, **kwargs):
            run_once()
            kwargs["post_warmup_hook"]()
            outputs[key] = run_once()

        runner.backend = SimpleNamespace(
            capture_one=capture_one, captured_output=outputs.__getitem__
        )
        return runner, owners, metadata, events, capture_backend

    def _capture(self, runner, variant=None):
        hidden = torch.zeros(2, 3)
        with ExitStack() as stack:
            replacements = {
                "get_exec": lambda: SimpleNamespace(
                    graph=SimpleNamespace(debug_cuda_graph=False)
                ),
                "forward_context": lambda *a, **kw: nullcontext(),
                "get_capture_logits_variant": lambda: None,
                "set_dp_buffer_len": lambda *a: None,
                "set_is_extend_in_batch": lambda *a: None,
                "join_in_graph_metadata_prep": lambda: False,
                "maybe_flashinfer_autotune_speculative_draft": lambda *a, **kw: None,
                "capture_with_flashinfer_replay": lambda runner, capture, *a: capture(),
            }
            for name, replacement in replacements.items():
                stack.enter_context(patch.object(mod, name, replacement))
            runner.capture_one_shape(
                2,
                lambda *a: SimpleNamespace(hidden_states=hidden),
                attention_variant=variant,
            )
        return runner._make_graph_key(2, attention_variant=variant), hidden

    def test_default_adapter_runs_existing_capture_phases_and_one_stock_tail(self):
        runner, owners, _, events, _ = self._runner(plugin=False)
        key, hidden = self._capture(runner)
        self.assertEqual(
            events,
            [
                "stock capture",
                "stock record",
                "stock tail",
                "stock post warmup",
                "stock record",
                "stock tail",
            ],
        )
        stock = Mock(return_value=GraphReplayPreparation(early_staged=True))
        result = runner._prepare_graph_metadata_replay(key, object(), stock)
        self.assertTrue(result.early_staged)
        stock.assert_called_once_with()
        with self.assertRaisesRegex(RuntimeError, "requires a matching graph replay"):
            owners.commit(runner._dspark_graph_key(key), hidden, lambda: None)

    def test_plugin_owns_capture_warmup_and_replay_on_actual_capture_backend(self):
        runner, owners, metadata, events, capture_backend = self._runner(plugin=True)
        key, hidden = self._capture(runner)
        self.assertEqual(events.count("plugin tail"), 2)
        self.assertFalse(any(event.startswith("stock") for event in events))
        self.assertIs(capture_backend.forward_metadata, metadata.snapshot)
        owners.active_owner = "plugin"
        stock = Mock(side_effect=AssertionError("stock metadata ran twice"))
        result = runner._prepare_graph_metadata_replay(key, object(), stock)
        self.assertTrue(result.metadata_ready)
        self.assertEqual(result.skip_slots, frozenset({"positions"}))
        stock.assert_not_called()
        self.assertIs(capture_backend.forward_metadata, metadata.snapshot)
        runner.backend.captured_output = lambda key: SimpleNamespace(
            hidden_states=hidden.clone()
        )
        with self.assertRaisesRegex(RuntimeError, "hidden identity"):
            runner._prepare_graph_metadata_replay(key, object(), stock)

    def test_stock_fallback_cannot_replay_plugin_tail_and_variants_keep_hidden(self):
        runner, owners, _, _, _ = self._runner(plugin=True)
        first, hidden = self._capture(runner, "dense")
        second, other_hidden = self._capture(runner, "sparse")
        runner.require_mlp_tp_gather = False
        runner.disable_padding = True
        runner._resolve_lora_variant = lambda batch: None
        runner._resolve_attention_variant = lambda batch, bs: "dense"
        runner._resolve_logits_variant = lambda batch, **kw: None
        batch = SimpleNamespace(batch_size=2)
        self.assertFalse(runner._dspark_can_run_graph(batch))
        owners.active_owner = "plugin"
        self.assertTrue(runner._dspark_can_run_graph(batch))
        with self.assertRaisesRegex(RuntimeError, "hidden identity"):
            owners.validate_replay(runner._dspark_graph_key(first), other_hidden)
        owners.validate_replay(runner._dspark_graph_key(second), other_hidden)
        owners.replay(runner._dspark_graph_key(first), hidden)
        with self.assertRaisesRegex(RuntimeError, "already replayed"):
            owners.validate_replay(runner._dspark_graph_key(first), hidden)

    def test_input_reservations_are_fixed_before_sharing_and_are_role_specific(self):
        runner, owners, _, _, _ = self._runner(plugin=True)
        runner._wants_early_verify_metadata = lambda: False
        owners.reserve_inputs("target", STAGED_SLOTS)
        self.assertEqual(runner._private_graph_input_slots(), STAGED_SLOTS)
        with self.assertRaisesRegex(RuntimeError, "sharing is already fixed"):
            owners.reserve_inputs("target", frozenset({"input_ids"}))
        runner.model_runner.is_draft_worker = True
        self.assertEqual(runner._private_graph_input_slots(), frozenset())
        runner.model_runner.dspark_graph_owners = None
        runner._wants_early_verify_metadata = lambda: True
        self.assertEqual(runner._private_graph_input_slots(), STAGED_SLOTS)

    def test_adapter_can_record_read_completion_and_install_tail_metadata(self):
        runner, _, metadata, events, backend = self._runner(plugin=True)
        old_tail = backend.tail_forward_metadata = object()
        snapshot = object()
        record_done = runner._record_in_graph_metadata_prep_done = Mock()

        def record(phase, stock):
            phase.runner.record_metadata_done()
            backend.tail_forward_metadata = old_tail
            phase.install_metadata(snapshot)
            self.assertIs(backend.tail_forward_metadata, old_tail)
            phase.install_metadata(snapshot, tail_metadata=None)

        metadata.record = record
        self._capture(runner)
        self.assertEqual(record_done.call_count, 2)
        self.assertIs(backend.forward_metadata, snapshot)
        self.assertIsNone(backend.tail_forward_metadata)

    def test_plugin_replay_prepares_metadata_after_the_single_input_fill(self):
        runner, owners, metadata, events, capture_backend = self._runner(plugin=True)
        key, _ = self._capture(runner)
        owners.active_owner = "plugin"
        events.clear()
        runner.capture_forward_mode = ForwardMode.TARGET_VERIFY
        runner.require_mlp_tp_gather = False
        runner._restage_skip = runner._skips_prefilled_inputs = False
        runner.enable_two_batch_overlap = False
        runner._early_verify_metadata = None
        runner._draft_metadata_glue = runner._target_metadata_glue = False
        runner.model_runner.hisparse_coordinator = None
        runner.deepep_adapter.replay = Mock()
        runner._validate_capture_hidden_mode = Mock()
        runner._resolve_lora_variant = lambda batch: None
        runner._resolve_attention_variant = lambda batch, bs: None
        runner._resolve_logits_variant = lambda batch, **kw: None
        runner._set_dp_real_num_tokens = Mock()
        runner._global_num_tokens_for_graph = lambda tokens: [tokens]
        runner.seq_len_fill_value = 0
        runner.is_encoder_decoder = False
        runner.buffer_registry = SimpleNamespace(
            fill_from=lambda *a, **kw: events.append("fill")
        )
        runner._init_replay_attn_metadata = lambda *a, **kw: events.append("metadata")
        batch = SimpleNamespace(
            batch_size=2,
            forward_mode=ForwardMode.TARGET_VERIFY,
            needs_forward_metadata_init=lambda: True,
            input_embeds=None,
        )
        views = []

        def prepare(phase, stock):
            self.assertIs(phase.backend, capture_backend)
            self.assertIs(phase.runner.buffer_registry, runner.buffer_registry)
            self.assertIs(phase.runner.buffers, runner.buffers)
            self.assertEqual(phase.runner.capture_bs, (2, 4))
            self.assertEqual((phase.runner.raw_bs, phase.runner.padded_bs), (2, 2))
            events.append("admission")

            def metadata_after_fill():
                views.append(phase.runner.build_replay_view())
                phase.runner.prepare_metadata()

            return GraphReplayPreparation(prepare_metadata=metadata_after_fill)

        metadata.replay_prepare = prepare
        marker = object()
        with patch.object(
            mod, "build_replay_fb_view", return_value=marker
        ) as build_view:
            runner.load_batch(batch)
        self.assertEqual(events, ["admission", "fill", "metadata"])
        self.assertEqual(views, [marker])
        self.assertEqual(build_view.call_args.kwargs["bs"], 2)
        self.assertIs(build_view.call_args.kwargs["buffers"], runner.buffers)

    def test_execute_records_only_successful_replay_and_refuses_a_second_launch(self):
        for fails in (False, True):
            with self.subTest(fails=fails):
                runner, owners, _, _, _ = self._runner(plugin=True)
                shape_key, hidden = self._capture(runner)
                key = runner._dspark_graph_key(shape_key)
                owners.active_owner = "plugin"
                runner.model_runner.device_timer = None
                runner.model_context = nullcontext
                runner.backend.replay_session = nullcontext
                runner.backend.supports_shared_read_events = False
                runner.backend.prepare_replay = lambda batch: True
                runner._replay_graph_key = shape_key
                runner.raw_num_token = 2
                runner.is_dllm = False
                output = LogitsProcessorOutput(
                    next_token_logits=None, hidden_states=hidden
                )
                commit = Mock()

                def launch(*args):
                    with self.assertRaisesRegex(RuntimeError, "matching graph replay"):
                        owners.commit(key, hidden, commit)
                    if fails:
                        raise RuntimeError("fake replay failed")
                    return output

                runner.backend.replay = Mock(side_effect=launch)
                batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
                with patch.object(mod, "device_timer_ctx", return_value=nullcontext()):
                    if fails:
                        with self.assertRaisesRegex(RuntimeError, "fake replay failed"):
                            runner.execute(batch)
                        with self.assertRaisesRegex(
                            RuntimeError, "matching graph replay"
                        ):
                            owners.commit(key, hidden, commit)
                        commit.assert_not_called()
                    else:
                        actual = runner.execute(batch)
                        self.assertEqual(
                            actual.hidden_states.data_ptr(), hidden.data_ptr()
                        )
                        owners.commit(key, hidden, commit)
                        commit.assert_called_once_with()
                        with self.assertRaisesRegex(RuntimeError, "already replayed"):
                            runner.execute(batch)
                runner.backend.replay.assert_called_once()


if __name__ == "__main__":
    unittest.main()
