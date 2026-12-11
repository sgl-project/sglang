import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import numpy as np
import torch

from sglang.srt.activation_monitors.base import (
    ModelIdentity,
    MonitorAllocation,
    MonitorIdentity,
    OutputSpec,
    TapSpec,
)
from sglang.srt.activation_monitors.runtime import (
    MonitorRuntime,
    ResidualProbeCapture,
    _matches_model,
    residual_tap_specs,
)
from sglang.srt.layers.aux_hidden_states import (
    AuxHiddenStateList,
    ResidualCaptureLayout,
    ResidualCaptureModel,
)
from sglang.srt.managers.auxiliary_output import CommittedTokens
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.qwen3 import Qwen3ForCausalLM
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

EARLY = "layer.0.input"
LATE = "model.final_residual"


class NumericalMonitor:
    """A real numerical consumer with deliberately reversed tap declaration."""

    def __init__(self, name="probe"):
        self.name = name
        self.tap_ids = (LATE, EARLY)
        self.output_specs = (OutputSpec("risk", "logit"),)
        self.identity = MonitorIdentity("numerical", "1", "weights", "config")

    def allocate(self, allocation):
        self.parts = {}
        self.callbacks = []

    def on_tap(self, tap_id, hidden):
        self.callbacks.append(tap_id)
        self.parts[tap_id] = hidden.float().flatten(1).sum(dim=1)

    def run(self, step):
        step.out[:, 0].copy_(self.parts[EARLY] + 10 * self.parts[LATE])
        step.out_valid.copy_(step.valid_rows)
        self.valid_rows = step.valid_rows.clone()


def make_runtime(
    *,
    monitor=None,
    taps=None,
    model_id="test/model",
    revision="revision",
    tp_size=1,
    tp_rank=0,
):
    monitor = monitor or NumericalMonitor()
    if taps is None:
        taps = {
            EARLY: TapSpec(EARLY, 0, "layer_input", "residual", (3,), torch.float32),
            LATE: TapSpec(
                LATE, 2, "before_final_norm", "residual", (3,), torch.float32
            ),
        }
    runtime = MonitorRuntime(
        monitors=(monitor,),
        tap_specs=taps,
        model_id=model_id,
        model_revision=revision,
        allocation=MonitorAllocation(
            4, torch.device("cpu"), taps, tp_size=tp_size, tp_rank=tp_rank
        ),
    )
    return runtime, monitor


def batch(rows, *, lengths=None, verify=False):
    return SimpleNamespace(
        return_activation_monitors=True,
        input_ids=torch.arange(rows),
        batch_size=rows if lengths is None else len(lengths),
        forward_mode=(
            ForwardMode.TARGET_VERIFY
            if verify
            else ForwardMode.DECODE
            if lengths is None
            else ForwardMode.EXTEND
        ),
        extend_seq_lens=None if lengths is None else torch.tensor(lengths),
    )


def run(runtime, rows, *, real_rows=None, order=(EARLY, LATE), offset=0):
    early = torch.arange(rows * 3).reshape(rows, 3).float() + offset
    hidden = {EARLY: early, LATE: early + 5}
    runtime.prepare(batch(rows if real_rows is None else real_rows))
    for tap in order:
        runtime.on_tap(tap, hidden[tap])
    runtime.run(rows)
    return early.sum(dim=1) + 10 * (early + 5).sum(dim=1)


class TestMonitorRuntime(CustomTestCase):
    def test_qwen_capture_declares_actual_residual_precision(self):
        model = Qwen3ForCausalLM.__new__(Qwen3ForCausalLM)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(num_hidden_layers=2, hidden_size=3)
        for target, dtype in ((None, torch.bfloat16), ("fsdp", torch.float32)):
            config = SimpleNamespace(
                deterministic=SimpleNamespace(rl_on_policy_target=target)
            )
            with patch("sglang.srt.models.qwen3.get_exec", return_value=config):
                taps = residual_tap_specs(model, torch.bfloat16)
            self.assertTrue(all(tap.dtype == dtype for tap in taps.values()))

    def test_declared_boundary_layout_preserves_draft_capture_and_rejects_mismatch(
        self,
    ):
        model = ResidualCaptureModel()
        model.config = SimpleNamespace(num_hidden_layers=2, hidden_size=3)
        with patch.object(
            model,
            "get_residual_capture_layout",
            side_effect=lambda layer, dtype: ResidualCaptureLayout(
                (2, 3) if layer == 0 else (3,),
                torch.float32 if layer == 0 else torch.bfloat16,
                "stream_then_channel",
            ),
        ):
            taps = residual_tap_specs(model, torch.float16)
        self.assertEqual(taps[EARLY].token_shape, (2, 3))
        self.assertEqual(taps[LATE].dtype, torch.bfloat16)
        self.assertEqual(taps[EARLY].feature_order, "stream_then_channel")
        runtime, monitor = make_runtime(taps=taps)
        consumer = ResidualProbeCapture(runtime, taps)
        captured = AuxHiddenStateList(capture_layers=(0,), consumer=consumer)
        hidden = torch.arange(12.0).reshape(2, 3, 2).transpose(1, 2)
        captured.capture_layer(0, hidden)
        torch.testing.assert_close(captured[0], hidden)
        self.assertEqual(captured[0].shape, (2, 2, 3))
        torch.testing.assert_close(
            monitor.parts[EARLY], torch.cat(hidden.unbind(1), dim=1).sum(dim=1)
        )
        for wrong in (hidden.transpose(1, 2), hidden.to(torch.bfloat16)):
            with self.assertRaises(ValueError):
                consumer.capture(0, wrong)
        for shape, dtype, order in (
            ((), torch.float32, "row_major"),
            ((0,), torch.float32, "row_major"),
            ((2, 3, 4), torch.float32, "row_major"),
            ((3,), torch.int32, "row_major"),
            ((3,), torch.float32, ""),
        ):
            with self.assertRaises(ValueError):
                ResidualCaptureLayout(shape, dtype, order)

    def test_spec_capture_keeps_draft_and_probe_layer_selections_independent(self):
        model = ResidualCaptureModel()
        model.config = SimpleNamespace(num_hidden_layers=2, hidden_size=3)
        model.model = SimpleNamespace(aux_hidden_state_consumer=None)
        taps = residual_tap_specs(model, torch.float32)
        runtime, _ = make_runtime(taps=taps)
        model.set_aux_hidden_state_consumer(ResidualProbeCapture(runtime, taps))
        captured = AuxHiddenStateList(
            capture_layers=(1,), consumer=model.model.aux_hidden_state_consumer
        )
        hidden = torch.ones(2, 3)
        runtime.prepare(batch(2))
        for layer in range(3):
            captured.layer_callback(layer)(hidden + layer)
        captured.finish(2)
        self.assertEqual(len(captured), 1)
        torch.testing.assert_close(captured[0], hidden + 1)
        torch.testing.assert_close(
            runtime.result(batch(2)).scores[:, 0], torch.full((2,), 93.0)
        )

    def test_model_identity_allows_optional_constraints(self):
        monitor = NumericalMonitor()
        monitor.identity = msgspec.structs.replace(
            monitor.identity, model=ModelIdentity("test/model")
        )
        first, _ = make_runtime(monitor=monitor)
        second, _ = make_runtime(monitor=monitor, revision="another-revision")
        self.assertNotEqual(first.identity, second.identity)
        monitor.identity = msgspec.structs.replace(
            monitor.identity, model=ModelIdentity(None)
        )
        unpinned, _ = make_runtime(monitor=monitor)
        other_model, _ = make_runtime(monitor=monitor, model_id="another/model")
        other_revision, _ = make_runtime(monitor=monitor, revision="another-revision")
        self.assertNotEqual(unpinned.identity, other_model.identity)
        self.assertNotEqual(unpinned.identity, other_revision.identity)
        for model in (
            ModelIdentity("test/model", "another-revision"),
            ModelIdentity("another/model"),
            ModelIdentity(None, "another-revision"),
        ):
            monitor.identity = msgspec.structs.replace(monitor.identity, model=model)
            with self.assertRaisesRegex(ValueError, "requires model"):
                make_runtime(monitor=monitor)

    def test_local_snapshot_alias_preserves_pinned_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = root / "models--test--model" / "snapshots" / "revision"
            snapshot.mkdir(parents=True)
            alias = root / "model"
            alias.symlink_to(snapshot, target_is_directory=True)
            copied = root / "copy"
            copied.mkdir()
            with patch("huggingface_hub.constants.HF_HUB_CACHE", str(root)):
                for revision in ("revision", None):
                    expected = ModelIdentity("test/model", revision)
                    self.assertTrue(_matches_model(expected, str(alias), "revision"))
                    self.assertFalse(_matches_model(expected, str(alias), "other"))
                    self.assertFalse(_matches_model(expected, str(copied), "revision"))

    def test_unrequested_results_are_not_materialized(self):
        for tp_rank, requested in ((0, False), (1, True)):
            with self.subTest(tp_rank=tp_rank, requested=requested):
                runtime, monitor = make_runtime(tp_rank=tp_rank, tp_size=2)
                expected = run(runtime, 1)
                request = batch(1)
                request.return_activation_monitors = requested
                self.assertIsNone(runtime.result(request))
                torch.testing.assert_close(runtime._buffers[0][:1, 0], expected)
                self.assertTrue(monitor.valid_rows.all())

    def test_padding_tracks_each_forward(self):
        runtime, monitor = make_runtime()
        for real_rows in (2, 4, 1):
            expected = run(runtime, 4, real_rows=real_rows)
            output = runtime.result(batch(4))
            torch.testing.assert_close(output.scores[:, 0], expected)
            valid = [i < real_rows for i in range(4)]
            self.assertEqual(monitor.valid_rows.tolist(), valid)
            self.assertEqual(output.valid[:, 0].tolist(), valid)

    def test_actual_callback_order_does_not_change_scores(self):
        runtime, monitor = make_runtime()
        for order in ((EARLY, LATE), (LATE, EARLY)):
            monitor.callbacks.clear()
            expected = run(runtime, 3, order=order)
            self.assertEqual(monitor.callbacks, list(order))
            torch.testing.assert_close(runtime.result(batch(3)).scores[:, 0], expected)

    def test_compact_results_survive_subsequent_forwards(self):
        for lengths, last_rows in ((None, [0, 1, 2, 3]), ((1, 1, 2), [0, 1, 3])):
            with self.subTest(lengths=lengths):
                runtime, _ = make_runtime()
                expected = run(runtime, 4)
                output = runtime.result(batch(4, lengths=lengths))
                expected = expected[last_rows]
                # Later forwards must not overwrite either retained tensor.
                run(runtime, 4, real_rows=0, offset=100)
                run(runtime, 4, real_rows=0, offset=300)
                torch.testing.assert_close(output.scores[:, 0], expected)
                self.assertEqual(output.valid.tolist(), [[True]] * len(last_rows))
                with self.assertRaisesRegex(RuntimeError, "allocated capacity"):
                    runtime.run(5)

    def test_verify_scores_follow_committed_path_and_survive_replay(self):
        # Tree acceptance visits rows out of order; chain acceptance keeps a
        # prefix. The scheduler can further truncate either at a stop token.
        for indices, commits in (
            ([[0, 2, 1], [3, -1, -1]], [(10, 11), (20,)]),
            ([[0, 1], [2, 3]], [(10, 11), (20,)]),
        ):
            with self.subTest(indices=indices):
                runtime, _ = make_runtime()
                expected = run(runtime, 4)
                output = runtime.result(batch(4, verify=True))
                selected = output.select_rows(torch.tensor(indices))
                run(runtime, 4, real_rows=0, offset=100)
                output.scores.fill_(99)
                reqs = [
                    SimpleNamespace(
                        return_activation_monitors=True, activation_monitor_output=None
                    )
                    for _ in commits
                ]
                selected.copy_to_host(torch.clone).consume(
                    SimpleNamespace(reqs=reqs),
                    [CommittedTokens(0, tokens) for tokens in commits],
                )
                for req, path, tokens in zip(reqs, indices, commits):
                    self.assertEqual(
                        np.frombuffer(
                            req.activation_monitor_output.scores, dtype=np.float32
                        ).tolist(),
                        [expected[row].item() for row in path[: len(tokens)]],
                    )
                if -1 in indices[1]:
                    self.assertFalse(selected.valid[1, 1:].any().item())

                # A finished request can remain in flight while its peer continues.
                finished_scores = bytes(reqs[1].activation_monitor_output.scores)
                reordered_expected = run(runtime, 4, offset=200)
                reordered = runtime.result(batch(4, verify=True)).select_rows(
                    torch.tensor([[2, 3], [0, 1]])
                )
                # Shrink the next batch before consuming the reordered result.
                shrunk_expected = run(runtime, 2, offset=400)
                shrunk = runtime.result(batch(2, verify=True)).select_rows(
                    torch.tensor([[0, 1]])
                )
                reordered.copy_to_host(torch.clone).consume(
                    SimpleNamespace(reqs=reqs[::-1]),
                    [None, CommittedTokens(2, (12,))],
                )
                shrunk.copy_to_host(torch.clone).consume(
                    SimpleNamespace(reqs=reqs[:1]),
                    [CommittedTokens(3, (13, 14))],
                )
                self.assertEqual(
                    reqs[1].activation_monitor_output.scores, finished_scores
                )
                self.assertEqual(
                    np.frombuffer(
                        reqs[0].activation_monitor_output.scores, dtype=np.float32
                    ).tolist(),
                    expected[indices[0][:2]].tolist()
                    + [reordered_expected[0].item()]
                    + shrunk_expected.tolist(),
                )

    def test_idle_verify_has_no_output_rows(self):
        runtime, _ = make_runtime()
        run(runtime, 0)
        output = runtime.result(batch(0, verify=True)).select_rows(
            torch.empty(0, dtype=torch.int32)
        )
        self.assertEqual(output.scores.shape, (0, 1))
        output.copy_to_host(torch.clone).consume(SimpleNamespace(reqs=[]), [])

    def test_identity_covers_output_binding_and_execution_metadata(self):
        baseline, _ = make_runtime()
        same, _ = make_runtime()
        self.assertEqual(baseline.identity, same.identity)
        changed_monitors = [NumericalMonitor("renamed")]
        for field, value in (
            ("weights_digest", "different"),
            ("config_digest", "different"),
        ):
            monitor = NumericalMonitor()
            monitor.identity = msgspec.structs.replace(
                monitor.identity, **{field: value}
            )
            changed_monitors.append(monitor)
        monitor = NumericalMonitor()
        monitor.output_specs = (OutputSpec("different_output", "logit"),)
        changed_monitors.append(monitor)
        variants = [make_runtime(monitor=m)[0] for m in changed_monitors]
        variants.extend((make_runtime(revision="other")[0], make_runtime(tp_size=2)[0]))
        taps = {
            EARLY: TapSpec(EARLY, 0, "layer_input", "residual", (3,), torch.bfloat16),
            LATE: TapSpec(
                LATE, 2, "before_final_norm", "residual", (3,), torch.bfloat16
            ),
        }
        variants.append(make_runtime(taps=taps)[0])
        for change in ({"token_shape": (1, 3)}, {"feature_order": "reversed_streams"}):
            changed = {
                key: msgspec.structs.replace(tap, dtype=torch.float32)
                for key, tap in taps.items()
            }
            changed[EARLY] = msgspec.structs.replace(changed[EARLY], **change)
            variants.append(make_runtime(taps=changed)[0])
        for variant in variants:
            self.assertNotEqual(baseline.identity, variant.identity)


if __name__ == "__main__":
    unittest.main()
