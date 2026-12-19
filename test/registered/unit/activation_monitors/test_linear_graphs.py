import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
from sglang_activation_monitor_sidecar.features import FeatureProjector

from sglang.srt.activation_monitors.base import MonitorAllocation, TapSpec
from sglang.srt.activation_monitors.linear import LinearMonitor
from sglang.srt.activation_monitors.runtime import MonitorRuntime
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=5, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestLinearMonitorGraph(CustomTestCase):
    def test_replay_scores_validity_and_owned_results(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        taps = {
            tap: TapSpec(tap, layer, "layer_input", "residual", (5,), torch.bfloat16)
            for layer, tap in ((1, "layer.1.input"), (4, "layer.4.input"))
        }
        monitors, checkpoints, projectors = [], [], []
        for index in range(2):
            path = Path(temp.name) / str(index)
            path.mkdir()
            tensors = {"bias": torch.tensor([0.25, -0.5]) * (index + 1)}
            for layer in (1, 4):
                tensors[f"layers.{layer}.weight"] = (
                    torch.arange(10).float().reshape(2, 5) / 7 - layer + index
                )
                tensors[f"layers.{layer}.mean"] = torch.arange(5).float() / 3
                tensors[f"layers.{layer}.scale"] = torch.arange(1, 6).float() / 4
            save_file(tensors, path / "model.safetensors")
            (path / "config.json").write_text(
                json.dumps(
                    {
                        "format_version": 1,
                        "architecture": "linear",
                        "base_model": {"id": "test/model", "revision": "abc123"},
                        "weights": "model.safetensors",
                        "tap_ids": list(taps),
                        "outputs": [
                            {"name": name, "score_type": "logit"} for name in ("a", "b")
                        ],
                        "normalization": {"type": "per_tap_standardization"},
                    }
                )
            )
            monitors.append(LinearMonitor(f"probe{index}", path))
            checkpoints.append(tensors)
            projectors.append(FeatureProjector(path, device="cuda"))
        rows = 2051
        sidecar_scores = [torch.empty(rows, 2, device="cuda") for _ in projectors]
        for projector in projectors:
            projector.prepare(rows, {tap: spec.layer_id for tap, spec in taps.items()})
        runtime = MonitorRuntime(
            monitors=monitors,
            tap_specs=taps,
            model_id="test/model",
            model_revision="abc123",
            allocation=MonitorAllocation(rows, torch.device("cuda"), taps),
        )
        hidden = {
            tap: torch.zeros(rows, 5, dtype=torch.bfloat16, device="cuda")
            for tap in taps
        }

        def forward():
            for tap in reversed(taps):
                runtime.on_tap(tap, hidden[tap])
                for projector, scores in zip(projectors, sidecar_scores):
                    projector.on_tap(tap, hidden[tap], scores)
            runtime.run(rows)
            for projector, scores in zip(projectors, sidecar_scores):
                projector.finish(scores)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                forward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            forward()
        batch = SimpleNamespace(
            return_activation_monitors=True,
            input_ids=torch.arange(rows, device="cuda"),
            batch_size=rows,
            forward_mode=ForwardMode.DECODE,
        )
        saved = []
        for iteration, real_rows in enumerate((3, rows, 1025, 1, 0)):
            sources = {}
            for tap, spec in taps.items():
                sources[tap] = torch.sin(
                    torch.arange(rows * 5).reshape(rows, 5) / 11
                    + iteration
                    + spec.layer_id
                ).bfloat16()
                hidden[tap].copy_(sources[tap])
            runtime.prepare(SimpleNamespace(input_ids=batch.input_ids[:real_rows]))
            graph.replay()
            expected = []
            for tensors in checkpoints:
                scores = tensors["bias"].double().expand(rows, -1).clone()
                for tap, spec in taps.items():
                    prefix = f"layers.{spec.layer_id}"
                    normalized = (
                        sources[tap].double() - tensors[f"{prefix}.mean"].double()
                    ) * tensors[f"{prefix}.scale"].double()
                    scores += normalized @ tensors[f"{prefix}.weight"].double().t()
                expected.append(scores.float())
            expected = torch.cat(expected, dim=1)
            valid = (torch.arange(rows) < real_rows)[:, None].expand(-1, 2)
            output = runtime.result(batch)
            torch.testing.assert_close(
                torch.cat(sidecar_scores, dim=1), output.scores, rtol=0, atol=0
            )
            saved.append((output, expected, valid))
            prefill = runtime.result(
                SimpleNamespace(
                    return_activation_monitors=True,
                    input_ids=batch.input_ids,
                    batch_size=3,
                    forward_mode=ForwardMode.EXTEND,
                    extend_seq_lens=torch.tensor([1, 1024, 1026], device="cuda"),
                )
            )
            saved.append((prefill, expected[[0, 1024, 2050]], valid[[0, 1024, 2050]]))
            batch.forward_mode = ForwardMode.TARGET_VERIFY
            verify_out = runtime.result(batch)
            self.assertEqual(verify_out.scores.shape[0], real_rows)
            if real_rows > 0:
                if real_rows == rows:
                    indices = torch.tensor(
                        [[0, 1023, 1024], [1025, 2050, -1]], device="cuda"
                    )
                else:
                    last = real_rows - 1
                    mid = last // 2
                    indices = torch.tensor(
                        [[0, mid, last], [last, 0, -1]], device="cuda"
                    )
                verified = verify_out.select_rows(indices)
                expected_valid = (
                    valid[indices.clamp_min(0).cpu()] & (indices.cpu() >= 0)[:, :, None]
                )
                saved.append(
                    (verified, expected[indices.clamp_min(0).cpu()], expected_valid)
                )
            batch.forward_mode = ForwardMode.DECODE
        for owned, scores, mask in saved:
            torch.testing.assert_close(owned.scores.cpu(), scores, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(owned.valid.cpu(), mask)


if __name__ == "__main__":
    unittest.main()
