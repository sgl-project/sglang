"""Portable sidecar kernels against the independent dense CPU reference."""

import tempfile
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang_activation_monitor_sidecar.features import FeatureProjector
from sglang_activation_monitor_sidecar.scorers import ScoreResult, build_scorer
from sglang_activation_monitor_sidecar.service import Sidecar
from sglang_activation_monitor_sidecar.store import PrefixStore
from test_covariance import make_covariance_checkpoint, score_in_calls
from test_features import make_checkpoint, make_mlp_checkpoint

from sglang.srt.activation_monitors.base import MonitorAllocation, TapSpec
from sglang.srt.activation_monitors.sidecar_binding import SidecarBinding
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestSidecarCuda(unittest.TestCase):
    def test_concat_projection_cuda_graph_replay(self):
        for checkpoint, streams, dtype in product(
            (make_checkpoint, make_mlp_checkpoint),
            (1, 2, 3, 5),
            ("float32", "bfloat16"),
        ):
            with (
                self.subTest(
                    checkpoint=checkpoint.__name__, streams=streams, dtype=dtype
                ),
                tempfile.TemporaryDirectory() as directory,
            ):
                path = Path(directory)
                checkpoint(path, dtype=dtype, hidden_size=streams * 5)
                projector = FeatureProjector(path, "cuda:0")
                hidden = torch.randn(1025, 5, streams, device="cuda").transpose(1, 2)
                tap = TapSpec(
                    "layer.1.input",
                    1,
                    "layer_input",
                    "residual",
                    (streams, 5),
                    hidden.dtype,
                )
                config = SimpleNamespace(
                    activation_monitor_sidecar_probes=[
                        {"name": "probe", "checkpoint": str(path)}
                    ],
                    activation_monitor_sidecar_endpoint="tcp://localhost:5557",
                    activation_monitor_sidecar_queue_bytes=1024,
                    activation_monitor_sidecar_input_scores=False,
                )
                model = SimpleNamespace(
                    model_path="model",
                    dtype=hidden.dtype,
                    quantization=None,
                    hf_config=SimpleNamespace(),
                )
                with (
                    patch(
                        "sglang.srt.activation_monitors.sidecar_binding.get_observability",
                        return_value=config,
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
                    ranks = [
                        SidecarBinding(
                            MonitorAllocation(
                                1025,
                                hidden.device,
                                {tap.tap_id: tap},
                                tp_rank=rank,
                                tp_size=2,
                            ),
                            model,
                            "revision",
                        )
                        for rank in (0, 1)
                    ]
                self.assertEqual(ranks[0].model_id, ranks[1].model_id)
                self.assertEqual(ranks[1].buffers, ())
                self.assertEqual(ranks[1].projectors[0][1].weight.device.type, "cpu")

                def forward():
                    for rank in ranks:
                        rank.on_tap(tap.tap_id, hidden)

                warmup = torch.cuda.Stream()
                warmup.wait_stream(torch.cuda.current_stream())
                with patch.object(
                    ranks[1].projectors[0][1],
                    "project",
                    side_effect=AssertionError("nonpublisher projection"),
                ):
                    with torch.cuda.stream(warmup):
                        for _ in range(3):
                            forward()
                    torch.cuda.current_stream().wait_stream(warmup)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        forward()
                actual = ranks[0].buffers[0]
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    input_ids=torch.arange(1025, device="cuda"),
                    positions=torch.arange(1025, device="cuda"),
                    out_cache_loc=torch.arange(1, 1026, device="cuda"),
                )
                for rank in ranks:
                    rank.next_origin = 123 << 64
                    rank.token_origins = torch.zeros(
                        1026, 2, dtype=torch.int64, device="cuda"
                    )
                    rank.history = torch.zeros(
                        1, 1, 2, dtype=torch.int64, device="cuda"
                    )
                    rank.request_rows = torch.zeros(
                        1025, dtype=torch.int64, device="cuda"
                    )
                for _ in range(2):
                    hidden.add_(0.25)
                    graph.replay()
                    flat = torch.cat(hidden.unbind(1), dim=1)
                    expected = projector.project(flat)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    exported = ranks[0].result(batch, None)
                    self.assertIsNone(ranks[1].result(batch, None))
                    torch.testing.assert_close(
                        exported.features[0], expected, rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        ranks[0].token_origins, ranks[1].token_origins, rtol=0, atol=0
                    )

    def test_prefix_lengths_do_not_recompile_kernels(self):
        from sglang_activation_monitor_sidecar import cuda

        for kernel in (cuda._local_attention, cuda._causal_mean):
            compiled = set()
            launch = kernel.run

            def record(*args, **kwargs):
                result = launch(*args, **kwargs)
                compiled.add(result.hash)
                return result

            with patch.object(kernel, "run", record):
                for prefix in (3, 7, 17):
                    rows = torch.ones(3, 1, 4, device="cuda")
                    history = torch.ones(prefix, 1, 4, device="cuda")
                    if kernel is cuda._local_attention:
                        result, _ = cuda.local_attention(
                            rows,
                            rows,
                            rows,
                            SimpleNamespace(keys=history, values=history),
                            32,
                        )
                    else:
                        result = cuda.pool(rows[:, 0], history[:, 0], 32)
                    torch.testing.assert_close(result, torch.ones_like(result))
            self.assertEqual(len(compiled), 1)

    def test_covariance_scores_on_either_device_spelling(self):
        """A scorer built on "cuda" holds tensors that report "cuda:0";
        it must accept its own features and restored history."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            make_covariance_checkpoint(path, hidden_size=7, rank=4)
            hidden = torch.sin(torch.arange(33 * 7, dtype=torch.float32).reshape(33, 7))
            expected = build_scorer(path).score(hidden).scores
            for device in ("cuda", "cuda:0"):
                with self.subTest(device=device):
                    gpu = build_scorer(path, device)
                    features = gpu.projector.project(hidden.to(gpu.device))
                    scores, _ = score_in_calls(gpu, features, (1, 4, 28))
                    torch.testing.assert_close(
                        scores.cpu(), expected, atol=6e-6, rtol=2e-5
                    )

    def test_packed_requests_preserve_history_boundaries(self):
        for architecture, pool_window in (
            ("mingru", 1),
            ("mingru", 5),
            ("local_attention_mingru", 5),
        ):
            for dtype in ("float32", "bfloat16"):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory)
                    make_checkpoint(path, architecture, dtype, pool_window=pool_window)
                    cpu, gpu = build_scorer(path), build_scorer(path, "cuda:0")
                    features, histories, expected, reference = [], [], [], []
                    for prefix, count in ((0, 1), (3, 63), (6, 130), (129, 7), (0, 0)):
                        value = torch.sin(
                            torch.arange((prefix + count) * 4).reshape(-1, 4) / 7
                        ).to(cpu.dtype)
                        history = gpu.history_after(
                            gpu.empty_history(),
                            gpu.score_features(value[:prefix].cuda()),
                        )
                        features.append(value[prefix:].cuda())
                        histories.append(history)
                        expected.append(gpu.score_features(features[-1], history))
                        reference.append(cpu.score_features(value).scores[prefix:])
                    actual = gpu.score_batch(features, histories)
                    repeat = gpu.score_batch(features, histories)
                    host = Sidecar._to_cpu_batch(actual)
                    store = PrefixStore(1 << 20)
                    for i, (device, cpu) in enumerate(zip(actual, host, strict=True)):
                        torch.testing.assert_close(
                            cpu.scores, device.scores.cpu(), rtol=0, atol=0
                        )
                        if not len(cpu.scores):
                            continue
                        origins = tuple(
                            (i + 1, row + 1) for row in range(len(cpu.scores))
                        )
                        tokens = tuple(range(len(cpu.scores)))
                        store.put_batch(
                            b"cuda-test",
                            origins,
                            0,
                            tokens,
                            (cpu.state_rows,),
                            (cpu.scores,),
                        )
                        restored = store.restore(b"cuda-test", origins, 0, tokens)
                        for name, rows in device.state_rows.items():
                            torch.testing.assert_close(
                                restored.states[0][name], rows.cpu(), rtol=0, atol=0
                            )
                    cpu_error = separate_error = 0.0
                    tolerance = 4e-3 if dtype == "bfloat16" else 6e-6
                    for result, other, independent, dense in zip(
                        actual, repeat, expected, reference, strict=True
                    ):
                        torch.testing.assert_close(
                            result.scores, other.scores, atol=0, rtol=0
                        )
                        torch.testing.assert_close(
                            result.scores, independent.scores, atol=tolerance, rtol=2e-5
                        )
                        torch.testing.assert_close(
                            result.scores.cpu(), dense, atol=tolerance, rtol=2e-5
                        )
                        if result.scores.numel():
                            separate_error = max(
                                separate_error,
                                (result.scores - independent.scores).abs().max().item(),
                            )
                            cpu_error = max(
                                cpu_error,
                                (result.scores.cpu() - dense).abs().max().item(),
                            )
                    single = gpu.score_batch(features[:1], histories[:1])[0]
                    torch.testing.assert_close(
                        single.scores, expected[0].scores, atol=0, rtol=0
                    )
                    advanced = [
                        gpu.history_after(history, result)
                        for history, result in zip(histories, actual, strict=True)
                    ]
                    self.assertIs(advanced[-1], histories[-1])
                    saved = [history.memory.clone() for history in advanced]
                    pointers = set()
                    for history, result in zip(advanced[:-1], actual[:-1], strict=True):
                        torch.testing.assert_close(
                            history.memory,
                            result.state_rows["memory"][-1],
                            rtol=0,
                            atol=0,
                        )
                        storage = history.memory.untyped_storage()
                        self.assertEqual(
                            storage.nbytes(),
                            history.memory.numel() * history.memory.element_size(),
                        )
                        self.assertNotIn(storage.data_ptr(), pointers)
                        pointers.add(storage.data_ptr())
                        result.state_rows["memory"].zero_()
                    for history, memory in zip(advanced, saved, strict=True):
                        torch.testing.assert_close(
                            history.memory, memory, rtol=0, atol=0
                        )
                    advanced[0].memory.zero_()
                    torch.testing.assert_close(
                        advanced[1].memory, saved[1], rtol=0, atol=0
                    )
                    empty = gpu.score_batch(features[-1:] * 2, histories[-1:] * 2)
                    self.assertTrue(all(not len(result.scores) for result in empty))
                    print(
                        f"packed {architecture} {dtype} pool={pool_window}: separate_max_abs={separate_error:.9g}, cpu_max_abs={cpu_error:.9g}"
                    )

    def test_cpu_batch_is_complete_on_return_from_nondefault_stream(self):
        # Empty state covers MLP; the other layouts cover both recurrent scorers.
        for names in (
            (),
            ("memory", "raw_scores"),
            ("features", "keys", "values", "memory"),
        ):
            expected = [
                ScoreResult(
                    torch.full((count, 1), float(index)),
                    {
                        name: torch.full(
                            (count, 2), float(index + column), dtype=torch.bfloat16
                        )
                        for column, name in enumerate(names)
                    },
                )
                for index, count in enumerate((3, 0, 257), 1)
            ]
            device = [
                ScoreResult(
                    value.scores.cuda(),
                    {name: rows.cuda() for name, rows in value.state_rows.items()},
                )
                for value in expected
            ]
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                torch.cuda._sleep(10_000_000)
                actual = Sidecar._to_cpu_batch(device)
                self.assertTrue(
                    stream.query(), "CPU results returned before transfers completed"
                )
            for value, reference in zip(actual, expected, strict=True):
                torch.testing.assert_close(
                    value.scores, reference.scores, rtol=0, atol=0
                )
                for name in names:
                    torch.testing.assert_close(
                        value.state_rows[name],
                        reference.state_rows[name],
                        rtol=0,
                        atol=0,
                    )

    def test_reference_and_bounded_prefix_history(self):
        for architecture in ("mingru", "local_attention_mingru"):
            for dtype in ("float32", "bfloat16"):
                with (
                    self.subTest(architecture=architecture, dtype=dtype),
                    tempfile.TemporaryDirectory() as directory,
                ):
                    path = Path(directory)
                    make_checkpoint(path, architecture, dtype, pool_window=5)
                    cpu, gpu = build_scorer(path), build_scorer(path, "cuda:0")
                    features = torch.sin(torch.arange(257 * 4).reshape(257, 4) / 7).to(
                        cpu.dtype
                    )
                    expected = cpu.score_features(features)
                    result = gpu.score_features(features.cuda())
                    tolerance = 4e-3 if dtype == "bfloat16" else 6e-6
                    torch.testing.assert_close(
                        result.scores.cpu(), expected.scores, atol=tolerance, rtol=2e-5
                    )
                    for position in (1, 4, 128, 256):
                        rows = {
                            name: value[
                                max(0, position - gpu.history_window) : position
                            ].clone()
                            for name, value in result.state_rows.items()
                        }
                        resumed = gpu.score_features(
                            features[position:].cuda(),
                            gpu.restore_history(position, rows),
                        )
                        torch.testing.assert_close(
                            resumed.scores,
                            result.scores[position:],
                            atol=tolerance,
                            rtol=2e-5,
                        )
                    repeated = gpu.score_features(features.cuda())
                    torch.testing.assert_close(
                        repeated.scores, result.scores, atol=0, rtol=0
                    )


if __name__ == "__main__":
    unittest.main()
