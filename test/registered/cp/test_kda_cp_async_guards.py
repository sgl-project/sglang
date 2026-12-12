"""Async-TP group capability and graph workspace lifetime regressions."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.cp import async_projection as ap
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestKdaAsyncGuards(unittest.TestCase):
    def setUp(self):
        ap._GROUP_CAPABILITY.clear()
        ap._GRAPH_WORKSPACE_CAPACITY.clear()
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.addCleanup(ap._GROUP_CAPABILITY.clear)
        self.addCleanup(ap._GRAPH_WORKSPACE_CAPACITY.clear)
        self.parallel = SimpleNamespace(
            attn_cp_size=2,
            attn_cp_group=SimpleNamespace(
                device_group=SimpleNamespace(group_name="test"), cpu_group=object()
            ),
        )
        self.stack.enter_context(
            patch("sglang.srt.runtime_context.get_parallel", return_value=self.parallel)
        )
        self.stack.enter_context(
            patch("torch.compiler.is_compiling", return_value=False)
        )
        self.stack.enter_context(
            patch("torch.cuda.is_current_stream_capturing", return_value=False)
        )

    def test_supported_layout_is_automatic(self):
        self.parallel.enable_prefill_cp = True
        self.parallel.enable_cp_tp_group_sharing = True
        self.parallel.cp_strategy = "interleave"
        self.parallel.tp_size = 2
        self.parallel.attn_dp_size = 1
        with patch.object(torch.version, "cuda", "13.0"):
            self.assertTrue(ap.kda_cp_async_tp_enabled())
            for name, value in (
                ("enable_prefill_cp", False),
                ("enable_cp_tp_group_sharing", False),
                ("cp_strategy", "zigzag"),
                ("tp_size", 4),
                ("attn_cp_size", 1),
                ("attn_dp_size", 2),
            ):
                with self.subTest(name=name), patch.object(self.parallel, name, value):
                    self.assertFalse(ap.kda_cp_async_tp_enabled())

    def test_non_cuda_runtime_keeps_original_path(self):
        with patch.object(torch.version, "cuda", None):
            self.assertFalse(ap.kda_cp_async_tp_enabled())

    def test_projection_eligibility_with_optional_bias_attribute(self):
        from sglang.srt.models.glm5_next import Glm5NextLinearAttention

        weight = Mock(is_cuda=True, dtype=torch.bfloat16, ndim=2, shape=(64, 128))
        projection = SimpleNamespace(weight=weight)
        layer = SimpleNamespace(
            do_fuse_qkvbfg=True,
            fused_qkvbfg_a_proj=projection,
            hidden_size=128,
        )
        # MergedColumnParallelRepeatedLinear is bias-free and has no bias attr.
        self.assertIs(
            Glm5NextLinearAttention.kda_cp_async_projection_weight(layer), weight
        )
        projection.bias = None
        self.assertIs(
            Glm5NextLinearAttention.kda_cp_async_projection_weight(layer), weight
        )
        projection.bias = object()
        self.assertIsNone(Glm5NextLinearAttention.kda_cp_async_projection_weight(layer))

    def test_uniform_capability_decision(self):
        good = [
            ("host", "0,1", 0, {0, 1}, True, "/tmp"),
            ("host", "0,1", 1, {0, 1}, True, "/tmp"),
        ]
        self.assertTrue(ap._compatible_group(good))
        for index, value in [
            (0, "other-host"),
            (1, "1,0"),
            (2, 0),
            (3, {1}),
            (4, False),
            (5, None),
            (5, "/other-tmp"),
        ]:
            bad = list(good)
            report = list(bad[1])
            report[index] = value
            bad[1] = tuple(report)
            with self.subTest(index=index):
                self.assertFalse(ap._compatible_group(bad))

    def test_isolated_device_namespace_collectively_falls_back_and_caches(self):
        def gather(reports, local, group):
            reports[:] = [
                ("host", "0", 0, {0}, False, "/tmp"),
                ("host", "1", 0, {0}, False, "/tmp"),
            ]

        with (
            patch("torch.cuda.device_count", return_value=1),
            patch.object(
                ap.envs.SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS, "get", return_value=True
            ),
            patch(
                "torch.distributed.all_gather_object", side_effect=gather
            ) as collective,
            patch(
                "torch.distributed._symmetric_memory.enable_symm_mem_for_group"
            ) as enable,
        ):
            self.assertFalse(ap._group_supported(0))
            self.assertFalse(ap._group_supported(0))
            collective.assert_called_once()
            enable.assert_not_called()

    def test_ipc_directory_matches_pytorch_environment_precedence(self):
        with patch.object(ap.sys, "platform", "linux"):
            for environ, expected in (
                ({}, "/tmp"),
                ({"TMP": "/tmp2", "TEMP": "/tmp3"}, "/tmp2"),
                ({"TEMP": "/tmp3", "TEMPDIR": "/tmp4"}, "/tmp3"),
                ({"TEMPDIR": "/tmp4"}, "/tmp4"),
                ({"TMPDIR": "/first", "TMP": "/second"}, "/first"),
                ({"TMPDIR": "", "TMP": "/second"}, None),
                ({"TMPDIR": "relative"}, None),
            ):
                with (
                    self.subTest(environ=environ),
                    patch.dict(ap.os.environ, environ, clear=True),
                ):
                    self.assertEqual(ap._ipc_rendezvous_directory(), expected)

    def test_ipc_socket_path_uses_rank_pid_and_encoded_byte_length(self):
        for directory, pid, fits in (
            ("/" + "a" * 87, 12345, True),  # 103 bytes
            ("/" + "a" * 91, 12345, True),  # 107 bytes plus NUL
            ("/" + "a" * 91, 123456, False),  # same directory, longer PID
            ("/" + "é" * 46, 12345, False),  # 108 bytes before NUL
        ):
            with (
                self.subTest(directory=directory, pid=pid),
                patch.object(ap.sys, "platform", "linux"),
                patch.dict(ap.os.environ, {"TMPDIR": directory}),
                patch.object(ap.os, "getpid", return_value=pid),
            ):
                self.assertEqual(
                    ap._ipc_rendezvous_directory(), directory if fits else None
                )

    def test_one_rank_with_unsafe_ipc_directory_disables_whole_group(self):
        def gather(reports, local, group):
            reports[:] = [local, (local[0], local[1], 1, {0, 1}, True, None)]

        with (
            patch("torch.cuda.device_count", return_value=2),
            patch("torch.cuda.can_device_access_peer", return_value=True),
            patch.object(ap, "_ipc_rendezvous_directory", return_value="/tmp"),
            patch.object(
                ap.envs.SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS, "get", return_value=False
            ),
            patch("torch.distributed.all_gather_object", side_effect=gather),
        ):
            self.assertFalse(ap._group_supported(0))
            self.assertFalse(ap._GROUP_CAPABILITY[(0, "test")])

    def test_unsafe_ipc_directory_prevents_graph_workspace_allocation(self):
        def gather(reports, local, group):
            reports[:] = [local, (local[0], local[1], 1, {0, 1}, True, "/tmp")]

        with (
            patch.object(ap, "kda_cp_async_tp_enabled", return_value=True),
            patch("torch.cuda.device"),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.device_count", return_value=2),
            patch("torch.cuda.can_device_access_peer", return_value=True),
            patch.object(ap, "_ipc_rendezvous_directory", return_value=None),
            patch("torch.distributed.all_gather_object", side_effect=gather),
            patch(
                "torch.distributed._symmetric_memory.get_symm_mem_workspace"
            ) as allocate,
        ):
            ap.prepare_kda_cp_async_graph(4096, 128, "cuda:0")
            allocate.assert_not_called()
            self.assertFalse(ap._GRAPH_WORKSPACE_CAPACITY)

    def test_eager_decode_does_not_query_async_tp_topology(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models.glm5_next import Glm5NextLinearAttention

        class ReachedProjection(Exception):
            pass

        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        layer = SimpleNamespace(
            kda_cp_async_input_gather=True,
            do_fuse_qkvbfg=True,
            forward_qkvbfg_fused=Mock(side_effect=ReachedProjection),
        )
        with (
            patch.object(ap, "kda_cp_async_tp_enabled", side_effect=AssertionError),
            patch(
                "sglang.srt.runtime_context.get_parallel", side_effect=AssertionError
            ),
            patch(
                "sglang.srt.models.glm5_next.get_parallel", side_effect=AssertionError
            ),
            self.assertRaises(ReachedProjection),
        ):
            Glm5NextLinearAttention.forward(layer, torch.empty(1, 128), batch)

    def test_unprepared_capture_does_not_start_collective(self):
        with (
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
            patch("torch.distributed.all_gather_object") as collective,
        ):
            self.assertFalse(ap._group_supported(0))
            collective.assert_not_called()

    def test_small_graph_cap_does_not_pin_workspace(self):
        with (
            patch.object(ap, "kda_cp_async_tp_enabled", return_value=True),
            patch.object(ap, "_group_supported") as supported,
            patch(
                "torch.distributed._symmetric_memory.get_symm_mem_workspace"
            ) as allocate,
        ):
            ap.prepare_kda_cp_async_graph(2048, 128, "cuda:0")
            self.assertFalse(ap._GRAPH_WORKSPACE_CAPACITY)
            supported.assert_not_called()
            allocate.assert_not_called()

    def test_small_graph_cap_preserves_larger_eager_fusion(self):
        shard = Mock(
            is_cuda=True,
            ndim=2,
            dtype=torch.bfloat16,
            shape=(4096, 128),
            device=SimpleNamespace(index=0),
        )
        weight = Mock(ndim=2, dtype=torch.bfloat16, shape=(64, 128))
        ap._GROUP_CAPABILITY[(0, "test")] = True
        expected = object()
        with patch(
            "torch.ops.symm_mem.fused_all_gather_matmul",
            return_value=(None, [expected]),
        ) as fused:
            self.assertIs(ap.try_kda_cp_async_projection(shard, weight), expected)
            fused.assert_called_once()

    def test_pinned_workspace_is_not_grown_by_larger_eager_batch(self):
        shard = Mock(
            is_cuda=True,
            ndim=2,
            dtype=torch.bfloat16,
            shape=(8192, 128),
            device=SimpleNamespace(index=0),
        )
        shard.numel.return_value = 8192 * 128
        shard.element_size.return_value = 2
        weight = Mock(ndim=2, dtype=torch.bfloat16, shape=(64, 128))
        ap._GROUP_CAPABILITY[(0, "test")] = True
        ap._GRAPH_WORKSPACE_CAPACITY[(0, "test")] = 4096 * 128 * 2
        with patch("torch.ops.symm_mem.fused_all_gather_matmul") as fused:
            self.assertIsNone(ap.try_kda_cp_async_projection(shard, weight))
            fused.assert_not_called()

    def test_shared_bcg_constructor_does_not_reserve_for_other_models(self):
        from sglang.srt.layers.cp.bcg.bcg import PrefillCPBCGInput
        from sglang.srt.layers.cp.bcg.interleave_bcg import InterleaveCPBCGInput

        runner = SimpleNamespace(
            max_num_tokens=8192,
            device="cpu",
            model_runner=SimpleNamespace(model=object()),
        )
        with (
            patch.object(PrefillCPBCGInput, "create", return_value=SimpleNamespace()),
            patch(
                "sglang.srt.layers.cp.bcg.interleave_bcg.get_parallel",
                return_value=self.parallel,
            ),
            patch(
                "torch.distributed._symmetric_memory.get_symm_mem_workspace"
            ) as allocate,
        ):
            InterleaveCPBCGInput.create(runner)
            allocate.assert_not_called()

    def test_shared_bcg_delegates_to_model_eligibility_hook(self):
        from sglang.srt.layers.cp.bcg.bcg import PrefillCPBCGInput
        from sglang.srt.layers.cp.bcg.interleave_bcg import InterleaveCPBCGInput

        model = SimpleNamespace(prepare_kda_cp_async_graph=Mock())
        runner = SimpleNamespace(
            max_num_tokens=8192, device="cpu", model_runner=SimpleNamespace(model=model)
        )
        with (
            patch.object(PrefillCPBCGInput, "create", return_value=SimpleNamespace()),
            patch(
                "sglang.srt.layers.cp.bcg.interleave_bcg.get_parallel",
                return_value=self.parallel,
            ),
        ):
            InterleaveCPBCGInput.create(runner)
        model.prepare_kda_cp_async_graph.assert_called_once_with(4096, "cpu")


if __name__ == "__main__":
    unittest.main()
