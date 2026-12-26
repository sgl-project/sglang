import unittest
from unittest.mock import patch

import torch
import triton

from sglang.kernels.ops.moe.map_local_experts import (
    _map_topk_ids_to_local_experts_kernel,
    map_topk_ids_to_local_experts,
)
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher import standard as standard_mod
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.runtime_context import get_flags, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_DEVICE = "cuda"
_REMAP_KERNEL_NAME = "_map_topk_ids_to_local_experts_kernel"


def _make_triton_launch_observer(launches: list[str]):
    """Build a Triton launch_enter_hook callback compatible with Triton LazyDict."""

    def _on_launch(metadata) -> None:
        data = metadata if isinstance(metadata, dict) else metadata.get()
        launches.append(data["name"])

    return _on_launch


class TestTritonLaunchObserver(CustomTestCase):
    def test_launch_observer_with_real_triton_lazy_dict(self):
        from triton.compiler.compiler import LazyDict

        launches: list[str] = []
        on_launch = _make_triton_launch_observer(launches)
        launch_hook = triton.knobs.runtime.launch_enter_hook
        launch_hook.add(on_launch)
        try:
            remap_meta = LazyDict(
                {"name": _REMAP_KERNEL_NAME, "function": None, "stream": 0}
            )
            remap_meta.add(lambda tag: {"extra": tag}, ("remap",))
            launch_hook(remap_meta)
            self.assertEqual(launches, [_REMAP_KERNEL_NAME])

            launches.clear()
            unrelated_meta = LazyDict(
                {"name": "unrelated_triton_kernel", "function": None, "stream": 0}
            )
            launch_hook(unrelated_meta)
            self.assertEqual(launches, ["unrelated_triton_kernel"])
            self.assertNotEqual(launches, [_REMAP_KERNEL_NAME])
            self.assertNotIn(_REMAP_KERNEL_NAME, launches)
        finally:
            launch_hook.remove(on_launch)

        launches.clear()
        launch_hook(
            LazyDict({"name": _REMAP_KERNEL_NAME, "function": None, "stream": 0})
        )
        self.assertEqual(launches, [])


@unittest.skipUnless(
    torch.cuda.is_available(), "map_topk_ids_to_local_experts needs CUDA"
)
class TestMapLocalExperts(CustomTestCase):
    def test_matches_eager_and_oob_handling(self):
        torch.manual_seed(17)
        for mapping_dtype in (torch.int32, torch.int64):
            for dtype in (torch.int32, torch.int64):
                for num_experts, topk in ((72, 8), (128, 8), (288, 8)):
                    mapping = torch.full(
                        (num_experts,), -1, dtype=mapping_dtype, device=_DEVICE
                    )
                    half = num_experts // 2
                    mapping[half:] = torch.arange(
                        num_experts - half, dtype=mapping_dtype, device=_DEVICE
                    )
                    for m_rows in (0, 1, 16, 64):
                        with self.subTest(
                            mapping_dtype=mapping_dtype,
                            dtype=dtype,
                            num_experts=num_experts,
                            m_rows=m_rows,
                        ):
                            raw = torch.randint(
                                -1,
                                num_experts,
                                (m_rows, topk),
                                dtype=dtype,
                                device=_DEVICE,
                            )
                            if m_rows > 0:
                                raw[0, :5] = torch.tensor(
                                    [-1, 0, half - 1, half, num_experts - 1],
                                    dtype=dtype,
                                    device=_DEVICE,
                                )
                            expected = torch.where(
                                raw < 0,
                                -1,
                                mapping[raw.clamp(0, num_experts - 1)],
                            )
                            out = map_topk_ids_to_local_experts(
                                topk_ids=raw, local_expert_mapping=mapping
                            )
                            self.assertEqual(out.dtype, mapping.dtype)
                            self.assertTrue(torch.equal(out, expected))

                            if m_rows > 0:
                                oob = raw.clone()
                                oob[0, 0] = -7
                                oob[0, 1] = num_experts
                                oob[0, 2] = num_experts + 5
                                out_oob = map_topk_ids_to_local_experts(
                                    topk_ids=oob, local_expert_mapping=mapping
                                )
                                self.assertEqual(out_oob.dtype, mapping.dtype)
                                self.assertEqual(int(out_oob[0, 0].item()), -1)
                                self.assertEqual(int(out_oob[0, 1].item()), -1)
                                self.assertEqual(int(out_oob[0, 2].item()), -1)

    def test_cuda_graph_replay(self):
        num_experts, m_rows, topk = 288, 16, 8
        mapping = torch.full((num_experts,), -1, dtype=torch.int32, device=_DEVICE)
        mapping[72:144] = torch.arange(72, dtype=torch.int32, device=_DEVICE)
        topk_ids = torch.randint(
            -1, num_experts, (m_rows, topk), dtype=torch.int32, device=_DEVICE
        )
        out_buf = torch.empty_like(topk_ids)

        def step():
            out_buf.copy_(
                map_topk_ids_to_local_experts(
                    topk_ids=topk_ids, local_expert_mapping=mapping
                )
            )

        stream = torch.cuda.Stream(device=_DEVICE)
        stream.wait_stream(torch.cuda.current_stream(_DEVICE))
        with torch.cuda.stream(stream):
            for _ in range(3):
                step()
        torch.cuda.current_stream(_DEVICE).wait_stream(stream)
        torch.cuda.synchronize(_DEVICE)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            step()
        torch.cuda.synchronize(_DEVICE)

        for fill_vals in ((-1, 0, 72, 143, 144, 287), (-1, 71, 72, 100, -1, 200)):
            topk_ids[0, : len(fill_vals)] = torch.tensor(
                fill_vals, dtype=torch.int32, device=_DEVICE
            )
            graph.replay()
            torch.cuda.synchronize(_DEVICE)
            expected = torch.where(
                topk_ids < 0,
                torch.tensor(-1, dtype=torch.int32, device=_DEVICE),
                mapping[topk_ids.clamp(0, num_experts - 1)],
            )
            self.assertTrue(torch.equal(out_buf, expected))


@unittest.skipUnless(
    torch.cuda.is_available(), "StandardDispatcher Triton remap test needs CUDA"
)
class TestStandardDispatcherMapLocalExperts(CustomTestCase):
    def test_standard_dispatcher_triton_and_strided_fallback(self):
        self.assertTrue(standard_mod._is_cuda)
        self.assertIs(
            standard_mod.map_topk_ids_to_local_experts, map_topk_ids_to_local_experts
        )

        # Distinct NUM_EXPERTS=96 (not used in TestMapLocalExperts) guarantees a
        # real cold Triton specialization compile even when run in the full suite.
        num_experts = 96
        config = MoeRunnerConfig(
            num_experts=num_experts,
            num_local_experts=48,
            num_fused_shared_experts=0,
        )
        with (
            get_parallel().override(moe_ep_size=2, moe_ep_rank=1),
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.TRITON, a2a_backend=MoeA2ABackend.NONE
            ),
        ):
            dispatcher = standard_mod.StandardDispatcher(config)
        dispatcher.prebuild()

        contig_map = dispatcher.local_expert_mapping
        self.assertIsNotNone(contig_map)
        self.assertTrue(contig_map.is_cuda and contig_map.is_contiguous())
        self.assertEqual(contig_map.dtype, torch.int32)

        # Same valid int64 inputs with -1 sentinels, nonlocal [0..47], and local [48..95].
        topk_ids_cpu = torch.tensor(
            [
                [-1, 0, 1, 23, 47, 48, 49, 95],
                [48, -1, 72, 12, 95, 47, 64, -1],
                [0, 47, 48, 95, -1, -1, 50, 10],
                [95, 80, 60, 48, 47, 30, 0, -1],
            ],
            dtype=torch.int64,
        )
        mapping_list = contig_map.cpu().tolist()
        expected_cpu = torch.tensor(
            [
                [-1 if idx < 0 else mapping_list[idx] for idx in row]
                for row in topk_ids_cpu.tolist()
            ],
            dtype=torch.int32,
        )

        contig_ids = topk_ids_cpu.to(device=_DEVICE)
        self.assertTrue(contig_ids.is_cuda and contig_ids.is_contiguous())
        self.assertEqual(contig_ids.dtype, torch.int64)

        strided_ids_backing = torch.full(
            (topk_ids_cpu.shape[0], topk_ids_cpu.shape[1] * 2),
            7,
            dtype=torch.int64,
            device=_DEVICE,
        )
        strided_ids_backing[:, ::2] = contig_ids
        strided_ids = strided_ids_backing[:, ::2]
        self.assertTrue(strided_ids.is_cuda and not strided_ids.is_contiguous())
        self.assertEqual(strided_ids.dtype, torch.int64)

        strided_map_backing = torch.full(
            (num_experts * 2,), 99, dtype=torch.int32, device=_DEVICE
        )
        strided_map_backing[::2] = contig_map
        strided_map = strided_map_backing[::2]
        self.assertTrue(strided_map.is_cuda and not strided_map.is_contiguous())
        self.assertEqual(strided_map.dtype, torch.int32)

        hidden_states = torch.zeros(
            (topk_ids_cpu.shape[0], 16), dtype=torch.bfloat16, device=_DEVICE
        )
        topk_weights = torch.ones(
            topk_ids_cpu.shape, dtype=torch.float32, device=_DEVICE
        )
        router_logits = torch.zeros(
            (topk_ids_cpu.shape[0], num_experts), dtype=torch.float32, device=_DEVICE
        )

        launches: list[str] = []
        on_launch = _make_triton_launch_observer(launches)
        launch_hook = triton.knobs.runtime.launch_enter_hook
        launch_hook.add(on_launch)
        try:
            with patch.object(
                standard_mod,
                "map_topk_ids_to_local_experts",
                wraps=standard_mod.map_topk_ids_to_local_experts,
            ) as wrapped_triton:
                # 1. Contiguous CUDA IDs + contiguous CUDA map -> real cold Triton compile & launch
                device_idx = torch.cuda.current_device()
                cache_before = len(
                    _map_topk_ids_to_local_experts_kernel.device_caches[device_idx][0]
                )
                dispatcher.local_expert_mapping = contig_map
                out_contig = dispatcher.dispatch(
                    hidden_states,
                    StandardTopKOutput(
                        topk_weights=topk_weights,
                        topk_ids=contig_ids,
                        router_logits=router_logits,
                    ),
                )
                torch.cuda.synchronize(_DEVICE)
                cache_after = len(
                    _map_topk_ids_to_local_experts_kernel.device_caches[device_idx][0]
                )
                self.assertEqual(wrapped_triton.call_count, 1)
                self.assertEqual(launches, [_REMAP_KERNEL_NAME])
                self.assertEqual(cache_after, cache_before + 1)
                self.assertTrue(out_contig.topk_output.topk_ids.is_cuda)
                self.assertEqual(out_contig.topk_output.topk_ids.dtype, torch.int32)
                self.assertTrue(
                    torch.equal(out_contig.topk_output.topk_ids.cpu(), expected_cpu)
                )

                # 2. Strided CUDA IDs + contiguous CUDA map -> real eager fallback (no Triton launch)
                launches.clear()
                wrapped_triton.reset_mock()
                dispatcher.local_expert_mapping = contig_map
                out_strided_ids = dispatcher.dispatch(
                    hidden_states,
                    StandardTopKOutput(
                        topk_weights=topk_weights,
                        topk_ids=strided_ids,
                        router_logits=router_logits,
                    ),
                )
                torch.cuda.synchronize(_DEVICE)
                self.assertEqual(wrapped_triton.call_count, 0)
                self.assertEqual(launches, [])
                self.assertTrue(out_strided_ids.topk_output.topk_ids.is_cuda)
                self.assertEqual(
                    out_strided_ids.topk_output.topk_ids.dtype, torch.int32
                )
                self.assertTrue(
                    torch.equal(
                        out_strided_ids.topk_output.topk_ids.cpu(), expected_cpu
                    )
                )

                # 3. Contiguous CUDA IDs + strided CUDA map -> real eager fallback (no Triton launch)
                launches.clear()
                wrapped_triton.reset_mock()
                dispatcher.local_expert_mapping = strided_map
                out_strided_map = dispatcher.dispatch(
                    hidden_states,
                    StandardTopKOutput(
                        topk_weights=topk_weights,
                        topk_ids=contig_ids,
                        router_logits=router_logits,
                    ),
                )
                torch.cuda.synchronize(_DEVICE)
                self.assertEqual(wrapped_triton.call_count, 0)
                self.assertEqual(launches, [])
                self.assertTrue(out_strided_map.topk_output.topk_ids.is_cuda)
                self.assertEqual(
                    out_strided_map.topk_output.topk_ids.dtype, torch.int32
                )
                self.assertTrue(
                    torch.equal(
                        out_strided_map.topk_output.topk_ids.cpu(), expected_cpu
                    )
                )
        finally:
            launch_hook.remove(on_launch)


if __name__ == "__main__":
    unittest.main()
