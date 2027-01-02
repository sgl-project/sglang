"""Check whether Triton metadata survives through TAIL in eager and graph mode.

The negative control refills on a separate stream during a simulated slow model.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import PretrainedConfig

from sglang.kernels.ops.kv_canary.verify import CanaryLaunchTag
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.kv_canary.api import _attach_to_model_runner
from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
from sglang.srt.kv_canary.config import CanaryMode
from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
from sglang.srt.kv_canary.single_forward_manager import manager as manager_module
from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.shared_read_event import (
    make_external_event,
    maybe_publish_prefill_shared_read_done,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kv_canary.fixtures import (
    bind_iteration,
    make_band,
    make_real_mha_pool,
    make_req_to_token_pool,
)
from sglang.test.kv_canary.runner_test_base import (
    DecodeGraphReadFence,
    make_config,
    make_perturb_config,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=45, suite="extra-a-test-1-gpu-small-amd")


def _make_real_triton_backend(
    *, device: torch.device, pool, max_bs: int = 4
) -> TritonAttnBackend:
    kv = make_real_mha_pool(str(device))
    allocator = SimpleNamespace(hands_out_virtual_ids=False)
    runner = SimpleNamespace(
        device=device,
        gpu_id=torch.cuda.current_device(),
        page_size=1,
        is_draft_worker=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        sliding_window_size=None,
        decode_num_tokens_per_req=lambda: 1,
        kv_cache_dtype=torch.bfloat16,
        req_to_token_pool=pool,
        token_to_kv_pool=kv,
        token_to_kv_pool_allocator=allocator,
        model_config=SimpleNamespace(
            attention_arch=AttentionArch.MHA,
            head_dim=64,
            v_head_dim=64,
            swa_v_head_dim=64,
            is_encoder_decoder=False,
            context_len=pool.req_to_token.shape[1],
            hf_config=PretrainedConfig(architectures=["LlamaForCausalLM"]),
            linear_attn_registry_result=None,
            get_max_num_attention_heads=lambda: 2,
            get_num_kv_heads=lambda tp, dcp: 2,
        ),
        runner_ids=RunnerIds(
            req_to_token=pool.req_to_token,
            token_to_kv_pool_allocator=allocator,
            token_to_kv_pool=kv,
            page_size=1,
            device=device,
        ),
    )
    backend = TritonAttnBackend(runner)
    backend.init_cuda_graph_state(max_bs=max_bs, max_num_tokens=max_bs)
    return backend


@unittest.skipUnless(
    torch.cuda.is_available(), "CUDA required for real Triton backend lifetime proof"
)
class TestTwoLaunchBackendScratchLifetime(CustomTestCase):
    def test_real_triton_builder_buffer_identity_ordering_and_unsafe_control(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        for mode in ("eager_same_stream", "cuda_graph_replay", "unsafe_cross_stream"):
            with self.subTest(mode=mode):
                if (
                    mode != "eager_same_stream"
                    and make_external_event(torch.cuda) is None
                ):
                    self.skipTest("requires CUDA graph external events")
                self._run_two_launch_scenario(mode)

    def _run_two_launch_scenario(self, mode):
        device = torch.device("cuda")
        band = make_band(device=device, num_slots=28)
        pool = make_req_to_token_pool(device=device, max_reqs=5, max_seq_len=8)
        backend = _make_real_triton_backend(device=device, pool=pool)
        manager = CanaryManager(
            backend_provider=lambda: backend,
            config=make_config(mode=CanaryMode.LOG, enable_verify_token_assert=False),
            perturb_config=make_perturb_config(),
            bands=(band,),
            device=device,
            req_to_token_pool=pool,
            launch_capacities=CanaryLaunchCapacities(
                per_forward_verify_capacity=32,
                per_forward_write_req_capacity=4,
                per_forward_write_entry_capacity=16,
            ),
        )
        manager.mark_init_finished()

        class DelayedModel:
            delay = False

            def forward(self, input_ids, positions, forward_batch):
                if self.delay:
                    torch.cuda._sleep(80_000_000)
                return SimpleNamespace(auxiliary_device_output=None)

        model_runner = SimpleNamespace(
            model=DelayedModel(),
            attn_backend=backend,
            canary_manager=manager,
            shared_read_done_event=None,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            kv_offload_fenced_on_forward_stream=False,
        )
        _attach_to_model_runner(model_runner=model_runner, manager=manager)

        # A and B own the first two rows. Capture uses the third and the
        # unsafe refill uses the fourth, whose slots have no canary labels.
        slots = [[2, 3, 4, 5], [8, 9, 10, 11], [15, 16, 17, 18], [20, 21, 22, 23]]
        pool.req_to_token[1:5, :4] = torch.tensor(
            slots, dtype=torch.int32, device=device
        )

        def batch(row, tokens, *, prefix=3, decode=False):
            count = len(tokens)
            length = prefix + count
            fb = ForwardBatch(
                forward_mode=ForwardMode.DECODE if decode else ForwardMode.EXTEND,
                batch_size=1,
                input_ids=torch.tensor(tokens, device=device),
                req_pool_indices=torch.tensor([row], device=device),
                seq_lens=torch.tensor([length], device=device),
                seq_lens_cpu=torch.tensor([length], dtype=torch.int32),
                seq_lens_sum=length,
                positions=torch.arange(prefix, length, device=device),
                out_cache_loc=torch.tensor(
                    slots[row - 1][prefix:length], device=device
                ),
                extend_prefix_lens=None
                if decode
                else torch.tensor([prefix], device=device),
                extend_prefix_lens_cpu=None if decode else [prefix],
                extend_seq_lens=None
                if decode
                else torch.tensor([count], device=device),
                extend_seq_lens_cpu=None if decode else [count],
                global_num_token_non_padded_cpu=count,
            )
            bind_iteration(fb, pool.req_to_token)
            return fb

        def metadata_ptrs():
            metadata = backend.forward_metadata
            return metadata.kv_indptr.data_ptr(), metadata.kv_indices.data_ptr()

        schedule = torch.cuda.Stream(device=device)

        def reuse_request_row():
            event = model_runner.shared_read_done_event
            self.assertIsNotNone(event)
            schedule.wait_event(event)
            with torch.cuda.stream(schedule):
                pool.req_to_token[1, :4].copy_(pool.req_to_token[2, :4])

        def forward(fb):
            return manager.with_ops_outside_graph(
                single_forward_indices=[0], maybe_inaccurate_forward_batch=fb
            )

        def run_eager(fb, *, release=False):
            with forward(fb), manager.with_active_single_forward_manager(0):
                backend.init_forward_metadata(fb)
                if release:
                    read_end = backend.resolve_prefill_shared_read_ends(fb)
                    self.assertIs(read_end, SharedReadEnds.PRE_REPLAY)
                    maybe_publish_prefill_shared_read_done(
                        model_runner, read_end, torch.cuda, canary_batch=fb
                    )
                    reuse_request_row()
                model_runner.model.forward(fb.input_ids, fb.positions, fb)

        for row in (1, 2, 3):
            run_eager(batch(row, [10 * row + i for i in (1, 2, 3)], prefix=0))
        model_runner.model.delay = True

        # Check the actual rows at both kernel launches. Python runs once
        # during capture, while each replay refills the same static buffers.
        stages = []
        launch = manager_module.launch_endpoints_per_forward

        def trace_launch(**kw):
            rows = kw["verify_plan"].rows
            self.assertEqual(
                (rows.indptr.data_ptr(), rows.ids.data_ptr()), metadata_ptrs()
            )
            self.assertEqual(rows.indptr.data_ptr(), backend.kv_indptr.data_ptr())
            stages.append(
                "HEAD" if kw["tag_filter"](CanaryLaunchTag.HEAD_FULL) else "TAIL"
            )
            return launch(**kw)

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with (
            patch.object(manager_module, "launch_endpoints_per_forward", trace_launch),
            torch.cuda.stream(stream),
        ):
            if mode == "eager_same_stream":
                # Opt into the audited prefill path for this packed fixture.
                backend.shared_read_ends = lambda mode: SharedReadEnds.PRE_REPLAY
                # Prepare B first so no host-to-device copies separate the launches.
                a, b = batch(1, [14]), batch(2, [24])
                run_eager(a, release=True)
                run_eager(b)
                self.assertEqual(stages, ["HEAD", "TAIL"] * 2)
            else:
                static = batch(3, [34], decode=True)
                corrupt = batch(4, [99], decode=True)
                runner = DecodeGraphReadFence(model_runner)

                def refill(fb, *, capture=False):
                    backend.init_forward_metadata_out_graph(fb, in_capture=capture)
                    self.assertEqual(
                        metadata_ptrs(),
                        (
                            backend.kv_indptr.data_ptr(),
                            backend.cuda_graph_kv_indices.data_ptr(),
                        ),
                    )

                refill(static, capture=True)
                graph = torch.cuda.CUDAGraph()
                torch.cuda.synchronize(device)
                with (
                    manager.with_active_single_forward_manager(0),
                    torch.cuda.graph(graph, stream=stream),
                ):
                    runner._prepare_capture_forward(backend, static)
                    model_runner.model.forward(
                        static.input_ids, static.positions, static
                    )
                self.assertEqual(stages, ["HEAD", "TAIL"])
                self.assertIs(
                    runner._resolve_shared_read_ends(backend, ForwardMode.DECODE),
                    SharedReadEnds.IN_REPLAY,
                )

                def replay(row, token):
                    static.req_pool_indices.fill_(row)
                    static.input_ids.fill_(token)
                    static.out_cache_loc.fill_(slots[row - 1][-1])
                    bind_iteration(static, pool.req_to_token)
                    refill(static)
                    with forward(static):
                        graph.replay()

                replay(1, 14)
                runner._publish_read_done(in_graph=True)
                reuse_request_row()
                if mode == "unsafe_cross_stream":
                    # Only the request row is free. Overwriting the private
                    # scratch here must trip A's delayed TAIL.
                    with torch.cuda.stream(schedule):
                        torch.cuda._sleep(5_000_000)
                        refill(corrupt)
                else:
                    # Same-stream order alone must keep A's buffers live.
                    replay(2, 24)

        torch.cuda.synchronize(device)
        violations = manager._device_state.violation_log.violation_write_index.item()
        if mode == "unsafe_cross_stream":
            self.assertGreater(violations, 0)
        else:
            self.assertEqual(violations, 0)
            self.assertEqual(
                band.labels.view(torch.int64)[[5, 11], :2].tolist(), [[14, 3], [24, 3]]
            )


if __name__ == "__main__":
    unittest.main()
