"""CPU contracts for the common draft-extend runner and device backends."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.hardware_backend.npu.graph_runner import npu_cudagraph_backend as npu
from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.runner_backend import utils as backend_utils
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
    FullCudaGraphBackend,
)
from sglang.srt.speculative import eagle_draft_extend_cuda_graph_runner as mod
from sglang.srt.speculative import eagle_megakernel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestEagleDraftExtendCudaGraphRunner(unittest.TestCase):
    def _runner(
        self, *, npu_backend=False, steps=2, width=6, pp_size=1, vocab_shard_draft=False
    ):
        attn_backend = SimpleNamespace(
            init_cuda_graph_state=mock.Mock(),
            get_cuda_graph_seq_len_fill_value=lambda: width,
            init_forward_metadata_out_graph=mock.Mock(),
            shared_read_ends=lambda mode: SharedReadEnds.POST_REPLAY,
        )
        model_runner = SimpleNamespace(
            device="cpu",
            model=SimpleNamespace(),
            kv_cache_configurator=SimpleNamespace(modelslim_cache_layout=None),
            device_timer=None,
            model_config=SimpleNamespace(
                dtype=torch.float32,
                vocab_size=8,
                hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
                model_is_mrope=False,
            ),
            graph_shared_output=SimpleNamespace(
                get_logits_buffer=lambda vocab, rows: torch.zeros(rows, vocab)
            ),
        )
        worker = SimpleNamespace(
            draft_runner=model_runner,
            draft_runtime=eagle_megakernel.STOCK_EAGLE_DRAFT_RUNTIME,
            draft_extend_attn_backend=attn_backend,
            speculative_algorithm=SimpleNamespace(is_standalone=lambda: False),
            seed_dsa_topk_from_draft_extend=False,
            vocab_shard_draft=vocab_shard_draft,
            topk=1,
        )
        device_module = SimpleNamespace(
            current_device=lambda: 0, set_device=mock.Mock(), Event=mock.Mock()
        )
        runtime = SimpleNamespace(
            graph=SimpleNamespace(
                disable_cuda_graph_padding=False,
                enable_profile_cuda_graph=False,
                cuda_graph_config=SimpleNamespace(
                    decode=SimpleNamespace(backend=Backend.FULL)
                ),
            ),
            mamba=SimpleNamespace(enable_mamba_extra_buffer=False),
            features=SimpleNamespace(enable_memory_saver=False),
        )

        def resolve_backend(runner):
            # This must run before allocation; no constructor may require buffers.
            self.assertFalse(hasattr(runner, "buffers"))
            self.assertEqual(runner.captured_req_width, width)
            if npu_backend:
                # Exercise the real factory with its unchanged signature while
                # keeping all allocations on CPU and device methods mocked.
                with (
                    mock.patch.object(model_runner, "device", "npu"),
                    mock.patch.object(backend_utils, "get_exec", return_value=runtime),
                ):
                    backend = backend_utils.resolve_decode_backend(runner)
                self.addCleanup(backend.cleanup)
                self.assertIs(backend._decode_runner, runner)
                return backend
            # No graph capture runs in this fixture; exercise the inherited
            # dtype property without creating a CUDA graph.
            return FullCudaGraphBackend.__new__(FullCudaGraphBackend)

        with contextlib.ExitStack() as stack:
            replacements = {
                "get_exec": runtime,
                "get_parallel": SimpleNamespace(pp_size=pp_size),
                "deployment_attn_dp_size": 1,
                "get_flags": SimpleNamespace(
                    capture=SimpleNamespace(enable_torch_compile=False)
                ),
                "get_spec": SimpleNamespace(
                    speculative_num_steps=steps,
                    speculative_use_rejection_sampling=False,
                ),
                "get_schedule": SimpleNamespace(disable_overlap_schedule=False),
                "get_batch_sizes_to_capture": ([1, 4], []),
                "resolve_num_tokens_per_req": width,
                "get_draft_input_from_target_hidden_dim": 3,
                "require_gathered_buffer": False,
                "require_mlp_tp_gather": False,
                "require_mlp_sync": False,
                "require_attn_tp_gather": False,
            }
            for name, result in replacements.items():
                stack.enter_context(mock.patch.object(mod, name, return_value=result))
            stack.enter_context(
                mock.patch.object(
                    eagle_megakernel, "megakernel_graph_variants", return_value=None
                )
            )
            stack.enter_context(
                mock.patch.object(
                    mod, "resolve_decode_backend", side_effect=resolve_backend
                )
            )
            stack.enter_context(
                mock.patch.object(
                    mod.torch, "get_device_module", return_value=device_module
                )
            )
            stack.enter_context(
                mock.patch.object(mod, "model_capture_mode", contextlib.nullcontext)
            )
            stack.enter_context(mock.patch.object(mod, "DeepEPCudaGraphRunnerAdapter"))
            stack.enter_context(
                mock.patch.object(mod.EagleDraftExtendInputBuffers, "share_buffers")
            )
            stack.enter_context(
                mock.patch.object(mod.EAGLEDraftExtendCudaGraphRunner, "capture")
            )
            stack.enter_context(
                mock.patch.object(
                    npu,
                    "get_parallel",
                    return_value=SimpleNamespace(
                        tp_group=SimpleNamespace(world_size=1)
                    ),
                )
            )
            stack.enter_context(
                mock.patch.object(
                    npu.TorchMemorySaverAdapter, "create", return_value=None
                )
            )
            runner = mod.EAGLEDraftExtendCudaGraphRunner(worker)
        runner.model_context = contextlib.nullcontext
        return runner

    def test_backend_dtype_is_available_before_buffer_allocation(self):
        # D=6 deliberately differs from S+1, including the S=1 case.
        for npu_backend, dtype in ((False, torch.int64), (True, torch.int32)):
            for steps in (1, 2):
                with self.subTest(npu=npu_backend, steps=steps):
                    runner = self._runner(npu_backend=npu_backend, steps=steps)
                    if npu_backend:
                        self.assertIs(runner.backend._decode_runner, runner)
                    self.assertEqual(runner.buffers.out_cache_loc.dtype, dtype)
                    self.assertEqual(runner.buffers.out_cache_loc.numel(), 4 * 6)
                    self.assertEqual(
                        runner.buffers.select_index.tolist(), [5, 11, 17, 23]
                    )

    def test_vocab_shard_draft_keeps_only_a_top1_buffer(self):
        stock = self._runner()
        self.assertEqual(tuple(stock.buffers.next_token_logits_buffer.shape), (4, 8))
        self.assertIsNone(stock.buffers.vocab_shard_topk_index)

        sharded = self._runner(vocab_shard_draft=True)
        self.assertTrue(sharded.vocab_shard_draft)
        self.assertIsNone(sharded.buffers.next_token_logits_buffer)
        top1 = sharded.buffers.vocab_shard_topk_index
        self.assertEqual((tuple(top1.shape), top1.dtype), ((4, 1), torch.int64))

    def test_top1_in_graph_needs_one_pp_stage_overlap_and_no_persistence(self):
        # Graph-owned rows must be consumed before another graph replays: the last
        # PP stage sends them after later microbatches replay, and without overlap
        # scheduling a batch keeps them across a prefill. Graph persistence
        # captures without warm-up and restores a plain LogitsProcessorOutput.
        spec = SimpleNamespace(speculative_use_rejection_sampling=False)
        for pp_size, disable_overlap, persistence, active in (
            (1, False, False, True),
            (2, False, False, False),
            (1, True, False, False),
            (1, False, True, False),
        ):
            with self.subTest(
                pp_size=pp_size,
                disable_overlap=disable_overlap,
                persistence=persistence,
            ):
                runner = self._runner(pp_size=pp_size)
                schedule = SimpleNamespace(disable_overlap_schedule=disable_overlap)
                foundry = SimpleNamespace(enabled=persistence)
                with (
                    mock.patch.object(mod, "_is_cuda", True),
                    mock.patch.object(mod, "get_spec", return_value=spec),
                    mock.patch.object(mod, "get_schedule", return_value=schedule),
                    mock.patch.object(mod, "get_foundry_adapter", return_value=foundry),
                ):
                    self.assertIs(runner.captures_top1(), active)

    def test_captured_top1_matches_eager_ops(self):
        # bs 4 of width 6; the seed capture holds one indexer top-k row per token.
        runner = self._runner()
        runner.buffers.dsa_seed_topk_capture = torch.arange(24 * 3).view(24, 3)
        logits = torch.randn(4, 8)
        hidden = torch.randn(4, 5)
        out = runner._capture_top1(
            mod.LogitsProcessorOutput(next_token_logits=logits, hidden_states=hidden),
            bs=4,
            num_tokens=24,
            return_rows=True,
        )
        self.assertIs(out.next_token_logits, logits)
        self.assertIs(out.hidden_states, hidden)
        self.assertTrue(torch.equal(out.topk_index, logits.argmax(-1, keepdim=True)))
        self.assertTrue(torch.equal(out.topk_p, torch.ones(4, 1)))
        select_index = runner.buffers.select_index[:4]
        self.assertTrue(
            torch.equal(
                out.dsa_seed_topk, runner.buffers.dsa_seed_topk_capture[select_index]
            )
        )

    def test_sharded_top1_and_seed_rows_follow_graph_ownership(self):
        # Only the first two of four captured request slots belong to this shape.
        runner = self._runner(vocab_shard_draft=True)
        seeds = torch.arange(12 * 3).view(12, 3)
        runner.buffers.dsa_seed_topk_capture = seeds
        logits = torch.randn(8, 4)
        hidden = torch.randn(2, 5)
        layout = object()
        indices = torch.tensor([[11], [8]])
        for return_rows in (True, False):
            with (
                self.subTest(return_rows=return_rows),
                mock.patch.object(
                    mod, "distributed_argmax", return_value=indices
                ) as argmax,
                mock.patch.object(mod, "draft_top1_proposal") as stock,
            ):
                out = runner._capture_top1(
                    mod.LogitsProcessorOutput(
                        next_token_logits=logits,
                        next_token_logits_layout=layout,
                        hidden_states=hidden,
                    ),
                    bs=2,
                    num_tokens=12,
                    return_rows=return_rows,
                )
                argmax.assert_called_once_with(logits, layout, distinct_batches=True)
                stock.assert_not_called()
                self.assertIsNone(out.next_token_logits)
                self.assertIs(out.hidden_states, hidden)
                if return_rows:
                    self.assertIsInstance(out, mod.DraftExtendLogitsOutput)
                    self.assertTrue(torch.equal(out.topk_index, indices))
                    self.assertTrue(torch.equal(out.topk_p, torch.ones(2, 1)))
                    select = runner.buffers.select_index[:2]
                    self.assertTrue(torch.equal(out.dsa_seed_topk, seeds[select]))
                else:
                    self.assertNotIsInstance(out, mod.DraftExtendLogitsOutput)
                    buffer = runner.buffers.vocab_shard_topk_index
                    self.assertTrue(torch.equal(buffer[:2], indices))
                    self.assertEqual(buffer[2:].tolist(), [[0], [0]])


if __name__ == "__main__":
    unittest.main()
