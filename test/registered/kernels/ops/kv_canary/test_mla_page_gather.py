"""The optimized MLA gathers must check the token list they actually consume."""

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.kv_canary.consts import FailReason
from sglang.srt.kv_canary.config import CanaryMode
from sglang.srt.kv_canary.runner.violation_reporter import ViolationReporter
from sglang.srt.kv_canary.state import ViolationLog
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.model_executor.forward_batch_deepseek_mha_mixin import (
    ForwardBatchDeepSeekMHAMixin,
)
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestMlaPageGather(CustomTestCase):
    def setUp(self):
        self.log = ViolationLog.allocate(ring_capacity=2, device=torch.device("cuda"))
        # Lane order differs from request order. Pages may be nonadjacent.
        self.tokens = torch.zeros((3, 128), dtype=torch.int32, device="cuda")
        self.tokens[2, :64] = torch.arange(64, 128, device="cuda")
        self.tokens[2, 64:] = torch.arange(256, 320, device="cuda")
        self.tokens[1, :64] = torch.arange(128, 192, device="cuda")

        class PagedMLA(AttentionBackend):
            _kv_shard_pool = _draft_kv_ring = None
            _use_mla_dcp = FlashAttentionBackend._use_mla_dcp
            _maybe_init_local_attn_metadata = (
                FlashAttentionBackend._maybe_init_local_attn_metadata
            )
            gather_mla_pages = FlashAttentionBackend.gather_mla_pages

        backend = PagedMLA()
        backend.req_to_token = self.tokens
        backend.req_to_token_pool = SimpleNamespace(req_to_token=self.tokens)
        backend.token_to_kv_pool = SimpleNamespace(
            size=8192,
            id_spaces=lambda: {IdSpaceKind.FULL: IdSpace(key=(IdSpaceKind.FULL, None))},
        )
        backend.page_size = 64
        backend.mla_page_log = self.log
        backend.device = self.tokens.device
        backend.fa_impl_ver, backend.use_mla, backend.topk = 3, True, 1
        backend.use_sliding_window_kv_pool = backend.is_prefill_aware_swa = False
        backend.local_attn_builder = None
        backend.runner_ids = RunnerIds(
            req_to_token=self.tokens,
            token_to_kv_pool_allocator=None,
            token_to_kv_pool=backend.token_to_kv_pool,
            page_size=backend.page_size,
            device="cuda",
        )
        self.backend = backend
        self.enterContext(forward_context(ForwardContext(attn_backend=backend)))
        batch = ForwardBatchDeepSeekMHAMixin()
        batch.forward_mode = ForwardMode.EXTEND
        batch.req_pool_indices = torch.tensor([2, 1], device="cuda")
        batch.batch_size = 2
        batch.seq_lens = torch.tensor([67, 4], device="cuda")
        batch.seq_lens_cpu = torch.tensor([67, 4])
        batch.extend_seq_lens = torch.tensor([1, 1], device="cuda")
        batch.extend_seq_lens_cpu = [1, 1]
        batch.extend_prefix_lens_cpu = [66, 3]
        batch.encoder_lens = batch.attn_cp_metadata = batch.iteration_ids = None
        FlashAttentionBackend.init_forward_metadata(backend, batch)
        self.batch = batch

    def test_one_shot_and_chunked_use_live_page_offsets(self):
        batch = self.batch
        self.tokens[2, 2] = 4500
        out = batch.fetch_mha_one_shot_kv_indices()
        self.assertEqual(out[:4].tolist(), [64, 65, 0, 67])
        self.assertEqual(out[-7:].tolist(), [256, 257, 258, 128, 129, 130, 131])
        # Strictly increasing, but one slot skipped inside a partial page.
        self.tokens[2, 66] = 259
        batch.num_prefix_chunks = 1
        batch.prefix_chunk_starts = torch.tensor([[63, 1]], device="cuda")
        batch.prefix_chunk_seq_lens = torch.tensor([[4, 2]], device="cuda")
        batch.prefix_chunk_cu_seq_lens = torch.tensor([[0, 4, 6]], device="cuda")
        batch.prefix_chunk_num_tokens = [6]
        batch.prepare_chunked_kv_indices(torch.device("cuda"))
        self.assertEqual(
            batch.prefix_chunk_kv_indices[0].tolist(), [127, 256, 257, 0, 129, 130]
        )
        self.assertEqual(self.log.violation_write_index.item(), 2)
        for row, (slot, pos, expected) in zip(
            self.log.violation_ring.tolist(), [(4500, 2, 66), (259, 66, 258)]
        ):
            self.assertEqual((row[1], row[2], row[6]), (slot, pos, expected))
            self.assertEqual(row[7], FailReason.VERIFY_PAGE_MISMATCH)

        reporter = ViolationReporter(
            config=SimpleNamespace(mode=CanaryMode.RAISE),
            device_state=SimpleNamespace(violation_log=self.log),
        )
        with self.assertRaisesRegex(
            RuntimeError, "token slot=4500 page-derived slot=66"
        ):
            reporter.log_or_raise_violation(write_index=2, outer_step_counter=1)

    def test_full_graph_refill_checks_live_rows_only(self):
        class PrefixReplay:
            _populate_chunked_prefix_buffers = (
                PrefillCudaGraphRunner._populate_chunked_prefix_buffers
            )

        runner = PrefixReplay()
        runner.model_runner = SimpleNamespace(
            attn_backend=self.backend,
            req_to_token_pool=self.backend.req_to_token_pool,
            canary_manager=object(),
        )
        runner.device = torch.device("cuda")
        runner._capture_req_slots = 2
        runner._prefix_chunk_len = 4
        runner._prefix_chunk_capacity = 8
        runner._prefix_capture_variants = (2,)
        runner._prefill_static_buffers = {
            "req_pool_indices": self.batch.req_pool_indices
        }
        runner._prefix_capture_batches = {0: SimpleNamespace(num_prefix_chunks=2)}
        runner._prefix_capture_buffers = (
            PrefillCudaGraphRunner._create_chunked_prefix_buffers(runner)
        )
        self.batch.extend_prefix_lens_cpu = [6, 1]
        self.tokens[2, 6] = -1  # beyond the live prefix
        PrefillCudaGraphRunner._prepare_chunked_prefix_replay(runner, 0, self.batch)
        stable = runner._prefix_capture_buffers.kv_indices
        self.assertEqual(stable[1, :2].tolist(), [68, 69])
        self.assertEqual(self.log.violation_write_index.item(), 0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            observed = stable[1, :4].clone()
        self.tokens[2, 5] = 99999
        self.batch.extend_prefix_lens_cpu = [7, 0]
        PrefillCudaGraphRunner._prepare_chunked_prefix_replay(runner, 0, self.batch)
        graph.replay()
        self.assertEqual(observed.tolist(), [68, 0, 0, 0])
        self.assertEqual(self.log.violation_write_index.item(), 1)


if __name__ == "__main__":
    unittest.main()
