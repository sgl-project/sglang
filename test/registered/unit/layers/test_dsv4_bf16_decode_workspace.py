import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import deepseek_v4_backend
from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
from sglang.srt.layers.attention.dsv4 import bf16_decode
from sglang.srt.layers.attention.dsv4.bf16_decode import (
    BF16DecodeWorkspace,
    bf16_sparse_decode,
)
from sglang.srt.model_executor import pool_configurator
from sglang.srt.model_executor.pool_configurator import DSV4PoolConfigurator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

CPU = torch.device("cpu")
# Shape-only tensors: a 1M-context reservation is sized without allocating it.
META = torch.device("meta")
# Top-k 512 at a 1,048,576-token context: the compressed index widths and the
# per-query workspace widths they give with the 128-row SWA window.
C4_EXTRA, C128_EXTRA = 512, 8256
SWA_ONLY_WIDTH, C4_WIDTH, C128_WIDTH = 128, 640, 8448
HEAD_DIM_V = 4
_FLASH_MLA = "sglang.kernels.ops.attention.flash_mla_interface"


def _decode(workspace, *, num_queries, extra_width, device=META):
    """bf16_sparse_decode with the gather and attention kernels replaced; the
    attention echoes q, so the output shows the order the chunks came back in."""
    calls = []

    def gather(*, swa_indices, workspace, out_indices, out_lengths, **_):
        calls.append(
            SimpleNamespace(
                num_queries=swa_indices.shape[0],
                kv=workspace,
                indices=out_indices,
                lengths=out_lengths,
            )
        )

    def attend(*, q, kv, indices, topk_length, d_v, **_):
        assert kv.shape[0] == indices.numel() and topk_length.shape[0] == q.shape[0]
        return q[..., :d_v], None, None

    def index_rows(width):
        if width is None:
            return None
        return torch.empty((num_queries, width), dtype=torch.int32, device=device)

    flash_mla = types.ModuleType(_FLASH_MLA)
    flash_mla.flash_mla_sparse_fwd = attend
    q = torch.arange(num_queries * 8, dtype=torch.float32, device=device)
    q = q.view(num_queries, 1, 8)
    extra_indices = index_rows(extra_width)
    with (
        patch.object(bf16_decode, "gather_bf16_decode_workspace", gather),
        patch.dict(sys.modules, {_FLASH_MLA: flash_mla}),
    ):
        out = bf16_sparse_decode(
            q=q,
            swa_cache=None,
            swa_indices=index_rows(SWA_ONLY_WIDTH),
            swa_lengths=torch.empty(num_queries, dtype=torch.int32, device=device),
            extra_cache=None,
            extra_indices=extra_indices,
            extra_lengths=None if extra_indices is None else extra_indices[:, 0],
            workspace=workspace,
            softmax_scale=1.0,
            head_dim_v=HEAD_DIM_V,
            attn_sink=None,
        )
    return SimpleNamespace(q=q, out=out, calls=calls)


def _reservation(*, max_index_width):
    # A 64-query bucket limit and 256 running requests (257 request slots).
    return BF16DecodeWorkspace(
        device=META,
        max_num_queries=64,
        max_index_width=max_index_width,
        num_req_slots=257,
    )


class TestBF16DecodeWorkspace(CustomTestCase):
    def test_batches_take_calls_of_what_the_reservation_holds(self):
        """The KV pool budgets only the reserved rows, so a larger batch, with or
        without decode graphs, is attended in calls that fit them; the lengths hold
        one entry per request slot, so a narrower layer is not split at 64."""
        mixed_stage = _reservation(max_index_width=C128_WIDTH)
        c4_stage = _reservation(max_index_width=C4_WIDTH)
        for name, workspace, num_queries, extra_width, expected in (
            ("c128", mixed_stage, 64, C128_EXTRA, [64]),
            ("c128_over_the_rows", mixed_stage, 129, C128_EXTRA, [64, 64, 1]),
            ("c4", mixed_stage, 128, C4_EXTRA, [128]),
            # The rows hold 4,224 queries at width 128; the lengths hold 257.
            ("swa_only_over_the_slots", mixed_stage, 300, None, [257, 43]),
            # The rows of a C4-only stage hold 64 queries at its own width.
            ("c4_stage", c4_stage, 128, C4_EXTRA, [64, 64]),
        ):
            with self.subTest(name):
                run = _decode(
                    workspace, num_queries=num_queries, extra_width=extra_width
                )
                self.assertEqual([call.num_queries for call in run.calls], expected)
                self.assertEqual(tuple(run.out.shape), (num_queries, 1, HEAD_DIM_V))

    def test_alternating_batches_reuse_the_one_allocation(self):
        """Graph-captured gathers bind the workspace and the planner budgets it
        once: no batch may allocate a second set of buffers beside it or move it,
        and chunked outputs must come back in query order."""
        workspace = BF16DecodeWorkspace(
            device=CPU, max_num_queries=4, max_index_width=C4_WIDTH, num_req_slots=10
        )
        buffers = workspace.get(num_queries=1, index_width=C4_WIDTH)
        held = tuple(buffer.data_ptr() for buffer in buffers)
        no_allocation = AssertionError("the workspace allocated a second buffer")
        with patch.object(bf16_decode, "_allocate_rows", side_effect=no_allocation):
            for num_queries, extra_width, num_calls in (
                (9, C4_EXTRA, 3),
                (9, None, 1),
                (4, C4_EXTRA, 1),
            ):
                with self.subTest(num_queries=num_queries, extra_width=extra_width):
                    run = _decode(
                        workspace,
                        num_queries=num_queries,
                        extra_width=extra_width,
                        device=CPU,
                    )
                    self.assertEqual(len(run.calls), num_calls)
                    self.assertTrue(torch.equal(run.out, run.q[..., :HEAD_DIM_V]))
                    for call in run.calls:
                        buffers = (call.kv, call.indices, call.lengths)
                        ptrs = tuple(buffer.data_ptr() for buffer in buffers)
                        self.assertEqual(ptrs, held)


class TestBF16DecodeWorkspaceStageOwnership(CustomTestCase):
    CONTEXT_LEN = 1 << 20
    PAGE_SIZE = 256
    MAX_RUNNING_REQUESTS = 256

    def _exec(self):
        decode = SimpleNamespace(bs=[1, 8, 64])
        return SimpleNamespace(
            graph=SimpleNamespace(cuda_graph_config=SimpleNamespace(decode=decode))
        )

    def _backend(self, sources):
        backend = object.__new__(DeepseekV4AttnBackend)
        # Model-wide ratios; a stage owns only some of them.
        backend.has_c4 = backend.has_c128 = True
        backend.main_kv_bf16 = True
        backend.token_to_kv_pool = SimpleNamespace(
            sources_by_ratio=sources, num_req_slots=self.MAX_RUNNING_REQUESTS + 1
        )
        backend.index_topk = 512
        backend.max_kv_len = self.CONTEXT_LEN + self.PAGE_SIZE
        backend.page_size = self.PAGE_SIZE
        backend.device = META
        backend.is_draft_runner = False
        backend.speculative_num_draft_tokens = None
        return backend

    def _planner(self, sources):
        planner = object.__new__(DSV4PoolConfigurator)
        planner._main_kv_bf16 = True
        planner.stage_owner_layers = sources
        planner.page_size = self.PAGE_SIZE
        planner.disaggregation_mode = "null"
        planner.disaggregation_decode_extra_slots = 0
        planner._bf16_decode_index_topk = 512
        planner._bf16_decode_max_kv_len = self.CONTEXT_LEN + self.PAGE_SIZE
        return planner

    def test_reserved_width_follows_the_stage_own_ratios(self):
        """Each pipeline stage holds the workspace its own compress ratios need,
        the shape and bytes DSV4PoolConfigurator budgets for that stage, and
        capturing decode graphs keeps that one reservation."""
        for name, sources, expected_width in (
            ("c4_only", {4: [3]}, C4_WIDTH),
            ("c128_only", {128: [41]}, C128_WIDTH),
            ("c4_and_c128", {4: [2], 128: [3]}, C128_WIDTH),
            ("swa_only", {}, SWA_ONLY_WIDTH),
        ):
            backend = self._backend(sources)
            planner = self._planner(sources)
            with (
                self.subTest(name),
                patch.object(deepseek_v4_backend, "get_exec", self._exec),
                patch.object(pool_configurator, "get_exec", self._exec),
            ):
                workspace = backend._create_bf16_decode_workspace()
                backend.bf16_decode_workspace = workspace
                backend.init_cuda_graph_state(max_bs=64, max_num_tokens=64)

                self.assertIs(backend.bf16_decode_workspace, workspace)
                self.assertEqual(
                    (workspace.max_num_queries, workspace.max_index_width),
                    (64, expected_width),
                )
                self.assertEqual(
                    planner._bf16_decode_workspace_shape(self.MAX_RUNNING_REQUESTS),
                    (64, expected_width),
                )
                self.assertEqual(
                    planner._bf16_decode_workspace_fixed_bytes(
                        self.MAX_RUNNING_REQUESTS
                    ),
                    workspace.nbytes,
                )


if __name__ == "__main__":
    unittest.main()
