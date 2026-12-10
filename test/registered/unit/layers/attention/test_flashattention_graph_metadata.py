import sys
import unittest
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import sglang.srt.model_executor.model_runner as model_runner_module
import sglang.srt.speculative.spec_utils as spec_utils
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention import flashattention_backend as flashattention_module
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")


def _plain_id_spaces():
    """A static pool's one token sub-pool, indexed by its own ids."""
    return {IdSpaceKind.FULL: IdSpace(key=(IdSpaceKind.FULL, None))}


class _DraftWidthModelRunner:
    decode_num_tokens_per_req = ModelRunner.decode_num_tokens_per_req

    def __init__(self, *, algorithm, is_draft_worker, sample_from_anchor):
        self.is_draft_worker = is_draft_worker
        self.spec_algorithm = algorithm
        self.model_config = SimpleNamespace(
            is_encoder_decoder=False,
            is_local_attention_model=False,
            context_len=128,
            attention_arch=AttentionArch.MHA,
            head_dim=8,
            hf_config=SimpleNamespace(sample_from_anchor=sample_from_anchor),
            hf_text_config=SimpleNamespace(
                num_attention_heads=1, attn_logit_softcapping=None
            ),
            get_num_kv_heads=lambda _tp_size: 1,
        )
        self.device = "cpu"
        self.req_to_token_pool = SimpleNamespace(
            row_width=128, req_to_token=torch.zeros((3, 128), dtype=torch.int32)
        )
        self.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(routes_to=lambda _kind: False)
        )
        self.kv_cache_dtype = torch.float16
        self.kv_cache_dtype_str = "auto"
        self.page_size = 1
        self.sliding_window_size = None
        self.runner_ids = SimpleNamespace(is_translating=False)
        self.attention_chunk_size = None
        self.prefill_aware_swa = False
        self.server_args = SimpleNamespace()


def _fake_attention_module(name, *, with_scheduler_metadata=False):
    module = ModuleType(name)
    module.flash_attn_varlen_func = lambda: None
    module.flash_attn_with_kvcache = lambda: None
    if with_scheduler_metadata:
        module.get_scheduler_metadata = lambda: None
    return module


class TestFlashAttentionDraftWidth(CustomTestCase):
    """FlashAttention must size draft queries to the runner's row contract.

    DSpark without anchor sampling emits gamma+1 rows from the draft forward,
    while the generic target-verify resolver returns gamma for a draft worker.
    If the backend stores gamma, FA3/FA4 cumulative query metadata ends before
    the flattened draft query tensor.
    """

    def _make_backend(
        self, *, algorithm, is_draft_worker, sample_from_anchor, fa_impl_ver
    ):
        spec = SimpleNamespace(
            speculative_algorithm=algorithm.name,
            speculative_eagle_topk=None,
            speculative_num_draft_tokens=8,
        )
        runner = _DraftWidthModelRunner(
            algorithm=algorithm,
            is_draft_worker=is_draft_worker,
            sample_from_anchor=sample_from_anchor,
        )
        parallel = SimpleNamespace(
            attn_cp_size=1,
            attn_tp_size=1,
            enable_prefill_cp=False,
            attn_dp_enabled=False,
        )
        execution = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False)
        )
        model = SimpleNamespace(is_embedding=False)
        schedule = SimpleNamespace(
            chunked_prefill_size=-1, prefill_only_disable_kv_cache=False
        )
        memory = SimpleNamespace(disable_radix_cache=False)
        modules = {
            "sgl_fa3": _fake_attention_module("sgl_fa3", with_scheduler_metadata=True),
            "sglang.kernels.ops.attention.flash_attention_v4": _fake_attention_module(
                "sglang.kernels.ops.attention.flash_attention_v4"
            ),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(flashattention_module, "get_spec", return_value=spec),
            patch.object(model_runner_module, "get_spec", return_value=spec),
            patch.object(spec_utils, "get_spec", return_value=spec),
            patch.object(flashattention_module, "get_parallel", return_value=parallel),
            patch.object(flashattention_module, "get_exec", return_value=execution),
            patch.object(flashattention_module, "get_model", return_value=model),
            patch.object(flashattention_module, "get_schedule", return_value=schedule),
            patch.object(flashattention_module, "get_memory", return_value=memory),
            patch.object(flashattention_module, "get_kv_shard_pool", return_value=None),
            patch.object(
                flashattention_module, "get_device_capability", return_value=(8, 0)
            ),
        ):
            return FlashAttentionBackend(runner, fa_impl_ver=fa_impl_ver)

    def _make_forward_batch(self, *, actual_query_width):
        actual_query_token_count = 2 * actual_query_width
        return ForwardBatch(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=2,
            input_ids=torch.zeros(actual_query_token_count, dtype=torch.int64),
            req_pool_indices=torch.tensor([1, 2], dtype=torch.int64),
            seq_lens=torch.tensor([3, 5], dtype=torch.int64),
            out_cache_loc=torch.arange(actual_query_token_count, dtype=torch.int64),
            seq_lens_sum=8,
            seq_lens_cpu=torch.tensor([3, 5], dtype=torch.int64),
            spec_info=SimpleNamespace(ragged_verify_layout=None),
            encoder_lens=None,
        )

    def test_fa3_and_fa4_use_draft_query_width_contract(self):
        cases = (
            ("DSpark draft, no anchor", SpeculativeAlgorithm.DSPARK, True, False, 8, 8),
            ("DSpark draft, anchor", SpeculativeAlgorithm.DSPARK, True, True, 7, 7),
            ("DSpark target", SpeculativeAlgorithm.DSPARK, False, False, 8, 8),
            ("non-DSpark draft", SpeculativeAlgorithm.EAGLE, True, False, 8, 8),
        )
        for fa_impl_ver in (3, 4):
            for (
                name,
                algorithm,
                is_draft_worker,
                sample_from_anchor,
                expected_width,
                actual_query_width,
            ) in cases:
                with self.subTest(fa_impl_ver=fa_impl_ver, case=name):
                    backend = self._make_backend(
                        algorithm=algorithm,
                        is_draft_worker=is_draft_worker,
                        sample_from_anchor=sample_from_anchor,
                        fa_impl_ver=fa_impl_ver,
                    )
                    self.assertEqual(
                        backend.speculative_num_draft_tokens,
                        expected_width,
                    )

                    forward_batch = self._make_forward_batch(
                        actual_query_width=actual_query_width
                    )
                    backend.init_forward_metadata(forward_batch)

                    self.assertEqual(
                        backend.forward_metadata.cu_seqlens_q.tolist(),
                        [0, expected_width, 2 * expected_width],
                    )
                    backend.init_cuda_graph_state(
                        max_bs=2,
                        max_num_tokens=2 * expected_width,
                    )
                    self.assertEqual(
                        backend.target_verify_metadata["cu_seqlens_q"].tolist(),
                        [0, expected_width, 2 * expected_width],
                    )
                    if name == "DSpark draft, no anchor":
                        actual_query_token_count = forward_batch.input_ids.numel()
                        self.assertEqual(
                            backend.forward_metadata.cu_seqlens_q[-1].item(),
                            actual_query_token_count,
                            "cu_seqlens_q must cover every flattened draft query row",
                        )


class TestFlashAttentionGraphMetadata(CustomTestCase):
    def test_full_prefill_swa_buffer_uses_capture_token_capacity(self):
        backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
        backend.full_cg_prefill_metadata = None
        backend.use_sliding_window_kv_pool = True
        backend.max_num_pages = 4
        backend.max_kv_len = 4
        backend.page_size = 1
        backend.req_to_token = torch.zeros((1, 4), dtype=torch.int32)
        backend.token_to_kv_pool = SimpleNamespace(
            translate_loc_from_full_to_swa=lambda locations: locations
        )
        # The metadata builder reads `is_translating` to choose between the
        # translated block table and the strided one this test covers, so the
        # source has to be real; the stub pools disable translation, which is
        # the static-pool view the assertions below are written against.
        backend.runner_ids = RunnerIds(
            req_to_token=backend.req_to_token,
            token_to_kv_pool_allocator=SimpleNamespace(hands_out_virtual_ids=False),
            token_to_kv_pool=SimpleNamespace(id_spaces=_plain_id_spaces),
            page_size=backend.page_size,
            device="cpu",
        )
        forward_batch = SimpleNamespace(
            batch_size=1,
            seq_lens=torch.zeros(1, dtype=torch.int64),
            extend_seq_lens=torch.zeros(1, dtype=torch.int64),
            seq_lens_cpu=torch.zeros(1, dtype=torch.int64),
            req_pool_indices=torch.zeros(1, dtype=torch.int64),
            out_cache_loc=torch.arange(8, dtype=torch.int64),
            positions=torch.arange(8, dtype=torch.int64),
        )

        backend._init_full_cg_prefill_metadata(forward_batch, in_capture=True)

        self.assertEqual(backend.full_cg_prefill_swa_out_cache_loc.shape, (8,))
        forward_batch.out_cache_loc = torch.arange(9, dtype=torch.int64)
        with self.assertRaisesRegex(AssertionError, "used 9 > capacity 8"):
            backend._init_full_cg_prefill_metadata(forward_batch, in_capture=False)

    def test_empty_cpu_sequence_lengths_use_static_bound(self):
        backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
        backend.use_mla = False
        backend.req_to_token_pool = SimpleNamespace(
            row_width=16, req_to_token=torch.zeros((1, 16), dtype=torch.int32)
        )
        backend.max_kv_len = 16
        # A real source over the stub pool: the probe disables it, giving the
        # backend the strict passthrough view it now reads its tables from.
        backend.runner_ids = RunnerIds(
            req_to_token=backend.req_to_token_pool.req_to_token,
            token_to_kv_pool_allocator=SimpleNamespace(hands_out_virtual_ids=False),
            token_to_kv_pool=SimpleNamespace(id_spaces=_plain_id_spaces),
            page_size=1,
            device="cpu",
        )
        backend.is_prefill_aware_swa = False
        backend.has_swa = False
        backend.use_sliding_window_kv_pool = False
        backend.page_size = 1
        backend._compute_scheduler_metadata = lambda *_: None
        backend._maybe_init_local_attn_metadata = lambda *_: None
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            ragged_verify_layout=None,
            seq_lens=torch.empty(0, dtype=torch.int64),
            batch_size=0,
            seq_lens_cpu=torch.empty(0, dtype=torch.int64),
            spec_info=None,
            req_pool_indices=torch.empty(0, dtype=torch.int64),
            encoder_lens=None,
        )

        backend.init_forward_metadata(forward_batch)

        self.assertEqual(backend.forward_metadata.max_seq_len_k, 16)


class TestFlashAttentionMlaDcpMetadata(CustomTestCase):
    @staticmethod
    def _backend():
        backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
        backend.device = "cpu"
        backend.use_mla = True
        backend.fa_impl_ver = 3
        backend.max_kv_len = 16
        backend.max_num_pages = 16
        backend.page_size = 1
        backend._get_scheduler_metadata = None
        backend.local_attn_builder = None
        backend.use_sliding_window_kv_pool = False
        backend.topk = 1
        backend.speculative_num_draft_tokens = None
        backend.is_encoder_decoder = False
        backend.init_cuda_graph_state(max_bs=4, max_num_tokens=4)
        return backend

    @staticmethod
    def _decode_batch(seq_lens):
        return SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=len(seq_lens),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int64),
            seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
            req_pool_indices=torch.arange(len(seq_lens), dtype=torch.int64),
            spec_info=None,
            encoder_lens=None,
        )

    def test_prefill_defers_the_gathered_table_until_absorbed_mla(self):
        backend = self._backend()
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=2,
            spec_info=None,
            encoder_lens=None,
            seq_lens=torch.tensor([3, 2]),
            seq_lens_cpu=torch.tensor([3, 2]),
            extend_seq_lens=torch.tensor([2, 1]),
            extend_seq_lens_cpu=[2, 1],
            attn_dcp_metadata=SimpleNamespace(
                dcp_kv_indptr=torch.tensor([0, 3, 5]),
                dcp_kv_indices=torch.tensor([4, 1, 7, 2, 6], dtype=torch.int32),
            ),
        )
        with get_parallel().override(
            dcp_enabled=True, attn_dcp_size=2, attn_dcp_rank=0
        ):
            backend._init_mla_dcp_metadata(batch)
        metadata = backend.forward_metadata
        self.assertIsNone(metadata.page_table)
        self.assertEqual(metadata.cu_seqlens_q.tolist(), [0, 2, 3])
        self.assertEqual(metadata.cu_seqlens_k.tolist(), [0, 3, 5])
        materialized = []
        real_where = torch.where

        def record_where(*args):
            materialized.append(real_where(*args))
            return materialized[-1]

        with (
            patch.object(torch, "zeros", side_effect=AssertionError("redundant clear")),
            patch.object(torch, "where", side_effect=record_where) as where,
        ):
            table = backend._get_mla_dcp_prefill_page_table(batch)
            self.assertEqual(where.call_count, 1)
        self.assertIs(table, materialized[0])
        self.assertEqual(table.dtype, torch.int32)
        self.assertEqual(table.tolist(), [[4, 1, 7], [2, 6, 0]])
        self.assertIs(backend._get_mla_dcp_prefill_page_table(batch), table)

    def test_empty_gathered_prefill_table_is_zero(self):
        backend = self._backend()
        backend.forward_metadata = flashattention_module.FlashAttentionMetadata(
            max_seq_len_k=3
        )
        batch = SimpleNamespace(
            batch_size=2,
            seq_lens=torch.zeros(2, dtype=torch.int64),
            attn_dcp_metadata=SimpleNamespace(
                dcp_kv_indptr=torch.zeros(3, dtype=torch.int32),
                dcp_kv_indices=torch.empty(0, dtype=torch.int32),
            ),
        )
        table = backend._get_mla_dcp_prefill_page_table(batch)
        self.assertEqual(table.dtype, torch.int32)
        self.assertEqual(table.tolist(), [[0, 0, 0], [0, 0, 0]])

    def test_metadata_glue_keeps_length_dependent_dcp_fill_eager(self):
        from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
        from sglang.srt.model_executor.runner.metadata_glue_graph import (
            MetadataGlueGraph,
        )

        backend = self._backend()
        backend.max_kv_len = 512
        backend.decode_cuda_graph_metadata["page_table"] = torch.full(
            (4, 512), -1, dtype=torch.int32
        )
        backend.req_to_token = torch.arange(512, dtype=torch.int32)[None, :]
        backend.runner_ids = SimpleNamespace(is_translating=False)
        launches = []

        class Kernel:
            def __getitem__(self, grid):
                def launch(*args, **kwargs):
                    launches.append(grid)
                    table = args[3]
                    covered = min(table.shape[1], grid[1] * kwargs["PAGES_PER_BLOCK"])
                    table[:, :covered] = torch.arange(1, covered + 1)

                return launch

        hybrid = HybridAttnBackend.__new__(HybridAttnBackend)
        hybrid.prefill_backend = hybrid.decode_backend = backend
        key = (1, "decode", None)
        with (
            get_parallel().override(dcp_enabled=True, attn_dcp_size=2, attn_dcp_rank=0),
            patch.object(
                flashattention_module, "create_mla_kv_page_table_for_dcp", Kernel()
            ),
        ):
            for wrapped in (backend, hybrid):
                glue = MetadataGlueGraph("cpu")
                launches.clear()
                backend.decode_cuda_graph_metadata["page_table"].fill_(-1)
                for length in (128, 128, 128, 258):
                    glue.run(wrapped, self._decode_batch([length]), key)
                self.assertEqual(glue.disabled, wrapped is backend)
                self.assertEqual(glue._states, {})
                self.assertFalse(glue.is_captured(key))
                self.assertEqual(launches, [(1, 1)] * 3 + [(1, 2)])
                self.assertEqual(
                    backend.forward_metadata.page_table[0, 128].item(), 129
                )

    def test_hybrid_glue_checks_only_the_selected_replay_backend(self):
        from sglang.srt.layers.attention.flashmla_backend import FlashMLABackend
        from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            HybridLinearAttnBackend,
        )
        from sglang.srt.layers.attention.tbo_backend import TboAttnBackend
        from sglang.srt.model_executor.runner.metadata_glue_graph import (
            MetadataGlueGraph,
        )

        prefill = self._backend()
        decode = FlashMLABackend.__new__(FlashMLABackend)
        prefill.init_forward_metadata_out_graph = Mock()
        decode.init_forward_metadata_out_graph = Mock()
        hybrid = HybridAttnBackend.__new__(HybridAttnBackend)
        hybrid.prefill_backend, hybrid.decode_backend = prefill, decode
        hybrid.forward_metadata = None
        linear = HybridLinearAttnBackend.__new__(HybridLinearAttnBackend)
        linear.full_attn_backend = hybrid
        tbo = TboAttnBackend.__new__(TboAttnBackend)
        tbo.primary = linear
        for wrapper in (hybrid, linear, tbo):
            self.assertIs(wrapper.resolve(ForwardMode.DECODE), decode)
            self.assertIs(wrapper.resolve(ForwardMode.EXTEND), prefill)
            for spec_decode in (True, False):
                hybrid.spec_attn_is_decode = spec_decode
                self.assertIs(
                    wrapper.resolve(ForwardMode.TARGET_VERIFY),
                    decode if spec_decode else prefill,
                )
        glue = MetadataGlueGraph("cpu")
        with (
            get_parallel().override(dcp_enabled=True, attn_dcp_size=2, attn_dcp_rank=0),
            patch("torch.cuda.Stream"),
            patch("torch.cuda.CUDAGraph") as graph,
            patch("torch.cuda.graph", return_value=nullcontext()),
        ):
            for _ in range(glue.NUM_WARMUP + 1):
                glue.run(
                    hybrid, SimpleNamespace(forward_mode=ForwardMode.DECODE), "decode"
                )
            self.assertTrue(glue.is_captured("decode"))
            prefill.init_forward_metadata_out_graph.assert_not_called()
            glue.run(hybrid, SimpleNamespace(forward_mode=ForwardMode.EXTEND), "extend")
            prefill.init_forward_metadata_out_graph.assert_called_once()
            self.assertNotIn("extend", glue._states)
            self.assertFalse(glue.disabled)
            glue.run(hybrid, SimpleNamespace(forward_mode=ForwardMode.DECODE), "decode")
            self.assertEqual(graph.return_value.replay.call_count, 2)

    def test_graph_decode_metadata_views_the_max_bs_buffers(self):
        """Each captured batch size must not allocate its own DCP page table."""
        backend = self._backend()
        buffers = backend.decode_cuda_graph_metadata
        fills = []
        backend._fill_mla_dcp_decode_page_table = lambda page_table, _indices, lens: (
            fills.append((page_table, lens))
        )
        with get_parallel().override(
            dcp_enabled=True, attn_dcp_size=2, attn_dcp_rank=1
        ):
            for seq_lens, local_lens in (
                ([0, 1, 3, 4], [0, 0, 1, 2]),
                ([5, 2], [2, 1]),
                ([6, 0, 1, 2], [3, 0, 0, 1]),
            ):
                bs = len(seq_lens)
                captured = buffers.get(bs)
                backend.init_forward_metadata_out_graph(
                    self._decode_batch(seq_lens), in_capture=captured is None
                )
                metadata = backend.forward_metadata
                if captured is not None:
                    self.assertIs(metadata, captured)
                self.assertEqual(
                    metadata.page_table.data_ptr(), buffers["page_table"].data_ptr()
                )
                self.assertEqual(tuple(metadata.page_table.shape), (bs, 8))
                self.assertEqual(metadata.max_seq_len_k, 8)
                self.assertEqual(metadata.cache_seqlens_int32.tolist(), local_lens)
                self.assertEqual(
                    metadata.cu_seqlens_k.tolist(),
                    [0] + torch.tensor(local_lens).cumsum(0).tolist(),
                )
                self.assertEqual(metadata.cu_seqlens_q.tolist(), list(range(bs + 1)))
                self.assertEqual(
                    fills[-1][0].data_ptr(), metadata.page_table.data_ptr()
                )
                self.assertEqual(fills[-1][0].stride(0), metadata.page_table.stride(0))
                self.assertEqual(
                    fills[-1][0].shape[1], max(1, (max(seq_lens) + 1) // 2)
                )

    def test_graph_dcp_fill_grid_uses_host_bound_and_preserves_capture(self):
        backend = self._backend()
        backend.max_kv_len = 1048576
        # No actual kernel stores: a broadcast view models the large allocation.
        backend.decode_cuda_graph_metadata["page_table"] = torch.empty(
            1, dtype=torch.int32
        ).expand(4, 1048576)
        backend.req_to_token = torch.empty(1, dtype=torch.int32).expand(4, 1048576)
        backend.runner_ids = SimpleNamespace(is_translating=False)
        launches = []

        class Kernel:
            def __getitem__(self, grid):
                def launch(*args, **kwargs):
                    launches.append((grid, args[3], args[6]))

                return launch

        with (
            get_parallel().override(dcp_enabled=True, attn_dcp_size=2, attn_dcp_rank=1),
            patch.object(
                flashattention_module, "create_mla_kv_page_table_for_dcp", Kernel()
            ),
        ):
            batch = self._decode_batch([128] * 4)
            backend._init_mla_dcp_metadata(batch, in_graph=True)
            captured = backend.forward_metadata
            self.assertEqual(launches[-1][0], (4, 1))
            self.assertEqual(captured.page_table.shape, (4, 524288))
            for length, blocks in ((1024, 4), (16, 1)):
                batch = self._decode_batch([length] * 4)
                backend._init_mla_dcp_metadata(batch, in_graph=True)
                self.assertIs(backend.forward_metadata, captured)
                self.assertEqual(launches[-1][0], (4, blocks))
                self.assertEqual(
                    launches[-1][1].data_ptr(), captured.page_table.data_ptr()
                )
                self.assertEqual(launches[-1][2], captured.page_table.stride(0))
            batch.seq_lens_cpu = None
            backend._init_mla_dcp_metadata(batch, in_graph=True)
            self.assertEqual(launches[-1][0], (4, 4096))

    def test_eager_dcp_reuses_active_page_table_without_clearing(self):
        backend = self._backend()
        backend.max_kv_len = 1048576
        fills = []

        def fill(table, indices, lens):
            fills.append(table.shape)
            for row, length in enumerate(lens.tolist()):
                pages = (length + backend.page_size - 1) // backend.page_size
                table[row, :pages] = torch.arange(pages) + 10 * (row + 1)

        backend._fill_mla_dcp_decode_page_table = fill
        for page_size in (1, 4):
            backend.page_size = page_size
            with get_parallel().override(
                dcp_enabled=True, attn_dcp_size=2, attn_dcp_rank=1
            ):
                backend._init_mla_dcp_metadata(self._decode_batch([17, 9]))
                first = backend.forward_metadata.page_table
                width = (9 + page_size - 1) // page_size
                self.assertEqual(first.shape, (2, width))
                first.fill_(-777)
                backend._init_mla_dcp_metadata(self._decode_batch([5, 0]))
                meta = backend.forward_metadata
                self.assertEqual(meta.page_table.data_ptr(), first.data_ptr())
                self.assertEqual(
                    meta.page_table.shape, (2, (3 + page_size - 1) // page_size)
                )
                self.assertEqual(meta.max_seq_len_k, 3)
                self.assertEqual(meta.cache_seqlens_int32.tolist(), [2, 0])
                self.assertTrue((meta.page_table[1] == -777).all())
                self.assertEqual(meta.page_table[0, 0].item(), 10)
                backend._init_mla_dcp_metadata(self._decode_batch([25, 19, 1]))
                self.assertEqual(
                    backend.forward_metadata.page_table.shape,
                    (3, (13 + page_size - 1) // page_size),
                )
                backend._init_mla_dcp_metadata(self._decode_batch([]))
                self.assertEqual(backend.forward_metadata.page_table.shape, (0, 1))
        self.assertLess(max(shape[1] for shape in fills), 20)

    def test_empty_local_rows_are_neutral_for_the_lse_merge(self):
        o = torch.ones(3, 2, 4)
        o[0] = o[2] = torch.nan
        softmax_lse = torch.arange(6, dtype=torch.float32).reshape(2, 3)

        masked_o, lse = flashattention_module._mask_empty_dcp_decode_rows(
            o, softmax_lse, torch.tensor([0, 5, 0], dtype=torch.int32)
        )

        self.assertTrue(torch.equal(masked_o[[0, 2]], torch.zeros(2, 2, 4)))
        self.assertTrue(torch.equal(masked_o[1], o[1]))
        self.assertTrue(torch.isneginf(lse[[0, 2]]).all())
        self.assertTrue(torch.equal(lse[1], softmax_lse[:, 1]))

    def test_use_mla_dcp_tolerates_minimal_stub_and_unpublished_context(self):
        reset_context()
        bare = FlashAttentionBackend.__new__(FlashAttentionBackend)
        self.assertFalse(bare._use_mla_dcp())

        bare.use_mla = True
        bare.fa_impl_ver = 3
        self.assertFalse(bare._use_mla_dcp())
        with get_parallel().override(dcp_enabled=True):
            self.assertTrue(bare._use_mla_dcp())


class TestSpecReadSeqLenDelta(CustomTestCase):
    """How far past seq_lens each spec mode's translated read table reaches;
    too short silently leaves the verify or draft tail stale."""

    def _backend(self, *, topk=1, num_steps=3, step_id=1, num_draft=4):
        b = FlashAttentionBackend.__new__(FlashAttentionBackend)
        b.topk = topk
        b.speculative_num_steps = num_steps
        b.speculative_step_id = step_id
        b.speculative_num_draft_tokens = num_draft
        return b

    def test_mode_to_delta_map(self):
        b = self._backend()
        spec = object()
        # Verify reads [prefix + drafts]; draft decode step i reads
        # [prefix + i + 1] (both write the drafts into the pool first).
        self.assertEqual(b._spec_read_seq_len_delta(ForwardMode.TARGET_VERIFY, spec), 4)
        self.assertEqual(b._spec_read_seq_len_delta(ForwardMode.DECODE, spec), 2)
        # Prefix-only shapes stay un-widened.
        self.assertEqual(
            b._spec_read_seq_len_delta(ForwardMode.DRAFT_EXTEND_V2, spec), 0
        )
        self.assertEqual(b._spec_read_seq_len_delta(ForwardMode.DECODE, None), 0)
        self.assertEqual(b._spec_read_seq_len_delta(ForwardMode.EXTEND, spec), 0)
        # Draft-extend's idle batch carries no live draft chain.
        idle = self._backend(num_steps=0)
        self.assertEqual(idle._spec_read_seq_len_delta(ForwardMode.IDLE, spec), 0)
        # topk>1 reads the drafts via the expand metadata - prefix only.
        tree = self._backend(topk=2)
        self.assertEqual(
            tree._spec_read_seq_len_delta(ForwardMode.TARGET_VERIFY, spec), 0
        )
        self.assertEqual(tree._spec_read_seq_len_delta(ForwardMode.DECODE, spec), 0)


class TestDraftExtendInGraph(CustomTestCase):
    """A translating fa3 must not record the in-graph draft-extend gather: it
    reads raw (virtual) req_to_token ids over the tables rebuilt out of graph."""

    def _run(self, *, translating):
        b = FlashAttentionBackend.__new__(FlashAttentionBackend)
        b.runner_ids = SimpleNamespace(is_translating=translating)
        b.draft_extend_metadata = {}  # any metadata access raises KeyError
        fb = SimpleNamespace(forward_mode=ForwardMode.DRAFT_EXTEND_V2, batch_size=2)
        b.init_forward_metadata_in_graph(fb)

    def test_only_a_static_backend_builds_in_graph(self):
        self._run(translating=True)
        with self.assertRaises(KeyError):
            self._run(translating=False)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA graph replay requires CUDA")
class TestUnifiedVerifyGraphMetadata(CustomTestCase):
    def test_replay_uses_live_mapping_and_request_rows(self):
        """Captured tables must follow compaction, page reuse and shorter rows.

        A raw req_to_token gather silently uses virtual pages; an eager-only
        builder leaves stale physical pages after replay. Both violate the
        expected physical addresses checked after each mapping change.
        """
        for page_size in (1, 128):
            for use_swa in (False, True):
                with self.subTest(page_size=page_size, use_swa=use_swa):
                    self._check_replay(page_size, use_swa)

    def _check_replay(self, ps, use_swa):
        device = "cuda"
        bs, pages, delta = 3, 6, 3
        b = FlashAttentionBackend.__new__(FlashAttentionBackend)
        b.fa_impl_ver = 4
        b.use_mla = False
        b.topk = 1
        b.page_size = ps
        b.max_num_pages = pages
        b.speculative_num_draft_tokens = delta
        b.use_sliding_window_kv_pool = use_swa
        # Request zero is the padded sink. Live virtual pages differ from
        # physical pages, including an unbound SWA page (-1).
        b.req_to_token = torch.zeros((4, pages * ps), dtype=torch.int64, device=device)
        for row in range(1, 4):
            b.req_to_token[row] = torch.arange(
                row * pages * ps, (row + 1) * pages * ps, device=device
            )
        full = torch.arange(24, device=device, dtype=torch.int32).flip(0).contiguous()
        full[0] = 0
        swa = torch.arange(24, device=device, dtype=torch.int32)
        swa[7] = -1
        runner_ids = RunnerIds.__new__(RunnerIds)
        runner_ids._role_sub_pools = {}
        runner_ids._spaces = {
            IdSpaceKind.FULL: IdSpace(key="full", read_v2p=full),
        }
        if use_swa:
            runner_ids._spaces[IdSpaceKind.SLIDING_WINDOW] = IdSpace(
                key="swa", read_v2p=swa
            )
        b.runner_ids = runner_ids
        b.target_verify_metadata = {
            "cache_seqlens": torch.zeros(bs, dtype=torch.int32, device=device),
            "cu_seqlens_k": torch.zeros(bs + 1, dtype=torch.int32, device=device),
            "cu_seqlens_q": torch.arange(
                0, (bs + 1) * delta, delta, dtype=torch.int32, device=device
            ),
            "page_table": torch.full(
                (bs, pages), -99, dtype=torch.int32, device=device
            ),
        }
        if use_swa:
            b.target_verify_metadata["swa_page_table"] = torch.full(
                (bs, pages), -99, dtype=torch.int32, device=device
            )
            b.cuda_graph_swa_out_cache_loc = torch.zeros(
                bs * delta, dtype=torch.int64, device=device
            )
        fb = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            ragged_verify_layout=None,
            batch_size=bs,
            req_pool_indices=torch.tensor([2, 1, 0], device=device),
            seq_lens=torch.tensor([ps + 1, 2 * ps - 1, 1], device=device),
            encoder_lens=None,
            spec_info=SimpleNamespace(),
            positions=torch.arange(bs * delta, device=device),
            out_cache_loc=None,
        )
        b.init_forward_metadata_out_graph(fb, in_capture=True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            b.init_forward_metadata_in_graph(fb)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            b.init_forward_metadata_in_graph(fb)
        metadata = b.target_verify_metadata[bs]
        pointer = metadata.page_table.data_ptr()
        for iteration in range(3):
            if iteration == 1:
                # Compaction and request reorder, plus a shorter live prefix.
                full[6:24] = torch.arange(1, 19, device=device, dtype=torch.int32)
                swa[7] = 21
                swa[13] = -1
                fb.req_pool_indices.copy_(torch.tensor([1, 3, 0], device=device))
                fb.seq_lens.copy_(torch.tensor([0, 3 * ps, 1], device=device))
            elif iteration == 2:
                # Recycle a request row, grow its extent and reuse its pages.
                b.req_to_token[1].copy_(b.req_to_token[2])
                full[12:18] = 4
                fb.seq_lens.copy_(torch.tensor([2 * ps, 0, 1], device=device))
            b.init_forward_metadata_out_graph(fb)
            graph.replay()
            torch.cuda.synchronize()
            self.assertEqual(metadata.page_table.data_ptr(), pointer)
            lengths = fb.seq_lens.cpu() + delta
            torch.testing.assert_close(
                metadata.cache_seqlens_int32.cpu(), lengths.int()
            )
            torch.testing.assert_close(
                metadata.cu_seqlens_k.cpu(),
                torch.cat((torch.zeros(1, dtype=torch.int32), lengths.cumsum(0).int())),
            )
            rows = fb.req_pool_indices.cpu().tolist()
            for table, mapping in (
                (metadata.page_table, full),
                (metadata.swa_page_table, swa),
            ):
                if table is None:
                    continue
                expected = torch.zeros((bs, pages), dtype=torch.int32)
                tokens = b.req_to_token.cpu()
                physical = mapping.cpu()
                for lane, row in enumerate(rows):
                    for page in range(min(pages, (int(lengths[lane]) + ps - 1) // ps)):
                        virtual = int(tokens[row, page * ps]) // ps
                        expected[lane, page] = max(0, int(physical[virtual]))
                torch.testing.assert_close(table.cpu(), expected)


def _ring_fa_backend(page_size=4):
    from sglang.srt.speculative.dflash_draft_ring import (
        DFlashDraftKVRing,
        draft_kv_ring_paged_rows_per_req,
    )

    b = FlashAttentionBackend.__new__(FlashAttentionBackend)
    b.page_size = page_size
    b.max_num_pages = 128 // page_size
    b.device = "cpu"
    b.topk = 1
    b.speculative_num_draft_tokens = 4
    b.use_mla = False
    b.is_prefill_aware_swa = False
    b.has_swa = True
    b.use_sliding_window_kv_pool = False
    b.req_to_token_pool = SimpleNamespace(
        row_width=128, req_to_token=torch.zeros((4, 128), dtype=torch.int32)
    )
    b.max_kv_len = 128
    b.req_to_token = b.req_to_token_pool.req_to_token
    b.runner_ids = RunnerIds(
        req_to_token=b.req_to_token,
        token_to_kv_pool_allocator=SimpleNamespace(hands_out_virtual_ids=False),
        token_to_kv_pool=SimpleNamespace(id_spaces=_plain_id_spaces),
        page_size=page_size,
        device="cpu",
    )
    b._compute_scheduler_metadata = lambda *_: None
    b._maybe_init_local_attn_metadata = lambda *_: None
    ring = DFlashDraftKVRing(
        rows_per_req=draft_kv_ring_paged_rows_per_req(
            window_left=15, block_size=4, page_size=page_size
        ),
        dcp_size=1,
        req_to_token_rows=4,
        device="cpu",
        window_left=15,
        dcp_rank=0,
        pool=SimpleNamespace(maybe_get_custom_mem_pool=lambda: None),
        page_size=page_size,
    )
    ring.min_pos.copy_(torch.tensor([0, 10, 0, 3], dtype=torch.int32))
    b.set_draft_kv_ring(ring)
    return b, ring


class TestDraftKVRingReads(CustomTestCase):
    def _assert_ring_table(self, table, ring, reqs):
        cols = torch.arange(table.shape[1]) % ring.pages_per_req
        for row, req in enumerate(reqs):
            expected = (1 + req * ring.pages_per_req + cols).to(torch.int32)
            self.assertTrue(torch.equal(table[row], expected))

    def test_eager_verify_reads_the_ring(self):
        b, ring = _ring_fa_backend()
        reqs, seq_lens = [1, 3], [30, 50]
        fb = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            ragged_verify_layout=None,
            seq_lens=torch.tensor(seq_lens, dtype=torch.int64),
            batch_size=2,
            seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
            spec_info=SimpleNamespace(),
            req_pool_indices=torch.tensor(reqs, dtype=torch.int64),
            encoder_lens=None,
        )
        b.init_forward_metadata(fb)
        m = b.forward_metadata
        self.assertEqual(m.cache_seqlens_int32.tolist(), [30 - 10 + 4, 50 - 3 + 4])
        self.assertEqual(m.cu_seqlens_k.tolist(), [0, 24, 75])
        self.assertEqual(m.page_table.dtype, torch.int32)
        self.assertGreaterEqual(m.page_table.shape[1] * b.page_size, 51)
        self._assert_ring_table(m.page_table, ring, reqs)

    def test_graph_verify_reads_the_ring(self):
        b, ring = _ring_fa_backend()
        calls = []

        def recorded(cache_seqlens, cu_seqlens_k, page_table, *args, **kwargs):
            seq_lens, delta = args[3], args[4]
            calls.append(kwargs["skip_page_table"])
            n = seq_lens.numel()
            cache_seqlens[:n].copy_(seq_lens + delta)
            cu_seqlens_k[1 : n + 1].copy_(torch.cumsum(cache_seqlens[:n], 0))

        metadata = flashattention_module.FlashAttentionMetadata()
        metadata.cache_seqlens_int32 = torch.zeros(2, dtype=torch.int32)
        metadata.cu_seqlens_k = torch.zeros(3, dtype=torch.int32)
        metadata.page_table = torch.full((2, b.max_num_pages), -1, dtype=torch.int32)
        metadata.swa_page_table = None
        b.target_verify_metadata = {2: metadata}
        reqs = torch.tensor([3, 1], dtype=torch.int64)
        with patch.object(
            flashattention_module, "normal_decode_set_metadata", recorded
        ):
            b._apply_cuda_graph_metadata(
                plan=None,
                bs=2,
                req_pool_indices=reqs,
                seq_lens=torch.tensor([90, 11], dtype=torch.int64),
                encoder_lens=None,
                forward_mode=ForwardMode.TARGET_VERIFY,
                spec_info=SimpleNamespace(),
                seq_lens_cpu=None,
            )
        self.assertEqual(calls, [True])
        self.assertEqual(metadata.cache_seqlens_int32.tolist(), [87 + 4, 1 + 4])
        self._assert_ring_table(metadata.page_table, ring, [3, 1])

    def test_other_modes_stay_inside_the_ring(self):
        b, ring = _ring_fa_backend()
        fb = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            ragged_verify_layout=None,
            seq_lens=torch.tensor([100, 7], dtype=torch.int64),
            batch_size=2,
            seq_lens_cpu=torch.tensor([100, 7], dtype=torch.int64),
            spec_info=None,
            req_pool_indices=torch.tensor([2, 0], dtype=torch.int64),
            encoder_lens=None,
        )
        b.init_forward_metadata(fb)
        table = b.forward_metadata.page_table
        self.assertEqual(b.forward_metadata.cache_seqlens_int32.tolist(), [100, 7])
        self.assertTrue(int(table.min()) >= 1)
        self.assertTrue(int(table.max()) < 1 + 4 * ring.pages_per_req)

    def test_only_a_plain_paged_pool_takes_a_ring(self):
        for attr, value in (
            ("use_sliding_window_kv_pool", True),
            ("topk", 2),
            ("use_mla", True),
        ):
            with self.subTest(attr):
                b, ring = _ring_fa_backend()
                setattr(b, attr, value)
                with self.assertRaises(ValueError):
                    b.set_draft_kv_ring(ring)


if __name__ == "__main__":
    unittest.main()
