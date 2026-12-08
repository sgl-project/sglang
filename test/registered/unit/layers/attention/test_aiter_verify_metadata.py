"""AITER backend on CPU: DCP verify shard, deterministic MLA decode startup check,
and unified-memory opt-in."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.environ import envs
from sglang.srt.layers.attention import aiter_backend
from sglang.srt.layers.dcp import layout as dcp_layout
from sglang.srt.layers.dcp import planner as dcp_planner
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_BATCH_SIZE = 2


class _NoopKernel:
    def __getitem__(self, _grid):
        return lambda *_args, **_kwargs: None


_DCP_SIZE = 8
_DRAFT_TOKENS = 8
_DCP_MAX_CONTEXT_LEN = 128
# The second request fills the context, so its asm shard meets the static graph bound.
_DCP_SEQ_LENS = torch.tensor([32, _DCP_MAX_CONTEXT_LEN], dtype=torch.int32)


def _rank0_shard_lens(kv_lens):
    # Tokens are dealt round-robin from rank 0, so rank 0 holds ceil(len / DCP).
    return ((kv_lens + _DCP_SIZE - 1) // _DCP_SIZE).tolist()


def _dcp_verify_backend(asm_cprr):
    """An MLA backend at DCP8 rank 0, with the cuda graph buffers it allocates."""
    backend = aiter_backend.AiterAttnBackend.__new__(aiter_backend.AiterAttnBackend)
    backend.device = torch.device("cpu")
    backend.use_mla = True
    backend.use_mla_dcp_asm = False
    backend._use_unified_verify = False
    backend.use_sliding_window_kv_pool = False
    backend.use_muse_attention_paths = False
    backend.muse_reuse_verify_lengths = False
    backend.decode_uses_page_table = False
    backend.skip_prefill = True
    backend.page_size = 1
    backend.dcp_world_size = _DCP_SIZE
    backend.num_draft_tokens = _DRAFT_TOKENS
    backend.cprr_kernel_heads = 96 if asm_cprr else 0
    backend.max_kv_len = _DCP_MAX_CONTEXT_LEN
    backend.max_num_pages = _DCP_MAX_CONTEXT_LEN
    backend.max_split_per_batch = 32
    backend.cprr_fast_mode = True
    backend.cprr_intra_batch_mode = False
    backend.qo_indptr = torch.zeros(_BATCH_SIZE + 1, dtype=torch.int32)
    backend.kv_indptr = torch.zeros(_BATCH_SIZE + 1, dtype=torch.int32)
    backend.req_to_token = torch.zeros(
        (_BATCH_SIZE, _DCP_MAX_CONTEXT_LEN + _DRAFT_TOKENS), dtype=torch.int32
    )
    backend.runner_ids = SimpleNamespace(
        full_v2p_table=None, needs_read_translate=False
    )
    backend._asm_cprr_supports_verify_shape = lambda _q_len: asm_cprr
    # The persistent-kernel work plan is aiter's; these tests check the KV shard.
    backend.make_mla_decode_meta_data_buffer = lambda *_a, **_k: (torch.zeros(1),) * 6
    backend.make_mla_meta_data = lambda *_args, **_kwargs: None
    backend.init_cuda_graph_state(
        max_bs=_BATCH_SIZE, max_num_tokens=_BATCH_SIZE * _DRAFT_TOKENS
    )
    return backend


class TestAiterDcpVerifyGraphReplay(CustomTestCase):
    """Graph replay must plan each rank's DCP verify shard from the lengths eager
    plans: the asm cp verify reads the draft tokens from the cache, so its shard
    spans them, and that shard must still fit the static graph buffers."""

    def setUp(self):
        parallel = SimpleNamespace(
            dcp_enabled=True, dcp_size=_DCP_SIZE, dcp_rank=0, attn_dcp_rank=0
        )
        for module, target, replacement in (
            (aiter_backend, "create_flashinfer_kv_indices_triton", _NoopKernel()),
            (aiter_backend, "create_mla_kv_page_table_for_dcp", _NoopKernel()),
            (aiter_backend, "compact_dcp_verify_token_table_to_ragged", _NoopKernel()),
            (dcp_planner, "update_kv_lens_and_indices", _NoopKernel()),
            # The asm cp route runs only with the persistent MLA kernels.
            (aiter_backend, "_use_mla_ps_kernel", True),
            (aiter_backend, "get_parallel", lambda: parallel),
            (dcp_planner, "get_parallel", lambda: parallel),
            (dcp_layout, "get_parallel", lambda: parallel),
        ):
            patcher = patch.object(module, target, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _replay_shard_lens(self, asm_cprr):
        backend = _dcp_verify_backend(asm_cprr)
        seq_lens = _DCP_SEQ_LENS.clone()
        backend._apply_cuda_graph_metadata(
            bs=_BATCH_SIZE,
            req_pool_indices=torch.arange(_BATCH_SIZE, dtype=torch.int32),
            seq_lens=seq_lens,
            seq_lens_sum=int(_DCP_SEQ_LENS.sum()),
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_info=None,
            seq_lens_cpu=None,
            verify_tokens_per_req=_DRAFT_TOKENS,
        )
        # The planner localizes its KV lengths in place; the batch's must survive.
        self.assertEqual(seq_lens.tolist(), _DCP_SEQ_LENS.tolist())

        metadata = backend.forward_metadata
        shard_lens = metadata.local_kv_lens.view(_BATCH_SIZE, _DRAFT_TOKENS)[:, 0]
        self.assertLessEqual(
            int(shard_lens.max()), metadata.verify_token_table.shape[1]
        )
        if asm_cprr:
            self.assertLessEqual(
                int(metadata.cprr_kv_indptr[-1]), metadata.cprr_kv_indices.numel()
            )
        return shard_lens.tolist()

    def test_asm_cp_verify_shard_spans_the_draft_tokens(self):
        self.assertEqual(
            self._replay_shard_lens(asm_cprr=True),
            _rank0_shard_lens(_DCP_SEQ_LENS + _DRAFT_TOKENS),
        )

    def test_gluon_verify_shard_stays_the_prefix(self):
        # Gluon attends the draft tokens from k_window, on one rank only.
        self.assertEqual(
            self._replay_shard_lens(asm_cprr=False), _rank0_shard_lens(_DCP_SEQ_LENS)
        )


class TestDeterministicMlaDecodeCheck(CustomTestCase):
    """Deterministic inference runs aiter MLA decode with a fixed split count only
    where it was measured batch-invariant: 16 heads per GPU after padding, bf16
    activations and a bf16 KV cache."""

    @staticmethod
    def _check(heads=16, input_dtype=torch.bfloat16, kv_dtype=torch.bfloat16):
        aiter_backend._check_deterministic_mla_decode(
            num_head=heads,
            kernel_num_head_padded=heads,
            input_dtype=input_dtype,
            kv_cache_dtype=kv_dtype,
        )

    def test_sixteen_heads_bf16_pass(self):
        self._check()

    def test_other_head_counts_are_refused(self):
        for heads in (32, 64, 128):
            with self.subTest(heads=heads):
                with self.assertRaisesRegex(ValueError, "only with 16 attention heads"):
                    self._check(heads=heads)

    def test_non_bf16_dtypes_are_refused(self):
        # --dtype float16 with --kv-cache-dtype auto or bf16, and an fp8 KV cache.
        for input_dtype, kv_dtype in (
            (torch.float16, torch.float16),
            (torch.float16, torch.bfloat16),
            (torch.bfloat16, torch.float16),
            (torch.bfloat16, torch.float8_e4m3fn),
            (torch.bfloat16, torch.float8_e4m3fnuz),
        ):
            with self.subTest(input_dtype=input_dtype, kv_dtype=kv_dtype):
                with self.assertRaisesRegex(ValueError, "bf16 activations"):
                    self._check(input_dtype=input_dtype, kv_dtype=kv_dtype)


def _init_mha_backend(kv_cache_layout, *, physical_write_loc=False, runner_ids=None):
    pool = SimpleNamespace(
        start_layer=0,
        layer_num=1,
        requires_physical_write_loc=physical_write_loc,
        kv_cache_layout=kv_cache_layout,
        get_v_head_dim=lambda: 128,
    )
    pool.layer_router = PlainPoolRouter(pool, "full")
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(),
        dtype=torch.bfloat16,
        is_multimodal=False,
        num_attention_heads=32,
        head_dim=128,
        get_num_kv_heads=lambda _tp_size: 8,
        attention_arch=AttentionArch.MHA,
        context_len=4096,
    )
    model_runner = SimpleNamespace(
        model_config=model_config,
        device=torch.device("cpu"),
        kv_cache_dtype=torch.bfloat16,
        req_to_token_pool=SimpleNamespace(
            row_width=4096, req_to_token=None, size=_BATCH_SIZE
        ),
        runner_ids=runner_ids,
        token_to_kv_pool=pool,
        is_draft_worker=False,
        token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: pool),
    )
    with (
        get_context().override_server_args(page_size=1),
        get_parallel().override(attn_tp_size=1, attn_dcp_size=1),
    ):
        return aiter_backend.AiterAttnBackend(model_runner, skip_prefill=True)


class TestAiterUnifiedMemory(CustomTestCase):
    def test_static_pool_is_unaffected_by_arena_opt_in(self):
        for enabled in (False, True):
            with (
                self.subTest(enabled=enabled),
                envs.SGLANG_ENABLE_AITER_UNIFIED_MEMORY.override(enabled),
                envs.SGLANG_USE_AITER_UNIFIED_ATTN.override(False),
            ):
                backend = _init_mha_backend("nhd")
                self.assertFalse(backend.use_unified_memory)
                self.assertFalse(backend.use_triton_unified_attention)

    def test_arena_constructor_requires_explicit_opt_in(self):
        with (
            envs.SGLANG_ENABLE_AITER_UNIFIED_MEMORY.override(False),
            self.assertRaisesRegex(
                RuntimeError, "SGLANG_ENABLE_AITER_UNIFIED_MEMORY=1"
            ),
        ):
            _init_mha_backend("nhd", physical_write_loc=True)

    def test_fused_draft_is_rejected_even_with_arena_opt_in(self):
        runner_ids = SimpleNamespace(is_fused_draft=True, reads_are_translated=True)
        with (
            envs.SGLANG_ENABLE_AITER_UNIFIED_MEMORY.override("1"),
            self.assertRaisesRegex(ValueError, "fused-draft caches are not supported"),
        ):
            _init_mha_backend("nhd", physical_write_loc=True, runner_ids=runner_ids)

    def test_arena_metadata_stays_eager_under_glue_graph(self):
        from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
        from sglang.srt.model_executor.runner.metadata_glue_graph import (
            MetadataGlueGraph,
        )

        static_backend = aiter_backend.AiterAttnBackend.__new__(
            aiter_backend.AiterAttnBackend
        )
        static_backend.use_unified_memory = False
        self.assertFalse(static_backend.requires_eager_metadata)

        arena_backend = aiter_backend.AiterAttnBackend.__new__(
            aiter_backend.AiterAttnBackend
        )
        arena_backend.use_unified_memory = True
        self.assertTrue(arena_backend.requires_eager_metadata)

        def _make_hybrid(child):
            hybrid = HybridAttnBackend.__new__(HybridAttnBackend)
            hybrid.prefill_backend = static_backend
            hybrid.decode_backend = child
            hybrid.spec_attn_is_decode = True
            return hybrid

        for label, wrapper_factory in (
            ("direct", lambda child: child),
            ("hybrid_attn", _make_hybrid),
            (
                "hybrid_linear",
                lambda child: SimpleNamespace(
                    attn_backend_list=[child, static_backend],
                    requires_eager_metadata=False,
                    init_forward_metadata_out_graph=child.init_forward_metadata_out_graph,
                ),
            ),
        ):
            with self.subTest(wrapper=label):
                observed = []
                child = aiter_backend.AiterAttnBackend.__new__(
                    aiter_backend.AiterAttnBackend
                )
                child.use_unified_memory = True
                child.init_forward_metadata_out_graph = (
                    lambda fb, in_capture=False: observed.append(fb.seq_len)
                )
                glue = MetadataGlueGraph("cpu")
                for seq_len in (16, 16, 16, 17):
                    glue.run(
                        wrapper_factory(child),
                        SimpleNamespace(
                            forward_mode=ForwardMode.DECODE, seq_len=seq_len
                        ),
                        (1,),
                    )
                self.assertEqual(observed, [16, 16, 16, 17])
                self.assertTrue(glue.disabled)
                self.assertFalse(glue.is_captured((1,)))


if __name__ == "__main__":
    unittest.main()
