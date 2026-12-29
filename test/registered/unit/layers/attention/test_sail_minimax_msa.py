# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MiniMax-M3's direct-NHD SAIL MSA path."""

import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.attention.msa import (
    _aligned_max_k_tiles,
    _extend_reuse_key,
    _msa_ppu_config_reason,
    _paged_nhd_view,
    _prefill_chunk_token_cap,
    _prefill_chunks,
    _select_topk,
    configure_msa,
    msa_ppu_forward_decode,
)
from sglang.srt.hardware_backend.sail.attention.msa_jit import _LockedJITEntry
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kernels.sail_msa import make_sail_msa_backend
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

PAGE = 128
HEAD_DIM = 128


class TestSailMsaJIT(CustomTestCase):
    def test_reuses_compilation_across_keyword_order(self):
        with tempfile.TemporaryFile() as lock:
            entry = _LockedJITEntry(lambda **kwargs: object(), lock.fileno())
            compiled = entry(first=1, second=2)
            self.assertIs(entry(second=2, first=1), compiled)
            self.assertIsNot(entry(first=2, second=1), compiled)


class _MsaGateFixture(CustomTestCase):
    _SPARSE_CFG = {
        "sparse_num_index_heads": 4,
        "sparse_block_size": PAGE,
        "sparse_topk_blocks": 16,
        "sparse_index_dim": HEAD_DIM,
        "sparse_attention_freq": [0, 1],
        "sparse_disable_index_value": [0, 1],
    }

    def _evaluate(
        self,
        *,
        page_size=PAGE,
        sm=89,
        msa_enabled=True,
        api_available=True,
        indexer_fp8=True,
        attend=True,
        speculative=None,
        eagle_topk=None,
        tbo=False,
        main_dtype=torch.bfloat16,
        context_len=4096,
        tp_size=1,
        dcp_size=1,
        sparse_overrides=None,
        fp8_attn_gemm=False,
        verify_pool=False,
    ):
        from sglang.srt.configs.model_config import AttentionArch
        from sglang.srt.mem_cache.allocation_sizing import get_req_to_token_row_width
        from sglang.srt.mem_cache.memory_pool import get_minimax_sparse_index_dtype
        from sglang.srt.runtime_context import (
            get_context,
            get_parallel,
            get_spec,
        )

        sparse_cfg = {**self._SPARSE_CFG, **(sparse_overrides or {})}
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                get_text_config=lambda: model_config.hf_config,
                sparse_attention_config=sparse_cfg,
                architectures=["MiniMaxM3SparseForCausalLM"],
            ),
            head_dim=HEAD_DIM,
            linear_attn_registry_result=None,
            quantization=None,
            attention_arch=AttentionArch.MHA,
            context_len=context_len,
            num_attention_heads=8,
            get_num_kv_heads=lambda tp, dcp=1: max(1, 4 // (tp // dcp)),
        )
        runner = SimpleNamespace(
            model_config=model_config,
            dtype=torch.bfloat16,
            req_to_token_pool=SimpleNamespace(size=5),
        )
        mod = "sglang.srt.hardware_backend.sail.attention.msa"
        with (
            get_context().override_server_args(
                tp_size=tp_size,
                dcp_size=dcp_size,
                page_size=page_size,
                enable_two_batch_overlap=tbo,
            ),
            get_spec().override(
                speculative_algorithm=speculative,
                speculative_eagle_topk=eagle_topk,
                speculative_num_draft_tokens=4 if speculative else None,
            ),
            mock.patch("sglang.srt.utils.device.get_device_sm", return_value=sm),
            mock.patch(f"{mod}.ppu_msa_available", return_value=api_available),
            mock.patch(
                "sglang.srt.mem_cache.memory_pool.current_platform.is_sail",
                return_value=True,
            ),
            envs.SGLANG_SAIL_MINIMAX_M3_MSA.override(msa_enabled),
            envs.SGLANG_SAIL_MINIMAX_M3_MSA_INDEXER_FP8.override(indexer_fp8),
            envs.SGLANG_SAIL_MINIMAX_M3_MSA_INDEXER_SCORE_BF16.override(None),
            envs.SGLANG_SAIL_MINIMAX_M3_MSA_ATTEND.override(attend),
        ):
            if indexer_fp8 is None:
                envs.SGLANG_SAIL_MINIMAX_M3_MSA_INDEXER_FP8.clear()
                envs.SGLANG_SAIL_MINIMAX_M3_MSA_INDEXER_SCORE_BF16.clear()
            if msa_enabled is None:
                envs.SGLANG_SAIL_MINIMAX_M3_MSA.clear()
            index_dtype = get_minimax_sparse_index_dtype(
                fp8_attn_gemm=fp8_attn_gemm,
                kv_cache_dtype=main_dtype,
                model_dtype=torch.bfloat16,
                model_config=model_config,
                page_size=page_size,
            )
            backend = SimpleNamespace(
                kv_pool=SimpleNamespace(
                    main_pool=SimpleNamespace(
                        head_num=model_config.get_num_kv_heads(
                            get_parallel().attn_tp_size, get_parallel().attn_dcp_size
                        ),
                        head_dim=HEAD_DIM,
                        dtype=main_dtype,
                    ),
                    index_kv_pool=None,
                    index_k_pool=SimpleNamespace(dtype=index_dtype),
                ),
                _sparse_cfg=sparse_cfg,
                page_size=page_size,
                index_cache_enabled=False,
                _loc_mapping=None,
                max_kv_len=get_req_to_token_row_width(context_len),
            )
            if verify_pool:
                backend.kv_pool = self._build_pool(model_config, page_size, main_dtype)
                self.assertEqual(backend.kv_pool.index_k_pool.dtype, index_dtype)
            reason = configure_msa(backend, runner)
        return index_dtype, backend, reason

    def _build_pool(self, model_config, page_size, main_dtype):
        from functools import partial

        from sglang.srt.mem_cache.kv_cache_configurator import (
            DefaultPoolConfigurator,
            KVCacheConfigurator,
        )
        from sglang.srt.mem_cache.memory_pool import (
            MHATokenToKVPool,
            MiniMaxSparseKVPool,
        )
        from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
            SpecAuxHiddenStateConfig,
        )
        from sglang.srt.runtime_context import get_server_args
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        kvc = KVCacheConfigurator(
            device="cpu",
            gpu_id=0,
            attn_dp_size=1,
            pp_size=1,
            pp_group=None,
            model=None,
            model_config=model_config,
            server_args=get_server_args(),
            kv_cache_dtype=main_dtype,
            kv_cache_dtype_str="auto",
            model_dtype=torch.bfloat16,
            page_size=page_size,
            sliding_window_size=None,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            is_draft_worker=False,
            post_capture_kv_active=False,
            spec_aux_config=SpecAuxHiddenStateConfig(),
            is_hybrid_swa=False,
            is_hybrid_swa_compress=False,
            use_mla_backend=False,
            layer_info=SimpleNamespace(
                start_layer=0,
                end_layer=2,
                num_effective_layers=2,
                draft_owns_its_depth=False,
            ),
            forward_stream=None,
            req_to_token_pool=None,
            sampling_params_pool=None,
            token_to_kv_pool_allocator=None,
            memory_pool_config=None,
        )
        pool_mod = "sglang.srt.mem_cache.kv_cache_configurator.configurator"
        with (
            mock.patch(
                f"{pool_mod}.MiniMaxSparseKVPool",
                new=partial(
                    MiniMaxSparseKVPool,
                    main_pool_cls=partial(MHATokenToKVPool, enable_alt_stream=False),
                ),
            ),
            envs.SGLANG_USE_HND_KVCACHE.override(False),
        ):
            pool = kvc._build_minimax_sparse_kv_pool(max_total_num_tokens=PAGE)
        cell_bytes = DefaultPoolConfigurator(kvc)._cell_size
        self.assertEqual(
            sum(pool.get_kv_size_bytes()),
            (PAGE + pool.page_size) * cell_bytes,
        )
        return pool


class TestSailMsaGate(_MsaGateFixture):
    def test_arch_defaults_and_main_kv_dtype(self):
        for sm in (80, 89):
            with self.subTest(sm=sm):
                dtype, backend, reason = self._evaluate(
                    sm=sm,
                    indexer_fp8=None,
                    main_dtype=torch.float8_e4m3fn if sm >= 89 else torch.bfloat16,
                )
                self.assertIsNone(reason)
                self.assertTrue(backend._ppu_msa_attend)
                self.assertEqual(
                    dtype, torch.float8_e4m3fn if sm >= 89 else torch.bfloat16
                )
                self.assertEqual(backend._ppu_msa_use_fp8_kvcache, sm >= 89)
                self.assertEqual(backend._ppu_msa_indexer_fp8, sm >= 89)
                self.assertEqual(
                    backend._ppu_msa_score_dtype,
                    torch.bfloat16 if sm >= 89 else torch.float32,
                )

    def test_sm80_fp8_main_kv_requires_triton_attention(self):
        for fp8 in (None, True):
            dtype, _, reason = self._evaluate(
                sm=80, main_dtype=torch.float8_e4m3fn, indexer_fp8=fp8
            )
            self.assertEqual(dtype, torch.bfloat16)
            self.assertIn("FP8 main KV", reason or "")
        _, backend, reason = self._evaluate(
            sm=80, main_dtype=torch.float8_e4m3fn, indexer_fp8=None, attend=False
        )
        self.assertIsNone(reason)
        self.assertFalse(backend._ppu_msa_attend)

    def test_sail_msa_switch_is_independent_of_sm100(self):
        with envs.SGLANG_DISABLE_MSA.override(True):
            dtype, _, reason = self._evaluate(msa_enabled=None, indexer_fp8=None)
            self.assertIsNone(reason)
            self.assertEqual(dtype, torch.float8_e4m3fn)
        with envs.SGLANG_DISABLE_MSA.override(False):
            dtype, _, reason = self._evaluate(msa_enabled=False)
            self.assertIsNotNone(reason)
            self.assertEqual(dtype, torch.bfloat16)

    def test_padded_graph_capacity(self):
        for tbo, expected in ((False, 5), (True, 6)):
            _, backend, reason = self._evaluate(tbo=tbo)
            self.assertIsNone(reason)
            self.assertEqual(backend._ppu_msa_max_bs, expected)

    def test_tree_verify_rejected_before_index_allocation(self):
        for algo in ("EAGLE", "EAGLE3", "NGRAM", "STANDALONE", "UNO"):
            for fp8 in (False, True):
                with self.assertRaisesRegex(ValueError, "linear verification"):
                    self._evaluate(speculative=algo, eagle_topk=2, indexer_fp8=fp8)
            if algo == "NGRAM":
                with self.assertRaisesRegex(ValueError, "NGRAM"):
                    self._evaluate(speculative=algo, eagle_topk=1)
            else:
                self.assertIsNone(self._evaluate(speculative=algo, eagle_topk=1)[2])

    def test_attend_disabled_still_allows_fp8_indexer(self):
        dtype, backend, reason = self._evaluate(attend=False)
        self.assertIsNone(reason)
        self.assertFalse(backend._ppu_msa_attend)
        self.assertEqual(dtype, torch.float8_e4m3fn)


class TestSailMsaIndexerFp8Allocation(_MsaGateFixture):
    """Unsupported configurations keep the index cache readable by Triton."""

    def test_allocation_and_backend_share_gate(self):
        for options in (
            {"page_size": 1, "main_dtype": torch.float8_e4m3fn, "fp8_attn_gemm": True},
            {"sm": 79},
            {"api_available": False},
            # The allocator adds decode headroom beyond the last legal tile.
            {"context_len": (12288 - 128) * PAGE},
        ):
            with self.subTest(options=options):
                dtype, _, reason = self._evaluate(**options)
                self.assertIsNotNone(reason)
                self.assertEqual(dtype, torch.bfloat16)

    def test_sparse_config_constraints(self):
        from sglang.srt.runtime_context import get_context

        args = dict(
            page_size=PAGE,
            head_dim=HEAD_DIM,
            num_kv_heads=4,
            num_idx_heads=4,
            main_dtype=torch.bfloat16,
            model_dtype=torch.bfloat16,
            max_context_len=4096,
        )
        with (
            get_context().override_server_args(tp_size=1, page_size=PAGE),
            envs.SGLANG_SAIL_MINIMAX_M3_MSA.override(True),
            mock.patch("sglang.srt.utils.device.get_device_sm", return_value=89),
            mock.patch(
                "sglang.srt.hardware_backend.sail.attention.msa.ppu_msa_available",
                return_value=True,
            ),
        ):
            self.assertIsNone(
                _msa_ppu_config_reason(
                    dict(self._SPARSE_CFG, sparse_local_block=1025), **args
                )
            )
            for key, value in (
                ("head_dim", 64),
                ("num_kv_heads", 128),
                ("num_kv_heads", 2),
                ("main_dtype", torch.float8_e5m2),
                ("model_dtype", torch.float16),
                ("sparse_block_size", 64),
                ("sparse_topk_blocks", 8),
                ("sparse_index_dim", 64),
                ("sparse_score_type", "lse"),
                ("sparse_disable_index_value", [0, 0]),
            ):
                with self.subTest(key=key, value=value):
                    config, options = self._SPARSE_CFG.copy(), args.copy()
                    if key in options:
                        options[key] = value
                    else:
                        config[key] = value
                    self.assertIsNotNone(_msa_ppu_config_reason(config, **options))

    def test_original_dtype_arguments(self):
        from sglang.srt.mem_cache.memory_pool import get_minimax_sparse_index_dtype

        for sail, expected in ((False, torch.float8_e4m3fn), (True, torch.bfloat16)):
            with (
                self.subTest(sail=sail),
                mock.patch(
                    "sglang.srt.mem_cache.memory_pool.current_platform.is_sail",
                    return_value=sail,
                ),
            ):
                dtype = get_minimax_sparse_index_dtype(
                    fp8_attn_gemm=True,
                    kv_cache_dtype=torch.float8_e4m3fn,
                    model_dtype=torch.bfloat16,
                )
                self.assertEqual(dtype, expected)

    def test_indexer_disabled_keeps_bf16_and_backend_usable(self):
        dtype, _, reason = self._evaluate(indexer_fp8=False)
        self.assertEqual(dtype, torch.bfloat16)
        self.assertIsNone(reason)

    def test_reject_compact_ragged_verify(self):
        self.assertIsNone(self._evaluate(speculative="DSPARK")[2])
        with envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"):
            for algo in ("DSPARK", "DFLASH"):
                with (
                    self.subTest(algo=algo),
                    self.assertRaisesRegex(ValueError, "compact"),
                ):
                    self._evaluate(speculative=algo)

    def test_estimate_matches_constructed_pool(self):
        for options in (
            {},
            {"page_size": 1},
            {"indexer_fp8": False},
            {"main_dtype": torch.float8_e4m3fn},
        ):
            with self.subTest(options=options):
                self._evaluate(verify_pool=True, **options)

    def test_dcp_rejected_before_index_allocation(self):
        for idx_heads in (4, 8):
            with self.assertRaisesRegex(ValueError, "DCP"):
                self._evaluate(
                    tp_size=2,
                    dcp_size=2,
                    sparse_overrides={"sparse_num_index_heads": idx_heads},
                )


class TestSailMsaPagedNhdView(CustomTestCase):
    def test_view_mapping_is_zero_copy(self):
        cache = torch.arange(2 * PAGE * 4 * 8).view(2 * PAGE, 4, 8)
        view = _paged_nhd_view(cache)
        self.assertEqual(view.data_ptr(), cache.data_ptr())
        torch.testing.assert_close(view, cache.unflatten(0, (2, PAGE)))


class TestPrefillChunks(CustomTestCase):
    def test_warmup_covers_shorter_context_with_more_queries(self):
        with envs.SGLANG_SAIL_MINIMAX_M3_MSA_INDEXER_MEM_BUDGET_MB.override(256):
            ctx = 1048704
            warmup = _prefill_chunk_token_cap(4, ctx, 2, round_up=True)
            self.assertEqual(warmup, 2017)
            capacity = 4 * _aligned_max_k_tiles(ctx) * warmup
            for length in range(1, ctx + 1, 16384):
                tokens = _prefill_chunk_token_cap(4, length, 2)
                self.assertLessEqual(
                    4 * _aligned_max_k_tiles(length) * tokens, capacity
                )

    def test_split_preserves_causal_positions_and_page_table_origin(self):
        # The long request follows two packed requests and crosses a page.
        self.assertEqual(
            list(_prefill_chunks([1, 2, 9, 2], [3, 200, 135, 42], 4)),
            [
                (0, [1, 2], [3, 200]),
                (2, [4], [130]),
                (2, [4], [134]),
                (2, [1], [135]),
                (3, [2], [42]),
            ],
        )

    def test_extend_reuse_key(self):
        batch = SimpleNamespace(
            seq_lens=torch.tensor([300]), seq_lens_cpu=torch.tensor([300])
        )
        key = _extend_reuse_key(batch, [300], 300)
        self.assertEqual(_extend_reuse_key(batch, [300], 300), key)
        self.assertNotEqual(
            _extend_reuse_key(SimpleNamespace(**vars(batch)), [300], 300), key
        )
        self.assertNotEqual(_extend_reuse_key(batch, [200], 200), key)
        batch.seq_lens_cpu.fill_(400)
        self.assertNotEqual(_extend_reuse_key(batch, [300], 300), key)
        del batch.seq_lens_cpu
        self.assertEqual(
            _extend_reuse_key(batch, None, 300), _extend_reuse_key(batch, None, 300)
        )


class TestSailMiniMaxBackend(CustomTestCase):
    def test_only_triton_packs_valid_pages_before_padding(self):
        # Triton consumes the first count(nonnegative) entries of each row.
        pages = torch.tensor([8, 2, 0], dtype=torch.int32)
        ids = torch.tensor(
            [0, 9, 3, -1, 1, 7, 2, 6, 4, 5, 8, 10, 11, 12, 13, 14], dtype=torch.int32
        )
        selected = torch.stack((ids, ids.flip(0))).expand(3, -1, -1)
        scores = torch.empty(2, PAGE, 3)
        output = torch.empty_like(selected)
        backend = SimpleNamespace(init_blocks=0, local_blocks=0, topk_blocks=16)

        def select(*args, output, **kwargs):
            output.copy_(selected)

        vendor = SimpleNamespace(sparse_topk_select=select)
        with mock.patch.dict("sys.modules", msa_for_sail=vendor):
            backend._ppu_msa_attend = True
            _select_topk(backend, scores, pages, output)
            self.assertTrue(torch.equal(output, selected))
            backend._ppu_msa_attend = False
            _select_topk(backend, scores, pages, output)

        for heads, valid in zip(
            output.tolist(), ([0, 3, 1, 7, 2, 6, 4, 5], [0, 1], [])
        ):
            tail = [-1] * (16 - len(valid))
            self.assertEqual(heads, [valid + tail, valid[::-1] + tail])

    def test_factory_preserves_non_sail_backend(self):
        from sglang.srt.hardware_backend.sail.attention.minimax_sparse_backend import (
            SailMiniMaxSparseAttnBackend,
        )
        from sglang.srt.layers.attention.minimax_sparse import base
        from sglang.srt.layers.attention.minimax_sparse.bf16_backend import (
            MiniMaxBF16SparseAttnBackend,
        )

        runner = SimpleNamespace(model_config=SimpleNamespace(quantization=None))
        with (
            mock.patch.object(base, "is_npu", return_value=False),
            mock.patch.object(base, "is_hip", return_value=False),
            mock.patch.object(base, "is_sail", return_value=False) as sail,
        ):
            self.assertIs(
                base.resolve_minimax_sparse_backend_cls(runner),
                MiniMaxBF16SparseAttnBackend,
            )
            sail.return_value = True
            self.assertIs(
                base.resolve_minimax_sparse_backend_cls(runner),
                SailMiniMaxSparseAttnBackend,
            )

    def test_decode_and_verify_rebuild_once_per_capture(self):
        mod = "sglang.srt.hardware_backend.sail.attention.msa"
        batch = SimpleNamespace(seq_lens=torch.tensor([126]))
        cache = torch.empty(PAGE, 1, HEAD_DIM)
        for width in (1, 4):
            state = SimpleNamespace(need_build=True, qo_len=width)
            backend = SimpleNamespace(_ppu_msa_dec=state, _ppu_msa_ver=state)
            q = torch.empty(width, 4, HEAD_DIM)
            lengths = batch.seq_lens
            meta = None
            if width > 1:
                lengths = batch.seq_lens + width
                meta = (batch.seq_lens, lengths, torch.tensor([0, width]))
            with (
                self.subTest(width=width),
                mock.patch(f"{mod}._forward_build") as build,
                mock.patch(f"{mod}._decode_layer", return_value=q),
                mock.patch(
                    "torch.cuda.is_current_stream_capturing",
                    side_effect=[False, False, True, True],
                ),
            ):
                for calls in (1, 1, 2, 2):
                    msa_ppu_forward_decode(
                        backend, q, q, cache, cache, cache, batch, verify_meta=meta
                    )
                    self.assertFalse(state.need_build)
                    self.assertEqual(state.capture_built, calls == 2)
                    self.assertEqual(build.call_count, calls)
                    self.assertIs(build.call_args.kwargs["seq_lens"], lengths)

    def test_verify_refreshes_lengths_and_invalidates_plans(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode

        backend = make_sail_msa_backend()
        backend._ppu_msa_dec = SimpleNamespace(need_build=False)
        backend._ppu_msa_ver = SimpleNamespace(qo_len=4, need_build=False)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            seq_lens=torch.tensor([126, 255], dtype=torch.int64),
        )
        for step in range(2):
            backend.init_forward_metadata(batch)
            prefix, lengths, offsets = backend._verify_meta
            self.assertEqual(prefix.tolist(), [126 + step, 255 + step])
            self.assertEqual(lengths.tolist(), [130 + step, 259 + step])
            self.assertEqual(offsets.tolist(), [0, 4, 8])
            self.assertTrue(backend._ppu_msa_ver.need_build)
            self.assertTrue(backend._ppu_msa_dec.need_build)
            backend._ppu_msa_ver.need_build = False
            backend._ppu_msa_dec.need_build = False
            batch.seq_lens.add_(1)

    def test_fp8_never_falls_back_to_triton(self):
        from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
        from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
        from sglang.srt.layers.attention.minimax_sparse.hybrid_backend import (
            MiniMaxHybridAttnBackend,
        )
        from sglang.srt.layers.attention.tbo_backend import TboAttnBackend
        from sglang.srt.runtime_context import get_context

        fp8 = make_sail_msa_backend(fp8_index=True)
        bf16 = make_sail_msa_backend()
        self.assertEqual(fp8._ppu_msa_score_dtype, torch.bfloat16)
        with self.assertRaisesRegex(RuntimeError, "FP8 index-K"):
            fp8._can_run_msa(None, "fp8")
        self.assertFalse(bf16._can_run_msa(None, "fp8"))

        runner = SimpleNamespace(
            kv_cache_dtype=torch.bfloat16,
            token_to_kv_pool=None,
            req_to_token_pool=None,
            runner_ids=None,
        )
        with get_context().override_server_args(speculative_attention_mode="decode"):
            for prefill, decode in ((fp8, bf16), (bf16, fp8)):
                hybrid = MiniMaxHybridAttnBackend(AttentionBackend(), prefill, [1])
                backend = HybridAttnBackend(runner, hybrid, decode)
                wrapped = TboAttnBackend(backend, [])
                self.assertEqual(wrapped.requires_eager_prefill, prefill is fp8)

    def test_bf16_full_prefill_requires_eager(self):
        from sglang.srt.model_executor.cuda_graph_config import Backend
        from sglang.srt.runtime_context import get_context

        backend = make_sail_msa_backend()
        for mode in (Backend.FULL, Backend.BREAKABLE):
            config = SimpleNamespace(prefill=SimpleNamespace(backend=mode))
            with get_context().override_server_args(cuda_graph_config=config):
                self.assertEqual(backend.requires_eager_prefill, mode == Backend.FULL)

    def test_shared_reads_end_after_replay(self):
        from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
        from sglang.srt.model_executor.forward_mode import ForwardMode

        backend = make_sail_msa_backend()
        for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
            self.assertIs(backend.shared_read_ends(mode), SharedReadEnds.POST_REPLAY)
        self.assertIs(
            backend.shared_read_ends(ForwardMode.EXTEND), SharedReadEnds.UNKNOWN
        )

    def test_padded_prefill_keeps_only_real_output_rows(self):
        from sglang.srt.hardware_backend.sail.attention import msa
        from sglang.srt.model_executor.forward_mode import ForwardMode

        backend = make_sail_msa_backend()
        backend._msa_extend_meta = None
        backend._max_seqlen_q = 2
        backend.kv_pool = mock.MagicMock()
        backend.kv_pool.layer_router.read.return_value.kv.return_value = (None, None)
        layer = SimpleNamespace(
            layer_id=1,
            scaling=backend._ppu_msa_scale,
            q_scale_float=None,
            k_scale_float=None,
            v_scale_float=None,
            idx_q_scale_float=None,
            idx_k_scale_float=None,
            idx_v_scale_float=None,
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            seq_lens=torch.tensor([7]),
            extend_seq_lens=torch.tensor([2]),
            extend_seq_lens_cpu=[2],
            extend_prefix_lens=torch.tensor([5]),
            minimax_m3_precached_sparse_layers={1},
        )
        q = torch.ones(4, 2, HEAD_DIM)
        with (
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
            mock.patch.object(
                msa, "msa_ppu_forward_extend", return_value=(None, q[:2])
            ),
        ):
            idx_out, out = backend.forward_extend(
                q, None, None, layer, batch, idx_q=q, idx_k=None, idx_v=None
            )
        self.assertIsNone(idx_out)
        self.assertEqual(out.shape, (4, 2 * HEAD_DIM))
        torch.testing.assert_close(out[:2], q[:2].flatten(1))
        self.assertEqual(out[2:].count_nonzero(), 0)


if __name__ == "__main__":
    unittest.main()
