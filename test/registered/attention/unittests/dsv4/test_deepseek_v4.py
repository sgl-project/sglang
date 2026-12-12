"""DSV4 attention correctness — SWA + C4/C128 coverage.

Covers eager EXTEND/DECODE plus CUDA-graph-style capture/replay for the
SWA-only (compress_ratio=0) path of `DeepseekV4AttnBackend` through flash_mla
with the production packed FP8-nope/BF16-rope SWA cache, plus math-faithful
EAGER coverage for the C4 (compress_ratio=4) and C128 (compress_ratio=128)
paths. The C4/C128 cases bypass the production `Compressor`/`C4Indexer`
modules (writing the extra K cache directly via the pack+set path and
seeding `c4_sparse_page_indices` for the un-run indexer) but compare the
flash_mla `extra_k_cache` integration against an independent PyTorch SWA +
extra-K softmax reference. Compressor math correctness (i.e. verifying the
gate+norm+rotate compression itself) is a deferred follow-up.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.attention_unittest.attention_methods.dsv4_attention import (  # noqa: E402
    DSV4_INDEX_TOPK,
    DSV4_PAGE_SIZE,
    DSV4AttentionCase,
    MockDSV4ModelRunner,
    TinyDSV4ModelConfig,
    _make_forward_batch,
    make_dsv4_cases,
    run_dsv4_attention_case,
    run_dsv4_compress_attention_case,
    run_dsv4_draft_extend_attention_case,
    run_dsv4_target_verify_attention_case,
)
from sglang.test.kits.attention_unittest.runner_modes.cuda_graph_decode_runner import (  # noqa: E402
    run_dsv4_cuda_graph_decode_case,
)
from sglang.test.kits.attention_unittest.runner_modes.speculative_draft_runner import (  # noqa: E402
    run_dsv4_eagle_draft_cuda_graph_runner_case,
)
from sglang.test.kits.attention_unittest.runner_modes.speculative_target_verify_runner import (  # noqa: E402
    run_dsv4_eagle_verify_cuda_graph_case,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=34, stage="base-b", runner_config="4-gpu-b200")
register_cuda_ci(est_time=34, stage="base-b", runner_config="1-gpu-large")


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
class TestDSV4AttentionBackendCorrectness(CustomTestCase):
    CASES = make_dsv4_cases("dsv4")
    CUDA_GRAPH_DECODE_CASES = (
        DSV4AttentionCase(
            name="runner_cuda_graph_dsv4_decode_within_window",
            backend="dsv4",
            forward_mode=ForwardMode.DECODE,
            num_heads=64,
            page_size=DSV4_PAGE_SIZE,
            prefix_lens=(64,),
        ),
        DSV4AttentionCase(
            name="runner_cuda_graph_dsv4_decode_multi_request",
            backend="dsv4",
            forward_mode=ForwardMode.DECODE,
            num_heads=64,
            page_size=DSV4_PAGE_SIZE,
            prefix_lens=(32, 96),
        ),
        DSV4AttentionCase(
            name="runner_cuda_graph_dsv4_c4_decode",
            backend="dsv4",
            forward_mode=ForwardMode.DECODE,
            num_heads=64,
            page_size=DSV4_PAGE_SIZE,
            prefix_lens=(64,),
            compress_ratio=4,
        ),
        DSV4AttentionCase(
            name="runner_cuda_graph_dsv4_c128_decode",
            backend="dsv4",
            forward_mode=ForwardMode.DECODE,
            num_heads=64,
            page_size=DSV4_PAGE_SIZE,
            prefix_lens=(128,),
            compress_ratio=128,
        ),
    )
    # SWA + C4 / SWA + C128 cases. Each pre-populates the extra K cache directly
    # via `set_extra_key_buffer`, lets `init_forward_metadata` populate the
    # compression metadata (and seeds `c4_sparse_page_indices` manually for C4
    # since the un-run indexer leaves it at -1), then compares the flash_mla
    # output to an independent PyTorch SWA + extra-K softmax reference.
    COMPRESS_CASES = (
        DSV4AttentionCase(
            name="dsv4_c4_extend",
            backend="dsv4",
            forward_mode=ForwardMode.EXTEND,
            num_heads=64,
            page_size=DSV4_PAGE_SIZE,
            prefix_lens=(64,),
            extend_lens=(16,),
            compress_ratio=4,
        ),
        DSV4AttentionCase(
            name="dsv4_c4_decode",
            backend="dsv4",
            forward_mode=ForwardMode.DECODE,
            num_heads=64,
            page_size=DSV4_PAGE_SIZE,
            prefix_lens=(64,),
            compress_ratio=4,
        ),
        DSV4AttentionCase(
            name="dsv4_c128_extend",
            backend="dsv4",
            forward_mode=ForwardMode.EXTEND,
            num_heads=64,
            page_size=DSV4_PAGE_SIZE,
            prefix_lens=(128,),
            extend_lens=(16,),
            compress_ratio=128,
        ),
        DSV4AttentionCase(
            name="dsv4_c2_extend",
            backend="dsv4",
            forward_mode=ForwardMode.EXTEND,
            num_heads=64,
            page_size=DSV4_PAGE_SIZE,
            # Odd lengths: the ratio-2 causal count (pos + 1) // 2 rounds down.
            prefix_lens=(33,),
            extend_lens=(7,),
            compress_ratio=2,
        ),
        DSV4AttentionCase(
            name="dsv4_c2_decode",
            backend="dsv4",
            forward_mode=ForwardMode.DECODE,
            num_heads=64,
            page_size=DSV4_PAGE_SIZE,
            prefix_lens=(65,),
            compress_ratio=2,
        ),
        DSV4AttentionCase(
            name="dsv4_c128_decode",
            backend="dsv4",
            forward_mode=ForwardMode.DECODE,
            num_heads=64,
            page_size=DSV4_PAGE_SIZE,
            prefix_lens=(128,),
            compress_ratio=128,
        ),
    )

    def test_swa_only_cases(self):
        for case in self.CASES:
            with self.subTest(case=case.name, backend=case.backend):
                run_dsv4_attention_case(self, case)

    def test_runner_mode_cuda_graph_decode_cases(self):
        for case in self.CUDA_GRAPH_DECODE_CASES:
            with self.subTest(case=case.name, backend=case.backend):
                run_dsv4_cuda_graph_decode_case(self, case)

    # EAGLE target_verify (chain only — DSV4 asserts topk <= 1). One case per
    # compress_ratio so SWA, SWA+C4, and SWA+C128 all run through the
    # per-draft-token causal-within-SWA + extra-K reference.
    TARGET_VERIFY_CASES = (
        DSV4AttentionCase(
            name="dsv4_swa_eagle_verify_chain",
            backend="dsv4",
            forward_mode=ForwardMode.TARGET_VERIFY,
            num_heads=64,
            page_size=DSV4_PAGE_SIZE,
            prefix_lens=(64, 96),
            extend_lens=(3, 3),
        ),
        DSV4AttentionCase(
            name="dsv4_c4_eagle_verify_chain",
            backend="dsv4",
            forward_mode=ForwardMode.TARGET_VERIFY,
            num_heads=64,
            page_size=DSV4_PAGE_SIZE,
            prefix_lens=(64, 96),
            extend_lens=(3, 3),
            compress_ratio=4,
        ),
        DSV4AttentionCase(
            name="dsv4_c128_eagle_verify_chain",
            backend="dsv4",
            forward_mode=ForwardMode.TARGET_VERIFY,
            num_heads=64,
            page_size=DSV4_PAGE_SIZE,
            prefix_lens=(128, 160),
            extend_lens=(3, 3),
            compress_ratio=128,
        ),
    )

    def test_compress_attention_cases(self):
        # Pinned to the dense extend path; the sparse prefill path is covered
        # by test_compress_attention_cases_sparse_prefill below.
        for case in self.COMPRESS_CASES:
            with self.subTest(
                case=case.name,
                backend=case.backend,
                compress_ratio=case.compress_ratio,
            ):
                run_dsv4_compress_attention_case(self, case, sparse_prefill=False)

    def test_compress_attention_cases_sparse_prefill(self):
        # `_forward_prefill_sparse` extend path; decode never reaches it.
        for case in self.COMPRESS_CASES:
            if not case.forward_mode.is_extend_without_speculative():
                continue
            with self.subTest(
                case=case.name,
                backend=case.backend,
                compress_ratio=case.compress_ratio,
            ):
                run_dsv4_compress_attention_case(self, case, sparse_prefill=True)

    def test_eagle_target_verify_chain_cases(self):
        for case in self.TARGET_VERIFY_CASES:
            with self.subTest(
                case=case.name,
                backend=case.backend,
                compress_ratio=case.compress_ratio,
            ):
                run_dsv4_target_verify_attention_case(self, case, topk=1)

    # CUDA-graph capture/replay for EAGLE target_verify across SWA + C4 + C128.
    EAGLE_VERIFY_CUDA_GRAPH_CASES = (
        DSV4AttentionCase(
            name="runner_cuda_graph_dsv4_swa_eagle_verify_chain",
            backend="dsv4",
            forward_mode=ForwardMode.TARGET_VERIFY,
            num_heads=64,
            page_size=DSV4_PAGE_SIZE,
            prefix_lens=(64, 96),
            extend_lens=(3, 3),
        ),
        DSV4AttentionCase(
            name="runner_cuda_graph_dsv4_c4_eagle_verify_chain",
            backend="dsv4",
            forward_mode=ForwardMode.TARGET_VERIFY,
            num_heads=64,
            page_size=DSV4_PAGE_SIZE,
            prefix_lens=(64, 96),
            extend_lens=(3, 3),
            compress_ratio=4,
        ),
        DSV4AttentionCase(
            name="runner_cuda_graph_dsv4_c128_eagle_verify_chain",
            backend="dsv4",
            forward_mode=ForwardMode.TARGET_VERIFY,
            num_heads=64,
            page_size=DSV4_PAGE_SIZE,
            prefix_lens=(128, 160),
            extend_lens=(3, 3),
            compress_ratio=128,
        ),
    )

    def test_runner_mode_eagle_verify_cuda_graph_cases(self):
        for case in self.EAGLE_VERIFY_CUDA_GRAPH_CASES:
            with self.subTest(
                case=case.name,
                backend=case.backend,
                compress_ratio=case.compress_ratio,
            ):
                run_dsv4_eagle_verify_cuda_graph_case(
                    self, case, topk=1, force_gpu_only_seq_lens=True
                )

    def test_eagle_draft_extend_without_cpu_seq_lens(self):
        case = DSV4AttentionCase(
            name="dsv4_swa_eagle_draft_extend_gpu_only_seq_lens",
            backend="dsv4",
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            num_heads=64,
            page_size=DSV4_PAGE_SIZE,
            prefix_lens=(64, 96),
            extend_lens=(4, 4),
        )
        run_dsv4_draft_extend_attention_case(
            self,
            case,
            force_gpu_only_seq_lens=True,
        )

    # Production EAGLE draft graph runner (chain only, SWA only). The runner
    # routes through `DeepseekV4MultiStepBackend` (one `DeepseekV4AttnBackend`
    # per draft step), captures a fixed batch, and replays distinct request
    # metadata. The fixture's `ProjectedDSV4Attention.forward` writes K via
    # `set_swa_key_buffer_radix` exactly like the production model.
    PRODUCTION_EAGLE_DRAFT_RUNNER_CASES = (
        DSV4AttentionCase(
            name="runner_production_eagle_draft_dsv4_swa_chain",
            backend="dsv4",
            forward_mode=ForwardMode.DECODE,
            num_heads=64,
            page_size=DSV4_PAGE_SIZE,
            prefix_lens=(32, 64),
        ),
    )

    def test_runner_mode_production_eagle_draft_cuda_graph_runner_cases(self):
        for case in self.PRODUCTION_EAGLE_DRAFT_RUNNER_CASES:
            with self.subTest(case=case.name, backend=case.backend):
                run_dsv4_eagle_draft_cuda_graph_runner_case(
                    self,
                    case,
                    force_gpu_only_seq_lens=True,
                )

    def test_low_ratio_decode_cuda_graph_war_barrier_ordering(self):
        """Low-ratio decode graph replay reading live req_to_token must fence
        schedule_stream at POST_REPLAY so concurrent mutations cannot race top-k."""
        from sglang.kernels.ops.kvcache import dsv4_fp4_index_k_cache as fp4_kv
        from sglang.srt.layers.attention import deepseek_v4_backend as dsv4_be
        from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
        from sglang.srt.model_executor.runner_utils import shared_read_event

        d, n_seq, cr, fm = "cuda", 1152, [0, 2, 1, 1], ForwardMode.DECODE
        case = DSV4AttentionCase("dsv41_war", "dsv4", fm, 64, 256, (1151, 1151))
        mcfg = TinyDSV4ModelConfig(
            num_heads=64, context_len=1280, compression_ratios=cr
        )
        cfg = mcfg.hf_config
        cfg.model_type, cfg.index_n_heads = "deepseek_v41", 32
        cfg.kv_source_layer_ids, cfg.candidate_source_layer_id = [1, 2], 2
        cfg.candidate_topk_blocks, cfg.candidate_block_size = 4, 8
        runner = MockDSV4ModelRunner(
            case=case,
            model_config=mcfg,
            dtype=torch.bfloat16,
            device=d,
            max_context_len=1280,
            swa_size=4096,
            disable_cuda_graph=False,
            compression_ratios=cr,
        )
        self.addCleanup(runner._server_args_override.restore)
        be = dsv4_be.DeepseekV4AttnBackend(runner)
        be.init_cuda_graph_state(max_bs=2, max_num_tokens=2)

        fb = _make_forward_batch(case, runner, max_context_len=1280, device=d)
        req0, p_b, p_new = [
            torch.arange(o, o + n_seq, dtype=torch.int32, device=d)
            for o in (256, 1536, 2816)
        ]
        req_t, pool = runner.req_to_token_pool.req_to_token, runner.token_to_kv_pool
        req_t[0, :n_seq], req_t[1, :n_seq] = req0, p_b
        fb.out_cache_loc = torch.tensor([int(req0[-1]), int(p_b[-1])], device=d)
        topk, cand = DSV4_INDEX_TOPK, 32
        kbuf, kps = pool.get_index_k_with_scale_buffer, pool.get_index_k_page_size
        store_k = fp4_kv.store_fp4_index_k_cache
        for r, lid in ((2, 1), (1, 2)):
            n = n_seq // r
            locs = (torch.cat([req0[::r], p_b[::r], p_new[::r]]) // r).contiguous()
            keys = torch.full((3 * n, 128), -2.0, dtype=torch.bfloat16, device=d)
            keys[:topk] = keys[n : n + topk] = keys[2 * n + topk :] = 2.0
            keys[:cand] = keys[n : n + cand] = keys[3 * n - cand :] = 6.0
            store_k(keys, kbuf(lid), locs, page_size=kps(r), rne=True)

        freqs = torch.ones((1281, 32), dtype=torch.complex64, device=d)
        q = torch.ones((2, 32, 128), dtype=torch.bfloat16, device=d)
        w = torch.ones((2, 32), dtype=torch.bfloat16, device=d)

        class _L:
            compressor, freqs_cis = None, freqs
            n_heads = n_local_heads = 32
            index_head_dim, index_topk, head_weight_scale = 128, topk, 1.0
            queries = staticmethod(lambda ql, _f: ql)
            wq_b = staticmethod(lambda ql: (ql.reshape(ql.shape[0], -1), None))
            head_weights = head_weights_raw = staticmethod(lambda x: x)

            def __init__(self, lid):
                self.layer_id, self.compress_ratio, self.indexer = lid, cr[lid], self
                self.is_candidate_source, self.uses_candidates = lid == 2, lid == 3

        layers = [_L(1), _L(2), _L(3)]
        kw = {"x": w, "q_lora": q, "positions": fb.positions, "forward_batch": fb}
        fwd_s, sched_s = torch.cuda.Stream(), torch.cuda.Stream()
        in_done = shared_read_event.make_external_event(torch.cuda)
        self.assertIsNotNone(in_done)
        torch.cuda.synchronize()
        be.init_forward_metadata_out_graph(fb, in_capture=True)
        for _ in range(2):
            with torch.cuda.stream(fwd_s):
                be.init_forward_metadata_in_graph(fb)
                for lyr in layers:
                    be.forward_low_ratio_sources(layer=lyr, **kw, run_compressor=False)
            fwd_s.synchronize()
            be.on_after_cuda_graph_warmup()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=fwd_s):
            be.init_forward_metadata_in_graph(fb)
            in_done.record()
            torch.cuda._sleep(50_000_000)
            for lyr in layers:
                be.forward_low_ratio_sources(layer=lyr, **kw, run_compressor=False)
        cm = be.forward_metadata.core_metadata
        cap_c1, cap_c2 = cm.c1_sparse_page_indices, cm.c2_sparse_page_indices

        with torch.cuda.stream(fwd_s):
            be.init_forward_metadata_out_graph(fb, in_capture=False)
            graph.replay()
        torch.cuda.synchronize()
        ref_c1, ref_c2 = cap_c1.sort(-1).values.clone(), cap_c2.sort(-1).values.clone()
        self.assertTrue(((ref_c1[1] >= 1536) & (ref_c1[1] < 2688)).any().item())

        read_end = be.shared_read_ends(fm)
        with torch.cuda.stream(fwd_s):
            be.init_forward_metadata_out_graph(fb, in_capture=False)
            graph.replay()
            if read_end is SharedReadEnds.IN_REPLAY:
                read_done = in_done
            else:
                self.assertIs(read_end, SharedReadEnds.POST_REPLAY)
                read_done = torch.cuda.Event()
                read_done.record(fwd_s)
        with torch.cuda.stream(sched_s):
            sched_s.wait_event(read_done)
            req_t[1, :n_seq].copy_(p_new, non_blocking=True)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(req_t[1, :n_seq], p_new))
        self.assertTrue(torch.equal(cap_c1.sort(-1).values, ref_c1))
        self.assertTrue(torch.equal(cap_c2.sort(-1).values, ref_c2))


class TestDSV4BreakableCudaGraphMetadataContract(CustomTestCase):
    """CPU-only checks for the DSV4 BCG metadata replay contract."""

    @staticmethod
    def _make_sparse_prefill_cache(max_seq_len):
        from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
            SparsePrefillChunkCache,
        )

        int32 = dict(dtype=torch.int32)
        return SparsePrefillChunkCache(
            num_reqs=2,
            num_qo_tokens=2,
            max_seq_len=max_seq_len,
            swa_window_size=128,
            swa_page_size=128,
            seq_lens=torch.tensor([max_seq_len, max_seq_len], **int32),
            query_start_loc=torch.tensor([0, 1, 2], **int32),
            query_pos=torch.tensor([max_seq_len - 1, max_seq_len - 1], **int32),
            swa_token_ids=torch.empty(0, **int32),
            swa_first_pos=torch.zeros(2, **int32),
            swa_gather_lens=torch.zeros(2, **int32),
            swa_offsets=torch.zeros(3, **int32),
        )

    def _make_core_metadata(self, base: int):
        from sglang.srt.layers.attention.deepseek_v4_backend import DSV4AttnMetadata

        metadata = DSV4AttnMetadata(
            page_size=256,
            page_table=torch.tensor(
                [[base + 1, base + 2], [base + 3, base + 4]], dtype=torch.int32
            ),
            raw_out_loc=torch.tensor([base + 5, base + 6], dtype=torch.int32),
            cuda_int32_kwargs={"dtype": torch.int32},
            seq_lens_casual=torch.tensor([base + 7, base + 8], dtype=torch.int32),
            positions_casual=torch.tensor([base + 9, base + 10], dtype=torch.int32),
            swa_page_indices=torch.tensor(
                [[base + 11, base + 12], [base + 13, base + 14]], dtype=torch.int32
            ),
            swa_topk_lengths=torch.tensor([base + 15, base + 16], dtype=torch.int32),
            index_topk=128,
            present_ratios=(4, 128),
        )
        metadata.c4_out_loc = torch.tensor([base + 17, base + 18], dtype=torch.int32)
        metadata.c128_out_loc = torch.tensor([base + 19, base + 20], dtype=torch.int32)
        metadata.c4_topk_lengths_raw = torch.tensor(
            [base + 21, base + 22], dtype=torch.int32
        )
        metadata.c4_topk_lengths_clamp1 = torch.tensor(
            [base + 23, base + 24], dtype=torch.int32
        )
        metadata.c4_sparse_topk_lengths = torch.tensor(
            [base + 25, base + 26], dtype=torch.int32
        )
        metadata.c4_sparse_page_indices = torch.tensor(
            [[base + 27, base + 28], [base + 29, base + 30]], dtype=torch.int32
        )
        metadata.c4_sparse_raw_indices = torch.tensor(
            [[base + 31, base + 32], [base + 33, base + 34]], dtype=torch.int32
        )
        metadata.c128_page_indices = torch.tensor(
            [[base + 35, base + 36], [base + 37, base + 38]], dtype=torch.int32
        )
        metadata.c128_topk_lengths_clamp1 = torch.tensor(
            [base + 39, base + 40], dtype=torch.int32
        )
        metadata.c0_flashmla_metadata = object()
        metadata.c4_flashmla_metadata = object()
        metadata.c128_flashmla_metadata = object()
        return metadata

    def test_present_ratios_gate_per_ratio_buffers(self):
        from sglang.srt.layers.attention import deepseek_v4_backend as be

        with mock.patch.object(be, "_create_flashmla_metadata", side_effect=object):
            c4_only = self._make_core_metadata(0)
            c4_only.present_ratios = (4,)
            c4_only.index_topk = 512
            c4_only.c128_page_indices = None
            c4_only.c128_topk_lengths_clamp1 = None
            c4_only.init_flashmla_related(is_prefill=True)
            self.assertTrue(c4_only.has_c4)
            self.assertFalse(c4_only.has_c128)
            self.assertEqual(c4_only.sparse_page_indices(4).shape[0], 2)
            self.assertIsNotNone(c4_only.sparse_raw_indices(4))
            self.assertIsNone(c4_only.sparse_page_indices(128))
            self.assertIsNotNone(c4_only.c4_flashmla_metadata)
            self.assertIsNone(c4_only.c128_flashmla_metadata)

            c128_only = self._make_core_metadata(0)
            c128_only.present_ratios = (128,)
            c128_only.index_topk = 512
            c128_only.c4_topk_lengths_clamp1 = None
            c128_only.init_flashmla_related(is_prefill=True)
            self.assertFalse(c128_only.has_c4)
            self.assertIsNone(c128_only.sparse_page_indices(4))
            self.assertIsNone(c128_only.sparse_raw_indices(4))
            self.assertIs(
                c128_only.sparse_page_indices(128), c128_only.c128_page_indices
            )
            self.assertIsNone(c128_only.c4_flashmla_metadata)
            self.assertIsNotNone(c128_only.c128_flashmla_metadata)

        # Replay metadata must describe the same set of ratios as its source.
        src = self._make_core_metadata(100)
        src.present_ratios = (4,)
        with self.assertRaises(AssertionError):
            self._make_core_metadata(0).copy_(src)
        with self.assertRaises(AssertionError):
            self._make_core_metadata(0).refresh_for_breakable_cuda_graph_replay_(src)

    def test_sparse_topk_accessors_route_by_ratio(self):
        metadata = self._make_core_metadata(0)
        page_indices = torch.full((2, 4), 3, dtype=torch.int32)
        lengths = torch.tensor([1, 2], dtype=torch.int32)
        raw = torch.full((2, 4), 5, dtype=torch.int32)

        metadata.set_sparse_topk(
            4, page_indices=page_indices, topk_lengths=lengths, raw_indices=raw
        )
        self.assertIs(metadata.sparse_page_indices(4), page_indices)
        self.assertIs(metadata.sparse_topk_lengths(4), lengths)
        self.assertIs(metadata.sparse_raw_indices(4), raw)

        metadata.set_sparse_topk(128, page_indices=page_indices, topk_lengths=lengths)
        self.assertIs(metadata.c128_page_indices, page_indices)
        self.assertIs(metadata.sparse_topk_lengths(128), lengths)
        with self.assertRaises(AssertionError):
            metadata.set_sparse_topk(
                128, page_indices=page_indices, topk_lengths=lengths, raw_indices=raw
            )
        with self.assertRaises(ValueError):
            metadata.sparse_raw_indices(128)
        for bad_ratio in (0, 7):
            with self.assertRaises(ValueError):
                metadata.sparse_page_indices(bad_ratio)
            with self.assertRaises(ValueError):
                metadata.set_sparse_topk(
                    bad_ratio, page_indices=page_indices, topk_lengths=lengths
                )

    def test_cp_reindex_slices_present_fields_and_skips_absent_ones(self):
        from sglang.srt.layers.attention import deepseek_v4_backend as be

        metadata = self._make_core_metadata(0)
        metadata.present_ratios = (4,)
        metadata.c128_page_indices = None
        metadata.c128_topk_lengths_clamp1 = None
        parallel = SimpleNamespace(attn_cp_rank=1, attn_cp_size=2)
        with mock.patch.object(be, "get_parallel", return_value=parallel):
            metadata.apply_cp_reindex()

        # Rank 1 of 2 keeps row 1 of every per-token field.
        self.assertEqual(metadata.seq_lens_casual.tolist(), [8])
        self.assertEqual(metadata.positions_casual.tolist(), [10])
        self.assertEqual(metadata.page_table.tolist(), [[3, 4]])
        self.assertEqual(metadata.swa_page_indices.tolist(), [[13, 14]])
        self.assertEqual(metadata.swa_topk_lengths.tolist(), [16])
        self.assertEqual(metadata.c4_topk_lengths_raw.tolist(), [22])
        self.assertEqual(metadata.c4_topk_lengths_clamp1.tolist(), [24])
        self.assertIsNone(metadata.c128_page_indices)
        self.assertIsNone(metadata.c128_topk_lengths_clamp1)
        # Cache-write locations stay in global logical order.
        self.assertEqual(metadata.raw_out_loc.tolist(), [5, 6])
        self.assertEqual(metadata.c4_out_loc.tolist(), [17, 18])

        missing = self._make_core_metadata(0)
        missing.swa_topk_lengths = None
        with mock.patch.object(be, "get_parallel", return_value=parallel):
            with self.assertRaises(AssertionError):
                missing.apply_cp_reindex()

    def test_bcg_is_explicit_and_dsv4_backend_opt_in_only(self):
        from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
        from sglang.srt.layers.attention.deepseek_v4_backend import (
            DeepseekV4AttnBackend,
        )
        from sglang.srt.server_args import ServerArgs

        # Breakable graphs require explicit opt-in for each phase.
        sa = ServerArgs(model_path="dummy")
        self.assertNotEqual(sa.cuda_graph_backend_decode, "breakable")
        self.assertNotEqual(sa.cuda_graph_backend_prefill, "breakable")
        self.assertFalse(
            AttentionBackend.use_captured_forward_metadata_for_breakable_cuda_graph
        )
        self.assertTrue(
            DeepseekV4AttnBackend.use_captured_forward_metadata_for_breakable_cuda_graph
        )

    def _make_prefill_backend(self, *, hisparse_coordinator=None):
        from sglang.srt.layers.attention.deepseek_v4_backend import (
            DeepseekV4AttnBackend,
            DSV4Metadata,
        )

        backend = object.__new__(DeepseekV4AttnBackend)
        backend.hisparse_coordinator = hisparse_coordinator
        backend.dsv4_prefill_backend = "auto"
        backend.forward_metadata = DSV4Metadata(
            self._make_core_metadata(0), indexer_metadata=None
        )
        backend._build_sparse_prefill_chunk_cache = mock.Mock(return_value=object())
        return backend

    def test_tbo_attention_metadata_tracks_padded_model_inputs(self):
        """An odd TBO child must exclude its extra model row from attention.

        The model pads the child's hidden states and positions separately from
        ForwardBatch. Metadata built from only the batch's positions misses
        that row, so sparse prefill combines more query rows than the indexer.
        """
        from sglang.srt.batch_overlap.two_batch_overlap import (
            _model_forward_filter_inputs,
        )
        from sglang.srt.layers.attention import graph_utils
        from sglang.srt.layers.attention.deepseek_v4_backend import DSV4Metadata

        for real_rows, padded_rows in ((3, 4), (4, 4)):
            with self.subTest(real_rows=real_rows):
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    positions=torch.arange(real_rows),
                    out_cache_loc=torch.arange(real_rows),
                    global_num_token_non_padded_cpu=real_rows,
                    tbo_parent_token_range=(0, real_rows),
                    tbo_padded_len=padded_rows,
                )
                model_inputs = _model_forward_filter_inputs(
                    hidden_states=torch.ones(real_rows, 2),
                    residual=None,
                    positions=batch.positions,
                    output_forward_batch=batch,
                    tbo_subbatch_index=0,
                )
                self.assertEqual(model_inputs["hidden_states"].shape[0], padded_rows)
                self.assertEqual(batch.positions.shape[0], real_rows)
                backend = self._make_prefill_backend()
                backend.mtp_enabled = False
                backend.enable_decoder_swa_bounded_replay = False

                # Replace GPU metadata construction, preserving the real-row
                # contract consumed by the model's attention forward.
                def build_metadata(batch, *, real_num_tokens):
                    return DSV4Metadata(
                        self._make_core_metadata(0),
                        indexer_metadata=None,
                        real_num_tokens=real_num_tokens,
                    )

                backend._build_forward_metadata = build_metadata
                with (
                    mock.patch.object(backend, "init_forward_metadata_in_graph"),
                    mock.patch.object(backend, "_activate_request_window"),
                    mock.patch.object(
                        graph_utils, "get_attn_backend", return_value=backend
                    ),
                ):
                    backend.init_forward_metadata(batch)
                metadata = backend.forward_metadata
                query_rows = (
                    metadata.real_num_tokens
                    if metadata.real_num_tokens is not None
                    else model_inputs["hidden_states"].shape[0]
                )
                self.assertEqual(query_rows, real_rows)
                self.assertEqual(batch.positions.shape[0], real_rows)

    def test_static_extend_read_end_stays_unknown(self):
        from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds

        # Paths that skip the snapshot hook publish from this declaration.
        backend = self._make_prefill_backend()
        self.assertIs(
            backend.shared_read_ends(ForwardMode.EXTEND), SharedReadEnds.UNKNOWN
        )

    def test_shared_read_ends_decode_and_verify_matrix(self):
        from sglang.srt.layers.attention import deepseek_v4_backend as mod
        from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
        from sglang.srt.layers.attention.dsv4.v41_indexer import (
            dense_blocks,
            sparse_table,
        )
        from sglang.srt.mem_cache import deepseek_v4_memory_pool as kv_pool
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        ns, tv = SimpleNamespace, ForwardMode.TARGET_VERIFY
        in_r, post_r = SharedReadEnds.IN_REPLAY, SharedReadEnds.POST_REPLAY
        bare = object.__new__(mod.DeepseekV4AttnBackend)
        bare.model_runner = ns(spec_algorithm=SpeculativeAlgorithm.DSPARK)
        for fm in (ForwardMode.DECODE, tv):
            self.assertIs(bare.shared_read_ends(fm), in_r)

        dense = object.__new__(dense_blocks.DenseBlocksBackend)
        sparse = object.__new__(sparse_table.SparseTableBackend)
        cases = (
            ("dsv4_no_hisparse", (4, 128), None, False, dense, -1, 0, False, in_r),
            ("dsv4_hisparse", (4, 128), object(), False, dense, -1, 0, False, post_r),
            ("dsv41_sm100", (1, 2), None, True, sparse, 2, 4, False, in_r),
            ("dsv41_sm80_sm89_sm90", (1, 2), None, False, dense, 2, 4, False, post_r),
            ("dsv41_sm120_dense", (1, 2), None, True, dense, 2, 4, False, post_r),
            ("dspark_draft", (), None, False, dense, 2, 4, True, in_r),
        )
        pool = object.__new__(kv_pool.DeepSeekV4TokenToKVPool)
        pool.swa_page_size = 256
        cfg = ns(index_n_heads=32, index_topk=512, candidate_block_size=8)
        mc = ns(head_dim=512, v_head_dim=512, hf_text_config=cfg)
        r2t = ns(req_to_token=torch.zeros((2, 256), dtype=torch.int32), row_width=256)
        runner = ns(device="cpu", page_size=256, req_to_token_pool=r2t)
        runner.token_to_kv_pool, runner.model_config = pool, mc
        ek = ns(enable_deepseek_v4_fp4_indexer=False, dsv4_prefill_backend="auto")
        es = ns(kernel=ek, features=ns(enable_decoder_swa_bounded_replay=False))
        ss = ns(speculative_eagle_topk=0, speculative_num_draft_tokens=None)
        m, cand_m, topk_m = mock.Mock, mock.Mock(), mock.Mock()
        p_res = mock.patch.object(
            mod.DSATopKBackend, "resolve", return_value=DSATopKBackend.SGL_KERNEL
        )
        p_mod = mock.patch.multiple(
            mod,
            is_cuda=m(return_value=False),
            make_candidate_indexer=cand_m,
            make_full_topk_indexer=topk_m,
            get_exec=m(return_value=es),
            get_spec=m(return_value=ss),
            OnlineC128MTPController=m(return_value=ns(enabled=lambda: False)),
        )
        with p_res, p_mod, mod.get_parallel().override(cp_decode_attn_mode=None):
            for name, ratios, hs, dg, cand, src, topk, draft, exp in cases:
                pool.present_ratios = ratios
                cfg.model_type = "deepseek_v41" if ratios == (1, 2) else "deepseek_v4"
                cfg.candidate_source_layer_id, cfg.candidate_topk_blocks = src, topk
                runner.hisparse_coordinator, runner.is_draft_worker = hs, draft
                runner.spec_algorithm = SpeculativeAlgorithm.DSPARK
                cand_m.return_value = (dense, cand)
                topk_m.return_value = ns(use_deep_gemm_decode=dg)
                be = mod.DeepseekV4AttnBackend(runner)
                self.assertIs(be.shared_read_ends(ForwardMode.DECODE), exp, name)
                self.assertIs(be.shared_read_ends(tv), exp, name)
                runner.spec_algorithm = SpeculativeAlgorithm.NONE
                self.assertIs(be.shared_read_ends(tv), post_r, name)

    def test_snapshot_builds_cache_only_for_sparse_prefill(self):
        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
        from sglang.srt.layers.attention.dsv4.metadata import (
            _LARGE_INDEXER_QUERY_THRESHOLD,
        )

        # MLP sync padding: the batch carries 4 rows past the metadata's real rows.
        for backend_choice, num_qo_tokens, padded, builds in (
            ("auto", _LARGE_INDEXER_QUERY_THRESHOLD, False, False),
            ("auto", _LARGE_INDEXER_QUERY_THRESHOLD + 1, False, True),
            ("auto", _LARGE_INDEXER_QUERY_THRESHOLD, True, False),
            ("cutedsl_h16", 1, False, False),
            ("cutedsl_h16", _LARGE_INDEXER_QUERY_THRESHOLD, False, False),
            ("cutedsl_h16", _LARGE_INDEXER_QUERY_THRESHOLD + 1, False, True),
        ):
            with self.subTest(
                backend=backend_choice, num_qo_tokens=num_qo_tokens, padded=padded
            ):
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    _original_forward_mode=None,
                    tbo_parent_token_range=None,
                    positions=torch.zeros(num_qo_tokens + (4 if padded else 0)),
                )
                backend = self._make_prefill_backend()
                if padded:
                    backend.forward_metadata.real_num_tokens = num_qo_tokens
                backend.dsv4_prefill_backend = backend_choice
                build = backend._build_sparse_prefill_chunk_cache

                with (
                    envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.override(False),
                    mock.patch(
                        "sglang.srt.layers.attention.deepseek_v4_backend.get_platform",
                        return_value=SimpleNamespace(is_sm120=False),
                    ),
                ):
                    shared_read_ends = backend.resolve_prefill_shared_read_ends(batch)

                metadata = backend.forward_metadata
                if builds:
                    build.assert_called_once_with(
                        batch, metadata.core_attn_metadata, num_qo_tokens=num_qo_tokens
                    )
                    self.assertIs(metadata.sparse_prefill_cache, build.return_value)
                else:
                    build.assert_not_called()
                    self.assertIsNone(metadata.sparse_prefill_cache)
                # Dense reaches the same boundary using metadata init's snapshot.
                self.assertIs(shared_read_ends, SharedReadEnds.PRE_REPLAY)

    def test_prefill_snapshot_skips_layers_reading_live_tables(self):
        from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds

        batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        backend = self._make_prefill_backend(hisparse_coordinator=object())

        shared_read_ends = backend.resolve_prefill_shared_read_ends(batch)

        self.assertIs(shared_read_ends, SharedReadEnds.UNKNOWN)
        backend._build_sparse_prefill_chunk_cache.assert_not_called()

    def test_refresh_replay_metadata_preserves_captured_tensor_storage(self):
        capture_metadata = self._make_core_metadata(0)
        replay_metadata = self._make_core_metadata(1000)

        tensor_copy_fields = [
            "raw_out_loc",
            "seq_lens_casual",
            "positions_casual",
            "c4_out_loc",
            "c128_out_loc",
            "c4_topk_lengths_raw",
            "c4_topk_lengths_clamp1",
            "c4_sparse_topk_lengths",
        ]
        reference_assign_fields = [
            "page_table",
            "swa_page_indices",
            "swa_topk_lengths",
            "c128_page_indices",
            "c128_topk_lengths_clamp1",
            "c0_flashmla_metadata",
            "c4_flashmla_metadata",
            "c128_flashmla_metadata",
        ]

        captured_tensor_objects = {
            field: getattr(capture_metadata, field) for field in tensor_copy_fields
        }
        captured_sparse_pages = capture_metadata.c4_sparse_page_indices
        captured_sparse_pages_value = captured_sparse_pages.clone()

        capture_metadata.refresh_for_breakable_cuda_graph_replay_(replay_metadata)

        for field in tensor_copy_fields:
            self.assertIs(
                getattr(capture_metadata, field), captured_tensor_objects[field]
            )
            self.assertTrue(
                torch.equal(
                    getattr(capture_metadata, field), getattr(replay_metadata, field)
                ),
                f"{field} should be copied from the replay metadata",
            )

        for field in reference_assign_fields:
            self.assertIs(
                getattr(capture_metadata, field),
                getattr(replay_metadata, field),
                f"{field} should use the replay metadata reference",
            )

        self.assertIs(capture_metadata.c4_sparse_page_indices, captured_sparse_pages)
        self.assertTrue(
            torch.equal(
                capture_metadata.c4_sparse_page_indices, captured_sparse_pages_value
            )
        )

    def test_backend_replay_keeps_captured_metadata_active(self):
        from sglang.srt.layers.attention.deepseek_v4_backend import (
            DeepseekV4AttnBackend,
            DSV4Metadata,
        )
        from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import (
            DenseBlocksBackend,
        )

        capture_metadata = DSV4Metadata(
            self._make_core_metadata(0), indexer_metadata=None
        )
        capture_metadata.sparse_prefill_cache = object()
        captured_swa_loc = torch.zeros(2, dtype=torch.int32)
        capture_metadata.core_attn_metadata.swa_out_cache_loc = captured_swa_loc
        replay_metadata = DSV4Metadata(
            self._make_core_metadata(1000), indexer_metadata=None
        )
        backend = object.__new__(DeepseekV4AttnBackend)
        backend.max_kv_len = 4096
        backend.prefill_candidates = object.__new__(DenseBlocksBackend)
        backend.token_to_kv_pool = SimpleNamespace(
            request_window=None,
            swa_req_ring_size=None,
            translate_loc_from_full_to_swa=lambda loc: loc + 100,
        )
        backend.low_ratios = ()
        backend.has_c4 = backend.has_c128 = True
        calls = []

        def fake_build_forward_metadata(
            forward_batch, *, max_seq_len_override, use_prefill_cuda_graph
        ):
            calls.append((forward_batch, max_seq_len_override, use_prefill_cuda_graph))
            return replay_metadata

        backend._build_forward_metadata = fake_build_forward_metadata
        forward_batch = SimpleNamespace(name="live", max_seq_len_override=None)
        static_forward_batch = SimpleNamespace(
            name="static",
            max_seq_len_override=None,
            out_cache_loc=torch.tensor([5, 6], dtype=torch.int64),
        )

        backend.prepare_forward_metadata_for_breakable_cuda_graph_replay(
            capture_metadata,
            forward_batch,
            static_forward_batch=static_forward_batch,
        )

        self.assertIs(calls[0][0], static_forward_batch)
        self.assertEqual(calls[0][1], backend.max_kv_len)
        self.assertTrue(calls[0][2])
        self.assertIs(backend.forward_metadata, capture_metadata)
        self.assertIsNone(capture_metadata.sparse_prefill_cache)
        # The captured layer stores read the SWA locations by address.
        self.assertIs(
            capture_metadata.core_attn_metadata.swa_out_cache_loc, captured_swa_loc
        )
        self.assertEqual(captured_swa_loc.tolist(), [105, 106])
        self.assertTrue(
            torch.equal(
                capture_metadata.core_attn_metadata.seq_lens_casual,
                replay_metadata.core_attn_metadata.seq_lens_casual,
            )
        )

    def test_trtllm_semaphore_capacity_covers_configured_query_rows(self):
        from sglang.srt.layers.attention import deepseek_v4_trtllm_backend as trtllm

        schedule = SimpleNamespace(max_prefill_tokens=16384, max_running_requests=256)
        spec = SimpleNamespace(
            speculative_algorithm="EAGLE", speculative_num_draft_tokens=4
        )
        model_runner = SimpleNamespace()
        with (
            mock.patch.object(trtllm, "get_schedule", return_value=schedule),
            mock.patch.object(trtllm, "get_spec", return_value=spec),
            mock.patch.object(trtllm, "max_prefill_buffer_tokens", return_value=4096),
        ):
            # Prefill chunk / max_prefill_tokens dominates.
            self.assertEqual(trtllm._trtllm_query_row_capacity(model_runner), 16384)
            # Decode rows = requests x draft tokens dominate.
            schedule.max_running_requests = 8192
            self.assertEqual(trtllm._trtllm_query_row_capacity(model_runner), 32768)

        with mock.patch.object(trtllm, "_trtllm_semaphore_rows", 64):
            trtllm._check_trtllm_query_rows(64)
            with self.assertRaisesRegex(RuntimeError, "exceeds the persistent"):
                trtllm._check_trtllm_query_rows(65)

    def test_trtllm_kv_counter_buffer_is_sized_by_query_rows_and_shared(self):
        from sglang.srt.layers.attention import deepseek_v4_trtllm_backend as trtllm

        buffers = {}
        sizing_calls = []

        def fake_bytes(batch_size, num_qo_heads, sm_count):
            sizing_calls.append((batch_size, num_qo_heads, sm_count))
            return batch_size * num_qo_heads * 4

        def fake_get_buffer(name, factory):
            # Same contract as runtime_context.get_buffer: build only on a miss.
            if name not in buffers:
                buffers[name] = factory()
            return buffers[name]

        with (
            mock.patch.object(trtllm, "_trtllm_semaphore_rows", 0),
            mock.patch.object(trtllm, "get_buffer", side_effect=fake_get_buffer),
            mock.patch.object(
                trtllm, "get_trtllm_gen_multi_ctas_kv_counter_bytes", fake_bytes
            ),
            mock.patch.object(trtllm, "get_device_sm_count", return_value=148),
        ):
            trtllm._reserve_trtllm_query_rows(8192)
            first = trtllm._get_trtllm_kv_counter_buffer(16, torch.device("cpu"))
            # FlashInfer's default sizes by request count; this must use rows.
            self.assertEqual(sizing_calls, [(8192, 16, 148)])
            self.assertEqual(first.numel(), 8192 * 16 * 4)
            self.assertEqual(first.dtype, torch.uint8)
            self.assertFalse(first.any())
            # One persistent buffer per head count, reused across launches.
            self.assertIs(
                trtllm._get_trtllm_kv_counter_buffer(16, torch.device("cpu")), first
            )
            self.assertEqual(len(sizing_calls), 1)
            other = trtllm._get_trtllm_kv_counter_buffer(64, torch.device("cpu"))
            self.assertIsNot(other, first)
            self.assertEqual(other.numel(), 8192 * 64 * 4)

    def test_sparse_prefill_kv_buffer_reuses_and_grows(self):
        from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
            SparsePrefillKVBuffer,
        )

        workspace = SparsePrefillKVBuffer(torch.device("cpu"))
        first = workspace.get(3)
        reused = workspace.get(2)
        grown = workspace.get(7)

        self.assertEqual(first.shape, (3, 1, 512))
        self.assertEqual(reused.data_ptr(), first.data_ptr())
        self.assertEqual(grown.shape, (7, 1, 512))
        self.assertNotEqual(grown.data_ptr(), first.data_ptr())
        self.assertEqual(workspace._buffer.data_ptr(), grown.data_ptr())

    def test_sparse_prefill_c4_uses_live_extent(self):
        page_table = torch.zeros((2, 4096), dtype=torch.int32)
        for max_seq_len in (3, 4, 255, 256, 259, 260):
            with self.subTest(max_seq_len=max_seq_len):
                cache = self._make_sparse_prefill_cache(max_seq_len)
                gather = cache.ensure_compressed(4, page_table, c_page_size=64)
                expected_extent = max_seq_len // 4
                self.assertEqual(gather.flat_token_ids.numel(), 2 * expected_extent)
                self.assertEqual(gather.compressed_base.tolist(), [0, expected_extent])

    def test_sparse_prefill_compressed_gather_packs_request_lengths(self):
        for ratio in (1, 2, 4):
            with self.subTest(ratio=ratio):
                cache = self._make_sparse_prefill_cache(257)
                cache.seq_lens = torch.tensor([257, 9], dtype=torch.int32)
                cache.seq_lens_cpu = [257, 9]
                cache.swa_offsets = torch.tensor([0, 8, 12], dtype=torch.int32)
                # Deliberately non-contiguous, non-monotonic physical pages.
                table = torch.tensor(
                    [[7, 0, 2, 0, 11, 0, 4, 0, 13, 0], [9, 0, 3, 0, 8, 0, 12, 0, 5, 0]],
                    dtype=torch.int32,
                )[:, ::2]
                gather = cache.ensure_compressed(ratio, table, c_page_size=64)
                lengths = [257 // ratio, 9 // ratio]
                expected = [
                    int(table[r, pos // 64]) * 64 + pos % 64
                    for r, length in enumerate(lengths)
                    for pos in range(length)
                ]
                self.assertEqual(gather.flat_token_ids.tolist(), expected)
                self.assertEqual(gather.compressed_base.tolist(), [0, lengths[0]])
                self.assertEqual(
                    gather.swa_base.tolist(), [sum(lengths), sum(lengths) + 8]
                )
                self.assertIs(cache.ensure_compressed(ratio, table, 64), gather)

    def test_sparse_prefill_c128_uses_live_extent(self):
        from sglang.srt.layers.attention.dsv4 import sparse_prefill_utils

        page_indices = torch.full((2, 8192), -1, dtype=torch.int32)
        for max_seq_len in (127, 128, 255, 256):
            with self.subTest(max_seq_len=max_seq_len):
                cache = self._make_sparse_prefill_cache(max_seq_len)
                expected_extent = max(max_seq_len // 128, 1)
                combined = (
                    torch.empty((2, 256), dtype=torch.int32),
                    torch.empty(2, dtype=torch.int32),
                )
                with mock.patch.object(
                    sparse_prefill_utils,
                    "combine_topk_swa_indices",
                    return_value=combined,
                ) as combine:
                    gather = cache.ensure_c128(page_indices)

                self.assertEqual(gather.flat_token_ids.numel(), 2 * expected_extent)
                self.assertEqual(combine.call_args.kwargs["topk"], expected_extent)
                self.assertEqual(
                    combine.call_args.kwargs["topk_indices"].shape,
                    (2, expected_extent),
                )


class TestDSV4SwaOutCacheLocResolution(CustomTestCase):
    """SWA writes must translate live locations for idle or missing/mismatched caches.
    A matching cache on an active forward must be reused.
    """

    def _make_backend(self, mapping: torch.Tensor):
        from sglang.srt.layers.attention.deepseek_v4_backend import (
            DeepseekV4AttnBackend,
        )

        backend = object.__new__(DeepseekV4AttnBackend)
        backend.forward_metadata = None
        backend.token_to_kv_pool = SimpleNamespace(
            translate_loc_from_full_to_swa=lambda loc: mapping[loc],
            request_window=None,
        )
        return backend

    @staticmethod
    def _make_fb(out_cache_loc: torch.Tensor, forward_mode: ForwardMode):
        return SimpleNamespace(out_cache_loc=out_cache_loc, forward_mode=forward_mode)

    @staticmethod
    def _set_cached(backend, cached: torch.Tensor):
        backend.forward_metadata = SimpleNamespace(
            core_attn_metadata=SimpleNamespace(swa_out_cache_loc=cached)
        )

    def test_no_metadata_falls_back_to_translate(self):
        mapping = torch.arange(10, dtype=torch.int64) * 2
        backend = self._make_backend(mapping)
        fb = self._make_fb(torch.tensor([3, 4]), ForwardMode.DECODE)
        out = backend.get_swa_out_cache_loc(fb)
        self.assertEqual(out.dtype, torch.int32)
        self.assertEqual(out.tolist(), [6, 8])

    def test_current_cached_value_is_used(self):
        mapping = torch.arange(10, dtype=torch.int64) * 2
        backend = self._make_backend(mapping)
        cached = torch.tensor([6, 8], dtype=torch.int32)
        self._set_cached(backend, cached)
        fb = self._make_fb(torch.tensor([3, 4]), ForwardMode.DECODE)
        self.assertIs(backend.get_swa_out_cache_loc(fb), cached)

    def test_stale_shape_falls_back_to_translate(self):
        # DP padding rebinds out_cache_loc to a longer tensor after init;
        # a pre-pad cached value must not be used.
        mapping = torch.arange(10, dtype=torch.int64) * 2
        backend = self._make_backend(mapping)
        self._set_cached(backend, torch.tensor([6, 8], dtype=torch.int32))
        fb = self._make_fb(torch.tensor([3, 4, 0, 0]), ForwardMode.DRAFT_EXTEND_V2)
        out = backend.get_swa_out_cache_loc(fb)
        self.assertEqual(out.tolist(), [6, 8, 0, 0])

    def test_idle_never_uses_cached_value(self):
        # Idle forwards skip attn init, so any metadata is left over from a
        # previous forward; writing dummy tokens to its locations would
        # corrupt live KV. Idle must translate the zero-padded out_cache_loc.
        mapping = torch.arange(10, dtype=torch.int64) * 2
        backend = self._make_backend(mapping)
        self._set_cached(backend, torch.tensor([6, 8], dtype=torch.int32))
        fb = self._make_fb(torch.tensor([0, 0]), ForwardMode.IDLE)
        out = backend.get_swa_out_cache_loc(fb)
        self.assertEqual(out.tolist(), [0, 0])


if __name__ == "__main__":
    unittest.main()
