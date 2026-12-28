"""AITER backend on CPU: decode workspace, unified-verify metadata, DCP verify shard,
the deterministic MLA decode startup check."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import aiter_backend
from sglang.srt.layers.dcp import layout as dcp_layout
from sglang.srt.layers.dcp import planner as dcp_planner
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kernels.aiter_verify import init_mha_backend
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=2, stage="base-b", runner_config="1-gpu-small-amd")

_BATCH_SIZE = 2
_VERIFY_TOKENS_PER_REQ = 17
_SEQ_LENS = torch.tensor([32, 64], dtype=torch.int32)


class _NoopKernel:
    def __getitem__(self, _grid):
        return lambda *_args, **_kwargs: None


def _verify_batch():
    return SimpleNamespace(
        batch_size=_BATCH_SIZE,
        input_ids=torch.zeros(_BATCH_SIZE * _VERIFY_TOKENS_PER_REQ),
        req_pool_indices=torch.arange(_BATCH_SIZE, dtype=torch.int32),
        seq_lens=_SEQ_LENS.clone(),
        seq_lens_cpu=_SEQ_LENS.clone(),
        seq_lens_sum=int(_SEQ_LENS.sum()),
        encoder_lens=None,
        spec_info=SimpleNamespace(draft_token_num=_VERIFY_TOKENS_PER_REQ - 1),
        forward_mode=ForwardMode.TARGET_VERIFY,
        out_cache_loc=None,
    )


def _unified_verify_backend():
    backend = init_mha_backend("nhd")
    backend.device = torch.device("cpu")
    backend.use_mla = False
    backend._use_unified_verify = True
    backend._graph_reads_flat_kv_indices = True
    backend.use_sliding_window_kv_pool = False
    backend.use_muse_attention_paths = False
    backend.muse_reuse_verify_lengths = False
    backend.page_size = 1
    backend.max_context_len = 128
    backend.max_kv_len = 128
    backend.max_num_pages = 128
    backend.num_draft_tokens = _VERIFY_TOKENS_PER_REQ
    backend.qo_indptr = torch.zeros(_BATCH_SIZE + 1, dtype=torch.int32)
    backend.kv_indptr = torch.zeros(_BATCH_SIZE + 1, dtype=torch.int32)
    backend.cuda_graph_kv_indices = torch.zeros(128, dtype=torch.int32)
    backend.cuda_graph_kv_last_page_len = torch.zeros(_BATCH_SIZE, dtype=torch.int32)
    backend.req_to_token = torch.zeros((_BATCH_SIZE, 128), dtype=torch.int32)
    backend.cuda_graph_page_table = torch.zeros(
        (_BATCH_SIZE, backend.max_context_len), dtype=torch.int32
    )

    def build_verify_unified_metadata(
        bs,
        _seq_lens,
        _req_pool_indices,
        draft_num,
        page_table_dest=None,
        swa_page_table_dest=None,
    ):
        page_table = (
            page_table_dest
            if page_table_dest is not None
            else torch.zeros((bs, 8), dtype=torch.int32)
        )
        qo_indptr = torch.arange(0, (bs + 1) * draft_num, draft_num, dtype=torch.int32)
        return page_table, qo_indptr, draft_num, swa_page_table_dest

    backend._build_verify_unified_metadata = build_verify_unified_metadata
    return backend


class _CountingKernel:
    def __init__(self):
        self.launches = 0

    def __getitem__(self, _grid):
        def launch(*_args, **_kwargs):
            self.launches += 1

        return launch


class TestUnifiedVerifyGraphBuffers(CustomTestCase):
    def setUp(self):
        self.kv_index_kernel = _CountingKernel()
        for target, replacement in (
            ("reset_verify_attn_plan_cache", lambda: None),
            ("create_flashinfer_kv_indices_triton", self.kv_index_kernel),
        ):
            patcher = patch.object(aiter_backend, target, replacement, create=True)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _init_graph_state(self, *, use_unified_verify, reads_flat_kv_indices):
        backend = _unified_verify_backend()
        backend._use_unified_verify = use_unified_verify
        backend._graph_reads_flat_kv_indices = reads_flat_kv_indices
        backend.skip_prefill = False
        backend.dcp_world_size = 1
        backend.decode_uses_page_table = True
        backend.mask_indptr = torch.zeros(_BATCH_SIZE + 1, dtype=torch.int64)
        backend.init_cuda_graph_state(
            max_bs=_BATCH_SIZE, max_num_tokens=_BATCH_SIZE * _VERIFY_TOKENS_PER_REQ
        )
        return backend

    def test_dspark_draft_skips_the_buffers_unified_verify_never_reads(self):
        """A DSpark draft runner on unified verify allocates no flat KV-index buffer,
        custom mask, or replay flat indices."""
        backend = self._init_graph_state(
            use_unified_verify=True, reads_flat_kv_indices=False
        )
        self.assertIsNone(backend.cuda_graph_kv_indices)
        self.assertIsNone(backend.cuda_graph_custom_mask)
        backend.init_forward_metadata_out_graph(_verify_batch(), in_capture=False)
        self.assertEqual(self.kv_index_kernel.launches, 0)

    def test_other_runners_keep_their_graph_buffers(self):
        """Every other runner keeps the flat KV indices and custom mask,
        and its unified verify replay still builds the flat indices."""
        for use_unified_verify in (False, True):
            with self.subTest(use_unified_verify=use_unified_verify):
                backend = self._init_graph_state(
                    use_unified_verify=use_unified_verify, reads_flat_kv_indices=True
                )
                self.assertIsNotNone(backend.cuda_graph_kv_indices)
                self.assertIsNotNone(backend.cuda_graph_custom_mask)
        backend.init_forward_metadata_out_graph(_verify_batch(), in_capture=False)
        self.assertEqual(self.kv_index_kernel.launches, 1)

    def test_a_mode_needing_flat_indices_fails_loudly_on_a_dspark_draft(self):
        """Another graph mode on a DSpark draft runner raises,
        not indexes a None buffer."""
        backend = self._init_graph_state(
            use_unified_verify=True, reads_flat_kv_indices=False
        )
        backend.topk = 1
        backend.num_draft_tokens = _VERIFY_TOKENS_PER_REQ
        backend.speculative_num_steps = 1
        batch = _verify_batch()
        batch.forward_mode = ForwardMode.DRAFT_EXTEND_V2
        with self.assertRaisesRegex(RuntimeError, "no flat CUDA-graph KV indices"):
            backend.init_forward_metadata_out_graph(batch, in_capture=False)
        self.assertEqual(self.kv_index_kernel.launches, 0)


class _FakeKVPool:
    def __init__(self, cache):
        self.cache = cache
        self.start_layer = 0
        self.layer_num = 1
        self.layer_transfer_counter = None
        self.layer_router = PlainPoolRouter(self, "full")

    def get_kv_buffer(self, _layer_id):
        return self.cache, self.cache


class TestUnifiedVerifyCausalFlag(CustomTestCase):
    """aiter unified verify masks causally only for non-ENCODER_ONLY layers;
    the GPU reference cannot see this on an AITER without causal=False."""

    def _verify(
        self,
        attn_type,
        *,
        num_q_heads,
        head_dim,
        kv_dtype,
        prefix_lens,
        sliding_window_size=None,
        use_muse_verify=False,
    ):
        bs, draft_num, page_size, num_kv_heads = len(prefix_lens), 4, 16, 2
        pages = -(-(max(prefix_lens) + draft_num) // page_size)
        backend = init_mha_backend("nhd")
        backend.use_mla = False
        backend._use_unified_verify = True
        backend.kv_cache_dtype = kv_dtype
        backend.page_size = page_size
        backend.use_muse_attention_paths = False
        backend.use_muse_verify = use_muse_verify
        backend.muse_verify_fp8 = backend.muse_verify_tlx = False
        backend.k_scale = backend.v_scale = torch.ones(1)
        backend.token_to_kv_pool = _FakeKVPool(
            torch.zeros(bs * pages, page_size, num_kv_heads, head_dim, dtype=kv_dtype)
        )
        backend.forward_metadata = SimpleNamespace(
            kv_indices=torch.arange(bs * pages, dtype=torch.int32).view(bs, pages),
            swa_page_table=None,
            qo_indptr=torch.arange(0, bs * draft_num + 1, draft_num, dtype=torch.int32),
            max_q_len=draft_num,
            verify_seqused_k=None,
            verify_seqlen_k=None,
            verify_seqlen_k_i32=None,
        )
        layer = SimpleNamespace(
            layer_id=0,
            attn_type=attn_type,
            is_cross_attention=False,
            sliding_window_size=sliding_window_size,
            tp_q_head_num=num_q_heads,
            tp_k_head_num=num_kv_heads,
            tp_v_head_num=num_kv_heads,
            qk_head_dim=head_dim,
            v_head_dim=head_dim,
            k_scale=None,
            v_scale=None,
            scaling=head_dim**-0.5,
            logit_cap=0.0,
        )
        forward_batch = SimpleNamespace(
            attn_attend_prefix_cache=False,
            forward_mode=ForwardMode.TARGET_VERIFY,
            out_cache_loc=None,
            seq_lens=torch.tensor(prefix_lens, dtype=torch.int64),
        )
        calls = []
        with (
            patch.object(
                aiter_backend,
                "unified_attention",
                lambda **kw: calls.append(("unified", kw["causal"])),
                create=True,
            ),
            patch.object(
                aiter_backend,
                "unified_attention_3d_mtp_func",
                lambda **_kw: calls.append(("mtp", None)),
                create=True,
            ),
            patch.object(
                aiter_backend,
                "_muse_verify_attention",
                lambda *_a, **_kw: calls.append(("muse", None)) or True,
                create=True,
            ),
            patch.object(aiter_backend, "_muse_gfx95_like", lambda: True),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
        ):
            backend.forward_extend(
                torch.zeros(
                    bs * draft_num, num_q_heads, head_dim, dtype=torch.bfloat16
                ),
                None,
                None,
                layer,
                forward_batch,
                save_kv_cache=False,
            )
        return calls

    def test_encoder_only_verify_is_not_causal_and_skips_the_mtp_kernel(self):
        shapes = {
            "dspark": dict(
                num_q_heads=8,
                head_dim=64,
                kv_dtype=torch.bfloat16,
                prefix_lens=(37, 3000),
            ),
            "mtp": dict(
                num_q_heads=32,
                head_dim=256,
                kv_dtype=aiter_backend.fp8_dtype,
                prefix_lens=(600, 1500),
            ),
        }
        expected = {
            ("dspark", AttentionType.DECODER): [("unified", True)],
            ("dspark", AttentionType.ENCODER_ONLY): [("unified", False)],
            ("mtp", AttentionType.DECODER): [("mtp", None)],
            ("mtp", AttentionType.ENCODER_ONLY): [("unified", False)],
        }
        for (name, attn_type), calls in expected.items():
            with self.subTest(shape=name, attn_type=attn_type.name):
                self.assertEqual(self._verify(attn_type, **shapes[name]), calls)

    def test_muse_verify_kernels_serve_only_causal_layers(self):
        shape = dict(
            num_q_heads=8,
            head_dim=64,
            kv_dtype=torch.bfloat16,
            prefix_lens=(37, 3000),
            use_muse_verify=True,
        )
        self.assertEqual(self._verify(AttentionType.DECODER, **shape), [("muse", None)])
        self.assertEqual(
            self._verify(AttentionType.ENCODER_ONLY, **shape), [("unified", False)]
        )

    def test_encoder_only_sliding_window_verify_raises(self):
        """unified_attention takes no sliding window with causal=False, so it raises."""
        with self.assertRaisesRegex(ValueError, "no sliding window"):
            self._verify(
                AttentionType.ENCODER_ONLY,
                num_q_heads=8,
                head_dim=64,
                kv_dtype=torch.bfloat16,
                prefix_lens=(37, 3000),
                sliding_window_size=128,
            )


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
    backend._graph_reads_flat_kv_indices = True
    backend.use_sliding_window_kv_pool = False
    backend.use_muse_attention_paths = False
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


class TestUnifiedAttentionPaths(CustomTestCase):
    def _backend(
        self, *, arch="gfx950", model="muse_spark_text", draft_topk=1, **attrs
    ):
        backend = SimpleNamespace(
            use_mla=False,
            use_triton_unified_attention=True,
            use_sliding_window_kv_pool=True,
            kv_cache_is_vectorized_5d=False,
            topk=1,
            head_dim=64,
            num_head=16,
            num_kv_head=2,
            page_size=16,
            needs_cpu_seq_lens=True,
        )
        vars(backend).update(attrs)
        runner = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model))
        )
        with (
            patch.object(
                aiter_backend,
                "get_spec",
                return_value=SimpleNamespace(speculative_eagle_topk=draft_topk),
            ),
            patch.object(
                aiter_backend, "is_gfx95_supported", return_value=arch == "gfx950"
            ),
            patch.object(
                aiter_backend, "is_gfx1250_supported", return_value=arch == "gfx1250"
            ),
        ):
            aiter_backend.AiterAttnBackend._init_unified_attention_paths(
                backend, runner
            )
        return backend

    def test_verify_and_draft_use_configured_topk(self):
        for topk in (None, 1, 2):
            backend = self._backend(draft_topk=topk, page_size=1)
            self.assertEqual(backend._use_unified_draft_extend, topk != 2)
            self.assertEqual(backend._use_unified_verify, topk != 2)
            self.assertEqual(backend.use_muse_verify, topk != 2)
            self.assertEqual(backend.needs_cpu_seq_lens, topk == 2)
        self.assertFalse(self._backend(topk=2)._use_unified_verify)
        self.assertFalse(self._backend(use_mla=True)._use_unified_draft_extend)
        self.assertFalse(
            self._backend(kv_cache_is_vectorized_5d=True)._use_unified_draft_extend
        )

    def test_muse_tlx_requires_gfx950(self):
        with (
            envs.SGLANG_ROCM_MUSE_VERIFY_TLX.override(True),
            envs.SGLANG_ROCM_MUSE_EXTEND_TLX.override(True),
            envs.SGLANG_ROCM_MUSE_EXTEND_FP8_Q.override(True),
            patch.object(aiter_backend, "muse_extend_attention", object()),
            patch.object(aiter_backend, "muse_extend_tlx", object()),
        ):
            for arch in ("gfx950", "gfx1250"):
                backend = self._backend(arch=arch)
                self.assertEqual(backend.muse_verify_tlx, arch == "gfx950")
                self.assertEqual(backend.muse_extend_tlx, arch == "gfx950")
            self.assertFalse(self._backend(topk=2).muse_verify_tlx)
            with patch.object(aiter_backend, "muse_extend_tlx", None):
                self.assertFalse(self._backend().muse_extend_tlx)

    def test_muse_metadata(self):
        for arch in ("gfx950", "gfx1250"):
            backend = self._backend(arch=arch)
            self.assertTrue(backend._muse_ck_block_prefill)
            self.assertTrue(backend.use_muse_verify)
            self.assertFalse(backend.needs_cpu_seq_lens)
        self.assertFalse(self._backend(page_size=1)._muse_ck_block_prefill)
        for kwargs in (
            dict(arch="gfx942"),
            dict(model="gpt_oss"),
            dict(topk=2),
            dict(use_mla=True),
            dict(kv_cache_is_vectorized_5d=True),
            dict(head_dim=128),
            dict(num_head=8),
            dict(use_sliding_window_kv_pool=False),
            dict(use_triton_unified_attention=False),
        ):
            with self.subTest(**kwargs):
                backend = self._backend(**kwargs)
                self.assertFalse(backend.use_muse_verify)
                self.assertTrue(backend.needs_cpu_seq_lens)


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


class TestAiterDSparkDraftInit(CustomTestCase):
    """AiterAttnBackend wires a DSpark draft runner to unified verify, or rejects it."""

    def _draft(self, *, non_causal=True, **kwargs):
        with (
            patch(
                "sglang.srt.utils.aiter.aiter_unified_attention_supports_non_causal",
                return_value=non_causal,
            ),
            envs.SGLANG_USE_AITER_UNIFIED_ATTN.override(False),
        ):
            return init_mha_backend(
                "nhd", spec_algorithm=SpeculativeAlgorithm.DSPARK, **kwargs
            )

    def test_draft_runner_uses_unified_verify_without_flat_graph_indices(self):
        draft = self._draft()
        self.assertTrue(draft.use_triton_unified_attention)
        self.assertTrue(draft._use_unified_verify)
        self.assertFalse(draft._graph_reads_flat_kv_indices)
        with envs.SGLANG_USE_AITER_UNIFIED_ATTN.override(True):
            target = init_mha_backend("nhd")
        self.assertTrue(target._graph_reads_flat_kv_indices)

    def test_unsupported_draft_raises(self):
        for case in (dict(sliding_window_size=128), dict(non_causal=False)):
            with self.subTest(**case):
                with self.assertRaisesRegex(ValueError, "cannot run this DSpark draft"):
                    self._draft(**case)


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


if __name__ == "__main__":
    unittest.main()
