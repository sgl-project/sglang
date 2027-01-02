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
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kernels.aiter_mla_prefill import init_mla_prefill_backend
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=2, stage="base-b", runner_config="1-gpu-small-amd")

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


class TestAiterPrefixChunkKvPacking(CustomTestCase):
    def test_fp8_packing_needs_ps_metadata_on_every_chunk(self):
        """A chunk without PS metadata runs on bf16 varlen, so one such chunk keeps every chunk's K/V bf16."""
        backend = init_mla_prefill_backend()
        k_nope = torch.randn(5, 2, 4, dtype=torch.bfloat16)
        # forward_mha passes one shared rope key per token for the hook to broadcast.
        k_pe = torch.randn(5, 1, 3, dtype=torch.bfloat16)
        v = torch.randn(5, 2, 4, dtype=torch.bfloat16)
        packed = (torch.empty(0), torch.empty(0))
        for metadatas, fp8 in (([object(), None], False), ([object(), object()], True)):
            with self.subTest(metadatas=metadatas):
                backend.forward_metadata = SimpleNamespace(
                    chunked_prefix_ps_metadatas=metadatas
                )
                with patch.object(
                    aiter_backend, "mla_kv_pack_quantize_fp8", return_value=packed
                ) as pack_fp8:
                    k, packed_v = backend.pack_prefix_chunk_kv(k_nope, k_pe, v)
                self.assertEqual(pack_fp8.called, fp8)
                if fp8:
                    self.assertIs(k, packed[0])
                    self.assertIs(packed_v, packed[1])
                else:
                    self.assertTrue(
                        torch.equal(
                            k, torch.cat([k_nope, k_pe.expand(-1, 2, -1)], dim=-1)
                        )
                    )
                    self.assertIs(packed_v, v)


class TestAiterExtendedMlaFp8PrefillModels(CustomTestCase):
    def test_kimi_k3_only(self):
        """Only Kimi-K3 takes the extended asm fp8 prefill paths;
        Kimi-K3.1 (DSA layers) and other MLA models keep the default ones."""
        for arch in (
            "KimiK3ForConditionalGeneration",
            "KimiK31ForConditionalGeneration",
            "KimiK3LinearForCausalLM",
        ):
            with self.subTest(arch=arch):
                self.assertTrue(
                    aiter_backend._uses_extended_mla_fp8_prefill(
                        SimpleNamespace(architectures=[arch])
                    )
                )
        for arch in ("KimiK31ForConditionalGeneration", "KimiK3LinearForCausalLM"):
            with self.subTest(arch=arch, index_topk=2048):
                self.assertFalse(
                    aiter_backend._uses_extended_mla_fp8_prefill(
                        SimpleNamespace(architectures=[arch], index_topk=2048)
                    )
                )
        self.assertFalse(
            aiter_backend._uses_extended_mla_fp8_prefill(
                SimpleNamespace(architectures=["DeepseekV3ForCausalLM"])
            )
        )


class TestAiterExtendedMlaFp8PrefillHeads(CustomTestCase):
    def test_head_count_follows_the_aiter_probe_on_the_extended_paths(self):
        """12 heads run natively only when AITER reports the instance and the paths are extended;
        otherwise they pad up to the static table's 16."""
        backend = init_mla_prefill_backend()
        for supported, extended, expected in (
            (True, True, 12),
            (False, True, 16),
            (True, False, 16),
        ):
            with self.subTest(supported=supported, extended=extended):
                with patch.object(
                    aiter_backend,
                    "_aiter_has_mla_reduce_v1_instance",
                    return_value=supported,
                ):
                    num_head = backend.check_fp8_prefill_num_head(
                        num_head=12, num_kv_head=12, v_head_dim=128, ask_aiter=extended
                    )
                self.assertEqual(num_head, expected)

    def test_probe_maps_only_a_missing_api_to_false(self):
        """A failure inside mla_reduce_v1_supports must surface, not read as an unsupported shape."""
        probe = aiter_backend._aiter_has_mla_reduce_v1_instance

        def failing_supports(**_kwargs):
            raise AttributeError("probe failed")

        without_api = SimpleNamespace()
        failing_api = SimpleNamespace(mla_reduce_v1_supports=failing_supports)
        probe.cache_clear()
        try:
            with patch.dict("sys.modules", {"aiter.ops.attention": without_api}):
                self.assertFalse(probe(num_head=12, head_dim=128))
            probe.cache_clear()
            with patch.dict("sys.modules", {"aiter.ops.attention": failing_api}):
                with self.assertRaises(AttributeError):
                    probe(num_head=12, head_dim=128)
        finally:
            probe.cache_clear()


class TestAiterKeylessPrefixChunkMetadata(CustomTestCase):
    def _chunk_metadatas(self, *, chunk_lens, extended):
        extend_lens = [3, 2, 4]
        backend = init_mla_prefill_backend(extended=extended)
        backend.forward_metadata = SimpleNamespace(
            qo_indptr=torch.tensor([0, 3, 5, 9], dtype=torch.int32),
            max_q_len=max(extend_lens),
            chunked_prefix_ps_metadatas=None,
        )
        # The PS planner is AITER's; record what the backend asks it to plan.
        backend._build_prefill_ps_metadata = lambda **kwargs: kwargs
        batch = SimpleNamespace(
            extend_seq_lens_cpu=extend_lens,
            num_prefix_chunks=2,
            prefix_chunk_seq_lens_cpu=[
                torch.tensor(chunk_lens, dtype=torch.int32),
                torch.zeros(3, dtype=torch.int32),
            ],
            prefix_chunk_has_zero_kv=[True, True],
        )
        backend.init_mha_chunk_metadata(batch, disable_flashinfer_ragged=True)
        return backend.forward_metadata.chunked_prefix_ps_metadatas

    def test_keyed_requests_of_a_mixed_chunk_get_ps_metadata(self):
        """A chunk mixing keyed and keyless requests plans only the keyed ones;
        a chunk without keys stays on bf16 varlen (None)."""
        for chunk_lens, rows, kv_lens, q_indptr in (
            ([5, 0, 6], [0, 1, 2, 5, 6, 7, 8], [5, 6], [0, 3, 7]),
            ([0, 5, 6], slice(3, 9), [5, 6], [0, 2, 6]),
        ):
            with self.subTest(chunk_lens=chunk_lens):
                mixed, keyless = self._chunk_metadatas(
                    chunk_lens=chunk_lens, extended=True
                )
                self.assertIsNone(keyless)
                self.assertEqual(mixed["qo_indptr_cpu"].tolist(), q_indptr)
                self.assertEqual(mixed["kv_lens_cpu"].tolist(), kv_lens)
                self.assertEqual(mixed["kv_indptr_cpu"].tolist(), [0, 5, 11])
                self.assertEqual(mixed["num_kv_tokens"], 11)
                self.assertFalse(mixed["is_causal"])
                self.assertTrue(mixed["need_lse"])
                if isinstance(rows, slice):
                    self.assertEqual(mixed["active_q_rows"], rows)
                else:
                    self.assertEqual(mixed["active_q_rows"].tolist(), rows)
                # Without the extended paths the mixed chunk stays on bf16 varlen too.
                self.assertEqual(
                    self._chunk_metadatas(chunk_lens=chunk_lens, extended=False),
                    [None, None],
                )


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
