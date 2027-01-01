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


def _mla_backend():
    """An MLA backend on CPU without the model runner its constructor takes."""
    backend = aiter_backend.AiterAttnBackend.__new__(aiter_backend.AiterAttnBackend)
    backend.device = torch.device("cpu")
    backend.use_mla = True
    return backend


def _dcp_verify_backend(asm_cprr):
    """An MLA backend at DCP8 rank 0, with the cuda graph buffers it allocates."""
    backend = _mla_backend()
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


class TestAsmMlaDecodeSkipsTokenKvIndices(CustomTestCase):
    """The gfx1250 asm MLA decode reads its own page table, so eager and graph replay
    must both skip the token-level index build and leave its fields unset."""

    def _metadata(self, *, eager, asm):
        backend = _mla_backend()
        backend.use_sliding_window_kv_pool = False
        backend.decode_uses_page_table = False
        backend.dcp_world_size = 1
        backend.gfx1250_mla_asm_decode = asm
        backend._use_mla_decode_persist_metadata = lambda: False
        backend._uses_aiter_triton_mla_decode = lambda *_args: False
        backend._partitions_for_max_seq_len = lambda _max_len: None
        backend._get_kv_indices_scratch = lambda n, device: torch.zeros(
            n, dtype=torch.int32, device=device
        )
        page_table_builds = []
        backend._build_asm_mla_page_table = lambda *args: page_table_builds.append(args)
        backend.kv_indptr = torch.zeros(_BATCH_SIZE + 1, dtype=torch.int32)
        backend.qo_indptr_ = torch.zeros(_BATCH_SIZE + 1, dtype=torch.int32)
        backend.kv_last_page_len = torch.ones(_BATCH_SIZE, dtype=torch.int32)
        backend.cuda_graph_kv_last_page_len = backend.kv_last_page_len
        backend.cuda_graph_kv_indices = torch.zeros(16, dtype=torch.int32)
        backend.req_to_token = torch.zeros((_BATCH_SIZE, 8), dtype=torch.int32)
        seq_lens = torch.tensor([3, 5], dtype=torch.int32)
        batch = dict(
            req_pool_indices=torch.arange(_BATCH_SIZE, dtype=torch.int32),
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens,
            seq_lens_sum=8,
            forward_mode=ForwardMode.DECODE,
            spec_info=None,
        )
        with patch.object(
            aiter_backend, "create_flashinfer_kv_indices_triton", _NoopKernel()
        ):
            if eager:
                backend.init_forward_metadata(
                    SimpleNamespace(batch_size=_BATCH_SIZE, out_cache_loc=None, **batch)
                )
            else:
                backend._apply_cuda_graph_metadata(
                    bs=_BATCH_SIZE, verify_tokens_per_req=None, **batch
                )
        self.assertEqual(len(page_table_builds), int(asm))
        return backend.forward_metadata

    def test_eager_and_graph_agree(self):
        for eager in (True, False):
            with self.subTest(eager=eager):
                skipped = self._metadata(eager=eager, asm=True)
                self.assertIsNone(skipped.kv_indptr)
                self.assertIsNone(skipped.kv_indices)
                built = self._metadata(eager=eager, asm=False)
                self.assertEqual(built.kv_indptr.tolist(), [0, 3, 8])
                self.assertIsNotNone(built.kv_indices)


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
