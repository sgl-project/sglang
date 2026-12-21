"""AITER backend on CPU: decode workspace, unified-verify metadata, DCP verify shard,
the deterministic MLA decode startup check."""

import functools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.plugin_kernels.amd.spec import ShapeKey, StepMetadata
from sglang.srt.environ import envs
from sglang.srt.layers.attention import aiter_backend
from sglang.srt.layers.dcp import layout as dcp_layout
from sglang.srt.layers.dcp import planner as dcp_planner
from sglang.srt.model_executor.forward_mode import ForwardMode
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
_UNIFORM_QO_INDPTR = [0, _DRAFT_TOKENS, 2 * _DRAFT_TOKENS]


def _rank0_shard_lens(kv_lens):
    # Tokens are dealt round-robin from rank 0, so rank 0 holds ceil(len / DCP).
    return ((kv_lens + _DCP_SIZE - 1) // _DCP_SIZE).tolist()


def _dcp_verify_backend(asm_cprr, **overrides):
    """An MLA backend at DCP8 rank 0, with the cuda graph buffers it allocates;
    ``overrides`` replace its fields before the allocation."""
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
    for name, value in overrides.items():
        setattr(backend, name, value)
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


def _unified_verify_backend(**overrides):
    """A non-MLA backend whose target verify reads the block page table."""
    return _dcp_verify_backend(
        asm_cprr=False,
        use_mla=False,
        dcp_world_size=1,
        decode_uses_page_table=True,
        _use_unified_verify=True,
        use_muse_attention_paths=True,
        use_muse_verify=True,
        **overrides,
    )


def _replay_verify(backend, seq_lens):
    backend._apply_cuda_graph_metadata(
        bs=_BATCH_SIZE,
        req_pool_indices=torch.arange(_BATCH_SIZE, dtype=torch.int32),
        seq_lens=seq_lens,
        seq_lens_sum=int(seq_lens.sum()),
        forward_mode=ForwardMode.TARGET_VERIFY,
        spec_info=None,
        seq_lens_cpu=None,
        verify_tokens_per_req=_DRAFT_TOKENS,
    )
    return backend.forward_metadata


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
        self.assertEqual(metadata.qo_indptr.tolist(), _UNIFORM_QO_INDPTR)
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


class TestAiterVerifyQueryIndptr(CustomTestCase):
    """A verify replay leaves its query indptr the uniform [0, t, 2t, ...]: the
    unified verify's page table builder fills it, as on the eager path, and every
    other verify fills it before planning."""

    def setUp(self):
        for name in (
            "scatter_req_to_token_to_page_table_kernel",
            "create_flashinfer_kv_indices_triton",
        ):
            patcher = patch.object(aiter_backend, name, _NoopKernel())
            patcher.start()
            self.addCleanup(patcher.stop)
        self.seq_lens = torch.tensor([5, 9], dtype=torch.int64)

    def test_unified_replay_takes_it_from_the_builder_alone(self):
        backend = _unified_verify_backend()
        backend.qo_indptr.fill_(-1)
        build = backend._build_verify_unified_metadata
        before_build = []

        def spy(*args, **kwargs):
            before_build.append(backend.qo_indptr.tolist())
            return build(*args, **kwargs)

        backend._build_verify_unified_metadata = spy
        metadata = _replay_verify(backend, self.seq_lens)
        self.assertEqual(metadata.qo_indptr.tolist(), _UNIFORM_QO_INDPTR)
        # Nothing wrote it ahead of the builder.
        self.assertEqual(before_build, [[-1] * (_BATCH_SIZE + 1)])

    def test_legacy_replay_fills_it(self):
        # Neither MLA nor unified: the extend-attention verify.
        backend = _dcp_verify_backend(
            asm_cprr=False,
            use_mla=False,
            dcp_world_size=1,
            _dspark_verify=True,
            mask_indptr=torch.zeros(_BATCH_SIZE + 1, dtype=torch.int32),
        )
        backend.qo_indptr.fill_(-1)
        metadata = _replay_verify(backend, self.seq_lens)
        self.assertEqual(metadata.qo_indptr.tolist(), _UNIFORM_QO_INDPTR)


class _RecordingKernel:
    """Keeps every launch's grid and arguments, a tensor as the memory it names
    and the values held there."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def seen(value):
            if isinstance(value, torch.Tensor):
                return value.data_ptr(), value.dtype, value.tolist()
            return value

        def launch(*args, **kwargs):
            self.launches.append(
                (
                    grid,
                    [seen(value) for value in args],
                    {name: seen(value) for name, value in kwargs.items()},
                )
            )

        return launch


class TestAiterVerifySideTables(CustomTestCase):
    """A graph replay builds only the unified verify's page tables at a graph key
    whose monokernel forward never reads its side tables; a capture and every
    other forward get the query indptr, key lengths and SWA write slots too."""

    def setUp(self):
        self.page_table_kernel = _RecordingKernel()
        for name, replacement in (
            ("scatter_req_to_token_to_page_table_kernel", self.page_table_kernel),
            ("create_flashinfer_kv_indices_triton", _NoopKernel()),
            # Imported with aiter, which a CPU host does not have.
            ("reset_verify_attn_plan_cache", lambda: None),
        ):
            patcher = patch.object(aiter_backend, name, replacement, create=True)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.rows = _BATCH_SIZE * _DRAFT_TOKENS

    def _backend(self, *, served_batch_size, unread, mode="target_verify", **fields):
        model = torch.nn.Module()
        served = ShapeKey(
            forward_mode=mode,
            batch_size=served_batch_size,
            tokens_per_request=_DRAFT_TOKENS if mode == "target_verify" else 1,
        )
        # what _install_forward leaves on the model
        model._monokernel_unread_metadata = (frozenset({served}), frozenset({unread}))
        fields.setdefault("_use_unified_verify", True)
        make = (
            _unified_verify_backend
            if fields.pop("_use_unified_verify")
            else functools.partial(
                _dcp_verify_backend,
                asm_cprr=False,
                use_mla=False,
                dcp_world_size=1,
                _dspark_verify=True,
                mask_indptr=torch.zeros(_BATCH_SIZE + 1, dtype=torch.int32),
            )
        )
        backend = make(
            use_sliding_window_kv_pool=True,
            swa_kv_pool=SimpleNamespace(full_to_swa_index_mapping=torch.arange(64)),
            swa_space=SimpleNamespace(ids=lambda ids: ids + 1000),
            # as AiterAttnBackend.__init__ binds it under --enable-amd-monokernel
            _verify_side_tables_unread=aiter_backend._bind_verify_side_tables_unread(
                model
            ),
            **fields,
        )
        backend.qo_indptr.fill_(-1)
        backend.cuda_graph_swa_out_cache_loc.fill_(-1)
        return backend

    def _batch(self, mode=ForwardMode.TARGET_VERIFY):
        rows = self.rows if mode == ForwardMode.TARGET_VERIFY else _BATCH_SIZE
        seq_lens = torch.tensor([5, 9], dtype=torch.int64)
        return SimpleNamespace(
            batch_size=_BATCH_SIZE,
            forward_mode=mode,
            input_ids=torch.zeros(rows, dtype=torch.int64),
            req_pool_indices=torch.arange(_BATCH_SIZE, dtype=torch.int32),
            seq_lens=seq_lens,
            seq_lens_cpu=None,
            seq_lens_sum=int(seq_lens.sum()),
            spec_info=None,
            out_cache_loc=torch.arange(rows, dtype=torch.int64),
        )

    def _assert_side_tables(self, backend, *, in_capture=False):
        metadata = backend.forward_metadata
        self.assertEqual(metadata.qo_indptr.tolist(), _UNIFORM_QO_INDPTR)
        # A capture binds the write slots zeroed; a replay fills them.
        self.assertEqual(
            metadata.swa_out_cache_loc.tolist(),
            [0] * self.rows if in_capture else list(range(1000, 1000 + self.rows)),
        )

    def test_a_served_key_that_never_reads_them_gets_the_page_tables_only(self):
        backend = self._backend(
            served_batch_size=_BATCH_SIZE, unread=StepMetadata.VERIFY_SIDE_TABLES
        )
        backend.init_forward_metadata_out_graph(self._batch())
        metadata = backend.forward_metadata
        self.assertEqual(len(self.page_table_kernel.launches), 1)
        self.assertEqual(
            metadata.kv_indices.data_ptr(), backend.cuda_graph_page_table.data_ptr()
        )
        self.assertEqual(
            metadata.swa_page_table.data_ptr(),
            backend.cuda_graph_swa_page_table.data_ptr(),
        )
        # Not built, and not handed to the forward either.
        self.assertEqual(backend.qo_indptr.tolist(), [-1] * (_BATCH_SIZE + 1))
        self.assertTrue(bool((backend.cuda_graph_swa_out_cache_loc == -1).all()))
        self.assertIsNone(metadata.qo_indptr)
        self.assertIsNone(metadata.verify_seqlen_k)
        self.assertIsNone(metadata.verify_seqlen_k_i32)
        self.assertIsNone(metadata.swa_out_cache_loc)

    def test_the_page_tables_are_built_alike_with_and_without_the_side_tables(self):
        backend = self._backend(
            served_batch_size=_BATCH_SIZE, unread=StepMetadata.VERIFY_SIDE_TABLES
        )
        batch = self._batch()
        backend.init_forward_metadata_out_graph(batch)
        self.assertIsNone(backend.forward_metadata.qo_indptr)
        # as AiterAttnBackend.__init__ leaves it without --enable-amd-monokernel
        backend._verify_side_tables_unread = None
        backend.init_forward_metadata_out_graph(batch)
        self._assert_side_tables(backend)
        # One launch a replay, of the same arguments: the tables cannot differ.
        launches = self.page_table_kernel.launches
        self.assertEqual(len(launches), 2)
        self.assertEqual(launches[0], launches[1])

    def test_every_other_unified_verify_gets_the_side_tables(self):
        for served_batch_size, unread, in_capture in (
            # Another graph key, or another metadata: the standard forward reads them.
            (1, StepMetadata.VERIFY_SIDE_TABLES, False),
            (_BATCH_SIZE, StepMetadata.PAGED_KV_INDICES, False),
            # A capture's warm-up may run the standard layers beside the monokernel's.
            (_BATCH_SIZE, StepMetadata.VERIFY_SIDE_TABLES, True),
        ):
            with self.subTest(
                served_batch_size=served_batch_size,
                unread=unread,
                in_capture=in_capture,
            ):
                backend = self._backend(
                    served_batch_size=served_batch_size, unread=unread
                )
                backend.init_forward_metadata_out_graph(
                    self._batch(), in_capture=in_capture
                )
                self._assert_side_tables(backend, in_capture=in_capture)
                metadata = backend.forward_metadata
                self.assertEqual(metadata.verify_seqlen_k.tolist(), [13, 17])
                self.assertEqual(metadata.verify_seqlen_k_i32.tolist(), [13, 17])

    def test_a_verify_off_the_unified_path_gets_them_at_a_served_key(self):
        # Its layers read the query indptr whatever the forward declares.
        backend = self._backend(
            served_batch_size=_BATCH_SIZE,
            unread=StepMetadata.VERIFY_SIDE_TABLES,
            _use_unified_verify=False,
        )
        backend.init_forward_metadata_out_graph(self._batch())
        self._assert_side_tables(backend)

    def test_a_decode_gets_its_write_slots_at_a_served_key(self):
        # The same spec serves plain decode keys; only a verify may skip.
        backend = self._backend(
            served_batch_size=_BATCH_SIZE,
            unread=StepMetadata.VERIFY_SIDE_TABLES,
            mode="decode",
        )
        applied = []

        def apply(**kwargs):
            applied.append(kwargs["verify_page_tables_only"])
            backend.forward_metadata = SimpleNamespace()

        backend._apply_cuda_graph_metadata = apply
        backend.init_forward_metadata_out_graph(self._batch(ForwardMode.DECODE))
        self.assertEqual(applied, [False])
        self.assertEqual(
            backend.forward_metadata.swa_out_cache_loc.tolist(),
            list(range(1000, 1000 + _BATCH_SIZE)),
        )

    def test_capturing_such_a_graph_drops_the_side_tables(self):
        """A captured layer that reads them would read another step's on replay;
        the capturing run hands it none, so it fails then. The warm-up runs
        before it, and every other graph, keep them."""
        for served_batch_size, capturing, dropped in (
            (_BATCH_SIZE, True, True),
            (_BATCH_SIZE, False, False),
            (1, True, False),
        ):
            with self.subTest(served_batch_size=served_batch_size, capturing=capturing):
                backend = self._backend(
                    served_batch_size=served_batch_size,
                    unread=StepMetadata.VERIFY_SIDE_TABLES,
                )
                batch = self._batch()
                backend.init_forward_metadata_out_graph(batch, in_capture=True)
                with patch.object(
                    torch.cuda, "is_current_stream_capturing", lambda: capturing
                ):
                    backend.init_forward_metadata_in_graph(batch)
                metadata = backend.forward_metadata
                for table in (
                    metadata.qo_indptr,
                    metadata.verify_seqlen_k,
                    metadata.verify_seqlen_k_i32,
                    metadata.swa_out_cache_loc,
                ):
                    self.assertEqual(table is None, dropped)
                self.assertIsNotNone(metadata.kv_indices)
                self.assertIsNotNone(metadata.swa_page_table)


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
