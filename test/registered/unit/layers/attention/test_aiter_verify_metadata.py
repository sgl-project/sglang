"""AITER backend on CPU: decode workspace, unified-verify metadata, DCP verify shard."""

import unittest
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch

import torch

from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
from sglang.srt.environ import envs
from sglang.srt.layers.attention import (
    aiter_backend,
    aiter_mla_gluon,
    aiter_triton_mla,
)
from sglang.srt.layers.dcp import layout as dcp_layout
from sglang.srt.layers.dcp import planner as dcp_planner
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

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


_TORCH_EMPTY = torch.empty


def _host_empty(*args, device=None, **kwargs):
    # The PS buffer allocator pins device="cuda"; these CPU tests keep its buffers on the host.
    return _TORCH_EMPTY(*args, device="cpu" if device == "cuda" else device, **kwargs)


def _static_fp8_quant(x, scale):
    # Stands in for aiter's static quant; its saturation is aiter's contract.
    return (x.float() / scale).to(fp8_dtype), scale


class TestFp8QAsmVerifyMetadataModes(CustomTestCase):
    """With SGLANG_AITER_MLA_PERSIST=0 the module modes are off,
    so the opt-in's verify metadata must be planned with the modes its launch passes."""

    def _opt_in_backend(self, use_mla_auto_kv_splits):
        backend = _dcp_verify_backend(asm_cprr=False)
        # Run SGLang's own planners; only the aiter calls under them are stubbed.
        del backend.make_mla_decode_meta_data_buffer, backend.make_mla_meta_data
        backend.dcp_world_size = 1
        backend.cprr_kernel_heads = 0
        backend.use_mla_fp8_q_asm = True
        backend.use_mla_auto_kv_splits = use_mla_auto_kv_splits
        # Init sets these: aiter plans the split count (-1) with auto KV splits, else caps it at 32.
        backend.max_split_per_batch = -1 if use_mla_auto_kv_splits else 32
        backend.fix_max_split_per_batch = backend.max_split_per_batch
        backend.mla_kernel_num_head_padded = 16
        backend.kv_cache_dtype = fp8_dtype
        backend.attn_dp_enabled = False
        return backend

    def _planned_modes(self, use_mla_auto_kv_splits, *, eager):
        sized, planned = [], []

        def metadata_info(*_args, **kwargs):
            sized.append(
                (
                    kwargs["fast_mode"],
                    kwargs["intra_batch_mode"],
                    kwargs["num_kv_splits"],
                )
            )
            return ((1, torch.int32),) * 6

        def metadata(*_args, **kwargs):
            planned.append(
                (
                    kwargs["fast_mode"],
                    kwargs["intra_batch_mode"],
                    kwargs["max_split_per_batch"],
                )
            )

        backend = self._opt_in_backend(use_mla_auto_kv_splits)
        with (
            patch.object(
                aiter_backend, "create_flashinfer_kv_indices_triton", _NoopKernel()
            ),
            patch.object(
                aiter_backend, "get_mla_metadata_info_v1", metadata_info, create=True
            ),
            patch.object(aiter_backend, "get_mla_metadata_v1", metadata, create=True),
            patch.object(
                aiter_backend, "reset_verify_attn_plan_cache", lambda: None, create=True
            ),
            patch.object(torch, "empty", _host_empty),
            patch.object(aiter_backend, "_use_mla_ps_kernel", False),
            patch.object(aiter_backend, "fast_mode", False),
            patch.object(aiter_backend, "intra_batch_mode", False),
        ):
            if eager:
                backend.kv_last_page_len = torch.ones(_BATCH_SIZE, dtype=torch.int32)
                backend._kv_indices_scratch = None
                backend.init_forward_metadata(
                    SimpleNamespace(
                        forward_mode=ForwardMode.TARGET_VERIFY,
                        batch_size=_BATCH_SIZE,
                        spec_info=SimpleNamespace(draft_token_num=_DRAFT_TOKENS),
                        input_ids=torch.zeros(
                            _BATCH_SIZE * _DRAFT_TOKENS, dtype=torch.int64
                        ),
                        seq_lens=_DCP_SEQ_LENS.clone(),
                        seq_lens_sum=int(_DCP_SEQ_LENS.sum()),
                        seq_lens_cpu=_DCP_SEQ_LENS,
                        req_pool_indices=torch.arange(_BATCH_SIZE, dtype=torch.int32),
                        out_cache_loc=None,
                    )
                )
            else:
                backend.init_cuda_graph_state(
                    max_bs=_BATCH_SIZE, max_num_tokens=_BATCH_SIZE * _DRAFT_TOKENS
                )
                backend._apply_cuda_graph_metadata(
                    bs=_BATCH_SIZE,
                    req_pool_indices=torch.arange(_BATCH_SIZE, dtype=torch.int32),
                    seq_lens=_DCP_SEQ_LENS.clone(),
                    seq_lens_sum=int(_DCP_SEQ_LENS.sum()),
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    spec_info=None,
                    seq_lens_cpu=None,
                    verify_tokens_per_req=_DRAFT_TOKENS,
                )
        return sized, planned, backend._mla_decode_metadata_modes()

    def test_verify_metadata_is_planned_with_the_launch_modes(self):
        """Eager and CUDA-graph verify plan aiter's work schedule with the launch modes and split cap (-1 for auto)."""
        for eager in (False, True):
            for auto_kv_splits, modes, split_cap in (
                (False, (False, True), 32),
                (True, (True, False), -1),
            ):
                with self.subTest(eager=eager, use_mla_auto_kv_splits=auto_kv_splits):
                    sized, planned, launch_modes = self._planned_modes(
                        auto_kv_splits, eager=eager
                    )
                    self.assertEqual(launch_modes, modes)
                    self.assertEqual(sized, [(*modes, split_cap)])
                    self.assertEqual(planned, [(*modes, split_cap)])
        # Control: under PERSIST=0 the opt-in's split cap must not reach draft extend.
        with self.subTest(control="draft extend"):
            results = []
            for opt_in in (True, False):
                draft_planned = []
                backend = self._opt_in_backend(use_mla_auto_kv_splits=False)
                backend.use_mla_fp8_q_asm = opt_in
                # Init leaves the cap unset under PERSIST=0 unless the opt-in takes the route.
                backend.max_split_per_batch = 32 if opt_in else None
                backend.topk = 1
                backend.kv_last_page_len = torch.ones(_BATCH_SIZE, dtype=torch.int32)
                backend._kv_indices_scratch = None
                with (
                    patch.object(
                        aiter_backend,
                        "create_flashinfer_kv_indices_triton",
                        _NoopKernel(),
                    ),
                    patch.object(
                        aiter_backend,
                        "get_mla_metadata_v1",
                        lambda *_a, **k: draft_planned.append(k),
                        create=True,
                    ),
                    patch.object(
                        aiter_backend,
                        "reset_verify_attn_plan_cache",
                        lambda: None,
                        create=True,
                    ),
                    patch.object(aiter_backend, "_use_mla_ps_kernel", False),
                ):
                    backend.init_forward_metadata(
                        SimpleNamespace(
                            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
                            batch_size=_BATCH_SIZE,
                            spec_info=None,
                            seq_lens=_DCP_SEQ_LENS.clone(),
                            seq_lens_sum=int(_DCP_SEQ_LENS.sum()),
                            seq_lens_cpu=_DCP_SEQ_LENS,
                            req_pool_indices=torch.arange(
                                _BATCH_SIZE, dtype=torch.int32
                            ),
                            extend_seq_lens=None,
                            extend_seq_lens_cpu=None,
                            out_cache_loc=None,
                        )
                    )
                metadata = backend.forward_metadata
                self.assertEqual(draft_planned, [])
                results.append(
                    (
                        metadata.work_metadata,
                        metadata.num_kv_splits,
                        metadata.max_q_len,
                        metadata.qo_indptr.tolist(),
                    )
                )
            self.assertEqual(results[0], results[1])

    def test_graph_verify_rejects_a_window_other_than_the_selected_one(self):
        """CUDA-graph verify plans with the selected window,
        so a mismatched or non-divisible token count, or another declared window, must raise."""
        backend = _dcp_verify_backend(asm_cprr=False)
        backend.dcp_world_size = 1
        backend.use_mla_fp8_q_asm = True
        for num_tokens, draft_token_num, got in (
            (_BATCH_SIZE * 4, None, "got 8 tokens for 2 requests"),
            (_BATCH_SIZE * _DRAFT_TOKENS + 1, None, "got 17 tokens for 2 requests"),
            (_BATCH_SIZE * _DRAFT_TOKENS, 4, "got a declared 4-token window"),
        ):
            with (
                self.subTest(num_tokens=num_tokens, draft_token_num=draft_token_num),
                patch.object(
                    aiter_backend,
                    "reset_verify_attn_plan_cache",
                    lambda: None,
                    create=True,
                ),
                self.assertRaisesRegex(ValueError, f"8-token verify window, {got}"),
            ):
                backend.init_forward_metadata_out_graph(
                    SimpleNamespace(
                        forward_mode=ForwardMode.TARGET_VERIFY,
                        batch_size=_BATCH_SIZE,
                        input_ids=torch.zeros(num_tokens, dtype=torch.int64),
                        seq_lens_cpu=_DCP_SEQ_LENS,
                        spec_info=(
                            None
                            if draft_token_num is None
                            else SimpleNamespace(draft_token_num=draft_token_num)
                        ),
                    )
                )
        with (
            self.subTest(control="the selected window"),
            patch.object(
                aiter_backend, "reset_verify_attn_plan_cache", lambda: None, create=True
            ),
            patch.object(
                aiter_backend, "create_flashinfer_kv_indices_triton", _NoopKernel()
            ),
        ):
            backend.init_forward_metadata_out_graph(
                SimpleNamespace(
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    batch_size=_BATCH_SIZE,
                    input_ids=torch.zeros(
                        _BATCH_SIZE * _DRAFT_TOKENS, dtype=torch.int64
                    ),
                    req_pool_indices=torch.arange(_BATCH_SIZE, dtype=torch.int32),
                    seq_lens=_DCP_SEQ_LENS.clone(),
                    seq_lens_sum=int(_DCP_SEQ_LENS.sum()),
                    seq_lens_cpu=_DCP_SEQ_LENS,
                    spec_info=None,
                    out_cache_loc=None,
                )
            )

    def test_eager_verify_rejects_a_window_other_than_the_selected_one(self):
        """The route was selected for one verify window (2-4 tokens are wrong on current aiter);
        a mismatched declared window or token count must raise, even under python -O."""
        backend = _dcp_verify_backend(asm_cprr=False)
        backend.use_mla_fp8_q_asm = True
        backend.num_draft_tokens = 8
        for draft_token_num, num_tokens, got in (
            (4, 2 * 4, "got a declared 4-token window"),
            (8, 2 * 8 + 1, "got 17 tokens for 2 requests"),
        ):
            with (
                self.subTest(draft_token_num=draft_token_num, num_tokens=num_tokens),
                patch.object(
                    aiter_backend,
                    "reset_verify_attn_plan_cache",
                    lambda: None,
                    create=True,
                ),
                self.assertRaisesRegex(ValueError, f"8-token verify window, {got}"),
            ):
                backend.init_forward_metadata(
                    SimpleNamespace(
                        forward_mode=ForwardMode.TARGET_VERIFY,
                        batch_size=_BATCH_SIZE,
                        spec_info=SimpleNamespace(draft_token_num=draft_token_num),
                        input_ids=torch.zeros(num_tokens, dtype=torch.int64),
                        seq_lens_cpu=_DCP_SEQ_LENS,
                        out_cache_loc=None,
                    )
                )


def _layer(num_head=12, qk_head_dim=576, v_head_dim=512):
    layer = mock.Mock()
    layer.tp_q_head_num = num_head
    layer.qk_head_dim = qk_head_dim
    layer.v_head_dim = v_head_dim
    layer.scaling = 0.125
    layer.logit_cap = 0.0
    layer.layer_id = 0
    return layer


class TestFp8QAsmDecodeBackendResolution(CustomTestCase):
    def test_asm_fp8q_resolves_to_asm_and_unknown_values_still_raise(self):
        for value in ("asm_fp8q", "ASM_FP8Q"):
            for gfx1250 in (True, False):
                with self.subTest(value=value, gfx1250=gfx1250):
                    with mock.patch.object(
                        aiter_triton_mla, "is_gfx1250_supported", return_value=gfx1250
                    ):
                        self.assertEqual(
                            aiter_triton_mla.resolve_aiter_mla_decode_backend(
                                value,
                                use_mla=True,
                                input_dtype=torch.bfloat16,
                                dcp_world_size=1,
                                qk_rope_head_dim=64,
                            ),
                            "asm",
                        )
        with (
            mock.patch.object(
                aiter_triton_mla, "is_gfx1250_supported", return_value=True
            ),
            self.assertRaises(ValueError),
        ):
            aiter_triton_mla.resolve_aiter_mla_decode_backend(
                "bogus",
                use_mla=True,
                input_dtype=torch.bfloat16,
                dcp_world_size=1,
                qk_rope_head_dim=64,
            )


class TestFp8QAsmSelection(CustomTestCase):
    def _skip_reason(self, **overrides):
        from sglang.srt.layers.attention.aiter_backend import (
            _fp8_q_asm_mla_skip_reason,
        )

        kwargs = dict(
            gfx950=True,
            zero_padded_h12_fp8=True,
            verify_backend="asm",
            dcp_world_size=1,
            is_draft_worker=False,
            verify_qlen=1,
        )
        kwargs.update(overrides)
        return _fp8_q_asm_mla_skip_reason(**kwargs)

    def test_backend_feeds_its_draft_window_to_the_gate(self):
        """Without speculative decoding (None) the route sees a 1-token decode;
        an explicit 0-token window is refused, not read as 1."""
        be = aiter_backend.AiterAttnBackend.__new__(aiter_backend.AiterAttnBackend)
        be.head_pad_mode = "zero"
        be.num_head = 12
        be.kv_cache_dtype = fp8_dtype
        be.mla_verify_backend = "asm"
        be.dcp_world_size = 1
        with mock.patch.object(aiter_backend, "_is_gfx950", return_value=True):
            for num_draft_tokens, selected in ((None, True), (8, True), (0, False)):
                with self.subTest(num_draft_tokens=num_draft_tokens):
                    be.num_draft_tokens = num_draft_tokens
                    skip_reason = be._mla_fp8_q_asm_skip_reason(is_draft_worker=False)
                    self.assertEqual(skip_reason is None, selected)

    def test_decode_and_folded_windows_are_selected(self):
        for qlen in (1, 5, 6, 7, 8):
            with self.subTest(qlen=qlen):
                self.assertIsNone(self._skip_reason(verify_qlen=qlen))

    def test_refuses_broken_2_to_4_token_windows(self):
        """2-4 token windows give wrong output on the fp8-query kernel, so they must keep asm."""
        for qlen in (2, 3, 4):
            with self.subTest(qlen=qlen):
                self.assertIn("ROCm/aiter#7007", self._skip_reason(verify_qlen=qlen))

    def test_refuses_windows_beyond_the_fold(self):
        for qlen in (0, 9, 16):
            with self.subTest(qlen=qlen):
                self.assertIsNotNone(self._skip_reason(verify_qlen=qlen))

    def test_requires_gfx950_h12_zero_pad_fp8(self):
        self.assertIsNotNone(self._skip_reason(gfx950=False))
        self.assertIsNotNone(self._skip_reason(zero_padded_h12_fp8=False))

    def test_requires_asm_verify(self):
        self.assertIsNotNone(self._skip_reason(verify_backend="gluon"))

    def test_dcp_keeps_its_own_route(self):
        self.assertIsNotNone(self._skip_reason(dcp_world_size=2))

    def test_draft_worker_keeps_the_module_route(self):
        self.assertIsNotNone(self._skip_reason(is_draft_worker=True))


class TestZeroPaddedH12Fp8Shape(CustomTestCase):
    def test_only_twelve_zero_padded_heads_over_fp8(self):
        self.assertTrue(
            aiter_mla_gluon.is_zero_padded_h12_fp8_mla(
                head_pad_mode="zero", num_head=12, kv_cache_dtype=fp8_dtype
            )
        )
        for kwargs in (
            dict(head_pad_mode="zero", num_head=8, kv_cache_dtype=fp8_dtype),
            dict(head_pad_mode="zero", num_head=16, kv_cache_dtype=fp8_dtype),
            dict(head_pad_mode="repeat", num_head=12, kv_cache_dtype=fp8_dtype),
            dict(head_pad_mode="none", num_head=12, kv_cache_dtype=fp8_dtype),
            dict(head_pad_mode="zero", num_head=12, kv_cache_dtype=torch.bfloat16),
        ):
            with self.subTest(**kwargs):
                self.assertFalse(aiter_mla_gluon.is_zero_padded_h12_fp8_mla(**kwargs))


class TestIsGfx950(CustomTestCase):
    """The fp8-Q ASM route is gfx950 only: an exact arch match, not a gfx95 prefix."""

    def _is_gfx950(self, hip):
        from sglang.srt.layers.attention import aiter_backend

        aiter_backend._is_gfx950.cache_clear()
        try:
            with mock.patch(
                "sglang.kernels.arch.current_arch",
                return_value=mock.Mock(hip=hip),
            ):
                return aiter_backend._is_gfx950()
        finally:
            aiter_backend._is_gfx950.cache_clear()

    def test_exact_arch(self):
        self.assertTrue(self._is_gfx950(mock.Mock(gcn_arch="gfx950")))
        for arch in ("gfx942", "gfx951", "gfx9500", "gfx1250"):
            with self.subTest(arch=arch):
                self.assertFalse(self._is_gfx950(mock.Mock(gcn_arch=arch)))

    def test_false_off_hip(self):
        self.assertFalse(self._is_gfx950(None))


class TestFp8QAsmPersistScope(CustomTestCase):
    """SGLANG_AITER_MLA_DECODE_BACKEND=asm_fp8q must not turn persistence on for the process.
    Under SGLANG_AITER_MLA_PERSIST=0, other backends and the module defaults stay off."""

    def _build(self, *, num_draft_tokens, is_draft_worker=False, gfx950=True):
        from types import SimpleNamespace

        from sglang.srt.configs.model_config import AttentionArch
        from sglang.srt.layers.attention import aiter_backend
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        model_config = SimpleNamespace(
            dtype=torch.bfloat16,
            is_multimodal=False,
            num_attention_heads=12,
            head_dim=576,
            get_num_kv_heads=lambda tp_size: 1,
            attention_arch=AttentionArch.MLA,
            v_head_dim=512,
            qk_rope_head_dim=64,
            hf_config=SimpleNamespace(model_type="kimi_k3"),
            context_len=4096,
        )
        kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(sub_pool=lambda kind: None),
            requires_physical_write_loc=False,
        )
        model_runner = SimpleNamespace(
            model_config=model_config,
            device="cpu",
            kv_cache_dtype=fp8_dtype,
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.zeros(4, 4096, dtype=torch.int32),
                size=4,
                row_width=4096,
            ),
            token_to_kv_pool=kv_pool,
            token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: kv_pool),
            is_draft_worker=is_draft_worker,
            spec_algorithm=SpeculativeAlgorithm.DSPARK,
            runner_ids=None,
            decode_attention_backend_str="aiter",
        )
        with (
            get_context().override_server_args(
                page_size=128,
                speculative_algorithm="DSPARK",
                speculative_num_draft_tokens=num_draft_tokens,
                speculative_num_steps=1,
                speculative_attention_mode="decode",
            ),
            mock.patch.object(aiter_backend, "_is_gfx950", return_value=gfx950),
            mock.patch.object(aiter_backend, "is_gfx95_supported", return_value=True),
            mock.patch.object(aiter_mla_gluon, "_gluon_fn", return_value=object()),
            mock.patch.object(aiter_backend, "log_mla_gluon_capability"),
        ):
            return aiter_backend.AiterAttnBackend(model_runner, skip_prefill=True)

    def test_opt_in_is_scoped_to_the_eligible_instance(self):
        from sglang.srt.layers.attention import aiter_backend

        with (
            envs.SGLANG_AITER_MLA_DECODE_BACKEND.override("asm_fp8q"),
            envs.SGLANG_AITER_MLA_VERIFY_BACKEND.override("asm"),
            envs.SGLANG_AITER_MLA_AUTO_KV_SPLITS.override(False),
            mock.patch.object(aiter_backend, "_use_mla_ps_kernel", False),
            mock.patch.object(aiter_backend, "fast_mode", False),
            mock.patch.object(aiter_backend, "intra_batch_mode", False),
        ):
            # DSpark block 7: an eight-token verify window takes the opt-in.
            eligible = self._build(num_draft_tokens=8)
            # DSpark block 3: a four-token window keeps PERSIST=0 routing.
            other = self._build(num_draft_tokens=4)
            # A draft model's backend keeps PERSIST=0 routing at any window.
            draft = self._build(num_draft_tokens=8, is_draft_worker=True)

            self.assertFalse(aiter_backend._use_mla_ps_kernel)
            self.assertFalse(aiter_backend.fast_mode)
            self.assertFalse(aiter_backend.intra_batch_mode)
            self.assertTrue(eligible.use_mla_fp8_q_asm)
            self.assertTrue(eligible._use_mla_decode_persist_metadata())
            # Same schedule PERSIST=1 builds, not the non-persistent defaults.
            self.assertEqual(eligible._mla_decode_metadata_modes(), (False, True))
            self.assertEqual(eligible.max_split_per_batch, 32)
            self.assertFalse(other.use_mla_fp8_q_asm)
            self.assertFalse(other._use_mla_decode_persist_metadata())
            self.assertIsNone(other.max_split_per_batch)
            self.assertFalse(draft.use_mla_fp8_q_asm)
            self.assertFalse(draft._use_mla_decode_persist_metadata())

    def test_route_needs_asm_fp8q_on_gfx950(self):
        from sglang.srt.layers.attention import aiter_backend

        with (
            envs.SGLANG_AITER_MLA_VERIFY_BACKEND.override("asm"),
            envs.SGLANG_AITER_MLA_AUTO_KV_SPLITS.override(False),
            mock.patch.object(aiter_backend, "_use_mla_ps_kernel", False),
            mock.patch.object(aiter_backend, "fast_mode", False),
            mock.patch.object(aiter_backend, "intra_batch_mode", False),
        ):
            with envs.SGLANG_AITER_MLA_DECODE_BACKEND.override("asm"):
                plain_asm = self._build(num_draft_tokens=8)
            with envs.SGLANG_AITER_MLA_DECODE_BACKEND.override("asm_fp8q"):
                other_arch = self._build(num_draft_tokens=8, gfx950=False)

            self.assertFalse(plain_asm.use_mla_fp8_q_asm)
            self.assertFalse(other_arch.use_mla_fp8_q_asm)
            # asm_fp8q that does not take the route behaves as asm.
            self.assertEqual(other_arch.mla_decode_backend, "asm")
            self.assertFalse(other_arch._use_mla_decode_persist_metadata())

    def test_persist_auto_splits_still_set_the_module_modes(self):
        """Under PERSIST=1 with auto KV splits, draft extend reads the module modes,
        with a split cap of -1; the opt-in must not keep them on the non-auto schedule."""
        from sglang.srt.layers.attention import aiter_backend

        with (
            envs.SGLANG_AITER_MLA_DECODE_BACKEND.override("asm_fp8q"),
            envs.SGLANG_AITER_MLA_VERIFY_BACKEND.override("asm"),
            envs.SGLANG_AITER_MLA_AUTO_KV_SPLITS.override(True),
            mock.patch.object(aiter_backend, "_use_mla_ps_kernel", True),
            mock.patch.object(aiter_backend, "fast_mode", False),
            mock.patch.object(aiter_backend, "intra_batch_mode", True),
        ):
            eligible = self._build(num_draft_tokens=8)

            self.assertTrue(eligible.use_mla_fp8_q_asm)
            self.assertEqual(eligible.max_split_per_batch, -1)
            self.assertTrue(aiter_backend.fast_mode)
            self.assertFalse(aiter_backend.intra_batch_mode)
            self.assertEqual(eligible._mla_decode_metadata_modes(), (True, False))

    def test_persist_off_auto_splits_leave_the_module_modes_alone(self):
        from sglang.srt.layers.attention import aiter_backend

        with (
            envs.SGLANG_AITER_MLA_DECODE_BACKEND.override("asm_fp8q"),
            envs.SGLANG_AITER_MLA_VERIFY_BACKEND.override("asm"),
            envs.SGLANG_AITER_MLA_AUTO_KV_SPLITS.override(True),
            mock.patch.object(aiter_backend, "_use_mla_ps_kernel", False),
            mock.patch.object(aiter_backend, "fast_mode", False),
            mock.patch.object(aiter_backend, "intra_batch_mode", False),
        ):
            eligible = self._build(num_draft_tokens=8)

            self.assertTrue(eligible.use_mla_fp8_q_asm)
            self.assertEqual(eligible.max_split_per_batch, -1)
            # Draft extend reads these under PERSIST=0, so they stay off.
            self.assertFalse(aiter_backend.fast_mode)
            self.assertFalse(aiter_backend.intra_batch_mode)
            self.assertEqual(eligible._mla_decode_metadata_modes(), (True, False))


class TestFp8QAsmLaunchMatchesPlan(CustomTestCase):
    """The opt-in launches with an fp8 query and the schedule its metadata was planned with.
    The default route launches with the module intra_batch_mode and the caller's split count."""

    def _launch(
        self,
        *,
        verify,
        auto_kv_splits,
        fp8_q_asm=True,
        launch_has_fast_mode=True,
        draft_extend_run_graph=None,
        module_persist=None,
    ):
        from sglang.srt.layers.attention import aiter_backend
        from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend

        draft_extend = draft_extend_run_graph is not None
        qlen = 4 if draft_extend else 8 if verify else 1
        be = AiterAttnBackend.__new__(AiterAttnBackend)
        be.use_mla = True
        be.num_head = 12
        be.head_pad_mode = "zero"
        be.kv_cache_dtype = fp8_dtype
        be.num_head_padded = 16
        be.mla_kernel_num_head_padded = 16
        be.input_dtype = torch.bfloat16
        be.q_scale = torch.tensor([1.0])
        be.dcp_world_size = 1
        be.use_mla_dcp_asm = False
        be.use_mla_fp8_q_asm = fp8_q_asm
        be.use_mla_auto_kv_splits = auto_kv_splits
        be.mla_decode_backend = "asm"
        be.mla_verify_backend = "asm"
        be.k_scale = be.v_scale = torch.tensor([1.0])
        layer_kv = mock.Mock()
        kv = torch.zeros(8, 1, 576, dtype=fp8_dtype)
        # Row 0 holds a nonzero sentinel, as CUDA-graph padding tokens can leave there.
        kv[0] = 1.0
        layer_kv.key.return_value = kv
        layer_kv.value.return_value = torch.zeros(8, 1, 512, dtype=fp8_dtype)
        be.token_to_kv_pool = mock.Mock()
        be.token_to_kv_pool.layer_router.read.return_value = layer_kv
        # make_mla_meta_data takes -1 as the auto split cap.
        be.forward_metadata = mock.Mock(
            max_q_len=qlen,
            num_kv_splits=-1 if auto_kv_splits else 32,
            qo_indptr=torch.tensor([0, qlen], dtype=torch.int32),
            run_graph=draft_extend_run_graph,
        )
        q = torch.zeros(qlen, 12, 576, dtype=torch.bfloat16)
        layer = _layer()
        # A distinct non-unit KV scale, which draft extend passes on as its query scale.
        layer.k_scale = layer.v_scale = torch.tensor(0.5)
        # The opt-in runs under PERSIST=0 (module modes off);
        # the default route needs PERSIST=1, whose modes the auto KV split block sets.
        if module_persist is None:
            module_persist = not fp8_q_asm
        module_fast_mode, module_intra_batch_mode = (
            ((True, False) if auto_kv_splits else (False, True))
            if module_persist
            else (False, False)
        )
        with (
            mock.patch.object(aiter_backend, "_use_mla_ps_kernel", module_persist),
            mock.patch.object(aiter_backend, "fast_mode", module_fast_mode),
            mock.patch.object(
                aiter_backend, "intra_batch_mode", module_intra_batch_mode
            ),
            mock.patch.object(
                aiter_backend,
                "_mla_decode_fwd_has_fast_mode",
                launch_has_fast_mode,
            ),
            # Gluon is available, so only the asm route choice keeps it off.
            mock.patch.object(aiter_mla_gluon, "_gluon_fn", return_value=object()),
            mock.patch.object(aiter_backend, "is_gfx95_supported", return_value=True),
            mock.patch.object(
                aiter_backend, "scaled_fp8_quant", side_effect=_static_fp8_quant
            ),
            mock.patch.object(aiter_backend, "mla_decode_fwd", create=True) as kernel,
            # Eager draft extend pads its rows first; one request of qlen rows needs none.
            mock.patch.object(
                aiter_backend,
                "pad_sequence_with_mask",
                lambda q, *_args: (1, q, None),
            ),
        ):
            if verify or draft_extend:
                forward_batch = mock.Mock(attn_attend_prefix_cache=False)
                forward_batch.forward_mode.is_target_verify.return_value = verify
                forward_batch.forward_mode.is_draft_extend_v2.return_value = (
                    draft_extend
                )
                be.forward_extend(
                    q,
                    torch.zeros(qlen, 1, 576, dtype=torch.bfloat16),
                    torch.zeros(qlen, 1, 512, dtype=torch.bfloat16),
                    layer,
                    forward_batch,
                    save_kv_cache=False,
                )
            else:
                be._forward_mla_decode(q, layer, mock.Mock(), k_descale=layer.k_scale)
        # What aiter's kernel receives, past SGLang's head-pad wrapper.
        return kernel.call_args, be, kv[0].clone()

    def test_opt_in_launches_with_the_planned_schedule(self):
        """Under PERSIST=0 the opt-in must launch with its planned PERSIST=1 schedule and an fp8 query;
        with the opt-in off, PERSIST=1 launches keep the module schedule."""
        for verify in (False, True):
            for auto_kv_splits, planned in (
                (False, (False, True)),
                (True, (True, False)),
            ):
                with self.subTest(verify=verify, auto_kv_splits=auto_kv_splits):
                    call, be, _ = self._launch(
                        verify=verify, auto_kv_splits=auto_kv_splits
                    )
                    kwargs = call.kwargs
                    self.assertEqual(
                        (kwargs["fast_mode"], kwargs["intra_batch_mode"]), planned
                    )
                    # mla_decode_fwd reads -1 as a real split count; None lets aiter pick.
                    self.assertEqual(
                        kwargs["num_kv_splits"], None if auto_kv_splits else 32
                    )
                    self.assertEqual(call.args[0].dtype, fp8_dtype)
                    self.assertIs(kwargs["q_scale"], be.q_scale)
        for auto_kv_splits in (False, True):
            for verify, num_kv_splits in (
                (False, None if auto_kv_splits else 32),
                (True, -1 if auto_kv_splits else 32),
            ):
                with self.subTest(
                    control="opt-in off", verify=verify, auto_kv_splits=auto_kv_splits
                ):
                    call, _, _ = self._launch(
                        verify=verify, auto_kv_splits=auto_kv_splits, fp8_q_asm=False
                    )
                    kwargs = call.kwargs
                    self.assertNotIn("fast_mode", kwargs)
                    self.assertEqual(kwargs["intra_batch_mode"], not auto_kv_splits)
                    self.assertEqual(kwargs["num_kv_splits"], num_kv_splits)

    def test_draft_extend_keeps_its_query_and_kv_row_0(self):
        """Both draft-extend call sites on an opt-in instance under PERSIST=0 reach aiter as without it:
        bf16 query, incoming scale, same schedule, KV row 0 untouched."""
        for run_graph in (True, False):
            with self.subTest(run_graph=run_graph):
                seen = []
                for fp8_q_asm in (True, False):
                    call, _, kv_row0 = self._launch(
                        verify=False,
                        auto_kv_splits=False,
                        fp8_q_asm=fp8_q_asm,
                        draft_extend_run_graph=run_graph,
                        module_persist=False,
                    )
                    self.assertEqual(call.args[0].dtype, torch.bfloat16)
                    self.assertEqual(call.kwargs["q_scale"].item(), 0.5)
                    self.assertTrue(torch.equal(kv_row0.float(), torch.ones(1, 576)))
                    seen.append(
                        {
                            key: call.kwargs.get(key)
                            for key in (
                                "fast_mode",
                                "intra_batch_mode",
                                "num_kv_splits",
                            )
                        }
                    )
                # The same schedule as an instance without the opt-in.
                self.assertEqual(seen[0], seen[1])

    def test_opt_in_skips_fast_mode_on_an_older_aiter(self):
        """An aiter whose mla_decode_fwd has no fast_mode must not get one."""
        call, _, _ = self._launch(
            verify=True, auto_kv_splits=False, launch_has_fast_mode=False
        )
        self.assertNotIn("fast_mode", call.kwargs)
        self.assertTrue(call.kwargs["intra_batch_mode"])


class TestFp8QAsmQueryCast(CustomTestCase):
    def _run_decode(self, *, use_fp8_q_asm, qlen, query_dtype=torch.bfloat16):
        from sglang.srt.layers.attention import aiter_backend
        from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend

        be = AiterAttnBackend.__new__(AiterAttnBackend)
        be.num_head = 12
        be.num_head_padded = 16
        be.mla_kernel_num_head_padded = 16
        be.head_pad_mode = "zero"
        be.kv_cache_dtype = fp8_dtype
        be.dcp_world_size = 1
        be.input_dtype = torch.bfloat16
        # The instance takes the route; each call says whether it is decode/verify.
        be.use_mla_fp8_q_asm = True
        be.q_scale = torch.tensor([1.0])
        layer = mock.Mock(tp_q_head_num=12, v_head_dim=512)
        q = torch.linspace(-1.0, 1.0, steps=2 * 12 * 576).view(2, 12, 576)
        q = q.to(query_dtype)
        q_scale = torch.tensor(0.25)
        # Row 0 holds a nonzero sentinel, as CUDA-graph padding tokens can leave there.
        kv = torch.zeros(8, 1, 1, 576, dtype=fp8_dtype)
        kv[0] = 1.0

        def decode(q, kv, out, **kwargs):
            out.fill_(2)

        with (
            mock.patch.object(
                aiter_backend, "mla_decode_fwd", side_effect=decode, create=True
            ) as kernel,
            mock.patch.object(
                aiter_backend, "scaled_fp8_quant", side_effect=_static_fp8_quant
            ) as quant,
            mock.patch.object(aiter_backend, "is_gfx95_supported", return_value=True),
            mock.patch.object(aiter_backend, "_use_mla_ps_kernel", False),
        ):
            out = be._mla_decode_fwd_with_head_pad(
                q,
                kv,
                layer,
                use_fp8_q_asm=use_fp8_q_asm,
                max_seqlen_q=qlen,
                q_scale=q_scale,
                # PERSIST=1 plans persist metadata for every call, draft extend included.
                work_meta_data=torch.empty(0),
            )

        q_in = kernel.call_args.args[0]
        self.assertEqual(q_in.shape, (2, 16, 576))
        self.assertEqual(torch.count_nonzero(q_in[:, 12:].float()).item(), 0)
        self.assertEqual(out.shape, (2, 12, 512))
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.all(out == 2).item())
        row0_zeroed = not kv[0].float().any().item()
        return (
            q,
            q_in,
            kernel.call_args.kwargs["q_scale"],
            q_scale,
            be,
            quant,
            row0_zeroed,
        )

    def test_only_opt_in_calls_quantize_with_the_static_q_scale(self):
        """Only an opted-in call quantizes a bf16 query with the resident scale and zeroes KV row 0;
        other calls keep main's cast, scale and row 0."""
        for qlen in (1, 8):
            with self.subTest(qlen=qlen):
                q, q_in, scale, _, be, quant, row0_zeroed = self._run_decode(
                    use_fp8_q_asm=True, qlen=qlen
                )
                self.assertEqual(q_in.dtype, fp8_dtype)
                torch.testing.assert_close(
                    q_in[:, :12].float(), q.to(fp8_dtype).float()
                )
                self.assertIs(scale, be.q_scale)
                quant.assert_called_once()
                self.assertTrue(row0_zeroed)
        with self.subTest(control="draft extend, qlen 4"):
            _, q_in, scale, original_scale, _, quant, row0_zeroed = self._run_decode(
                use_fp8_q_asm=False, qlen=4
            )
            quant.assert_not_called()
            self.assertFalse(row0_zeroed)
            self.assertEqual(q_in.dtype, torch.bfloat16)
            self.assertIs(scale, original_scale)
        with self.subTest(control="opt-in off, qlen 8"):
            q, q_in, scale, _, be, quant, _ = self._run_decode(
                use_fp8_q_asm=False, qlen=8
            )
            quant.assert_not_called()
            self.assertTrue(
                torch.equal(
                    q_in[:, :12].view(torch.uint8), q.to(fp8_dtype).view(torch.uint8)
                )
            )
            self.assertEqual(scale.item(), 1.0)
            self.assertIsNot(scale, be.q_scale)
        with self.subTest(control="fp8 query"):
            _, q_in, scale, original_scale, _, quant, _ = self._run_decode(
                use_fp8_q_asm=True, qlen=8, query_dtype=fp8_dtype
            )
            quant.assert_not_called()
            self.assertEqual(q_in.dtype, fp8_dtype)
            self.assertIs(scale, original_scale)


if __name__ == "__main__":
    unittest.main()
