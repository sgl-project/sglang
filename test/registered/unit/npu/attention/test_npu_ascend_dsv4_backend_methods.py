"""Unit tests for DeepseekV4AscendAttnBackend helpers and multi-step draft wrapper."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.hf_transformers  # noqa: F401
from sglang.srt.speculative.ragged_verify import RaggedVerifyMode
from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.attention import (  # noqa: E402
    ascend_dsv4_backend as dsv4,
)
from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (  # noqa: E402
    DeepseekV4AscendAttnBackend,
    DeepseekV4AscendMultiStepDraftBackend,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (  # noqa: E402
    NPUDSV4KVLayout,
)
from sglang.srt.model_executor.forward_batch_info import DSV4OutCacheLoc  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402


def _fb(**attrs) -> Any:
    """A ForwardBatch-shaped namespace holding the fields a case reads."""
    return SimpleNamespace(**attrs)


def _fm(backend: DeepseekV4AscendAttnBackend) -> Any:
    """The backend's ForwardMetadata; the mixins add timing fields at runtime."""
    return backend.forward_metadata


def _backend(**attrs) -> DeepseekV4AscendAttnBackend:
    """A DeepseekV4AscendAttnBackend built without its device-bound __init__."""
    backend = object.__new__(DeepseekV4AscendAttnBackend)
    backend._dsv4_has_c4 = False
    backend._dsv4_has_c128 = False
    backend._dsv4_has_low_ratio = True
    backend._dsv41_low_ratios = lambda: [1, 2]
    backend._dsv4_unique_compress_ratios = [1, 2]
    backend._dsv4_compress_ratios = (1, 2)
    backend._dsv4_sliding_window_size = 4
    backend.page_size = 128
    backend.forward_metadata = dsv4.ForwardMetadata()
    for key, value in attrs.items():
        setattr(backend, key, value)
    return backend


class TestSupportsPrefillGraphCapture(CustomTestCase):
    def test_backend_off(self):
        backend = _backend()
        with patch.object(dsv4, "check_cuda_graph_backend", return_value=False):
            self.assertFalse(backend._supports_dsv4_prefill_graph_capture())

    def test_draft_worker_returns_false(self):
        backend = _backend(is_draft_worker=True)
        with patch.object(dsv4, "check_cuda_graph_backend", return_value=True):
            self.assertFalse(backend._supports_dsv4_prefill_graph_capture())

    def test_cp_dcp_raises(self):
        backend = _backend(is_draft_worker=False)
        parallel = SimpleNamespace(attn_cp_size=2, attn_dcp_size=1)
        with (
            patch.object(dsv4, "check_cuda_graph_backend", return_value=True),
            patch.object(dsv4, "is_npu_arch35", return_value=True),
            patch.object(dsv4, "get_parallel", return_value=parallel),
        ):
            with self.assertRaises(ValueError):
                backend._supports_dsv4_prefill_graph_capture()

    def test_supported(self):
        backend = _backend(is_draft_worker=False)
        parallel = SimpleNamespace(attn_cp_size=1, attn_dcp_size=1)
        with (
            patch.object(dsv4, "check_cuda_graph_backend", return_value=True),
            patch.object(dsv4, "is_npu_arch35", return_value=True),
            patch.object(dsv4, "get_parallel", return_value=parallel),
        ):
            self.assertTrue(backend._supports_dsv4_prefill_graph_capture())


class TestValidateSpecSupport(CustomTestCase):
    def test_none_spec_returns(self):
        backend = _backend(_dsv4_is_v41_model=True)
        backend._validate_spec_support(None)

    def test_is_none_returns(self):
        backend = _backend(_dsv4_is_v41_model=True)
        backend._validate_spec_support(SimpleNamespace(is_none=lambda: True))

    def test_non_v41_returns(self):
        backend = _backend(_dsv4_is_v41_model=False)
        backend._validate_spec_support(SimpleNamespace(is_none=lambda: False))

    def test_v41_non_dspark_raises(self):
        backend = _backend(_dsv4_is_v41_model=True)
        with self.assertRaises(ValueError):
            backend._validate_spec_support(
                SimpleNamespace(is_none=lambda: False, is_dspark=lambda: False)
            )

    def test_v41_ragged_non_static_raises(self):
        backend = _backend(_dsv4_is_v41_model=True)
        with patch.object(
            dsv4, "read_ragged_verify_mode", return_value=RaggedVerifyMode.CAP_ACCEPT
        ):
            with self.assertRaises(ValueError):
                backend._validate_spec_support(
                    SimpleNamespace(is_none=lambda: False, is_dspark=lambda: True)
                )

    def test_v41_dspark_static_ok(self):
        backend = _backend(_dsv4_is_v41_model=True)
        with patch.object(
            dsv4, "read_ragged_verify_mode", return_value=RaggedVerifyMode.STATIC
        ):
            backend._validate_spec_support(
                SimpleNamespace(is_none=lambda: False, is_dspark=lambda: True)
            )


class TestValidateDraftWindowRows(CustomTestCase):
    def test_not_arch35_returns(self):
        backend = _backend()
        with patch.object(dsv4, "is_npu_arch35", return_value=False):
            backend._validate_draft_window_rows()

    def test_no_swa_pool_returns(self):
        backend = _backend(token_to_kv_pool=SimpleNamespace())
        with patch.object(dsv4, "is_npu_arch35", return_value=True):
            backend._validate_draft_window_rows()

    def test_wrong_layout_raises(self):
        swa_pool = SimpleNamespace(
            dsv4_arch35_packed_kv_dim=640,
            layout=NPUDSV4KVLayout.V4_FP8,
            kv_cache_total_dim=128,
        )
        backend = _backend(token_to_kv_pool=SimpleNamespace(swa_kv_pool=swa_pool))
        with patch.object(dsv4, "is_npu_arch35", return_value=True):
            with self.assertRaises(ValueError):
                backend._validate_draft_window_rows()

    def test_correct_layout_passes(self):
        swa_pool = SimpleNamespace(
            dsv4_arch35_packed_kv_dim=640,
            layout=NPUDSV4KVLayout.V4_FP8,
            kv_cache_total_dim=640,
        )
        backend = _backend(token_to_kv_pool=SimpleNamespace(swa_kv_pool=swa_pool))
        with patch.object(dsv4, "is_npu_arch35", return_value=True):
            backend._validate_draft_window_rows()


class TestIsDsparkDraftBlock(CustomTestCase):
    def _fb(self, mode, spec) -> Any:
        return SimpleNamespace(forward_mode=mode, spec_algorithm=spec)

    def test_true(self):
        backend = _backend(_is_dspark_draft_worker=True)
        fb = self._fb(
            ForwardMode.TARGET_VERIFY, SimpleNamespace(is_dspark=lambda: True)
        )
        self.assertTrue(backend._is_dspark_draft_block(fb))

    def test_not_worker(self):
        backend = _backend(_is_dspark_draft_worker=False)
        fb = self._fb(
            ForwardMode.TARGET_VERIFY, SimpleNamespace(is_dspark=lambda: True)
        )
        self.assertFalse(backend._is_dspark_draft_block(fb))

    def test_wrong_mode(self):
        backend = _backend(_is_dspark_draft_worker=True)
        fb = self._fb(ForwardMode.DECODE, SimpleNamespace(is_dspark=lambda: True))
        self.assertFalse(backend._is_dspark_draft_block(fb))

    def test_no_spec(self):
        backend = _backend(_is_dspark_draft_worker=True)
        self.assertFalse(
            backend._is_dspark_draft_block(self._fb(ForwardMode.TARGET_VERIFY, None))
        )


class TestInitDsparkSparseMetadata(CustomTestCase):
    def test_non_dspark_sets_defaults(self):
        backend = _backend()
        backend._is_dspark_draft_block = MagicMock(return_value=False)
        backend._init_dspark_sparse_metadata(_fb())
        fm = _fm(backend)
        self.assertIsNone(fm.ori_sparse_indices)
        self.assertEqual(fm.ori_mask_mode, 4)
        self.assertEqual(fm.ori_win_left, 3)

    def test_dspark_pads_rows(self):
        backend = _backend()
        backend._is_dspark_draft_block = MagicMock(return_value=True)
        backend._build_dspark_sparse_metadata = MagicMock(
            return_value=(
                torch.zeros(2, 4, dtype=torch.int64),
                torch.ones(2, dtype=torch.int64),
            )
        )
        fb = _fb(
            spec_info=SimpleNamespace(draft_token_num=2),
            seq_lens=torch.tensor([4], dtype=torch.int32),
            out_cache_loc=torch.zeros(4, dtype=torch.int64),
        )
        backend._init_dspark_sparse_metadata(fb)
        fm = _fm(backend)
        self.assertEqual(fm.ori_sparse_indices.shape, (4, 1, 4))
        self.assertEqual(fm.ori_mask_mode, 0)
        # padding rows are -1
        self.assertTrue(torch.all(fm.ori_sparse_indices[2:] == -1))


class TestSeqLensCpuIntView(CustomTestCase):
    def test_allocates_persistent_buffer(self):
        backend = _backend()
        view = backend._seq_lens_cpu_int_view(4)
        self.assertEqual(view.shape, (4,))
        self.assertEqual(backend._dsv41_seq_lens_cpu_buf.numel(), 512)

    def test_reuses_buffer(self):
        backend = _backend()
        first = backend._seq_lens_cpu_int_view(4)
        second = backend._seq_lens_cpu_int_view(8)
        self.assertEqual(first.data_ptr(), second.data_ptr())

    def test_grows_beyond_default(self):
        backend = _backend()
        backend._seq_lens_cpu_int_view(4)
        grown = backend._seq_lens_cpu_int_view(600)
        self.assertEqual(grown.shape, (600,))
        self.assertEqual(backend._dsv41_seq_lens_cpu_buf.numel(), 1024)


class TestRefreshCycleStateBlockTable(CustomTestCase):
    def test_arch35_copies_requests(self):
        backend = _backend()
        fm = _fm(backend)
        fm.dsv4_cycle_state_block_table = torch.zeros(2, dtype=torch.int32)
        ctx = SimpleNamespace(
            fm=fm,
            bs=2,
            forward_batch=SimpleNamespace(
                req_pool_indices=torch.tensor([3, 4], dtype=torch.int32)
            ),
        )
        with patch.object(dsv4, "is_npu_arch35", return_value=True):
            backend._refresh_cycle_state_block_table(ctx)
        self.assertEqual(fm.dsv4_cycle_state_block_table.tolist(), [3, 4])

    def test_missing_table_noop(self):
        backend = _backend()
        fm = _fm(backend)
        fm.dsv4_cycle_state_block_table = None
        ctx = SimpleNamespace(
            fm=fm,
            bs=2,
            forward_batch=SimpleNamespace(req_pool_indices=torch.tensor([3, 4])),
        )
        backend._refresh_cycle_state_block_table(ctx)
        self.assertIsNone(fm.dsv4_cycle_state_block_table)


class TestClearV4VerifyMetadata(CustomTestCase):
    def test_neutralizes(self):
        backend = _backend()
        fm: Any = dsv4.ForwardMetadata()
        fm.positions_cmp_padding_c4 = torch.ones(2, dtype=torch.int64)
        fm.positions_cmp_padding_c128 = torch.ones(2, dtype=torch.int64)
        fm.c4_loc = torch.ones(2, dtype=torch.int32)
        fm.c128_loc = torch.ones(2, dtype=torch.int32)
        fm.start_pos = torch.ones(2, dtype=torch.int32)
        fm.seqused = torch.ones(2, dtype=torch.int32)
        with patch.object(dsv4, "_loc_pad_value", return_value=-1):
            backend._clear_v4_verify_metadata(SimpleNamespace(fm=fm))
        self.assertEqual(fm.positions_cmp_padding_c4.tolist(), [0, 0])
        self.assertEqual(fm.c4_loc.tolist(), [-1, -1])
        self.assertEqual(fm.start_pos.tolist(), [0, 0])


class TestUseDsv4CpFullMetadata(CustomTestCase):
    def test_no_full_fields_yields(self):
        backend = _backend()
        fb = _fb(positions=torch.tensor([1]))
        with backend.use_dsv4_cp_full_metadata(fb):
            pass
        self.assertTrue(torch.equal(fb.positions, torch.tensor([1])))

    def test_swaps_and_restores(self):
        backend = _backend()
        fm = _fm(backend)
        fm.actual_seq_lengths_q = "local_q"
        fm.dsv4_cp_full_fields = {"actual_seq_lengths_q": "full_q"}
        fb = _fb(positions="local_pos", dsv4_cp_global_positions="global_pos")
        with backend.use_dsv4_cp_full_metadata(fb):
            self.assertEqual(fm.actual_seq_lengths_q, "full_q")
            self.assertEqual(fb.positions, "global_pos")
        self.assertEqual(fm.actual_seq_lengths_q, "local_q")
        self.assertEqual(fb.positions, "local_pos")

    def test_full_fields_without_global_positions(self):
        backend = _backend()
        fm = _fm(backend)
        fm.dsv4_cp_full_fields = {"block_tables": "full_bt"}
        fb = _fb(positions="local_pos")
        with backend.use_dsv4_cp_full_metadata(fb):
            self.assertEqual(fm.block_tables, "full_bt")
        self.assertEqual(fb.positions, "local_pos")


class TestGetSwaOutCacheLoc(CustomTestCase):
    def test_cached_used(self):
        backend = _backend()
        cached = torch.arange(3)
        _fm(backend).swa_loc = cached
        fb = _fb(
            out_cache_loc=torch.zeros(3),
            forward_mode=ForwardMode.DECODE,
        )
        self.assertIs(backend.get_swa_out_cache_loc(fb), cached)

    def test_idle_falls_back(self):
        backend = _backend()
        _fm(backend).swa_loc = torch.arange(3)
        pool = MagicMock()
        backend.token_to_kv_pool = pool
        pool.translate_loc_from_full_to_swa.return_value = torch.tensor([7, 8, 9])
        fb = _fb(
            out_cache_loc=torch.zeros(3),
            forward_mode=ForwardMode.IDLE,
        )
        out = backend.get_swa_out_cache_loc(fb)
        self.assertEqual(out.tolist(), [7, 8, 9])

    def test_shape_mismatch_falls_back(self):
        backend = _backend()
        _fm(backend).swa_loc = torch.arange(2)
        pool = MagicMock()
        backend.token_to_kv_pool = pool
        pool.translate_loc_from_full_to_swa.return_value = torch.tensor([1, 2, 3])
        fb = _fb(
            out_cache_loc=torch.zeros(3),
            forward_mode=ForwardMode.DECODE,
        )
        out = backend.get_swa_out_cache_loc(fb)
        self.assertEqual(out.tolist(), [1, 2, 3])


class TestStoreCache(CustomTestCase):
    def test_writes_swa_buffer(self):
        backend = _backend()
        backend.get_swa_out_cache_loc = MagicMock(return_value="loc")
        pool = MagicMock()
        backend.token_to_kv_pool = pool
        backend.store_cache(layer_id=3, swa_k="k", forward_batch=_fb())
        pool.set_swa_buffer.assert_called_once_with(layer_id=3, loc="loc", cache="k")


class TestCopyPageTableIntoGraph(CustomTestCase):
    def test_grows_high_water(self):
        backend = _backend()
        backend.graph_metadata = {"c4_page_table": torch.full((2, 4), -1)}
        backend._graph_table_high_water = {}
        src = torch.tensor([[1, 2]], dtype=torch.int32)
        backend._copy_page_table_into_graph("c4_page_table", src)
        self.assertEqual(backend._graph_table_high_water["c4_page_table"], 2)
        self.assertEqual(
            backend.graph_metadata["c4_page_table"][0].tolist(), [1, 2, -1, -1]
        )

    def test_shrinks_fills_tail(self):
        backend = _backend()
        backend.graph_metadata = {
            "c4_page_table": torch.zeros((2, 4), dtype=torch.int32)
        }
        backend._graph_table_high_water = {"c4_page_table": 4}
        src = torch.tensor([[5]], dtype=torch.int32)
        backend._copy_page_table_into_graph("c4_page_table", src)
        self.assertEqual(
            backend.graph_metadata["c4_page_table"][:, 1:].tolist(),
            [[-1, -1, -1], [-1, -1, -1]],
        )


class TestBuildPrefillGraphStateTable(CustomTestCase):
    def test_delegates_with_coff(self):
        backend = _backend()
        backend._dsv4_state_pools_by_ratio = {4: "state4", 128: "state128"}
        backend.token_to_kv_pool = "pool"
        backend.req_to_token = "req_to_token"
        with patch.object(
            dsv4, "_build_explicit_state_block_table", return_value="table"
        ) as build:
            out = backend._build_dsv4_prefill_graph_state_table(
                ratio=4,
                req_pool_indices="req",
                start_pos="start",
                cu_seqlens="cu",
                seqused="seqused",
                max_input_capacity=2,
            )
        self.assertEqual(out, "table")
        self.assertEqual(build.call_args.kwargs["coff"], 2)

    def test_ratio_non_four_uses_coff_one(self):
        backend = _backend()
        backend._dsv4_state_pools_by_ratio = {128: "state128"}
        backend.token_to_kv_pool = "pool"
        backend.req_to_token = "req_to_token"
        with patch.object(
            dsv4, "_build_explicit_state_block_table", return_value="table"
        ) as build:
            backend._build_dsv4_prefill_graph_state_table(
                ratio=128,
                req_pool_indices="req",
                start_pos="start",
                cu_seqlens="cu",
                seqused="seqused",
                max_input_capacity=2,
            )
        self.assertEqual(build.call_args.kwargs["coff"], 1)


class TestComputeKernelMetadata(CustomTestCase):
    def test_low_ratio_path(self):
        backend = _backend(_dsv4_has_low_ratio=True)
        backend._dsv41_attention_kernel_metadata = MagicMock(
            return_value={"win_metadata": 1}
        )
        backend._dsv41_index_kernel_metadata = MagicMock(
            return_value={"c1a_qli_metadata": 2}
        )
        out = backend._compute_kernel_metadata(_fb(batch_size=1))
        self.assertEqual(out, {"win_metadata": 1, "c1a_qli_metadata": 2})

    def test_v4_path(self):
        backend = _backend(_dsv4_has_low_ratio=False)
        backend._kernel_metadata_from_parts = MagicMock(return_value={"k": 1})
        out = backend._compute_kernel_metadata(_fb(batch_size=1))
        self.assertEqual(out, {"k": 1})


class _FakeDraftBackend:
    def __init__(self):
        self.calls = []
        self.replay = []
        self._replay_forward_batch = None

    def init_forward_metadata(self, fb):
        self.calls.append(("init", fb))

    def init_forward_metadata_in_graph(self, fb):
        self.calls.append(("in_graph", fb))

    def init_forward_metadata_out_graph(self, fb, in_capture=False):
        self.calls.append(("out_graph", fb, in_capture))

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        self.calls.append(("cuda_graph", max_bs, max_num_tokens))

    def init_forward_metadata_replay_cuda_graph(self, *args, **kwargs):
        self.replay.append((args, kwargs))


def _multi(steps=2, topk=2) -> DeepseekV4AscendMultiStepDraftBackend:
    """A multi-step wrapper whose per-step backends are :class:`_FakeDraftBackend`."""
    backend = object.__new__(DeepseekV4AscendMultiStepDraftBackend)
    backend.topk = topk
    backend.speculative_num_steps = steps
    backend.attn_backends = [_FakeDraftBackend() for _ in range(steps)]
    return backend


def _draft_backends(
    backend: DeepseekV4AscendMultiStepDraftBackend,
) -> "list[_FakeDraftBackend]":
    """The per-step stand-ins installed by :func:`_multi`."""
    return backend.attn_backends


class TestMultiStepCommonTemplate(CustomTestCase):
    def test_visits_all_but_last(self):
        backend = _multi(3)
        seen = []
        backend.common_template(_fb(spec_info=object()), lambda i, fb: seen.append(i))
        self.assertEqual(seen, [0, 1])

    def test_requires_spec_info(self):
        backend = _multi(2)
        with self.assertRaises(AssertionError):
            backend.common_template(_fb(spec_info=None), lambda i, fb: None)


class TestMultiStepStepOutCacheLoc(CustomTestCase):
    def test_none(self):
        backend = _multi(2)
        self.assertIsNone(backend._step_out_cache_loc(_fb(out_cache_loc=None), 0))

    def test_short_passthrough(self):
        backend = _multi(2, topk=2)
        oc = torch.arange(4)
        fb = _fb(out_cache_loc=oc, batch_size=2)
        self.assertIs(backend._step_out_cache_loc(fb, 0), oc)

    def test_bad_divisor_passthrough(self):
        backend = _multi(2, topk=2)
        oc = torch.arange(5)
        fb = _fb(out_cache_loc=oc, batch_size=1)
        self.assertIs(backend._step_out_cache_loc(fb, 0), oc)

    def test_splits_per_step(self):
        backend = _multi(2, topk=1)
        # batch 2, topk 1, steps 2 -> 4 locs
        oc = torch.arange(4)
        fb = _fb(out_cache_loc=oc, batch_size=2)
        step0 = backend._step_out_cache_loc(fb, 0)
        step1 = backend._step_out_cache_loc(fb, 1)
        self.assertIsNotNone(step0)
        self.assertIsNotNone(step1)
        self.assertEqual(step0.tolist(), [0, 2])
        self.assertEqual(step1.tolist(), [1, 3])


class TestMultiStepStepOutCacheLocDsv4(CustomTestCase):
    def test_none_bundle(self):
        backend = _multi(2)
        fb = _fb(out_cache_loc_dsv4=None, out_cache_loc=torch.zeros(1))
        self.assertIsNone(backend._step_out_cache_loc_dsv4(fb, 0))

    def test_none_out_cache_loc(self):
        backend = _multi(2)
        bundle = DSV4OutCacheLoc(torch.zeros(1), torch.zeros(1), None, None)
        fb = _fb(out_cache_loc_dsv4=bundle, out_cache_loc=None)
        self.assertIsNone(backend._step_out_cache_loc_dsv4(fb, 0))

    def test_zero_step_width_returns_bundle(self):
        backend = _multi(2, topk=0)
        bundle = DSV4OutCacheLoc(torch.zeros(2), torch.zeros(2), None, None)
        fb = _fb(out_cache_loc_dsv4=bundle, out_cache_loc=torch.zeros(2), batch_size=1)
        self.assertIs(backend._step_out_cache_loc_dsv4(fb, 0), bundle)

    def test_reshapes_per_step(self):
        backend = _multi(2, topk=2)
        full = torch.arange(8)
        swa = torch.arange(8) + 100
        bundle = DSV4OutCacheLoc(full, swa, torch.tensor([1, 2]), torch.tensor([3]))
        fb = _fb(out_cache_loc_dsv4=bundle, out_cache_loc=full, batch_size=2)
        step0 = backend._step_out_cache_loc_dsv4(fb, 0)
        self.assertIsNotNone(step0)
        # (batch=2, topk=2, steps=2) permuted to steps-major
        self.assertEqual(step0.out_full_loc.numel(), 4)
        self.assertEqual(step0.out_c4_loc.numel(), 0)
        self.assertEqual(step0.out_c128_loc.numel(), 0)


class TestMultiStepWithCacheLocs(CustomTestCase):
    def test_restores_after_call(self):
        backend = _multi(2, topk=1)
        oc = torch.arange(2)
        bundle = DSV4OutCacheLoc(torch.zeros(2), torch.zeros(2), None, None)
        fb = _fb(out_cache_loc=oc, out_cache_loc_dsv4=bundle, batch_size=2)
        seen = {}
        backend._step_out_cache_loc = MagicMock(return_value="step_oc")
        backend._step_out_cache_loc_dsv4 = MagicMock(return_value="step_bundle")

        def call():
            seen["oc"] = fb.out_cache_loc
            seen["bundle"] = fb.out_cache_loc_dsv4
            return "result"

        out = backend._with_step_cache_locs(fb, 1, call)
        self.assertEqual(out, "result")
        self.assertEqual(seen["oc"], "step_oc")
        self.assertEqual(seen["bundle"], "step_bundle")
        self.assertIs(fb.out_cache_loc, oc)
        self.assertIs(fb.out_cache_loc_dsv4, bundle)


class TestMultiStepBuildStepForwardBatch(CustomTestCase):
    def _fb(self) -> Any:
        return SimpleNamespace(
            batch_size=2,
            forward_mode=ForwardMode.DECODE,
            req_pool_indices=torch.tensor([0, 1]),
            seq_lens=torch.tensor([4, 4]),
            seq_lens_sum=8,
            seq_lens_cpu=torch.tensor([4, 4]),
            spec_info=object(),
            ragged_verify_layout=None,
            out_cache_loc=torch.zeros(2),
            out_cache_loc_dsv4=None,
            global_forward_mode=ForwardMode.DECODE,
        )

    def test_bundle_path(self):
        backend = _multi(2, topk=1)
        backend._step_out_cache_loc = MagicMock(return_value=None)
        bundle = DSV4OutCacheLoc(torch.arange(2), torch.arange(2), None, None)
        backend._step_out_cache_loc_dsv4 = MagicMock(return_value=bundle)
        fb = self._fb()
        fb.out_cache_loc_dsv4 = None
        step_fb = backend._build_step_forward_batch(fb, 0)
        self.assertIs(step_fb.out_cache_loc, bundle.out_full_loc)
        self.assertIs(step_fb.out_cache_loc_dsv4, bundle)

    def test_out_cache_loc_path(self):
        backend = _multi(2, topk=1)
        backend._step_out_cache_loc = MagicMock(return_value="step_oc")
        backend._step_out_cache_loc_dsv4 = MagicMock(return_value=None)
        step_fb = backend._build_step_forward_batch(self._fb(), 0)
        self.assertEqual(step_fb.out_cache_loc, "step_oc")


class TestMultiStepInitMethods(CustomTestCase):
    def test_init_cuda_graph_state(self):
        backend = _multi(2)
        backend.init_cuda_graph_state(8, 64)
        for b in _draft_backends(backend):
            self.assertEqual(b.calls, [("cuda_graph", 8, 64)])

    def test_init_forward_metadata(self):
        backend = _multi(2)
        fb = _fb(spec_info=object(), out_cache_loc=None, out_cache_loc_dsv4=None)
        backend.init_forward_metadata(fb)
        fakes = _draft_backends(backend)
        self.assertEqual(fakes[0].calls[0][0], "init")
        self.assertEqual(fakes[1].calls, [])

    def test_init_forward_metadata_in_graph(self):
        backend = _multi(2)
        fb = _fb(spec_info=object())
        backend.init_forward_metadata_in_graph(fb)
        self.assertEqual(_draft_backends(backend)[0].calls[0][0], "in_graph")

    def test_init_forward_metadata_out_graph(self):
        backend = _multi(2)
        backend._build_step_forward_batch = MagicMock(return_value="step_fb")
        fb = _fb(spec_info=object())
        backend.init_forward_metadata_out_graph(fb, in_capture=True)
        fakes = _draft_backends(backend)
        self.assertEqual(fakes[0].calls[0][0], "out_graph")
        self.assertTrue(fakes[0].calls[0][2])

    def test_replay_cuda_graph(self):
        backend = _multi(2)
        backend._step_out_cache_loc_dsv4 = MagicMock(return_value=None)
        fb = _fb(
            spec_info=object(),
            out_cache_loc=torch.zeros(2),
            out_cache_loc_dsv4=None,
            req_pool_indices=torch.tensor([0, 1]),
            seq_lens=torch.tensor([4, 4]),
            seq_lens_cpu=torch.tensor([4, 4]),
        )
        backend.init_forward_metadata_replay_cuda_graph(fb, bs=2)
        fakes = _draft_backends(backend)
        self.assertEqual(len(fakes[0].replay), 1)
        self.assertIsNone(fakes[0]._replay_forward_batch)


if __name__ == "__main__":
    unittest.main()
