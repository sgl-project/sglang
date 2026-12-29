"""DSA indexer top-k output ownership under the GLM-5.3 MXFP4 backend; GPU kernels are mocked."""

import sys
import types
import unittest
from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest import mock

import torch
from test_dsa_mxfp4_backend import Mode, make_backend

from sglang.kernels.ops.attention.dsv4 import topk as native_topk
from sglang.srt.layers.attention.dsa import dsa_indexer as indexer
from sglang.srt.layers.attention.dsa import dsa_indexer_metadata as metadata_module
from sglang.srt.layers.attention.dsa import dsa_topk_backend as topk
from sglang.srt.layers.attention.dsa import mxfp4_glm_backend as mxfp4_backend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def fake_sgl_kernel(**fns):
    """Stand-in for the CUDA-only ``sgl_kernel`` wheel; the lazy imports resolve to it."""
    module = types.ModuleType("sgl_kernel")
    for name in (
        "fast_topk_v2",
        "fast_topk_transform_fused",
        "fast_topk_transform_ragged_fused",
    ):
        setattr(
            module, name, fns.get(name, mock.Mock(side_effect=AssertionError(name)))
        )
    return mock.patch.dict(sys.modules, {"sgl_kernel": module})


def data():
    logits = torch.zeros((2, 8), dtype=torch.float32)
    lengths = torch.tensor([8, 7], dtype=torch.int32)
    out = torch.empty((2, 2048), dtype=torch.int32)
    meta = NS(
        page_table_1=torch.zeros((2, 8), dtype=torch.int32),
        real_page_table=torch.zeros((2, 1), dtype=torch.int32),
        page_size=64,
        topk_v2_plan=torch.zeros(3, dtype=torch.int32),
        token_to_batch_idx=torch.tensor([0, 1], dtype=torch.int32),
        prefill_cp_sharded=False,
    )
    return logits, lengths, out, meta


class UnwiredIndexer(indexer.Indexer):
    """The indexer without its weights; make_indexer sets the fields the top-k path reads."""

    def __init__(self):
        pass


def make_indexer():
    obj = UnwiredIndexer()
    obj.index_topk = 2048
    obj.use_aiter_fused_fp8_writer = True
    # The tests below exercise the standard static top-k path by default.
    obj.use_gfx950_fused_indexer = False
    obj.use_dsa_indexer_fusion = False
    obj.dsa_enable_prefill_cp = False
    obj.alt_stream = None
    obj.weights_proj = NS(set_lora=False)
    obj._wk_gate_weight = None
    obj.block_size = 128
    obj.scale_fmt = "float32"
    obj.n_heads = 32
    obj.softmax_scale = 1.0
    obj._should_skip_logits_computation = lambda _: False
    obj._get_q_k_bf16 = mock.Mock(
        return_value=(
            torch.zeros((2, 32, 128), dtype=torch.bfloat16),
            torch.zeros((2, 128), dtype=torch.bfloat16),
            None,
        )
    )
    obj._get_k_bf16 = mock.Mock(
        return_value=torch.zeros((2, 128), dtype=torch.bfloat16)
    )
    obj._store_index_k_cache = mock.Mock()
    obj._get_logits_head_gate = mock.Mock(
        return_value=torch.ones((2, 32), dtype=torch.float32)
    )
    obj._get_topk_paged = mock.Mock(side_effect=lambda *a, **kw: kw["out"].fill_(65))
    return obj


class TestDSAMXFP4IndexerGraph(CustomTestCase):
    def test_fast_topk_writes_only_a_matching_destination(self):
        logits, lengths, out, _ = data()
        with (
            mock.patch.object(
                topk.DSATopKBackend, "should_use_topk_v2", return_value=False
            ),
            mock.patch.object(
                torch.ops.sgl_kernel, "fast_topk", create=True
            ) as kernel,
        ):
            result = topk.DSATopKBackend.SGL_KERNEL.topk_func(
                logits, lengths, 2048, out=out
            )
            for wrong in (out[:, :1024], out.float()):
                with self.assertRaises(ValueError):
                    topk.DSATopKBackend.SGL_KERNEL.topk_func(
                        logits, lengths, 2048, out=wrong
                    )
        self.assertIs(result, out)
        self.assertIs(kernel.call_args.args[1], out)

    def test_no_destination_keeps_the_existing_wrapper_path(self):
        logits, lengths, _, _ = data()
        kernel = mock.Mock(return_value=object())
        with (
            mock.patch.object(
                topk.DSATopKBackend, "should_use_topk_v2", return_value=False
            ),
            fake_sgl_kernel(fast_topk_v2=kernel),
        ):
            result = topk.DSATopKBackend.SGL_KERNEL.topk_func(logits, lengths, 2048)
        self.assertIs(result, kernel.return_value)

    def test_fused_transform_writes_the_supplied_output(self):
        logits, lengths, out, meta = data()
        with (
            mock.patch.object(
                topk.DSATopKBackend, "should_use_topk_v2", return_value=False
            ),
            mock.patch.object(
                torch.ops.sgl_kernel, "fast_topk_transform_fused", create=True
            ) as kernel,
            fake_sgl_kernel(),
        ):
            result = topk.DSATopKBackend.SGL_KERNEL.topk_transform(
                logits, lengths, 2048, topk.TopkTransformMethod.PAGED, meta, out=out
            )
        self.assertIs(result, out)
        self.assertIs(kernel.call_args.args[2], out)

    def test_packed_paged_v2_dispatch_keeps_the_row_map(self):
        logits, lengths, out, meta = data()
        starts = torch.tensor([0, 4], dtype=torch.int32)
        with (
            mock.patch.object(
                topk.DSATopKBackend, "should_use_topk_v2", return_value=True
            ),
            mock.patch.object(
                topk, "_topk_transform_v2_packed", return_value=out
            ) as kernel,
        ):
            result = topk.DSATopKBackend.SGL_KERNEL.topk_transform(
                logits,
                lengths,
                2048,
                topk.TopkTransformMethod.PAGED,
                meta,
                row_starts=starts,
                out=out,
            )
        self.assertIs(result, out)
        self.assertIs(kernel.call_args.kwargs["row_to_batch"], meta.token_to_batch_idx)
        self.assertIs(kernel.call_args.kwargs["out"], out)

    def test_packed_wrapper_reuses_out_and_keeps_the_no_out_path(self):
        logits, lengths, out, meta = data()
        starts = torch.tensor([0, 4], dtype=torch.int32)
        for destination in (None, out):
            with mock.patch.object(native_topk, "topk_transform_packed_v2") as kernel:
                result = topk._topk_transform_v2_packed(
                    logits,
                    lengths,
                    2048,
                    meta,
                    starts,
                    meta.token_to_batch_idx,
                    out=destination,
                )
            self.assertEqual(result.shape, (2, 2048))
            self.assertIs(kernel.call_args.args[3], result)
            if destination is not None:
                self.assertIs(result, destination)

    def test_flashinfer_fused_transform_fills_the_supplied_output(self):
        # FlashInfer allocates its own result; with out= it must land in out.
        logits, lengths, out, meta = data()
        result = torch.arange(2 * 2048, dtype=torch.int32).view(2, 2048)
        flashinfer = types.ModuleType("flashinfer")
        flashinfer.top_k_page_table_transform = mock.Mock(return_value=result)
        with (
            topk.envs.SGLANG_DSA_FUSE_TOPK.override(True),
            mock.patch.object(
                topk,
                "_build_flashinfer_paged_args",
                return_value=(meta.token_to_batch_idx, None),
            ),
            mock.patch.dict(sys.modules, {"flashinfer": flashinfer}),
        ):
            returned = topk.DSATopKBackend.FLASHINFER.topk_transform(
                logits, lengths, 2048, topk.TopkTransformMethod.PAGED, meta, out=out
            )
        self.assertIs(returned, out)
        self.assertTrue(torch.equal(out, result))

    def test_metadata_forwards_the_destination_to_the_topk_backend(self):
        logits, lengths, out, meta = data()
        meta.cu_seqlens_q = torch.arange(3, dtype=torch.int32)
        meta.topk_indices_offset = None
        meta.dsa_seqlens_expanded = lengths
        sink = NS(topk_transform=mock.Mock(return_value=out))
        md = metadata_module.DSAIndexerMetadata(
            attn_metadata=meta,
            topk_transform_method=topk.TopkTransformMethod.PAGED,
            topk_backend=sink,
        )
        self.assertIs(md.topk_transform(logits, 2048, out=out), out)
        self.assertIs(sink.topk_transform.call_args.kwargs["out"], out)

    def test_page64_requires_the_matching_indexer_layout(self):
        # Checked once when the lane is created, not on every indexer call.
        for page_size, preshuffle, ok in (
            (64, False, False),
            (64, True, True),
            (1, False, True),
        ):
            with (
                self.subTest(page_size=page_size, preshuffle=preshuffle),
                mock.patch(
                    "sglang.srt.layers.attention.dsa.utils."
                    "aiter_can_use_preshuffle_paged_mqa",
                    return_value=preshuffle,
                ),
            ):
                if ok:
                    mxfp4_backend._check_indexer_layout(page_size)
                else:
                    with self.assertRaises(RuntimeError):
                        mxfp4_backend._check_indexer_layout(page_size)

    def test_fused_fp8_writers_stay_disabled_only_for_the_mxfp4_pool(self):
        obj = make_indexer()
        batch = NS(attn_cp_metadata=None)
        for mxfp4 in (True, False):
            with (
                mock.patch.object(
                    indexer,
                    "get_token_to_kv_pool",
                    return_value=NS(dsa_kv_cache_store_mxfp4=mxfp4),
                ),
                mock.patch.object(indexer, "is_cp_active", return_value=False),
            ):
                self.assertEqual(obj._aiter_fused_fp8_active(batch), not mxfp4)

    def _contexts(self, stack, owner):
        for name, value in dict(
            get_token_to_kv_pool=lambda: owner.token_to_kv_pool,
            get_attn_backend=lambda: owner,
            get_is_capture_mode=lambda: True,
            _is_hip=True,
            _is_in_piecewise_or_breakable_cuda_graph=lambda: False,
            is_graph_dsa_split_op_surface=lambda _: False,
            _broadcast_indexer_topk_from_rank0=lambda x: x,
            maybe_capture_indexer_topk=lambda _, x: x,
        ).items():
            stack.enter_context(mock.patch.object(indexer, name, value))

        # CPU recorders: the activation quantizer is a device kernel (TileLang on
        # HIP, Triton elsewhere); return correctly shaped CPU tensors instead.
        def _act_quant(x, block_size, scale_fmt=None):
            return (
                torch.zeros(x.shape, dtype=torch.float8_e4m3fn),
                torch.ones(
                    (*x.shape[:-1], x.shape[-1] // block_size), dtype=torch.float32
                ),
            )

        from sglang.kernels.ops.quantization import (
            act_quant_tilelang,
            act_quant_triton,
        )

        for module in (act_quant_tilelang, act_quant_triton):
            stack.enter_context(mock.patch.object(module, "act_quant", _act_quant))

    def _forward(self, mode, seq_lens, obj=None):
        owner = make_backend()
        owner.mxfp4_lane.init_graph_state(4)
        owner.get_indexer_metadata = mock.Mock(return_value=NS())
        obj = obj or make_indexer()
        batch = NS(
            forward_mode=Mode(mode),
            attn_cp_metadata=None,
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
            out_cache_loc=torch.tensor([1, 2]),
        )
        with ExitStack() as stack:
            self._contexts(stack, owner)
            result = obj.forward_cuda(
                torch.zeros((2, 8), dtype=torch.bfloat16),
                torch.zeros((2, 8), dtype=torch.bfloat16),
                torch.arange(2),
                batch,
                0,
            )
        self.assertEqual(result.data_ptr(), owner.mxfp4_lane.topk_out.data_ptr())
        return obj, result

    def test_forward_passes_static_topk_for_all_three_eagle_lanes(self):
        for mode in ("decode", "verify", "draft_extend"):
            obj, result = self._forward(mode, [65, 65])
            self.assertTrue(torch.all(result == 65))
            self.assertEqual(
                obj._get_topk_paged.call_args.kwargs["out"].data_ptr(),
                result.data_ptr(),
            )

    def test_k_only_capture_uses_owned_dummy_logits_and_output(self):
        owner = make_backend()
        owner.mxfp4_lane.init_graph_state(4)
        obj = make_indexer()
        lengths = torch.tensor([65, 65], dtype=torch.int32)
        md = NS(get_seqlens_expanded=lambda: lengths, topk_transform=mock.Mock())
        out = owner.mxfp4_lane.get_topk_workspace(num_rows=2, topk=2048)
        batch = NS(
            out_cache_loc=torch.tensor([1, 2]),
            attn_cp_metadata=None,
            forward_mode=Mode("decode"),
        )
        with ExitStack() as stack:
            self._contexts(stack, owner)
            stack.enter_context(
                mock.patch.object(
                    torch, "zeros", side_effect=AssertionError("dummy allocation")
                )
            )
            result = obj._forward_cuda_k_only(
                torch.empty((2, 8), dtype=torch.bfloat16),
                torch.arange(2),
                batch,
                0,
                None,
                md,
                True,
                topk_result=out,
            )
        self.assertIsNone(result)
        self.assertEqual(
            md.topk_transform.call_args.args[0].data_ptr(),
            owner.mxfp4_lane.dummy_logits.data_ptr(),
        )
        self.assertEqual(
            md.topk_transform.call_args.kwargs["out"].data_ptr(), out.data_ptr()
        )

    def test_padding_suffix_and_empty_capture_reset_the_same_output(self):
        out = torch.full((4, 2048), 77, dtype=torch.int32)
        ptr = out.data_ptr()
        indexer.Indexer._fill_static_topk_suffix(out, 2, 4)
        self.assertEqual(out.data_ptr(), ptr)
        self.assertTrue((out[:2] == 77).all())
        self.assertTrue((out[2:] == -1).all())
        with self.assertRaises(ValueError):
            indexer.Indexer._fill_static_topk_suffix(out, 2, 5)
        _, result = self._forward("decode", [])
        self.assertTrue((result == -1).all())

    def test_gfx950_fused_result_lands_in_the_static_graph_workspace(self):
        obj = make_indexer()
        obj.use_gfx950_fused_indexer = True
        fused = torch.full((2, 2048), 7, dtype=torch.int32)
        obj._gfx950_fused_decode = mock.Mock(return_value=fused)
        _, result = self._forward("decode", [65, 65], obj)
        self.assertTrue((result[:2] == 7).all())
        obj._get_topk_paged.assert_not_called()

    def test_static_topk_is_read_without_copy_on_its_own_device(self):
        owner = make_backend()
        owner.mxfp4_lane.init_graph_state(4)
        rows = owner.mxfp4_lane.topk_out[:2]
        flat = owner.mxfp4_lane.static_decode_indices(rows)
        self.assertIsNotNone(flat)
        self.assertEqual(flat.data_ptr(), owner.mxfp4_lane.topk_out.data_ptr())
        # A tensor the backend does not own still goes through the static copy.
        self.assertIsNone(owner.mxfp4_lane.static_decode_indices(rows.clone()))
        with mock.patch.object(indexer, "get_attn_backend", return_value=owner):
            with self.assertRaises(RuntimeError):
                indexer.Indexer._graph_topk_workspace_of(
                    device=torch.device("meta"), num_rows=2, topk=2048
                )


if __name__ == "__main__":
    unittest.main()
