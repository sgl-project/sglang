"""Correctness coverage for Qwen4 PLE short convolution."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
    fused_mamba_state_scatter_with_mask,
)
from sglang.kernels.ops.mamba.qwen4_short_conv import (
    can_fuse_qwen4_varlen_conv,
    can_fuse_qwen4_verify_conv,
    fused_qwen4_varlen_conv,
    fused_qwen4_verify_conv,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import qwen4_exp
from sglang.srt.models.qwen4_exp import _use_qwen4_varlen_prefill
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-large")

requires_cuda = unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")


def _metadata(lengths, state_indices):
    lengths_tensor = torch.tensor(lengths, device="cuda", dtype=torch.long)
    query_start_loc = torch.cat([lengths_tensor.new_zeros(1), lengths_tensor.cumsum(0)])
    req_indices = torch.repeat_interleave(
        torch.arange(len(lengths), device="cuda"), lengths_tensor
    )
    token_offsets = (
        torch.arange(sum(lengths), device="cuda") - query_start_loc[req_indices]
    )
    return (
        query_start_loc,
        req_indices,
        token_offsets,
        torch.tensor(state_indices, device="cuda", dtype=torch.long),
    )


def _inputs(
    tokens,
    channels,
    slots,
    kernel_size,
    dilation,
    seed,
    *,
    state_dtype=torch.bfloat16,
):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    state_len = (kernel_size - 1) * dilation
    x = torch.randn(
        (tokens, channels),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    weight = torch.randn(
        (channels, 1, kernel_size),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    state = torch.randn(
        (slots, channels, state_len),
        device="cuda",
        dtype=state_dtype,
        generator=generator,
    )
    return x, weight, state


def _reference(x, weight, state, query_start_loc, state_indices, dilation):
    output = torch.empty_like(x)
    next_state = state.clone()
    state_len = state.shape[2]
    for req, slot in enumerate(state_indices.tolist()):
        start = int(query_start_loc[req])
        end = int(query_start_loc[req + 1])
        if start == end:
            continue
        conv_input = torch.cat(
            [state[slot].to(x.dtype), x[start:end].T], dim=1
        ).unsqueeze(0)
        conv = F.conv1d(
            conv_input.float(),
            weight.float(),
            dilation=dilation,
            groups=x.shape[1],
        ).to(x.dtype)
        output[start:end] = conv.squeeze(0).T
        if slot != 0:
            next_state[slot] = conv_input[0, :, end - start : end - start + state_len]
    return output, next_state


@requires_cuda
class TestQwen4ShortConv(CustomTestCase):
    def test_fused_verify_commits_expected_windows(self):
        width, channels, history = 3, 8, 2
        pool_size = 6
        x = torch.arange(
            1, 3 * width * channels + 1, device="cuda", dtype=torch.bfloat16
        ).reshape(3 * width, channels)
        state_slots = torch.tensor([3, 5, 0], device="cuda")
        # Row 0 is reserved; the maximum request row must remain live.
        request_rows = torch.tensor([4, pool_size, 0], device="cuda")
        accepted = torch.tensor([1, 2, -1], device="cuda")
        lengths = torch.tensor([width, width, 0], device="cuda")
        cache_locs = torch.arange(1, x.shape[0] + 1, device=x.device)
        cache_locs[-width:] = 0
        mode = ForwardMode.TARGET_VERIFY
        forward_batch = SimpleNamespace(
            _original_forward_mode=None,
            forward_mode=mode,
            req_pool_indices=request_rows,
            tbo_parent_token_range=None,
            spec_algorithm=None,
            spec_info=SimpleNamespace(topk=1, draft_token_num=width),
            global_num_token_non_padded_cpu=None,
            extend_seq_lens_cpu=None,
            out_cache_loc=cache_locs,
        )
        layer = qwen4_exp.Qwen4ExpPLELayer.__new__(qwen4_exp.Qwen4ExpPLELayer)
        torch.nn.Module.__init__(layer)
        layer.layer_id = 0
        layer.hidden_size = channels
        layer.hc_count = 1
        layer._prefetch_state = None
        layer.ple_embedding = Mock(return_value=2 * x, enable_ple_fusion=True)
        layer.key_proj = layer.value_proj = lambda value: (value, None)
        layer.norm_key = layer.norm_query = layer.norm_conv = torch.nn.Identity()
        layer.short_conv_dilation = 1
        layer.conv1d = SimpleNamespace(weight=x.new_ones((channels, 1, history + 1)))
        layer._short_conv = Mock(side_effect=AssertionError("expected fused verify"))

        state = x.new_zeros((pool_size + 1, channels, history))
        windows = x.new_zeros((pool_size + 1, width, channels, history))
        view = SimpleNamespace(
            layer_cache=lambda _: state,
            layer_intermediate_cache=lambda _: windows,
        )
        router = SimpleNamespace(
            read=lambda *_: SimpleNamespace(view=view, view_layer_id=0)
        )
        expected = state.clone()
        expected[3] = x[:2].T
        expected[5] = x[width + 1 : 2 * width].T

        for pp_spec in (False, True):
            for graph_padding in (False, True):
                with (
                    self.subTest(pp_spec=pp_spec, graph_padding=graph_padding),
                    qwen4_exp.envs.SGLANG_ENABLE_PP_SPEC.override(pp_spec),
                    patch.object(qwen4_exp.layernorm_sp, "runs_sp", return_value=False),
                    patch.object(
                        qwen4_exp,
                        "get_token_to_kv_pool",
                        return_value=SimpleNamespace(layer_router=router),
                    ),
                    patch.object(
                        qwen4_exp,
                        "get_req_to_token_pool",
                        return_value=SimpleNamespace(size=pool_size),
                    ),
                    patch.object(
                        qwen4_exp,
                        "get_attn_backend",
                        return_value=SimpleNamespace(
                            forward_state_slots=lambda *_: SimpleNamespace(
                                working=state_slots
                            )
                        ),
                    ),
                ):
                    forward_batch.extend_seq_lens = None if graph_padding else lengths
                    batch = qwen4_exp._prepare_ple_batch(
                        x.new_zeros(x.shape[0], dtype=torch.long),
                        forward_batch,
                        ngram_size=None,
                        ngram_eos_token_id=None,
                    )
                    windows.zero_()
                    layer(torch.zeros_like(x), forward_batch, batch)
                    committed = state.clone().unsqueeze(0)
                    fused_mamba_state_scatter_with_mask(
                        committed,
                        windows.unsqueeze(0),
                        state_slots,
                        accepted,
                        request_rows if pp_spec else None,
                    )
                    torch.testing.assert_close(committed[0], expected, atol=0, rtol=0)

    def test_packed_varlen_matches_padded_reference(self):
        lengths = [1, 2, 8, 9, 10, 33, 0]
        state_indices = [7, 2, 9, 4, 11, 6, 0]
        x, weight, initial_state = _inputs(
            sum(lengths), 257, 12, kernel_size=3, dilation=4, seed=1
        )
        query_start_loc, req_indices, token_offsets, state_indices_tensor = _metadata(
            lengths, state_indices
        )
        expected, expected_state = _reference(
            x,
            weight,
            initial_state,
            query_start_loc,
            state_indices_tensor,
            dilation=4,
        )
        actual_state = initial_state.clone()
        actual = fused_qwen4_varlen_conv(
            x,
            weight,
            actual_state,
            state_indices_tensor,
            query_start_loc,
            req_indices,
            token_offsets,
            dilation=4,
        )

        torch.testing.assert_close(
            actual.float(), expected.float(), rtol=0.02, atol=0.05
        )
        self.assertTrue(torch.equal(actual_state, expected_state))

    def test_writeback_updates_main_and_track_boundaries(self):
        lengths = [12]
        x, weight, initial_state = _inputs(
            12, 129, 10, kernel_size=3, dilation=4, seed=2
        )
        query_start_loc, req_indices, token_offsets, state_indices = _metadata(
            lengths, [3]
        )
        track_indices = torch.tensor([8], device="cuda", dtype=torch.long)
        track_offsets = torch.tensor([5], device="cuda", dtype=torch.long)
        actual_state = initial_state.clone()
        fused_qwen4_varlen_conv(
            x,
            weight,
            actual_state,
            state_indices,
            query_start_loc,
            req_indices,
            token_offsets,
            dilation=4,
            track_indices=track_indices,
            track_offsets=track_offsets,
        )

        full_input = torch.cat([initial_state[3], x.T], dim=1)
        torch.testing.assert_close(actual_state[3], full_input[:, 12:20])
        torch.testing.assert_close(actual_state[8], full_input[:, 5:13])

    def test_chunked_writeback_matches_one_shot(self):
        x, weight, initial_state = _inputs(
            12, 129, 8, kernel_size=3, dilation=4, seed=3
        )
        one_state = initial_state.clone()
        one_meta = _metadata([12], [5])
        one_output = fused_qwen4_varlen_conv(
            x, weight, one_state, one_meta[3], *one_meta[:3], dilation=4
        )

        chunk_state = initial_state.clone()
        outputs = []
        for chunk in (x[:5], x[5:]):
            meta = _metadata([chunk.shape[0]], [5])
            outputs.append(
                fused_qwen4_varlen_conv(
                    chunk, weight, chunk_state, meta[3], *meta[:3], dilation=4
                )
            )

        torch.testing.assert_close(
            torch.cat(outputs).float(), one_output.float(), rtol=0.02, atol=0.05
        )
        self.assertTrue(torch.equal(chunk_state, one_state))

    def test_writeback_skips_empty_rows_and_dummy_slot_zero(self):
        x, weight, initial_state = _inputs(2, 65, 8, kernel_size=3, dilation=4, seed=4)
        meta = _metadata([2, 0, 0], [0, 4, 5])
        track_indices = torch.tensor([0, 6, 7], device="cuda", dtype=torch.long)
        track_offsets = torch.tensor([1, 0, 0], device="cuda", dtype=torch.long)
        actual_state = initial_state.clone()
        fused_qwen4_varlen_conv(
            x,
            weight,
            actual_state,
            meta[3],
            *meta[:3],
            dilation=4,
            track_indices=track_indices,
            track_offsets=track_offsets,
        )
        self.assertTrue(torch.equal(actual_state, initial_state))

    def test_fp32_state_matches_bf16_materialization_of_padded_path(self):
        lengths = [1, 5]
        x, weight, initial_state = _inputs(
            sum(lengths),
            65,
            6,
            kernel_size=3,
            dilation=4,
            seed=6,
            state_dtype=torch.float32,
        )
        # Make loss at the old path's FP32 -> BF16 boundary deterministic.
        initial_state.add_(0.00390625)
        meta = _metadata(lengths, [2, 5])
        expected, expected_state = _reference(
            x, weight, initial_state, meta[0], meta[3], dilation=4
        )
        actual_state = initial_state.clone()
        actual = fused_qwen4_varlen_conv(
            x, weight, actual_state, meta[3], *meta[:3], dilation=4
        )

        torch.testing.assert_close(
            actual.float(), expected.float(), rtol=0.02, atol=0.05
        )
        self.assertTrue(torch.equal(actual_state, expected_state))

    def test_metadata_requires_int64_and_same_cuda_device(self):
        x, weight, state = _inputs(3, 65, 5, kernel_size=3, dilation=4, seed=7)
        metadata = _metadata([1, 2], [2, 4])
        args = [x, weight, state, metadata[3], *metadata[:3], 4]

        for index in range(3, 7):
            invalid = list(args)
            invalid[index] = invalid[index].to(dtype=torch.int32)
            self.assertFalse(can_fuse_qwen4_varlen_conv(*invalid))

        invalid = list(args)
        invalid[1] = invalid[1].cpu()
        self.assertFalse(can_fuse_qwen4_varlen_conv(*invalid))
        if torch.cuda.device_count() > 1:
            invalid = list(args)
            invalid[1] = invalid[1].to("cuda:1")
            self.assertFalse(can_fuse_qwen4_varlen_conv(*invalid))

    def test_dispatch_is_limited_to_ordinary_bf16_prefill(self):
        x, weight, state = _inputs(3, 65, 5, kernel_size=3, dilation=4, seed=5)
        metadata = _metadata([1, 2], [2, 4])
        kernel_args = (x, weight, state, metadata[3], *metadata[:3], 4)
        dispatch_args = (
            x,
            weight,
            state,
            metadata[3],
            metadata[1],
            metadata[2],
            4,
        )
        self.assertTrue(can_fuse_qwen4_varlen_conv(*kernel_args))
        for mode in (
            ForwardMode.EXTEND,
            ForwardMode.MIXED,
        ):
            self.assertTrue(
                _use_qwen4_varlen_prefill(mode, metadata[0], *dispatch_args)
            )
        self.assertFalse(
            _use_qwen4_varlen_prefill(
                ForwardMode.TARGET_VERIFY, metadata[0], *dispatch_args
            )
        )
        self.assertFalse(
            can_fuse_qwen4_varlen_conv(
                x.float(), weight, state, metadata[3], *metadata[:3], 4
            )
        )
        with patch.object(
            qwen4_exp.envs.SGLANG_ENABLE_QWEN4_PLE_FUSION,
            "get",
            return_value=False,
        ):
            self.assertFalse(
                _use_qwen4_varlen_prefill(
                    ForwardMode.EXTEND, metadata[0], *dispatch_args
                )
            )
        with patch.object(qwen4_exp, "is_cuda", return_value=False, create=True):
            self.assertFalse(
                _use_qwen4_varlen_prefill(
                    ForwardMode.EXTEND, metadata[0], *dispatch_args
                )
            )

    def test_fused_verify_conv_numeric_strided_and_kernel_size_one(self):
        generator = torch.Generator(device="cuda").manual_seed(19)
        for kernel_size, dilation in ((4, 3), (5, 1), (1, 1)):
            for weight_dtype in (torch.bfloat16, torch.float32):
                for with_intermediate in (True, False):
                    for use_inter_indices in (False, True):
                        if use_inter_indices and not with_intermediate:
                            continue
                        with self.subTest(
                            kernel_size=kernel_size,
                            dilation=dilation,
                            weight_dtype=weight_dtype,
                            with_intermediate=with_intermediate,
                            use_inter_indices=use_inter_indices,
                        ):
                            requests, width, channels = 3, 4, 129
                            state_len = (kernel_size - 1) * dilation
                            x = torch.randn(
                                (requests * width, channels),
                                device="cuda",
                                dtype=torch.bfloat16,
                                generator=generator,
                            )
                            residual = torch.randn(
                                (requests * width, channels),
                                device="cuda",
                                dtype=torch.bfloat16,
                                generator=generator,
                            )
                            weight = torch.randn(
                                (channels, 1, kernel_size),
                                device="cuda",
                                dtype=weight_dtype,
                                generator=generator,
                            )
                            # Strided KVArena-style state slice
                            arena = torch.randn(
                                (6, channels + 32, state_len),
                                device="cuda",
                                dtype=torch.float32,
                                generator=generator,
                            )
                            state = arena[:, :channels, :]
                            state_indices = torch.tensor(
                                [2, 5, 0], device="cuda", dtype=torch.long
                            )
                            valid = torch.tensor(
                                [
                                    True,
                                    True,
                                    True,
                                    False,
                                    True,
                                    True,
                                    False,
                                    False,
                                    False,
                                    False,
                                    False,
                                    False,
                                ],
                                device="cuda",
                                dtype=torch.bool,
                            )
                            intermediate = (
                                torch.full(
                                    (6, width, channels, state_len),
                                    -9.0,
                                    device="cuda",
                                    dtype=torch.bfloat16,
                                )
                                if with_intermediate
                                else None
                            )
                            inter_indices = (
                                torch.tensor(
                                    [5, 1, 3],
                                    device="cuda",
                                    dtype=torch.int32
                                    if weight_dtype == torch.float32
                                    else torch.long,
                                )
                                if use_inter_indices
                                else None
                            )

                            self.assertTrue(
                                can_fuse_qwen4_verify_conv(
                                    x,
                                    residual,
                                    weight,
                                    state,
                                    state_indices,
                                    valid,
                                    width,
                                    dilation,
                                    intermediate,
                                    intermediate_state_indices=inter_indices,
                                )
                            )
                            actual = fused_qwen4_verify_conv(
                                x,
                                residual,
                                weight,
                                state,
                                state_indices,
                                valid,
                                width,
                                dilation,
                                intermediate,
                                intermediate_state_indices=inter_indices,
                            )

                            sel = state.index_select(0, state_indices).to(x.dtype)
                            conv_in = torch.cat(
                                [
                                    sel,
                                    x.view(requests, width, channels).transpose(1, 2),
                                ],
                                dim=-1,
                            )
                            conv_out = (
                                F.conv1d(
                                    conv_in.float(),
                                    weight.to(x.dtype).float(),
                                    dilation=dilation,
                                    groups=channels,
                                )
                                .transpose(1, 2)
                                .reshape(-1, channels)
                                .to(x.dtype)
                            )
                            ref = torch.where(
                                valid.unsqueeze(-1), F.silu(conv_out) + residual, 0
                            )
                            torch.testing.assert_close(
                                actual.float(), ref.float(), rtol=0.02, atol=0.05
                            )
                            if with_intermediate and state_len > 0:
                                expected_inter = (
                                    conv_in.unfold(2, state_len, 1)[:, :, 1 : width + 1]
                                    .permute(0, 2, 1, 3)
                                    .contiguous()
                                )
                                expected_inter = torch.where(
                                    valid.view(requests, width, 1, 1),
                                    expected_inter,
                                    torch.zeros_like(expected_inter),
                                )
                                if use_inter_indices:
                                    written_rows = set(inter_indices.tolist())
                                    for req_i, dst_row in enumerate(
                                        inter_indices.tolist()
                                    ):
                                        self.assertTrue(
                                            torch.equal(
                                                intermediate[dst_row],
                                                expected_inter[req_i],
                                            )
                                        )
                                    for untouched_row in range(intermediate.shape[0]):
                                        if untouched_row not in written_rows:
                                            self.assertTrue(
                                                bool(
                                                    (
                                                        intermediate[untouched_row]
                                                        == -9.0
                                                    ).all()
                                                )
                                            )
                                else:
                                    self.assertTrue(
                                        torch.equal(
                                            intermediate[:requests], expected_inter
                                        )
                                    )

    def test_fused_verify_conv_empty_nan_and_cuda_graph(self):
        requests, width, channels, kernel_size, dilation = 2, 4, 128, 4, 3
        state_len = (kernel_size - 1) * dilation
        weight = torch.randn(
            (channels, 1, kernel_size), device="cuda", dtype=torch.bfloat16
        )
        state = torch.randn(
            (6, channels, state_len), device="cuda", dtype=torch.bfloat16
        )

        # Empty tokens=0 early return
        empty_x = torch.empty((0, channels), device="cuda", dtype=torch.bfloat16)
        empty_idx = torch.empty((0,), device="cuda", dtype=torch.long)
        empty_valid = torch.empty((0,), device="cuda", dtype=torch.bool)
        empty_out = fused_qwen4_verify_conv(
            empty_x,
            empty_x,
            weight,
            state,
            empty_idx,
            empty_valid,
            width,
            dilation,
            None,
        )
        self.assertEqual(empty_out.shape, (0, channels))

        # NaN, -inf, and +inf propagation through _silu_bf16
        x_edge = torch.randn(
            (requests * width, channels), device="cuda", dtype=torch.bfloat16
        )
        res_edge = torch.zeros_like(x_edge)
        x_edge[0, 0] = float("nan")
        x_edge[0, 1] = float("-inf")
        x_edge[0, 2] = float("inf")
        w_one = torch.ones((channels, 1, 1), device="cuda", dtype=torch.bfloat16)
        s_empty = torch.empty((6, channels, 0), device="cuda", dtype=torch.bfloat16)
        valid_all = torch.ones((requests * width,), device="cuda", dtype=torch.bool)
        idx = torch.tensor([1, 2], device="cuda", dtype=torch.long)
        edge_out = fused_qwen4_verify_conv(
            x_edge, res_edge, w_one, s_empty, idx, valid_all, width, 1, None
        )
        self.assertTrue(torch.isnan(edge_out[0, 0]))
        self.assertTrue(torch.isnan(edge_out[0, 1]))
        self.assertTrue(bool(torch.isinf(edge_out[0, 2]) and edge_out[0, 2] > 0))
        self.assertFalse(torch.isnan(edge_out[1]).any())

        # CUDA graph capture and replay
        x = torch.randn(
            (requests * width, channels), device="cuda", dtype=torch.bfloat16
        )
        res = torch.randn_like(x)
        inter_graph = torch.zeros(
            (6, width, channels, state_len), device="cuda", dtype=torch.bfloat16
        )
        inter_ref = torch.zeros_like(inter_graph)
        fused_qwen4_verify_conv(
            x, res, weight, state, idx, valid_all, width, dilation, inter_graph
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out = fused_qwen4_verify_conv(
                x, res, weight, state, idx, valid_all, width, dilation, inter_graph
            )
        inter_graph.zero_()
        x.normal_()
        res.normal_()
        graph.replay()
        ref_out = fused_qwen4_verify_conv(
            x, res, weight, state, idx, valid_all, width, dilation, inter_ref
        )
        self.assertTrue(torch.equal(g_out, ref_out))
        self.assertTrue(torch.equal(inter_graph, inter_ref))

    def test_fused_verify_conv_predicates_and_value_errors(self):
        requests, width, channels, kernel_size, dilation = 2, 4, 64, 4, 3
        state_len = (kernel_size - 1) * dilation
        x = torch.randn(
            (requests * width, channels), device="cuda", dtype=torch.bfloat16
        )
        res = torch.randn_like(x)
        weight = torch.randn(
            (channels, 1, kernel_size), device="cuda", dtype=torch.bfloat16
        )
        state = torch.randn(
            (6, channels, state_len), device="cuda", dtype=torch.bfloat16
        )
        idx = torch.tensor([1, 2], device="cuda", dtype=torch.long)
        valid = torch.ones((requests * width,), device="cuda", dtype=torch.bool)
        inter = torch.zeros(
            (6, width, channels, state_len), device="cuda", dtype=torch.bfloat16
        )
        args = (x, res, weight, state, idx, valid, width, dilation, inter)
        self.assertTrue(can_fuse_qwen4_verify_conv(*args))

        # Unsupported dtype, invalid width, bad intermediate_state_indices
        self.assertFalse(
            can_fuse_qwen4_verify_conv(
                x.half(), res.half(), weight, state, idx, valid, width, dilation, inter
            )
        )
        self.assertFalse(
            can_fuse_qwen4_verify_conv(
                x, res, weight, state, idx, valid, 0, dilation, inter
            )
        )
        self.assertFalse(
            can_fuse_qwen4_verify_conv(
                *args,
                intermediate_state_indices=torch.tensor(
                    [0, 1], device="cuda", dtype=torch.float32
                ),
            )
        )

        # Overlapping / expanded intermediate cache strides must be rejected
        expanded_inter = inter[:1].expand(6, width, channels, state_len)
        self.assertFalse(
            can_fuse_qwen4_verify_conv(
                x, res, weight, state, idx, valid, width, dilation, expanded_inter
            )
        )
        overlapping_inter = torch.as_strided(
            inter,
            size=(6, width, channels, state_len),
            stride=(width * channels, channels, 1, 1),
        )
        self.assertFalse(
            can_fuse_qwen4_verify_conv(
                x, res, weight, state, idx, valid, width, dilation, overlapping_inter
            )
        )

        # Out-of-range / negative slot & cache row sentinels do not write OOB
        before_inter = inter.clone()
        fused_qwen4_verify_conv(
            x,
            res,
            weight,
            state,
            torch.tensor([-1, 99], device="cuda", dtype=torch.long),
            valid,
            width,
            dilation,
            inter,
            intermediate_state_indices=torch.tensor(
                [-1, 99], device="cuda", dtype=torch.long
            ),
        )
        self.assertTrue(torch.equal(inter, before_inter))

        # Entry point raises ValueError on invalid inputs
        with self.assertRaises(ValueError):
            fused_qwen4_verify_conv(
                x.half(), res.half(), weight, state, idx, valid, width, dilation, inter
            )

    def test_ple_layer_forward_target_verify_dispatch_and_parity(self):
        """Verify Qwen4ExpPLELayer.forward engages fused_qwen4_verify_conv and matches unfused."""
        hidden_size, hc_count = 512, 2
        channels = hidden_size * hc_count
        kernel_size, dilation, width = 4, 3, 2
        state_len = (kernel_size - 1) * dilation
        requests = 2
        tokens = requests * width

        layer = qwen4_exp.Qwen4ExpPLELayer.__new__(qwen4_exp.Qwen4ExpPLELayer)
        torch.nn.Module.__init__(layer)
        layer.layer_id = 0
        layer.hidden_size = hidden_size
        layer.hc_count = hc_count
        layer.conv_channels = channels
        layer.short_conv_state_len = state_len
        layer.short_conv_dilation = dilation
        layer._prefetch_state = None
        layer.norm_key = qwen4_exp.Qwen4ExpPLEGroupedNorm(
            channels, eps=1e-6, group_size=hidden_size
        ).to(device="cuda", dtype=torch.bfloat16)
        layer.norm_query = qwen4_exp.Qwen4ExpPLEGroupedNorm(
            channels, eps=1e-6, group_size=hidden_size
        ).to(device="cuda", dtype=torch.bfloat16)
        layer.norm_conv = qwen4_exp.Qwen4ExpPLEGroupedNorm(
            channels, eps=1e-6, group_size=hidden_size
        ).to(device="cuda", dtype=torch.bfloat16)
        layer.conv1d = SimpleNamespace(
            weight=torch.randn(
                (channels, 1, kernel_size), device="cuda", dtype=torch.bfloat16
            )
        )
        layer.key_proj = lambda e: (
            e.repeat(1, hc_count) if e.shape[-1] == hidden_size else e,
            None,
        )
        layer.value_proj = lambda e: (e[:, :hidden_size], None)

        state = torch.randn(
            (6, channels, state_len), device="cuda", dtype=torch.bfloat16
        )
        windows = torch.zeros(
            (6, width, channels, state_len), device="cuda", dtype=torch.bfloat16
        )
        view = SimpleNamespace(
            layer_cache=lambda _: state,
            layer_intermediate_cache=lambda _: windows,
        )
        router = SimpleNamespace(
            read=lambda *_: SimpleNamespace(view=view, view_layer_id=0)
        )

        emb = torch.randn((tokens, hidden_size), device="cuda", dtype=torch.bfloat16)
        hs = torch.randn((tokens, channels), device="cuda", dtype=torch.bfloat16)
        fb = SimpleNamespace(
            _original_forward_mode=None,
            forward_mode=ForwardMode.TARGET_VERIFY,
            mamba_track_indices=None,
            mamba_track_mask=None,
        )
        batch = qwen4_exp._PLEBatch(
            mode=ForwardMode.TARGET_VERIFY,
            use_decode_fast_path=False,
            physical_tokens=tokens,
            processed_tokens=tokens,
            lengths=torch.full((requests,), width, device="cuda", dtype=torch.long),
            valid_rows=torch.ones(requests, device="cuda", dtype=torch.bool),
            tokens_per_seq=width,
            req_indices=torch.tensor([0, 0, 1, 1], device="cuda", dtype=torch.long),
            token_offsets=torch.tensor([0, 1, 0, 1], device="cuda", dtype=torch.long),
            valid_tokens=torch.tensor(
                [True, True, True, False], device="cuda", dtype=torch.bool
            ),
            state_indices=torch.tensor([1, 2], device="cuda", dtype=torch.long),
            query_start_loc=None,
            ngram_context=None,
            ngram_eos_token_id=None,
        )

        with (
            patch.object(qwen4_exp.layernorm_sp, "runs_sp", return_value=False),
            patch.object(
                qwen4_exp,
                "get_token_to_kv_pool",
                return_value=SimpleNamespace(layer_router=router),
            ),
            patch.object(
                qwen4_exp,
                "fused_qwen4_verify_conv",
                wraps=qwen4_exp.fused_qwen4_verify_conv,
            ) as mock_verify,
        ):
            windows.zero_()
            layer.ple_embedding = Mock(return_value=emb, enable_ple_fusion=True)
            out_on = layer(hs, fb, batch)
            win_on = windows[:requests].clone()
            self.assertEqual(mock_verify.call_count, 1)

            windows.zero_()
            layer.ple_embedding = Mock(return_value=emb, enable_ple_fusion=False)
            out_off = layer(hs, fb, batch)
            win_off = windows[:requests].clone()
            self.assertEqual(mock_verify.call_count, 1)

        torch.testing.assert_close(
            out_on.float(), out_off.float(), rtol=0.02, atol=0.05
        )
        self.assertTrue(torch.equal(win_on, win_off))

        # When layernorm_sp is active, TARGET_VERIFY must take the SP path and
        # skip fused_qwen4_verify_conv.
        with (
            patch.object(qwen4_exp.layernorm_sp, "runs_sp", return_value=True),
            patch.object(
                qwen4_exp.layernorm_sp,
                "shard_token_rows",
                side_effect=lambda x, **_: x,
            ),
            patch.object(
                qwen4_exp.layernorm_sp,
                "all_gather_token_rows",
                side_effect=lambda x, **_: x,
            ),
            patch.object(
                qwen4_exp,
                "get_parallel",
                return_value=SimpleNamespace(tp_group=None),
            ),
            patch.object(
                qwen4_exp,
                "get_token_to_kv_pool",
                return_value=SimpleNamespace(layer_router=router),
            ),
            patch.object(
                qwen4_exp,
                "fused_qwen4_verify_conv",
                wraps=qwen4_exp.fused_qwen4_verify_conv,
            ) as mock_verify_sp,
        ):
            windows.zero_()
            layer.ple_embedding = Mock(return_value=emb, enable_ple_fusion=True)
            out_sp = layer(hs, fb, batch)
            self.assertEqual(mock_verify_sp.call_count, 0)
            self.assertTrue(torch.equal(out_sp, out_off))


if __name__ == "__main__":
    unittest.main()
