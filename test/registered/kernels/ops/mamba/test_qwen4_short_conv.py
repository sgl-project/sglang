"""Correctness coverage for Qwen4 PLE short convolution."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from sglang.kernels.ops.mamba import qwen4_short_conv
from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
    fused_mamba_state_scatter_with_mask,
)
from sglang.kernels.ops.mamba.qwen4_short_conv import (
    can_fuse_qwen4_decode_conv,
    can_fuse_qwen4_short_conv_state,
    can_fuse_qwen4_varlen_conv,
    fused_qwen4_decode_conv,
    fused_qwen4_short_conv_state,
    fused_qwen4_varlen_conv,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import qwen4_exp
from sglang.srt.models.qwen4_exp import _use_qwen4_varlen_prefill
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=25, stage="base-b-kernel-unit", runner_config="1-gpu-small")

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
        layer.ple_embedding = Mock(return_value=2 * x)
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
        self.assertFalse(
            _use_qwen4_varlen_prefill(ForwardMode.EXTEND, None, *dispatch_args)
        )
        with patch.object(qwen4_exp, "is_cuda", return_value=False, create=True):
            self.assertFalse(
                _use_qwen4_varlen_prefill(
                    ForwardMode.EXTEND, metadata[0], *dispatch_args
                )
            )

    def test_fused_decode_conv_matches_reference_and_updates_slots(self):
        generator = torch.Generator(device="cuda").manual_seed(11)
        for kernel_size, dilation in ((4, 3), (1, 1)):
            for state_dtype in (torch.bfloat16, torch.float32):
                for weight_dtype in (torch.bfloat16, torch.float32):
                    for with_residual in (False, True):
                        with self.subTest(
                            kernel_size=kernel_size,
                            dilation=dilation,
                            state_dtype=state_dtype,
                            weight_dtype=weight_dtype,
                            with_residual=with_residual,
                        ):
                            bs, channels = 5, 257
                            state_len = (kernel_size - 1) * dilation
                            x = torch.randn(
                                (bs, channels),
                                device="cuda",
                                dtype=torch.bfloat16,
                                generator=generator,
                            )
                            residual = (
                                torch.randn(
                                    (bs, channels),
                                    device="cuda",
                                    dtype=torch.bfloat16,
                                    generator=generator,
                                )
                                if with_residual
                                else None
                            )
                            weight = torch.randn(
                                (channels, 1, kernel_size),
                                device="cuda",
                                dtype=weight_dtype,
                                generator=generator,
                            )
                            # Use a strided KVArena-style slice when state_len > 0.
                            arena = torch.randn(
                                (12, channels + 32, state_len),
                                device="cuda",
                                dtype=state_dtype,
                                generator=generator,
                            )
                            state = arena[:, :channels, :]
                            state_indices = torch.tensor(
                                [2, 5, 0, 7, 0], device="cuda", dtype=torch.long
                            )
                            track_indices = torch.tensor(
                                [9, 0, 11, 10, 0], device="cuda", dtype=torch.long
                            )

                            ref_state = state.clone()
                            sel = ref_state.index_select(0, state_indices).to(x.dtype)
                            conv_in = torch.cat([sel, x.unsqueeze(-1)], dim=-1)
                            conv_out = (
                                F.conv1d(
                                    conv_in.float(),
                                    weight.to(x.dtype).float(),
                                    dilation=dilation,
                                    groups=channels,
                                )
                                .squeeze(-1)
                                .to(x.dtype)
                            )
                            ref_out = F.silu(conv_out)
                            if residual is not None:
                                ref_out = ref_out + residual
                            next_state = conv_in[:, :, 1:].to(state_dtype)
                            for idx, slot in enumerate(state_indices.tolist()):
                                if slot != 0:
                                    ref_state[slot] = next_state[idx]
                            for idx, slot in enumerate(track_indices.tolist()):
                                if slot != 0:
                                    ref_state[slot] = next_state[idx]

                            actual_state = state.clone()
                            self.assertTrue(
                                can_fuse_qwen4_decode_conv(
                                    x,
                                    weight,
                                    actual_state,
                                    state_indices,
                                    dilation,
                                    residual=residual,
                                    track_indices=track_indices,
                                )
                            )
                            actual_out = fused_qwen4_decode_conv(
                                x,
                                weight,
                                actual_state,
                                state_indices,
                                dilation,
                                residual=residual,
                                track_indices=track_indices,
                            )
                            torch.testing.assert_close(
                                actual_out.float(),
                                ref_out.float(),
                                rtol=0.02,
                                atol=0.05,
                            )
                            self.assertTrue(torch.equal(actual_state, ref_state))

    def test_fused_decode_conv_empty_nan_and_cuda_graph(self):
        channels, kernel_size, dilation = 128, 4, 3
        state_len = (kernel_size - 1) * dilation
        empty_x = torch.empty((0, channels), device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(
            (channels, 1, kernel_size), device="cuda", dtype=torch.bfloat16
        )
        state = torch.randn(
            (6, channels, state_len), device="cuda", dtype=torch.bfloat16
        )
        empty_idx = torch.empty((0,), device="cuda", dtype=torch.long)
        out = fused_qwen4_decode_conv(empty_x, weight, state, empty_idx, dilation)
        self.assertEqual(out.shape, (0, channels))

        # Exhaustive normal bf16 + NaN + +/-inf bit-exact parity against F.silu
        all_bits = torch.arange(0, 65536, device="cuda", dtype=torch.int32).to(
            torch.uint16
        )
        all_bf16 = all_bits.view(torch.bfloat16)
        w_one = torch.ones((65536, 1, 1), device="cuda", dtype=torch.bfloat16)
        s_zero = torch.empty((2, 65536, 0), device="cuda", dtype=torch.bfloat16)
        act_silu = fused_qwen4_decode_conv(
            all_bf16.unsqueeze(0).contiguous(),
            w_one,
            s_zero,
            torch.tensor([1], device="cuda", dtype=torch.long),
            1,
        )[0]
        ref_silu = F.silu(all_bf16)
        # Check all values whose SiLU output is non-subnormal (exp >= 2, +/-0, +/-inf, NaN).
        exp_bits = (all_bits.to(torch.int32) >> 7) & 0xFF
        nonzero_normal = exp_bits >= 2
        both_nan = torch.isnan(act_silu) & torch.isnan(ref_silu)
        bit_match = (act_silu.view(torch.uint16) == ref_silu.view(torch.uint16)) | (
            both_nan
        )
        self.assertTrue(bool(bit_match[nonzero_normal].all()))
        self.assertTrue(bool((act_silu[all_bf16 == 0] == 0).all()))

        # CUDA graph capture and replay
        x = torch.randn((4, channels), device="cuda", dtype=torch.bfloat16)
        res = torch.randn((4, channels), device="cuda", dtype=torch.bfloat16)
        idx = torch.tensor([1, 2, 0, 4], device="cuda", dtype=torch.long)
        s_graph = state.clone()
        s_ref = state.clone()
        fused_qwen4_decode_conv(x, weight, s_graph.clone(), idx, dilation, residual=res)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out = fused_qwen4_decode_conv(
                x, weight, s_graph, idx, dilation, residual=res
            )
        s_graph.copy_(state)
        x.normal_()
        res.normal_()
        graph.replay()
        ref_out = fused_qwen4_decode_conv(x, weight, s_ref, idx, dilation, residual=res)
        self.assertTrue(torch.equal(g_out, ref_out))
        self.assertTrue(torch.equal(s_graph, s_ref))

    def test_packed_varlen_tail_fusion_and_kernel_size_one(self):
        for kernel_size, dilation in ((4, 3), (1, 1)):
            with self.subTest(kernel_size=kernel_size, dilation=dilation):
                lengths = [3, 5, 0]
                state_indices = [2, 4, 0]
                x, weight, initial_state = _inputs(
                    sum(lengths),
                    129,
                    6,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    seed=23,
                )
                residual = torch.randn_like(x)
                valid_tokens = torch.tensor(
                    [True, True, True, True, True, True, False, False],
                    device="cuda",
                    dtype=torch.bool,
                )
                meta = _metadata(lengths, state_indices)

                ref_state = initial_state.clone()
                conv_out = fused_qwen4_varlen_conv(
                    x, weight, ref_state, meta[3], *meta[:3], dilation=dilation
                )
                ref_out = torch.where(
                    valid_tokens.unsqueeze(-1), F.silu(conv_out) + residual, 0
                )

                act_state = initial_state.clone()
                act_out = fused_qwen4_varlen_conv(
                    x,
                    weight,
                    act_state,
                    meta[3],
                    *meta[:3],
                    dilation=dilation,
                    apply_silu=True,
                    residual=residual,
                    valid_tokens=valid_tokens,
                )
                self.assertTrue(torch.equal(act_out, ref_out))
                self.assertTrue(torch.equal(act_state, ref_state))

    def test_prefill_decode_bit_exact_equivalence(self):
        generator = torch.Generator(device="cuda").manual_seed(31)
        seq_len, channels, kernel_size, dilation = 4, 256, 4, 3
        state_len = (kernel_size - 1) * dilation
        x = torch.randn(
            (seq_len, channels),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        residual = torch.randn(
            (seq_len, channels),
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
        # Non-contiguous strided state simulating KVArena slice.
        arena = torch.randn(
            (6, channels + 64, state_len),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        base_state = arena[:, :channels, :]
        self.assertFalse(base_state.is_contiguous())

        prefill_state = base_state.clone()
        meta = _metadata([seq_len], [2])
        valid = torch.ones((seq_len,), device="cuda", dtype=torch.bool)
        prefill_out = fused_qwen4_varlen_conv(
            x,
            weight,
            prefill_state,
            meta[3],
            *meta[:3],
            dilation=dilation,
            apply_silu=True,
            residual=residual,
            valid_tokens=valid,
        )

        decode_state = base_state.clone()
        decode_idx = torch.tensor([2], device="cuda", dtype=torch.long)
        decode_outs = []
        for step in range(seq_len):
            decode_outs.append(
                fused_qwen4_decode_conv(
                    x[step : step + 1],
                    weight,
                    decode_state,
                    decode_idx,
                    dilation,
                    residual=residual[step : step + 1],
                )
            )
        decode_out = torch.cat(decode_outs, dim=0)

        self.assertTrue(torch.equal(prefill_out, decode_out))
        self.assertTrue(torch.equal(prefill_state, decode_state))

    def test_decode_and_varlen_predicates_and_sentinel_safety(self):
        channels, kernel_size, dilation = 64, 4, 3
        state_len = (kernel_size - 1) * dilation
        x = torch.randn((2, channels), device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(
            (channels, 1, kernel_size), device="cuda", dtype=torch.bfloat16
        )
        state = torch.randn(
            (4, channels, state_len), device="cuda", dtype=torch.bfloat16
        )
        before = state.clone()
        neg_idx = torch.tensor([-1, 99], device="cuda", dtype=torch.long)
        neg_track = torch.tensor([-1, 0], device="cuda", dtype=torch.long)
        fused_qwen4_decode_conv(
            x, weight, state, neg_idx, dilation, track_indices=neg_track
        )
        self.assertTrue(torch.equal(state, before))

        # Invalid inputs rejected by predicates and raise ValueError.
        # Overlapping / broadcast state strides must be rejected.
        expanded_state = state[:1].expand(4, channels, state_len)
        self.assertFalse(
            can_fuse_qwen4_decode_conv(
                x, weight, expanded_state, torch.tensor([1, 2], device="cuda"), dilation
            )
        )
        overlapping_state = torch.as_strided(
            state, size=(4, channels, state_len), stride=(channels, 1, 1)
        )
        self.assertFalse(
            can_fuse_qwen4_decode_conv(
                x,
                weight,
                overlapping_state,
                torch.tensor([1, 2], device="cuda"),
                dilation,
            )
        )
        meta_stride = _metadata([1, 1], [1, 2])
        self.assertFalse(
            can_fuse_qwen4_varlen_conv(
                x,
                weight,
                expanded_state,
                meta_stride[3],
                *meta_stride[:3],
                dilation,
            )
        )
        self.assertFalse(
            can_fuse_qwen4_varlen_conv(
                x,
                weight,
                overlapping_state,
                meta_stride[3],
                *meta_stride[:3],
                dilation,
            )
        )

        empty_c_x = torch.empty((2, 0), device="cuda", dtype=torch.bfloat16)
        empty_c_w = torch.empty(
            (0, 1, kernel_size), device="cuda", dtype=torch.bfloat16
        )
        empty_c_s = torch.empty((4, 0, state_len), device="cuda", dtype=torch.bfloat16)
        self.assertFalse(
            can_fuse_qwen4_decode_conv(
                empty_c_x, empty_c_w, empty_c_s, neg_idx, dilation
            )
        )
        self.assertFalse(
            can_fuse_qwen4_decode_conv(x.half(), weight, state, neg_idx, dilation)
        )
        with self.assertRaises(ValueError):
            fused_qwen4_decode_conv(x.half(), weight, state, neg_idx, dilation)

        meta = _metadata([1, 1], [1, 2])
        bad_valid = torch.ones((2,), device="cuda", dtype=torch.int32)
        self.assertFalse(
            can_fuse_qwen4_varlen_conv(
                x, weight, state, meta[3], *meta[:3], dilation, valid_tokens=bad_valid
            )
        )
        with self.assertRaises(ValueError):
            fused_qwen4_varlen_conv(
                x, weight, state, meta[3], *meta[:3], dilation, valid_tokens=bad_valid
            )

    def test_fused_decode_conv_updates_distinct_track_slots(self):
        """Positive coverage for decode HAS_TRACK writeback into distinct radix slots."""
        channels, kernel_size, dilation = 128, 4, 3
        state_len = (kernel_size - 1) * dilation
        generator = torch.Generator(device="cuda").manual_seed(77)
        x = torch.randn(
            (3, channels), device="cuda", dtype=torch.bfloat16, generator=generator
        )
        weight = torch.randn(
            (channels, 1, kernel_size),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        state = torch.randn(
            (10, channels, state_len),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        before = state.clone()
        state_indices = torch.tensor([1, 2, 0], device="cuda", dtype=torch.long)
        track_indices = torch.tensor([6, 0, 7], device="cuda", dtype=torch.long)

        fused_qwen4_decode_conv(
            x, weight, state, state_indices, dilation, track_indices=track_indices
        )

        # Expected shifted states for each row
        expected_row0 = torch.cat([before[1, :, 1:], x[0:1].T], dim=1)
        expected_row1 = torch.cat([before[2, :, 1:], x[1:2].T], dim=1)
        expected_row2 = torch.cat([before[0, :, 1:], x[2:3].T], dim=1)
        self.assertTrue(torch.equal(state[1], expected_row0))
        self.assertTrue(torch.equal(state[6], expected_row0))
        self.assertTrue(torch.equal(state[2], expected_row1))
        self.assertTrue(torch.equal(state[7], expected_row2))
        # Slot 0 and untouched slots remain unmodified
        self.assertTrue(torch.equal(state[0], before[0]))
        for untouched in (3, 4, 5, 8, 9):
            self.assertTrue(torch.equal(state[untouched], before[untouched]))

    def test_ple_layer_forward_decode_and_extend_dispatch_and_parity(self):
        """Verify Qwen4ExpPLELayer.forward engages fused decode/varlen paths and matches unfused."""
        hidden_size, hc_count = 512, 2
        channels = hidden_size * hc_count
        kernel_size, dilation = 4, 3
        state_len = (kernel_size - 1) * dilation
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
        view = SimpleNamespace(layer_cache=lambda _: state)
        router = SimpleNamespace(
            read=lambda *_: SimpleNamespace(view=view, view_layer_id=0)
        )

        for mode in (ForwardMode.DECODE, ForwardMode.EXTEND):
            with self.subTest(mode=mode):
                tokens = 2
                width = 1 if mode == ForwardMode.DECODE else 2
                emb = torch.randn(
                    (tokens, hidden_size), device="cuda", dtype=torch.bfloat16
                )
                hs = torch.randn(
                    (tokens, channels), device="cuda", dtype=torch.bfloat16
                )
                qsl = (
                    torch.tensor([0, 2], device="cuda", dtype=torch.long)
                    if mode == ForwardMode.EXTEND
                    else None
                )
                req_idx = (
                    torch.tensor([0, 1], device="cuda", dtype=torch.long)
                    if mode == ForwardMode.DECODE
                    else torch.tensor([0, 0], device="cuda", dtype=torch.long)
                )
                tok_off = (
                    torch.tensor([0, 0], device="cuda", dtype=torch.long)
                    if mode == ForwardMode.DECODE
                    else torch.tensor([0, 1], device="cuda", dtype=torch.long)
                )
                state_idx = (
                    torch.tensor([1, 2], device="cuda", dtype=torch.long)
                    if mode == ForwardMode.DECODE
                    else torch.tensor([1], device="cuda", dtype=torch.long)
                )
                fb = SimpleNamespace(
                    _original_forward_mode=None,
                    forward_mode=mode,
                    mamba_track_indices=None,
                    mamba_track_mask=None,
                )
                batch_on = qwen4_exp._PLEBatch(
                    mode=mode,
                    use_decode_fast_path=(mode == ForwardMode.DECODE),
                    physical_tokens=tokens,
                    processed_tokens=tokens,
                    lengths=torch.full(
                        (state_idx.numel(),), width, device="cuda", dtype=torch.long
                    ),
                    valid_rows=torch.ones(
                        state_idx.numel(), device="cuda", dtype=torch.bool
                    ),
                    tokens_per_seq=width,
                    req_indices=req_idx,
                    token_offsets=tok_off,
                    valid_tokens=torch.ones(tokens, device="cuda", dtype=torch.bool),
                    state_indices=state_idx,
                    query_start_loc=qsl,
                    ngram_context=None,
                    ngram_eos_token_id=None,
                )
                batch_off = qwen4_exp._PLEBatch(
                    mode=mode,
                    use_decode_fast_path=False,
                    physical_tokens=tokens,
                    processed_tokens=tokens,
                    lengths=batch_on.lengths,
                    valid_rows=batch_on.valid_rows,
                    tokens_per_seq=width,
                    req_indices=batch_on.req_indices,
                    token_offsets=batch_on.token_offsets,
                    valid_tokens=batch_on.valid_tokens,
                    state_indices=state_idx,
                    query_start_loc=qsl,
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
                        "fused_qwen4_decode_conv",
                        wraps=qwen4_exp.fused_qwen4_decode_conv,
                    ) as mock_dec,
                    patch.object(
                        qwen4_exp,
                        "fused_qwen4_varlen_conv",
                        wraps=qwen4_exp.fused_qwen4_varlen_conv,
                    ) as mock_varlen,
                ):
                    s_before = state.clone()
                    layer.ple_embedding = Mock(return_value=emb)
                    out_on = layer(hs, fb, batch_on)
                    s_on = state.clone()
                    if mode == ForwardMode.DECODE:
                        self.assertEqual(mock_dec.call_count, 1)
                        self.assertEqual(mock_varlen.call_count, 0)
                    else:
                        self.assertEqual(mock_dec.call_count, 0)
                        self.assertEqual(mock_varlen.call_count, 1)
                        self.assertIsNotNone(mock_varlen.call_args.kwargs["residual"])

                    state.copy_(s_before)
                    with (
                        patch.object(
                            qwen4_exp,
                            "can_fuse_qwen4_decode_conv",
                            return_value=False,
                        ),
                        patch.object(
                            qwen4_exp,
                            "_use_qwen4_varlen_prefill",
                            return_value=False,
                        ),
                    ):
                        out_off = layer(hs, fb, batch_off)
                    s_off = state.clone()
                    state.copy_(s_before)

                torch.testing.assert_close(
                    out_on.float(), out_off.float(), rtol=0.02, atol=0.05
                )
                self.assertTrue(torch.equal(s_on, s_off))

    def test_short_conv_cpu_fallback_without_ple_embedding(self):
        """Regression test: _short_conv fallback callers without ple_embedding still work."""
        channels, kernel_size, dilation = 4, 3, 1
        state_len = (kernel_size - 1) * dilation
        for mode, fast in (
            (ForwardMode.DECODE, True),
            (ForwardMode.EXTEND, False),
        ):
            with self.subTest(mode=mode, fast=fast):
                state = torch.randn((4, channels, state_len), dtype=torch.float32)
                x = torch.randn((2, channels), dtype=torch.float32)
                weight = torch.randn((channels, 1, kernel_size), dtype=torch.float32)
                layer = SimpleNamespace(
                    layer_id=0,
                    conv_channels=channels,
                    short_conv_state_len=state_len,
                    short_conv_dilation=dilation,
                    conv1d=SimpleNamespace(weight=weight),
                )
                view = SimpleNamespace(layer_cache=lambda _: state)
                router = SimpleNamespace(
                    read=lambda *_: SimpleNamespace(view=view, view_layer_id=0)
                )
                fb = SimpleNamespace(
                    forward_mode=mode,
                    mamba_track_indices=None,
                    mamba_track_mask=None,
                )
                qsl = (
                    torch.tensor([0, 2], dtype=torch.long)
                    if mode == ForwardMode.EXTEND
                    else None
                )
                state_idx = (
                    torch.tensor([1, 2], dtype=torch.long)
                    if mode == ForwardMode.DECODE
                    else torch.tensor([1], dtype=torch.long)
                )
                batch = qwen4_exp._PLEBatch(
                    mode=mode,
                    use_decode_fast_path=fast,
                    physical_tokens=2,
                    processed_tokens=2,
                    lengths=torch.tensor(
                        [1, 1] if mode == ForwardMode.DECODE else [2],
                        dtype=torch.long,
                    ),
                    valid_rows=torch.ones(state_idx.numel(), dtype=torch.bool),
                    tokens_per_seq=1 if mode == ForwardMode.DECODE else 2,
                    req_indices=torch.tensor(
                        [0, 1] if mode == ForwardMode.DECODE else [0, 0],
                        dtype=torch.long,
                    ),
                    token_offsets=torch.tensor(
                        [0, 0] if mode == ForwardMode.DECODE else [0, 1],
                        dtype=torch.long,
                    ),
                    valid_tokens=torch.ones(2, dtype=torch.bool),
                    state_indices=state_idx,
                    query_start_loc=qsl,
                    ngram_context=None,
                    ngram_eos_token_id=None,
                )
                with patch.object(
                    qwen4_exp,
                    "get_token_to_kv_pool",
                    return_value=SimpleNamespace(layer_router=router),
                ):
                    out = qwen4_exp.Qwen4ExpPLELayer._short_conv(layer, x, fb, batch)
                self.assertEqual(out.shape, (2, channels))

    def test_rocm_decode_fallback_uses_state_only_triton_helper(self):
        """When fused_qwen4_decode_conv is unavailable (e.g. ROCm), decode keeps fused_qwen4_short_conv_state."""
        channels, kernel_size, dilation = 128, 4, 3
        state_len = (kernel_size - 1) * dilation
        generator = torch.Generator(device="cuda").manual_seed(41)
        x = torch.randn(
            (3, channels), device="cuda", dtype=torch.bfloat16, generator=generator
        )
        weight = torch.randn(
            (channels, 1, kernel_size),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        state = torch.randn(
            (6, channels, state_len),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        state_idx = torch.tensor([1, 2, 0], device="cuda", dtype=torch.long)
        ref_state = state.clone()
        sel = ref_state.index_select(0, state_idx)
        conv_in = torch.cat([sel, x.unsqueeze(-1)], dim=-1)
        ref_out = F.silu(
            F.conv1d(conv_in, weight, dilation=dilation, groups=channels).squeeze(-1)
        )
        next_s = conv_in[:, :, 1:]
        for row, slot in enumerate(state_idx.tolist()):
            if slot != 0:
                ref_state[slot] = next_s[row]

        layer = SimpleNamespace(
            layer_id=0,
            conv_channels=channels,
            short_conv_state_len=state_len,
            short_conv_dilation=dilation,
            conv1d=SimpleNamespace(weight=weight),
        )
        view = SimpleNamespace(layer_cache=lambda _: state)
        router = SimpleNamespace(
            read=lambda *_: SimpleNamespace(view=view, view_layer_id=0)
        )
        fb = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            mamba_track_indices=None,
            mamba_track_mask=None,
        )
        batch = qwen4_exp._PLEBatch(
            mode=ForwardMode.DECODE,
            use_decode_fast_path=True,
            physical_tokens=3,
            processed_tokens=3,
            lengths=torch.ones(3, device="cuda", dtype=torch.long),
            valid_rows=torch.tensor([True, True, False], device="cuda"),
            tokens_per_seq=1,
            req_indices=torch.arange(3, device="cuda", dtype=torch.long),
            token_offsets=torch.zeros(3, device="cuda", dtype=torch.long),
            valid_tokens=torch.tensor([True, True, False], device="cuda"),
            state_indices=state_idx,
            query_start_loc=None,
            ngram_context=None,
            ngram_eos_token_id=None,
            track_targets_ready=True,
        )
        self.assertTrue(can_fuse_qwen4_short_conv_state(state, state_idx, x))
        with (
            patch.object(qwen4_short_conv, "_IS_NVIDIA_CUDA", False),
            patch.object(
                qwen4_exp,
                "get_token_to_kv_pool",
                return_value=SimpleNamespace(layer_router=router),
            ),
            patch.object(
                qwen4_exp,
                "fused_qwen4_short_conv_state",
                wraps=fused_qwen4_short_conv_state,
            ) as mock_state_kernel,
        ):
            self.assertFalse(
                can_fuse_qwen4_decode_conv(x, weight, state, state_idx, dilation)
            )
            actual_out = qwen4_exp.Qwen4ExpPLELayer._short_conv(layer, x, fb, batch)
            self.assertEqual(mock_state_kernel.call_count, 1)

        self.assertTrue(torch.equal(actual_out, ref_out))
        self.assertTrue(torch.equal(state, ref_state))

    def test_ple_track_targets_cached_once_per_batch(self):
        """_prepare_ple_batch computes track targets once and reuses them without recomputation."""
        track_slots = torch.tensor([-1, 5, 6], device="cuda", dtype=torch.long)
        track_mask = torch.tensor([True, True, False], device="cuda", dtype=torch.bool)
        fb = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            _original_forward_mode=None,
            tbo_parent_token_range=None,
            spec_algorithm=None,
            spec_info=None,
            global_num_token_non_padded_cpu=None,
            extend_seq_lens_cpu=None,
            out_cache_loc=torch.tensor([1, 2, 3], device="cuda", dtype=torch.long),
            mamba_track_indices=track_slots,
            mamba_track_mask=track_mask,
        )
        attn_backend = SimpleNamespace(
            forward_state_slots=lambda n, _: SimpleNamespace(
                working=torch.tensor([1, 2, 3], device="cuda", dtype=torch.long)
            ),
            linear_attn_backend=SimpleNamespace(state_tracking_indices=track_slots),
        )
        with (
            patch.object(qwen4_exp, "get_attn_backend", return_value=attn_backend),
            patch.object(
                qwen4_exp,
                "get_req_to_token_pool",
                return_value=SimpleNamespace(ple_window_cache=None),
            ),
            patch.object(
                qwen4_exp,
                "_compute_ple_track_targets",
                wraps=qwen4_exp._compute_ple_track_targets,
            ) as mock_compute,
        ):
            batch = qwen4_exp._prepare_ple_batch(
                torch.tensor([10, 11, 12], device="cuda", dtype=torch.long),
                fb,
                ngram_size=None,
                ngram_eos_token_id=None,
            )
            self.assertEqual(mock_compute.call_count, 1)
            self.assertTrue(batch.track_targets_ready)
            first = qwen4_exp._ple_track_targets(fb, batch)
            second = qwen4_exp._ple_track_targets(fb, batch)
            # Reused with zero additional _compute_ple_track_targets calls.
            self.assertEqual(mock_compute.call_count, 1)
            self.assertIsNotNone(first)
            self.assertIs(first[0], second[0])
            self.assertIs(first[1], second[1])
            self.assertEqual(first[0].tolist(), [0, 5, 0])


if __name__ == "__main__":
    unittest.main()
