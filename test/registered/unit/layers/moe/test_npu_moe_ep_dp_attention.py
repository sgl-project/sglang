"""Unit tests for NPU native MoE Expert Parallelism and DP-Attention integration."""

from __future__ import annotations

import sys
import types
import unittest
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import sglang.srt.layers.quantization  # noqa: E402, F401
from sglang.srt.hardware_backend.npu.moe import (  # noqa: E402
    standard_dispatch as ascend_dispatch,
)
from sglang.srt.hardware_backend.npu.moe.routing import (  # noqa: E402
    INT8_QUANT_MODE,
    RoutedTokens,
    compact_ep_routed_tokens,
    mask_dp_max_len_pad_rows,
    npu_moe_token_unpermute,
)
from sglang.srt.layers import dp_attention as dp_attn_mod  # noqa: E402
from sglang.srt.layers.dp_attention import (  # noqa: E402
    DpPaddingMode,
    dp_reduce_scatter_tensor,
    mask_dp_pad_moe_topk_ids,
    set_dp_buffer_len,
    set_dp_buffer_len_from_batch,
)
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig  # noqa: E402
from sglang.srt.layers.moe.moe_runner.ascend import (  # noqa: E402
    AscendQuantInfo,
    AscendRunnerOutput,
    post_permute_ascend_to_standard,
    pre_permute_standard_to_ascend,
)
from sglang.srt.layers.moe.token_dispatcher.standard import (  # noqa: E402
    StandardDispatcher,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput  # noqa: E402
from sglang.srt.layers.moe.utils import (  # noqa: E402
    MoeA2ABackend,
    MoeRunnerBackend,
    should_use_dp_reduce_scatterv,
)
from sglang.srt.runtime_context import get_flags, get_parallel  # noqa: E402

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def _cpu_dynamic_quant_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if x.numel() == 0:
        return (
            torch.empty(x.shape, dtype=torch.int8, device=x.device),
            torch.empty((x.shape[0],), dtype=torch.float32, device=x.device),
        )
    xf = x.to(torch.float32)
    amax = xf.abs().amax(dim=-1)
    scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
    qx = torch.clamp(torch.round(xf / scale.unsqueeze(-1)), -128, 127).to(torch.int8)
    return qx, scale


def _cpu_npu_moe_init_routing_v2(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    expert_num: int,
    expert_tokens_num_type: int = 1,
    expert_tokens_num_flag: bool = True,
    row_idx_type: int = 0,
    active_expert_range: list[int] | None = None,
    quant_mode: int = -1,
    active_num: int | None = None,
    scale: torch.Tensor | None = None,
    x_dtype: torch.dtype | None = None,
):
    del (
        expert_tokens_num_type,
        expert_tokens_num_flag,
        row_idx_type,
        active_num,
        x_dtype,
    )
    num_tokens, hidden_dim = hidden_states.shape
    top_k = topk_ids.shape[1]
    total_slots = num_tokens * topk_ids.shape[1]
    ep_start, ep_end = active_expert_range or [0, expert_num]
    num_local_experts = ep_end - ep_start

    if quant_mode == INT8_QUANT_MODE:
        src_tokens, src_scale = _cpu_dynamic_quant_int8(hidden_states)
        out_hs = torch.zeros(
            (total_slots, hidden_dim), dtype=torch.int8, device=hidden_states.device
        )
        out_scale = torch.zeros(
            (total_slots,), dtype=torch.float32, device=hidden_states.device
        )
    else:
        src_tokens = hidden_states
        src_scale = scale
        out_hs = torch.zeros(
            (total_slots, hidden_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        out_scale = (
            torch.zeros(
                (total_slots,), dtype=torch.float32, device=hidden_states.device
            )
            if scale is not None
            else torch.empty((0,), dtype=torch.float32, device=hidden_states.device)
        )

    expanded_row_idx = torch.full(
        (total_slots,), -1, dtype=torch.int32, device=hidden_states.device
    )
    expert_tokens = torch.zeros(
        (num_local_experts,), dtype=torch.int64, device=hidden_states.device
    )
    cursor = 0
    for local_idx, global_eid in enumerate(range(ep_start, ep_end)):
        matches = (topk_ids == global_eid).nonzero(as_tuple=False)
        expert_tokens[local_idx] = matches.shape[0]
        for pair in matches:
            tok_i = int(pair[0].item())
            k_i = int(pair[1].item())
            flat_pos = tok_i * top_k + k_i
            out_hs[cursor] = src_tokens[tok_i]
            if quant_mode == INT8_QUANT_MODE or src_scale is not None:
                assert src_scale is not None
                out_scale[cursor] = src_scale[tok_i]
            expanded_row_idx[flat_pos] = cursor
            cursor += 1
    return out_hs, expanded_row_idx, expert_tokens, out_scale


def _cpu_npu_moe_finalize_routing(
    hidden_states: torch.Tensor,
    skip1=None,
    skip2=None,
    bias=None,
    scales: torch.Tensor | None = None,
    expanded_src_to_dst_row: torch.Tensor | None = None,
    export_for_source_row: torch.Tensor | None = None,
    drop_pad_mode: int = 2,
) -> torch.Tensor:
    del skip1, skip2, bias, drop_pad_mode
    assert expanded_src_to_dst_row is not None
    if scales is None:
        out = torch.zeros_like(hidden_states)
        out[expanded_src_to_dst_row.long()] = hidden_states
        return out
    num_tokens, top_k = scales.shape
    hidden_dim = hidden_states.shape[-1]
    idx_2d = expanded_src_to_dst_row.view(num_tokens, top_k)
    out = hidden_states.new_zeros((num_tokens, hidden_dim), dtype=torch.float32)
    for t in range(num_tokens):
        for k in range(top_k):
            if (
                export_for_source_row is not None
                and int(export_for_source_row[t, k]) < 0
            ):
                continue
            dst = int(idx_2d[t, k].item())
            if 0 <= dst < hidden_states.shape[0]:
                out[t] += hidden_states[dst].float() * float(scales[t, k].item())
    return out.to(hidden_states.dtype)


def _cpu_npu_moe_token_unpermute(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor | None = None,
) -> torch.Tensor:
    if permuted_tokens.shape[0] == 0:
        raise AssertionError(
            "npu_moe_token_unpermute must guard empty permuted_tokens before CANN op"
        )
    if bool((sorted_indices < 0).any()):
        raise AssertionError(
            "npu_moe_token_unpermute must replace negative sorted_indices with sentinel"
        )
    num_expanded, hidden_dim = permuted_tokens.shape
    padded = torch.cat(
        [permuted_tokens, permuted_tokens.new_zeros((1, hidden_dim))], dim=0
    )
    if probs is None:
        return padded.index_select(0, sorted_indices.long())
    num_tokens, top_k = probs.shape
    gathered = padded.index_select(0, sorted_indices.long()).view(
        num_tokens, top_k, hidden_dim
    )
    weighted = (gathered.float() * probs.float().unsqueeze(-1)).sum(dim=1)
    return weighted.to(permuted_tokens.dtype)


@contextmanager
def _mock_npu_routing_ops():
    fake_torch_npu = types.ModuleType("torch_npu")
    fake_torch_npu.npu_moe_token_unpermute = _cpu_npu_moe_token_unpermute
    npu_ops = SimpleNamespace(
        npu_moe_init_routing_v2=_cpu_npu_moe_init_routing_v2,
        npu_moe_finalize_routing=_cpu_npu_moe_finalize_routing,
        npu_moe_token_unpermute=_cpu_npu_moe_token_unpermute,
    )
    with ExitStack() as stack:
        stack.enter_context(mock.patch.dict(sys.modules, {"torch_npu": fake_torch_npu}))
        stack.enter_context(mock.patch.object(torch.ops, "npu", npu_ops, create=True))
        yield


def _run_local_swiglu_experts(
    permuted_hs: torch.Tensor,
    permuted_scale: torch.Tensor | None,
    expert_tokens: torch.Tensor,
    w13_local: torch.Tensor,
    w2_local: torch.Tensor,
    w13_scale_local: torch.Tensor | None = None,
    w2_scale_local: torch.Tensor | None = None,
) -> torch.Tensor:
    out = torch.zeros(
        (permuted_hs.shape[0], w2_local.shape[1]),
        dtype=torch.bfloat16,
        device=permuted_hs.device,
    )
    cursor = 0
    for le in range(int(expert_tokens.numel())):
        cnt = int(expert_tokens[le].item())
        if cnt == 0:
            continue
        sub = permuted_hs[cursor : cursor + cnt]
        if permuted_scale is not None:
            assert w13_scale_local is not None and w2_scale_local is not None
            s_in = permuted_scale[cursor : cursor + cnt].unsqueeze(-1)
            gate_up = (sub.float() @ w13_local[le].float().T) * (
                s_in * w13_scale_local[le].unsqueeze(0)
            )
            gate, up = gate_up.chunk(2, dim=-1)
            act_q, act_s = _cpu_dynamic_quant_int8(F.silu(gate) * up)
            down = (act_q.float() @ w2_local[le].float().T) * (
                act_s.unsqueeze(-1) * w2_scale_local[le].unsqueeze(0)
            )
        else:
            gate_up = sub.float() @ w13_local[le].float().T
            gate, up = gate_up.chunk(2, dim=-1)
            down = (F.silu(gate) * up) @ w2_local[le].float().T
        out[cursor : cursor + cnt] = down.to(torch.bfloat16)
        cursor += cnt
    return out


class TestNpuMoeEpAndDpAttention(CustomTestCase):
    def setUp(self) -> None:
        self.addCleanup(set_dp_buffer_len, 0, 0, False)

    def test_should_use_dp_reduce_scatterv_disabled_on_npu(self) -> None:
        with (
            get_flags().dp.override(enabled=True),
            get_flags().moe.override(
                a2a_backend=MoeA2ABackend.NONE,
                runner_backend=MoeRunnerBackend.ASCEND,
            ),
            get_parallel().override(attn_dp_size=4, tp_size=4, moe_ep_size=4),
        ):
            with mock.patch("sglang.srt.layers.moe.utils.is_npu", return_value=False):
                self.assertTrue(should_use_dp_reduce_scatterv())
            with mock.patch("sglang.srt.layers.moe.utils.is_npu", return_value=True):
                self.assertFalse(should_use_dp_reduce_scatterv())

    def test_standard_dispatcher_expert_id_mode_for_ascend(self) -> None:
        with (
            get_flags().moe.override(runner_backend=MoeRunnerBackend.ASCEND),
            get_parallel().override(moe_ep_size=4, moe_ep_rank=2),
        ):
            cfg_no_shared = MoeRunnerConfig(
                num_experts=16,
                num_local_experts=4,
                num_fused_shared_experts=0,
                runner_backend=MoeRunnerBackend.ASCEND,
            )
            disp_no_shared = StandardDispatcher(cfg_no_shared)
            self.assertTrue(disp_no_shared.skip_local_expert_mapping)
            self.assertFalse(disp_no_shared.prebuild_pending)

            cfg_with_shared = MoeRunnerConfig(
                num_experts=17,
                num_local_experts=5,
                num_fused_shared_experts=1,
                runner_backend=MoeRunnerBackend.ASCEND,
            )
            disp_with_shared = StandardDispatcher(cfg_with_shared)
            self.assertFalse(disp_with_shared.skip_local_expert_mapping)
            self.assertTrue(disp_with_shared.prebuild_pending)

    def test_standard_to_ascend_ep_matches_single_rank_bf16_and_w8a8(self) -> None:
        torch.manual_seed(42)
        num_tokens, hidden_size, inter_size = 7, 32, 16
        num_experts, top_k, ep_size = 16, 4, 4
        num_local = num_experts // ep_size

        hs = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16)
        logits = torch.randn(num_tokens, num_experts, dtype=torch.float32)
        topk_vals, topk_ids = torch.topk(logits, k=top_k, dim=-1)
        topk_weights = torch.softmax(topk_vals, dim=-1).to(torch.bfloat16)
        topk_out = StandardTopKOutput(
            topk_weights=topk_weights,
            topk_ids=topk_ids.to(torch.int32),
            router_logits=logits,
        )

        w13_bf16 = (
            torch.randn(num_experts, 2 * inter_size, hidden_size, dtype=torch.bfloat16)
            * 0.1
        )
        w2_bf16 = (
            torch.randn(num_experts, hidden_size, inter_size, dtype=torch.bfloat16)
            * 0.1
        )
        w13_i8 = torch.randint(
            -32, 32, (num_experts, 2 * inter_size, hidden_size), dtype=torch.int8
        )
        w2_i8 = torch.randint(
            -32, 32, (num_experts, hidden_size, inter_size), dtype=torch.int8
        )
        w13_s = torch.rand(num_experts, 2 * inter_size, dtype=torch.float32) * 0.02
        w2_s = torch.rand(num_experts, hidden_size, dtype=torch.float32) * 0.02
        dummy_qinfo = AscendQuantInfo(w13_weight=w13_bf16, w2_weight=w2_bf16)

        with _mock_npu_routing_ops():
            for dtype_name in ("bf16", "int8"):
                with self.subTest(dispatch_dtype=dtype_name):
                    # 1. Single-rank EP=1 reference
                    ref_layer = torch.nn.Module()
                    ref_layer.moe_ep_size = 1
                    ref_layer.moe_ep_rank = 0
                    ascend_dispatch.set_dispatch_dtype(ref_layer, dtype_name)
                    ref_cfg = MoeRunnerConfig(
                        num_experts=num_experts,
                        num_local_experts=num_experts,
                        hidden_size=hidden_size,
                        top_k=top_k,
                        num_fused_shared_experts=0,
                        runner_backend=MoeRunnerBackend.ASCEND,
                        layer=ref_layer,
                    )
                    with (
                        get_flags().moe.override(
                            runner_backend=MoeRunnerBackend.ASCEND
                        ),
                        get_parallel().override(moe_ep_size=1, moe_ep_rank=0),
                    ):
                        ref_disp = StandardDispatcher(ref_cfg)
                        ref_d_out = ref_disp.dispatch(hs, topk_out)
                        ref_state: dict = {}
                        ref_r_in = pre_permute_standard_to_ascend(
                            ref_d_out, dummy_qinfo, ref_cfg, ref_state
                        )
                        if dtype_name == "int8":
                            ref_gmm = _run_local_swiglu_experts(
                                ref_r_in.hidden_states,
                                ref_r_in.hidden_states_scale,
                                ref_r_in.expert_tokens,
                                w13_i8,
                                w2_i8,
                                w13_s,
                                w2_s,
                            )
                        else:
                            ref_gmm = _run_local_swiglu_experts(
                                ref_r_in.hidden_states,
                                None,
                                ref_r_in.expert_tokens,
                                w13_bf16,
                                w2_bf16,
                            )
                        ref_comb = post_permute_ascend_to_standard(
                            AscendRunnerOutput(hidden_states=ref_gmm),
                            dummy_qinfo,
                            ref_cfg,
                            ref_state,
                        )
                        expected = ref_disp.combine(ref_comb)

                    # 2. Multi-rank EP=4 execution + AllReduce sum across EP ranks
                    ep_partials = []
                    for ep_rank in range(ep_size):
                        ep_layer = torch.nn.Module()
                        ep_layer.moe_ep_size = ep_size
                        ep_layer.moe_ep_rank = ep_rank
                        ascend_dispatch.set_dispatch_dtype(ep_layer, dtype_name)
                        ep_cfg = MoeRunnerConfig(
                            num_experts=num_experts,
                            num_local_experts=num_local,
                            hidden_size=hidden_size,
                            top_k=top_k,
                            num_fused_shared_experts=0,
                            runner_backend=MoeRunnerBackend.ASCEND,
                            layer=ep_layer,
                        )
                        e0, e1 = ep_rank * num_local, (ep_rank + 1) * num_local
                        with (
                            get_flags().moe.override(
                                runner_backend=MoeRunnerBackend.ASCEND
                            ),
                            get_parallel().override(
                                moe_ep_size=ep_size, moe_ep_rank=ep_rank
                            ),
                        ):
                            disp = StandardDispatcher(ep_cfg)
                            d_out = disp.dispatch(hs, topk_out)
                            state: dict = {}
                            r_in = pre_permute_standard_to_ascend(
                                d_out, dummy_qinfo, ep_cfg, state
                            )
                            self.assertEqual(
                                tuple(r_in.expert_tokens.shape), (num_local,)
                            )
                            if dtype_name == "int8":
                                gmm_out = _run_local_swiglu_experts(
                                    r_in.hidden_states,
                                    r_in.hidden_states_scale,
                                    r_in.expert_tokens,
                                    w13_i8[e0:e1],
                                    w2_i8[e0:e1],
                                    w13_s[e0:e1],
                                    w2_s[e0:e1],
                                )
                            else:
                                gmm_out = _run_local_swiglu_experts(
                                    r_in.hidden_states,
                                    None,
                                    r_in.expert_tokens,
                                    w13_bf16[e0:e1],
                                    w2_bf16[e0:e1],
                                )
                            comb_in = post_permute_ascend_to_standard(
                                AscendRunnerOutput(hidden_states=gmm_out),
                                dummy_qinfo,
                                ep_cfg,
                                state,
                            )
                            ep_partials.append(disp.combine(comb_in))

                    ep_sum = (
                        torch.stack(ep_partials, dim=0)
                        .float()
                        .sum(dim=0)
                        .to(torch.bfloat16)
                    )
                    torch.testing.assert_close(ep_sum, expected, rtol=1e-2, atol=2e-2)

    def test_dp_max_len_pad_masking_prevents_ep_rank0_stampede(self) -> None:
        dp_size, max_len, hidden_size, num_experts, top_k = 4, 4, 16, 16, 4
        total_rows = dp_size * max_len
        counts_gpu = torch.tensor([3, 0, 2, 1], dtype=torch.int32)
        batch = SimpleNamespace(
            global_dp_buffer_len=total_rows,
            global_num_tokens_cpu=[3, 0, 2, 1],
            global_num_tokens_padded_cpu=[4, 4, 4, 4],
            global_num_tokens_gpu=counts_gpu,
            dp_padding_mode=DpPaddingMode.MAX_LEN,
        )
        with get_parallel().override(attn_dp_rank=0, attn_dp_size=dp_size):
            set_dp_buffer_len_from_batch(batch)

        # Every row initially routes to experts 0..3 (ep_rank=0)
        topk_ids = (
            torch.arange(top_k, dtype=torch.int32).unsqueeze(0).repeat(total_rows, 1)
        )
        topk_weights = torch.full(
            (total_rows, top_k), 1.0 / top_k, dtype=torch.bfloat16
        )

        masked_ids, masked_wts = mask_dp_max_len_pad_rows(
            topk_ids,
            topk_weights,
            global_num_tokens_gpu=counts_gpu,
            local_dp_buffer_len=max_len,
        )
        valid_rows = [0, 1, 2, 8, 9, 12]
        pad_rows = [r for r in range(total_rows) if r not in valid_rows]
        self.assertTrue(bool((masked_ids[pad_rows] == -1).all()))
        self.assertTrue(bool((masked_wts[pad_rows] == 0).all()))
        self.assertTrue(torch.equal(masked_ids[valid_rows], topk_ids[valid_rows]))

        # Also verify in-place dp_attention.mask_dp_pad_moe_topk_ids on CPU/NPU path
        inplace_ids = topk_ids.clone()
        mask_dp_pad_moe_topk_ids(inplace_ids)
        self.assertTrue(bool((inplace_ids[pad_rows] == -1).all()))
        self.assertTrue(torch.equal(inplace_ids[valid_rows], topk_ids[valid_rows]))

        # Verify pre_permute_standard_to_ascend routes only the 6 real tokens to ep_rank=0
        # while keeping static [total_rows * top_k, hidden_size] shapes for NPUGraph
        hs = torch.randn(total_rows, hidden_size, dtype=torch.bfloat16)
        layer = torch.nn.Module()
        layer.moe_ep_size = 4
        layer.moe_ep_rank = 0
        ascend_dispatch.set_dispatch_dtype(layer, "int8")
        cfg = MoeRunnerConfig(
            num_experts=num_experts,
            num_local_experts=4,
            hidden_size=hidden_size,
            top_k=top_k,
            num_fused_shared_experts=0,
            runner_backend=MoeRunnerBackend.ASCEND,
            layer=layer,
        )
        dummy_qinfo = AscendQuantInfo(
            w13_weight=torch.empty(0), w2_weight=torch.empty(0)
        )
        with _mock_npu_routing_ops():
            d_out = SimpleNamespace(
                hidden_states=hs,
                hidden_states_scale=None,
                hidden_states_pre_quant=None,
                topk_output=StandardTopKOutput(topk_weights, topk_ids, None),
            )
            state: dict = {}
            r_in = pre_permute_standard_to_ascend(d_out, dummy_qinfo, cfg, state)
            self.assertEqual(
                int(r_in.expert_tokens.sum().item()), len(valid_rows) * top_k
            )
            self.assertEqual(
                tuple(r_in.hidden_states.shape), (total_rows * top_k, hidden_size)
            )

    def test_zero_token_and_negative_sentinel_unpermute_safety(self) -> None:
        hidden_size, top_k = 16, 2
        with _mock_npu_routing_ops():
            # 1. Sparse EP rank receiving 0 local routes on a 3-token batch
            empty_permuted = torch.empty((0, hidden_size), dtype=torch.bfloat16)
            neg_idx = torch.full((3 * top_k,), -1, dtype=torch.int32)
            wts = torch.zeros((3, top_k), dtype=torch.bfloat16)
            out_sparse = npu_moe_token_unpermute(empty_permuted, neg_idx, wts)
            self.assertEqual(tuple(out_sparse.shape), (3, hidden_size))
            self.assertEqual(float(out_sparse.abs().max().item()), 0.0)

            # 2. Compacted permuted_tokens with -1 sentinel in expanded_row_idx
            compacted = torch.full((2, hidden_size), 2.0, dtype=torch.bfloat16)
            mixed_idx = torch.tensor([0, -1, -1, 1], dtype=torch.int32)
            mixed_wts = torch.tensor([[0.5, 0.0], [0.0, 0.25]], dtype=torch.float32)
            out_compacted = npu_moe_token_unpermute(compacted, mixed_idx, mixed_wts)
            torch.testing.assert_close(
                out_compacted[0],
                torch.full((hidden_size,), 1.0, dtype=torch.bfloat16),
            )
            torch.testing.assert_close(
                out_compacted[1],
                torch.full((hidden_size,), 0.5, dtype=torch.bfloat16),
            )

            # 3. Idle rank (num_tokens == 0) through pre/post permute
            layer = torch.nn.Module()
            layer.moe_ep_size = 4
            layer.moe_ep_rank = 1
            ascend_dispatch.set_dispatch_dtype(layer, "int8")
            cfg = MoeRunnerConfig(
                num_experts=16,
                num_local_experts=4,
                hidden_size=hidden_size,
                top_k=top_k,
                num_fused_shared_experts=0,
                runner_backend=MoeRunnerBackend.ASCEND,
                layer=layer,
            )
            d_out = SimpleNamespace(
                hidden_states=torch.empty((0, hidden_size), dtype=torch.bfloat16),
                hidden_states_scale=None,
                hidden_states_pre_quant=None,
                topk_output=StandardTopKOutput(
                    torch.empty((0, top_k), dtype=torch.bfloat16),
                    torch.empty((0, top_k), dtype=torch.int32),
                    None,
                ),
            )
            dummy_qinfo = AscendQuantInfo(
                w13_weight=torch.empty(0), w2_weight=torch.empty(0)
            )
            state: dict = {}
            r_in = pre_permute_standard_to_ascend(d_out, dummy_qinfo, cfg, state)
            self.assertEqual(tuple(r_in.hidden_states.shape), (0, hidden_size))
            self.assertEqual(r_in.hidden_states.dtype, torch.int8)
            self.assertEqual(tuple(r_in.expert_tokens.shape), (4,))
            comb_in = post_permute_ascend_to_standard(
                AscendRunnerOutput(
                    hidden_states=torch.empty((0, hidden_size), dtype=torch.bfloat16)
                ),
                dummy_qinfo,
                cfg,
                state,
            )
            self.assertEqual(tuple(comb_in.hidden_states.shape), (0, hidden_size))

    def test_eager_prefill_compaction(self) -> None:
        routed = RoutedTokens(
            hidden_states=torch.arange(64, dtype=torch.int8).reshape(16, 4),
            expanded_row_idx=torch.full((16,), -1, dtype=torch.int32),
            expert_tokens=torch.tensor([2, 1, 0, 0], dtype=torch.int64),
            scale=torch.arange(16, dtype=torch.float32),
        )
        # Below threshold: untouched
        unchanged = compact_ep_routed_tokens(routed, min_expanded_rows=32)
        self.assertEqual(unchanged.hidden_states.shape[0], 16)

        # At/above threshold: compacted to sum(expert_tokens) == 3
        compacted = compact_ep_routed_tokens(routed, min_expanded_rows=8)
        self.assertEqual(compacted.hidden_states.shape[0], 3)
        assert compacted.scale is not None
        self.assertEqual(compacted.scale.shape[0], 3)

        # Zero local routes: retains 1 safe row
        zero_routed = RoutedTokens(
            hidden_states=routed.hidden_states,
            expanded_row_idx=routed.expanded_row_idx,
            expert_tokens=torch.zeros((4,), dtype=torch.int64),
            scale=routed.scale,
        )
        compacted_zero = compact_ep_routed_tokens(zero_routed, min_expanded_rows=8)
        self.assertEqual(compacted_zero.hidden_states.shape[0], 1)

    def test_dp_attention_partial_attn_tp_odd_rows_fallback(self) -> None:
        # Simulate tp_size=4, attn_dp_size=2, attn_tp_size=2 with odd M=3 local rows
        hidden_size = 8
        dp0_local = torch.arange(3 * hidden_size, dtype=torch.float32).reshape(
            3, hidden_size
        )
        dp1_local = torch.arange(
            100, 100 + 3 * hidden_size, dtype=torch.float32
        ).reshape(3, hidden_size)

        # 1. _dp_gather_via_all_gather falls back cleanly to _dp_gather_via_all_reduce
        called_all_reduce_gather = []

        def _fake_gather_ar(global_tokens, local_tokens, forward_batch, is_partial):
            called_all_reduce_gather.append(
                (global_tokens.shape, local_tokens.shape, is_partial)
            )
            global_tokens[:3].copy_(dp0_local)
            global_tokens[3:6].copy_(dp1_local)

        global_buf = torch.zeros((6, hidden_size), dtype=torch.float32)
        batch = SimpleNamespace(
            global_num_tokens_cpu=[3, 3],
            global_num_tokens_gpu=torch.tensor([3, 3]),
            dp_local_start_pos=None,
            dp_local_num_tokens=None,
        )
        with (
            get_parallel().override(
                tp_size=4,
                tp_rank=0,
                num_dp_ranks=2,
                attn_dp_size=2,
                attn_dp_rank=0,
                attn_tp_size=2,
                attn_tp_rank=0,
                attn_cp_size=1,
            ),
            mock.patch.object(
                dp_attn_mod, "_dp_gather_via_all_reduce", side_effect=_fake_gather_ar
            ),
        ):
            dp_attn_mod._dp_gather_via_all_gather(
                global_buf, dp0_local.clone(), is_partial=False, forward_batch=batch
            )
        self.assertEqual(len(called_all_reduce_gather), 1)
        torch.testing.assert_close(global_buf[:3], dp0_local)
        torch.testing.assert_close(global_buf[3:6], dp1_local)

        # 2. dp_reduce_scatter_tensor falls back to all_reduce + narrow on odd M=3
        partials = [
            torch.full((6, hidden_size), float(r + 1), dtype=torch.float32)
            for r in range(4)
        ]
        summed = sum(partials)
        fake_tp_group = SimpleNamespace(all_reduce=lambda x: summed.clone())
        for tp_rank in range(4):
            attn_dp_rank = tp_rank // 2
            out = torch.empty((3, hidden_size), dtype=torch.float32)
            with get_parallel().override(
                tp_size=4,
                tp_rank=tp_rank,
                num_dp_ranks=2,
                attn_dp_size=2,
                attn_dp_rank=attn_dp_rank,
                attn_tp_size=2,
                attn_tp_rank=tp_rank % 2,
                attn_cp_size=1,
                tp_group=fake_tp_group,
            ):
                dp_reduce_scatter_tensor(out, partials[tp_rank])
            torch.testing.assert_close(out, summed.narrow(0, attn_dp_rank * 3, 3))


if __name__ == "__main__":
    unittest.main()
