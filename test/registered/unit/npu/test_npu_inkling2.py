"""Unit and device accuracy tests for Ascend NPU Inkling-2 support."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.configs.inkling import InklingConvStateShape
from sglang.srt.hardware_backend.npu.inkling2 import (
    block_attn_res,
    compute_log_scaling_tau,
    experts_forward,
    fused_capped_swiglu,
    gate_forward,
    gate_sink,
    message_controllers,
    moe_forward,
    prepare_experts,
    qk_l2_clip,
    residual_add,
    rms_norm,
    short_convolution,
)
from sglang.srt.hardware_backend.npu.inkling2.attention import (
    _can_use_paged_decode_triton,
    paged_rel_bias_attention,
)
from sglang.srt.hardware_backend.npu.inkling2.moe import (
    dequant_mxfp8_expert_to_bf16,
    dequant_nvfp4_expert_to_bf16,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.inkling2_vision import (
    Inkling2VisionAttention,
    Inkling2VisionEncoder,
    _position_embeddings,
    _rotary,
)
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=60, suite="extra-a-test-npu")


def _test_device() -> torch.device:
    if hasattr(torch, "npu") and torch.npu.is_available():
        return torch.device("npu:0")
    return torch.device("cpu")


class _StubGroup:
    def __init__(self, world_size: int = 1):
        self.world_size = world_size

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _DummyReqToTokenPool:
    def __init__(self, req_to_token: torch.Tensor):
        self.req_to_token = req_to_token


class _DummyAttn:
    def __init__(self, layer_id: int, scaling: float):
        self.layer_id = layer_id
        self.scaling = scaling


class TestNPUInkling2(CustomTestCase):
    def setUp(self) -> None:
        self.device = _test_device()
        self.gen = torch.Generator(device="cpu").manual_seed(2026)

    def _randn(self, *shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return torch.randn(*shape, generator=self.gen).to(
            device=self.device, dtype=dtype
        )

    def test_rms_norm_qk_l2_clip_tau_and_gate_sink(self) -> None:
        # 1. rms_norm with pre_weight, weight, explicit output_dtype, out, and empty batch
        x = self._randn(7, 64, dtype=torch.float32)
        w = (0.5 + torch.rand(64, generator=self.gen)).to(self.device, torch.bfloat16)
        pw = (0.5 + torch.rand(64, generator=self.gen)).to(self.device, torch.bfloat16)
        out = torch.empty((7, 64), device=self.device, dtype=torch.bfloat16)
        y = rms_norm(x, w, 1e-6, pre_weight=pw, output_dtype=torch.bfloat16, out=out)
        self.assertIs(y, out)
        u = x.float() * pw.float()
        ref = (
            u * torch.rsqrt(u.square().mean(-1, keepdim=True) + 1e-6) * w.float()
        ).to(torch.bfloat16)
        torch.testing.assert_close(y, ref, atol=1e-2, rtol=1e-2)
        empty = rms_norm(x[:0], w, 1e-6, output_dtype=torch.bfloat16)
        self.assertEqual(empty.shape, (0, 64))
        self.assertEqual(empty.dtype, torch.bfloat16)

        # 2. qk_l2_clip + pre-tau BF16 rounding order
        q = self._randn(5, 6, 32, dtype=torch.bfloat16) * 3.0
        scale = (0.5 + torch.rand(6, 32, generator=self.gen)).to(
            self.device, torch.bfloat16
        )
        pos = torch.tensor([0, 3, 15, 63, 255], device=self.device, dtype=torch.int64)
        tau = compute_log_scaling_tau(pos, n_floor=16.0, alpha=0.2)
        ref_tau = 1.0 + 0.2 * torch.log(((pos.float() + 1.0) / 16.0).clamp(min=1.0))
        torch.testing.assert_close(tau, ref_tau, atol=1e-6, rtol=1e-6)

        clipped = qk_l2_clip(q, 2.0, 1e-6, scale=scale, output_scale=tau)
        uq = q.float() * scale.float()
        nq = uq.square().sum(-1, keepdim=True).sqrt()
        ref_q = (uq * (2.0 / (nq + 1e-6)).clamp(max=1.0)).to(torch.bfloat16)
        ref_q = (ref_q.float() * tau[:, None, None]).to(torch.bfloat16)
        self.assertTrue(torch.equal(clipped, ref_q))

        # 3. gate_sink including padded head_groups slicing
        tokens, kv_heads, group, padded, head_dim = 4, 2, 3, 4, 16
        heads = kv_heads * group
        attn_out = self._randn(
            tokens, kv_heads * padded * head_dim, dtype=torch.float32
        )
        gate = self._randn(tokens, heads * head_dim, dtype=torch.bfloat16)
        lse = self._randn(tokens, kv_heads * padded, dtype=torch.float32)
        sinks = self._randn(tokens, heads, dtype=torch.bfloat16)
        got = gate_sink(
            attn_out,
            gate,
            lse,
            sinks,
            output_dtype=torch.bfloat16,
            head_groups=(group, padded),
        )
        o_unpad = attn_out.view(tokens, kv_heads, padded, head_dim)[
            :, :, :group, :
        ].reshape(tokens, heads, head_dim)
        l_unpad = lse.view(tokens, kv_heads, padded)[:, :, :group].reshape(
            tokens, heads
        )
        ref_gs = (
            (
                o_unpad
                * torch.sigmoid(gate.float().view(tokens, heads, head_dim))
                * torch.sigmoid(l_unpad - sinks.float()).unsqueeze(-1)
            )
            .reshape(tokens, heads * head_dim)
            .to(torch.bfloat16)
        )
        torch.testing.assert_close(got, ref_gs, atol=1e-2, rtol=1e-2)

    def test_block_attn_res_message_controllers_and_residual_add(self) -> None:
        blocks = [self._randn(5, 32, dtype=torch.bfloat16) for _ in range(3)]
        partial = self._randn(5, 32, dtype=torch.bfloat16)
        addend = self._randn(5, 32, dtype=torch.bfloat16)
        queries = self._randn(3, 32, dtype=torch.float32)

        outs = block_attn_res(blocks, (partial, addend), queries, normalize_values=True)
        self.assertEqual(len(outs), 3)
        sources = torch.stack(
            [b.float() for b in blocks] + [partial.float() + addend.float()], dim=0
        )
        normed = sources * torch.rsqrt(sources.square().mean(-1, keepdim=True) + 1e-6)
        scores = torch.einsum("qh,sth->qst", queries * (32**-0.5), normed)
        ref = torch.einsum("qst,sth->qth", torch.softmax(scores, dim=1), normed)
        for i in range(3):
            torch.testing.assert_close(outs[i], ref[i], atol=1e-5, rtol=1e-5)

        # message_controllers parity
        dests = tuple(self._randn(5, 32, dtype=torch.float32) for _ in range(3))
        msgs = tuple(self._randn(5, 32, dtype=torch.float32) for _ in range(3))
        down = self._randn(3, 8, 64, dtype=torch.bfloat16)
        gain = self._randn(3, 32, 8, dtype=torch.bfloat16)
        forget = self._randn(3, 32, 8, dtype=torch.bfloat16)
        mixed = message_controllers(dests, msgs, down, gain, forget)
        for i in range(3):
            dn = (
                dests[i] * torch.rsqrt(dests[i].square().mean(-1, keepdim=True) + 1e-6)
            ).to(torch.bfloat16)
            mn = (
                msgs[i] * torch.rsqrt(msgs[i].square().mean(-1, keepdim=True) + 1e-6)
            ).to(torch.bfloat16)
            h = F.linear(torch.cat((dn, mn), dim=-1), down[i]).to(torch.bfloat16)
            ref_i = (1.0 - torch.tanh(F.linear(h, forget[i]).float())) * dests[
                i
            ] + torch.tanh(F.linear(h, gain[i]).float()) * msgs[i]
            torch.testing.assert_close(mixed[i], ref_i, atol=1e-4, rtol=1e-4)

        added = residual_add(blocks[0], partial, addend)
        torch.testing.assert_close(
            added,
            (blocks[0].float() + partial.float() + addend.float()).to(torch.bfloat16),
        )

    def test_short_convolution_static_dynamic_extend_decode_and_padding_slot0(
        self,
    ) -> None:
        w, d, n_heads = 4, 64, 4
        # Prefill/extend across 2 sequences (lengths 3 and 2) with initial cache on seq 1.
        x = self._randn(5, d, dtype=torch.bfloat16)
        w_static = self._randn(d, w, dtype=torch.bfloat16)
        cache = self._randn(4, w - 1, d, dtype=torch.bfloat16)
        cache[0].fill_(99.0)  # Reserved slot 0 sentinel
        meta_ext = {
            "safe_idx": torch.tensor([0, 2], device=self.device, dtype=torch.int64),
            "cache_mask": torch.tensor([[[True]], [[True]]], device=self.device),
            "cu": torch.tensor([0, 3, 5], device=self.device, dtype=torch.int64),
            "si": torch.tensor([0, 0, 0, 1, 1], device=self.device, dtype=torch.int32),
        }
        window = torch.zeros((4, 3, w - 1, d), device=self.device, dtype=torch.bfloat16)
        window_rows = torch.tensor([3, 1], device=self.device, dtype=torch.int64)
        y_ext = short_convolution(
            x,
            w_static,
            cache,
            meta_ext,
            decode=False,
            window=window,
            window_rows=window_rows,
        )
        scale_s = (w + 1) ** -0.5
        for row in range(5):
            seq = int(meta_ext["si"][row].item())
            bos = int(meta_ext["cu"][seq].item())
            slot = int(meta_ext["safe_idx"][seq].item())
            has_c = slot > 0
            w_row = int(window_rows[seq].item())
            acc = x[row].float()
            for tap in range(w):
                lag = w - 1 - tap
                src = row - lag
                if src >= bos:
                    val = x[src].float()
                elif has_c:
                    val = cache[slot, src - bos + w - 1].float()
                else:
                    val = torch.zeros(d, device=self.device)
                if lag < w - 1:
                    raw_val = x[src] if src >= bos else cache[slot, src - bos + w - 1]
                    self.assertTrue(
                        torch.equal(window[w_row, row - bos, w - 2 - lag], raw_val)
                    )
                acc = acc + val * w_static[:, tap].float()
            torch.testing.assert_close(
                y_ext[row], (acc * scale_s).to(torch.bfloat16), atol=2e-2, rtol=1e-2
            )
        # Unused scratch window rows and slot 0 sentinel must stay untouched.
        self.assertTrue(torch.all(window[0] == 0))
        self.assertTrue(torch.all(window[2] == 0))
        self.assertTrue(torch.all(cache[0] == 99.0))

        # width == 1 edge case (zero cache taps).
        w1_weight = self._randn(d, 1, dtype=torch.bfloat16)
        y_w1 = short_convolution(
            x[:2],
            w1_weight,
            cache[:, :0, :],
            {
                "safe_idx": torch.tensor([1, 2], device=self.device, dtype=torch.int64),
                "cache_mask": torch.tensor([[[True]], [[True]]], device=self.device),
                "cu": torch.tensor([0, 1, 2], device=self.device, dtype=torch.int64),
                "si": torch.tensor([0, 1], device=self.device, dtype=torch.int32),
            },
            decode=True,
        )
        ref_w1 = (
            (x[:2].float() * w1_weight[:, 0].float() + x[:2].float()) * (2**-0.5)
        ).to(torch.bfloat16)
        torch.testing.assert_close(y_w1, ref_w1, atol=2e-2, rtol=1e-2)

        # Decode with dynamic per-head weights + tracking copy + slot 0 padding row.
        x_dec = self._randn(3, d, dtype=torch.bfloat16)
        w_dyn_static = self._randn(w, d, dtype=torch.bfloat16)
        dyn_w = self._randn(3, n_heads, w, dtype=torch.bfloat16)
        cache_before = cache.clone()
        meta_dec = {
            "safe_idx": torch.tensor([0, 1, 2], device=self.device, dtype=torch.int64),
            "cache_mask": torch.tensor(
                [[[True]], [[True]], [[False]]], device=self.device
            ),
            "cu": torch.tensor([0, 1, 2, 3], device=self.device, dtype=torch.int64),
            "si": torch.tensor([0, 1, 2], device=self.device, dtype=torch.int32),
        }
        track_mask = torch.tensor([True, True, False], device=self.device)
        track_idx = torch.tensor([3, 3, 3], device=self.device, dtype=torch.int64)
        y_dec = short_convolution(
            x_dec,
            w_dyn_static,
            cache,
            meta_dec,
            dynamic_weights=dyn_w,
            decode=True,
            track_mask=track_mask,
            track_indices=track_idx,
        )
        scale_d = (2 * w + 1) ** -0.5
        head_dim = d // n_heads
        for row in range(3):
            slot = int(meta_dec["safe_idx"][row].item())
            has_c = bool(meta_dec["cache_mask"][row].item()) and slot > 0
            acc = x_dec[row].float()
            for lag in range(w):
                val = (
                    x_dec[row].float()
                    if lag == 0
                    else (
                        cache_before[slot, w - 1 - lag].float()
                        if has_c
                        else torch.zeros(d, device=self.device)
                    )
                )
                eff_w = w_dyn_static[lag].float() + dyn_w[
                    row, :, lag
                ].float().repeat_interleave(head_dim)
                acc = acc + val * eff_w
            torch.testing.assert_close(
                y_dec[row], (acc * scale_d).to(torch.bfloat16), atol=2e-2, rtol=1e-2
            )
        # Slot 0 and masked slot 2 untouched; slot 1 shifted & copied to track slot 3.
        self.assertTrue(torch.equal(cache[0], cache_before[0]))
        self.assertTrue(torch.equal(cache[2], cache_before[2]))
        self.assertTrue(torch.equal(cache[1, :-1], cache_before[1, 1:]))
        self.assertTrue(torch.equal(cache[1, -1], x_dec[1]))
        self.assertTrue(torch.equal(cache[3], cache[1]))

    def test_fused_capped_swiglu_bf16_and_int8(self) -> None:
        rows, inter = 9, 128
        gate_up = self._randn(rows, 2 * inter, dtype=torch.bfloat16) * 5.0
        gammas = torch.rand(rows, generator=self.gen).to(self.device, torch.float32)

        y_bf16, scale_none = fused_capped_swiglu(
            gate_up, gammas, 4.0, 25.0, need_quant=False
        )
        self.assertIsNone(scale_none)
        g, u = gate_up.float().unflatten(-1, (-1, 2)).unbind(-1)
        ref = (
            4.0
            * torch.tanh(g / 4.0)
            * torch.sigmoid(g)
            * 25.0
            * torch.tanh(u / 25.0)
            * gammas[:, None]
        )
        torch.testing.assert_close(y_bf16, ref.to(torch.bfloat16), atol=2e-2, rtol=1e-2)

        y_q, y_s = fused_capped_swiglu(gate_up, gammas, 4.0, 25.0, need_quant=True)
        self.assertEqual(y_q.dtype, torch.int8)
        self.assertIsNotNone(y_s)
        deq = y_q.float() * y_s[:, None]
        torch.testing.assert_close(deq, ref, atol=0.35, rtol=5e-2)

        empty_y, empty_s = fused_capped_swiglu(
            gate_up[:0], gammas[:0], 4.0, 25.0, need_quant=True
        )
        self.assertEqual(empty_y.shape, (0, inter))
        self.assertEqual(empty_s.shape, (0,))

    def test_moe_dequant_router_and_experts_bf16_w8a8_and_ep(self) -> None:
        num_experts, hidden, inter, top_k = 4, 32, 16, 2
        # 1. NVFP4 & MXFP8 single-expert dequant verification
        packed = torch.randint(
            0, 256, (2 * inter, hidden // 2), generator=self.gen, dtype=torch.uint8
        ).to(self.device)
        nv_scale = torch.full(
            (2 * inter, hidden // 16),
            1.0,
            dtype=torch.float8_e4m3fn,
            device=self.device,
        )
        outer = torch.tensor(0.5, dtype=torch.float32, device=self.device)
        nv_bf16 = dequant_nvfp4_expert_to_bf16(packed, nv_scale, outer)
        self.assertEqual(nv_bf16.shape, (2 * inter, hidden))
        self.assertEqual(nv_bf16.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(nv_bf16).all())

        mx_w = torch.full(
            (2 * inter, hidden), 1.5, dtype=torch.float8_e4m3fn, device=self.device
        )
        mx_s = torch.full(
            (2 * inter, hidden // 32), 128, dtype=torch.uint8, device=self.device
        )  # 2^(128-127) = 2.0
        mx_bf16 = dequant_mxfp8_expert_to_bf16(mx_w, mx_s)
        torch.testing.assert_close(
            mx_bf16.float(), torch.full_like(mx_bf16.float(), 3.0)
        )

        # 2. Router parity including NaN guard
        gate = SimpleNamespace(
            weight=self._randn(num_experts, hidden, dtype=torch.bfloat16),
            bias=self._randn(num_experts, dtype=torch.float32),
            topk=top_k,
            route_scale=2.5,
        )
        x = self._randn(5, hidden, dtype=torch.bfloat16)
        w_out, ids_out = gate_forward(gate, x)
        logits_ref = torch.mm(x.float(), gate.weight.float().t())
        sel_ref = torch.sigmoid(logits_ref) + gate.bias.float()
        ids_ref = sel_ref.argsort(dim=-1, descending=True, stable=True)[:, :top_k]
        w_ref = F.logsigmoid(logits_ref.gather(-1, ids_ref)).softmax(dim=-1) * 2.5
        self.assertTrue(torch.equal(ids_out.long(), ids_ref))
        torch.testing.assert_close(w_out, w_ref, atol=1e-5, rtol=1e-5)

        # 3. Experts forward (BF16 vs W8A8 & EP=1 vs EP=2)
        w13 = self._randn(num_experts, 2 * inter, hidden, dtype=torch.bfloat16) * 0.2
        w2 = self._randn(num_experts, hidden, inter, dtype=torch.bfloat16) * 0.2

        def _make_experts(ep_size: int, ep_rank: int):
            local = num_experts // ep_size
            sl = slice(ep_rank * local, (ep_rank + 1) * local)
            m = torch.nn.Module()
            m.ep_size = ep_size
            m.ep_rank = ep_rank
            m.gate_cap = 4.0
            m.up_cap = 25.0
            m._nvfp4_scale_shapes = {}
            m.w13_weight = torch.nn.Parameter(w13[sl].clone(), requires_grad=False)
            m.w2_weight = torch.nn.Parameter(w2[sl].clone(), requires_grad=False)
            m.w13_scale = None
            m.w2_scale = None
            return m

        # Exact mathematical reference
        ref_out = torch.zeros((5, hidden), dtype=torch.float32, device=self.device)
        for t in range(5):
            for k in range(top_k):
                e = int(ids_out[t, k].item())
                gu = F.linear(x[t : t + 1].float(), w13[e].float())
                g, u = gu.unflatten(-1, (-1, 2)).unbind(-1)
                act = (
                    4.0
                    * torch.tanh(g / 4.0)
                    * torch.sigmoid(g)
                    * 25.0
                    * torch.tanh(u / 25.0)
                    * w_out[t, k].float()
                )
                ref_out[t] += F.linear(act, w2[e].float()).squeeze(0)

        with patch.dict(os.environ, {"SGLANG_NPU_INKLING2_MOE_W8A8": "0"}):
            exp_bf16 = _make_experts(1, 0)
            prepare_experts(exp_bf16)
            out_bf16 = experts_forward(exp_bf16, x, w_out, ids_out)
            torch.testing.assert_close(out_bf16.float(), ref_out, atol=3e-2, rtol=3e-2)

            # EP=2 rank sum must match EP=1 exact output.
            with patch(
                "sglang.srt.hardware_backend.npu.inkling2.moe.get_parallel",
                return_value=SimpleNamespace(moe_ep_group=_StubGroup(2)),
            ):
                e0 = _make_experts(2, 0)
                e1 = _make_experts(2, 1)
                prepare_experts(e0)
                prepare_experts(e1)
                p0 = experts_forward(e0, x, w_out, ids_out).float()
                p1 = experts_forward(e1, x, w_out, ids_out).float()
                torch.testing.assert_close(p0 + p1, ref_out, atol=3e-2, rtol=3e-2)

            # In-place reload updates weights without reallocating buffer.
            w13_ptr = exp_bf16._npu_moe.w13_kn.data_ptr()
            prepare_experts(
                exp_bf16,
                staged={
                    "w13_weight": w13 * 0.5,
                    "w2_weight": w2,
                    "w13_scale": None,
                    "w2_scale": None,
                },
            )
            self.assertEqual(exp_bf16._npu_moe.w13_kn.data_ptr(), w13_ptr)

        with patch.dict(os.environ, {"SGLANG_NPU_INKLING2_MOE_W8A8": "1"}):
            exp_w8 = _make_experts(1, 0)
            prepare_experts(exp_w8)
            out_w8 = experts_forward(exp_w8, x, w_out, ids_out)
            torch.testing.assert_close(out_w8.float(), ref_out, atol=8e-2, rtol=8e-2)

    def test_paged_rel_bias_attention_swa_and_global_extend_and_decode(self) -> None:
        num_heads, num_kv_heads, head_dim = 6, 2, 32
        rel_extent, window = 8, 8
        pool = SWAKVPool(
            size=64,
            size_swa=64,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=num_kv_heads,
            head_dim=head_dim,
            swa_attention_layer_ids=[0],
            full_attention_layer_ids=[1],
            device=str(self.device),
            token_to_kv_pool_class=MHATokenToKVPool,
        )
        mapping = torch.arange(65, dtype=torch.int64, device=self.device)
        mapping[-1] = -1
        pool.register_mapping(mapping)

        req_to_token = torch.zeros((2, 32), dtype=torch.int32, device=self.device)
        req_to_token[0, :10] = torch.arange(
            1, 11, dtype=torch.int32, device=self.device
        )
        req_to_token[1, :5] = torch.arange(
            20, 25, dtype=torch.int32, device=self.device
        )
        req_pool = _DummyReqToTokenPool(req_to_token)

        for layer_id, is_local in ((0, True), (1, False)):
            attn = _DummyAttn(layer_id, head_dim**-0.5)
            # Prefill/extend: seq 0 len=9, seq 1 len=4
            q_ext = self._randn(13, num_heads, head_dim)
            k_ext = self._randn(13, num_kv_heads, head_dim)
            v_ext = self._randn(13, num_kv_heads, head_dim)
            rb_ext = self._randn(13, num_heads, rel_extent)
            out_loc_ext = torch.cat((req_to_token[0, :9], req_to_token[1, :4])).to(
                torch.int64
            )
            fb_ext = SimpleNamespace(
                token_to_kv_pool=pool,
                req_to_token_pool=req_pool,
                req_pool_indices=torch.tensor([0, 1], device=self.device),
                seq_lens=torch.tensor([9, 4], device=self.device, dtype=torch.int32),
                extend_seq_lens=torch.tensor(
                    [9, 4], device=self.device, dtype=torch.int32
                ),
                extend_seq_lens_cpu=[9, 4],
                extend_prefix_lens_cpu=[0, 0],
                out_cache_loc=out_loc_ext,
                forward_mode=ForwardMode.EXTEND,
                batch_size=2,
            )
            o_ext, l_ext = paged_rel_bias_attention(
                q_ext,
                k_ext,
                v_ext,
                rb_ext,
                attn,
                fb_ext,
                is_local=is_local,
                sliding_window_size=window if is_local else 0,
            )
            # Decode: seq 0 pos=9 (len=10 > window=8!), seq 1 pos=4 (len=5)
            q_dec = self._randn(2, num_heads, head_dim)
            k_dec = self._randn(2, num_kv_heads, head_dim)
            v_dec = self._randn(2, num_kv_heads, head_dim)
            rb_dec = self._randn(2, num_heads, rel_extent)
            out_loc_dec = torch.tensor(
                [int(req_to_token[0, 9].item()), int(req_to_token[1, 4].item())],
                dtype=torch.int64,
                device=self.device,
            )
            fb_dec = SimpleNamespace(
                token_to_kv_pool=pool,
                req_to_token_pool=req_pool,
                req_pool_indices=torch.tensor([0, 1], device=self.device),
                seq_lens=torch.tensor([10, 5], device=self.device, dtype=torch.int32),
                out_cache_loc=out_loc_dec,
                forward_mode=ForwardMode.DECODE,
                batch_size=2,
            )
            o_dec, l_dec = paged_rel_bias_attention(
                q_dec,
                k_dec,
                v_dec,
                rb_dec,
                attn,
                fb_dec,
                is_local=is_local,
                sliding_window_size=window if is_local else 0,
            )

            # Verify decode seq 0 against exact dense reference (10 keys, window 8 if local)
            k_all = torch.cat((k_ext[:9], k_dec[:1]), dim=0).float()
            v_all = torch.cat((v_ext[:9], v_dec[:1]), dim=0).float()
            group = num_heads // num_kv_heads
            k_rep = k_all.repeat_interleave(group, dim=1)
            v_rep = v_all.repeat_interleave(group, dim=1)
            scores = torch.einsum("hd,khd->hk", q_dec[0].float(), k_rep) * (
                head_dim**-0.5
            )
            dists = 9 - torch.arange(10, device=self.device)
            for k_idx in range(10):
                d_val = int(dists[k_idx].item())
                if is_local and d_val >= window:
                    scores[:, k_idx] = float("-inf")
                elif d_val < rel_extent:
                    scores[:, k_idx] += rb_dec[0, :, d_val].float()
            ref_lse = torch.logsumexp(scores, dim=-1)
            ref_probs = torch.softmax(scores, dim=-1)
            ref_o = torch.einsum("hk,khd->hd", ref_probs, v_rep)
            torch.testing.assert_close(o_dec[0], ref_o, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(l_dec[0], ref_lse, atol=1e-4, rtol=1e-4)
            # Also verify extend seq 0 last token (pos=8) against dense causal/SWA reference.
            scores_e = torch.einsum(
                "hd,khd->hk",
                q_ext[8].float(),
                k_ext[:9].float().repeat_interleave(group, dim=1),
            ) * (head_dim**-0.5)
            for k_idx in range(9):
                d_val = 8 - k_idx
                if is_local and d_val >= window:
                    scores_e[:, k_idx] = float("-inf")
                elif d_val < rel_extent:
                    scores_e[:, k_idx] += rb_ext[8, :, d_val].float()
            ref_lse_e = torch.logsumexp(scores_e, dim=-1)
            ref_o_e = torch.einsum(
                "hk,khd->hd",
                torch.softmax(scores_e, dim=-1),
                v_ext[:9].float().repeat_interleave(group, dim=1),
            )
            torch.testing.assert_close(o_ext[8], ref_o_e, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(l_ext[8], ref_lse_e, atol=1e-4, rtol=1e-4)

    def test_npu_dispatch_guards_and_wrapper_wiring(self) -> None:
        from sglang.srt.layers import logits_processor as lp_mod
        from sglang.srt.models.inkling_common.attn import (
            RelLogitsProj,
            _rel_proj_kernel_eligible,
        )
        from sglang.srt.models.inkling_common.inkling2_attn import QKL2Clip
        from sglang.srt.models.inkling_common.inkling2_attn_res import (
            Inkling2AttnRes,
            Inkling2AttnResState,
        )
        from sglang.srt.models.inkling_common.inkling2_loop import (
            Inkling2MessageController,
            LoopMessageBank,
            stack_controller_weights,
        )
        from sglang.srt.models.inkling_common.inkling2_norm import RMSNorm

        with patch.object(lp_mod, "_is_npu", True):
            self.assertFalse(
                lp_mod._lm_head_uses_mm_out_dtype(
                    self._randn(2, 16, dtype=torch.bfloat16),
                    self._randn(32, 16, dtype=torch.bfloat16),
                )
            )

        with override_platform(is_npu=True, is_cuda=False, is_hip=False):
            r = self._randn(4, 6, 16, dtype=torch.bfloat16)
            self.assertFalse(_rel_proj_kernel_eligible(r))
            proj = RelLogitsProj(16, 32).to(device=self.device, dtype=torch.bfloat16)
            torch.nn.init.normal_(proj.proj, std=0.1)
            rb = proj(r)
            torch.testing.assert_close(
                rb, torch.einsum("thd,de->the", r, proj.proj), atol=1e-2, rtol=1e-2
            )

            norm = RMSNorm(32, pre_affine=True, output_dtype=torch.bfloat16).to(
                self.device
            )
            x = self._randn(4, 32, dtype=torch.float32)
            self.assertEqual(norm(x).dtype, torch.bfloat16)

            clip = QKL2Clip(16, 2.0, 1e-6, 4, True).to(self.device)
            torch.nn.init.ones_(clip.scale)
            self.assertEqual(clip(self._randn(4, 4, 16)).shape, (4, 4, 16))

            attn_res = Inkling2AttnRes(2, 32, 1, [0], normalize_values=True).to(
                self.device
            )
            attn_res.scale_queries()
            state = Inkling2AttnResState(attn_res, self._randn(4, 32))
            state.finalize_layer(0, self._randn(4, 32), self._randn(4, 32))
            attn_in = state.attention_input(1)
            self.assertEqual(len(attn_in), 3)

            ctrls = torch.nn.ModuleDict(
                {m: Inkling2MessageController(32, 8) for m in ("attn", "mlp", "k", "v")}
            ).to(self.device)
            for p in ctrls.parameters():
                torch.nn.init.normal_(p, std=0.05)
            cw = stack_controller_weights(ctrls)
            bank = LoopMessageBank(
                (self._randn(4, 32), self._randn(4, 32)),
                self._randn(1, 4, 32, dtype=torch.float32),
            )
            mixed = bank.mix(0, (self._randn(4, 32),), cw, "mlp")
            self.assertEqual(mixed.shape, (1, 4, 32))

    def test_vision_and_conv_shape_npu_guards(self) -> None:
        with override_platform(is_npu=True, is_cuda=False, is_hip=False):
            vis_attn = Inkling2VisionAttention(width=32, heads=4).to(self.device)
            self.assertFalse(vis_attn.fa4)
            hidden = self._randn(6, 32, dtype=torch.bfloat16)
            pos = torch.tensor(
                [[0, 0], [0, 1], [1, 0], [1, 1], [0, 0], [0, 1]],
                device=self.device,
                dtype=torch.int64,
            )
            cu = torch.tensor([0, 4, 6], device=self.device, dtype=torch.int32)
            out = vis_attn(hidden, pos, [4, 2], cu)
            self.assertEqual(out.shape, (6, 32))
            self.assertTrue(torch.isfinite(out).all())

            grid = self._randn(4, 4, 16, dtype=torch.bfloat16)
            emb = _position_embeddings(
                grid,
                torch.tensor([0, 1], device=self.device),
                torch.tensor([0, 1], device=self.device),
                torch.tensor([2, 2], device=self.device),
                torch.tensor([2, 2], device=self.device),
            )
            self.assertEqual(emb.shape, (2, 16))
            rq, rk = _rotary(
                self._randn(6, 4, 8, dtype=torch.bfloat16),
                self._randn(6, 4, 8, dtype=torch.bfloat16),
                pos,
            )
            self.assertEqual(rq.shape, (6, 4, 8))
            self.assertEqual(rk.shape, (6, 4, 8))

        # InklingConvStateShape is already (window, channels), never transposed.
        shape = InklingConvStateShape(
            conv=((3, 64), (3, 64), (3, 32), (3, 32), (3, 128), (3, 128)),
            temporal=(0,),
        )
        self.assertEqual(shape.conv[0], (3, 64))

        # Full Inkling2VisionEncoder.forward() including _renormalize on NPU.
        with override_platform(is_npu=True, is_cuda=False, is_hip=False):
            vis_cfg = {
                "native_patch_size": 2,
                "adapter_merge_size": 2,
                "temporal_patch_size": 1,
                "hidden_size": 16,
                "projection_hidden_dim": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "posemb_grid_size": 2,
                "mlp_ratio": 2,
                "layer_norm_eps": 1e-6,
                "projector_bias": False,
            }
            enc = Inkling2VisionEncoder(vis_cfg, text_hidden_size=24).to(self.device)
            patches = self._randn(1, 1, 4, 4, 3, dtype=torch.bfloat16)
            grid_thw = torch.tensor([[1, 1, 1]], dtype=torch.int32)
            vis_out = enc(patches, grid_thw)
            self.assertEqual(vis_out.shape, (1, 24))
            self.assertTrue(torch.isfinite(vis_out).all())

    def test_paged_rel_bias_attention_verify_idle_chunked_and_paged_4d(self) -> None:
        num_heads, num_kv_heads, head_dim = 6, 2, 32
        page_size, rel_extent, window = 16, 16, 16
        pool = SWAKVPool(
            size=64,
            size_swa=64,
            page_size=page_size,
            dtype=torch.bfloat16,
            head_num=num_kv_heads,
            head_dim=head_dim,
            swa_attention_layer_ids=[0],
            full_attention_layer_ids=[1],
            device=str(self.device),
            token_to_kv_pool_class=MHATokenToKVPool,
        )
        # Keep page 0 unused (dummy) and mark slot 63 unmapped (-1) to verify clamp.
        mapping = torch.arange(65, dtype=torch.int64, device=self.device)
        mapping[63] = -1
        mapping[-1] = -1
        pool.register_mapping(mapping)
        # Reshape 3D pool buffers into 4D paged buffers [num_pages, page_size, H_kv, D]
        # to cover the 4D paged NPU decode layout directly.
        k_4d = pool.swa_kv_pool.k_buffer[0].view(-1, page_size, num_kv_heads, head_dim)
        v_4d = pool.swa_kv_pool.v_buffer[0].view(-1, page_size, num_kv_heads, head_dim)
        pool.swa_kv_pool.k_buffer[0] = k_4d
        pool.swa_kv_pool.v_buffer[0] = v_4d
        self.assertEqual(
            _can_use_paged_decode_triton(
                self._randn(1, num_heads, head_dim),
                k_4d,
                v_4d,
                self._randn(1, num_heads, rel_extent),
                page_size,
            ),
            self.device.type == "npu",
        )

        req_to_token = torch.full((2, 64), -1, dtype=torch.int32, device=self.device)
        req_to_token[0, :20] = torch.arange(
            16, 36, dtype=torch.int32, device=self.device
        )
        req_to_token[1, :8] = torch.arange(
            32, 40, dtype=torch.int32, device=self.device
        )
        req_pool = _DummyReqToTokenPool(req_to_token)
        attn = _DummyAttn(0, head_dim**-0.5)

        # Populate KV for seq 0 (prefix 16 + chunk 2 = 18) with chunked prefill.
        k_pref = self._randn(16, num_kv_heads, head_dim)
        v_pref = self._randn(16, num_kv_heads, head_dim)
        k_flat = k_4d.view(-1, num_kv_heads, head_dim)
        v_flat = v_4d.view(-1, num_kv_heads, head_dim)
        k_flat[16:32] = k_pref
        v_flat[16:32] = v_pref

        q_ch = self._randn(2, num_heads, head_dim)
        k_ch = self._randn(2, num_kv_heads, head_dim)
        v_ch = self._randn(2, num_kv_heads, head_dim)
        rb_ch = self._randn(2, num_heads, rel_extent)
        k_flat[32:34] = k_ch
        v_flat[32:34] = v_ch
        fb_chunk = SimpleNamespace(
            token_to_kv_pool=pool,
            req_to_token_pool=req_pool,
            req_pool_indices=torch.tensor([0], device=self.device),
            seq_lens=torch.tensor([18], device=self.device, dtype=torch.int32),
            seq_lens_cpu=torch.tensor([18], dtype=torch.int32),
            extend_seq_lens=torch.tensor([2], device=self.device, dtype=torch.int32),
            extend_seq_lens_cpu=[2],
            extend_prefix_lens_cpu=[16],
            out_cache_loc=None,
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
        )
        o_ch, l_ch = paged_rel_bias_attention(
            q_ch,
            k_ch,
            v_ch,
            rb_ch,
            attn,
            fb_chunk,
            is_local=True,
            sliding_window_size=window,
            save_kv_cache=False,
        )
        self.assertEqual(o_ch.shape, (2, num_heads, head_dim))
        self.assertTrue(torch.isfinite(o_ch).all())
        self.assertTrue(torch.isfinite(l_ch).all())

        # ForwardMode.TARGET_VERIFY (standard MTP: seq_lens == prefix_len = 18, draft=2).
        k_ver = self._randn(2, num_kv_heads, head_dim)
        v_ver = self._randn(2, num_kv_heads, head_dim)
        k_flat[34:36] = k_ver
        v_flat[34:36] = v_ver
        q_ver = self._randn(2, num_heads, head_dim)
        rb_ver = self._randn(2, num_heads, rel_extent)
        fb_verify = SimpleNamespace(
            token_to_kv_pool=pool,
            req_to_token_pool=req_pool,
            req_pool_indices=torch.tensor([0], device=self.device),
            seq_lens=torch.tensor([18], device=self.device, dtype=torch.int32),
            seq_lens_cpu=torch.tensor([18], dtype=torch.int32),
            extend_seq_lens=None,
            extend_seq_lens_cpu=None,
            spec_info=SimpleNamespace(draft_token_num=2, spec_input_type=None),
            out_cache_loc=None,
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=1,
        )
        o_ver, l_ver = paged_rel_bias_attention(
            q_ver,
            k_ver,
            v_ver,
            rb_ver,
            attn,
            fb_verify,
            is_local=True,
            sliding_window_size=window,
            save_kv_cache=False,
        )
        # DFlash verify (seq_lens == prefix + draft = 20) must produce identical output.
        fb_dflash = SimpleNamespace(
            token_to_kv_pool=pool,
            req_to_token_pool=req_pool,
            req_pool_indices=torch.tensor([0], device=self.device),
            seq_lens=torch.tensor([20], device=self.device, dtype=torch.int32),
            seq_lens_cpu=torch.tensor([20], dtype=torch.int32),
            extend_seq_lens=None,
            extend_seq_lens_cpu=None,
            spec_info=SimpleNamespace(
                draft_token_num=2,
                spec_input_type=SimpleNamespace(name="DFLASH_VERIFY"),
            ),
            out_cache_loc=None,
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=1,
        )
        o_df, l_df = paged_rel_bias_attention(
            q_ver,
            k_ver,
            v_ver,
            rb_ver,
            attn,
            fb_dflash,
            is_local=True,
            sliding_window_size=window,
            save_kv_cache=False,
        )
        torch.testing.assert_close(o_ver, o_df, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(l_ver, l_df, atol=1e-5, rtol=1e-5)

        # ForwardMode.IDLE must return zeros & -inf without touching extend_seq_lens.
        fb_idle = SimpleNamespace(
            token_to_kv_pool=pool,
            req_to_token_pool=req_pool,
            req_pool_indices=torch.tensor([0], device=self.device),
            seq_lens=torch.tensor([0], device=self.device, dtype=torch.int32),
            extend_seq_lens=None,
            out_cache_loc=None,
            forward_mode=ForwardMode.IDLE,
            batch_size=1,
        )
        o_idle, l_idle = paged_rel_bias_attention(
            q_ver[:1],
            k_ver[:1],
            v_ver[:1],
            rb_ver[:1],
            attn,
            fb_idle,
            is_local=True,
            sliding_window_size=window,
            save_kv_cache=False,
        )
        self.assertTrue(torch.all(o_idle == 0))
        self.assertTrue(torch.isneginf(l_idle).all())

        # Padded decode (seq_len == 0 on req 1) + 4D paged decode on req 0.
        fb_pad_dec = SimpleNamespace(
            token_to_kv_pool=pool,
            req_to_token_pool=req_pool,
            req_pool_indices=torch.tensor([0, 1], device=self.device),
            seq_lens=torch.tensor([20, 0], device=self.device, dtype=torch.int32),
            seq_lens_cpu=torch.tensor([20, 0], dtype=torch.int32),
            out_cache_loc=None,
            forward_mode=ForwardMode.DECODE,
            batch_size=2,
        )
        o_pd, l_pd = paged_rel_bias_attention(
            self._randn(2, num_heads, head_dim),
            self._randn(2, num_kv_heads, head_dim),
            self._randn(2, num_kv_heads, head_dim),
            self._randn(2, num_heads, rel_extent),
            attn,
            fb_pad_dec,
            is_local=True,
            sliding_window_size=window,
            save_kv_cache=False,
        )
        self.assertTrue(torch.isfinite(o_pd[0]).all())
        self.assertTrue(torch.all(o_pd[1] == 0))
        self.assertTrue(torch.isneginf(l_pd[1]).all())

    def test_moe_nvfp4_mxfp8_reload_tp_and_zero_token_ep(self) -> None:
        num_experts, hidden, inter, top_k = 4, 32, 32, 2
        # 1. NVFP4 & MXFP8 prepare_experts + in-place reload.
        m_nv = torch.nn.Module()
        m_nv.ep_size = 1
        m_nv.ep_rank = 0
        m_nv.gate_cap = 4.0
        m_nv.up_cap = 25.0
        m_nv._nvfp4_scale_shapes = {
            "w13": (2 * inter, hidden // 16),
            "w2": (hidden, inter // 16),
        }
        m_nv.w13_weight = torch.nn.Parameter(
            torch.randint(
                0,
                256,
                (num_experts, 2 * inter, hidden // 2),
                generator=self.gen,
                dtype=torch.uint8,
            ).to(self.device),
            requires_grad=False,
        )
        m_nv.w13_scale = torch.nn.Parameter(
            torch.full(
                (num_experts, 2 * inter, hidden // 16),
                1.0,
                dtype=torch.float8_e4m3fn,
                device=self.device,
            ),
            requires_grad=False,
        )
        m_nv.w13_amax = torch.nn.Parameter(
            torch.ones(num_experts, device=self.device), requires_grad=False
        )
        m_nv.w13_outer_scale_denominator = torch.nn.Parameter(
            torch.full((num_experts,), 2.0, device=self.device), requires_grad=False
        )
        m_nv.w2_weight = torch.nn.Parameter(
            torch.randint(
                0,
                256,
                (num_experts, hidden, inter // 2),
                generator=self.gen,
                dtype=torch.uint8,
            ).to(self.device),
            requires_grad=False,
        )
        m_nv.w2_scale = torch.nn.Parameter(
            torch.full(
                (num_experts, hidden, inter // 16),
                1.0,
                dtype=torch.float8_e4m3fn,
                device=self.device,
            ),
            requires_grad=False,
        )
        m_nv.w2_amax = torch.nn.Parameter(
            torch.ones(num_experts, device=self.device), requires_grad=False
        )
        m_nv.w2_outer_scale_denominator = torch.nn.Parameter(
            torch.full((num_experts,), 2.0, device=self.device), requires_grad=False
        )

        with patch.dict(os.environ, {"SGLANG_NPU_INKLING2_MOE_W8A8": "0"}):
            prepare_experts(m_nv)
            self.assertEqual(m_nv.w13_weight.numel(), 0)
            self.assertEqual(
                m_nv._npu_moe.w13_kn.shape, (num_experts, hidden, 2 * inter)
            )

            # MXFP8 prepare_experts.
            m_mx = torch.nn.Module()
            m_mx.ep_size = 1
            m_mx.ep_rank = 0
            m_mx.gate_cap = 4.0
            m_mx.up_cap = 25.0
            m_mx._nvfp4_scale_shapes = {}
            m_mx.w13_weight = torch.nn.Parameter(
                torch.full(
                    (num_experts, 2 * inter, hidden),
                    0.5,
                    dtype=torch.float8_e4m3fn,
                    device=self.device,
                ),
                requires_grad=False,
            )
            m_mx.w13_scale = torch.nn.Parameter(
                torch.full(
                    (num_experts, 2 * inter, hidden // 32),
                    127,
                    dtype=torch.uint8,
                    device=self.device,
                ),
                requires_grad=False,
            )
            m_mx.w2_weight = torch.nn.Parameter(
                torch.full(
                    (num_experts, hidden, inter),
                    0.5,
                    dtype=torch.float8_e4m3fn,
                    device=self.device,
                ),
                requires_grad=False,
            )
            m_mx.w2_scale = torch.nn.Parameter(
                torch.full(
                    (num_experts, hidden, max(1, inter // 32)),
                    127,
                    dtype=torch.uint8,
                    device=self.device,
                ),
                requires_grad=False,
            )
            prepare_experts(m_mx)
            self.assertEqual(m_mx._npu_moe.w2_kn.shape, (num_experts, inter, hidden))

            # EP rank with ZERO routed local tokens (all ids point to rank 0 experts [0, 1]).
            e_zero = torch.nn.Module()
            e_zero.ep_size = 2
            e_zero.ep_rank = 1
            e_zero.gate_cap = 4.0
            e_zero.up_cap = 25.0
            e_zero._nvfp4_scale_shapes = {}
            e_zero.w13_weight = torch.nn.Parameter(
                self._randn(2, 2 * inter, hidden, dtype=torch.bfloat16) * 0.2,
                requires_grad=False,
            )
            e_zero.w2_weight = torch.nn.Parameter(
                self._randn(2, hidden, inter, dtype=torch.bfloat16) * 0.2,
                requires_grad=False,
            )
            e_zero.w13_scale = None
            e_zero.w2_scale = None
            prepare_experts(e_zero)
            x = self._randn(4, hidden, dtype=torch.bfloat16)
            ids_rank0_only = torch.tensor(
                [[0, 1], [1, 0], [0, 1], [0, 1]], dtype=torch.int32, device=self.device
            )
            weights = torch.full(
                (4, top_k), 0.5, dtype=torch.float32, device=self.device
            )
            ar_calls = []

            class _TrackGroup:
                def all_reduce(self, t: torch.Tensor) -> torch.Tensor:
                    ar_calls.append(tuple(t.shape))
                    return t

            with patch(
                "sglang.srt.hardware_backend.npu.inkling2.moe.get_parallel",
                return_value=SimpleNamespace(
                    moe_ep_group=_TrackGroup(),
                    moe_tp_group=_TrackGroup(),
                    moe_tp_size=2,
                ),
            ):
                out_z = experts_forward(e_zero, x, weights, ids_rank0_only)
                self.assertTrue(torch.all(out_z == 0))
                self.assertEqual(len(ar_calls), 1)

                # moe_forward calls moe.gate(x) and triggers moe_tp_group.all_reduce when tp>1.
                gate_called = []

                def _gate_fn(inp):
                    gate_called.append(inp.shape)
                    return weights, ids_rank0_only

                moe_stub = SimpleNamespace(gate=_gate_fn, experts=e_zero)
                out_tp = moe_forward(moe_stub, x)
                self.assertEqual(len(gate_called), 1)
                self.assertEqual(out_tp.shape, x.shape)
                self.assertEqual(len(ar_calls), 3)

    def test_server_overrides_logits_softcap_and_rocm_guard(self) -> None:
        from sglang.kernels.ops.mamba import inkling_sconv_triton as sconv_mod
        from sglang.srt.arg_groups.model_overrides import inkling as inkling_ovr
        from sglang.srt.layers import logits_processor as lp_mod
        from sglang.srt.models.inkling_common.inkling2_moe import Inkling2Gate

        # 1. _inkling_overrides defaults to attention_backend="ascend" on NPU.
        cfg = SimpleNamespace(
            dp_size=1,
            enable_dp_attention=False,
            encoder_only=False,
            tool_call_parser=None,
            reasoning_parser=None,
            tp_size=1,
            moe_dp_size=1,
            moe_a2a_backend="none",
            enable_two_batch_overlap=False,
            enable_single_batch_overlap=False,
            is_hybrid_swa=True,
            is_hybrid_ssm=True,
            ep_size=1,
            page_size=None,
            kv_cache_dtype="auto",
            swa_full_tokens_ratio=None,
            mamba_full_memory_ratio=None,
            mamba_radix_cache_strategy="auto",
            disable_radix_cache=False,
            attention_backend=None,
            prefill_attention_backend=None,
            decode_attention_backend=None,
            speculative_algorithm=None,
            enable_dp_lm_head=False,
        )
        hf_cfg = SimpleNamespace(architectures=["Inkling2ForConditionalGeneration"])
        with (
            override_platform(is_npu=True, is_cuda=False, is_hip=False),
            patch.object(inkling_ovr, "resolving_view", return_value=cfg),
            patch.object(inkling_ovr, "attn_dp_enabled_of", return_value=False),
            patch.object(
                inkling_ovr, "is_attention_backend_not_set", return_value=True
            ),
        ):
            overrides = inkling_ovr._inkling_overrides(cfg, hf_cfg)
            self.assertEqual(overrides["attention_backend"], "ascend")

        # 2. Inkling2Gate.forward dispatches to NPU router directly.
        gate_cfg = SimpleNamespace(
            hidden_size=16,
            n_routed_experts=4,
            num_experts_per_tok=2,
            route_scale=1.5,
            use_gate_bias=True,
        )
        with override_platform(is_npu=True, is_cuda=False, is_hip=False):
            gate = Inkling2Gate(gate_cfg).to(self.device)
            torch.nn.init.normal_(gate.weight, std=0.1)
            torch.nn.init.zeros_(gate.bias)
            gw, gids = gate(self._randn(3, 16, dtype=torch.bfloat16))
            self.assertEqual(gw.shape, (3, 2))
            self.assertEqual(gids.shape, (3, 2))

        # 3. LogitsProcessor._finish_logits softcaps safely on NPU without Triton libdevice.
        parallel_stub = SimpleNamespace(
            lm_head_vp_size=1,
            enable_dp_lm_head=False,
            enable_tp_lm_head_all_to_all=False,
            tp_size=1,
            attn_dp_size=1,
        )
        exec_stub = SimpleNamespace(
            features=SimpleNamespace(
                enable_fp32_lm_head=False,
                aux_hidden_state_capture=None,
                return_aux_hidden_state_layer_ids=None,
            ),
            deterministic=SimpleNamespace(rl_on_policy_target=None),
        )
        with (
            patch.object(lp_mod, "lm_head_vp_group", return_value=None),
            patch.object(lp_mod, "get_parallel", return_value=parallel_stub),
            patch.object(lp_mod, "get_exec", return_value=exec_stub),
        ):
            proc = lp_mod.LogitsProcessor(
                SimpleNamespace(
                    vocab_size=16,
                    final_logit_softcapping=30.0,
                    logit_scale=1.0,
                    vocab_size_padded=16,
                )
            )
        raw = self._randn(2, 16, dtype=torch.bfloat16) * 20.0
        buf = torch.empty((2, 16), dtype=torch.float32, device=self.device)
        with (
            patch.object(lp_mod, "_is_npu", True),
            patch.object(
                lp_mod,
                "softcap_to_float32_logits",
                side_effect=AssertionError("CUDA Triton softcap must not run on NPU"),
            ),
            patch.object(
                lp_mod,
                "cast_to_float32_logits",
                side_effect=AssertionError("CUDA Triton cast must not run on NPU"),
            ),
        ):
            fin = proc._finish_logits(
                raw,
                SimpleNamespace(next_token_logits_buffer=buf),
                use_logits_buffer=True,
            )
            ref = 30.0 * torch.tanh(raw.float() / 30.0)
            torch.testing.assert_close(fin, ref, atol=1e-2, rtol=1e-2)

        # 4. fused_extend_sconv_metadata checks is_npu(), not is_cuda(), so ROCm is not blocked.
        cache_idx = torch.zeros(2, dtype=torch.int64)
        with patch.object(sconv_mod, "is_npu", return_value=True):
            self.assertIsNone(
                sconv_mod.fused_extend_sconv_metadata(
                    B=2,
                    T=4,
                    cache_indices=cache_idx,
                    his_mode=sconv_mod.HIS_ZEROS,
                    extend_seq_lens=torch.tensor([2, 2], dtype=torch.int32),
                )
            )

        # 5. Live ForwardBatch resolves pools/backend via ForwardContext + .resolve()
        #    and normalizes FIA-layout (num_pages * page_size, 1, H, D) views.
        from sglang.srt.hardware_backend.npu.inkling2 import attention as npu_attn_mod
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )

        page_size, num_pages, kv_heads, head_dim = 16, 4, 2, 16
        k_fia = self._randn(
            num_pages * page_size, 1, kv_heads, head_dim, dtype=torch.bfloat16
        )
        v_fia = self._randn(
            num_pages * page_size, 1, kv_heads, head_dim, dtype=torch.bfloat16
        )
        expected_bt = torch.tensor(
            [[2, 3], [0, 0]], dtype=torch.int32, device=self.device
        )
        leaf_backend = SimpleNamespace(
            forward_metadata=SimpleNamespace(block_tables=expected_bt)
        )

        test_device = self.device

        class _ResolvingWrapper:
            def __init__(self):
                self.token_to_kv_pool = SimpleNamespace(
                    page_size=page_size, get_kv_buffer=lambda _lid: (k_fia, v_fia)
                )
                self.req_to_token_pool = SimpleNamespace(
                    req_to_token=torch.zeros(
                        (2, 64), dtype=torch.int32, device=test_device
                    )
                )
                self.resolved_modes = []

            def resolve(self, mode):
                self.resolved_modes.append(mode)
                return leaf_backend

        wrapper = _ResolvingWrapper()
        real_fb = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=2,
            input_ids=torch.zeros(2, dtype=torch.int64, device=self.device),
            req_pool_indices=torch.tensor(
                [0, 1], dtype=torch.int64, device=self.device
            ),
            seq_lens=torch.tensor([5, 0], dtype=torch.int32, device=self.device),
            out_cache_loc=torch.arange(2, dtype=torch.int64, device=self.device),
            seq_lens_sum=5,
        )
        captured = []

        def _fake_triton(q, kp, vp, rb, bt, sl, *, scaling, window):
            captured.append(
                (tuple(kp.shape), tuple(vp.shape), bt.tolist(), sl.tolist())
            )
            return (
                torch.zeros_like(q, dtype=torch.float32),
                torch.zeros(q.shape[:2], dtype=torch.float32, device=q.device),
            )

        with (
            forward_context(ForwardContext(attn_backend=wrapper)),
            patch.object(
                npu_attn_mod,
                "_can_use_paged_decode_triton",
                side_effect=lambda q, kp, vp, rb, ps: (
                    kp.ndim == 4 and kp.shape[1] == ps and vp.shape[1] == ps
                ),
            ),
            patch.object(
                npu_attn_mod, "_paged_rel_bias_decode_triton", side_effect=_fake_triton
            ),
        ):
            paged_rel_bias_attention(
                self._randn(2, 4, head_dim, dtype=torch.bfloat16),
                None,
                None,
                self._randn(2, 4, 8, dtype=torch.bfloat16),
                SimpleNamespace(layer_id=0, scaling=head_dim**-0.5),
                real_fb,
                is_local=False,
                sliding_window_size=0,
                save_kv_cache=False,
            )
        self.assertEqual(wrapper.resolved_modes, [ForwardMode.DECODE])
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0][0], (num_pages, page_size, kv_heads, head_dim))
        self.assertEqual(captured[0][1], (num_pages, page_size, kv_heads, head_dim))
        self.assertEqual(captured[0][2], [[2, 3], [0, 0]])
        self.assertEqual(captured[0][3], [5, 0])


if __name__ == "__main__":
    unittest.main()
