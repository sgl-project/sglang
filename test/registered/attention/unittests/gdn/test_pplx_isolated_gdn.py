"""GPU unit tests for PPLX isolated full attention and gated delta layers."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.pplx_isolated import (
    build_layout,
    full_attention,
    gated_delta,
    native_gated_rms_norm,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


def _dense_isolated_attention_mask(
    input_ids: list[int],
    lengths: list[int],
    separator_id: int,
    marker_id: int,
    device: torch.device | str,
) -> torch.Tensor:
    total = len(input_ids)
    allowed = torch.zeros(total, total, dtype=torch.bool, device=device)
    offset = 0
    for length in lengths:
        ids = input_ids[offset : offset + length]
        context = ids.index(separator_id) + 1
        allowed[offset : offset + context, offset : offset + length] = True
        begin = context
        for i, token in enumerate(ids):
            if token == marker_id:
                end = i + 1
                allowed[offset + begin : offset + end, offset : offset + context] = True
                allowed[
                    offset + begin : offset + end, offset + begin : offset + end
                ] = True
                begin = end
        offset += length
    return allowed


def _dense_attention_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    allowed: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    return (
        F.scaled_dot_product_attention(
            q.permute(1, 0, 2).unsqueeze(0),
            k.permute(1, 0, 2).unsqueeze(0),
            v.permute(1, 0, 2).unsqueeze(0),
            attn_mask=allowed,
            enable_gqa=q.shape[1] != k.shape[1],
            scale=scale,
        )[0]
        .permute(1, 0, 2)
        .reshape(q.shape[0], -1)
    )


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestPplxIsolatedGDN(CustomTestCase):
    def setUp(self):
        torch.manual_seed(123)

    def test_full_attention_matches_dense_mask(self):
        ids = [1, 9, 2, 8, 3, 8, 9, 8]
        lengths = [6, 2]
        layout = build_layout(ids, lengths, 9, 8, 1, "cuda")
        q = torch.randn(8, 2, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(8, 1, 64, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(8, 1, 64, device="cuda", dtype=torch.bfloat16)
        scale = 64**-0.5
        allowed = _dense_isolated_attention_mask(ids, lengths, 9, 8, "cuda")
        expected = _dense_attention_oracle(q, k, v, allowed, scale)
        actual = full_attention(q, k, v, layout, 2, 1, 64, scale)
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)

    def test_gated_delta_matches_branched_recurrence(self):
        dtype = torch.bfloat16
        ids = [1, 9, 2, 8, 3, 8, 9, 8]
        lengths = [6, 2]
        segments = (
            (slice(0, 2), (slice(2, 4), slice(4, 6))),
            (slice(6, 7), (slice(7, 8),)),
        )
        for taps in (1, 4):
            with self.subTest(taps=taps):
                layout = build_layout(ids, lengths, 9, 8, taps, "cuda")
                projection = torch.randn(8, 256, device="cuda", dtype=dtype) * 0.2
                ba = torch.randn(8, 2, device="cuda", dtype=dtype)
                weight = torch.randn(192, 1, taps, device="cuda", dtype=dtype) * 0.3
                norm_weight = (
                    1 + 0.1 * torch.randn(64, device="cuda", dtype=dtype)
                ).to(dtype)
                norm_eps = 1e-6
                module = SimpleNamespace(
                    fix_query_key_value_ordering=lambda x, gates: (
                        *x.split(64, dim=-1),
                        *gates.split(1, dim=-1),
                    ),
                    activation="silu",
                    conv1d=SimpleNamespace(weight=weight, bias=None),
                    key_dim=64,
                    value_dim=64,
                    attn_tp_size=1,
                    head_k_dim=64,
                    head_v_dim=64,
                    A_log=torch.zeros(1, device="cuda"),
                    dt_bias=torch.zeros(1, device="cuda", dtype=dtype),
                    norm=SimpleNamespace(weight=norm_weight, eps=norm_eps),
                    out_proj=lambda x: (x, None),
                )

                # Evaluate each (context, question) pair independently as a causal sequence.
                expected = torch.empty(8, 64, device="cuda", dtype=dtype)
                mixed_raw = projection[:, :192]
                z_all = projection[:, 192:]
                for ctx_slice, q_slices in segments:
                    ctx_len = ctx_slice.stop - ctx_slice.start
                    for q_slice in q_slices:
                        seq_raw = torch.cat(
                            (mixed_raw[ctx_slice], mixed_raw[q_slice]), dim=0
                        )
                        seq_ba = torch.cat((ba[ctx_slice], ba[q_slice]), dim=0)
                        seq_z = torch.cat((z_all[ctx_slice], z_all[q_slice]), dim=0)
                        padded = F.pad(seq_raw.T.unsqueeze(0).float(), (taps - 1, 0))
                        conv = F.conv1d(padded, weight.float(), groups=192)[0].T.to(
                            dtype
                        )
                        q, k, v = F.silu(conv).float().split(64, dim=-1)
                        q = q * (q.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
                        k = k * (k.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
                        beta = seq_ba[:, 0].sigmoid().float()
                        decay = (-F.softplus(seq_ba[:, 1].float())).exp()
                        state = torch.zeros(64, 64, device="cuda")
                        seq_out = torch.empty(seq_raw.shape[0], 64, device="cuda")
                        for t in range(seq_raw.shape[0]):
                            state = state * decay[t]
                            delta = (v[t] - state @ k[t]) * beta[t]
                            state = state + delta[:, None] * k[t][None, :]
                            seq_out[t] = (state @ q[t]) * (64**-0.5)
                        gated = native_gated_rms_norm(
                            seq_out.to(dtype), seq_z, norm_weight, norm_eps
                        )
                        expected[ctx_slice] = gated[:ctx_len]
                        expected[q_slice] = gated[ctx_len:]

                with torch.inference_mode():
                    actual = gated_delta(module, projection, ba, layout)
                torch.testing.assert_close(
                    actual.float(), expected.float(), atol=0.01, rtol=0.03
                )


if __name__ == "__main__":
    unittest.main()
