# SPDX-License-Identifier: Apache-2.0
"""Runtime routing of small-head attention-sink layers to Triton sparse-MLA
kernels across Hy4-Flash TP=4 and TP=8 shapes against an fp32 reference."""

import unittest

import torch

from sglang.srt.layers.attention.dsa.h20_sink_route import forward_h20_sink_small_heads
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=25, stage="base-b-kernel-unit", runner_config="1-gpu-large")

D_QK, D_V, SM_SCALE = 576, 512, 0.0625


class _MinimalSinkBackend(DeepseekSparseAttnBackend):
    """Lightweight backend adapter without bypassing constructors via __new__."""

    def __init__(self, *, route: bool = True, num_sms: int = 78):
        self._h20_sink_route = route
        self._h20_num_sms = num_sms
        self.dsa_index_topk = 2048
        self.dsa_triton_union = 0
        self._triton_sparse_mla_workspaces = {}
        self.sparse_prefill_small_heads = False
        self.flashmla_sparse_head_padding = 64
        self._sink_pad_cache = {}


def _reference(q, kv, indices, attn_sink):
    T, h, _ = q.shape
    out = torch.zeros(T, h, D_V, dtype=torch.float32, device=q.device)
    qf, kf = q.float(), kv.float()
    for t in range(T):
        idx = indices[t]
        idx = idx[idx >= 0]
        if idx.numel() == 0:
            continue
        k = kf[idx]
        scores = torch.cat([(qf[t] @ k.T) * SM_SCALE, attn_sink[:, None]], dim=-1)
        out[t] = torch.softmax(scores, dim=-1)[:, : k.shape[0]] @ k[:, :D_V]
    return out.to(torch.bfloat16)


def _inputs(T, S, h, topk, seed, valid_frac=0.8):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(T, h, D_QK, dtype=torch.bfloat16, device="cuda", generator=g)
    kv = torch.randn(S, D_QK, dtype=torch.bfloat16, device="cuda", generator=g)
    idx = torch.full((T, topk), -1, dtype=torch.int32, device="cuda")
    n = max(1, int(topk * valid_frac))
    for t in range(T):
        idx[t, :n] = torch.randperm(S, device="cuda", generator=g)[:n].to(torch.int32)
    sink = torch.randn(h, dtype=torch.float32, device="cuda", generator=g) * 4.0
    return q, kv, idx, sink


def _assert_matches(case, out, ref, tag):
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    mabs = (out.float() - ref.float()).abs().max().item()
    case.assertGreater(cos, 0.999, f"{tag}: cosine {cos:.6f}")
    case.assertLess(mabs, 0.05, f"{tag}: max_abs {mabs:.4f}")


@unittest.skipIf(not torch.cuda.is_available(), "Test requires CUDA")
class TestH20SinkRoute(CustomTestCase):
    """Covers TP=4 (H=8, 16) and TP=8 (H=4, 8) shapes across split-K verify,
    `q_parts` split input, DFly draft widths (2112, 2176), and union prefill."""

    def test_tp4_and_tp8_shapes_match_reference(self):
        num_sms = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        backend = _MinimalSinkBackend(route=True, num_sms=num_sms)
        for h, width, T, use_q_parts in (
            (4, 2048, 6, True),  # TP=8 DSA verify via q_parts
            (4, 2112, 6, True),  # TP=8 Hy4-Flash-FP8 DFly draft verify
            (8, 2048, 6, False),  # TP=4 DSA verify
            (8, 2176, 6, True),  # TP=4 Hy4-Flash BF16 DFly draft verify
            (8, 512, 48, False),  # TP=8 SWA verify
            (16, 512, 48, True),  # TP=4 SWA verify via q_parts
            (4, 2048, 515, False),  # TP=8 DSA prefill (union=4, 16-row tile + tail)
            (8, 2048, 1027, True),  # TP=4 DSA prefill (union=2, 16-row tile + tail)
            (8, 512, 1030, False),  # TP=8 SWA prefill (union=4, 32-row tile + tail)
            (16, 512, 2050, True),  # TP=4 SWA prefill (union=4, 64-row tile + tail)
        ):
            with self.subTest(h=h, width=width, T=T, q_parts=use_q_parts):
                q, kv, idx, sink = _inputs(T, width * 2, h, width, seed=T + h + width)
                lengths = (idx >= 0).sum(dim=-1).to(torch.int32)
                q_parts = (q[..., :D_V], q[..., D_V:]) if use_q_parts else None
                out = backend._forward_flashmla_sparse(
                    q_all=None if use_q_parts else q,
                    kv_cache=kv.unsqueeze(1),
                    v_head_dim=D_V,
                    page_table_1=idx,
                    sm_scale=SM_SCALE,
                    topk_length=lengths,
                    attn_sink=sink,
                    allow_small_heads=True,
                    q_parts=q_parts,
                )
                self.assertEqual(tuple(out.shape), (T, h, D_V))
                self.assertEqual(out.dtype, torch.bfloat16)
                _assert_matches(
                    self, out, _reference(q, kv, idx, sink), f"h={h} w={width} T={T}"
                )

    def test_empty_batch_returns_empty_tensor(self):
        backend = _MinimalSinkBackend(route=True, num_sms=78)
        q = torch.empty(0, 8, D_QK, dtype=torch.bfloat16, device="cuda")
        kv = torch.zeros(16, 1, D_QK, dtype=torch.bfloat16, device="cuda")
        idx = torch.empty(0, 512, dtype=torch.int32, device="cuda")
        sink = torch.zeros(8, dtype=torch.float32, device="cuda")
        out = forward_h20_sink_small_heads(
            backend,
            q_all=q,
            q_parts=None,
            kv_cache=kv,
            v_head_dim=D_V,
            page_table_1=idx,
            sm_scale=SM_SCALE,
            topk_length=None,
            attn_sink=sink,
        )
        self.assertEqual(tuple(out.shape), (0, 8, D_V))


if __name__ == "__main__":
    unittest.main()
