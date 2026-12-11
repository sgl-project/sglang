import math
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.layers.dcp.comm import cp_lse_ag_out_rs_mha
from sglang.srt.layers.dcp.layout import get_dcp_lens
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="4-gpu-b200")


class _FakeDCPGroup:
    """Single-process simulation of a DCP process group for deterministic tests."""

    def __init__(self, world_size: int, rank: int, peer_outs=None, peer_lses=None):
        self.world_size = world_size
        self.rank_in_group = rank
        self._peer_outs = peer_outs
        self._peer_lses = peer_lses

    def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        if dim == 0 and self._peer_lses is not None:
            return torch.cat(self._peer_lses, dim=0)
        return torch.cat([tensor for _ in range(self.world_size)], dim=dim)

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._peer_outs is not None:
            return sum(self._peer_outs)
        return tensor


def _exact_attention_and_lse_base2(q, k, v, scale):
    """Reference attention returning (out [T, H, D], lse_base2 [T, H])."""
    # q: [T, Hq, D], k/v: [S, Hkv, D]
    T, Hq, D = q.shape
    S, Hkv, _ = k.shape
    if S == 0:
        return (
            torch.zeros((T, Hq, D), dtype=torch.float32),
            torch.full((T, Hq), -float("inf"), dtype=torch.float32),
        )
    rep = Hq // Hkv
    k_rep = k.repeat_interleave(rep, dim=1)
    v_rep = v.repeat_interleave(rep, dim=1)
    scores = torch.einsum("thd,shd->ths", q.float(), k_rep.float()) * scale
    lse_e = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("ths,shd->thd", probs, v_rep.float())
    return out, lse_e / math.log(2.0)


class TestFlashInferDCPGQA(unittest.TestCase):
    def test_cp_lse_ag_out_rs_mha_base2_matches_full_attention(self):
        """Base-2 LSE merge across DCP=2 and DCP=4 (including empty shards) matches
        exact full-sequence attention and returns exact combined base-2 LSE."""
        torch.manual_seed(0)
        for dcp_size in (2, 4):
            for seq_len in (1, 2, 13):
                T, Hq, Hkv, D = 3, 8, 2, 16
                scale = 1.0 / math.sqrt(D)
                q = torch.randn(T, Hq, D)
                k = torch.randn(seq_len, Hkv, D)
                v = torch.randn(seq_len, Hkv, D)
                ref_out, ref_lse2 = _exact_attention_and_lse_base2(q, k, v, scale)

                partials_o, partials_lse = [], []
                for r in range(dcp_size):
                    idx = (
                        torch.arange(r, seq_len, dcp_size)
                        if r < seq_len
                        else torch.empty(0, dtype=torch.long)
                    )
                    o_r, lse_r = _exact_attention_and_lse_base2(q, k[idx], v[idx], scale)
                    partials_o.append(o_r)
                    partials_lse.append(lse_r)

                # Simulate all_reduce of weighted partials across ranks
                ln2 = math.log(2.0)
                lses = torch.stack(partials_lse, dim=0)
                global_lse_e = torch.logsumexp(lses * ln2, dim=0)
                weighted = [
                    partials_o[r].nan_to_num(0.0)
                    * torch.exp(partials_lse[r] * ln2 - global_lse_e)
                    .unsqueeze(-1)
                    .nan_to_num(0.0)
                    for r in range(dcp_size)
                ]

                h_local = Hq // dcp_size
                for r in range(dcp_size):
                    group = _FakeDCPGroup(
                        dcp_size, r, peer_outs=weighted, peer_lses=partials_lse
                    )
                    merged_o, merged_lse = cp_lse_ag_out_rs_mha(
                        partials_o[r].clone(),
                        partials_lse[r].clone(),
                        group,
                        return_lse=True,
                        is_lse_base_on_e=False,
                    )
                    sl = slice(r * h_local, (r + 1) * h_local)
                    torch.testing.assert_close(
                        merged_o, ref_out[:, sl, :], atol=1e-5, rtol=1e-5
                    )
                    torch.testing.assert_close(
                        merged_lse, ref_lse2[:, sl], atol=1e-5, rtol=1e-5
                    )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton kernel test")
    def test_dcp_lse_combine_triton_non_contiguous_return_lse(self):
        """dcp_lse_combine_triton with return_lse=True on non-contiguous packed
        recv_lse (matching dcp_a2a_lse_reduce layout) must write exact base-2 LSE
        without out-of-bounds stride indexing, including all-empty (-inf) rows."""
        from sglang.kernels.ops.attention.dcp_kernels import dcp_lse_combine_triton

        torch.manual_seed(42)
        for D in (128, 256):
            N, B, H_local = 2, 5, 4
            lpd = 2  # bf16 -> 2 elements per float32
            # Build packed buffer just like dcp_a2a_lse_reduce
            buf = torch.empty(
                (N, B, H_local, D + lpd), dtype=torch.bfloat16, device="cuda"
            )
            recv_o = buf[:, :, :, :D]
            recv_lse = buf.view(torch.float32)[:, :, :, D // lpd]
            assert not recv_lse.is_contiguous()

            o_vals = torch.randn(N, B, H_local, D, dtype=torch.bfloat16, device="cuda")
            lse_vals = torch.randn(N, B, H_local, dtype=torch.float32, device="cuda")
            # Row 0: rank 1 empty (-inf); Row 1: all ranks empty (-inf)
            lse_vals[1, 0, :] = -float("inf")
            o_vals[1, 0, :, :] = 0.0
            lse_vals[:, 1, :] = -float("inf")
            o_vals[:, 1, :, :] = 0.0
            recv_o.copy_(o_vals)
            recv_lse.copy_(lse_vals)

            out, out_lse = dcp_lse_combine_triton(
                recv_o, recv_lse, is_lse_base_on_e=False, return_lse=True
            )
            self.assertEqual(out.shape, (B, H_local, D))
            self.assertEqual(out_lse.shape, (B, H_local))

            # Verify row 0 matches rank 0 exactly
            torch.testing.assert_close(out[0], o_vals[0, 0], atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(out_lse[0], lse_vals[0, 0], atol=1e-5, rtol=1e-5)

            # Verify row 1 (all -inf) gives 0 output and -inf LSE (no NaN)
            self.assertTrue(torch.all(out[1] == 0.0))
            self.assertTrue(torch.all(torch.isneginf(out_lse[1])))

            # Verify rows 2..4 match base-2 logsumexp reference
            ln2 = math.log(2.0)
            ref_lse_e = torch.logsumexp(lse_vals[:, 2:] * ln2, dim=0)
            ref_lse2 = ref_lse_e / ln2
            w = torch.exp(lse_vals[:, 2:] * ln2 - ref_lse_e.unsqueeze(0)).unsqueeze(-1)
            ref_o = (o_vals[:, 2:].float() * w).sum(dim=0).to(torch.bfloat16)
            torch.testing.assert_close(out[2:], ref_o, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(out_lse[2:], ref_lse2, atol=1e-4, rtol=1e-4)

    def test_flashinfer_dcp_extend_preserves_full_kv_heads_for_store(self):
        """FlashInfer DCP extend must slice K/V to rank-local heads for ragged
        self-attention while storing full replicated K/V heads into the KV cache
        using the masked DCP write path."""
        from sglang.srt.layers.attention.flashinfer_backend import (
            FlashInferAttnBackend,
            PrefillMetadata,
        )

        backend = object.__new__(FlashInferAttnBackend)
        backend.dcp_size = 2
        backend.dcp_rank = 1
        backend.num_wrappers = 1
        backend.dispatch_reason = None
        backend.prefill_uses_dequant_workspace = False
        backend.is_dllm_model = False

        ragged_calls = []
        store_calls = []

        class _FakeRagged:
            def forward(self, q, k, v, **kwargs):
                ragged_calls.append((tuple(q.shape), tuple(k.shape), tuple(v.shape)))
                return torch.zeros_like(q)

        class _FakeKVLayer:
            def store(self, layer, loc, k, v, *scales, **kwargs):
                store_calls.append(
                    (
                        tuple(k.shape),
                        tuple(v.shape),
                        loc.loc.tolist(),
                        kwargs.get("dcp_kv_mask").tolist(),
                    )
                )

        backend.prefill_wrappers_ragged = [_FakeRagged()]
        backend.forward_metadata = PrefillMetadata(
            prefill_wrappers=[MagicMock()],
            use_ragged=True,
            extend_no_prefix=True,
        )
        kv_layers = MagicMock()
        kv_layers.read.return_value.kv.return_value = (None, None)
        kv_layers.layer.return_value = _FakeKVLayer()
        backend.token_to_kv_pool = SimpleNamespace(layer_router=kv_layers)
        backend._kv_write_scales = lambda layer: ()

        T, Hq_local, Hkv_rep, D = 4, 6, 4, 16
        q = torch.randn(T, Hq_local * D)
        k = torch.randn(T, Hkv_rep, D)
        v = torch.randn(T, Hkv_rep, D)
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=Hq_local,
            tp_k_head_num=Hkv_rep,
            tp_v_head_num=Hkv_rep,
            head_dim=D,
            scaling=1.0 / math.sqrt(D),
            sliding_window_size=-1,
            logit_cap=0.0,
            is_cross_attention=False,
            attn_type=None,
            k_scale_float=None,
            v_scale_float=None,
        )
        forward_batch = SimpleNamespace(
            out_cache_loc=torch.tensor([10, 11, 12, 13], dtype=torch.int64),
            out_cache_loc_is_physical=True,
            positions=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
            dcp_kv_mask=None,
        )

        out = backend.forward_extend(q, k, v, layer, forward_batch, save_kv_cache=True)
        self.assertEqual(out.shape, (T, Hq_local * D))
        # Ragged attention saw rank-local sliced K/V heads (4 // 2 = 2)
        self.assertEqual(ragged_calls, [((T, Hq_local, D), (T, 2, D), (T, 2, D))])
        # KV store received full un-sliced K/V heads (4), halved locs, and rank-1 mask
        self.assertEqual(
            store_calls,
            [((T, Hkv_rep, D), (T, Hkv_rep, D), [5, 5, 6, 6], [False, True, False, True])],
        )

    def test_dcp_lens_cpu_override_matches_device(self):
        """fast_decode_plan CPU indptr override under DCP must match get_dcp_lens."""
        seq_lens_cpu = torch.tensor([1, 2, 5, 16, 17], dtype=torch.int32)
        for dcp_size in (2, 4):
            total = torch.zeros_like(seq_lens_cpu)
            for r in range(dcp_size):
                local = get_dcp_lens(seq_lens_cpu, dcp_size, r)
                total += local
            torch.testing.assert_close(total, seq_lens_cpu)

    def test_attention_dcp_size_keeps_flashinfer_draft_at_one(self):
        """Non-MLA FlashInfer draft workers keep ordinary TP sharding (dcp_size=1),
        while non-MLA target workers use the configured dcp_size."""
        from sglang.srt.configs.attention_execution import attention_dcp_size
        from sglang.srt.configs.model_config import AttentionArch

        gqa_cfg = SimpleNamespace(attention_arch=AttentionArch.MHA, hf_config=None)
        self.assertEqual(
            attention_dcp_size(
                backend="flashinfer",
                model_config=gqa_cfg,
                dcp_size=4,
                is_draft_worker=False,
                is_dspark=False,
                is_hip=False,
            ),
            4,
        )
        self.assertEqual(
            attention_dcp_size(
                backend="flashinfer",
                model_config=gqa_cfg,
                dcp_size=4,
                is_draft_worker=True,
                is_dspark=False,
                is_hip=False,
            ),
            1,
        )

    def test_flashinfer_dcp_rejects_non_ragged_extend(self):
        """Non-ragged paged extend (such as target verification) must raise
        NotImplementedError under FlashInfer GQA DCP rather than silently
        bypassing DCP KV masking and Q gather."""
        from sglang.srt.layers.attention.flashinfer_backend import (
            FlashInferAttnBackend,
            PrefillMetadata,
        )

        backend = object.__new__(FlashInferAttnBackend)
        backend.dcp_size = 2
        backend.dcp_rank = 0
        backend.num_wrappers = 1
        backend.dispatch_reason = None
        backend.prefill_uses_dequant_workspace = False
        backend.forward_metadata = PrefillMetadata(
            prefill_wrappers=[MagicMock()],
            use_ragged=False,
            extend_no_prefix=False,
        )
        kv_layers = MagicMock()
        kv_layers.read.return_value.kv.return_value = (None, None)
        backend.token_to_kv_pool = SimpleNamespace(layer_router=kv_layers)

        layer = SimpleNamespace(
            layer_id=0,
            sliding_window_size=-1,
            logit_cap=0.0,
            is_cross_attention=False,
        )
        q = torch.randn(2, 16)
        with self.assertRaises(NotImplementedError):
            backend.forward_extend(q, None, None, layer, SimpleNamespace())

    def test_shared_context_beam_attention_disabled_under_dcp(self):
        """Shared-context beam attention must report unsupported when DCP is enabled."""
        from sglang.srt.beam_search.shared_context_attention import _unsupported_reason

        runner = SimpleNamespace(decode_attention_backend_str="flashinfer")
        with patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(dcp_enabled=True),
        ):
            reason = _unsupported_reason(runner)
        self.assertIsNotNone(reason)
        self.assertIn("decode context parallelism", reason)


if __name__ == "__main__":
    unittest.main()
