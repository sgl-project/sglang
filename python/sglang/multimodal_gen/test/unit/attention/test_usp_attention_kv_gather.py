import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.attention.layer import (
    UlyssesAttention,
    UlyssesAttention_VSA,
    USPAttention,
    _count_active_replicated_modes,
    _kv_gather_unsupported_reason,
    _resolve_sp_attention_mode,
    _slice_replicated_kv_for_ulysses,
)
from sglang.multimodal_gen.runtime.layers.attention.parallel.usp import (
    _expand_kv_heads_for_ulysses,
    _pad_heads_for_ulysses,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.test.test_utils import CustomTestCase

_LAYER = "sglang.multimodal_gen.runtime.layers.attention.layer"


class _SdpaAttention:
    def __init__(self, scale: float):
        self.scale = scale

    def forward(self, q, k, v, _ctx):
        q_, k_, v_ = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if q_.shape[1] != k_.shape[1]:
            rep = q_.shape[1] // k_.shape[1]
            k_ = k_.repeat_interleave(rep, dim=1)
            v_ = v_.repeat_interleave(rep, dim=1)
        return F.scaled_dot_product_attention(
            q_,
            k_,
            v_,
            dropout_p=0.0,
            is_causal=False,
            scale=self.scale,
        ).transpose(1, 2)


def _make_attention(head_dim: int) -> USPAttention:
    obj = USPAttention.__new__(USPAttention)
    obj.causal = False
    obj.backend = AttentionBackendEnum.TORCH_SDPA
    obj.softmax_scale = head_dim**-0.5
    obj.attn_impl = _SdpaAttention(obj.softmax_scale)
    obj.allow_cudnn_sdp = False
    obj.skip_sequence_parallel = False
    obj.sp_attention_mode = "kv_gather"
    obj.sp_attention_mode_is_auto = False
    return obj


def _reference_attention(q, k, v, scale, key_mask=None, query_mask=None):
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=None if key_mask is None else key_mask[:, None, None, :],
        dropout_p=0.0,
        is_causal=False,
        scale=scale,
    ).transpose(1, 2)
    if query_mask is not None:
        out = out * query_mask[:, :, None, None]
    return out


class TestUSPAttentionKVGather(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.heads = 3
        self.head_dim = 4
        self.attn = _make_attention(self.head_dim)

    def _run(self, q, k, v, gathered, **kwargs):
        with (
            patch(f"{_LAYER}.get_ring_parallel_world_size", return_value=1),
            patch(
                f"{_LAYER}.sequence_model_parallel_all_gather",
                side_effect=gathered,
            ),
        ):
            return self.attn._forward_with_kv_gather(
                q,
                k,
                v,
                None,
                kwargs.pop("attn_mask", None),
                kwargs.pop("attn_mask_meta", None),
                kwargs.pop("num_replicated_prefix", 0),
                kwargs.pop("num_replicated_suffix", 0),
                kwargs.pop("num_replicated_kv_prefix", 0),
            )

    def test_local_queries_attend_gathered_kv(self):
        q = torch.randn(1, 3, self.heads, self.head_dim)
        k = torch.randn(1, 3, self.heads, self.head_dim)
        v = torch.randn(1, 3, self.heads, self.head_dim)
        full_k = torch.randn(1, 6, self.heads, self.head_dim)
        full_v = torch.randn(1, 6, self.heads, self.head_dim)

        out = self._run(q, k, v, [full_k, full_v])
        expected = _reference_attention(q, full_k, full_v, self.attn.softmax_scale)

        torch.testing.assert_close(out, expected)

    def test_replicated_prefix_is_not_duplicated(self):
        prefix = 2
        q = torch.randn(1, 4, self.heads, self.head_dim)
        k = torch.randn(1, 4, self.heads, self.head_dim)
        v = torch.randn(1, 4, self.heads, self.head_dim)
        gathered_k_suffix = torch.randn(1, 4, self.heads, self.head_dim)
        gathered_v_suffix = torch.randn(1, 4, self.heads, self.head_dim)
        full_k = torch.cat([k[:, :prefix], gathered_k_suffix], dim=1)
        full_v = torch.cat([v[:, :prefix], gathered_v_suffix], dim=1)

        out = self._run(
            q,
            k,
            v,
            [gathered_k_suffix, gathered_v_suffix],
            num_replicated_prefix=prefix,
        )
        expected = _reference_attention(q, full_k, full_v, self.attn.softmax_scale)

        torch.testing.assert_close(out, expected)

    def test_padding_mask_uses_local_queries_and_global_keys(self):
        q = torch.randn(2, 3, self.heads, self.head_dim)
        k = torch.randn(2, 3, self.heads, self.head_dim)
        v = torch.randn(2, 3, self.heads, self.head_dim)
        full_k = torch.randn(2, 6, self.heads, self.head_dim)
        full_v = torch.randn(2, 6, self.heads, self.head_dim)
        query_mask = torch.tensor([[True, True, False], [True, True, True]])
        key_mask = torch.tensor(
            [
                [True, True, False, True, False, False],
                [True, True, True, True, True, False],
            ]
        )

        out = self._run(
            q,
            k,
            v,
            [full_k, full_v, key_mask],
            attn_mask=query_mask,
            attn_mask_meta={},
        )
        expected = _reference_attention(
            q,
            full_k,
            full_v,
            self.attn.softmax_scale,
            key_mask=key_mask,
            query_mask=query_mask,
        )

        torch.testing.assert_close(out, expected)

    def test_separate_replicated_kv_prefix_gathers_only_suffix(self):
        q = torch.randn(1, 3, self.heads, self.head_dim)
        k_prefix = torch.randn(1, 2, self.heads, self.head_dim)
        v_prefix = torch.randn(1, 2, self.heads, self.head_dim)
        k_suffix = torch.randn(1, 3, self.heads, self.head_dim)
        v_suffix = torch.randn(1, 3, self.heads, self.head_dim)
        gathered_k_suffix = torch.randn(1, 6, self.heads, self.head_dim)
        gathered_v_suffix = torch.randn(1, 6, self.heads, self.head_dim)
        full_k = torch.cat([k_prefix, gathered_k_suffix], dim=1)
        full_v = torch.cat([v_prefix, gathered_v_suffix], dim=1)

        with (
            patch(
                f"{_LAYER}.get_forward_context",
                return_value=SimpleNamespace(attn_metadata=None),
            ),
            patch(f"{_LAYER}.get_sequence_parallel_world_size", return_value=2),
            patch(f"{_LAYER}.get_ring_parallel_world_size", return_value=1),
            patch(
                f"{_LAYER}.sequence_model_parallel_all_gather",
                side_effect=[gathered_k_suffix, gathered_v_suffix],
            ),
        ):
            out = self.attn.forward_with_replicated_kv_prefix(
                q, k_prefix, v_prefix, k_suffix, v_suffix
            )
        expected = _reference_attention(q, full_k, full_v, self.attn.softmax_scale)

        torch.testing.assert_close(out, expected)


class TestUlyssesAttentionKVGather(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.heads = 3
        self.head_dim = 4
        self.attn = UlyssesAttention.__new__(UlyssesAttention)
        self.attn.causal = False
        self.attn.backend = AttentionBackendEnum.TORCH_SDPA
        self.attn.softmax_scale = self.head_dim**-0.5
        self.attn.attn_impl = _SdpaAttention(self.attn.softmax_scale)
        self.attn.sp_attention_mode = "kv_gather"
        self.attn.sp_attention_mode_is_auto = False

    def _run(self, q, k, v, gathered, **kwargs):
        with (
            patch(
                f"{_LAYER}.get_forward_context",
                return_value=SimpleNamespace(attn_metadata=None),
            ),
            patch(f"{_LAYER}.get_ring_parallel_world_size", return_value=1),
            patch(
                f"{_LAYER}.sequence_model_parallel_all_gather",
                side_effect=gathered,
            ),
        ):
            return self.attn.forward(
                q,
                k,
                v,
                kwargs.get("replicated_q"),
                kwargs.get("replicated_k"),
                kwargs.get("replicated_v"),
                kwargs.get("seq_lens"),
            )

    def test_local_queries_attend_gathered_kv(self):
        q = torch.randn(1, 3, self.heads, self.head_dim)
        k = torch.randn(1, 3, self.heads, self.head_dim)
        v = torch.randn(1, 3, self.heads, self.head_dim)
        full_k = torch.randn(1, 6, self.heads, self.head_dim)
        full_v = torch.randn(1, 6, self.heads, self.head_dim)

        out, replicated_out = self._run(q, k, v, [full_k, full_v])
        expected = _reference_attention(q, full_k, full_v, self.attn.softmax_scale)

        torch.testing.assert_close(out, expected)
        self.assertIsNone(replicated_out)

    def test_replicated_suffix_is_computed_without_head_sharding(self):
        q = torch.randn(1, 3, self.heads, self.head_dim)
        k = torch.randn(1, 3, self.heads, self.head_dim)
        v = torch.randn(1, 3, self.heads, self.head_dim)
        replicated_q = torch.randn(1, 2, self.heads, self.head_dim)
        replicated_k = torch.randn(1, 2, self.heads, self.head_dim)
        replicated_v = torch.randn(1, 2, self.heads, self.head_dim)
        full_k = torch.randn(1, 6, self.heads, self.head_dim)
        full_v = torch.randn(1, 6, self.heads, self.head_dim)

        out, replicated_out = self._run(
            q,
            k,
            v,
            [full_k, full_v],
            replicated_q=replicated_q,
            replicated_k=replicated_k,
            replicated_v=replicated_v,
        )
        full_q = torch.cat([q, replicated_q], dim=1)
        full_k = torch.cat([full_k, replicated_k], dim=1)
        full_v = torch.cat([full_v, replicated_v], dim=1)
        expected = _reference_attention(full_q, full_k, full_v, self.attn.softmax_scale)

        torch.testing.assert_close(out, expected[:, : q.shape[1]])
        torch.testing.assert_close(replicated_out, expected[:, q.shape[1] :])

    def test_varlen_is_rejected(self):
        q = torch.randn(1, 3, self.heads, self.head_dim)
        with self.assertRaisesRegex(NotImplementedError, "varlen"):
            self._run(q, q, q, [], seq_lens=[3, 3])

    def test_video_sparse_attention_is_rejected(self):
        attn = UlyssesAttention_VSA.__new__(UlyssesAttention_VSA)
        attn.sp_attention_mode = "kv_gather"
        q = torch.randn(1, 3, self.heads, self.head_dim)
        with self.assertRaisesRegex(NotImplementedError, "video sparse"):
            attn.forward(q, q, q, gate_compress=q)


class TestSpAttentionModeResolution(unittest.TestCase):
    def _resolve(
        self,
        *,
        degree=2,
        sp_degree=None,
        ulysses_degree=None,
        auto=True,
        causal=False,
        sparse=False,
    ):
        sp = degree if sp_degree is None else sp_degree
        if ulysses_degree is None:
            ulysses = sp if (auto and degree == sp) else 1
        else:
            ulysses = ulysses_degree
        stub = SimpleNamespace(
            sp_degree=sp,
            ulysses_degree=ulysses,
            kv_gather_degree=degree,
            sp_split_auto=auto,
        )
        with patch(
            "sglang.multimodal_gen.runtime.server_args.get_global_server_args",
            return_value=stub,
        ):
            return _resolve_sp_attention_mode(causal=causal, sparse_backend=sparse)

    def test_gather_degree_selects_the_gather_exchange(self):
        self.assertEqual(self._resolve(), ("kv_gather", True))
        self.assertEqual(self._resolve(auto=False), ("kv_gather", False))

    def test_degree_one_is_plain_ulysses(self):
        self.assertEqual(self._resolve(degree=1), ("ulysses", False))
        self.assertEqual(self._resolve(degree=1, causal=True), ("ulysses", False))

    def test_auto_degree_falls_back_for_unsupported_layers(self):
        self.assertEqual(self._resolve(causal=True), ("ulysses", True))
        self.assertEqual(self._resolve(sparse=True), ("ulysses", True))

    def test_2d_auto_does_not_fall_back_to_partial_ulysses(self):
        # 2D auto (sp=4, u=2, k=2) cannot silently drop outer K/V ranks.
        with self.assertRaises(ValueError):
            self._resolve(
                degree=2, sp_degree=4, ulysses_degree=2, auto=True, causal=True
            )
        with self.assertRaises(NotImplementedError):
            self._resolve(
                degree=2, sp_degree=4, ulysses_degree=2, auto=True, sparse=True
            )

    def test_explicit_degree_fails_closed(self):
        with self.assertRaises(ValueError):
            self._resolve(auto=False, causal=True)
        with self.assertRaises(NotImplementedError):
            self._resolve(auto=False, sparse=True)


class TestKVGatherCallSupport(unittest.TestCase):
    def _reason(self, **overrides):
        kwargs = dict(
            qkv_pre_all_to_all=False,
            replicated_mode_count=0,
            attn_mask=None,
            num_replicated_kv_prefix=0,
            query_len=4,
        )
        kwargs.update(overrides)
        return _kv_gather_unsupported_reason(**kwargs)

    def test_plain_and_masked_calls_are_supported(self):
        self.assertIsNone(self._reason())
        self.assertIsNone(self._reason(attn_mask=torch.ones(1, 4, dtype=torch.bool)))

    def test_unsupported_shapes_are_reported(self):
        self.assertIn("pre-all-to-all", self._reason(qkv_pre_all_to_all=True))
        self.assertIn("replicated-token", self._reason(replicated_mode_count=2))
        self.assertIn(
            "KV-only prefix",
            self._reason(
                attn_mask=torch.ones(1, 4, dtype=torch.bool),
                num_replicated_kv_prefix=2,
            ),
        )
        self.assertIn("[B, S_local]", self._reason(attn_mask=torch.ones(1, 1, 4)))
        self.assertIn("integer padding", self._reason(attn_mask=torch.ones(1, 4)))
        # a cross-attention key mask: 4 keys, 2 query rows
        self.assertIn(
            "per query row",
            self._reason(attn_mask=torch.ones(1, 4, dtype=torch.bool), query_len=2),
        )

    def test_explicit_mode_raises_and_auto_falls_back_at_dispatch(self):
        attn = _make_attention(4)
        attn.skip_sequence_parallel = False
        q = torch.randn(1, 4, 3, 4)
        with (
            patch(
                f"{_LAYER}.get_forward_context",
                return_value=SimpleNamespace(attn_metadata=None),
            ),
            patch(f"{_LAYER}.get_sequence_parallel_world_size", return_value=2),
        ):
            attn.sp_attention_mode_is_auto = False
            with self.assertRaisesRegex(NotImplementedError, "pre-all-to-all"):
                attn.forward(q, q, q, qkv_pre_all_to_all=True)
            # 4 query rows against 6 keys with a key mask
            k = torch.randn(1, 6, 3, 4)
            key_mask = torch.ones(1, 6, dtype=torch.bool)
            with self.assertRaisesRegex(NotImplementedError, "per query row"):
                attn.forward(q, k, k, attn_mask=key_mask)


class TestUlyssesGQAKVReplicationAndHeadPadding(unittest.TestCase):
    """Exact Q-to-KV mapping under Ulysses GQA KV-head replication and MHA padding."""

    def test_gqa_kv_replication_matches_full_gqa_attention(self):
        torch.manual_seed(7)
        cases = (
            # Case A: divisible (zero-copy identity)
            (8, 4, 2, 4, True),
            # Case B: U % kv == 0 (minimal 1 KV head per Ulysses rank)
            (4, 1, 2, 2, False),
            (8, 2, 4, 4, False),
            # Case C: mixed GQA ratio (minimal lcm(kv, U) KV heads)
            (6, 3, 2, 6, False),
            (48, 12, 8, 24, False),
        )
        for q_heads, kv_heads, u_ws, exp_kv, expect_identity in cases:
            with self.subTest(q_heads=q_heads, kv_heads=kv_heads, u_ws=u_ws):
                b, seq, d = 1, 6, 8
                rep = 2
                scale = d**-0.5
                q = torch.randn(b, rep + seq, q_heads, d)
                k = torch.randn(b, rep + seq, kv_heads, d)
                v = torch.randn(b, rep + seq, kv_heads, d)

                k_exp, v_exp = _expand_kv_heads_for_ulysses(
                    k[:, rep:], v[:, rep:], q_heads, u_ws
                )
                self.assertEqual(k_exp.shape[2], exp_kv)
                if expect_identity:
                    self.assertEqual(k_exp.data_ptr(), k[:, rep:].data_ptr())
                    self.assertEqual(v_exp.data_ptr(), v[:, rep:].data_ptr())

                # Full unsharded GQA reference over [rep, seq].
                g = q_heads // kv_heads
                ref = _reference_attention(
                    q,
                    k.repeat_interleave(g, dim=2),
                    v.repeat_interleave(g, dim=2),
                    scale,
                )

                # Simulate per-Ulysses-rank head-sharded attention with replicated prefix.
                q_per_rank = q_heads // u_ws
                kv_per_rank = exp_kv // u_ws
                g_local = q_per_rank // kv_per_rank
                rank_outs = []
                for u_rank in range(u_ws):
                    q_r = q[:, :, u_rank * q_per_rank : (u_rank + 1) * q_per_rank]
                    k_rep_r, v_rep_r = _slice_replicated_kv_for_ulysses(
                        k[:, :rep], v[:, :rep], q_heads, u_ws, u_rank
                    )
                    k_sh_r = k_exp[
                        :, :, u_rank * kv_per_rank : (u_rank + 1) * kv_per_rank
                    ]
                    v_sh_r = v_exp[
                        :, :, u_rank * kv_per_rank : (u_rank + 1) * kv_per_rank
                    ]
                    k_r = torch.cat([k_rep_r, k_sh_r], dim=1).repeat_interleave(
                        g_local, dim=2
                    )
                    v_r = torch.cat([v_rep_r, v_sh_r], dim=1).repeat_interleave(
                        g_local, dim=2
                    )
                    rank_outs.append(_reference_attention(q_r, k_r, v_r, scale))

                reconstructed = torch.cat(rank_outs, dim=2)
                torch.testing.assert_close(reconstructed, ref, atol=1e-5, rtol=1e-5)

    def test_mha_head_padding_preserves_real_heads_without_leakage(self):
        torch.manual_seed(11)
        for heads, u_ws in ((5, 2), (30, 4)):
            with self.subTest(heads=heads, u_ws=u_ws):
                b, seq, d = 2, 6, 8
                scale = d**-0.5
                q = torch.randn(b, seq, heads, d)
                k = torch.randn(b, seq, heads, d)
                v = torch.randn(b, seq, heads, d)
                pad_heads = -heads % u_ws
                q_p, k_p, v_p = _pad_heads_for_ulysses((q, k, v), pad_heads)

                self.assertEqual(q_p.shape[2], heads + pad_heads)
                self.assertEqual(q_p.shape[2] % u_ws, 0)
                self.assertTrue(torch.all(q_p[:, :, heads:] == 0))
                self.assertTrue(torch.all(k_p[:, :, heads:] == 0))
                self.assertTrue(torch.all(v_p[:, :, heads:] == 0))

                out = _reference_attention(q_p, k_p, v_p, scale)[:, :, :-pad_heads]
                ref = _reference_attention(q, k, v, scale)
                torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


class Test2DUlyssesKVGatherSimulation(unittest.TestCase):
    """Verify 4-rank 2D Ulysses(2) x K/V-Gather(2) matches full single-rank attention."""

    def _run_4rank_2d(
        self,
        q_full,
        k_full,
        v_full,
        *,
        attn_mask_full=None,
        meta_pad_start=None,
        num_replicated_prefix=0,
        num_replicated_suffix=0,
        num_replicated_kv_prefix=0,
    ):
        u_ws, kv_ws = 2, 2
        sp_ws = u_ws * kv_ws
        d = q_full.shape[-1]
        attn = _make_attention(d)
        attn.enable_packed_qkv_input_a2a = False

        # Partition global sequence across sp_rank = kv_rank * u_ws + u_rank.
        def _shard_tensor(t, rep_prefix=0, rep_suffix=0):
            if t is None:
                return [None] * sp_ws
            if rep_prefix > 0:
                return [
                    torch.cat([t[:, :rep_prefix], s], dim=1)
                    for s in t[:, rep_prefix:].chunk(sp_ws, dim=1)
                ]
            if rep_suffix > 0:
                return [
                    torch.cat([s, t[:, -rep_suffix:]], dim=1)
                    for s in t[:, :-rep_suffix].chunk(sp_ws, dim=1)
                ]
            return list(t.chunk(sp_ws, dim=1))

        kv_prefix = num_replicated_prefix or num_replicated_kv_prefix
        q_shards = _shard_tensor(q_full, num_replicated_prefix, num_replicated_suffix)
        k_shards = _shard_tensor(k_full, kv_prefix, num_replicated_suffix)
        v_shards = _shard_tensor(v_full, kv_prefix, num_replicated_suffix)
        mask_shards = (
            [None] * sp_ws
            if num_replicated_kv_prefix > 0
            else _shard_tensor(
                attn_mask_full, num_replicated_prefix, num_replicated_suffix
            )
        )

        # Build exact per-rank Ulysses and K/V-gather collective views for
        # deterministic single-process verification across all 4 ranks.
        def _ulysses_group_chunks(shards, kv_rank):
            return [shards[kv_rank * u_ws + u] for u in range(u_ws)]

        def _strip_rep(t, is_q):
            if num_replicated_prefix > 0:
                return t[:, num_replicated_prefix:]
            if num_replicated_suffix > 0:
                return t[:, :-num_replicated_suffix]
            if num_replicated_kv_prefix > 0 and not is_q:
                return t[:, num_replicated_kv_prefix:]
            return t

        # Precompute inner Ulysses outputs per rank for K/V gather across outer ranks.
        q_u_by_rank, k_u_by_rank, v_u_by_rank = {}, {}, {}
        for sp_rank in range(sp_ws):
            kv_r, u_r = divmod(sp_rank, u_ws)
            qs = [_strip_rep(x, True) for x in _ulysses_group_chunks(q_shards, kv_r)]
            ks = [_strip_rep(x, False) for x in _ulysses_group_chunks(k_shards, kv_r)]
            vs = [_strip_rep(x, False) for x in _ulysses_group_chunks(v_shards, kv_r)]
            # Apply real head padding if MHA non-divisible, then real GQA KV expansion.
            pad_h = (
                -qs[0].shape[2] % u_ws
                if qs[0].shape[2] == ks[0].shape[2] == vs[0].shape[2]
                else 0
            )
            if pad_h:
                qs = [_pad_heads_for_ulysses((t,), pad_h)[0] for t in qs]
                ks = [_pad_heads_for_ulysses((t,), pad_h)[0] for t in ks]
                vs = [_pad_heads_for_ulysses((t,), pad_h)[0] for t in vs]
            ks_exp, vs_exp = zip(
                *(
                    _expand_kv_heads_for_ulysses(ki, vi, qi.shape[2], u_ws)
                    for qi, ki, vi in zip(qs, ks, vs)
                )
            )
            q_cat = torch.cat(qs, dim=1)
            k_cat = torch.cat(ks_exp, dim=1)
            v_cat = torch.cat(vs_exp, dim=1)
            hq = q_cat.shape[2] // u_ws
            hk = k_cat.shape[2] // u_ws
            q_u_by_rank[sp_rank] = q_cat[:, :, u_r * hq : (u_r + 1) * hq].contiguous()
            k_u_by_rank[sp_rank] = k_cat[:, :, u_r * hk : (u_r + 1) * hk].contiguous()
            v_u_by_rank[sp_rank] = v_cat[:, :, u_r * hk : (u_r + 1) * hk].contiguous()

        # First pass: capture per-rank pre-output-A2A outputs from real _forward_with_2d_ulysses_kv_gather.
        pre_out_by_rank = {}
        rep_out_by_rank = {}
        for sp_rank in range(sp_ws):
            kv_r, u_r = divmod(sp_rank, u_ws)
            kv_group_ranks = [k_i * u_ws + u_r for k_i in range(kv_ws)]
            u_group_ranks = [kv_r * u_ws + u_i for u_i in range(u_ws)]

            def _fake_kv_ag(t, dim=1, _kv_ranks=kv_group_ranks, _sp_r=sp_rank):
                if t.dtype == torch.bool:
                    parts = [
                        torch.cat(
                            [
                                _strip_rep(mask_shards[r], True)
                                for r in [k_i * u_ws + u_i for u_i in range(u_ws)]
                            ],
                            dim=1,
                        )
                        for k_i in range(kv_ws)
                    ]
                    return torch.cat(parts, dim=dim)
                src = k_u_by_rank if torch.equal(t, k_u_by_rank[_sp_r]) else v_u_by_rank
                return torch.cat([src[r] for r in _kv_ranks], dim=dim)

            def _fake_u_ag(t, dim=1, _u_ranks=u_group_ranks, _sp_r=sp_rank):
                if dim == 1 and t.dtype == torch.bool:
                    return torch.cat(
                        [_strip_rep(mask_shards[r], True) for r in _u_ranks], dim=1
                    )
                rep_out_by_rank[_sp_r] = t.clone()
                return t

            def _fake_out_a2a(x, head_dim=2, _sp_r=sp_rank):
                pre_out_by_rank[_sp_r] = x.clone()
                return x

            meta = (
                {"pad_start": meta_pad_start, "pad_end": q_full.shape[1]}
                if meta_pad_start is not None
                else None
            )
            with (
                patch(
                    f"{_LAYER}.get_forward_context",
                    return_value=SimpleNamespace(attn_metadata=None),
                ),
                patch(f"{_LAYER}.get_sequence_parallel_world_size", return_value=sp_ws),
                patch(f"{_LAYER}.get_sp_parallel_rank", return_value=sp_rank),
                patch(f"{_LAYER}.get_ulysses_ctx", return_value=(u_ws, u_r)),
                patch(f"{_LAYER}.get_kv_gather_ctx", return_value=(kv_ws, kv_r)),
                patch(
                    f"{_LAYER}._usp_input_all_to_all_qkv",
                    return_value=(
                        q_u_by_rank[sp_rank],
                        k_u_by_rank[sp_rank],
                        v_u_by_rank[sp_rank],
                    ),
                ),
                patch(
                    f"{_LAYER}.kv_gather_parallel_all_gather", side_effect=_fake_kv_ag
                ),
                patch(f"{_LAYER}.ulysses_parallel_all_gather", side_effect=_fake_u_ag),
                patch(f"{_LAYER}._usp_output_all_to_all", side_effect=_fake_out_a2a),
            ):
                attn.forward(
                    q_shards[sp_rank],
                    k_shards[sp_rank],
                    v_shards[sp_rank],
                    attn_mask=mask_shards[sp_rank],
                    attn_mask_meta=meta,
                    num_replicated_prefix=num_replicated_prefix,
                    num_replicated_suffix=num_replicated_suffix,
                    num_replicated_kv_prefix=num_replicated_kv_prefix,
                )

        # Reassemble full global output across all 4 ranks (inverse Ulysses A2A + SP concat).
        pad_h = (
            -q_full.shape[2] % u_ws
            if q_full.shape[2] == k_full.shape[2] == v_full.shape[2]
            else 0
        )
        outer_shard_outs = []
        for kv_r in range(kv_ws):
            merged_heads = torch.cat(
                [pre_out_by_rank[kv_r * u_ws + u_r] for u_r in range(u_ws)], dim=2
            )
            if pad_h:
                merged_heads = merged_heads[:, :, :-pad_h]
            outer_shard_outs.append(merged_heads)
        full_shard_out = torch.cat(outer_shard_outs, dim=1)
        if num_replicated_prefix > 0 or num_replicated_suffix > 0:
            rep_0 = torch.cat([rep_out_by_rank[u_r] for u_r in range(u_ws)], dim=2)
            if pad_h:
                rep_0 = rep_0[:, :, :-pad_h]
            return (
                torch.cat([rep_0, full_shard_out], dim=1)
                if num_replicated_prefix > 0
                else torch.cat([full_shard_out, rep_0], dim=1)
            )
        return full_shard_out

    def test_2d_dense_tail_pad_mask_replicated_gqa_and_head_padding(self):
        torch.manual_seed(13)
        d = 8
        scale = d**-0.5

        # 1. Dense MHA (6H) + GQA Case B (8Q/2KV) + GQA Case C (6Q/3KV) + MHA pad (5H)
        for q_h, kv_h in ((6, 6), (8, 2), (6, 3), (5, 5)):
            with self.subTest(mode="dense", q_h=q_h, kv_h=kv_h):
                q = torch.randn(1, 16, q_h, d)
                k = torch.randn(1, 16, kv_h, d)
                v = torch.randn(1, 16, kv_h, d)
                out = self._run_4rank_2d(q, k, v)
                g = q_h // kv_h
                ref = _reference_attention(
                    q,
                    k.repeat_interleave(g, dim=2),
                    v.repeat_interleave(g, dim=2),
                    scale,
                )
                torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)

        # 2. Tail-pad meta_only_pad (pad_start=11 out of 16)
        q = torch.randn(2, 16, 6, d)
        k = torch.randn(2, 16, 6, d)
        v = torch.randn(2, 16, 6, d)
        out_tp = self._run_4rank_2d(q, k, v, meta_pad_start=11)
        tp_mask = torch.zeros(2, 16, dtype=torch.bool)
        tp_mask[:, :11] = True
        ref_tp = _reference_attention(
            q, k, v, scale, key_mask=tp_mask, query_mask=tp_mask
        )
        torch.testing.assert_close(out_tp, ref_tp, atol=1e-5, rtol=1e-5)

        # 3. Explicit [B, S_local] mask
        mask = torch.tensor(
            [
                [1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0],
                [1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0],
            ],
            dtype=torch.bool,
        )
        out_m = self._run_4rank_2d(q, k, v, attn_mask_full=mask)
        ref_m = _reference_attention(q, k, v, scale, key_mask=mask, query_mask=mask)
        torch.testing.assert_close(out_m, ref_m, atol=1e-5, rtol=1e-5)

        # 4. Replicated prefix, suffix, and KV-only prefix (with GQA 6Q/3KV!)
        q_r = torch.randn(1, 19, 6, d)
        k_r = torch.randn(1, 19, 3, d)
        v_r = torch.randn(1, 19, 3, d)
        ref_r = _reference_attention(
            q_r, k_r.repeat_interleave(2, dim=2), v_r.repeat_interleave(2, dim=2), scale
        )
        for kw in ({"num_replicated_prefix": 3}, {"num_replicated_suffix": 3}):
            with self.subTest(**kw):
                out_r = self._run_4rank_2d(q_r, k_r, v_r, **kw)
                torch.testing.assert_close(out_r, ref_r, atol=1e-5, rtol=1e-5)

        q_kvp = torch.randn(1, 16, 6, d)
        out_kvp = self._run_4rank_2d(q_kvp, k_r, v_r, num_replicated_kv_prefix=3)
        ref_kvp = _reference_attention(
            q_kvp,
            k_r.repeat_interleave(2, dim=2),
            v_r.repeat_interleave(2, dim=2),
            scale,
        )
        torch.testing.assert_close(out_kvp, ref_kvp, atol=1e-5, rtol=1e-5)

    def test_forward_qk_filled_declines_partial_ulysses_and_keeps_sp2_auto(self):
        attn = _make_attention(8)
        attn.enable_packed_qkv_input_a2a = False
        q = torch.randn(1, 4, 4, 8)
        called = False

        def fail_if_called(*_args, **_kwargs):
            nonlocal called
            called = True
            raise AssertionError("fill_all must not run when partial Ulysses declines")

        # Partial Ulysses (2D U=2,K=2 or explicit 1D K=2 with U=1) must decline
        # before entering _pipelined_ulysses.
        for mode, sp_ws, u_ws, kv_ws in (
            ("kv_gather", 4, 2, 2),
            ("ulysses", 4, 2, 2),
            ("kv_gather", 2, 1, 2),
        ):
            attn.sp_attention_mode = mode
            with (
                self.subTest(mode=mode, sp_ws=sp_ws, u_ws=u_ws, kv_ws=kv_ws),
                patch(f"{_LAYER}.get_sequence_parallel_world_size", return_value=sp_ws),
                patch(f"{_LAYER}.get_ring_parallel_world_size", return_value=1),
                patch(f"{_LAYER}.get_ulysses_ctx", return_value=(u_ws, 0)),
                patch(f"{_LAYER}.get_kv_gather_ctx", return_value=(kv_ws, 0)),
                patch(f"{_LAYER}.get_request_skip_softmax_params", return_value=None),
                patch.object(
                    USPAttention,
                    "_pipelined_ulysses",
                    side_effect=AssertionError(
                        "must decline before _pipelined_ulysses"
                    ),
                ),
            ):
                self.assertIsNone(attn.forward_qk_filled(q, q, q, fail_if_called))
        self.assertFalse(called)

        # Default SP=2 auto-alias (U=2 == SP=2) keeps the filled path available.
        attn.sp_attention_mode = "kv_gather"
        sentinel = torch.zeros_like(q)
        with (
            patch(f"{_LAYER}.get_sequence_parallel_world_size", return_value=2),
            patch(f"{_LAYER}.get_ring_parallel_world_size", return_value=1),
            patch(f"{_LAYER}.get_ulysses_ctx", return_value=(2, 0)),
            patch(f"{_LAYER}.get_request_skip_softmax_params", return_value=None),
            patch(
                f"{_LAYER}.get_forward_context",
                return_value=SimpleNamespace(attn_metadata=None),
            ),
            patch.object(
                USPAttention, "_pipelined_ulysses", return_value=sentinel
            ) as pipelined,
        ):
            self.assertIs(attn.forward_qk_filled(q, q, q, fail_if_called), sentinel)
            pipelined.assert_called_once()

    def test_lingbot_causal_ulysses_strategy_rejects_partial_ulysses(self):
        from sglang.multimodal_gen.runtime.models.dits import (
            lingbot_world as lingbot_world_module,
        )

        with (
            patch.object(
                lingbot_world_module, "get_ring_parallel_world_size", return_value=1
            ),
            patch.object(
                lingbot_world_module, "get_ulysses_parallel_world_size", return_value=2
            ),
        ):
            with self.assertRaisesRegex(
                NotImplementedError, r"ulysses_degree \(2\) == sp_degree \(4\)"
            ):
                lingbot_world_module._validate_lingbot_causal_sp("ulysses", sp_size=4)
            # Full-SP Ulysses (including sp=2 auto-alias) remains accepted.
            lingbot_world_module._validate_lingbot_causal_sp("ulysses", sp_size=2)


class TestReplicatedModeCountCompile(CustomTestCase):
    def test_symbolic_shape_compiles(self):
        def add_mode_count(x):
            count = _count_active_replicated_modes(x.shape[0], 0, 0)
            return x + count

        compiled = torch.compile(
            add_mode_count,
            backend="eager",
            fullgraph=True,
            dynamic=True,
        )
        actual = compiled(torch.ones(3))
        torch.testing.assert_close(actual, torch.full((3,), 2.0))


if __name__ == "__main__":
    unittest.main()
