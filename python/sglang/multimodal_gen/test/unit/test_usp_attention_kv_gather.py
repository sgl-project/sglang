import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.attention.layer import (
    _AUTO_PACK_KV_B1_MAX_BYTES,
    UlyssesAttention,
    UlyssesAttention_VSA,
    USPAttention,
    _count_active_replicated_modes,
    _kv_gather_unsupported_reason,
    _resolve_sp_attention_mode,
    _should_pack_kv_gather,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.test.test_utils import CustomTestCase

_LAYER = "sglang.multimodal_gen.runtime.layers.attention.layer"


class _SdpaAttention:
    def __init__(self, scale: float):
        self.scale = scale

    def forward(self, q, k, v, _ctx):
        return F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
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
    def _resolve(self, *, degree=2, auto=True, causal=False, sparse=False):
        stub = SimpleNamespace(kv_gather_degree=degree, sp_split_auto=auto)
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


class TestPackedKVGather(CustomTestCase):
    def test_auto_pack_policy_guards_b1_zero_copy_and_ag_limit(self):
        cap, limit = _AUTO_PACK_KV_B1_MAX_BYTES, 64 << 20
        at_cap = torch.empty(1, cap // 1024, 8, 64, dtype=torch.bfloat16, device="meta")
        over_cap = torch.empty(1, 1024, 16, 64, dtype=torch.bfloat16, device="meta")
        large_b2 = torch.empty(2, 1024, 16, 64, dtype=torch.bfloat16, device="meta")
        bad_v = torch.empty(1, cap // 1024, 8, 32, dtype=torch.bfloat16, device="meta")
        cases = (
            ("disabled", at_cap, at_cap, None, False),
            ("b1_at_cap", at_cap, at_cap, limit, True),
            ("b1_over_zero_copy_cap", over_cap, over_cap, limit, False),
            ("b2_large", large_b2, large_b2, limit, True),
            ("pair_exceeds_ag_limit", at_cap, at_cap, cap, False),
            ("shape_mismatch", at_cap, bad_v, limit, False),
        )
        for label, k, v, ag_ws_bytes, want in cases:
            comm = (
                None
                if ag_ws_bytes is None
                else SimpleNamespace(ag_workspace_bytes=ag_ws_bytes)
            )
            with (
                self.subTest(case=label),
                patch.multiple(
                    _LAYER,
                    model_parallel_is_initialized=lambda: True,
                    get_sp_group=lambda c=comm: SimpleNamespace(pcie_ipc_comm=c),
                ),
            ):
                self.assertIs(_should_pack_kv_gather(k, v), want)

    def test_packed_kv_gather_matches_unpacked_across_entry_points(self):
        torch.manual_seed(0)
        head_dim = 8
        q, k, v = torch.randn(2, 6, 4, 3 * head_dim, dtype=torch.bfloat16).chunk(
            3, dim=-1
        )
        kp, vp = (
            torch.randn(2, 2, 4, head_dim, dtype=torch.bfloat16) for _ in range(2)
        )
        self.assertFalse(k.is_contiguous())

        sdpa = _SdpaAttention(head_dim**-0.5)

        def _checked_forward(q_, k_, v_, ctx):
            self.assertTrue(k_.is_contiguous() and v_.is_contiguous())
            return sdpa.forward(q_, k_, v_, ctx)

        usp = _make_attention(head_dim)
        usp.attn_impl = SimpleNamespace(forward=_checked_forward)
        ulysses = UlyssesAttention.__new__(UlyssesAttention)
        ulysses.attn_impl = usp.attn_impl
        sp_off = SimpleNamespace(pcie_ipc_comm=None)
        sp_on = SimpleNamespace(
            pcie_ipc_comm=SimpleNamespace(ag_workspace_bytes=4 << 20)
        )

        def _run_with(sp_group, fn):
            def _ag(t, dim=0):
                if sp_group is sp_on:
                    self.assertTrue(t.is_contiguous())
                return torch.cat([t, t + 0.25], dim=dim).contiguous()

            ag = MagicMock(side_effect=_ag)
            with patch.multiple(
                _LAYER,
                get_forward_context=lambda: SimpleNamespace(attn_metadata=None),
                get_sequence_parallel_world_size=lambda: 2,
                model_parallel_is_initialized=lambda: True,
                get_sp_group=lambda: sp_group,
                sequence_model_parallel_all_gather=ag,
            ):
                return fn(), ag.call_count

        # Same attention instance adapts when active SP group swaps (e.g. _CFG_SP).
        cases = (
            (
                "usp_prefix",
                lambda: usp._forward_with_kv_gather(q, k, v, None, None, None, 2, 0, 0),
            ),
            (
                "usp_suffix",
                lambda: usp._forward_with_kv_gather(q, k, v, None, None, None, 0, 2, 0),
            ),
            (
                "usp_split_prefix",
                lambda: usp.forward_with_replicated_kv_prefix(q, kp, vp, k, v),
            ),
            (
                "ulysses",
                lambda: ulysses._forward_with_kv_gather(
                    q, k, v, None, None, None, None, None
                )[0],
            ),
        )
        for label, fn in cases:
            with self.subTest(path=label):
                out_ref, calls_ref = _run_with(sp_off, fn)
                out_packed, calls_packed = _run_with(sp_on, fn)
                self.assertEqual((calls_ref, calls_packed), (2, 1))
                self.assertTrue(torch.equal(out_packed, out_ref))


if __name__ == "__main__":
    unittest.main()
