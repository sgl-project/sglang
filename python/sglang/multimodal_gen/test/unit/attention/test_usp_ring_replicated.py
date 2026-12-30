"""Replicated-token paths under ring parallelism: dispatch, merge, KV order."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.multimodal_gen.runtime.layers.attention.layer import USPAttention
from sglang.multimodal_gen.runtime.layers.attention.parallel import usp as usp_module
from sglang.multimodal_gen.runtime.layers.attention.parallel.usp import (
    _merge_attention_partials,
    _ring_attention_varlen,
    ring_attn,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.test.test_utils import fork_ranks

_LAYER = "sglang.multimodal_gen.runtime.layers.attention.layer"


def _sdpa(q, k, v, scale):
    return torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2).float(),
        k.transpose(1, 2).float(),
        v.transpose(1, 2).float(),
        scale=scale,
    ).transpose(1, 2)


class _LseImpl:
    """SDPA with explicit LSE so merge math can be verified for real."""

    def __init__(self, scale):
        self.scale = scale
        self.seen_k = []

    def forward(self, q, k, v, attn_metadata=None, return_softmax_lse=False):
        self.seen_k.append(k)
        out = _sdpa(q, k, v, self.scale)
        if not return_softmax_lse:
            return out.to(q.dtype)
        logits = torch.einsum("bshd,bthd->bhst", q.float(), k.float()) * self.scale
        lse = torch.logsumexp(logits, dim=-1)  # [B, H, S]
        return out, lse


def _ring_pair_via_impl(impl, q, k_shard, v_shard):
    """Stand-in for ring_attn on a 1-chunk ring: one local partial + LSE."""
    return impl.forward(
        q, k_shard, v_shard, attn_metadata=None, return_softmax_lse=True
    )


class RingReplicatedBase(unittest.TestCase):
    B, S_SHARD, REP, H, D = 1, 6, 3, 2, 8

    def setUp(self):
        # start() + addCleanup rather than enterContext, which is 3.11+.
        patcher = patch(
            f"{_LAYER}._usp_input_all_to_all_qkv",
            side_effect=lambda q, k, v: (q, k, v),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _attn(self):
        obj = USPAttention.__new__(USPAttention)
        obj.skip_sequence_parallel = False
        obj.sp_attention_mode = "ulysses"
        obj.sp_attention_mode_is_auto = False
        obj.softmax_scale = self.D**-0.5
        obj.backend = AttentionBackendEnum.FA
        obj.causal = False
        obj.dropout_p = 0.0
        obj.attn_impl = _LseImpl(obj.softmax_scale)
        return obj

    def _patches(self, ring_ws=2):
        return (
            patch(
                f"{_LAYER}.get_forward_context",
                return_value=SimpleNamespace(attn_metadata=None),
            ),
            patch(f"{_LAYER}.get_sequence_parallel_world_size", return_value=ring_ws),
            patch(f"{_LAYER}.get_ulysses_parallel_world_size", return_value=1),
            patch(f"{_LAYER}.get_ring_parallel_world_size", return_value=ring_ws),
            patch(f"{_LAYER}.get_ulysses_parallel_rank", return_value=0),
            patch(f"{_LAYER}._usp_input_all_to_all", side_effect=lambda x, head_dim: x),
            patch(
                f"{_LAYER}._usp_output_all_to_all", side_effect=lambda x, head_dim: x
            ),
            patch(
                f"{_LAYER}.ring_attn",
                side_effect=lambda q, k, v, impl, return_softmax_lse: (
                    _ring_pair_via_impl(impl, q, k, v)
                ),
            ),
        )

    def _rand(self, s):
        return torch.randn(self.B, s, self.H, self.D)


class TestRingReplicatedPrefix(RingReplicatedBase):
    def test_u1_r2_dispatches_and_merges_exactly(self):
        obj = self._attn()
        q = self._rand(self.REP + self.S_SHARD)
        k = self._rand(self.REP + self.S_SHARD)
        v = self._rand(self.REP + self.S_SHARD)

        ps = self._patches()
        with ps[0], ps[1], ps[2], ps[3], ps[4], ps[5], ps[6], ps[7]:
            out = obj.forward(q, k, v, num_replicated_prefix=self.REP)

        # One local ring chunk + rep partial merged == full attention.
        ref = _sdpa(q, k, v, obj.softmax_scale)
        self.assertEqual(out.shape, q.shape)
        torch.testing.assert_close(out.float(), ref, atol=1e-5, rtol=1e-5)

    def test_kv_prefix_u1_r2_matches_full_attention(self):
        obj = self._attn()
        q = self._rand(self.S_SHARD)
        k = self._rand(self.REP + self.S_SHARD)
        v = self._rand(self.REP + self.S_SHARD)

        ps = self._patches()
        with ps[0], ps[1], ps[2], ps[3], ps[4], ps[5], ps[6], ps[7]:
            out = obj.forward(q, k, v, num_replicated_kv_prefix=self.REP)

        ref = _sdpa(q, k, v, obj.softmax_scale)
        torch.testing.assert_close(out.float(), ref, atol=1e-5, rtol=1e-5)


class TestRingReplicatedSuffix(RingReplicatedBase):
    def test_u1_r2_dispatches_and_merges_exactly(self):
        obj = self._attn()
        q = self._rand(self.S_SHARD + self.REP)
        k = self._rand(self.S_SHARD + self.REP)
        v = self._rand(self.S_SHARD + self.REP)

        ps = self._patches()
        with ps[0], ps[1], ps[2], ps[3], ps[4], ps[5], ps[6], ps[7]:
            out = obj.forward(q, k, v, num_replicated_suffix=self.REP)

        ref = _sdpa(q, k, v, obj.softmax_scale)
        torch.testing.assert_close(out.float(), ref, atol=1e-5, rtol=1e-5)

    def test_non_ring_path_keeps_kv_tail_order(self):
        obj = self._attn()
        q = self._rand(self.S_SHARD + self.REP)
        k = self._rand(self.S_SHARD + self.REP)
        v = self._rand(self.S_SHARD + self.REP)

        def _fake_gather(out_list, t, group=None):
            for o in out_list:
                o.copy_(t)

        ps = self._patches(ring_ws=1)
        with (
            ps[0],
            ps[4],
            ps[5],
            ps[6],
            patch(f"{_LAYER}.get_ring_parallel_world_size", return_value=1),
            patch(f"{_LAYER}.get_sequence_parallel_world_size", return_value=2),
            patch(f"{_LAYER}.get_ulysses_parallel_world_size", return_value=2),
            patch(
                f"{_LAYER}.get_sp_group",
                return_value=SimpleNamespace(ulysses_group=None),
            ),
            patch("torch.distributed.all_gather", side_effect=_fake_gather),
        ):
            # Identity-mocked collectives don't reproduce head-shard shapes,
            # so the final concat may fail — the kernel K order is recorded
            # before that and is all this test asserts.
            try:
                obj.forward(q, k, v, num_replicated_suffix=self.REP)
            except RuntimeError:
                pass

        # Bitwise contract: suffix KV stays at the tail in the kernel call.
        kernel_k = obj.attn_impl.seen_k[-1]
        torch.testing.assert_close(kernel_k[:, -self.REP :], k[:, -self.REP :])


class TestMergePartials(unittest.TestCase):
    def test_two_disjoint_halves_merge_to_full_attention(self):
        torch.manual_seed(7)
        B, S, T, H, D = 1, 5, 8, 2, 16
        scale = D**-0.5
        q = torch.randn(B, S, H, D)
        k = torch.randn(B, T, H, D)
        v = torch.randn(B, T, H, D)

        def part(ks, vs):
            logits = torch.einsum("bshd,bthd->bhst", q, ks) * scale
            lse = torch.logsumexp(logits, dim=-1)
            out = torch.softmax(logits, dim=-1)
            return torch.einsum("bhst,bthd->bshd", out, vs), lse

        out_a, lse_a = part(k[:, :3], v[:, :3])
        out_b, lse_b = part(k[:, 3:], v[:, 3:])
        merged = _merge_attention_partials(out_a, lse_a, out_b, lse_b)

        ref, _ = part(k, v)
        torch.testing.assert_close(merged, ref, atol=1e-6, rtol=1e-6)


def _sdpa_with_lse(q, k, v, scale):
    if q.shape[-2] != k.shape[-2]:
        repeat = q.shape[-2] // k.shape[-2]
        k = k.repeat_interleave(repeat, dim=-2)
        v = v.repeat_interleave(repeat, dim=-2)
    is_3d = q.ndim == 3
    if is_3d:
        q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
    logits = torch.einsum("bshd,bthd->bhst", q.float(), k.float()) * scale
    lse = torch.logsumexp(logits, dim=-1)  # [B, H, S]
    out = torch.einsum("bhst,bthd->bshd", torch.softmax(logits, dim=-1), v.float())
    if is_3d:
        return out.squeeze(0), lse.squeeze(0)
    return out, lse


class _RealLseAttnImpl:
    """Minimal real attention impl supporting dense forward and varlen ring chunks."""

    def __init__(self, scale: float):
        self.scale = scale
        self.causal = False

    def forward(self, q, k, v, attn_metadata=None, return_softmax_lse=False):
        out, lse = _sdpa_with_lse(q, k, v, self.scale)
        out = out.to(q.dtype)
        return (out, lse) if return_softmax_lse else out

    def forward_ring_kv_chunk(self, q, k, v):
        out, lse = _sdpa_with_lse(q, k, v, self.scale)
        return out.to(q.dtype), lse


def _ring_p2p_worker(rank: int, world_size: int, init_file: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        pg = dist.new_group(list(range(world_size)))
        sp_group = SimpleNamespace(ring_group=pg)
        scale = 8**-0.5
        impl = _RealLseAttnImpl(scale)

        torch.manual_seed(101)
        # B=2, S_q != S_kv, GQA (4 Q heads / 2 KV heads)
        q_full = torch.randn(2, 10, 4, 8)
        k_full = torch.randn(2, 12, 2, 8)
        v_full = torch.randn(2, 12, 2, 8)
        q_local = q_full.chunk(world_size, dim=1)[rank].contiguous()
        k_local = k_full.chunk(world_size, dim=1)[rank].contiguous()
        v_local = v_full.chunk(world_size, dim=1)[rank].contiguous()

        def _forbid_all_gather(*_args, **_kwargs):
            raise AssertionError("ring_attn must use P2P rotation, not all_gather")

        with (
            patch.object(usp_module, "get_sp_group", return_value=sp_group),
            patch.object(dist, "all_gather", side_effect=_forbid_all_gather),
            patch.object(
                dist, "all_gather_into_tensor", side_effect=_forbid_all_gather
            ),
            patch.object(
                dist._functional_collectives,
                "all_gather_tensor",
                side_effect=_forbid_all_gather,
            ),
        ):
            out, lse = ring_attn(
                q_local, k_local, v_local, impl, return_softmax_lse=True
            )
            out_only = ring_attn(
                q_local, k_local, v_local, impl, return_softmax_lse=False
            )

        ref_out, ref_lse = _sdpa_with_lse(q_local, k_full, v_full, scale)
        assert lse.shape == (2, 4, 5) and lse.dtype == torch.float32
        torch.testing.assert_close(out, ref_out, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out_only, ref_out, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(lse, ref_lse, atol=1e-5, rtol=1e-5)

        # Mixed-rank fused-ring disagreement: rank 0 supports fused all-gather,
        # rank 1 does not. Both must agree on P2P once, skip all-gather, and
        # reuse the cached vote without another all_reduce.
        scale_128 = 128**-0.5
        impl_128 = _RealLseAttnImpl(scale_128)
        torch.manual_seed(202)
        q_mix = torch.randn(1, 8, 40, 128, dtype=torch.bfloat16)
        k_mix = torch.randn(1, 8, 40, 128, dtype=torch.bfloat16)
        v_mix = torch.randn(1, 8, 40, 128, dtype=torch.bfloat16)
        ql_mix = q_mix.chunk(world_size, dim=1)[rank].contiguous()
        kl_mix = k_mix.chunk(world_size, dim=1)[rank].contiguous()
        vl_mix = v_mix.chunk(world_size, dim=1)[rank].contiguous()
        ref_mix, ref_mix_lse = _sdpa_with_lse(ql_mix, k_mix, v_mix, scale_128)

        orig_all_reduce = dist.all_reduce
        votes = 0

        def _count_all_reduce(*args, **kwargs):
            nonlocal votes
            votes += 1
            return orig_all_reduce(*args, **kwargs)

        def _forbid_all_reduce(*_args, **_kwargs):
            raise AssertionError("fused-ring agreement must be cached after first vote")

        with (
            torch.no_grad(),
            patch.object(usp_module, "get_sp_group", return_value=sp_group),
            patch.object(usp_module, "_FUSED_RING_MIN_SEQ_LEN", 4),
            patch.object(
                usp_module,
                "_local_fused_ring_supported",
                return_value=(rank == 0),
            ),
            patch.object(
                dist, "all_gather_into_tensor", side_effect=_forbid_all_gather
            ),
        ):
            with patch.object(dist, "all_reduce", side_effect=_count_all_reduce):
                out_mix, lse_mix = ring_attn(
                    ql_mix, kl_mix, vl_mix, impl_128, return_softmax_lse=True
                )
            with patch.object(dist, "all_reduce", side_effect=_forbid_all_reduce):
                out_mix_cached = ring_attn(
                    ql_mix, kl_mix, vl_mix, impl_128, return_softmax_lse=False
                )

        assert votes == 1, f"expected one agreement vote, got {votes}"
        assert torch.equal(out_mix, out_mix_cached)
        torch.testing.assert_close(out_mix.float(), ref_mix, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(lse_mix, ref_mix_lse, atol=2e-2, rtol=2e-2)

        # Varlen tail-pad: test both partial second chunk and fully-padded second chunk.
        chunk_len = 6
        for real_seq_len in (chunk_len + 2, chunk_len - 1):
            q_pad = torch.randn(world_size * chunk_len, 4, 8)
            k_pad = torch.randn(world_size * chunk_len, 2, 8)
            v_pad = torch.randn(world_size * chunk_len, 2, 8)
            # Fill pad KV with NaNs so attending past real_seq_len immediately fails.
            k_pad[real_seq_len:] = float("nan")
            v_pad[real_seq_len:] = float("nan")
            ql = q_pad[rank * chunk_len : (rank + 1) * chunk_len].contiguous()
            kl = k_pad[rank * chunk_len : (rank + 1) * chunk_len].contiguous()
            vl = v_pad[rank * chunk_len : (rank + 1) * chunk_len].contiguous()
            with patch.object(usp_module, "get_sp_group", return_value=sp_group):
                out_v = _ring_attention_varlen(
                    ql,
                    kl,
                    vl,
                    attn_impl=impl,
                    real_seq_len=real_seq_len,
                    ring_ws=world_size,
                )
            ref_v, _ = _sdpa_with_lse(
                ql, k_pad[:real_seq_len], v_pad[:real_seq_len], scale
            )
            torch.testing.assert_close(out_v, ref_v, atol=1e-5, rtol=1e-5)
    finally:
        dist.destroy_process_group()


class TestRingP2PAttention(unittest.TestCase):
    def test_ring_attn_uses_p2p_and_matches_full_gqa_with_lse_and_varlen(self):
        """Non-causal ring_attn must P2P-rotate KV natively and match full GQA output+LSE."""
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            init_file = tf.name
        try:
            fork_ranks(_ring_p2p_worker, args=(2, init_file), nprocs=2)
        finally:
            if os.path.exists(init_file):
                os.unlink(init_file)


if __name__ == "__main__":
    unittest.main()
