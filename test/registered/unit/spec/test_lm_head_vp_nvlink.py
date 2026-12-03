# SPDX-License-Identifier: Apache-2.0
"""Unit tests for NVLink subgroup vocab-parallel LM head and sharded verify."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.nvlink_vocab_gather import (
    NVLinkHiddenAllGather,
    init_lm_head_vp_gather,
    pack_and_gather_draft_meta,
    pack_and_gather_verify_meta,
    reset_lm_head_vp_gather,
    vp_all_to_all_logits,
    vp_hidden_all_gather,
)
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _inject_lamport_neg_zero(t: torch.Tensor) -> torch.Tensor:
    """Simulate NVLink push Lamport clearing: +0.0 bits (0) -> -0.0 (0x80000000)."""
    bits = t.contiguous().view(torch.int32).clone()
    bits = torch.where(bits == 0, torch.full_like(bits, -0x80000000), bits)
    return bits.view(t.dtype)


class _FakeAllToAllGroup:
    """In-memory multi-rank group implementing all_to_all_single for one rank."""

    def __init__(self, peer_sends: list[torch.Tensor], rank_in_group: int) -> None:
        self._peer_sends = peer_sends
        self.world_size = len(peer_sends)
        self.rank_in_group = rank_in_group

    def all_to_all_single(self, output: torch.Tensor, input: torch.Tensor) -> None:
        assert torch.equal(input, self._peer_sends[self.rank_in_group].view(-1))
        chunk = input.numel() // self.world_size
        parts = [
            peer.view(-1)[self.rank_in_group * chunk : (self.rank_in_group + 1) * chunk]
            for peer in self._peer_sends
        ]
        output.copy_(torch.cat(parts, dim=0))


class _FakeAllGatherGroup:
    """Fake group tracking fallback group.all_gather calls."""

    def __init__(self, world_size: int, rank_in_group: int = 0) -> None:
        self.world_size = world_size
        self.rank_in_group = rank_in_group
        self.all_gather_calls = 0

    def all_gather(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        self.all_gather_calls += 1
        assert dim == 0
        return torch.cat([x + rank for rank in range(self.world_size)], dim=0)


def test_pack_and_gather_draft_meta_strips_lamport_sentinel() -> None:
    vp_size, bs = 4, 3
    per_rank_anchors = [
        torch.tensor([0, 42, 128000], dtype=torch.int64),
        torch.tensor([7, 0, 99], dtype=torch.int64),
        torch.tensor([0, 0, 0], dtype=torch.int64),
        torch.tensor([15, 256, 0], dtype=torch.int64),
    ]
    per_rank_temps = [
        torch.tensor([0.0, 0.7, 1.0], dtype=torch.float32),
        torch.tensor([0.5, 0.0, 1.25], dtype=torch.float32),
        torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32),
        torch.tensor([0.9, 0.25, 0.0], dtype=torch.float32),
    ]

    packed_per_rank: list[torch.Tensor] = []

    def capture_pack(local: torch.Tensor) -> torch.Tensor:
        assert local.shape == (bs, 4)
        assert local.dtype == torch.float32
        assert local.shape[1] * local.element_size() % 16 == 0
        packed_per_rank.append(local.clone())
        return _inject_lamport_neg_zero(local)

    for r in range(vp_size):
        pack_and_gather_draft_meta(
            capture_pack, per_rank_anchors[r], per_rank_temps[r], bs
        )

    stacked = _inject_lamport_neg_zero(torch.cat(packed_per_rank, dim=0))

    def gather_all(local: torch.Tensor) -> torch.Tensor:
        assert local.shape == (bs, 4)
        assert local.is_contiguous()
        return stacked

    vp_anchors, vp_temps = pack_and_gather_draft_meta(
        gather_all, per_rank_anchors[0], per_rank_temps[0], bs
    )
    expected_anchors = torch.cat(per_rank_anchors, dim=0)
    expected_temps = torch.cat(per_rank_temps, dim=0)
    assert vp_anchors.dtype == torch.int64
    assert vp_temps.dtype == torch.float32
    assert torch.equal(vp_anchors, expected_anchors)
    assert torch.equal(vp_temps, expected_temps)
    # Positive zero must not retain the Lamport sign bit.
    zero_temp_bits = vp_temps[vp_temps == 0.0].view(torch.int32)
    assert bool((zero_temp_bits == 0).all())


def test_pack_and_gather_verify_meta_active_idle_and_slot_limit() -> None:
    bsg, slots = 3, 6
    cands_r0 = torch.tensor(
        [[0, 1, 2, 3, 4, 5], [10, 0, 30, 0, 50, 60]], dtype=torch.int64
    )
    temps_r0 = torch.tensor([0.8, 0.0], dtype=torch.float32)
    cands_r1 = torch.tensor([[9, 8, 7, 6, 5, 0]], dtype=torch.int64)
    temps_r1 = torch.tensor([1.1], dtype=torch.float32)

    packed: list[torch.Tensor] = []

    def capture(local: torch.Tensor) -> torch.Tensor:
        assert local.shape == (bsg, 8)
        assert local.dtype == torch.float32
        assert local.shape[1] * local.element_size() % 16 == 0
        packed.append(local.clone())
        return _inject_lamport_neg_zero(local)

    pack_and_gather_verify_meta(
        capture,
        bsg=bsg,
        slots=slots,
        device=torch.device("cpu"),
        candidates=cands_r0,
        temperatures=temps_r0,
    )
    pack_and_gather_verify_meta(
        capture,
        bsg=bsg,
        slots=slots,
        device=torch.device("cpu"),
        candidates=cands_r1,
        temperatures=temps_r1,
    )
    # Idle rank passes candidates=None, temperatures=None.
    pack_and_gather_verify_meta(
        capture,
        bsg=bsg,
        slots=slots,
        device=torch.device("cpu"),
    )
    stacked = _inject_lamport_neg_zero(torch.cat(packed, dim=0))

    vp_cands, vp_temps = pack_and_gather_verify_meta(
        lambda local: stacked,
        bsg=bsg,
        slots=slots,
        device=torch.device("cpu"),
        candidates=cands_r0,
        temperatures=temps_r0,
    )
    assert vp_cands.shape == (3 * bsg, slots)
    assert vp_temps.shape == (3 * bsg,)
    assert vp_cands.is_contiguous() and vp_temps.is_contiguous()
    assert torch.equal(vp_cands[:2], cands_r0)
    assert torch.equal(vp_cands[2], torch.zeros(slots, dtype=torch.int64))
    assert torch.equal(vp_cands[bsg : bsg + 1], cands_r1)
    assert torch.equal(
        vp_cands[2 * bsg :], torch.zeros((bsg, slots), dtype=torch.int64)
    )
    assert torch.equal(vp_temps[:2], temps_r0)
    assert float(vp_temps[2]) == 0.0
    assert torch.equal(vp_temps[bsg : bsg + 1], temps_r1)
    assert bool((vp_temps[2 * bsg :] == 0.0).all())
    assert bool((vp_temps[vp_temps == 0.0].view(torch.int32) == 0).all())

    with pytest.raises(AssertionError):
        pack_and_gather_verify_meta(
            capture,
            bsg=bsg,
            slots=7,
            device=torch.device("cpu"),
        )


def test_vp_all_to_all_logits_matches_full_matmul() -> None:
    torch.manual_seed(0)
    vp_size = 4
    hidden_size = 16
    vocab_size = 50
    local_vocab = 16  # padded total 64 > vocab_size 50
    local_counts = [3, 1, 0, 2]
    max_num_tokens = max(local_counts)

    weight = torch.randn(vp_size * local_vocab, hidden_size, dtype=torch.float32)
    hiddens = [
        torch.randn(count, hidden_size, dtype=torch.float32) for count in local_counts
    ]
    padded_hiddens = []
    for h, count in zip(hiddens, local_counts):
        pad = torch.zeros(max_num_tokens, hidden_size, dtype=torch.float32)
        if count > 0:
            pad[:count].copy_(h)
        padded_hiddens.append(pad)
    gathered_hidden = torch.cat(padded_hiddens, dim=0)

    # Each rank p computes logits for its vocab shard across all peers' tokens.
    per_rank_local_logits = [
        gathered_hidden @ weight[p * local_vocab : (p + 1) * local_vocab].t()
        for p in range(vp_size)
    ]

    for r in range(vp_size):
        group = _FakeAllToAllGroup(per_rank_local_logits, rank_in_group=r)
        got = vp_all_to_all_logits(
            group,
            per_rank_local_logits[r],
            local_num_tokens=local_counts[r],
            max_num_tokens=max_num_tokens,
            vocab_size=vocab_size,
        )
        expected = hiddens[r] @ weight[:vocab_size].t()
        assert got.shape == (local_counts[r], vocab_size)
        assert torch.allclose(got, expected, atol=1e-5, rtol=1e-5)

    # Empty batch (max_num_tokens == 0) returns empty tensor without collectives.
    empty_group = _FakeAllToAllGroup([torch.empty(0)] * vp_size, rank_in_group=0)
    empty_out = vp_all_to_all_logits(
        empty_group,
        torch.empty((0, local_vocab), dtype=torch.bfloat16),
        local_num_tokens=0,
        max_num_tokens=0,
        vocab_size=vocab_size,
    )
    assert empty_out.shape == (0, vocab_size)
    assert empty_out.dtype == torch.bfloat16


def test_nvlink_hidden_all_gather_dispatch_and_fallbacks(monkeypatch) -> None:
    from sglang.kernels.ops.communication import nvlink_comm
    from sglang.srt.distributed.device_communicators.configs import (
        custom_all_reduce_v2,
    )

    push_calls: list[tuple[object, tuple[int, ...], tuple[int, ...]]] = []

    def fake_all_gather_push(comm, inp: torch.Tensor, out: torch.Tensor) -> None:
        push_calls.append((comm, tuple(inp.shape), tuple(out.shape)))
        ws = out.shape[0] // inp.shape[0]
        for r in range(ws):
            out[r * inp.shape[0] : (r + 1) * inp.shape[0]].copy_(inp + r)

    monkeypatch.setattr(nvlink_comm, "all_gather_push", fake_all_gather_push)
    monkeypatch.setattr(
        custom_all_reduce_v2,
        "get_all_reduce_config",
        lambda ws: SimpleNamespace(num_push_blocks=8, num_pull_blocks=8),
    )

    sentinel_comm = object()
    fake_lease = SimpleNamespace(
        request=SimpleNamespace(push_slot_bytes=256),
        has_multicast=True,
        get_communicator=lambda *, push_blocks, pull_blocks: sentinel_comm,
    )

    # 1. Fits within push_slot_bytes and 16B-aligned -> NVLink push path.
    group = _FakeAllGatherGroup(world_size=4)
    gatherer = NVLinkHiddenAllGather(group, lease=fake_lease)
    assert gatherer.has_nvlink_push
    x_ok = torch.arange(32, dtype=torch.bfloat16).view(4, 8)  # 64B <= 256B, 16B/row
    out = gatherer(x_ok)
    assert len(push_calls) == 1
    assert push_calls[0] == (sentinel_comm, (4, 8), (16, 8))
    assert group.all_gather_calls == 0
    assert torch.equal(out, torch.cat([x_ok + r for r in range(4)], dim=0))

    # 2. Exceeds push_slot_bytes -> fallback to group.all_gather.
    x_big = torch.zeros((32, 8), dtype=torch.bfloat16)  # 512B > 256B
    out_big = gatherer(x_big)
    assert len(push_calls) == 1
    assert group.all_gather_calls == 1
    assert out_big.shape == (128, 8)

    # 3. Row bytes not 16B-aligned -> fallback to group.all_gather.
    x_unaligned = torch.zeros((2, 6), dtype=torch.bfloat16)  # 12B/row
    out_unaligned = gatherer(x_unaligned)
    assert len(push_calls) == 1
    assert group.all_gather_calls == 2
    assert out_unaligned.shape == (8, 6)

    # 4. Unavailable lease -> fallback to group.all_gather.
    no_lease_group = _FakeAllGatherGroup(world_size=2)
    no_lease_gatherer = NVLinkHiddenAllGather(no_lease_group, lease=None)
    assert not no_lease_gatherer.has_nvlink_push
    out_fb = no_lease_gatherer(x_ok)
    assert no_lease_group.all_gather_calls == 1
    assert out_fb.shape == (8, 8)

    # 5. Registry init / dispatch / reset.
    reg_group = _FakeAllGatherGroup(world_size=4)
    monkeypatch.setattr(
        "sglang.srt.layers.nvlink_vocab_gather._request_hidden_push_lease",
        lambda g, nbytes: fake_lease,
    )
    try:
        init_lm_head_vp_gather(reg_group)
        out_reg = vp_hidden_all_gather(reg_group, x_ok)
        assert len(push_calls) == 2
        assert reg_group.all_gather_calls == 0
        assert out_reg.shape == (16, 8)
    finally:
        reset_lm_head_vp_gather()

    out_after_reset = vp_hidden_all_gather(reg_group, x_ok)
    assert reg_group.all_gather_calls == 1
    assert out_after_reset.shape == (16, 8)


def test_parallel_lm_head_custom_tp_group() -> None:
    torch.manual_seed(1)
    vp_size = 4
    vocab_size = 256
    hidden_size = 32
    full_weight = torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16)

    shards = []
    for rank in range(vp_size):
        fake_vp_group = SimpleNamespace(rank_in_group=rank, world_size=vp_size)
        head = ParallelLMHead(
            vocab_size,
            hidden_size,
            params_dtype=torch.bfloat16,
            padding_size=64,
            tp_group=fake_vp_group,
        )
        assert head.tp_group is fake_vp_group
        assert head.tp_size == vp_size
        assert head.num_embeddings_per_partition == vocab_size // vp_size
        assert head.shard_indices.org_vocab_start_index == rank * (
            vocab_size // vp_size
        )
        assert head.shard_indices.org_vocab_end_index == (rank + 1) * (
            vocab_size // vp_size
        )
        head.weight_loader(head.weight, full_weight)
        shards.append(head.weight.detach().clone())

    assert torch.equal(torch.cat(shards, dim=0), full_weight)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_accept_sampling_sharded_target_sharded_parity() -> None:
    import triton

    from sglang.kernels.ops.speculative.dspark.markov_sample import (
        _markov_sample_finish_kernel,
    )
    from sglang.kernels.ops.speculative.dspark.sharded_accept_hip import (
        _BLOCK,
        _accept_kernel,
        _stats_kernel,
        accept_sampling_sharded,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(42)
    world = 4
    shard_width = 128
    vocab = world * shard_width
    bs, gamma = 4, 4
    slots = gamma + 1

    # Row 0, 1: active sampled rows; row 2, 3: zero-temp idle rows.
    candidates = torch.randint(0, vocab, (bs, slots), dtype=torch.int64, device=device)
    candidates[2:].zero_()
    target_full = torch.randn(
        (bs * slots, vocab), dtype=torch.bfloat16, device=device, generator=gen
    )
    target_full[2 * slots :].zero_()
    draft_full = torch.randn(
        (bs, gamma, vocab), dtype=torch.float32, device=device, generator=gen
    )
    draft_full[2:].zero_()
    temperatures = torch.tensor(
        [0.7, 1.3, 0.0, 0.0], dtype=torch.float32, device=device
    )
    key = 0x123456789ABCDEF
    offset = torch.tensor([3], dtype=torch.int64, device=device)

    # 1. Direct accept_sampling_sharded call with non-zero vocab_start verifying
    #    32B stats alignment, Lamport sentinel, TARGET_COL_OFFSET, idle rows, and
    #    simulated_num_correct_drafts.
    vocab_start = shard_width
    target_slice = target_full[:, vocab_start : vocab_start + shard_width].contiguous()
    draft_slice = draft_full[:, :, vocab_start : vocab_start + shard_width].contiguous()
    seen_stats_shapes: list[tuple[int, ...]] = []

    def single_gather(local: torch.Tensor) -> torch.Tensor:
        seen_stats_shapes.append(tuple(local.shape))
        if local.shape[0] == bs * slots:
            assert local.shape[1] == 8
            assert local.shape[1] * local.element_size() % 16 == 0
        return _inject_lamport_neg_zero(local)

    for sim_len in (None, torch.tensor([2], dtype=torch.int64, device=device)):
        ref = accept_sampling_sharded(
            candidates=candidates,
            target_logits=target_full,
            draft_logits=draft_slice,
            temperatures=temperatures,
            vocab_start=vocab_start,
            width=shard_width,
            gather_stacked=single_gather,
            key=key,
            offset=offset,
            target_sharded=False,
            simulated_num_correct_drafts=sim_len,
        )
        got = accept_sampling_sharded(
            candidates=candidates,
            target_logits=target_slice,
            draft_logits=draft_slice,
            temperatures=temperatures,
            vocab_start=vocab_start,
            width=shard_width,
            gather_stacked=single_gather,
            key=key,
            offset=offset,
            target_sharded=True,
            simulated_num_correct_drafts=sim_len,
        )
        for ref_t, got_t in zip(ref, got):
            assert torch.equal(ref_t, got_t)
        if sim_len is not None:
            assert bool((got[0] == 2).all())

    assert (bs * slots, 8) in seen_stats_shapes

    # 2. Multi-shard (world=4) parity: target_sharded=True vs target_sharded=False.
    def run_multi_shard(
        *, target_sharded: bool, sim_len: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        parts = triton.cdiv(shard_width, _BLOCK)
        rank_stats = []
        for r in range(world):
            start = r * shard_width
            t_in = (
                target_full[:, start : start + shard_width].contiguous()
                if target_sharded
                else target_full
            )
            d_in = draft_full[:, :, start : start + shard_width].contiguous()
            st = torch.empty((bs * slots, 8), dtype=torch.float32, device=device)
            _stats_kernel[(bs * slots,)](
                t_in,
                d_in,
                candidates,
                temperatures,
                st,
                t_in.stride(0),
                0 if target_sharded else start,
                start,
                shard_width,
                shard_width,
                slots,
                gamma,
                _BLOCK,
                num_warps=8,
            )
            rank_stats.append(st)
        all_stats = _inject_lamport_neg_zero(torch.cat(rank_stats, dim=0))

        rank_partials = []
        lens_out = None
        for r in range(world):
            start = r * shard_width
            t_in = (
                target_full[:, start : start + shard_width].contiguous()
                if target_sharded
                else target_full
            )
            d_in = draft_full[:, :, start : start + shard_width].contiguous()
            lens = torch.empty((3, bs), dtype=torch.int32, device=device)
            partial = torch.empty((bs, parts * 2), dtype=torch.float32, device=device)
            _accept_kernel[(bs, parts)](
                all_stats,
                t_in,
                d_in,
                candidates,
                temperatures,
                lens,
                key,
                offset,
                lens,
                partial,
                bs,
                t_in.stride(0),
                0 if target_sharded else start,
                start,
                shard_width,
                shard_width,
                parts,
                offset if sim_len is None else sim_len,
                slots,
                triton.next_power_of_2(slots),
                gamma,
                world,
                triton.next_power_of_2(world),
                False,
                sim_len is not None,
                _BLOCK,
                num_warps=8,
            )
            rank_partials.append(partial)
            lens_out = lens
        gathered = _inject_lamport_neg_zero(torch.cat(rank_partials, dim=0))
        drawn = torch.empty((bs,), dtype=torch.int64, device=device)
        _markov_sample_finish_kernel[(bs,)](
            gathered,
            drawn,
            bs,
            parts,
            world,
            triton.next_power_of_2(parts * world),
            num_warps=4,
        )
        correct_len, cap_trim_lens, fixed = lens_out
        return correct_len, torch.where(fixed >= 0, fixed.long(), drawn), cap_trim_lens

    for sim_len in (None, torch.tensor([2], dtype=torch.int64, device=device)):
        ref = run_multi_shard(target_sharded=False, sim_len=sim_len)
        got = run_multi_shard(target_sharded=True, sim_len=sim_len)
        for ref_t, got_t in zip(ref, got):
            assert torch.equal(ref_t, got_t)
        if sim_len is not None:
            assert bool((got[0] == 2).all())
