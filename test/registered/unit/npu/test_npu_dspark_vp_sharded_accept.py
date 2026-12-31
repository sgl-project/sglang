import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=60, suite="extra-a-test-npu")

pytestmark = pytest.mark.skipif(not is_npu(), reason="NPU only")


class _FakeNpuVpGroup:
    def __init__(
        self, rank: int, world_size: int, device: torch.device, slots_buf, barrier
    ):
        self.rank_in_group = rank
        self.world_size = world_size
        self.device = device
        self._slots_buf = slots_buf
        self._barrier = barrier

    def all_gather(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        self._slots_buf[self.rank_in_group] = tensor.clone()
        self._barrier.wait()
        out = torch.cat(self._slots_buf, dim=dim)
        self._barrier.wait()
        return out


def test_npu_make_vocab_gather_uses_hccl_group_all_gather():
    from sglang.srt.distributed.device_communicators.vocab_gather import (
        NcclVocabGather,
        make_vocab_gather,
    )

    device = torch.device("npu:0")
    group = SimpleNamespace(world_size=2, device=device)
    gather = make_vocab_gather(group, local_width=1024, dtype=torch.bfloat16)
    assert isinstance(gather, NcclVocabGather)


def test_npu_markov_sample_sharded_kept_logits():
    from sglang.kernels.ops.speculative.dspark.markov_sample import MarkovSampleStep

    device = torch.device("npu:0")
    rows, shard_w, world = 4, 1024, 2
    full_base = torch.randn(
        (rows, shard_w * world), dtype=torch.bfloat16, device=device
    )
    full_bias = torch.randn(
        (rows, shard_w * world), dtype=torch.bfloat16, device=device
    )
    temps = torch.tensor([0.0, 0.8, 1.0, 0.0], dtype=torch.float32, device=device)
    offset = torch.tensor([7], dtype=torch.int64, device=device)

    ref_logits = torch.empty_like(full_base)
    ref_tokens = MarkovSampleStep.execute(
        base_logits=full_base,
        bias=full_bias,
        temperatures=temps,
        key=99,
        offset=offset,
        step=1,
        step_dtype=torch.bfloat16,
        logits_out=ref_logits,
    )

    barrier = threading.Barrier(world)
    slots_buf = [None] * world
    out_tokens = [None] * world
    out_logits = [None] * world
    errors = []

    def _worker(rank: int):
        try:
            torch.npu.set_device(device)
            start = rank * shard_w
            end = start + shard_w
            group = _FakeNpuVpGroup(rank, world, device, slots_buf, barrier)
            local_out = torch.empty(
                (rows, shard_w), dtype=torch.bfloat16, device=device
            )
            toks = MarkovSampleStep.execute(
                base_logits=full_base[:, start:end].contiguous(),
                bias=full_bias[:, start:end].contiguous(),
                temperatures=temps,
                key=99,
                offset=offset,
                step=1,
                step_dtype=torch.bfloat16,
                vocab_start=start,
                gather=lambda t: group.all_gather(t, dim=0),
                gather_logits=None,
                logits_out=local_out,
            )
            out_tokens[rank] = toks
            out_logits[rank] = local_out
        except BaseException as exc:
            errors.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"worker errors: {errors}"
    for rank in range(world):
        assert torch.equal(out_tokens[rank], ref_tokens)
        start = rank * shard_w
        torch.testing.assert_close(
            out_logits[rank], ref_logits[:, start : start + shard_w], rtol=0, atol=0
        )


def test_npu_dspark_vp_sharded_accept_parity():
    from sglang.kernels.ops.communication.dspark_sharded_accept import (
        accept_sampling_sharded,
    )
    from sglang.srt.distributed.device_communicators.vocab_gather import NcclVocabGather
    from sglang.srt.models.dspark import VocabShard
    from sglang.srt.sampling.sampling_batch_info import SamplingFacts
    from sglang.srt.speculative.dspark_components import dspark_verify
    from sglang.srt.speculative.dspark_components.dspark_draft import (
        DraftBlockResult,
        DraftNoise,
    )
    from sglang.srt.speculative.dspark_components.dspark_vp_shard import (
        accept_vp_shards,
    )

    device = torch.device("npu:0")
    world, bsg, slots, shard_w = 2, 2, 6, 1024
    bs = world * bsg
    vocab = world * shard_w
    gen = torch.Generator(device=device).manual_seed(123)
    target = (
        torch.randn(
            (bs * slots, vocab), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 2.5
    )
    draft = (
        torch.randn(
            (bs, slots - 1, vocab), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 2.5
    )
    cands = torch.randint(
        0, vocab, (bs, slots), dtype=torch.int64, device=device, generator=gen
    )
    temps = torch.tensor([0.7, 1.0, 0.9, 1.3], dtype=torch.float32, device=device)
    offset = torch.tensor([5], dtype=torch.int64, device=device)

    def _run_sharded(sim_lens, *, local_batches=False, idle_rank=None, cutoff=None):
        barrier = threading.Barrier(world)
        slots_buf = [None] * world
        outputs = [None] * world
        errors = []
        peers = threading.local()

        def _worker(rank: int):
            try:
                torch.npu.set_device(device)
                start = rank * shard_w
                end = start + shard_w
                group = _FakeNpuVpGroup(rank, world, device, slots_buf, barrier)
                peers.group = group
                shard = VocabShard(
                    start=start, width=shard_w, gather=NcclVocabGather(group)
                )
                if local_batches:
                    rows = (
                        slice(rank * bsg, (rank + 1) * bsg)
                        if idle_rank is not None
                        else slice(rank * bsg, rank * bsg + rank + 1)
                    )
                    if rank == idle_rank:
                        outputs[rank] = accept_vp_shards(
                            group,
                            shard,
                            DraftNoise(123, offset),
                            target_logits=target[:, start:end].contiguous(),
                            draft_logits=draft[:, :, start:end].contiguous(),
                            slots=slots,
                            simulated_num_correct_drafts=sim_lens,
                        )
                        return
                    block = DraftBlockResult(
                        draft_tokens=cands[rows, 1:],
                        corrected_logits=draft[:, :, start:end].contiguous(),
                        greedy_mask=torch.zeros_like(temps[rows], dtype=torch.bool),
                        temperatures=temps[rows],
                        greedy_draft=False,
                        vocab_shard=shard,
                        noise=DraftNoise(123, offset),
                    )
                    outputs[rank] = dspark_verify.accept_draft_tokens(
                        candidates=cands[rows],
                        target_logits=target[:, start:end].contiguous(),
                        draft_block=block,
                        sampling_info=SimpleNamespace(facts=SamplingFacts()),
                        draft_input=None,
                        gamma=slots - 1,
                        verify_num_draft_tokens=slots,
                        cutoff_layout=(
                            None
                            if cutoff is None
                            else SimpleNamespace(verify_lens=cutoff[rows])
                        ),
                        target_sharded=True,
                        vp_stacked_target=True,
                        simulated_num_correct_drafts=(
                            None if sim_lens is None else sim_lens[rows]
                        ),
                    )
                    return
                outputs[rank] = accept_sampling_sharded(
                    candidates=cands,
                    target_logits=target[:, start:end].contiguous(),
                    draft_logits=draft[:, :, start:end].contiguous(),
                    temperatures=temps,
                    vocab_start=start,
                    width=shard_w,
                    gather_stacked=shard.gather.gather_stacked,
                    key=123,
                    offset=offset,
                    target_sharded=True,
                    simulated_num_correct_drafts=sim_lens,
                )
            except BaseException as exc:
                errors.append(exc)
                barrier.abort()

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world)]
        with patch.object(
            dspark_verify, "lm_head_vp_group", side_effect=lambda: peers.group
        ):
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        assert not errors, f"worker errors: {errors}"
        return outputs

    for sim_lens in (
        None,
        torch.tensor([0, 2, 4, 1], dtype=torch.int32, device=device),
    ):
        ref = accept_sampling_sharded(
            candidates=cands,
            target_logits=target,
            draft_logits=draft,
            temperatures=temps,
            vocab_start=0,
            width=vocab,
            gather_stacked=lambda t: t,
            key=123,
            offset=offset,
            target_sharded=False,
            simulated_num_correct_drafts=sim_lens,
        )
        for rank_out in _run_sharded(sim_lens):
            for a, b in zip(ref, rank_out):
                assert torch.equal(a, b)

        idle, active = _run_sharded(sim_lens, local_batches=True, idle_rank=0)
        for empty_rows, local, expected in zip(idle, active, ref):
            assert empty_rows.numel() == 0
            assert torch.equal(local, expected[2:])

        for cutoff in (
            None,
            torch.tensor([1, 6, 2, 1], dtype=torch.int32, device=device),
        ):
            expected = accept_sampling_sharded(
                candidates=cands,
                target_logits=target,
                draft_logits=draft,
                temperatures=temps,
                vocab_start=0,
                width=vocab,
                gather_stacked=lambda t: t,
                key=123,
                offset=offset,
                verify_lens=cutoff,
                simulated_num_correct_drafts=sim_lens,
            )
            for rank, result in enumerate(
                _run_sharded(sim_lens, local_batches=True, cutoff=cutoff)
            ):
                rows = slice(rank * bsg, rank * bsg + rank + 1)
                for vector, local in zip(expected, result):
                    assert torch.equal(local, vector[rows])
