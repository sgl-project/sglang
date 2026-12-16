"""Check DSpark sampled block verification on four ROCm GPUs with torchrun.

Run with --standalone --nproc-per-node=4. This compares the full-batch and
request-sharded paths with identical draft logits, candidates and RNG states.
"""

import os
import statistics
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from sglang.srt.distributed.device_communicators.vocab_gather import NcclVocabGather
from sglang.srt.environ import envs
from sglang.srt.layers import sampling_renorm
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.speculative.dspark_components import dspark_verify
from sglang.srt.speculative.dspark_components.batch_sharded_verify import (
    supports_batch_sharded_verify,
)
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult

VOCAB = 200064


class Group:
    world_size = 4

    def __init__(self, rank):
        self.rank_in_group = rank

    def all_to_all_single(self, out, data):
        dist.all_to_all_single(out, data)

    def all_gather(self, data, dim):
        result = torch.empty(
            (4 * data.shape[0], *data.shape[1:]), dtype=data.dtype, device=data.device
        )
        dist.all_gather_into_tensor(result, data)
        if dim == 0:
            return result
        assert dim == -1
        return result.view(4, *data.shape).transpose(0, 1).reshape(len(data), -1)

    def broadcast(self, x, src):
        dist.broadcast(x, src=src)


def probe(bs, gamma, group, device):
    width = VOCAB // group.world_size
    rank = group.rank_in_group
    shard = SimpleNamespace(
        start=width * rank, width=width, gather=NcclVocabGather(group)
    )
    rng = torch.Generator(device=device).manual_seed(171 + bs)
    target = torch.randn(bs, gamma + 1, VOCAB, generator=rng, device=device) * 5
    # Include random rejections, strong agreement and tied scores.
    draft = target[:, :-1, width * rank : width * (rank + 1)].bfloat16()
    draft[::3].neg_()
    draft[1::7].zero_()
    target[1::7].zero_()
    ids = torch.argmax(target, dim=-1).roll(1, dims=1)
    temperatures = torch.linspace(0.5, 1.3, bs, device=device)
    top_ps = torch.full((bs,), 0.95, device=device)
    top_ps[::5] = 1.0
    info = SamplingBatchInfo(
        vocab_size=VOCAB,
        temperatures=temperatures[:, None],
        top_ps=top_ps,
        facts=SamplingFacts(need_top_p=True),
    )
    block = DraftBlockResult(
        draft_tokens=ids[:, 1:].contiguous(),
        corrected_logits=draft,
        greedy_mask=torch.zeros(bs, dtype=torch.bool, device=device),
        temperatures=temperatures,
        greedy_draft=False,
        vocab_shard=shard,
    )
    assert supports_batch_sharded_verify(
        bs=bs, gamma=gamma, draft_block=block, sampling_info=info
    )

    def run(sharded):
        dspark_verify._BATCH_SHARDED_VERIFY = sharded
        return dspark_verify.accept_draft_tokens(
            candidates=ids,
            target_logits=target.flatten(0, 1),
            draft_block=block,
            sampling_info=info,
            draft_input=SimpleNamespace(max_top_k=None, uniform_top_k_value=None),
            gamma=gamma,
            verify_num_draft_tokens=gamma + 1,
            block_verification=True,
        )

    for seed in (37, 87, 1234):
        torch.cuda.manual_seed(seed + rank)
        before = [x.clone() for x in run(False)]
        for tensor in before:
            dist.broadcast(tensor, src=0)
        rng_after = torch.cuda.get_rng_state()
        torch.cuda.manual_seed(seed + rank)
        with patch.object(
            dspark_verify,
            "accept_batch_sharded",
            wraps=dspark_verify.accept_batch_sharded,
        ) as dispatched:
            after = run(True)
            dispatched.assert_called_once()
        assert torch.equal(rng_after, torch.cuda.get_rng_state())
        for a, b in zip(before, after):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    elapsed = [[], []]
    for i in range(6):
        for sharded in (bool(i % 2), not bool(i % 2)):
            run(sharded)
            dist.barrier()
            start.record()
            for _ in range(8):
                run(sharded)
            end.record()
            end.synchronize()
            t = torch.tensor([start.elapsed_time(end) / 8], device=device)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            elapsed[sharded].append(t.item())
    if rank == 0:
        a, b = map(statistics.median, elapsed)
        print(
            f"bs={bs} gamma={gamma} parity=pass full_ms={a:.4f} split_ms={b:.4f} ratio={b / a:.3f}",
            flush=True,
        )


def main():
    rank = int(os.environ["LOCAL_RANK"])
    assert torch.version.hip is not None and int(os.environ["WORLD_SIZE"]) == 4
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=4))
    try:
        # A standalone runner has no server context. TP4 requires deterministic
        # renormalization in both arms.
        with (
            envs.SGLANG_ROCM_VERIFY_SPLIT_SOFTMAX.override(True),
            patch.object(sampling_renorm, "renorm_deterministic", return_value=True),
            patch.object(dspark_verify, "_BATCH_SHARDED_VERIFY", False),
        ):
            for bs, gamma in [
                (32, 3),
                (33, 3),
                (40, 3),
                (43, 3),
                (64, 3),
                (96, 3),
                (127, 3),
                (192, 3),
                (16, 7),
                (19, 7),
                (64, 7),
            ]:
                probe(bs, gamma, Group(rank), device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
