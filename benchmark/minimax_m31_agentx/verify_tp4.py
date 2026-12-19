"""Check DSpark sampled block verification on four ROCm GPUs with torchrun.

Run with --standalone --nproc-per-node=4. This compares the full-batch and
request-sharded paths with identical draft logits, candidates and RNG states.
Add --overlap to check both sharded variants against the full verifier and
time the serial and dual-stream sharded variants against each other.
Use --local-graph instead to time serial versus captured rank-local verification.
"""

import argparse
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
from sglang.srt.speculative.dspark_components import batch_sharded_verify, dspark_verify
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


def probe(bs, gamma, group, device, *, overlap=False, graph=None):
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

    compare_split = overlap or graph is not None

    def run(sharded, concurrent=False):
        batch_sharded_verify._OVERLAP_VERIFY = overlap and concurrent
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
            local_graph=graph if concurrent else None,
        )

    for seed in (37, 87, 1234):
        torch.cuda.manual_seed(seed + rank)
        before = [x.clone() for x in run(False)]
        for tensor in before:
            dist.broadcast(tensor, src=0)
        rng_after = torch.cuda.get_rng_state()
        for concurrent in (False, True) if compare_split else (False,):
            torch.cuda.manual_seed(seed + rank)
            with (
                patch.object(
                    dspark_verify,
                    "accept_batch_sharded",
                    wraps=dspark_verify.accept_batch_sharded,
                ) as dispatched,
                patch.object(
                    batch_sharded_verify,
                    "_target_stream",
                    wraps=batch_sharded_verify._target_stream,
                ) as stream,
            ):
                if graph is None:
                    after = run(True, concurrent)
                else:
                    with patch.object(graph, "replay", wraps=graph.replay) as replay:
                        after = run(True, concurrent)
                        if concurrent and graph.min_bs <= bs <= graph.max_bs:
                            replay.assert_called_once()
                        else:
                            replay.assert_not_called()
                dispatched.assert_called_once()
                if (
                    overlap
                    and concurrent
                    and batch_sharded_verify._overlap_shape(bs, gamma)
                ):
                    stream.assert_called_once()
                else:
                    stream.assert_not_called()
            assert torch.equal(rng_after, torch.cuda.get_rng_state())
            for a, b in zip(before, after):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
    if overlap and not batch_sharded_verify._overlap_shape(bs, gamma):
        if rank == 0:
            print(f"bs={bs} gamma={gamma} parity=pass overlap_fallback", flush=True)
        return
    if graph is not None and not graph.min_bs <= bs <= graph.max_bs:
        if rank == 0:
            print(f"bs={bs} gamma={gamma} parity=pass graph_fallback", flush=True)
        return
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    elapsed = [[], []]
    arms = (
        ((True, False), (True, True))
        if compare_split
        else ((False, False), (True, False))
    )
    for i in range(6):
        for arm in [0, 1] if i % 2 == 0 else [1, 0]:
            run(*arms[arm])
            dist.barrier()
            start.record()
            for _ in range(8):
                run(*arms[arm])
            end.record()
            end.synchronize()
            t = torch.tensor([start.elapsed_time(end) / 8], device=device)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            elapsed[arm].append(t.item())
    if rank == 0:
        a, b = map(statistics.median, elapsed)
        labels = ("split_ms", "overlap_ms") if overlap else ("full_ms", "split_ms")
        if graph is not None:
            labels = ("split_ms", "graph_ms")
        print(
            f"bs={bs} gamma={gamma} parity=pass {labels[0]}={a:.4f} "
            f"{labels[1]}={b:.4f} ratio={b / a:.3f}",
            flush=True,
        )
        if compare_split:
            print(
                f"bs={bs} gamma={gamma} per_round_ms "
                f"split={[round(t, 4) for t in elapsed[0]]} "
                f"{labels[1]}={[round(t, 4) for t in elapsed[1]]}",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--overlap", action="store_true")
    mode.add_argument("--local-graph", action="store_true")
    args = parser.parse_args()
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
            patch.object(batch_sharded_verify, "_OVERLAP_VERIFY", False),
        ):
            shapes = [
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
            ]
            if args.overlap:
                shapes += [(n, 3) for n in (49, 126, 128, 144, 160, 176)]
            if args.local_graph:
                from sglang.srt.speculative.dspark_components.batch_sharded_verify_graph import (
                    LocalVerifyGraphs,
                )

                before = torch.cuda.memory_reserved()
                graph = LocalVerifyGraphs(device, dspark_verify._check_draft_probs)
                graph.capture()
                if rank == 0:
                    print(
                        "graphs",
                        len(graph.graphs),
                        "capture_reserved_delta",
                        torch.cuda.memory_reserved() - before,
                        flush=True,
                    )
                for bs in range(32, 66):
                    probe(bs, 3, Group(rank), device, graph=graph)
            else:
                for bs, gamma in shapes:
                    probe(bs, gamma, Group(rank), device, overlap=args.overlap)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
