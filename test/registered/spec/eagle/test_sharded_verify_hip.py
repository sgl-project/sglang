"""The EAGLE verify's argmax on the LM head's vocab shards over a real TP group on ROCm.

Each rank reduces its shard to int64 keys and the ranks exchange them with aiter's
custom all-gather (the keys viewed as float32, whole 16-byte units). The tokens must be
those of ``torch.argmax`` over the gathered logits, and the exchange must stay on the
custom all-gather: RCCL takes any other shape.

Launches this file through torchrun, one rank a GPU.
"""

import os
import subprocess
import sys
import unittest
from pathlib import Path

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-c-test-4-gpu-amd")
register_amd_ci(est_time=60, suite="base-c-test-large-8-gpu-amd-mi35x")

# GLM-5.3-Flash
VOCAB = 154880
# an EAGLE chain's verify rows: 6 a request, 1 to 32 requests
ROWS = (6, 18, 30, 48, 96, 192)


def _run_ranks() -> None:
    import torch.distributed as dist

    from sglang.srt.distributed.device_communicators.vocab_exchange import (
        gather_full_logits,
    )
    from sglang.srt.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
        set_custom_all_reduce,
    )
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.sharded_verify import (
        VocabShard,
        sharded_target_tokens,
    )
    from sglang.test.test_utils import publish_build_topology

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    set_custom_all_reduce(True)
    init_distributed_environment(
        world_size=world,
        rank=rank,
        local_rank=rank,
        distributed_init_method="env://",
        backend="nccl",
    )
    publish_build_topology(tp_size=world, world_rank=rank)
    initialize_model_parallel()
    group = get_parallel().tp_group
    # count the eager calls of aiter's custom all-gather
    custom_gathers = []
    stock_gather = group.ca_comm.all_gather_unreg

    def counted_gather(*args, **kwargs):
        custom_gathers.append(1)
        return stock_gather(*args, **kwargs)

    group.ca_comm.all_gather_unreg = counted_gather
    width = VOCAB // world
    ok = True
    for rows in ROWS:
        generator = torch.Generator(device=device).manual_seed(1000 * rows + rank)
        part = (
            torch.randn(rows, width, device=device, generator=generator) * 4
        ).bfloat16()
        # the same peak on every rank: the lowest vocabulary index wins
        part[0, 5] = 100.0
        # a constant row and a zero row: token 0
        part[1].fill_(1.5)
        part[2].zero_()
        if rank == world - 1:
            part[3, width - 1] = 120.0  # the last vocabulary column
        shard = VocabShard(start=rank * width, valid=width, vocab_size=VOCAB)
        dist.barrier()
        custom_gathers.clear()
        tokens = sharded_target_tokens(part, shard, group)
        custom = len(custom_gathers) == 1
        want = torch.argmax(gather_full_logits(part, shard, group), dim=-1)
        same = torch.equal(tokens, want)
        edge = (
            tokens[0].item() == 5
            and tokens[1].item() == 0
            and tokens[2].item() == 0
            and tokens[3].item() == VOCAB - 1
        )
        ok = ok and same and edge and custom
        if rank == 0:
            print(
                f"rows {rows}: tokens equal {same}, edge rows {edge}, "
                f"keys on aiter's all-gather {custom}",
                flush=True,
            )
    flags = [torch.zeros(1, device=device) for _ in range(world)]
    dist.all_gather(flags, torch.tensor([float(ok)], device=device))
    passed = all(f.item() for f in flags)
    dist.barrier()
    destroy_model_parallel()
    destroy_distributed_environment()
    if rank == 0:
        print("SHARDED VERIFY PASS" if passed else "SHARDED VERIFY FAIL", flush=True)
    sys.exit(0 if passed else 1)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip and torch.cuda.device_count() >= 4,
    "needs 4 ROCm GPUs",
)
class TestShardedVerifyHip(CustomTestCase):
    def test_tokens_match_argmax_over_gathered_logits(self):
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=4",
            __file__,
            "--ranks",
        ]
        result = subprocess.run(
            cmd,
            cwd=str(Path(__file__).resolve().parents[4]),
            env=os.environ.copy(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=600,
        )
        self.assertEqual(result.returncode, 0, result.stdout[-4000:])
        self.assertIn("SHARDED VERIFY PASS", result.stdout, result.stdout[-4000:])


if __name__ == "__main__":
    if "--ranks" in sys.argv:
        _run_ranks()
    else:
        unittest.main()
