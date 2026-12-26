# SPDX-License-Identifier: Apache-2.0
"""Exercise four-rank IPC with real peer writes, uneven bands and slot reuse."""

import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from sglang.multimodal_gen.runtime.distributed.device_communicators.async_tp import (
    AsyncTp,
    AsyncTpPlan,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=45, stage="base-b-diffusion", runner_config="4-gpu-b200")


def test_async_tp_four_ranks():
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    rank = dist.get_rank()
    group = SimpleNamespace(
        device_group=dist.group.WORLD,
        cpu_group=dist.new_group(backend="gloo"),
        world_size=4,
    )
    layer = SimpleNamespace(tp_group=group, reduce_results=True, tp_size=4)
    tp = AsyncTp()
    assert tp.ready(group)
    owner = tp.comm.shard_ranks.index(rank)

    def write(src, dst):
        dst.copy_(src)

    def project(region, data, dst):
        dst.copy_(data + rank)

    def transform(region, shard):
        # 528 rows split into four bands, each with 33 rows per rank.
        assert region.start % 132 == owner * 33
        return shard.byte()

    bands = AsyncTpPlan(4, (1, 2, 3))
    packed = bands._replace(transform_shard=transform)
    cases = [
        (17, bands, AsyncTpPlan(4)),  # Uneven bands, one final publication.
        (17, bands, bands),
        (2304, AsyncTpPlan(4, (2,)), AsyncTpPlan(2, (1,))),  # Grow and regroup.
        (528, packed, packed),
        (528, packed, bands),
        (528, bands, packed),
    ]
    stream = torch.cuda.Stream()
    results = []
    for i, (rows, first, second) in enumerate(cases):
        with torch.cuda.stream(stream if i % 2 else torch.cuda.default_stream()):
            base = (torch.arange(rows * 128, device=device) + i).remainder(11)
            base = base.view(rows, 128).bfloat16()
            x = base + rank
            # The first pair rounds 257 to 256 before combining with -255.
            x[0, 0] = (256, -256, 1, 1)[owner]
            if i == 0:
                with pytest.raises(ValueError, match="four equal"):
                    tp.submit(layer, x, x, plan=packed, write_rows=write)
            pending = tp.submit(layer, x, x, plan=first, write_rows=write)
            if i == 0:
                # A rejected transform must leave the input consumable.
                with pytest.raises(ValueError, match="four equal"):
                    pending.consume_into(layer, x, plan=packed, write_rows=project)
            result = pending.consume_into(layer, x, plan=second, write_rows=project)
            dtype = torch.uint8 if second.transform_shard else x.dtype
            out = torch.empty_like(x, dtype=dtype)
            if second.publish_after:
                result.consume(lambda region, data: out[region].copy_(data))
            else:
                out.copy_(result)
            expected = ((base * 4 + 6) * 4 + 6).to(dtype)
            expected[0, 0] = 10
            results.append((out, expected))

    tp.reset()
    assert tp.comm.flags is None and not tp.comm.buffers
    torch.cuda.synchronize()
    for out, expected in results:
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=[4])
