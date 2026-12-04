# SPDX-License-Identifier: Apache-2.0
"""MAGI-2's MoE MLP gives the same bytes with its head exchange pipelined as
with the blocking exchange.

Expert parallelism puts one rank on each GPU, so nothing in the single-GPU
suite reaches either exchange. Runs on 2 and 4 ranks:

    pytest -v python/sglang/multimodal_gen/test/single_test_file/test_magi2_moe_pipelined_multi_gpu.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from unittest import mock

import torch

from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.test.test_utils import CustomTestCase


def _init_ranks() -> tuple[int, int]:
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        maybe_init_distributed_environment_and_model_parallel,
    )
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import ServerArgs as SrtServerArgs

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    maybe_init_distributed_environment_and_model_parallel(
        tp_size=1, sp_size=world, ulysses_degree=world
    )
    # The expert kernels read SRT's published configuration, as in the GPU worker.
    publish(SrtServerArgs(model_path="dummy", tp_size=1), role="diffusion_gpu_worker")
    return rank, world


def _expert_parallel_group(*, world: int, ep_size: int, rank: int):
    """This rank's group of ``ep_size`` consecutive ranks, as the loader forms them."""
    import torch.distributed as dist

    if ep_size == world:
        return dist.group.WORLD
    mine = None
    # new_group is collective: every rank creates every group and keeps its own.
    for start in range(0, world, ep_size):
        ranks = list(range(start, start + ep_size))
        group = dist.new_group(ranks=ranks)
        if rank in ranks:
            mine = group
    return mine


def _build_pair(config, *, ep_group, seed: int):
    """The same weights behind the blocking and the pipelined exchange."""
    from sglang.multimodal_gen import envs
    from sglang.multimodal_gen.runtime.models.dits.magi2_preview import Magi2MoEMLP

    def build(pipelined: bool):
        with mock.patch.object(envs, "SGLANG_DIFFUSION_MAGI2_MOE_PIPELINE", pipelined):
            mlp = Magi2MoEMLP(config, ep_group=ep_group).cuda()
        # Router gate and bias stay fp32, as the loader leaves them.
        for name, param in mlp.named_parameters():
            if ".router." not in name:
                param.data = param.data.bfloat16()
        return mlp

    blocking, pipelined = build(False), build(True)
    assert pipelined.moe_mlp.pipelined and not blocking.moe_mlp.pipelined

    generator = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        for name, param in blocking.named_parameters():
            if not name.endswith("norm.weight"):
                param.copy_(
                    torch.randn(param.shape, generator=generator, device="cuda")
                    * param.shape[-1] ** -0.5
                )
        blocking.moe_mlp.router.expert_bias.copy_(
            0.05
            * torch.randn(
                blocking.moe_mlp.router.expert_bias.shape,
                generator=generator,
                device="cuda",
            )
        )
    pipelined.load_state_dict(blocking.state_dict())
    return blocking, pipelined


def _inputs(rows: int, hidden: int, *, seed: int):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, hidden, generator=generator, device="cuda").bfloat16()
    # Three modality runs, so the per-modality shared expert takes its run loop.
    modality_ids = torch.zeros(rows, dtype=torch.long, device="cuda")
    modality_ids[rows - rows // 8 :] = 1
    modality_ids[rows - rows // 16 :] = 2
    return x, modality_ids


def _worker() -> int:
    import torch.distributed as dist

    from sglang.multimodal_gen.configs.models.dits.magi2 import Magi2PreviewArchConfig

    rank, world = _init_ranks()
    failures = []
    # (moe heads, experts per head, ranks per expert-parallel group)
    cases = [
        # One head per rank leaves nothing to pipeline behind.
        (world, 16, world),
        # Several heads per rank do.
        (3 * world, 16, world),
        # 1024 experts per rank take more than one kernel call.
        (4 * world, 256, world),
    ]
    if world >= 4:
        # A group smaller than the world exchanges with its own ranks only.
        cases.append((6, 16, world // 2))
    for heads, experts, ep_size in cases:
        config = Magi2PreviewArchConfig(
            hidden_size=32 * heads,
            moe_num_heads=heads,
            moe_num_experts=experts,
            moe_top_k=4,
            moe_expert_intermediate_size=48,
            moe_shared_expert_intermediate_size=48,
            moe_modality_expert_intermediate_size=48,
        )
        ep_group = _expert_parallel_group(world=world, ep_size=ep_size, rank=rank)
        blocking, pipelined = _build_pair(config, ep_group=ep_group, seed=rank)
        for rows in (37, 256):
            x, modality_ids = _inputs(rows, config.hidden_size, seed=100 + rank)
            with torch.inference_mode():
                ref = blocking(x, modality_ids=modality_ids)
                out = pipelined(x, modality_ids=modality_ids)
            if not torch.equal(out, ref):
                failures.append(
                    f"{heads} heads x {experts} experts, {rows} rows, ep {ep_size}"
                )

    verdict = torch.tensor([len(failures)], device="cuda")
    dist.all_reduce(verdict)
    if failures:
        print(f"rank{rank} MISMATCH: {failures}", flush=True)
    if rank == 0:
        print(
            f"MAGI2_MOE_PIPELINE_PARITY {'FAIL' if verdict.item() else 'PASS'} "
            f"world={world}",
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()
    return 1 if verdict.item() else 0


class TestMagi2MoEPipelinedMultiGpu(CustomTestCase):
    def _run(self, world: int, port: int):
        if not current_platform.is_cuda():
            self.skipTest("the pipelined MoE exchange is validated on CUDA only")
        if torch.cuda.device_count() < world:
            self.skipTest(f"needs {world} GPUs")
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                f"--nproc-per-node={world}",
                f"--master-port={port}",
                __file__,
                "--worker",
            ],
            capture_output=True,
            text=True,
            timeout=1200,
        )
        print(proc.stdout if proc.returncode else proc.stdout[-4000:])
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
        self.assertEqual(proc.returncode, 0, "pipelined MoE exchange diverged")
        self.assertIn(f"MAGI2_MOE_PIPELINE_PARITY PASS world={world}", proc.stdout)

    def test_two_ranks_match_blocking_bitwise(self):
        self._run(2, 29577)

    def test_four_ranks_match_blocking_bitwise(self):
        self._run(4, 29587)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        raise SystemExit(_worker())
    unittest.main()
