# SPDX-License-Identifier: Apache-2.0
"""Check both MAGI-2-preview MoE exchanges against the blocking schedule."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.test.test_utils import run_distributed_test


def _check(rank: int) -> None:
    from sglang.multimodal_gen.configs.models.dits.magi2 import Magi2PreviewArchConfig
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )
    from sglang.multimodal_gen.runtime.models.dits.magi2_preview import (
        Magi2MoEMLP,
        _preview_pre_norm,
    )
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import ServerArgs

    world = dist.get_world_size()
    init_distributed_environment(world_size=world, rank=rank, local_rank=rank)
    initialize_model_parallel(sequence_parallel_degree=world, ulysses_degree=world)
    publish(ServerArgs(model_path="dummy", tp_size=1), role="diffusion_gpu_worker")

    torch.manual_seed(42 + rank)
    # At 16 rows per rank, a single head hits the 32-row reduction boundary.
    for heads, experts, rows in (
        (1, 16, 257),
        (3, 16, 16),
        (3, 16, 257),
        (4, 256, 257),
    ):
        config = Magi2PreviewArchConfig(
            hidden_size=world * heads * 128,
            moe_num_heads=world * heads,
            moe_num_experts=experts,
            moe_expert_intermediate_size=128,
        )
        with patch.dict(
            "os.environ", SGLANG_DIFFUSION_MAGI2_PREVIEW_MOE_PIPELINE="head"
        ):
            mlp = Magi2MoEMLP(config, ep_group=dist.group.WORLD).cuda().bfloat16()
        assert mlp.moe_mlp.pipeline == "head"
        mlp.moe_mlp.router.float()
        mlp.pre_norm.float()

        with torch.inference_mode():
            for param in mlp.parameters():
                param.normal_(std=0.02)
            ids = torch.arange(rows, device="cuda") // 100
            x = torch.randn(
                len(ids), config.hidden_size, device="cuda", dtype=torch.bfloat16
            )
            for quality in ("exact", "lossless"):
                batch = SimpleNamespace(
                    sampling_params=SimpleNamespace(quality=quality)
                )
                with set_forward_context(0, None, forward_batch=batch):
                    mlp.moe_mlp.pipeline = "off"
                    expected = mlp(x, modality_ids=ids)
                    mlp.moe_mlp.pipeline = "head"
                    actual = mlp(x, modality_ids=ids)
                    assert torch.equal(actual, expected), (
                        heads,
                        experts,
                        rows,
                        quality,
                    )

                    h = _preview_pre_norm(mlp.pre_norm, x, ids)
                    split = mlp.split_linear(h)
                    blocked = torch.cat([mlp.moe_mlp(part) for part in split.chunk(2)])
                    reference = (
                        mlp.merge_linear(blocked)
                        + mlp._shared_expert(h)
                        + mlp._modality_expert(h, ids)
                    )
                    mlp.moe_mlp.pipeline = "token"
                    pipelined = mlp(x, modality_ids=ids)
                assert torch.equal(pipelined, reference), (
                    heads,
                    experts,
                    rows,
                    quality,
                )


def test_magi2_preview_moe_overlap_two_ranks() -> None:
    run_distributed_test(_check, world_size=2)


if __name__ == "__main__":
    test_magi2_preview_moe_overlap_two_ranks()
