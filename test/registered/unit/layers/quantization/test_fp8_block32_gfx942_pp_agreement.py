"""Real 2-rank PP agreement of the gfx942 group32 FP8 online-update rejection.

Only PP stages that instantiate a group32 FP8 linear set the rejection locally.
Rank 0 builds one through the production weight-loading path and rank 1 holds a
plain Linear; after the startup collective both must reject. Without it, rank 1
would accept an update that rank 0 rejects and the stages would serve different
weights. The mocked cases are in test_fp8_block32_bf16_gfx942.py.
"""

import unittest
from unittest import mock

import torch

from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.model_executor.model_runner_components import weight_updater
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.utils import is_gfx942_supported
from sglang.srt.utils.network import get_free_port_below_ephemeral
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.layer_ut_utils import (
    load_linear_weights,
    make_tp1_column_parallel_linear,
)
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, stage="base-b", runner_config="2-gpu-large-amd")


@unittest.skipUnless(
    is_gfx942_supported() and torch.cuda.device_count() >= 2,
    "needs gfx942 and >= 2 GPUs for a real pp_size=2 collective",
)
class TestGfx942Group32Fp8PpAgreementMultiRank(CustomTestCase):
    def test_rejection_is_agreed_across_real_pp_ranks(self):
        # Rank 0 binds the port only after its imports, so take one the kernel
        # does not hand out to other processes meanwhile.
        master_port = get_free_port_below_ephemeral()
        torch.multiprocessing.spawn(
            _pp_agreement_worker, args=(2, master_port), nprocs=2
        )


def _pp_agreement_worker(local_rank: int, world_size: int, master_port: int):
    from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
        update_environment_variables,
    )
    from sglang.srt.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
    from sglang.test.test_utils import publish_build_topology

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    torch.set_default_device(device)

    set_global_server_args_for_scheduler(
        ServerArgs(model_path="dummy", tp_size=1, pp_size=world_size)
    )
    update_environment_variables(
        {
            "RANK": str(local_rank),
            "LOCAL_RANK": str(local_rank),
            "WORLD_SIZE": str(world_size),
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": str(master_port),
        }
    )
    init_distributed_environment(
        world_size=world_size, rank=local_rank, local_rank=local_rank
    )
    publish_build_topology(
        tp_size=1, ep_size=1, pp_size=world_size, world_rank=local_rank
    )
    initialize_model_parallel()

    try:
        pp_group = get_parallel().pp_group
        assert pp_group.world_size == world_size, (
            f"rank {local_rank}: expected pp_group world_size {world_size}, "
            f"got {pp_group.world_size}"
        )

        if local_rank == 0:
            layer = _build_group32_fp8_layer()
        else:
            layer = torch.nn.Linear(4, 4)
        model = torch.nn.Sequential(layer)
        local_reason = weight_updater._gfx942_group32_fp8_local_reason(model)
        assert (local_reason is not None) == (local_rank == 0), (
            f"rank {local_rank}: unexpected local reason {local_reason!r}"
        )

        updater = WeightUpdater(
            tp_rank=0,
            device="cuda",
            gpu_id=local_rank,
            model_config=mock.Mock(),
            custom_weight_loaders={},
            get_model=lambda: model,
            update_model_fields=mock.Mock(),
            recapture_cuda_graph=mock.Mock(),
            get_model_runner=mock.Mock(),
        )
        updater.agree_gfx942_group32_fp8_rejection()
        reason = updater._derived_cache_rejection()
        assert reason is not None and "gfx942" in reason, (
            f"rank {local_rank}: expected the shared gfx942 rejection, got {reason!r}"
        )
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


def _build_group32_fp8_layer(n: int = 64, k: int = 128) -> torch.nn.Module:
    quant_config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[32, 32],
        scale_fmt="ue8m0",
    )
    layer = make_tp1_column_parallel_linear(
        quant_config, n, k, skip_block_quant_check=True
    )
    load_linear_weights(
        layer,
        weight=torch.ones((n, k), device="cuda").to(torch.float8_e4m3fn),
        weight_scale_inv=torch.ones((n // 32, k // 32), device="cuda").to(
            torch.float8_e8m0fnu
        ),
    )
    layer.quant_method.process_weights_after_loading(layer)
    return layer


if __name__ == "__main__":
    unittest.main()
