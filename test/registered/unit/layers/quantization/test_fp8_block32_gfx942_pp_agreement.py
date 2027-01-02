"""PP agreement of the gfx942 group32 FP8 online-update rejection.

Only PP stages that own a group32 FP8 linear set the rejection locally, and only the
last stage may own a draft. After the startup collective every stage must reject, or
the stages would serve different weights.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.scheduler_components import weight_updater
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_gfx942_supported
from sglang.srt.utils.network import get_free_port_below_ephemeral
from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci
from sglang.test.layer_ut_utils import (
    load_linear_weights,
    make_tp1_column_parallel_linear,
)
from sglang.test.test_utils import CustomTestCase, fork_ranks

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
register_amd_ci(est_time=30, stage="base-b", runner_config="2-gpu-large-amd")


def _model(rejects=False):
    layer = torch.nn.Linear(4, 4)
    if rejects:
        layer._derived_weight_cache_error = "gfx942 group32 FP8"
        layer._gfx942_group32_fp8_rejects_updates = True
    return torch.nn.Sequential(layer)


def _manager(target, draft=None):
    """The manager with runners that never reject by themselves."""

    def runners(role, model):
        updater = SimpleNamespace(load_rejection=lambda op: None)
        runner = SimpleNamespace(model=model, weight_updater=updater)
        return SimpleNamespace(
            weight_update_runners=lambda: [(role, runner)],
            draft_weight_update_error=None,
        )

    return weight_updater.SchedulerWeightUpdaterManager(
        tp_worker=runners("target", target),
        spec_worker=None if draft is None else runners("draft", draft),
        memory_saver_adapter=None,
        flush_cache=mock.Mock(),
        is_fully_idle=mock.Mock(),
    )


def _rejecting_selectors(manager):
    return {
        selector
        for selector in ("target", "draft", "all")
        if manager._weight_update_error("begin_weight_update", selector)
    }


def _gloo_stage_worker(rank, port):
    torch.distributed.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", world_size=2, rank=rank
    )

    def gather(obj):
        out = [None, None]
        torch.distributed.all_gather_object(out, obj)
        return out

    pp_group = SimpleNamespace(world_size=2, all_gather_object=gather)
    # (the first stage's target rejects, the last stage's draft rejects) -> selectors
    cases = (
        (False, False, set()),
        (True, False, {"target", "all"}),
        (False, True, {"draft", "all"}),
    )
    for target_rejects, draft_rejects, expected in cases:
        target = _model(target_rejects and rank == 0)
        # PP + spec: the first stage has no spec worker at all.
        draft = _model(draft_rejects) if rank == 1 else None
        with (
            mock.patch.object(weight_updater, "is_hip", return_value=True),
            get_parallel().override(
                pp_group=pp_group, tp_group=SimpleNamespace(cpu_group=None)
            ),
        ):
            manager = _manager(target, draft)
            manager.share_gfx942_fp8_rejections()
        # Outside the PP override: an update must not need the group.
        rejecting = _rejecting_selectors(manager)
        assert rejecting == expected, (rank, target_rejects, draft_rejects, rejecting)
    torch.distributed.destroy_process_group()


class TestGfx942Group32Fp8PpAgreement(CustomTestCase):
    def test_every_stage_rejects_the_same_selectors(self):
        fork_ranks(
            _gloo_stage_worker, args=(get_free_port_below_ephemeral(),), nprocs=2
        )

    def test_no_collective_without_pp_or_off_rocm(self):
        for world_size, hip in ((1, True), (2, False)):
            pp_group = mock.Mock(world_size=world_size)
            with (
                self.subTest(world_size=world_size, hip=hip),
                mock.patch.object(weight_updater, "is_hip", return_value=hip),
                get_parallel().override(
                    pp_group=pp_group, tp_group=SimpleNamespace(cpu_group=None)
                ),
            ):
                _manager(_model(True)).share_gfx942_fp8_rejections()
                pp_group.all_gather_object.assert_not_called()

    def test_scheduler_startup_shares_the_rejection(self):
        with mock.patch.object(
            scheduler_module, "SchedulerWeightUpdaterManager"
        ) as manager:
            scheduler_module.Scheduler.init_weight_updater(mock.Mock())
        manager.return_value.share_gfx942_fp8_rejections.assert_called_once_with()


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

        # Rank 0 loads its layer through the production path; rank 1 has none.
        if local_rank == 0:
            layer = _build_group32_fp8_layer()
        else:
            layer = torch.nn.Linear(4, 4)
        manager = _manager(torch.nn.Sequential(layer))
        assert _rejecting_selectors(manager) == set()
        manager.share_gfx942_fp8_rejections()
        assert _rejecting_selectors(manager) == {"target", "all"}, local_rank
        assert "gfx942" in manager._weight_update_error("begin_weight_update")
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
