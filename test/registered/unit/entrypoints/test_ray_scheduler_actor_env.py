import importlib
import os
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.utils.common import configure_torch_cuda_env
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

NCCL2 = "TORCH_DIST_USE_NCCL2"


def _stub_ray():
    """The CPU suite does not install ray."""
    ray = ModuleType("ray")
    ray.remote = lambda cls: cls
    placement = ModuleType("ray.util.placement_group")
    placement.PlacementGroup = object
    strategies = ModuleType("ray.util.scheduling_strategies")
    strategies.PlacementGroupSchedulingStrategy = MagicMock()
    return {
        "ray": ray,
        "ray.util": ModuleType("ray.util"),
        "ray.util.placement_group": placement,
        "ray.util.scheduling_strategies": strategies,
    }


class TestRaySchedulerActorEnv(CustomTestCase):
    def test_nccl_backend_choice_reaches_the_actor(self):
        """Ray does not copy the launcher's os.environ into the actor, so the choice
        must be in the runtime_env, which applies before the actor imports torch.
        Nothing else is set there: Ray inherits the rest from the parent.
        """
        srt_package = importlib.import_module("sglang.srt")
        with patch.dict("sys.modules", _stub_ray()), patch.dict(vars(srt_package)):
            ray_engine = importlib.import_module("sglang.srt.ray.engine")
            for user_value, expected in ((None, "0"), ("0", "0"), ("1", "1")):
                with (
                    self.subTest(user_value=user_value),
                    patch.dict(os.environ),
                    patch.object(ray_engine, "SchedulerActor") as actor_cls,
                ):
                    os.environ.pop(NCCL2, None)
                    if user_value is not None:
                        os.environ[NCCL2] = user_value
                    # The launcher runs this before it creates any actor.
                    configure_torch_cuda_env(borrow_graph_pool=False)
                    ray_engine._create_scheduler_actor(
                        pg=SimpleNamespace(id=b"\x00" * 16),
                        bundle_idx=0,
                        gpu_id=0,
                        server_args=None,
                        port_args=None,
                        tp_rank=0,
                        pp_rank=0,
                        dp_rank=0,
                        dist_init_addr="127.0.0.1:1234",
                        rank0_node_ip="127.0.0.1",
                    )
                    self.assertEqual(
                        actor_cls.options.call_args.kwargs.get("runtime_env"),
                        {"env_vars": {NCCL2: expected}},
                    )


if __name__ == "__main__":
    unittest.main()
