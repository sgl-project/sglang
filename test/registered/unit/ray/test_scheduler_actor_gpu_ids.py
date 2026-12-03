"""Unit tests for srt/ray/scheduler_actor: which GPU id each consumer receives."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.test.test_utils import CustomTestCase

_PARALLEL = SimpleNamespace(
    dp_rank=None,
    tp_rank=0,
    moe_ep_rank=0,
    pp_size=1,
    attn_cp_size=1,
    moe_dp_size=1,
    tp_size=1,
    ep_size=1,
)


class TestSchedulerActorGpuIds(CustomTestCase):
    def test_device_ordinal_follows_the_visible_device_view(self):
        """Ray narrows CUDA_VISIBLE_DEVICES to an actor's GPUs, and torch numbers
        that view from 0, so a physical id other than 0 is an invalid ordinal."""
        from sglang.srt.ray.scheduler_actor import resolve_actor_gpu_ids

        cases = [
            # (assigned by Ray, CUDA_VISIBLE_DEVICES, fallback) -> (physical, local)
            (["3"], "3", 7, (3, 0)),
            (["0"], "0", 7, (0, 0)),
            # RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES keeps the whole node visible.
            (["3"], "0,1,2,3", 7, (3, 3)),
            (["3"], None, 7, (3, 3)),
            (["2", "3"], "2,3", 7, (2, 0)),
            # No Ray assignment: the launcher's per-node index is used as-is.
            ([], "0,1", 1, (1, 1)),
        ]
        for assigned, visible, fallback, expected in cases:
            with self.subTest(assigned=assigned, visible=visible):
                self.assertEqual(
                    resolve_actor_gpu_ids(
                        assigned_gpus=assigned,
                        fallback_gpu_id=fallback,
                        cuda_visible_devices=visible,
                    ),
                    expected,
                )

    def _launch_actor_on_gpu_3(self, server_args, numa_bind_v2):
        """Run the real actor __init__ as Ray would on physical GPU 3; return the
        published ranks and the NUMA node(s) it bound."""
        from sglang.srt.environ import envs
        from sglang.srt.managers import scheduler as scheduler_module
        from sglang.srt.ray import scheduler_actor as actor_module
        from sglang.srt.utils import numa_utils

        published, bound = [], []
        runtime_context = MagicMock()
        runtime_context.get_accelerator_ids.return_value = {"GPU": ["3"]}
        affinity = MagicMock()

        with (
            patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "3"}),
            envs.SGLANG_NUMA_BIND_V2.override(numa_bind_v2),
            envs.SGLANG_SET_CPU_AFFINITY.override(True),
            envs.SGLANG_RUST_SERVER.override(False),
            envs.SGLANG_DISABLE_THP.override(False),
            patch.object(numa_utils, "numa_bind_to_node", bound.append),
            patch.object(scheduler_module, "numa_bind_to_node", bound.append),
            patch.object(scheduler_module, "set_gpu_proc_affinity", affinity),
            patch.object(scheduler_module, "kill_itself_when_parent_died"),
            patch.object(scheduler_module, "configure_logger"),
            patch.object(scheduler_module, "suppress_other_loggers"),
            patch.object(scheduler_module, "setproctitle"),
            patch.object(scheduler_module, "faulthandler"),
            patch.object(scheduler_module, "get_parallel", return_value=_PARALLEL),
            patch.object(
                actor_module.ray, "get_runtime_context", return_value=runtime_context
            ),
            patch.object(
                actor_module,
                "publish",
                side_effect=lambda *a, **kw: published.append(kw["ranks"]),
            ),
            patch.object(actor_module, "spawn_world_rank", return_value=0),
            patch.object(scheduler_module, "resolve_spawn_dp_rank", return_value=0),
            patch.object(scheduler_module, "Scheduler"),
        ):
            actor_module.SchedulerActor.__ray_actor_class__(
                server_args=server_args,
                port_args=SimpleNamespace(),
                gpu_id=0,
                tp_rank=0,
                pp_rank=0,
                dp_rank=None,
            )
        return published, bound, affinity

    def test_explicit_numa_list_is_indexed_by_host_gpu(self):
        """--numa-node lists one entry per host GPU, so the actor on physical GPU 3
        must bind entry 3, not entry 0 of its narrowed one-device view."""
        for numa_bind_v2 in (True, False):
            with self.subTest(numa_bind_v2=numa_bind_v2):
                server_args = SimpleNamespace(numa_node=[0, 0, 1, 1])
                published, bound, affinity = self._launch_actor_on_gpu_3(
                    server_args, numa_bind_v2
                )
                self.assertEqual([ranks.gpu_id for ranks in published], [0])
                self.assertEqual(bound, [1])
                affinity.assert_called_once_with(3)

    def test_auto_numa_detection_queries_the_cuda_ordinal(self):
        """Automatic detection maps a CUDA ordinal to NVML itself, so it must get
        ordinal 0 under a narrowed view; the host id would be out of range."""
        from sglang.srt.environ import envs
        from sglang.srt.utils import numa_utils

        for numa_bind_v2 in (True, False):
            with self.subTest(numa_bind_v2=numa_bind_v2):
                queried = []

                def query(device_id):
                    queried.append(device_id)
                    return [1]

                with (
                    envs.SGLANG_AUTO_NUMA_BIND.override(True),
                    patch.object(numa_utils, "_is_numa_available", return_value=True),
                    patch.object(numa_utils, "_query_numa_node_for_gpu", query),
                ):
                    _, bound, _ = self._launch_actor_on_gpu_3(
                        SimpleNamespace(numa_node=None), numa_bind_v2
                    )
                self.assertEqual(queried, [0])
                self.assertEqual(bound, [1])


if __name__ == "__main__":
    unittest.main()
