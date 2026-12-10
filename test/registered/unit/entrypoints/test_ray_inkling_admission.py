"""Ray workers validate their assigned GPU before constructing the scheduler."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.srt.arg_groups.model_overrides import inkling, inkling_hip
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.fixture
def actor_module(monkeypatch):
    # Exercise the real actor constructor without requiring a Ray cluster or
    # importing the package __init__, which also imports RayEngine.
    ray = SimpleNamespace(
        remote=lambda cls: cls,
        get_runtime_context=lambda: SimpleNamespace(
            get_accelerator_ids=lambda: {"GPU": ["2"]}
        ),
    )
    monkeypatch.setitem(sys.modules, "ray", ray)
    path = Path(inkling.__file__).parents[2] / "ray" / "scheduler_actor.py"
    spec = importlib.util.spec_from_file_location("_tested_scheduler_actor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "mask,visible,assigned,expected",
    [
        ("CUDA_VISIBLE_DEVICES", "2", "2", 0),
        ("ROCR_VISIBLE_DEVICES", "3", "3", 0),
        ("HIP_VISIBLE_DEVICES", "1,3", "3", 1),
        ("CUDA_VISIBLE_DEVICES", "GPU-uuid", "GPU-uuid", 0),
        (None, None, "2", 2),
    ],
)
def test_actor_device_uses_its_visibility_mask(
    actor_module, monkeypatch, mask, visible, assigned, expected
):
    for name in ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    if mask:
        monkeypatch.setenv(mask, visible)
    monkeypatch.setattr(
        actor_module,
        "get_platform",
        lambda: SimpleNamespace(
            is_hip=mask in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
        ),
    )
    assert actor_module._actor_gpu_id(assigned) == expected


def test_cuda_actor_ignores_hip_only_mask(actor_module, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1,3")
    monkeypatch.setattr(
        actor_module, "get_platform", lambda: SimpleNamespace(is_hip=False)
    )
    assert actor_module._actor_gpu_id("3") == 0


@pytest.mark.parametrize("target", ["gfx942", "gfx950", "gfx90a"])
def test_actor_checks_the_assigned_device_before_scheduler(
    actor_module, monkeypatch, target
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("SGLANG_NUMA_BIND_V2", "0")
    events = []
    scheduler = Mock(side_effect=lambda **kwargs: events.append("scheduler"))
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.scheduler",
        SimpleNamespace(
            Scheduler=scheduler,
            configure_scheduler_process=Mock(),
            resolve_spawn_dp_rank=lambda rank: rank,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.utils.numa_utils",
        SimpleNamespace(
            get_numa_node_if_available=lambda *args: None,
            numa_bind_to_node=lambda *args: None,
        ),
    )
    published = Mock()
    monkeypatch.setattr(actor_module, "publish", published)
    monkeypatch.setattr(actor_module, "spawn_world_rank", lambda *args, **kwargs: 0)
    monkeypatch.setattr(inkling, "get_platform", lambda: SimpleNamespace(is_hip=True))
    monkeypatch.setattr(
        inkling,
        "model_config_of",
        lambda args: SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["Inkling2ForConditionalGeneration"]
            )
        ),
    )

    def probe(device):
        assert device == 0  # Ray's physical GPU 2 is the actor's only visible GPU.
        events.append("validate")
        return target

    monkeypatch.setattr(inkling_hip, "_hip_gpu_arch_name", probe)
    args = SimpleNamespace(
        use_ray=True, moe_a2a_backend="none", moe_runner_backend="auto"
    )
    if target == "gfx90a":
        with pytest.raises(ValueError, match="assigned GPU 0 is gfx90a"):
            actor_module.SchedulerActor(args, None, 99, 0, 0, 0)
        scheduler.assert_not_called()
    else:
        actor_module.SchedulerActor(args, None, 99, 0, 0, 0)
        assert events == ["validate", "scheduler"]
    assert published.call_args.kwargs["ranks"].gpu_id == 0


def test_non_hip_worker_does_not_probe_inkling_architecture(monkeypatch):
    monkeypatch.setattr(inkling, "get_platform", lambda: SimpleNamespace(is_hip=False))
    config = Mock(side_effect=AssertionError("CUDA admission is unchanged"))
    monkeypatch.setattr(inkling, "model_config_of", config)
    inkling.validate_ray_worker(SimpleNamespace(), 0)
    config.assert_not_called()


def test_other_model_does_not_use_inkling_admission(monkeypatch):
    monkeypatch.setattr(inkling, "get_platform", lambda: SimpleNamespace(is_hip=True))
    monkeypatch.setattr(
        inkling,
        "model_config_of",
        lambda args: SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"])
        ),
    )
    probe = Mock(
        side_effect=AssertionError("other ROCm models keep their own admission")
    )
    monkeypatch.setattr(inkling_hip, "_hip_gpu_arch_name", probe)
    inkling.validate_ray_worker(SimpleNamespace(), 0)
    probe.assert_not_called()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
