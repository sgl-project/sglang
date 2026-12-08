"""Unit tests for DwdpManager.setup across pipeline-parallel stages."""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch import nn

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

# Loaded before the patch.dict stub below so tvm_ffi and cuda_vmm_utils observe
# the real environment (e.g. cuda_vmm_utils._drv stays None when cuda.bindings
# is absent) and their modules are not unloaded on context exit.
import sglang.srt.layers.moe.fused_moe_triton.layer  # noqa: E402, F401
import sglang.srt.utils.cuda_vmm_utils  # noqa: E402, F401


def _cuda_binding_stubs() -> dict[str, types.ModuleType]:
    try:
        import cuda.bindings.driver  # noqa: F401
    except ImportError:
        cuda_mod = types.ModuleType("cuda")
        bindings_mod = types.ModuleType("cuda.bindings")
        driver_mod = types.ModuleType("cuda.bindings.driver")
        cuda_mod.bindings = bindings_mod
        bindings_mod.driver = driver_mod
        return {
            "cuda": cuda_mod,
            "cuda.bindings": bindings_mod,
            "cuda.bindings.driver": driver_mod,
        }
    return {}


_stubs = _cuda_binding_stubs()
if _stubs:
    with patch.dict(sys.modules, _stubs):
        import sglang.srt.layers.moe.dwdp.dwdp_manager as dwdp_manager_mod  # noqa: E402
        from sglang.srt.layers.moe.dwdp.dwdp_manager import DwdpManager  # noqa: E402
    import sglang.srt.layers.moe as _moe_pkg  # noqa: E402

    if hasattr(_moe_pkg, "dwdp") and "sglang.srt.layers.moe.dwdp" not in sys.modules:
        delattr(_moe_pkg, "dwdp")
else:
    import sglang.srt.layers.moe.dwdp.dwdp_manager as dwdp_manager_mod  # noqa: E402
    from sglang.srt.layers.moe.dwdp.dwdp_manager import DwdpManager  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _DenseOnlyStageModel(nn.Module):
    """Minimal decoder whose local PP stage holds only dense layers."""

    def __init__(self, num_layers: int = 2):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(num_layers)])


class _FakeMoEExperts(nn.Module):
    def __init__(self, num_global_routed_experts: int = 4):
        super().__init__()
        self.num_global_routed_experts = num_global_routed_experts
        self.w13_weight = nn.Parameter(torch.zeros(2, 4, 4))
        self.w2_weight = nn.Parameter(torch.zeros(2, 4, 4))
        self.bound_weights = None

    def bind_full_expert_weights(self, weights):
        self.bound_weights = weights


class _MixedStageModel(nn.Module):
    """Minimal decoder with a dense prefix and an MoE layer at global index 2."""

    def __init__(self):
        super().__init__()
        self.experts = _FakeMoEExperts(num_global_routed_experts=4)
        self.layers = nn.ModuleList(
            [
                nn.Identity(),
                nn.Identity(),
                nn.Sequential(self.experts),
            ]
        )


def _fake_parallel(*, pp_size: int, pp_rank: int = 0, dwdp_size: int = 2):
    pp_group = SimpleNamespace(cpu_group=object())
    tp_group = SimpleNamespace(cpu_group=object(), device_group=object())
    return SimpleNamespace(
        dwdp_size=dwdp_size,
        tp_rank=0,
        tp_group=tp_group,
        pp_size=pp_size,
        pp_rank=pp_rank,
        pp_group=pp_group,
    )


class TestDwdpManagerPipelineParallel(CustomTestCase):
    def test_dense_only_pp_stage_skips_weight_setup_cleanly(self):
        parallel = _fake_parallel(pp_size=2, pp_rank=0)
        model = _DenseOnlyStageModel()

        def fake_all_gather(output_list, obj, group=None):
            self.assertIs(group, parallel.pp_group.cpu_group)
            self.assertFalse(obj)
            output_list[:] = [False, True]

        with (
            patch.object(dwdp_manager_mod, "get_parallel", return_value=parallel),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(
                dwdp_manager_mod.dist,
                "all_gather_object",
                side_effect=fake_all_gather,
            ) as mock_all_gather,
            patch.object(dwdp_manager_mod.DWDPTransport, "create") as mock_transport,
            patch.object(dwdp_manager_mod.WeightBuffer, "create") as mock_buffer,
        ):
            manager = DwdpManager(server_args=MagicMock())
            manager.setup(model)

            mock_all_gather.assert_called_once()
            mock_transport.assert_not_called()
            mock_buffer.assert_not_called()
            self.assertIsNone(manager._weight_manager)
            self.assertIsNone(manager.layout)
            self.assertEqual(manager._moe_layer_indices, [])

            # Repeated setup() is a no-op so dense and MoE stages stay in sync.
            manager.setup(model)
            mock_all_gather.assert_called_once()

            # Runtime hooks and cleanup must be safe no-ops when _weight_manager is None.
            manager.prefetch_first_layers()
            manager.wait_prefetch(0)
            manager.record_compute_and_prefetch_next(0)
            manager.cleanup()

    def test_moe_pp_stage_participates_in_all_gather_and_sets_up_weights(self):
        parallel = _fake_parallel(pp_size=2, pp_rank=1)
        model = _MixedStageModel()

        def fake_all_gather(output_list, obj, group=None):
            self.assertIs(group, parallel.pp_group.cpu_group)
            self.assertTrue(obj)
            output_list[:] = [False, True]

        fake_transport = SimpleNamespace(handle_set=object(), peer_views={})
        fake_weight_buffer = MagicMock()
        fake_weight_buffer.weight_names.return_value = ["w13_weight", "w2_weight"]
        fake_weight_buffer.get_full_tensor.side_effect = lambda li, name: torch.empty(
            4, 4, 4
        )
        fake_weight_manager = MagicMock()

        with (
            patch.object(dwdp_manager_mod, "get_parallel", return_value=parallel),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(dwdp_manager_mod, "FusedMoE", _FakeMoEExperts),
            patch.object(
                dwdp_manager_mod.dist,
                "all_gather_object",
                side_effect=fake_all_gather,
            ) as mock_all_gather,
            patch.object(
                dwdp_manager_mod.DWDPTransport, "create", return_value=fake_transport
            ) as mock_transport,
            patch.object(
                dwdp_manager_mod.WeightBuffer,
                "create",
                return_value=fake_weight_buffer,
            ) as mock_buffer,
            patch.object(
                dwdp_manager_mod,
                "DWDPWeightManager",
                return_value=fake_weight_manager,
            ),
            patch.object(DwdpManager, "_fill_edge_bytes"),
            patch.object(DwdpManager, "_allgather_small_params"),
        ):
            manager = DwdpManager(server_args=MagicMock())
            manager.setup(model)

            mock_all_gather.assert_called_once()
            mock_transport.assert_called_once()
            mock_buffer.assert_called_once()
            self.assertEqual(manager._moe_layer_indices, [2])
            self.assertIs(manager._weight_manager, fake_weight_manager)
            self.assertEqual(
                set(model.experts.bound_weights.keys()), {"w13_weight", "w2_weight"}
            )

            manager.cleanup()
            fake_weight_manager.release.assert_called_once()
            self.assertIsNone(manager._weight_manager)
            self.assertIsNone(manager.layout)
            self.assertEqual(manager._moe_layer_indices, [])

    def test_all_dense_pp_model_raises_runtime_error(self):
        parallel = _fake_parallel(pp_size=2, pp_rank=0)
        model = _DenseOnlyStageModel()

        def fake_all_gather(output_list, obj, group=None):
            self.assertIs(group, parallel.pp_group.cpu_group)
            self.assertFalse(obj)
            output_list[:] = [False, False]

        with (
            patch.object(dwdp_manager_mod, "get_parallel", return_value=parallel),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(
                dwdp_manager_mod.dist,
                "all_gather_object",
                side_effect=fake_all_gather,
            ) as mock_all_gather,
        ):
            manager = DwdpManager(server_args=MagicMock())
            with self.assertRaisesRegex(
                RuntimeError, "DWDP is enabled but no FusedMoE layers were found"
            ):
                manager.setup(model)
            mock_all_gather.assert_called_once()

    def test_single_stage_without_moe_raises_without_all_gather(self):
        parallel = _fake_parallel(pp_size=1, pp_rank=0)
        model = _DenseOnlyStageModel()

        with (
            patch.object(dwdp_manager_mod, "get_parallel", return_value=parallel),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(dwdp_manager_mod.dist, "all_gather_object") as mock_all_gather,
        ):
            manager = DwdpManager(server_args=MagicMock())
            with self.assertRaisesRegex(
                RuntimeError, "DWDP is enabled but no FusedMoE layers were found"
            ):
                manager.setup(model)
            mock_all_gather.assert_not_called()


if __name__ == "__main__":
    unittest.main()
