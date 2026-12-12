"""CPU unit tests for host-backed routed expert placement and guards."""

from __future__ import annotations

import sys
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.overrides import TorchFunctionMode
from transformers import PretrainedConfig

from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.environ import envs
from sglang.srt.layers import moe as moe_mod
from sglang.srt.layers.moe.host_backed_experts import (
    _MIN_FREE_GPU_FRACTION,
    host_backed_empty,
    host_backed_like,
)
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.quantization import (
    fp4_utils,
)
from sglang.srt.layers.quantization import fp8 as fp8_mod
from sglang.srt.layers.quantization import (
    fp8_utils,
)
from sglang.srt.layers.quantization import unquant as unquant_mod
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.layers.quantization.mxfp4 import _UE8M0_ONE, Mxfp4Config
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models import ergo as emod
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.weight_cache import daemon as daemon_mod
from sglang.srt.weight_cache.daemon import WeightCacheDaemon
from sglang.srt.weight_cache.ipc_loader import WeightCacheModelLoader
from sglang.srt.weight_cache.protocol import (
    UnsupportedQuantForIPCError,
    check_ipc_quant_support,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _SimulatedCudaTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, base: torch.Tensor):
        return torch.Tensor._make_subclass(cls, base, require_grad=False)

    @property
    def is_cuda(self) -> bool:
        return True

    @property
    def device(self) -> torch.device:
        return torch.device("cuda:0")


class _SimCudaAllocator(TorchFunctionMode):
    """Intercept CUDA tensor constructors on CPU-only hosts and record allocations."""

    def __init__(self) -> None:
        self.gpu_allocations: list[tuple[tuple[int, ...], torch.dtype]] = []
        self.pinned_cpu_bytes: list[int] = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else dict(kwargs)
        if func in (torch.empty, torch.zeros, torch.full):
            dev = kwargs.get("device")
            resolved = torch.get_default_device() if dev is None else torch.device(dev)
            if resolved.type == "cuda":
                if func is torch.full:
                    shape = tuple(args[0])
                elif len(args) == 1 and isinstance(args[0], (tuple, list)):
                    shape = tuple(args[0])
                else:
                    shape = tuple(args)
                dtype = kwargs.get("dtype") or torch.get_default_dtype()
                self.gpu_allocations.append((shape, dtype))
                kwargs["device"] = "cpu"
                return _SimulatedCudaTensor(func(*args, **kwargs))
            if func is torch.empty and kwargs.get("pin_memory"):
                size = args[0]
                self.pinned_cpu_bytes.append(
                    int(size[0] if isinstance(size, (tuple, list)) else size)
                )
                kwargs["pin_memory"] = False
                return func(*args, **kwargs)
        return func(*args, **kwargs)


def _small_ergo_config() -> ErgoConfig:
    return ErgoConfig(
        num_hidden_layers=4,
        num_dense_blocks=1,
        num_experts=4,
        num_experts_per_tok=2,
        hidden_size=64,
        intermediate_size=128,
        first_dense_intermediate_size=128,
        moe_intermediate_size=64,
        shared_intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )


def _runtime_ctx(ep_rank: int = 1, ep_size: int = 2):
    stack = ExitStack()
    stack.enter_context(
        get_context().override_server_args(
            tp_size=ep_size,
            ep_size=ep_size,
            moe_runner_backend="deep_gemm",
            moe_a2a_backend="none",
        )
    )
    stack.enter_context(
        get_parallel().override(
            tp_rank=ep_rank,
            tp_size=ep_size,
            attn_tp_rank=ep_rank,
            attn_tp_size=ep_size,
            moe_tp_rank=0,
            moe_tp_size=1,
            moe_ep_rank=ep_rank,
            moe_ep_size=ep_size,
            ep_join_rank_offset=0,
        )
    )
    return stack


def _moe_stub_patches() -> ExitStack:
    stack = ExitStack()
    stack.enter_context(
        patch.object(
            emod, "get_moe_runner_backend", return_value=MoeRunnerBackend.DEEP_GEMM
        )
    )
    stack.enter_context(
        patch.object(emod, "get_moe_a2a_backend", return_value=MoeA2ABackend.NONE)
    )
    stack.enter_context(
        patch(
            "sglang.srt.layers.moe.fused_moe_triton.layer.create_moe_dispatcher",
            return_value=SimpleNamespace(),
        )
    )
    for target in (
        "sglang.srt.layers.quantization.unquant.UnquantizedFusedMoEMethod.create_moe_runner",
        "sglang.srt.layers.quantization.fp8.Fp8MoEMethod.create_moe_runner",
        "sglang.srt.layers.quantization.mxfp4.Mxfp4MoEMethod.create_moe_runner",
    ):
        stack.enter_context(
            patch(target, lambda self, layer, cfg: setattr(self, "runner", None))
        )
    stack.enter_context(
        patch.object(
            emod._lin, "ColumnParallelLinear", lambda *a, **k: torch.nn.Identity()
        )
    )
    stack.enter_context(
        patch.object(
            emod._lin, "RowParallelLinear", lambda *a, **k: torch.nn.Identity()
        )
    )
    stack.enter_context(patch.object(emod, "TopK", lambda **k: torch.nn.Identity()))
    return stack


@pytest.mark.parametrize("mode", ["bf16", "mxfp8_static", "mxfp8_online", "mxfp4"])
def test_host_backed_fused_moe_init_never_allocates_gpu_expert_weights(mode: str):
    """Host-backed FusedMoE allocates w13/w2 directly in pinned RAM, never in HBM."""
    if mode == "bf16":
        qcfg = None
        expected_w_dtype = torch.bfloat16
        expected_shape = (2, 64, 64)
    elif mode == "mxfp8_static":
        qcfg = Fp8Config(is_checkpoint_fp8_serialized=True, use_mxfp8=True)
        expected_w_dtype = torch.float8_e4m3fn
        expected_shape = (2, 64, 64)
    elif mode == "mxfp8_online":
        qcfg = Fp8Config(is_checkpoint_fp8_serialized=False, use_mxfp8=True)
        expected_w_dtype = torch.float8_e4m3fn
        expected_shape = (2, 64, 64)
    else:
        qcfg = Mxfp4Config(is_checkpoint_mxfp4_serialized=True)
        expected_w_dtype = torch.uint8
        expected_shape = (2, 64, 32)

    cfg = _small_ergo_config()
    total_bytes = 160 * 2**30

    def _sim_as_tensor(owner):
        return _SimulatedCudaTensor(owner.host.view(torch.uint8).reshape(-1))

    # Host-backed path: zero GPU allocations of the expert weight stacks.
    host_alloc = _SimCudaAllocator()
    with (
        _runtime_ctx(ep_rank=1, ep_size=2),
        _moe_stub_patches(),
        envs.SGLANG_ERGO_GPU_EXPERT_LAYERS.override(0),
        patch("torch.cuda.mem_get_info", return_value=(total_bytes // 2, total_bytes)),
        patch("torch.cuda.device", side_effect=lambda _d: nullcontext()),
        patch("torch.as_tensor", side_effect=_sim_as_tensor),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda:0"),
        host_alloc,
    ):
        ff_host = emod.ErgoMoEFeedForward(cfg, lid=2, qcfg=qcfg, prefix="layers.2")

    assert (expected_shape, expected_w_dtype) not in host_alloc.gpu_allocations
    assert len(host_alloc.pinned_cpu_bytes) == 2
    assert ff_host.experts._has_host_backed_weights is True
    assert ff_host.experts.w13_weight.shape == expected_shape
    assert ff_host.experts.w2_weight.shape == expected_shape
    assert ff_host.experts.w13_weight.dtype == expected_w_dtype
    assert ff_host.experts.w2_weight.dtype == expected_w_dtype
    assert ff_host.experts.w13_weight.is_cuda and ff_host.experts.w2_weight.is_cuda
    assert (
        ff_host.experts.w13_weight.data_ptr()
        == ff_host.host_expert_weights["up_proj"].data_ptr()
    )
    assert (
        ff_host.experts.w2_weight.data_ptr()
        == ff_host.host_expert_weights["down_proj"].data_ptr()
    )
    if mode == "mxfp4":
        assert torch.all(ff_host.host_expert_weights["up_proj"] == 0)
        assert torch.all(ff_host.host_expert_weights["down_proj"] == 0)
        assert torch.all(ff_host.experts.w13_weight_scale == _UE8M0_ONE)
        assert ff_host.experts.w13_weight_scale.is_cuda
    elif mode in ("mxfp8_static", "mxfp8_online"):
        assert ff_host.experts.w13_weight_scale_inv.is_cuda
        assert ff_host.experts.w2_weight_scale_inv.is_cuda

    # Default (non-host-backed) path still allocates both stacks on GPU.
    gpu_alloc = _SimCudaAllocator()
    with (
        _runtime_ctx(ep_rank=1, ep_size=2),
        _moe_stub_patches(),
        envs.SGLANG_ERGO_GPU_EXPERT_LAYERS.override(None),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda:0"),
        gpu_alloc,
    ):
        ff_gpu = emod.ErgoMoEFeedForward(cfg, lid=2, qcfg=qcfg, prefix="layers.2")

    assert gpu_alloc.gpu_allocations.count((expected_shape, expected_w_dtype)) == 2
    assert gpu_alloc.pinned_cpu_bytes == []
    assert ff_gpu.experts._has_host_backed_weights is False
    assert ff_gpu.host_expert_weights == {}


def test_host_backed_rejects_mxfp8_block_convert():
    """MXFP8 block conversion replaces mapped Parameters and must be rejected upfront."""
    cfg = _small_ergo_config()
    mxfp8_default = Fp8Config(is_checkpoint_fp8_serialized=True, use_mxfp8=True)
    mxfp8_forced = Fp8Config(is_checkpoint_fp8_serialized=True, use_mxfp8=True)
    mxfp8_forced.convert_mxfp8_to_block_fp8 = True
    mxfp8_disabled = Fp8Config(is_checkpoint_fp8_serialized=True, use_mxfp8=True)
    mxfp8_disabled.convert_mxfp8_to_block_fp8 = False

    with (
        _runtime_ctx(ep_rank=2, ep_size=4),
        patch.object(
            emod, "get_moe_runner_backend", return_value=MoeRunnerBackend.DEEP_GEMM
        ),
        patch.object(emod, "get_moe_a2a_backend", return_value=MoeA2ABackend.DEEPEP_V2),
    ):
        # Global SGLANG_FORCE_MXFP8_BLOCK_CONVERT=1 rejects before layer allocation.
        with (
            patch.object(fp8_mod, "_mxfp8_to_block_fp8_required", True),
            envs.SGLANG_ERGO_GPU_EXPERT_LAYERS.override(0),
            patch.object(
                emod,
                "ErgoBlock",
                side_effect=AssertionError("must fail before constructing layers"),
            ),
        ):
            assert Fp8MoEMethod.will_convert_mxfp8_to_block(mxfp8_default) is True
            assert Fp8MoEMethod(mxfp8_default).convert_mxfp8_to_block is True
            with pytest.raises(
                ValueError, match=r"rank=2, layer=1.*SGLANG_FORCE_MXFP8_BLOCK_CONVERT"
            ):
                emod.ErgoModel(cfg, qcfg=mxfp8_default)

            # Explicit per-config opt-out matches Fp8MoEMethod and remains allowed.
            assert Fp8MoEMethod.will_convert_mxfp8_to_block(mxfp8_disabled) is False
            assert Fp8MoEMethod(mxfp8_disabled).convert_mxfp8_to_block is False
            emod._validate_host_backed_experts(mxfp8_disabled, layer_id=1)

        # Per-config convert_mxfp8_to_block_fp8=True is also rejected upfront.
        with patch.object(fp8_mod, "_mxfp8_to_block_fp8_required", False):
            assert Fp8MoEMethod.will_convert_mxfp8_to_block(mxfp8_forced) is True
            assert Fp8MoEMethod(mxfp8_forced).convert_mxfp8_to_block is True
            with pytest.raises(
                ValueError, match=r"rank=2, layer=3.*SGLANG_FORCE_MXFP8_BLOCK_CONVERT"
            ):
                emod._validate_host_backed_experts(mxfp8_forced, layer_id=3)


def _make_ipc_model_config(hf_config):
    return SimpleNamespace(hf_config=hf_config, quantization=None)


def _run_daemon_ipc_check(model_config, post_check_sentinel: type[BaseException]):
    platform = SimpleNamespace(
        device_type="cuda",
        is_cuda_alike=lambda: True,
        is_npu=lambda: False,
        get_device=lambda gpu_id: torch.device("cpu"),
        set_device=lambda _dev: None,
        get_device_uuid=lambda _gpu_id: "cpu-test-uuid",
    )
    with (
        get_context().override_server_args(model_path="dummy") as server_args,
        patch.object(daemon_mod, "current_platform", platform),
        patch.object(daemon_mod, "publish"),
        patch.object(
            daemon_mod,
            "create_daemon_transport_backend",
            return_value=SimpleNamespace(),
        ),
        patch.object(
            daemon_mod,
            "check_hip_vmm_support",
            side_effect=post_check_sentinel,
        ),
        patch.object(WeightCacheDaemon, "_assert_ipc_compatible_allocator"),
        patch.object(torch, "set_num_threads"),
        patch.object(moe_mod, "initialize_moe_config"),
        patch.object(fp8_utils, "initialize_fp8_gemm_config"),
        patch.object(fp4_utils, "initialize_fp4_gemm_config"),
        patch.object(unquant_mod, "initialize_bf16_gemm_config"),
        patch.object(ModelConfig, "from_server_args", return_value=model_config),
    ):
        daemon = WeightCacheDaemon(server_args, gpu_id=0, tp_rank=0, pp_rank=0)
        daemon.load()


def test_host_backed_meta_device_and_weight_cache_rejection():
    """Weight-cache IPC rejects host-backed Ergo only; meta-device init skips CUDA queries."""
    ergo_63_routed = ErgoConfig(
        num_hidden_layers=64,
        num_dense_blocks=1,
        num_experts=128,
        architectures=["ErgoForCausalLM"],
    )
    ergo_dense = ErgoConfig(
        num_hidden_layers=16,
        num_dense_blocks=16,
        num_experts=0,
        architectures=["ErgoForCausalLM"],
    )
    non_ergo = PretrainedConfig(
        model_type="llama",
        architectures=["LlamaForCausalLM"],
        num_hidden_layers=64,
    )
    ergo_63_cfg = _make_ipc_model_config(ergo_63_routed)
    ergo_dense_cfg = _make_ipc_model_config(ergo_dense)
    non_ergo_cfg = _make_ipc_model_config(non_ergo)

    for val in (-1, 0, 60, 62):
        with envs.SGLANG_ERGO_GPU_EXPERT_LAYERS.override(val):
            for where in ("daemon", "client"):
                with pytest.raises(
                    UnsupportedQuantForIPCError,
                    match="SGLANG_ERGO_GPU_EXPERT_LAYERS",
                ):
                    check_ipc_quant_support(
                        "", None, where=where, model_config=ergo_63_cfg
                    )
                with pytest.raises(
                    UnsupportedQuantForIPCError,
                    match="SGLANG_ERGO_GPU_EXPERT_LAYERS",
                ):
                    check_ipc_quant_support("", None, where=where)

    for val in (63, 64, None):
        with envs.SGLANG_ERGO_GPU_EXPERT_LAYERS.override(val):
            assert not any(
                emod._keeps_experts_in_host_memory(ergo_63_routed, lid)
                for lid in range(
                    ergo_63_routed.num_dense_blocks,
                    ergo_63_routed.num_hidden_layers,
                )
            )
            for where in ("daemon", "client"):
                check_ipc_quant_support("", None, where=where, model_config=ergo_63_cfg)

    with envs.SGLANG_ERGO_GPU_EXPERT_LAYERS.override(0):
        for cfg in (ergo_dense_cfg, non_ergo_cfg):
            for where in ("daemon", "client"):
                check_ipc_quant_support("", None, where=where, model_config=cfg)

    class _ReachedPostCheck(Exception):
        pass

    loader = WeightCacheModelLoader(LoadConfig())
    for val in (0, 62):
        with (
            envs.SGLANG_ERGO_GPU_EXPERT_LAYERS.override(val),
            patch.object(
                loader,
                "_fetch_from_cache",
                side_effect=AssertionError("must reject before contacting daemon"),
            ),
            pytest.raises(
                UnsupportedQuantForIPCError, match="SGLANG_ERGO_GPU_EXPERT_LAYERS"
            ),
        ):
            loader.load_model(model_config=ergo_63_cfg, device_config=SimpleNamespace())
        with (
            envs.SGLANG_ERGO_GPU_EXPERT_LAYERS.override(val),
            pytest.raises(
                UnsupportedQuantForIPCError, match="SGLANG_ERGO_GPU_EXPERT_LAYERS"
            ),
        ):
            _run_daemon_ipc_check(ergo_63_cfg, _ReachedPostCheck)

    for cfg, val in (
        (ergo_63_cfg, 63),
        (ergo_63_cfg, 64),
        (ergo_63_cfg, None),
        (ergo_dense_cfg, 0),
        (non_ergo_cfg, 0),
    ):
        with (
            envs.SGLANG_ERGO_GPU_EXPERT_LAYERS.override(val),
            patch.object(
                loader,
                "_fetch_from_cache",
                side_effect=_ReachedPostCheck,
            ),
            pytest.raises(_ReachedPostCheck),
        ):
            loader.load_model(model_config=cfg, device_config=SimpleNamespace())
        with (
            envs.SGLANG_ERGO_GPU_EXPERT_LAYERS.override(val),
            pytest.raises(_ReachedPostCheck),
        ):
            _run_daemon_ipc_check(cfg, _ReachedPostCheck)

    # Meta-device construction (e.g. PreshardedModelLoader structural signatures)
    # must not call torch.cuda.mem_get_info or allocate pinned CPU memory.
    cfg = _small_ergo_config()
    for qcfg in (
        None,
        Fp8Config(is_checkpoint_fp8_serialized=True, use_mxfp8=True),
        Mxfp4Config(is_checkpoint_mxfp4_serialized=True),
    ):
        with (
            _runtime_ctx(ep_rank=0, ep_size=2),
            _moe_stub_patches(),
            envs.SGLANG_ERGO_GPU_EXPERT_LAYERS.override(0),
            patch(
                "torch.cuda.mem_get_info",
                side_effect=AssertionError("meta init must not query CUDA memory"),
            ),
            torch.device("meta"),
        ):
            ff = emod.ErgoMoEFeedForward(cfg, lid=2, qcfg=qcfg, prefix="layers.2")

        assert ff.experts.w13_weight.device.type == "meta"
        assert ff.experts.w2_weight.device.type == "meta"
        assert ff.experts._has_host_backed_weights is False
        assert ff.host_expert_weights == {}


def test_host_backed_error_context_for_non_cuda_and_mem_query():
    """Non-CUDA targets, mem_get_info errors, and low headroom carry full context."""
    ctx = "rank=3, layer=7, stack=w13_weight"

    for dev in ("cpu", "meta"):
        sample = torch.empty((2, 4, 8), dtype=torch.bfloat16, device=dev)
        with (
            patch(
                "torch.cuda.mem_get_info",
                side_effect=AssertionError("must reject non-CUDA before mem_get_info"),
            ),
            pytest.raises(ValueError, match=rf"{ctx}.*device={dev}.*128 bytes"),
        ):
            host_backed_like(sample, context=ctx)

    with (
        patch("torch.cuda.mem_get_info", side_effect=RuntimeError("driver busy")),
        pytest.raises(
            RuntimeError, match=rf"{ctx}.*device=cuda:0.*128 bytes.*driver busy"
        ),
    ):
        host_backed_empty((2, 4, 8), dtype=torch.bfloat16, device="cuda:0", context=ctx)

    total = 160 * 2**30
    low_free = int(total * _MIN_FREE_GPU_FRACTION) - 1
    with (
        patch("torch.cuda.mem_get_info", return_value=(low_free, total)),
        pytest.raises(RuntimeError, match=rf"{ctx}.*device=cuda:0.*headroom"),
    ):
        host_backed_empty((2, 4, 8), dtype=torch.bfloat16, device="cuda:0", context=ctx)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
