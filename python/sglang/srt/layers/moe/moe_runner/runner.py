from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Optional

from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.base import (
    DispatchMoeRunnerCore,
    FusedOpPool,
    MoeRunnerConfig,
    PermuteMethodPool,
)
from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmRunnerCore
from sglang.srt.layers.moe.moe_runner.triton import TritonRunnerCore, TritonRunnerInput
from sglang.srt.layers.moe.utils import (
    MoeRunnerBackendLike,
    get_moe_a2a_backend,
    get_moe_ascend_ops_config,
    get_moe_runner_backend,
    register_moe_runner_backend_name,
    resolve_moe_runner_backend,
)
from sglang.srt.utils import is_sail

if TYPE_CHECKING:
    from sglang.srt.batch_overlap.single_batch_overlap import DownGemmOverlapArgs
    from sglang.srt.layers.moe.moe_runner.base import MoeQuantInfo
    from sglang.srt.layers.moe.token_dispatcher.base import CombineInput, DispatchOutput
    from sglang.srt.lora.lora_moe_runners import LoRAHooks

logger = logging.getLogger(__name__)

_CUSTOM_RUNNER_CORE_FACTORIES: dict[
    str, Callable[[MoeRunnerConfig], DispatchMoeRunnerCore]
] = {}


def register_moe_runner_core(
    backend_name: str,
    factory: Callable[[MoeRunnerConfig], DispatchMoeRunnerCore],
) -> None:
    """Register a runner-core factory for a new or built-in backend name."""

    if backend_name in _CUSTOM_RUNNER_CORE_FACTORIES:
        raise ValueError(f"Runner core for {backend_name!r} is already registered")
    try:
        resolve_moe_runner_backend(backend_name)
    except ValueError:
        register_moe_runner_backend_name(backend_name)
    _CUSTOM_RUNNER_CORE_FACTORIES[backend_name] = factory


class MoeRunner:
    def __init__(
        self,
        runner_backend: MoeRunnerBackendLike,
        config: MoeRunnerConfig,
        lora_enabled: bool = False,
    ):
        self.runner_backend = runner_backend
        self.config = config
        self.lora_enabled = lora_enabled

        if config.silu_mul_keep_fp32 and not runner_backend.is_deep_gemm():
            raise ValueError(
                "silu_mul_keep_fp32 is currently supported only by deep_gemm, "
                f"got {runner_backend.value}"
            )

        # --moe-runner-backend hpc_ops makes the standard dispatcher keep
        # global expert ids (skip_local_expert_mapping), so every MoE layer
        # must actually run the hpc_ops runner. A quant method that falls
        # back to another runner here (e.g. an unquantized MoE never enters
        # the FP8 path) would consume global ids as local ones and misroute
        # tokens under EP>1, so fail loudly at startup instead.
        if get_moe_runner_backend().is_hpc_ops() and not runner_backend.is_hpc_ops():
            raise ValueError(
                "--moe-runner-backend hpc_ops was requested, but this MoE "
                f"layer's quantization method selected the "
                f"'{runner_backend.value}' runner (hpc_ops supports FP8 "
                "blockwise / per-tensor MoE on SM90, and SM120 W8A8 / W4A8 "
                "via fuse_moe_mxfp8). Remove --moe-runner-backend hpc_ops "
                "for this model."
            )

        # An explicit cuTile request must reach the supported quantization
        # scheme; silently selecting another per-layer runner hides a mismatch.
        if (
            get_moe_runner_backend().is_flashinfer_cutile()
            and not runner_backend.is_flashinfer_cutile()
        ):
            raise ValueError(
                "--moe-runner-backend flashinfer_cutile was requested, but this "
                f"MoE layer selected the '{runner_backend.value}' runner. "
                "FlashInfer cuTile currently supports MiniMax-M3.1 NVFP4 experts only."
            )

        a2a_backend = get_moe_a2a_backend()
        if a2a_backend.is_deepep_v2() and not runner_backend.is_deep_gemm():
            raise ValueError(
                "--moe-a2a-backend deepep_v2 requires the deep_gemm MoE runner, "
                f"but this MoE layer's quantization method selected the "
                f"'{runner_backend.value}' runner. deepep_v2 dispatches into "
                "the deep_gemm grouped-GEMM layout (FP8 activations plus "
                "scales, or BF16 activations for unquantized experts); use an "
                "FP8 blockwise-quantized or BF16 checkpoint, or "
                "--moe-a2a-backend deepep."
            )

        if (
            a2a_backend.is_ascend_fuseep()
            or (
                a2a_backend.is_ascend_ops()
                and get_moe_ascend_ops_config().uses_fused_op
            )
        ) and envs.SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT.get():
            from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
                NPUW4A8Int8MoEMethod,
                NPUW8A8Int8MoEMethod,
            )

            if isinstance(
                getattr(config.layer, "w13_kernel", None),
                (NPUW4A8Int8MoEMethod, NPUW8A8Int8MoEMethod),
            ):
                backend = (
                    "ascend_fuseep"
                    if a2a_backend.is_ascend_fuseep()
                    else "ascend_ops fused_op (MegaMoE)"
                )
                raise RuntimeError(
                    "SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT=1 is incompatible "
                    f"with {backend}, which executes its own expert GEMMs"
                )

        self.fused_func = None
        # Platform whose permute overrides apply on lookup; None uses the shared
        # entries in PermuteMethodPool.
        self.permute_platform: Optional[str] = None

        if custom_factory := _CUSTOM_RUNNER_CORE_FACTORIES.get(runner_backend.value):
            self.runner_core = custom_factory(config)
        elif runner_backend.is_triton():
            self.runner_core = TritonRunnerCore(config)
        elif runner_backend.is_ascend():
            from sglang.srt.layers.moe.moe_runner.ascend import AscendRunnerCore

            self.runner_core = AscendRunnerCore(config)
        elif runner_backend.is_deep_gemm():
            if is_sail():
                # SAIL's EP kernels live in a subclass so that the shared
                # DeepGEMM runner stays free of them.
                # Importing deepgemm_moe registers the TP fused funcs (e.g.
                # ("none", "deep_gemm")) against the shared runner. Do it here,
                # where the runner is built, rather than in a launcher-only
                # platform hook, so spawn TP workers get the same registrations
                # as the launcher process.
                import sglang.srt.hardware_backend.sail.moe.deepgemm_moe  # noqa: F401
                from sglang.srt.hardware_backend.sail.moe.deepgemm_ep import (
                    SailDeepGemmEpRunnerCore,
                )

                # Importing the permute module registers SAIL's pre-permute
                # overrides for the DeepEP dispatch formats.
                from sglang.srt.hardware_backend.sail.moe.permute import (
                    PERMUTE_PLATFORM as SAIL_PERMUTE_PLATFORM,
                )

                self.runner_core = SailDeepGemmEpRunnerCore(config)
                self.permute_platform = SAIL_PERMUTE_PLATFORM
            else:
                self.runner_core = DeepGemmRunnerCore(config)
        elif runner_backend.is_humming():
            from sglang.srt.layers.moe.moe_runner.humming import HummingRunnerCore

            self.runner_core = HummingRunnerCore(config)
        elif runner_backend.is_aiter():
            from sglang.srt.layers.moe.moe_runner.aiter import AiterRunnerCore

            self.runner_core = AiterRunnerCore(config)
        elif runner_backend.is_marlin():
            if lora_enabled:
                from sglang.srt.lora.lora_moe_runner_marlin import MarlinLoraRunnerCore

                self.runner_core = MarlinLoraRunnerCore(config)
            else:
                self.runner_core = None  # Marlin only supports fused path
        elif (
            runner_backend.is_flashinfer_trtllm()
            or runner_backend.is_flashinfer_trtllm_routed()
            or runner_backend.is_flashinfer_cutedsl()
        ):
            self.runner_core = None  # Fused path only.
        elif runner_backend.is_flashinfer_cutlass():
            from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
                FlashInferCutlassRunnerCore,
            )

            self.runner_core = FlashInferCutlassRunnerCore(config)
        elif runner_backend.is_flashinfer_batch_invariant():
            if lora_enabled:
                raise NotImplementedError(
                    "FlashInfer batch-invariant MoE does not support LoRA on MoE experts."
                )
            from sglang.srt.layers.moe.moe_runner.flashinfer_batch_invariant import (
                FlashInferBatchInvariantRunnerCore,
            )

            self.runner_core = FlashInferBatchInvariantRunnerCore(config)
        elif runner_backend.is_flashinfer_cutile():
            if lora_enabled:
                raise ValueError("FlashInfer cuTile does not support LoRA")
            from sglang.srt.layers.moe.moe_runner.flashinfer_cutile import (
                FlashInferCuTileRunnerCore,
            )

            self.runner_core = FlashInferCuTileRunnerCore(config)
        elif runner_backend.is_flashinfer_mxfp4():
            self.runner_core = None  # FlashInfer MXFP4 only supports fused path
            # Import flashinfer_cutlass here (not at module top, to avoid a circular
            # import) to register the flashinfer_mxfp4 fused func before the pool lookup.
            from sglang.srt.layers.moe.moe_runner import (  # noqa: F401
                flashinfer_cutlass,
            )
        elif runner_backend.is_flashinfer_prims_ts():
            self.runner_core = None
            from sglang.srt.layers.moe.moe_runner import (  # noqa: F401
                flashinfer_prims_ts,
            )
        elif runner_backend.is_flashinfer_megamoe():
            if lora_enabled:
                raise NotImplementedError(
                    "FlashInfer MegaMOE does not support LoRA because it requires a fused path."
                )
            self.runner_core = None  # FlashInfer MegaMOE only supports fused path
            import sglang.srt.layers.moe.flashinfer_megamoe  # noqa: F401
        elif runner_backend.is_cutlass():
            self.runner_core = None  # CUTLASS uses the direct cutlass_moe_fp4 path
        elif runner_backend.is_hpc_ops():
            import torch

            from sglang.srt.layers.moe.moe_runner.hpc_ops import (
                has_hpc_ops_sm120_moe,
                is_hpc_ops_sm120,
            )

            major, minor = torch.cuda.get_device_capability()
            if major != 9 and not (is_hpc_ops_sm120() and has_hpc_ops_sm120_moe()):
                raise ValueError(
                    "--moe-runner-backend hpc_ops requires an SM90 (Hopper) "
                    "GPU, or SM120 with HPC-Ops fuse_moe_mxfp8, got "
                    f"sm{major}{minor}."
                )
            self.runner_core = None  # HPC-Ops only supports the fused path
            # Import here (not at module top, to avoid a circular import) to
            # register the hpc_ops fused func before the pool lookup.
            from sglang.srt.layers.moe.moe_runner import hpc_ops  # noqa: F401
        elif runner_backend.is_mlu():
            # MLU adapters reach TopK, which needs the MoE package exports.
            # Defer until package initialization is complete.
            from sglang.srt.layers.moe.moe_runner.mlu import MLURunnerCore

            self.runner_core = MLURunnerCore(config)
        else:
            raise NotImplementedError(f"Unsupported runner backend: {runner_backend}")

        # Skip fused func if LoRA is enabled (LoRA requires non-fused path)
        if not lora_enabled:
            a2a_backend_name = a2a_backend.value
            runner_backend_name = runner_backend.value

            # TODO(cwan): add a server argument to disable fused func
            self.fused_func = FusedOpPool.get_fused_func(
                a2a_backend_name, runner_backend_name
            )

            if self.runner_core is None and self.fused_func is None:
                raise NotImplementedError(
                    f"Runner backend {runner_backend} requires a fused func for a2a backend "
                    f"{a2a_backend_name}, but none is registered."
                )

        self.down_gemm_overlap_args: Optional[DownGemmOverlapArgs] = None
        self.meta_overlap_args: Optional[dict] = None

        SGLANG_CI_DISABLE_MOE_FUSED_FUNC = os.environ.get(
            "SGLANG_CI_DISABLE_MOE_FUSED_FUNC", "0"
        )
        if SGLANG_CI_DISABLE_MOE_FUSED_FUNC == "1":
            logger.info(
                "SGLANG_CI_DISABLE_MOE_FUSED_FUNC is set to 1, disabling fused func"
            )
            self.fused_func = None

    def run(
        self, dispatch_output: DispatchOutput, quant_info: MoeQuantInfo, lora_info=None
    ) -> CombineInput:
        if self.fused_func is not None and not self.lora_enabled:
            return self.fused_func(dispatch_output, quant_info, self.config)

        assert self.runner_core is not None

        def _maybe_build_lora_hooks(
            _runner_input: DispatchOutput | TritonRunnerInput,
        ) -> Optional[LoRAHooks]:
            # Bail out before touching the runner input: LoRA is only wired up
            # for the Triton runner, so every other backend (deep_gemm,
            # triton_kernels, aiter, ascend, ...) gets here with LoRA disabled
            # and its runner input carries no topk_ids to read.
            if not self.lora_enabled or lora_info is None:
                return None

            from sglang.srt.layers.moe.token_dispatcher.base import DispatchOutput
            from sglang.srt.lora.lora_moe_runners import build_lora_hooks

            if isinstance(_runner_input, DispatchOutput):
                hidden_states, topk_ids = (
                    _runner_input.hidden_states,
                    _runner_input.topk_output.topk_ids,
                )
            else:
                assert isinstance(_runner_input, TritonRunnerInput), type(_runner_input)
                hidden_states = _runner_input.hidden_states
                topk_ids = _runner_input.topk_ids
            return build_lora_hooks(
                hidden_states,
                lora_info,
                topk_ids,
            )

        # Runners that handle dispatch_output directly (e.g., MarlinRunnerCore)
        # bypass the pre-permute step and do their own alignment internally.
        if isinstance(self.runner_core, DispatchMoeRunnerCore):
            hooks = _maybe_build_lora_hooks(dispatch_output)
            return self.runner_core.run_from_dispatch(
                dispatch_output, quant_info, self.config, hooks=hooks
            )

        dispatch_format = dispatch_output.format.value
        runner_format = self.runner_core.runner_backend.value
        self.pre_permute_func = PermuteMethodPool.get_pre_permute(
            dispatch_format, runner_format, self.permute_platform
        )

        running_state = {}
        if self.down_gemm_overlap_args is not None:
            running_state["down_gemm_overlap_args"] = self.down_gemm_overlap_args
        if self.meta_overlap_args is not None:
            running_state["meta_overlap_args"] = self.meta_overlap_args

        runner_input = self.pre_permute_func(
            dispatch_output, quant_info, self.config, running_state
        )

        hooks = _maybe_build_lora_hooks(runner_input)

        runner_output = self.runner_core.run(
            runner_input, quant_info, running_state, hooks=hooks
        )
        runner_format = self.runner_core.runner_backend.value
        combine_format = dispatch_output.format.value
        self.post_permute_func = PermuteMethodPool.get_post_permute(
            runner_format, combine_format, self.permute_platform
        )
        combine_input = self.post_permute_func(
            runner_output, quant_info, self.config, running_state
        )

        return combine_input

    def set_overlap_args(
        self, down_gemm_overlap_args: DownGemmOverlapArgs, meta_overlap_args: dict
    ):
        self.down_gemm_overlap_args = down_gemm_overlap_args
        self.meta_overlap_args = meta_overlap_args

    def clear_overlap_args(self) -> None:
        self.down_gemm_overlap_args = None
        self.meta_overlap_args = None
