from functools import lru_cache
from typing import NamedTuple, Optional

import msgspec
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.elementwise.hc_triton import (
    hc_combine_norm,
    hc_combine_norm_supported,
    hc_mix_prefill,
    hc_mix_prefill_supported,
)
from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix, fused_hc_mix_supported
from sglang.kernels.ops.gemm.hc_mix_sm100 import (
    hc_mix_sm100,
    hc_mix_sm100_supported,
    hc_mix_sm100_weights_supported,
    pack_hc_down_inject_weight,
    pack_hc_up_interleaved_weight,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.layers.hc_mix_flydsl import (
    flydsl_hc_fused_available,
    flydsl_hc_mix_supported,
    flydsl_hc_mix_weights_supported,
    weight_cache_key,
)
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils import is_gfx95_supported, is_hip, is_npu
from sglang.srt.utils.aiter import use_aiter
from sglang.srt.utils.log_utils import print_info_once

_is_hip = is_hip()
_use_aiter = use_aiter()
_is_npu = is_npu()
# Past this the fused kernel's one-program-per-branch gate loses to the JIT
# combine plus a separate norm (41 vs 29 us at 2048 rows on MI355X).
_HIP_COMBINE_NORM_MAX_ROWS = 512
# From here the BLAS + fused-epilogue mix beats the torch.compile one on MI355X
# (87 vs 129 us at 4096 rows; 44 vs 39 us at 1024).
_HIP_PREFILL_MIX_MIN_ROWS = 2048


_DIRECT_WEIGHT_UPDATE_ERR = (
    "load_format='direct' does not refresh HyperConnection packed "
    "weights; update weights with the default load format."
)


def _is_deterministic_inference() -> bool:
    if is_batch_invariant_mode_enabled():
        return True
    try:
        return bool(get_exec().deterministic.enable_deterministic_inference)
    except ValueError:
        return False


class _SM120Gate(NamedTuple):
    """This stage's inject dots [rows, hc_count] fp32, from the fused SM120 mix."""

    dots: torch.Tensor

    def tensor_split(self, sections: int) -> list["_SM120Gate"]:
        """Row slices that follow the residual through attention-TP scatter."""
        return [_SM120Gate(dots) for dots in self.dots.tensor_split(sections)]


def _apply_sm120_gate(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    dots: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Combine with fused-mix gate dots: bf16(R + 2 * sigmoid(dots / hc) * y).

    The SM120 kernel takes contiguous BF16 operands; anything else (an FP32 or
    otherwise non-BF16 block output, a strided residual) uses the same math in torch.
    """
    if (
        block_output.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and residual.is_contiguous()
        and (out is None or out.is_contiguous())
    ):
        from sglang.kernels.ops.gemm.hc_boundary_sm120 import hc_boundary_apply_sm120

        return hc_boundary_apply_sm120(block_output.contiguous(), residual, dots, out)
    hc = dots.shape[-1]
    weight = 2 * torch.sigmoid(dots.float() / hc)
    combined = (
        residual.unflatten(-1, (hc, -1)).float()
        + weight.unsqueeze(-1) * block_output.float().unsqueeze(-2)
    ).flatten(-2)
    if out is None:
        return combined.to(residual.dtype)
    return out.copy_(combined)


class _PendingCombine(NamedTuple):
    """A combine deferred into the next stage's fused SM120 mix, which writes
    the combined streams into the placeholder handed out in its place."""

    block_output: torch.Tensor
    residual: torch.Tensor
    gate: _SM120Gate


@lru_cache(None)
def _hc_gate_stream(device: int) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


class _HcInjectLogits(NamedTuple):
    """FP32 inject logits [M, HC] from the accelerated mix, for the elementwise combine."""

    logits: torch.Tensor

    def tensor_split(self, sections: int, dim: int = 0):
        # Attn-TP residual slicing expects the same API as a Tensor.
        return tuple(
            type(self)(part) for part in self.logits.tensor_split(sections, dim=dim)
        )


class _HcCombineLogits(NamedTuple):
    """Prefill inject logits [M, HC] (normed . inject / HC) for the Triton combine."""

    logits: torch.Tensor

    def tensor_split(self, sections: int, dim: int = 0):
        return tuple(
            type(self)(part) for part in self.logits.tensor_split(sections, dim=dim)
        )


class HyperConnectionConfig(msgspec.Struct, frozen=True):
    hc_count: int = 4
    hidden_size: int = 64
    params_dtype: torch.dtype = torch.bfloat16
    mtp_hc: bool = False
    hc_lowrank: int = 16
    rms_norm_eps: float = 1e-6
    hc_per_branch_norm: bool = False


class GroupedGemmaRMSNorm(nn.Module):
    def __init__(
        self, hidden_size: int, eps: float = 1e-6, group_size: Optional[int] = None
    ):
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})"
            )
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps
        self.group_size = group_size
        self.weight.weight_loader = self._weight_loader
        # The JIT kernel requires group_size to be a multiple of 512; this is
        # init-static, so resolve it once here (device/dtype stay per-call).
        effective_group_size = group_size if group_size is not None else hidden_size
        self._jit_group_size = (
            effective_group_size if effective_group_size % 512 == 0 else None
        )

    def _weight_loader(self, param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _is_npu:
            from sgl_kernel_npu.operators.norm import (
                can_use_grouped_gemma_rmsnorm,
                grouped_gemma_rmsnorm,
            )

            if can_use_grouped_gemma_rmsnorm(x, self.weight, self.group_size):
                return grouped_gemma_rmsnorm(
                    x, self.weight, self.group_size, self.variance_epsilon
                )
        if (
            self._jit_group_size is not None
            and not _is_npu
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
                grouped_gemma_rmsnorm,
            )

            return grouped_gemma_rmsnorm(
                x, self.weight, self._jit_group_size, self.variance_epsilon
            )
        input_dtype = x.dtype
        x_float = x.float()
        if self.group_size is None:
            variance = x_float.pow(2).mean(dim=-1, keepdim=True)
            x_norm = x_float * torch.rsqrt(variance + self.variance_epsilon)
        else:
            x_grouped = x_float.reshape(
                *x_float.shape[:-1],
                x_float.shape[-1] // self.group_size,
                self.group_size,
            )
            variance = x_grouped.pow(2).mean(dim=-1, keepdim=True)
            x_norm = (
                x_grouped * torch.rsqrt(variance + self.variance_epsilon)
            ).flatten(-2)
        return (x_norm * (1.0 + self.weight.float())).to(input_dtype)


def _sm120_qwen_request_rows() -> int:
    from sglang.srt.layers.quantization.unquant import sm120_qwen_request_rows

    return sm120_qwen_request_rows()


class GatedResidual(nn.Module):
    def __init__(
        self,
        config: HyperConnectionConfig,
        use_mix: bool = True,
        use_combine: bool = True,
        role: Optional[str] = None,
    ):
        super().__init__()

        self.config = config
        self.hc_count = config.hc_count
        if config.mtp_hc and role is not None and "mtp" in role:
            self.hc_count = self.hc_count + 1
        self.hidden_size = config.hidden_size
        self.params_dtype = config.params_dtype

        norm_dim = (
            self.config.hidden_size * self.hc_count
            if self.config.hc_per_branch_norm
            else self.config.hidden_size
        )
        norm_group_size = (
            self.config.hidden_size if self.config.hc_per_branch_norm else None
        )
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_dim, eps=self.config.rms_norm_eps, group_size=norm_group_size
        )

        self._sm100_hc_weight_key = None
        self._sm100_w_down_packed = None
        self._sm100_w_up_interleaved = None
        self._sm100_mix_ok = False
        self._mix_up_weight_padded = None
        self._mix_up_weight_padded_key = None
        if use_mix:
            self.input_mix_weight_down = nn.Linear(
                self.hidden_size * self.hc_count,
                self.config.hc_lowrank,
                bias=False,
                dtype=config.params_dtype,
            )
            self.input_mix_weight_up = nn.Linear(
                self.config.hc_lowrank,
                self.hc_count * self.hidden_size,
                bias=False,
                dtype=config.params_dtype,
            )
            lowrank = self.config.hc_lowrank
            self._jit_mix_ok = (
                not _is_npu
                and torch.cuda.is_available()
                # The CuTe split-K pair is tcgen05 (sm_100 family) only.
                and torch.cuda.get_device_capability()[0] == 10
                and (self.hc_count * self.hidden_size) % 2048 == 0
                and self.hidden_size % 8 == 0
                and lowrank > 0
                and lowrank % 8 == 0
            )
            self._sm100_mix_ok = (
                self._jit_mix_ok
                and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
                and self.hc_count == 4
                and self.hidden_size > 0
                and self.hidden_size % 512 == 0
                and lowrank > 0
                and lowrank % 64 == 0
                and lowrank <= 320
            )
            self._sm120_mix_ok = (
                not _is_npu
                and torch.cuda.is_available()
                and torch.cuda.get_device_capability() == (12, 0)
                and self.hc_count == 4
                and self.hidden_size == 2048
                and lowrank == 256
                and config.hc_per_branch_norm
                and config.params_dtype == torch.bfloat16
            )
            # Resolved on the first mix(), once the weights are final.
            self._mix_flydsl_ok = None
            self._mix_flydsl_weights = None
            self._mix_flydsl_weight_key = None
        # Decode-sized accelerated HC sites: the norm and the inject GEMV fold into
        # the mix, which hands its combine the inject logits as gate partials.
        self._fused_hc_ok = (
            use_mix
            and envs.SGLANG_ROCM_OPT_QWEN4_FUSED_HC.get()
            and self.hc_count == 4
            and self.config.hc_per_branch_norm
            and _use_aiter
            and is_gfx95_supported()
            and flydsl_hc_fused_available()
        )
        if self._fused_hc_ok:
            from sglang.kernels.ops.gemm.hc_fused_flydsl import (
                hc_fused_shapes_supported,
            )

            self._fused_hc_ok = hc_fused_shapes_supported(
                self.hc_count * self.hidden_size, self.config.hc_lowrank
            )
        self._fused_hc_weights = None
        self._fused_hc_weight_key = None
        # Opt-in Gluon HC mix (SGLANG_ROCM_GFX950_HC). Kept behind a generic
        # "_opt_hc_*" name so the GatedResidual call sites stay architecture-light.
        self._opt_hc_ok = (
            use_mix
            and envs.SGLANG_ROCM_GFX950_HC.get()
            and self.hc_count == 4
            and self.config.hc_per_branch_norm
            and is_gfx95_supported()
        )
        self._opt_hc_proj = None
        self._opt_hc_proj_key = None
        # Packed projection is derived; in-place weight updates keep the same
        # storage address and do not bump inference-tensor versions, so reject
        # online updates while this cache is active (CUDA graphs retain it).
        self._derived_weight_cache_error = (
            (
                "Online weight updates are not supported while "
                "SGLANG_ROCM_GFX950_HC is enabled: the packed HC projection is "
                "cached for the Gluon mix. Restart with SGLANG_ROCM_GFX950_HC=0 "
                "to use online weight updates."
            )
            if self._opt_hc_ok
            else None
        )

        self._use_combine = use_combine
        self._gate_stream = None
        self._direct_weight_update_error: Optional[str] = None
        self._jit_combine_logits_ok = False
        if use_combine:
            self.block_inject_weight = nn.Linear(
                self.hidden_size * self.hc_count,
                self.hc_count,
                bias=False,
                dtype=config.params_dtype,
            )
            # hc_combine rejects other shapes; device and dtype are checked per call.
            self._jit_combine_ok = (
                self.hidden_size % 8 == 0
                and (self.hc_count * self.hidden_size) % 2048 == 0
            )
            self._jit_combine_logits_ok = (
                not _is_npu and not _is_hip and use_mix and self.hidden_size % 8 == 0
            )
            vecs = self.hc_count * self.hidden_size // 8
            self._split_combine_ok = (
                self._jit_combine_ok
                and vecs % (8 * 160) == 0
                and (self.hidden_size // 8) % (vecs // 8) == 0
            )
            if (
                self.hc_count == 4
                and self.hidden_size == 2560
                and config.hc_per_branch_norm
                and config.params_dtype == torch.bfloat16
                and torch.cuda.is_available()
                and torch.cuda.get_device_capability()[0] == 10
            ):
                # Create before graph capture; all layers on a device share it.
                self._gate_stream = _hc_gate_stream(torch.cuda.current_device())
        else:
            self.block_inject_weight = None

        def _mix_compute(
            hyper_input_normed: torch.Tensor,
            input_mix_weight_down: torch.Tensor,
            input_mix_weight_up: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            input_mix_weight = F.silu(
                F.linear(hyper_input_normed, input_mix_weight_down) / hc
            )
            input_mix_weight = F.linear(input_mix_weight, input_mix_weight_up)
            input_mix_weight = torch.sigmoid(input_mix_weight)
            input_mix_weight = input_mix_weight.unflatten(-1, (hc, hs))
            output = (
                input_mix_weight * hyper_input_normed.unflatten(-1, (hc, hs))
            ).mean(dim=-2)
            return output

        def _combine_compute(
            block_output: torch.Tensor,
            residual: torch.Tensor,
            normed_residual: torch.Tensor,
            block_inject_weight: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            R = residual.unflatten(-1, (hc, hs))
            block_inject_weight_out = 2 * torch.sigmoid(
                F.linear(normed_residual, block_inject_weight) / hc
            )
            injection = block_output.unsqueeze(-2) * block_inject_weight_out.unsqueeze(
                -1
            )
            return (R + injection).flatten(-2)

        # With PyTorch 2.10.0+cpu and torch_npu 2.10.0, multi-rank cached
        # restarts can fail in Inductor's timeout-extension helper with
        # "No backend type associated with device type npu".
        # Disable torch.compile on NPU; NPU graph capture remains unchanged.
        # TODO: Re-enable after both fresh-cache and cached-restart tests pass
        # on NPU with compatible dependencies.
        self._mix_compute = torch.compile(_mix_compute, disable=_is_npu)
        self._combine_compute = torch.compile(_combine_compute, disable=_is_npu)

    def _sm100_weight_cache_key(self):
        w_down = self.input_mix_weight_down.weight
        w_up = self.input_mix_weight_up.weight
        w_inject = (
            self.block_inject_weight.weight
            if self.block_inject_weight is not None
            else None
        )
        inject_key = (
            None
            if w_inject is None
            else (
                w_inject.data_ptr(),
                None if w_inject.is_inference() else w_inject._version,
            )
        )
        return (weight_cache_key(w_down, w_up), inject_key)

    def prepare_sm100_hc_weights(self, *, force: bool = False) -> bool:
        """Pre-pack or refresh SM100 HC weights in place (preserving data_ptr)."""
        if (
            _is_deterministic_inference()
            or not self._sm100_mix_ok
            or not hasattr(self, "input_mix_weight_down")
        ):
            return False
        w_down = self.input_mix_weight_down.weight
        w_up = self.input_mix_weight_up.weight
        w_inject = (
            self.block_inject_weight.weight
            if self.block_inject_weight is not None
            else None
        )
        if not hc_mix_sm100_weights_supported(
            w_down, w_up, w_inject, self.hc_count, self.hidden_size
        ):
            self._sm100_hc_weight_key = None
            return False
        key = self._sm100_weight_cache_key()
        ready = (
            self._sm100_w_down_packed is not None
            and self._sm100_w_up_interleaved is not None
        )
        if not force and ready and self._sm100_hc_weight_key == key:
            return True
        if torch.cuda.is_current_stream_capturing():
            return False
        # Allocate outside inference_mode so later in-place refreshes (e.g. RL
        # weight reload under no_grad or inference_mode) reuse the exact same data_ptr().
        with torch.inference_mode(False), torch.no_grad():
            self._sm100_w_down_packed = pack_hc_down_inject_weight(
                w_down, w_inject, out=self._sm100_w_down_packed
            )
            self._sm100_w_up_interleaved = pack_hc_up_interleaved_weight(
                w_up, self.hc_count, out=self._sm100_w_up_interleaved
            )
        self._sm100_hc_weight_key = key
        self._direct_weight_update_error = _DIRECT_WEIGHT_UPDATE_ERR
        return True

    def _get_sm100_hc_weights(self) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        if not self.prepare_sm100_hc_weights():
            return None
        return self._sm100_w_down_packed, self._sm100_w_up_interleaved

    def _get_mix_up_weight_padded(self, *, force_refresh: bool = False) -> torch.Tensor:
        from sglang.kernels.ops.gemm.hc_mix_splitk import permute_pad_up_weight

        w_up = self.input_mix_weight_up.weight
        key = weight_cache_key(w_up, w_up)
        if (
            not force_refresh
            and self._mix_up_weight_padded is not None
            and self._mix_up_weight_padded_key == key
        ):
            return self._mix_up_weight_padded
        if torch.cuda.is_current_stream_capturing():
            # Never return stale weights or mutate a cache referenced by earlier graphs.
            return permute_pad_up_weight(w_up, self.hc_count)
        with torch.inference_mode(False), torch.no_grad():
            self._mix_up_weight_padded = permute_pad_up_weight(
                w_up, self.hc_count, out=self._mix_up_weight_padded
            )
        self._mix_up_weight_padded_key = key
        self._direct_weight_update_error = _DIRECT_WEIGHT_UPDATE_ERR
        return self._mix_up_weight_padded

    def prepare_fused_weights(self, *, refresh_only: bool = False) -> None:
        """Allocate or refresh packed HC weights in place after weight load."""
        if _is_deterministic_inference() or (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        ):
            return
        if not refresh_only and self._sm100_mix_ok:
            packed = (
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                *(
                    (self.block_inject_weight.weight,)
                    if self.block_inject_weight is not None
                    else ()
                ),
            )
            if not all(w.is_cuda for w in packed):
                self._sm100_mix_ok = False
                print_info_once(
                    "Disabling SM100 tcgen05 hc_mix on CPU-offloaded "
                    "HyperConnection layers."
                )
        if getattr(self, "_jit_mix_ok", False) and hasattr(self, "input_mix_weight_up"):
            w_up = self.input_mix_weight_up.weight
            if (
                w_up.is_cuda
                and w_up.dtype in (torch.bfloat16, torch.float16)
                and (not refresh_only or self._mix_up_weight_padded is not None)
            ):
                self._get_mix_up_weight_padded(force_refresh=True)
            elif self._mix_up_weight_padded is not None:
                self._mix_up_weight_padded_key = None
        if not refresh_only or (
            self._sm100_w_down_packed is not None
            or self._sm100_w_up_interleaved is not None
        ):
            self.prepare_sm100_hc_weights(force=True)

    def _flydsl_mix_ok(self) -> bool:
        if self._mix_flydsl_ok is None:
            self._mix_flydsl_ok = flydsl_hc_mix_weights_supported(
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
            )
        return self._mix_flydsl_ok

    def _fused_weights(self):
        from sglang.kernels.ops.gemm.hc_fused_flydsl import HcFusedWeights

        down = self.input_mix_weight_down.weight
        up = self.input_mix_weight_up.weight
        norm = self.hc_norm.weight
        inject = self.block_inject_weight
        inject = None if inject is None else inject.weight
        # The norm and inject weights are folded into the packed copy as well.
        key = (
            weight_cache_key(down, up),
            weight_cache_key(norm, norm if inject is None else inject),
        )
        if self._fused_hc_weight_key != key:
            self._fused_hc_weights = HcFusedWeights(
                down=down,
                up=up,
                inject=inject,
                norm_weight=norm,
                eps=self.hc_norm.variance_epsilon,
            )
            self._fused_hc_weight_key = key
        return self._fused_hc_weights

    def prewarm_fused_hc(self) -> None:
        """Compile the fused HC kernels for every row count bucket before serving."""
        if not self._fused_hc_ok:
            return
        from sglang.kernels.ops.gemm.hc_fused_flydsl import prewarm_hc_fused

        with torch.no_grad():
            prewarm_hc_fused(
                weights=self._fused_weights(),
                k=self.hc_count * self.hidden_size,
                device=self.input_mix_weight_down.weight.device,
            )

    def _fused_mix(self, hyper_input: torch.Tensor, sumsq: Optional[torch.Tensor]):
        from sglang.kernels.ops.gemm.hc_fused_flydsl import hc_fused_mix

        mixed_input, inject_logits = hc_fused_mix(
            h=hyper_input, weights=self._fused_weights(), sumsq=sumsq
        )
        # The fused combine never reads the normed slot.
        return mixed_input, (hyper_input, hyper_input, inject_logits)

    def _sm120_boundary_mix(
        self, hyper_input: torch.Tensor, pending: Optional[_PendingCombine]
    ):
        """Fused SM120 mix for one Qwen request's rows (<= 16), applying a pending combine first;
        None when the operands do not fit it."""
        if not (
            self._sm120_mix_ok
            and hyper_input.ndim == 2
            and 1 <= hyper_input.shape[0] <= min(16, _sm120_qwen_request_rows())
            and not is_batch_invariant_mode_enabled()
        ):
            return None
        from sglang.kernels.ops.gemm.hc_boundary_sm120 import hc_boundary_sm120
        from sglang.kernels.ops.gemm.hc_mix_sm120 import can_use_hc_mix_sm120

        down = self.input_mix_weight_down.weight
        up = self.input_mix_weight_up.weight
        source = hyper_input if pending is None else pending.residual
        if not can_use_hc_mix_sm120(
            source, down, up, self.hc_count, self.hidden_size, self.hc_norm.weight
        ):
            return None
        if pending is not None and not (
            pending.block_output.is_contiguous()
            and pending.block_output.dtype == torch.bfloat16
            and hyper_input.is_contiguous()
        ):
            return None
        mixed, combined, normed, gate = hc_boundary_sm120(
            source,
            self.hc_norm.weight,
            down,
            up,
            self.block_inject_weight.weight if self._use_combine else None,
            self.hc_norm.variance_epsilon,
            combine=(
                None if pending is None else (pending.block_output, pending.gate.dots)
            ),
            x_out=None if pending is None else hyper_input,
        )
        return mixed, (
            combined,
            normed,
            None if gate is None else _SM120Gate(gate),
        )

    def _opt_hc_projection(self) -> torch.Tensor:
        """Mix-down rows, then the inject rows times HC (exact for HC = 4), zero-padded to 16
        rows: the Gluon decode kernel reads the rows rounded up to 8 and scales them by
        1 / HC, which leaves raw inject logits; hipBLASLt tiles 336 prefill rows like 320."""
        down = self.input_mix_weight_down.weight
        inject = (
            None
            if self.block_inject_weight is None
            else self.block_inject_weight.weight
        )
        key = weight_cache_key(down, down if inject is None else inject)
        if self._opt_hc_proj_key != key:
            rows = down.shape[0] + (0 if inject is None else self.hc_count)
            proj = down.new_zeros((-(-rows // 16) * 16, down.shape[1]))
            proj[: down.shape[0]] = down
            if inject is not None:
                proj[down.shape[0] : rows] = inject * self.hc_count
            self._opt_hc_proj = proj
            self._opt_hc_proj_key = key
        return self._opt_hc_proj

    def _try_opt_hc_mix(self, hyper_input, prepared_norm):
        """Accelerated HC mix when eligible, else None so callers keep the generic path."""
        from sglang.kernels.ops.gemm import hc_mix_gluon_gfx950 as hc_gluon

        rows = hyper_input.shape[0]
        lowrank = self.config.hc_lowrank
        if hyper_input.dtype != torch.bfloat16 or torch.compiler.is_compiling():
            return None
        decode = hc_gluon.supports_gluon_hyperconnection_mix_gfx950(
            rows, self.hc_count, self.hidden_size, lowrank
        )
        has_inject = self.block_inject_weight is not None
        # Decode combine uses hc_apply_inject (FlyDSL/AITER). Prefer the fused
        # FlyDSL site for tiny batches; otherwise require FlyDSL when inject is on.
        if decode and self._fused_hc_ok and rows <= 64:
            return None
        if decode and has_inject and not flydsl_hc_fused_available():
            return None
        prefill = rows > hc_gluon.MAX_ROWS and (
            hc_gluon.supports_gluon_hyperconnection_mix_up_prefill_gfx950(
                self.hc_count, self.hidden_size, lowrank
            )
        )
        if not (decode or prefill):
            return None
        if prepared_norm is not None and prepared_norm.dtype == hyper_input.dtype:
            normed = prepared_norm
        else:
            normed = self.hc_norm(hyper_input)
        up = self.input_mix_weight_up.weight
        if decode:
            projection_rows = lowrank + (self.hc_count if has_inject else 0)
            mixed, inject = hc_gluon.launch_gluon_hyperconnection_mix_gfx950(
                normed,
                self._opt_hc_projection()[: -(-projection_rows // 8) * 8],
                up,
                self.hc_count,
                self.hidden_size,
                lowrank,
                projection_rows,
                1.0 / self.hc_count,
            )
            partials = None if inject is None else _HcInjectLogits(inject)
            return mixed, (hyper_input, normed, partials)
        from sglang.kernels.ops.elementwise.hc_residual_triton import (
            launch_hyperconnection_projection_epilogue,
        )

        activated, inject = launch_hyperconnection_projection_epilogue(
            F.linear(normed, self._opt_hc_projection()),
            lowrank,
            self.hc_count,
            1.0 / self.hc_count,
            1.0 / (self.hc_count * self.hc_count),
            has_inject,
        )
        mixed = hc_gluon.launch_gluon_hyperconnection_mix_up_prefill_gfx950(
            activated, up, normed, self.hc_count, self.hidden_size, lowrank
        )
        partials = None if inject is None else _HcCombineLogits(inject)
        return mixed, (hyper_input, normed, partials)

    def mix(
        self,
        hyper_input: torch.Tensor,
        prepared_norm: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        """``prepared_norm`` is whatever ``combine_and_normalize`` returned for
        ``hyper_input``: on the fused path, the [M, HC * NP] FP32 partial sums of
        squares from ``hc_apply_inject``; otherwise, ``hc_norm(hyper_input)``.
        None makes ``mix`` compute whichever one its path needs.
        """
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        if hyper_input.shape[0] == 0:
            mixed_input = hyper_input.new_empty(
                (*hyper_input.shape[:-1], self.hidden_size), dtype=self.params_dtype
            )
            return mixed_input, (hyper_input, hyper_input, None)
        if self._opt_hc_ok:
            opt_result = self._try_opt_hc_mix(hyper_input, prepared_norm)
            if opt_result is not None:
                return opt_result
        if (
            self._fused_hc_ok
            and not torch.compiler.is_compiling()
            and flydsl_hc_mix_supported(hyper_input, True)
        ):
            return self._fused_mix(hyper_input, sumsq=prepared_norm)

        if isinstance(prepared_norm, _PendingCombine):
            fused = self._sm120_boundary_mix(hyper_input, prepared_norm)
            if fused is not None:
                return fused
            pending = prepared_norm
            _apply_sm120_gate(
                pending.block_output, pending.residual, pending.gate.dots, hyper_input
            )
            prepared_norm = None
        elif prepared_norm is None:
            fused = self._sm120_boundary_mix(hyper_input, None)
            if fused is not None:
                return fused

        # One request's rows on SM120 Qwen (at most the kernel's 16). Past 16 rows
        # the generic mix rounds differently, so batch-invariant mode stays on it.
        if (
            self._sm120_mix_ok
            and hyper_input.ndim == 2
            and hyper_input.shape[0] <= min(16, _sm120_qwen_request_rows())
            and not is_batch_invariant_mode_enabled()
        ):
            from sglang.kernels.ops.gemm.hc_mix_sm120 import (
                can_use_hc_mix_sm120,
                hc_mix_sm120,
                hc_norm_mix_sm120,
            )

            down = self.input_mix_weight_down.weight
            up = self.input_mix_weight_up.weight
            if prepared_norm is None:
                if can_use_hc_mix_sm120(
                    hyper_input,
                    down,
                    up,
                    self.hc_count,
                    self.hidden_size,
                    self.hc_norm.weight,
                ):
                    mixed_input, hyper_input_normed = hc_norm_mix_sm120(
                        hyper_input,
                        self.hc_norm.weight,
                        down,
                        up,
                        self.hc_norm.variance_epsilon,
                    )
                    return mixed_input, (hyper_input, hyper_input_normed, None)
            else:
                assert self.config.hc_per_branch_norm
                assert prepared_norm.shape == hyper_input.shape
                if can_use_hc_mix_sm120(
                    prepared_norm,
                    down,
                    up,
                    self.hc_count,
                    self.hidden_size,
                ):
                    mixed_input = hc_mix_sm120(prepared_norm, down, up)
                    return mixed_input, (hyper_input, prepared_norm, None)

        if prepared_norm is not None:
            assert self.config.hc_per_branch_norm
            assert prepared_norm.shape == hyper_input.shape
            hyper_input_normed = prepared_norm
        elif self.config.hc_per_branch_norm:
            hyper_input_normed = self.hc_norm(hyper_input)
        else:
            hyper_input_normed = self.hc_norm(
                hyper_input.unflatten(-1, (self.hc_count, self.hidden_size))
            ).flatten(-2)
        gate_state = None
        if _is_npu:
            from sgl_kernel_npu.operators.hyper_conn import hc_mix

            mixed_input = hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif (
            self._jit_mix_ok
            and hyper_input_normed.shape[0] <= 24
            and hyper_input_normed.is_cuda
            and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
            and not is_batch_invariant_mode_enabled()
        ):
            from sglang.kernels.ops.gemm.hc_mix_splitk import hc_mix

            w_up_padded = self._get_mix_up_weight_padded()
            mixed_input = hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight.data,
                w_up_padded,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif (
            self._sm100_mix_ok
            and not torch.compiler.is_compiling()
            and not is_batch_invariant_mode_enabled()
            and hc_mix_sm100_supported(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
                w_inject=(
                    self.block_inject_weight.weight
                    if self.block_inject_weight is not None
                    else None
                ),
            )
            and (w_sm100 := self._get_sm100_hc_weights()) is not None
        ):
            w_down_packed, w_up_interleaved = w_sm100
            mixed_input, gate_state = hc_mix_sm100(
                hyper_input_normed,
                w_down_packed,
                w_up_interleaved,
                lowrank=self.config.hc_lowrank,
                hc_count=self.hc_count,
                hidden_size=self.hidden_size,
                compute_inject_logits=self.block_inject_weight is not None,
            )
        elif flydsl_hc_mix_supported(hyper_input_normed, self._flydsl_mix_ok()):
            from aiter.ops.flydsl.hc_mix import hc_mix, pack_hc_weights

            down = self.input_mix_weight_down.weight
            up = self.input_mix_weight_up.weight
            key = weight_cache_key(down, up)
            if self._mix_flydsl_weight_key != key:
                self._mix_flydsl_weights = pack_hc_weights(down, up, self.hc_count)
                self._mix_flydsl_weight_key = key
            mixed_input = hc_mix(hyper_input_normed, *self._mix_flydsl_weights).to(
                self.params_dtype
            )
        elif (
            fused_hc_mix_supported(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
            )
            and not is_batch_invariant_mode_enabled()
        ):
            mixed_input = fused_hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif (
            _is_hip
            and hyper_input_normed.shape[0] >= _HIP_PREFILL_MIX_MIN_ROWS
            and hc_mix_prefill_supported(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            )
        ):
            mixed_input = hc_mix_prefill(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        else:
            mixed_input = self._mix_compute(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        stream = self._gate_stream
        if (
            gate_state is None
            and stream is not None
            and hyper_input.shape[0] == 1
            and hyper_input.dtype == torch.bfloat16
            and not torch.compiler.is_compiling()
        ):
            from sglang.kernels.ops.elementwise.hc_combine_decode import hc_combine_gate

            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                gate_state = hc_combine_gate(
                    hyper_input_normed, self.block_inject_weight.weight
                )
            hyper_input_normed.record_stream(stream)
        return mixed_input, (hyper_input, hyper_input_normed, gate_state)

    def _can_use_jit_combine_logits(
        self,
        block_output: torch.Tensor,
        hyper_input: torch.Tensor,
        gate_state: Optional[torch.Tensor],
        next_norm: Optional[GroupedGemmaRMSNorm] = None,
    ) -> bool:
        if (
            gate_state is None
            or gate_state.ndim != 2
            or not self._jit_combine_logits_ok
            or torch.compiler.is_compiling()
            or block_output.shape[0] == 0
            or not block_output.is_cuda
            or not hyper_input.is_cuda
            or not gate_state.is_cuda
            or block_output.device != hyper_input.device
            or block_output.device != gate_state.device
            or block_output.dtype not in (torch.bfloat16, torch.float16)
            or not (block_output.is_contiguous() and hyper_input.is_contiguous())
            or block_output.dtype != hyper_input.dtype
            or gate_state.dtype not in (block_output.dtype, torch.float32)
            or block_output.data_ptr() % 32 != 0
            or hyper_input.data_ptr() % 32 != 0
        ):
            return False
        if next_norm is not None:
            return (
                next_norm.group_size == self.hidden_size
                and next_norm.weight.is_cuda
                and next_norm.weight.device == block_output.device
                and next_norm.weight.dtype == block_output.dtype
                and next_norm.weight.shape == (self.hc_count * self.hidden_size,)
                and next_norm.weight.is_contiguous()
                and next_norm.weight.data_ptr() % 32 == 0
            )
        return True

    def combine_and_normalize(
        self,
        block_output: torch.Tensor,
        residuals: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
        next_norm: Optional[GroupedGemmaRMSNorm],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Return the combined residual and the next ``mix``'s ``prepared_norm``.

        That is the [M, HC * NP] FP32 partial sums of squares on the fused path,
        ``next_norm`` of the BF16-rounded residual on the decode combine-norm path,
        and None otherwise or when ``next_norm`` is None.
        Pass ``next_norm`` only when no PLE or other update touches the residual first.
        """
        hyper_input, _, gate_state = residuals
        if isinstance(gate_state, (_HcInjectLogits, _HcCombineLogits)):
            return self.combine(block_output, residuals), None
        # Fused mix: gate_state is [M, HC] inject logits; SM100 decode: [M, 8, 4]
        # gate partials; CUDA prefill: [M, HC] inject logits (disabled on ROCm).
        if self._fused_hc_ok and gate_state is not None:
            from sglang.kernels.ops.gemm.hc_fused_flydsl import hc_apply_inject

            out, sumsq = hc_apply_inject(
                h=hyper_input, y=block_output.contiguous(), g=gate_state
            )
            return out, (sumsq if next_norm is not None else None)
        if isinstance(gate_state, _SM120Gate):
            if next_norm is not None and block_output.shape[0] > 0:
                # The next stage's mix fills the placeholder before any read of it.
                return torch.empty_like(hyper_input), _PendingCombine(
                    block_output, hyper_input, gate_state
                )
            return self.combine(block_output, residuals), None
        if gate_state is not None and next_norm is not None:
            if (
                gate_state.ndim == 3
                and next_norm.group_size == self.hidden_size
                and next_norm.weight.dtype == torch.bfloat16
                and block_output.dtype == torch.bfloat16
            ):
                from sglang.kernels.ops.elementwise.hc_combine_decode import (
                    hc_combine_apply_norm,
                )

                current = torch.cuda.current_stream()
                current.wait_stream(self._gate_stream)
                gate_state.record_stream(current)
                return hc_combine_apply_norm(
                    block_output,
                    hyper_input,
                    gate_state,
                    next_norm.weight,
                    next_norm.variance_epsilon,
                )
            if self._can_use_jit_combine_logits(
                block_output, hyper_input, gate_state, next_norm
            ):
                from sglang.kernels.ops.elementwise.hc_combine import (
                    hc_combine_logits_norm,
                )

                return hc_combine_logits_norm(
                    block_output,
                    hyper_input,
                    gate_state,
                    next_norm.weight,
                    next_norm.variance_epsilon,
                    self.hc_count,
                    self.hidden_size,
                )
        hyper_input_normed = residuals[1]
        if (
            _is_hip
            and gate_state is None
            and next_norm is not None
            and next_norm.group_size == self.hidden_size
            and 0 < hyper_input.shape[0] <= _HIP_COMBINE_NORM_MAX_ROWS
            and hc_combine_norm_supported(
                block_output, hyper_input, hyper_input_normed, self.hidden_size
            )
        ):
            return hc_combine_norm(
                block_output,
                hyper_input,
                hyper_input_normed,
                self.block_inject_weight.weight,
                next_norm.weight,
                next_norm.variance_epsilon,
                self.hc_count,
                self.hidden_size,
            )
        return self.combine(block_output, residuals), None

    def combine(
        self,
        block_output: torch.Tensor,
        residuals: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
    ) -> torch.Tensor:
        hyper_input, hyper_input_normed, gate_state = residuals
        if isinstance(gate_state, _HcInjectLogits):
            from sglang.kernels.ops.gemm.hc_fused_flydsl import hc_apply_inject

            return hc_apply_inject(
                h=hyper_input, y=block_output.contiguous(), g=gate_state.logits
            )[0]
        if isinstance(gate_state, _HcCombineLogits):
            from sglang.kernels.ops.elementwise.hc_residual_triton import (
                launch_hyperconnection_combine,
            )

            return launch_hyperconnection_combine(
                block_output.contiguous(),
                hyper_input,
                gate_state.logits,
                self.hc_count,
                self.hidden_size,
            )
        if self._fused_hc_ok and gate_state is not None:
            from sglang.kernels.ops.gemm.hc_fused_flydsl import hc_apply_inject

            return hc_apply_inject(
                h=hyper_input, y=block_output.contiguous(), g=gate_state
            )[0]
        if isinstance(gate_state, _SM120Gate):
            return _apply_sm120_gate(block_output, hyper_input, gate_state.dots)
        if gate_state is not None and gate_state.ndim == 3:
            from sglang.kernels.ops.elementwise.hc_combine_decode import (
                hc_combine_apply,
            )

            current = torch.cuda.current_stream()
            current.wait_stream(self._gate_stream)
            gate_state.record_stream(current)
            return hc_combine_apply(block_output, hyper_input, gate_state)
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size
        if block_output.shape[0] == 0:
            return hyper_input.to(self.params_dtype)

        if self._can_use_jit_combine_logits(block_output, hyper_input, gate_state):
            from sglang.kernels.ops.elementwise.hc_combine import hc_combine_logits

            return hc_combine_logits(
                block_output,
                hyper_input,
                gate_state,
                self.hc_count,
                self.hidden_size,
            )

        if _is_npu:
            from sgl_kernel_npu.operators.hyper_conn import hc_combine

            return hc_combine(
                block_output,
                hyper_input,
                hyper_input_normed,
                self.block_inject_weight.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)

        if (
            self._jit_combine_ok
            and block_output.is_cuda
            and block_output.dtype in (torch.bfloat16, torch.float16)
            and hyper_input.dtype == block_output.dtype
            and hyper_input_normed.dtype == block_output.dtype
            and self.block_inject_weight.weight.dtype == block_output.dtype
        ):
            if self._split_combine_ok and block_output.shape[0] <= 32:
                from sglang.kernels.ops.elementwise.hc_combine import hc_combine_split

                return hc_combine_split(
                    block_output,
                    hyper_input,
                    hyper_input_normed,
                    self.block_inject_weight.weight.data,
                    self.hc_count,
                    self.hidden_size,
                )
            from sglang.kernels.ops.elementwise.hc_combine import hc_combine

            return hc_combine(
                block_output,
                hyper_input,
                hyper_input_normed,
                self.block_inject_weight.weight,
                self.hc_count,
                self.hidden_size,
            )

        updated_residuals = self._combine_compute(
            block_output,
            hyper_input,
            hyper_input_normed,
            self.block_inject_weight.weight,
            self.hc_count,
            self.hidden_size,
        ).to(self.params_dtype)
        return updated_residuals


_HC_PACKED_PARAM_SUFFIXES = (
    "input_mix_weight_down.weight",
    "input_mix_weight_up.weight",
    "block_inject_weight.weight",
)


def prepare_hc_weights(
    model: nn.Module,
    *,
    refresh_only: bool = False,
    loaded_params: Optional[set[str]] = None,
) -> None:
    """Prepare or refresh packed HyperConnection weights across ``model``."""
    if loaded_params is not None and not loaded_params:
        return
    for mod_name, module in model.named_modules():
        if not isinstance(module, GatedResidual):
            continue
        prefix = f"{mod_name}." if mod_name else ""
        if loaded_params is None or any(
            f"{prefix}{s}" in loaded_params for s in _HC_PACKED_PARAM_SUFFIXES
        ):
            module.prepare_fused_weights(refresh_only=refresh_only)
