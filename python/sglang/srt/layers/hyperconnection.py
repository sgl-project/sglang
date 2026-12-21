import inspect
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
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.layers.hc_mix_flydsl import (
    flydsl_hc_fused_available,
    flydsl_hc_mix_supported,
    flydsl_hc_mix_weights_supported,
    weight_cache_key,
)
from sglang.srt.utils import is_gfx95_supported, is_hip, is_npu
from sglang.srt.utils.aiter import use_aiter

_use_aiter = use_aiter()
_is_npu = is_npu()
_is_hip = is_hip()


def _is_npu_tensors(*tensors: torch.Tensor) -> bool:
    if not tensors:
        return False
    dev = tensors[0].device
    if dev.type != "npu":
        return False
    return all(t.device == dev for t in tensors[1:])


# Past this the fused kernel's one-program-per-branch gate loses to the JIT
# combine plus a separate norm (41 vs 29 us at 2048 rows on MI355X).
_HIP_COMBINE_NORM_MAX_ROWS = 512
# From here the BLAS + fused-epilogue mix beats the torch.compile one on MI355X
# (87 vs 129 us at 4096 rows; 44 vs 39 us at 1024).
_HIP_PREFILL_MIX_MIN_ROWS = 2048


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
def _npu_hc_combine_supports_norm() -> bool:
    try:
        from sgl_kernel_npu.operators.hyper_conn import hc_combine

        return "norm_weight" in inspect.signature(hc_combine).parameters
    except Exception:
        return False


@lru_cache(None)
def _npu_norm_supports_general_shapes() -> bool:
    try:
        from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

        return bool(getattr(grouped_gemma_rmsnorm, "SUPPORTS_GENERAL_SHAPES", False))
    except Exception:
        return False


@lru_cache(None)
def _npu_hc_mix_supports_general_shapes() -> bool:
    try:
        from sgl_kernel_npu.operators.hyper_conn import hc_mix

        return bool(getattr(hc_mix, "SUPPORTS_GENERAL_SHAPES", False))
    except Exception:
        return False


@lru_cache(None)
def _npu_hc_combine_supports_general_shapes() -> bool:
    try:
        from sgl_kernel_npu.operators.hyper_conn import hc_combine

        return bool(getattr(hc_combine, "SUPPORTS_GENERAL_SHAPES", False))
    except Exception:
        return False


@lru_cache(None)
def _npu_hc_fused_down_supported() -> bool:
    if not _is_npu:
        return False
    try:
        from sgl_kernel_npu.operators.hyper_conn import hc_combine, hc_mix

        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

        return (
            not is_npu_arch35()
            and "return_extra_rows" in inspect.signature(hc_mix).parameters
            and "precomputed_gates" in inspect.signature(hc_combine).parameters
        )
    except Exception:
        return False


@lru_cache(None)
def _hc_gate_stream(device: int) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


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
        effective_group_size = (
            self.group_size if self.group_size is not None else x.shape[-1]
        )
        if (
            _is_npu
            and _is_npu_tensors(x, self.weight)
            and x.ndim == 2
            and effective_group_size > 0
            and x.shape[1] > 0
            and x.shape[1] % effective_group_size == 0
            and x.dtype == torch.bfloat16
            and self.weight.dtype == torch.bfloat16
            and x.is_contiguous()
            and self.weight.is_contiguous()
            and (
                _npu_norm_supports_general_shapes()
                or (effective_group_size == 2560 and x.shape[1] == 10240)
            )
        ):
            try:
                from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm
            except ImportError:
                grouped_gemma_rmsnorm = None
            if grouped_gemma_rmsnorm is not None:
                return grouped_gemma_rmsnorm(
                    x, self.weight, effective_group_size, self.variance_epsilon
                )
        if (
            not _is_npu
            and self._jit_group_size is not None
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
            self._sm120_boundary_ok = (
                self._sm120_mix_ok
                and not envs.SGLANG_DISABLE_SM120_HC_BOUNDARY_FUSION.get()
            )
            self._mix_up_weight_padded = None
            # Resolved on the first mix(), once the weights are final.
            self._mix_flydsl_ok = None
            self._mix_flydsl_weights = None
            self._mix_flydsl_weight_key = None
        # Decode-sized gfx950 sites: the norm and the inject GEMV fold into the mix,
        # which hands its combine the inject logits as gate partials.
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

        self._use_combine = use_combine
        self._gate_stream = None
        self._npu_fused_down_cache = None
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

        if use_mix and use_combine:
            self.input_mix_weight_down.weight.weight_loader = (
                self._make_npu_fused_down_weight_loader()
            )
            self.block_inject_weight.weight.weight_loader = (
                self._make_npu_fused_down_weight_loader()
            )
            self.input_mix_weight_down.weight._post_weight_load_hook = (
                self._on_npu_fused_down_weight_updated
            )
            self.block_inject_weight.weight._post_weight_load_hook = (
                self._on_npu_fused_down_weight_updated
            )
            self.register_load_state_dict_post_hook(
                lambda module, _incompatible: module._sync_npu_fused_down_cache()
            )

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

    def _make_npu_fused_down_weight_loader(self):
        def _loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
            assert param.size() == loaded_weight.size()
            param.data.copy_(loaded_weight)
            self._sync_npu_fused_down_cache()

        return _loader

    def _on_npu_fused_down_weight_updated(self, _param: torch.Tensor) -> None:
        self._sync_npu_fused_down_cache()

    @staticmethod
    def _npu_fused_down_cache_key(down: torch.Tensor, bw: torch.Tensor) -> tuple:
        return (
            down.data_ptr(),
            bw.data_ptr(),
            None if down.is_inference() else down._version,
            None if bw.is_inference() else bw._version,
            down.shape,
            bw.shape,
            down.dtype,
            bw.dtype,
            down.device,
            bw.device,
        )

    def _sync_npu_fused_down_cache(self) -> None:
        cached = self._npu_fused_down_cache
        if cached is None:
            return
        down_mod = getattr(self, "input_mix_weight_down", None)
        inject_mod = getattr(self, "block_inject_weight", None)
        if down_mod is None or inject_mod is None:
            self._npu_fused_down_cache = None
            return
        down = down_mod.weight
        bw = inject_mod.weight
        if (
            down.dtype != torch.bfloat16
            or bw.dtype != torch.bfloat16
            or down.device != bw.device
            or not down.is_contiguous()
            or not bw.is_contiguous()
            or down.ndim != 2
            or bw.ndim != 2
            or down.shape[1] != bw.shape[1]
            or bw.shape[0] != self.hc_count
        ):
            self._npu_fused_down_cache = None
            return
        total_rows = down.shape[0] + bw.shape[0]
        padded_rows = total_rows + ((16 - (total_rows % 16)) % 16)
        fused = cached[1]
        if (
            fused.shape == (padded_rows, down.shape[1])
            and fused.dtype == down.dtype
            and fused.device == down.device
        ):
            with torch.inference_mode():
                fused[: down.shape[0]].copy_(down)
                fused[down.shape[0] : total_rows].copy_(bw)
                if padded_rows > total_rows:
                    fused[total_rows:].zero_()
            self._npu_fused_down_cache = (
                self._npu_fused_down_cache_key(down, bw),
                fused,
            )
        else:
            self._npu_fused_down_cache = None

    def _get_npu_fused_down_weight(self) -> Optional[torch.Tensor]:
        down_mod = getattr(self, "input_mix_weight_down", None)
        inject_mod = getattr(self, "block_inject_weight", None)
        if not _npu_hc_fused_down_supported() or down_mod is None or inject_mod is None:
            return None
        down = down_mod.weight
        bw = inject_mod.weight
        if (
            down.dtype != torch.bfloat16
            or bw.dtype != torch.bfloat16
            or down.device != bw.device
            or not down.is_contiguous()
            or not bw.is_contiguous()
            or down.ndim != 2
            or bw.ndim != 2
            or down.shape[1] != bw.shape[1]
            or bw.shape[0] != self.hc_count
        ):
            return None
        key = self._npu_fused_down_cache_key(down, bw)
        cached = self._npu_fused_down_cache
        if cached is not None:
            if cached[0] == key:
                return cached[1]
            self._sync_npu_fused_down_cache()
            cached = self._npu_fused_down_cache
            if cached is not None and cached[0] == key:
                return cached[1]
        total_rows = down.shape[0] + bw.shape[0]
        pad = (16 - (total_rows % 16)) % 16
        with torch.no_grad():
            parts = [down, bw]
            if pad > 0:
                parts.append(down.new_zeros((pad, down.shape[1])))
            fused = torch.cat(parts, dim=0).contiguous()
        self._npu_fused_down_cache = (key, fused)
        return fused

    def _sm120_boundary_mix(
        self, hyper_input: torch.Tensor, pending: Optional[_PendingCombine]
    ):
        """Fused SM120 mix for one Qwen request's rows (<= 16), applying a pending combine first;
        None when the operands do not fit it."""
        if not (
            self._sm120_boundary_ok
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
        mixed_input = None
        partials = None
        if (
            _is_npu
            and _is_npu_tensors(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
            )
            and self.hc_count >= 1
            and self.hidden_size >= 1
            and hyper_input_normed.ndim == 2
            and hyper_input_normed.dtype == torch.bfloat16
            and self.input_mix_weight_down.weight.dtype == torch.bfloat16
            and self.input_mix_weight_up.weight.dtype == torch.bfloat16
            and hyper_input_normed.is_contiguous()
            and self.input_mix_weight_down.weight.is_contiguous()
            and self.input_mix_weight_up.weight.is_contiguous()
            and (
                _npu_hc_mix_supports_general_shapes()
                or (
                    self.hc_count == 4
                    and self.hidden_size == 2560
                    and self.input_mix_weight_down.weight.shape[0] == 320
                )
            )
        ):
            try:
                from sgl_kernel_npu.operators.hyper_conn import hc_mix
            except ImportError:
                hc_mix = None
            if hc_mix is not None:
                fused_down = (
                    self._get_npu_fused_down_weight()
                    if hyper_input_normed.shape[0] >= 8
                    else None
                )
                if fused_down is not None:
                    mixed_input, partials = hc_mix(
                        hyper_input_normed,
                        fused_down,
                        self.input_mix_weight_up.weight,
                        self.hc_count,
                        self.hidden_size,
                        return_extra_rows=self.hc_count,
                    )
                    mixed_input = mixed_input.to(self.params_dtype)
                else:
                    mixed_input = hc_mix(
                        hyper_input_normed,
                        self.input_mix_weight_down.weight,
                        self.input_mix_weight_up.weight,
                        self.hc_count,
                        self.hidden_size,
                    ).to(self.params_dtype)
        if mixed_input is not None:
            pass
        elif (
            not _is_npu
            and self._jit_mix_ok
            and hyper_input_normed.is_cuda
            and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
            and hyper_input_normed.shape[0] <= 24
        ):
            from sglang.kernels.ops.gemm.hc_mix_splitk import (
                hc_mix,
                permute_pad_up_weight,
            )

            if self._mix_up_weight_padded is None:
                self._mix_up_weight_padded = permute_pad_up_weight(
                    self.input_mix_weight_up.weight, self.hc_count
                )
            mixed_input = hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight.data,
                self._mix_up_weight_padded,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif not _is_npu and flydsl_hc_mix_supported(
            hyper_input_normed, self._flydsl_mix_ok()
        ):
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
        elif not _is_npu and fused_hc_mix_supported(
            hyper_input_normed,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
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
            not _is_npu
            and stream is not None
            and hyper_input.shape[0] == 1
            and hyper_input.dtype == torch.bfloat16
            and not torch.compiler.is_compiling()
        ):
            from sglang.kernels.ops.elementwise.hc_combine_decode import hc_combine_gate

            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                partials = hc_combine_gate(
                    hyper_input_normed, self.block_inject_weight.weight
                )
            hyper_input_normed.record_stream(stream)
        return mixed_input, (hyper_input, hyper_input_normed, partials)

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
        hyper_input, _, partials = residuals
        # Fused mix: partials are [M, HC] inject logits; SM100: [M, 8, 4] gate partials.
        # This check tells them apart only because ROCm never sets _gate_stream.
        if self._fused_hc_ok and partials is not None:
            from sglang.kernels.ops.gemm.hc_fused_flydsl import hc_apply_inject

            out, sumsq = hc_apply_inject(
                h=hyper_input, y=block_output.contiguous(), g=partials
            )
            return out, (sumsq if next_norm is not None else None)
        if isinstance(partials, _SM120Gate):
            if next_norm is not None and block_output.shape[0] > 0:
                # The next stage's mix fills the placeholder before any read of it.
                return torch.empty_like(hyper_input), _PendingCombine(
                    block_output, hyper_input, partials
                )
            return self.combine(block_output, residuals), None
        if (
            not _is_npu
            and partials is not None
            and next_norm is not None
            and next_norm.group_size == self.hidden_size
            and next_norm.weight.dtype == torch.bfloat16
            and block_output.dtype == torch.bfloat16
        ):
            from sglang.kernels.ops.elementwise.hc_combine_decode import (
                hc_combine_apply_norm,
            )

            current = torch.cuda.current_stream()
            current.wait_stream(self._gate_stream)
            partials.record_stream(current)
            return hc_combine_apply_norm(
                block_output,
                hyper_input,
                partials,
                next_norm.weight,
                next_norm.variance_epsilon,
            )
        hyper_input_normed = residuals[1]
        if (
            _is_npu
            and next_norm is not None
            and self.block_inject_weight is not None
            and hyper_input_normed is not None
            and self.hc_count >= 1
            and self.hidden_size >= 1
            and block_output.ndim == 2
            and block_output.shape[0] > 0
            and hyper_input.ndim == 2
            and hyper_input_normed.ndim == 2
            and _is_npu_tensors(
                block_output,
                hyper_input,
                hyper_input_normed,
                self.block_inject_weight.weight,
                next_norm.weight,
            )
            and self.params_dtype == torch.bfloat16
            and next_norm.group_size == self.hidden_size
            and next_norm.weight.shape == (self.hc_count * self.hidden_size,)
            and next_norm.weight.dtype == torch.bfloat16
            and block_output.dtype == torch.bfloat16
            and hyper_input.dtype == torch.bfloat16
            and hyper_input_normed.dtype == torch.bfloat16
            and self.block_inject_weight.weight.dtype == torch.bfloat16
            and next_norm.weight.is_contiguous()
            and block_output.is_contiguous()
            and hyper_input.is_contiguous()
            and hyper_input_normed.is_contiguous()
            and self.block_inject_weight.weight.is_contiguous()
            and _npu_hc_combine_supports_norm()
            and (
                _npu_hc_combine_supports_general_shapes()
                or (self.hc_count == 4 and self.hidden_size == 2560)
            )
        ):
            from sgl_kernel_npu.operators.hyper_conn import hc_combine

            combine_kwargs = dict(
                norm_weight=next_norm.weight,
                norm_eps=next_norm.variance_epsilon,
            )
            if partials is not None and _npu_hc_fused_down_supported():
                combine_kwargs["precomputed_gates"] = partials
            return hc_combine(
                block_output,
                hyper_input,
                hyper_input_normed,
                self.block_inject_weight.weight,
                self.hc_count,
                self.hidden_size,
                **combine_kwargs,
            )
        if (
            _is_hip
            and partials is None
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
        hyper_input, hyper_input_normed, partials = residuals
        if self._fused_hc_ok and partials is not None:
            from sglang.kernels.ops.gemm.hc_fused_flydsl import hc_apply_inject

            return hc_apply_inject(
                h=hyper_input, y=block_output.contiguous(), g=partials
            )[0]
        if isinstance(partials, _SM120Gate):
            return _apply_sm120_gate(block_output, hyper_input, partials.dots)
        if not _is_npu and partials is not None:
            from sglang.kernels.ops.elementwise.hc_combine_decode import (
                hc_combine_apply,
            )

            current = torch.cuda.current_stream()
            current.wait_stream(self._gate_stream)
            partials.record_stream(current)
            return hc_combine_apply(block_output, hyper_input, partials)
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size
        if block_output.shape[0] == 0:
            return hyper_input.to(self.params_dtype)

        if (
            _is_npu
            and self.block_inject_weight is not None
            and self.hc_count >= 1
            and self.hidden_size >= 1
            and block_output.ndim == 2
            and hyper_input.ndim == 2
            and hyper_input_normed.ndim == 2
            and _is_npu_tensors(
                block_output,
                hyper_input,
                hyper_input_normed,
                self.block_inject_weight.weight,
            )
            and block_output.dtype == torch.bfloat16
            and hyper_input.dtype == torch.bfloat16
            and hyper_input_normed.dtype == torch.bfloat16
            and self.block_inject_weight.weight.dtype == torch.bfloat16
            and block_output.is_contiguous()
            and hyper_input.is_contiguous()
            and hyper_input_normed.is_contiguous()
            and self.block_inject_weight.weight.is_contiguous()
            and (
                _npu_hc_combine_supports_general_shapes()
                or (self.hc_count == 4 and self.hidden_size == 2560)
            )
        ):
            try:
                from sgl_kernel_npu.operators.hyper_conn import hc_combine
            except ImportError:
                hc_combine = None
            if hc_combine is not None:
                combine_kwargs = {}
                if partials is not None and _npu_hc_fused_down_supported():
                    combine_kwargs["precomputed_gates"] = partials
                return hc_combine(
                    block_output,
                    hyper_input,
                    hyper_input_normed,
                    self.block_inject_weight.weight,
                    self.hc_count,
                    self.hidden_size,
                    **combine_kwargs,
                ).to(self.params_dtype)

        if (
            not _is_npu
            and self._jit_combine_ok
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
