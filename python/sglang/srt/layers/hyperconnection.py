from functools import lru_cache
from typing import Optional

import msgspec
import torch
import torch.nn as nn
import torch.nn.functional as F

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

_is_hip = is_hip()
_use_aiter = envs.SGLANG_USE_AITER.get() and _is_hip
_is_npu = is_npu()


def _is_deterministic_inference() -> bool:
    if is_batch_invariant_mode_enabled():
        return True
    try:
        return bool(get_exec().deterministic.enable_deterministic_inference)
    except ValueError:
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
        if _is_npu:
            from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

            return grouped_gemma_rmsnorm(
                x, self.weight, self.group_size, self.variance_epsilon
            )
        if (
            self._jit_group_size is not None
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
                and self.hc_count == 4
                and self.hidden_size > 0
                and self.hidden_size % 512 == 0
                and lowrank > 0
                and lowrank % 64 == 0
                and lowrank <= 320
            )
            self._jit_mix_prefill_ok = (
                not _is_npu
                and not _is_hip
                and self.hc_count == 4
                and self.hidden_size % 32 == 0
                and lowrank > 0
                and lowrank % 16 == 0
            )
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

        self._gate_stream = None
        self._fused_down_gate_weight = None
        self._packed_up_weight = None
        self._packed_up_weight_key = None
        self._direct_weight_update_error: Optional[str] = None
        self._has_run_forward = False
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

        def _mix_and_gate_compute(
            hyper_input_normed: torch.Tensor,
            fused_down_gate_weight: torch.Tensor,
            input_mix_weight_up: torch.Tensor,
            lowrank: int,
            hc: int,
            hs: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            down_and_gate = F.linear(hyper_input_normed, fused_down_gate_weight)
            down_out = down_and_gate[:, :lowrank]
            gate_logits = down_and_gate[:, lowrank : lowrank + hc]
            input_mix_weight = F.silu(down_out / hc)
            input_mix_weight = F.linear(input_mix_weight, input_mix_weight_up)
            input_mix_weight = torch.sigmoid(input_mix_weight)
            input_mix_weight = input_mix_weight.unflatten(-1, (hc, hs))
            output = (
                input_mix_weight * hyper_input_normed.unflatten(-1, (hc, hs))
            ).mean(dim=-2)
            return output, gate_logits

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
        self._mix_and_gate_compute = torch.compile(
            _mix_and_gate_compute, disable=_is_npu
        )
        self._combine_compute = torch.compile(_combine_compute, disable=_is_npu)

    def _is_fused_down_gate_aliased(
        self, w_down: torch.Tensor, w_gate: torch.Tensor
    ) -> bool:
        cached = self._fused_down_gate_weight
        return (
            cached is not None
            and cached.device == w_down.device
            and cached.dtype == w_down.dtype
            and w_gate.dtype == w_down.dtype
            and w_down.untyped_storage().data_ptr()
            == cached.untyped_storage().data_ptr()
            and w_gate.untyped_storage().data_ptr()
            == cached.untyped_storage().data_ptr()
            and w_down.storage_offset() == 0
            and w_gate.storage_offset() == w_down.numel()
        )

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
        self._direct_weight_update_error = (
            "load_format='direct' does not refresh HyperConnection packed "
            "weights; update weights with the default load format."
        )
        return True

    def refresh_sm100_hc_weights(self) -> bool:
        """Force an in-place refresh of SM100 packed weights after reload."""
        return self.prepare_sm100_hc_weights(force=True)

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
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            if self._mix_up_weight_padded is not None:
                return self._mix_up_weight_padded
            return permute_pad_up_weight(w_up, self.hc_count)
        with torch.inference_mode(False), torch.no_grad():
            self._mix_up_weight_padded = permute_pad_up_weight(
                w_up, self.hc_count, out=self._mix_up_weight_padded
            )
        self._mix_up_weight_padded_key = key
        self._direct_weight_update_error = (
            "load_format='direct' does not refresh HyperConnection packed "
            "weights; update weights with the default load format."
        )
        return self._mix_up_weight_padded

    def prepare_fused_weights(self) -> None:
        """Eagerly allocate and populate derived HC weight views right after
        weight loading (before any CUDA graph capture).

        Aliasing ``input_mix_weight_down`` and ``block_inject_weight`` onto one
        shared padded backing buffer ONLY runs here before the first forward or
        graph capture, never lazily inside ``forward()`` or on a post-capture
        live reload, so previously captured CUDA graphs can never have their
        captured weight storage freed or recycled while in-place hot reloads
        (``param.data.copy_``) still update the fused buffer directly.
        """
        if _is_deterministic_inference():
            return
        if (
            getattr(self, "_jit_mix_ok", False)
            and hasattr(self, "input_mix_weight_up")
            and self.input_mix_weight_up.weight.is_cuda
            and self.input_mix_weight_up.weight.dtype in (torch.bfloat16, torch.float16)
            and not torch.cuda.is_current_stream_capturing()
        ):
            self._get_mix_up_weight_padded(force_refresh=True)
        if self.prepare_sm100_hc_weights(force=True):
            # SM100 tcgen05 handles M > 24 directly with its own packed buffers;
            # only refresh non-SM100 prefill caches if they were already allocated.
            if self._packed_up_weight is not None:
                self._get_packed_up_weight(force_refresh=True)
            if (
                self._fused_down_gate_weight is not None
                and self.block_inject_weight is not None
                and not self._is_fused_down_gate_aliased(
                    self.input_mix_weight_down.weight, self.block_inject_weight.weight
                )
            ):
                self._get_fused_down_gate_weight()
            return
        if (
            self._jit_combine_logits_ok
            and hasattr(self, "input_mix_weight_down")
            and hasattr(self, "block_inject_weight")
            and self.input_mix_weight_down.weight.is_cuda
            and self.input_mix_weight_down.weight.dtype
            == self.block_inject_weight.weight.dtype
            and self.input_mix_weight_down.weight.dtype
            in (torch.bfloat16, torch.float16)
            and not torch.cuda.is_current_stream_capturing()
        ):
            w_down = self.input_mix_weight_down.weight
            w_gate = self.block_inject_weight.weight
            if not self._is_fused_down_gate_aliased(w_down, w_gate):
                if not self._has_run_forward:
                    with torch.inference_mode(False), torch.no_grad():
                        lowrank = w_down.shape[0]
                        total_out = lowrank + w_gate.shape[0]
                        padded_out = ((total_out + 15) // 16) * 16
                        fused = w_down.new_zeros((padded_out, w_down.shape[1]))
                        fused[:lowrank].copy_(w_down)
                        fused[lowrank:total_out].copy_(w_gate)
                        w_down.data = fused[:lowrank]
                        w_gate.data = fused[lowrank:total_out]
                        self._fused_down_gate_weight = fused
                else:
                    # Forward or CUDA graph capture already ran before
                    # prepare_fused_weights(); preserve the existing parameter
                    # storage pointers and refresh the separate buffer in place.
                    self._get_fused_down_gate_weight()
        if (
            getattr(self, "_jit_mix_prefill_ok", False)
            and hasattr(self, "input_mix_weight_up")
            and self.input_mix_weight_up.weight.is_cuda
            and self.input_mix_weight_up.weight.dtype in (torch.bfloat16, torch.float16)
        ):
            self._get_packed_up_weight(force_refresh=True)

    def _get_fused_down_gate_weight(self) -> torch.Tensor:
        w_down = self.input_mix_weight_down.weight
        w_gate = self.block_inject_weight.weight
        if self._is_fused_down_gate_aliased(w_down, w_gate):
            return self._fused_down_gate_weight

        # When prepare_fused_weights() was not called pre-capture (e.g. standalone
        # modules or unit tests), NEVER rebind w_down.data / w_gate.data here:
        # an earlier CUDA graph capture (e.g. decode M<=256) may hold their
        # original device pointers, so rebinding would release the old storage
        # back to the caching allocator and cause use-after-free on replay.
        # Refresh the separate backing buffer in place instead.
        lowrank = w_down.shape[0]
        total_out = lowrank + w_gate.shape[0]
        pad_rows = (-total_out) % 16
        padded_out = total_out + pad_rows
        existing = self._fused_down_gate_weight
        capturing = torch.cuda.is_current_stream_capturing()
        if (
            existing is not None
            and existing.shape == (padded_out, w_down.shape[1])
            and existing.dtype == w_down.dtype
            and existing.device == w_down.device
            and (not existing.is_inference() or torch.is_inference_mode_enabled())
        ):
            with torch.inference_mode(False), torch.no_grad():
                existing[:lowrank].copy_(w_down.detach())
                existing[lowrank:total_out].copy_(w_gate.detach())
                if pad_rows:
                    existing[total_out:].zero_()
            return existing

        with torch.inference_mode(False), torch.no_grad():
            fused = torch.zeros(
                (padded_out, w_down.shape[1]), dtype=w_down.dtype, device=w_down.device
            )
            fused[:lowrank].copy_(w_down.detach())
            fused[lowrank:total_out].copy_(w_gate.detach())
        if not capturing:
            self._fused_down_gate_weight = fused
        return fused

    def _get_packed_up_weight(self, *, force_refresh: bool = False) -> torch.Tensor:
        from sglang.kernels.ops.elementwise.hc_mix import (
            pack_hc_up_weight,
            pack_hc_up_weight_into,
        )

        w_up = self.input_mix_weight_up.weight
        key = weight_cache_key(w_up, w_up)
        if (
            not force_refresh
            and self._packed_up_weight_key == key
            and self._packed_up_weight is not None
        ):
            return self._packed_up_weight
        existing = self._packed_up_weight
        capturing = torch.cuda.is_current_stream_capturing()
        if (
            existing is not None
            and existing.shape == w_up.shape
            and existing.dtype == w_up.dtype
            and existing.device == w_up.device
            and (not existing.is_inference() or torch.is_inference_mode_enabled())
        ):
            with torch.inference_mode(False), torch.no_grad():
                pack_hc_up_weight_into(w_up, existing, self.hc_count)
            if not capturing:
                self._packed_up_weight_key = key
            return existing
        with torch.inference_mode(False), torch.no_grad():
            packed = pack_hc_up_weight(w_up, self.hc_count)
        if not capturing:
            self._packed_up_weight = packed
            self._packed_up_weight_key = key
            self._direct_weight_update_error = (
                "load_format='direct' does not refresh HyperConnection packed "
                "up-weights; update weights with the default load format."
            )
        return packed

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
        if not self._has_run_forward:
            self._has_run_forward = True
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
            self._jit_mix_prefill_ok
            and hyper_input_normed.shape[0] >= 48
            and hyper_input_normed.is_cuda
            and hyper_input_normed.ndim == 2
            and hyper_input_normed.is_contiguous()
            and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
            and self.input_mix_weight_down.weight.dtype == hyper_input_normed.dtype
            and self.input_mix_weight_up.weight.dtype == hyper_input_normed.dtype
            and self.input_mix_weight_up.weight.is_contiguous()
            and not torch.compiler.is_compiling()
            and not is_batch_invariant_mode_enabled()
        ):
            from sglang.kernels.ops.elementwise.hc_mix import hc_mix_up_gate

            lowrank = self.input_mix_weight_down.weight.shape[0]
            if (
                self._jit_combine_logits_ok
                and self.block_inject_weight.weight.dtype == hyper_input_normed.dtype
            ):
                # Fuse block_inject_weight into the down-projection GEMM, then
                # run single-kernel hc_mix_up_gate without materializing [M, HC*H] gates.
                down_and_gate = F.linear(
                    hyper_input_normed, self._get_fused_down_gate_weight()
                )
                gate_state = down_and_gate[:, lowrank : lowrank + self.hc_count]
                down_proj = down_and_gate
            else:
                down_proj = F.linear(
                    hyper_input_normed, self.input_mix_weight_down.weight
                )
            w_up_packed = (
                self._get_packed_up_weight()
                if hyper_input_normed.shape[0] <= 512
                else None
            )
            mixed_input = hc_mix_up_gate(
                hyper_input_normed,
                down_proj,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
                lowrank,
                w_up_packed=w_up_packed,
            ).to(self.params_dtype)
        elif (
            self._jit_combine_logits_ok
            and hyper_input_normed.shape[0] > 256
            and hyper_input_normed.is_cuda
            and hyper_input_normed.ndim == 2
            and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
            and self.input_mix_weight_down.weight.dtype == hyper_input_normed.dtype
            and self.block_inject_weight.weight.dtype == hyper_input_normed.dtype
            and not torch.compiler.is_compiling()
            and not is_batch_invariant_mode_enabled()
        ):
            # Fallback when up-projection cannot use hc_mix_up_gate.
            mixed_input, gate_state = self._mix_and_gate_compute(
                hyper_input_normed,
                self._get_fused_down_gate_weight(),
                self.input_mix_weight_up.weight,
                self.input_mix_weight_down.weight.shape[0],
                self.hc_count,
                self.hidden_size,
            )
            mixed_input = mixed_input.to(self.params_dtype)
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
        if not self._has_run_forward:
            self._has_run_forward = True
        hyper_input, _, gate_state = residuals
        # Fused mix: gate_state is [M, HC] inject logits; SM100 decode: [M, 8, 4]
        # gate partials; CUDA prefill: [M, HC] inject logits (disabled on ROCm).
        if self._fused_hc_ok and gate_state is not None:
            from sglang.kernels.ops.gemm.hc_fused_flydsl import hc_apply_inject

            out, sumsq = hc_apply_inject(
                h=hyper_input, y=block_output.contiguous(), g=gate_state
            )
            return out, (sumsq if next_norm is not None else None)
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
        return self.combine(block_output, residuals), None

    def combine(
        self,
        block_output: torch.Tensor,
        residuals: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
    ) -> torch.Tensor:
        if not self._has_run_forward:
            self._has_run_forward = True
        hyper_input, hyper_input_normed, gate_state = residuals
        if self._fused_hc_ok and gate_state is not None:
            from sglang.kernels.ops.gemm.hc_fused_flydsl import hc_apply_inject

            return hc_apply_inject(
                h=hyper_input, y=block_output.contiguous(), g=gate_state
            )[0]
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
