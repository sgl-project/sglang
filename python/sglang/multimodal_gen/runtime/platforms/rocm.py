# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
# Adapted from rocm/vllm: https://github.com/ROCm/vllm/blob/v0.7.3%2Brocm/vllm/platforms/rocm.py
"""
This file is a platform abstraction for ROCm GPUs,
adjusted to match the structure and interface of `cuda.py`.
"""

import os
import types
from functools import lru_cache
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import sglang.multimodal_gen.envs as envs
from sglang.multimodal_gen.runtime.platforms.interface import (
    AttentionBackendEnum,
    DeviceCapability,
    Platform,
    PlatformEnum,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.utils import (
    is_gfx95_supported,
    is_gfx942_supported,
    is_gfx1250_supported,
)

logger = init_logger(__name__)


# ROCm uses the same torch.cuda interface
class RocmPlatform(Platform):
    _enum = PlatformEnum.ROCM
    device_name: str = "rocm"
    device_type: str = "cuda"  # torch uses 'cuda' backend string
    dispatch_key: str = "CUDA"

    @classmethod
    def get_local_torch_device(cls) -> torch.device:
        return torch.device(f"cuda:{envs.LOCAL_RANK}")

    @classmethod
    def get_device_capability(cls, device_id: int = 0) -> DeviceCapability:
        major, minor = torch.cuda.get_device_capability(device_id)
        return DeviceCapability(major=major, minor=minor)

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return str(torch.cuda.get_device_name(device_id))

    @classmethod
    @lru_cache(maxsize=1)
    def get_gcn_arch_name(cls, device_id: int = 0) -> str:
        """Return the GCN architecture string (e.g. "gfx1151", "gfx950")."""
        return str(torch.cuda.get_device_properties(device_id).gcnArchName)

    @classmethod
    @lru_cache(maxsize=1)
    def is_gfx1151(cls) -> bool:
        return torch.cuda.is_available() and cls.get_gcn_arch_name().startswith(
            "gfx1151"
        )

    @classmethod
    @lru_cache(maxsize=1)
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        return torch.cuda.get_device_properties(device_id).total_memory

    @classmethod
    def get_current_memory_usage(cls, device: torch.device | None = None) -> float:
        torch.cuda.reset_peak_memory_stats(device)
        return float(torch.cuda.max_memory_allocated(device))

    @classmethod
    def get_available_gpu_memory(
        cls,
        device_id: int | None = None,
        distributed: bool = False,
        empty_cache: bool = True,
        cpu_group: Any = None,
    ) -> float:
        if empty_cache:
            torch.cuda.empty_cache()

        if device_id is None:
            device_id = torch.cuda.current_device()

        free_gpu_memory, _ = torch.cuda.mem_get_info(device_id)

        if distributed:
            import torch.distributed as dist

            tensor = torch.tensor(free_gpu_memory, dtype=torch.float32, device="cuda")
            dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=cpu_group)
            free_gpu_memory = float(tensor.item())

        return free_gpu_memory / (1 << 30)

    @classmethod
    def get_attn_backend_cls_str(
        cls,
        selected_backend: AttentionBackendEnum | None,
        head_size: int,
        dtype: torch.dtype,
    ) -> str:
        if selected_backend == AttentionBackendEnum.TORCH_SDPA:
            logger.info("Using Torch SDPA backend.")
            return "sglang.multimodal_gen.runtime.layers.attention.backends.sdpa.SDPABackend"

        elif selected_backend in (AttentionBackendEnum.FA, None):
            pass

        elif selected_backend == AttentionBackendEnum.AITER:
            if dtype not in (torch.float16, torch.bfloat16):
                logger.warning(
                    "AITer backend works best with fp16/bf16 inputs but got dtype=%s. "
                    "Proceeding with AITer anyway.",
                    dtype,
                )
            logger.info("Using AITer backend on ROCm.")
            return "sglang.multimodal_gen.runtime.layers.attention.backends.aiter.AITerBackend"

        elif selected_backend == AttentionBackendEnum.AITER_SAGE:
            if dtype in (torch.float16, torch.bfloat16):
                logger.info("Using AITER Sage backend on ROCm.")
                return "sglang.multimodal_gen.runtime.layers.attention.backends.aiter_sage.AITERSageBackend"
            else:
                logger.warning(
                    "AITER Sage backend only supports bf16/fp16 inputs but got dtype=%s.",
                    dtype,
                )

        elif selected_backend == AttentionBackendEnum.AITER_QUANT:
            # Arch family only; whether the selected quant format has a kernel
            # row on this arch is checked when the impl is constructed.
            if not (is_gfx95_supported() or is_gfx942_supported()):
                raise ValueError(
                    "aiter_quant requires a gfx950- or gfx942-class arch, got "
                    f"{cls.get_device_name()}."
                )
            if dtype is not torch.bfloat16:
                # mha_v4 quantizes from BF16 operands and rejects every other
                # input dtype, fp16 included.
                logger.warning(
                    "AITER quant backend takes BF16 inputs, which it quantizes "
                    "to the selected format, but got dtype=%s. Proceeding "
                    "anyway; aiter will reject the call.",
                    dtype,
                )
            logger.info("Using aiter_quant attention backend on ROCm.")
            return "sglang.multimodal_gen.runtime.layers.attention.backends.aiter_quant.AITERQuantBackend"
        elif selected_backend == AttentionBackendEnum.HYBRID_WINDOW_ATTN_H3:
            # VDN-H3. The CUDA resolver also checks NVIDIA compute capability and
            # FlashAttention 3/4. Those do not exist on ROCm. The window softmax
            # runs on AITER fmha v3 varlen and the dense legs on AITerImpl.
            try:
                from aiter import flash_attn_varlen_func  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "hybrid_window_attn_h3 on ROCm requires AITER with "
                    "aiter.flash_attn_varlen_func."
                ) from exc
            if dtype not in (torch.float16, torch.bfloat16):
                raise ValueError(
                    "hybrid_window_attn_h3 on ROCm needs torch.float16 or "
                    f"torch.bfloat16, got {dtype}."
                )
            if head_size not in (64, 128):
                raise ValueError(
                    "hybrid_window_attn_h3 on ROCm supports head sizes 64 and 128, "
                    f"got {head_size}."
                )
            logger.info("Using hybrid_window_attn_h3 on ROCm.")
            return (
                "sglang.multimodal_gen.runtime.layers.attention.backends."
                "h3.hybrid_window.HybridWindowAttentionH3Backend"
            )

        elif selected_backend == AttentionBackendEnum.SOL_ATTN:
            if not is_gfx95_supported():
                raise ValueError(
                    "sol_attn on ROCm requires a gfx950-class GPU (MI350X/MI355X), "
                    f"got {cls.get_device_name()}."
                )
            if head_size != 128:
                raise ValueError(
                    f"sol_attn on ROCm supports head_size=128 only, got {head_size}."
                )
            if dtype not in (torch.float16, torch.bfloat16):
                logger.warning(
                    "sol_attn on ROCm expects torch.bfloat16 activations, got "
                    "dtype=%s. Proceeding anyway; non-BF16 calls fall back to dense.",
                    dtype,
                )
            logger.info("Using Sol-Attn backend (AITER MHA v4) on ROCm.")
            return "sglang.multimodal_gen.runtime.layers.attention.backends.sol_attn.SolAttnBackend"

        elif selected_backend in (
            AttentionBackendEnum.SLIDING_TILE_ATTN,
            AttentionBackendEnum.SAGE_ATTN,
        ):
            raise ValueError(
                f"{selected_backend.name} is not supported on {cls.device_name}."
            )
        elif selected_backend:
            raise ValueError(
                f"Invalid attention backend for {cls.device_name}: {selected_backend}"
            )

        target_backend = AttentionBackendEnum.FA
        if dtype not in (torch.float16, torch.bfloat16):
            logger.info(
                "Cannot use FlashAttention backend for dtype other than "
                "torch.float16 or torch.bfloat16."
            )
            target_backend = AttentionBackendEnum.TORCH_SDPA

        if target_backend == AttentionBackendEnum.FA:
            try:
                import flash_attn  # noqa: F401

                from sglang.kernels.ops.attention.flash_attention_v3 import (
                    _is_fa3_supported,
                )
                from sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn import (  # noqa: F401
                    FlashAttentionBackend,
                )

                if not _is_fa3_supported():
                    logger.info(
                        "FlashAttention backend now dispatches through FA3 "
                        "(CUDA-only). Using Torch SDPA backend on ROCm."
                    )
                    target_backend = AttentionBackendEnum.TORCH_SDPA

                if target_backend == AttentionBackendEnum.FA:
                    supported_sizes = FlashAttentionBackend.get_supported_head_sizes()
                    if head_size not in supported_sizes:
                        logger.info(
                            "Cannot use FlashAttention-2 backend for head size %d.",
                            head_size,
                        )
                        target_backend = AttentionBackendEnum.TORCH_SDPA
            except ImportError:
                logger.info(
                    "Cannot use FlashAttention backend because the "
                    "flash_attn package is not found."
                )
                target_backend = AttentionBackendEnum.TORCH_SDPA

        if target_backend == AttentionBackendEnum.TORCH_SDPA:
            logger.info("Using Torch SDPA backend.")

            return "sglang.multimodal_gen.runtime.layers.attention.backends.sdpa.SDPABackend"

        logger.info("Using Flash Attention backend.")

        return "sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn.FlashAttentionBackend"

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return "sglang.multimodal_gen.runtime.distributed.device_communicators.cuda_communicator.CudaCommunicator"  # works for ROCm too

    @classmethod
    def optimize_vae(cls, vae: torch.nn.Module) -> torch.nn.Module:
        """Apply ROCm-specific optimizations to VAE.

        - Enable MIOpen benchmark mode so that the best convolution algorithm
          is selected for each distinct input shape (benefits Conv3d-heavy VAE
          decode).
        - Replace nn.GroupNorm with AITer GroupNorm when available.
        - Replace CausalConv3d (3x3x3) with temporal-unfolded batched Conv2D.
        """
        if envs.SGLANG_USE_ROCM_CUDNN_BENCHMARK and not torch.backends.cudnn.benchmark:
            torch.backends.cudnn.benchmark = True
            logger.info(
                "Enabled cudnn.benchmark (MIOpen auto-tuning) for VAE conv layers"
            )

        if envs.SGLANG_USE_ROCM_VAE:
            try:
                from aiter.ops.groupnorm import GroupNorm as AiterGroupNorm

                count = cls._replace_groupnorm(vae, AiterGroupNorm)
                if count > 0:
                    logger.info(
                        "Replaced %d nn.GroupNorm modules with AITer GroupNorm in VAE",
                        count,
                    )
            except Exception:
                logger.warning(
                    "Failed to apply AITer GroupNorm to VAE.",
                    exc_info=True,
                )

        try:
            from sglang.multimodal_gen.runtime.models.vaes.flux2_vae_cuda_opt import (
                maybe_optimize_flux2_vae,
            )

            if is_gfx95_supported():
                vae = maybe_optimize_flux2_vae(vae)
        except Exception:
            logger.warning(
                "Failed to apply the FLUX.2 VAE fast path; using the unmodified VAE.",
                exc_info=True,
            )

        try:
            from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import (
                MiniMaxH3ImageVAE,
            )
            from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_vae_cuda_opt import (
                maybe_optimize_minimax_h3_vae,
            )

            # batched tile decode and the fused residual-add RMSNorm
            # (quality-gated). Video VAE only: the fused blocks change the image
            # VAE's lossless output, which has no quality validation on ROCm.
            if not isinstance(vae, MiniMaxH3ImageVAE):
                vae = maybe_optimize_minimax_h3_vae(vae, fast_attention=False)
        except Exception:
            logger.warning(
                "Failed to apply the MiniMax-H3 VAE fast path; using the unmodified VAE.",
                exc_info=True,
            )

        if is_gfx1250_supported():
            count = cls._force_math_sdpa_in_attention(vae)
            if count > 0:
                logger.info(
                    "Pinned %d VAE attention modules to the math SDPA backend "
                    "(AOTriton fails above head_dim 256 on gfx1250)",
                    count,
                )

        if is_gfx1250_supported():
            try:
                from sglang.multimodal_gen.runtime.models.vaes.wan_vae_cuda_opt import (
                    maybe_optimize_qwen_image_vae,
                    maybe_optimize_wan_vae,
                )

                vae = maybe_optimize_wan_vae(vae)
                vae = maybe_optimize_qwen_image_vae(vae)
            except Exception:
                logger.warning(
                    "Failed to apply the Wan VAE fast path; using the unmodified VAE.",
                    exc_info=True,
                )

        use_bf16 = envs.SGLANG_USE_ROCM_VAE_CONV2D_BF16
        use_conv2d = envs.SGLANG_USE_ROCM_VAE_CONV2D or use_bf16
        if use_conv2d:
            count = cls._replace_conv3d_with_conv2d(vae, use_bf16=use_bf16)
            if count > 0:
                mode = "BF16" if use_bf16 else "same dtype"
                logger.info(
                    "Replaced %d CausalConv3d modules with batched Conv2D "
                    "(compute=%s) in VAE",
                    count,
                    mode,
                )

        return vae

    @staticmethod
    def _force_math_sdpa_in_attention(module: torch.nn.Module) -> int:
        """Wrap VAE attention forwards so SDPA resolves to the math backend.

        On gfx1250, AOTriton's flash and mem_efficient SDPA backends fail when
        head_dim > 256. On ROCm 10.0 (AOTriton 0.13.50) the VAE returns wrong
        values with no error. On ROCm 10.1 (0.14.50) it raises
        hipErrorProfilerNotInitialized after the full denoise.
        """
        count = 0
        for child in module.modules():
            if getattr(child, "_sgl_math_sdpa", False):
                continue
            has_qkv = hasattr(child, "to_qkv") or all(
                getattr(child, a, None) is not None for a in ("to_q", "to_k", "to_v")
            )
            if not has_qkv:
                continue
            original = child.forward

            def wrapped(*args, _orig=original, **kwargs):
                with sdpa_kernel(SDPBackend.MATH):
                    return _orig(*args, **kwargs)

            child.forward = wrapped
            child._sgl_math_sdpa = True
            count += 1
        return count

    @staticmethod
    def _replace_groupnorm(module: torch.nn.Module, aiter_gn_cls: type) -> int:
        count = 0
        for name, child in module.named_children():
            if isinstance(child, torch.nn.GroupNorm) and child.affine:
                replacement = aiter_gn_cls(
                    num_groups=child.num_groups,
                    num_channels=child.num_channels,
                    eps=child.eps,
                    affine=True,
                    device=child.weight.device,
                    dtype=child.weight.dtype,
                )
                replacement.weight = child.weight
                replacement.bias = child.bias
                setattr(module, name, replacement)
                count += 1
            else:
                count += RocmPlatform._replace_groupnorm(child, aiter_gn_cls)
        return count

    @staticmethod
    def _conv3d_as_batched_conv2d(
        x_padded: torch.Tensor,
        weight_2d: torch.Tensor,
        bias: torch.Tensor | None,
        stride: tuple[int, ...],
        kt: int,
        compute_bf16: bool = False,
        weight_3d: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Replace F.conv3d with temporal-unfolded batched Conv2D.

        ``x_padded`` must already be spatially/temporally padded so that
        ``F.conv3d(x_padded, weight, bias, stride, padding=0)`` would produce
        the correct output.  This routine unfolds along the temporal axis,
        reshapes into a batch of 2-D frames, runs ``F.conv2d``, and folds the
        result back.

        *weight_2d* is the pre-transformed 2-D kernel
        ``[C_out, Kt*C_in, Kh, Kw]``, cached at patch time to avoid
        redundant permute/reshape on every forward call.

        When *compute_bf16* is True the convolution is executed in BF16 and
        the output is cast back to the original dtype.
        """
        orig_dtype = x_padded.dtype
        if weight_3d is not None:
            # The unfold materializes Kt copies of the input (in its original
            # dtype, before the BF16 cast); MIOpen's direct BF16 conv3d reads
            # the input once and is faster at every Wan VAE decoder shape.
            # module.to() moves the buffer back to the VAE dtype
            w = weight_3d.to(torch.bfloat16) if compute_bf16 else weight_3d
            x_in = x_padded.to(w.dtype)
            b = bias.to(w.dtype) if bias is not None else None
            out = F.conv3d(x_in, w, b, stride=stride)
            return out if out.dtype == orig_dtype else out.to(orig_dtype)
        N, C_in, T, H, W = x_padded.shape
        C_out = weight_2d.shape[0]
        stride_t, stride_h, stride_w = stride

        T_out = (T - kt) // stride_t + 1

        if weight_2d.is_contiguous(memory_format=torch.channels_last):
            # NHWC: gather the Kt frames (and cast) in one copy into
            # [N*T_out, H, W, Kt*C_in]; the conv output then folds back to a
            # channels_last_3d tensor without another copy.
            compute_dtype = torch.bfloat16 if compute_bf16 else weight_2d.dtype
            unfolded = torch.empty(
                (N, T_out, H, W, kt, C_in),
                dtype=compute_dtype,
                device=x_padded.device,
            )
            unfolded.copy_(
                x_padded.permute(0, 2, 3, 4, 1)
                .unfold(1, kt, stride_t)
                .permute(0, 1, 2, 3, 5, 4)
            )
            unfolded = unfolded.view(N * T_out, H, W, kt * C_in).permute(0, 3, 1, 2)
            w = weight_2d.to(compute_dtype)
            b = bias.to(compute_dtype) if bias is not None else None
            out = F.conv2d(unfolded, w, b, stride=(stride_h, stride_w))
            if out.dtype != orig_dtype:
                out = out.to(orig_dtype)
            _, _, H_out, W_out = out.shape
            return out.reshape(N, T_out, C_out, H_out, W_out).permute(0, 2, 1, 3, 4)

        # (N, C_in, T, H, W) -> (N, T_out, Kt, C_in, H, W) -> (N*T_out, Kt*C_in, H, W)
        unfolded = x_padded.unfold(2, kt, stride_t)
        unfolded = unfolded.permute(0, 2, 5, 1, 3, 4).reshape(
            N * T_out, kt * C_in, H, W
        )

        w = weight_2d
        if compute_bf16 and orig_dtype != torch.bfloat16:
            unfolded = unfolded.to(torch.bfloat16)
            w = w.to(torch.bfloat16)
            b = bias.to(torch.bfloat16) if bias is not None else None
        else:
            b = bias

        out = F.conv2d(unfolded, w, b, stride=(stride_h, stride_w))

        if compute_bf16 and orig_dtype != torch.bfloat16:
            out = out.to(orig_dtype)

        _, _, H_out, W_out = out.shape
        return out.reshape(N, T_out, C_out, H_out, W_out).permute(0, 2, 1, 3, 4)

    @staticmethod
    def _replace_conv3d_with_conv2d(
        module: torch.nn.Module, use_bf16: bool = False
    ) -> int:
        """Walk *module* and patch every CausalConv3d that has a 3-D kernel.

        A ``CausalConv3d`` is identified as any ``nn.Conv3d`` subclass that
        carries a ``_padding`` attribute (set by the Wan / diffusers causal
        conv wrapper).  Only modules whose kernel is truly 3-D (Kt>1, Kh>1,
        Kw>1) are replaced; pointwise or 1-D-temporal convolutions are left
        untouched.  Modules with non-default ``groups`` or ``dilation`` are
        skipped as the 2-D decomposition assumes groups=1 and dilation=1.

        Spatial-parallel convs shard the height dimension across ranks and get
        their missing rows from a halo exchange, so their ``_padding`` carries
        no height padding.  Replacing their ``forward`` would drop the halo
        exchange and silently shrink the output height, so for those the 2-D
        decomposition is installed as the inner ``_halo_conv_forward`` kernel
        instead, leaving the halo exchange and output trim intact.
        """
        patched = 0
        patched_halo = 0
        skipped = 0
        for _name, child in module.named_modules():
            if not isinstance(child, nn.Conv3d):
                continue
            if not hasattr(child, "_padding"):
                continue
            kt, kh, kw = child.kernel_size
            if kt <= 1 or kh <= 1 or kw <= 1:
                skipped += 1
                continue
            if child.groups != 1 or any(d != 1 for d in child.dilation):
                skipped += 1
                continue

            is_spatial_parallel = hasattr(child, "height_halo_size")
            if is_spatial_parallel and (
                not hasattr(child, "_halo_conv_forward")
                or child.padding_mode != "zeros"
            ):
                # No safe hook to patch without breaking the halo exchange.
                skipped += 1
                continue

            padding = child._padding
            stride = child.stride

            # Pre-compute the 2-D weight: [C_out, C_in, Kt, Kh, Kw]
            # -> [C_out, Kt*C_in, Kh, Kw]  (cached as a buffer)
            weight_2d = (
                child.weight.data.permute(0, 2, 1, 3, 4)
                .reshape(child.out_channels, kt * child.in_channels, kh, kw)
                .contiguous()
            )
            if is_gfx1250_supported() and child.weight.is_contiguous(
                memory_format=torch.channels_last_3d
            ):
                weight_2d = weight_2d.to(memory_format=torch.channels_last)
                if use_bf16:
                    weight_2d = weight_2d.to(torch.bfloat16)
                # PyTorch only runs MIOpen convs in NHWC under this flag (read
                # per call); without it the channels_last conv2d transposes to
                # NCHW and back and runs 1.4-2.9x slower on these shapes.
                os.environ.setdefault("PYTORCH_MIOPEN_SUGGEST_NHWC", "1")
            child.register_buffer("_weight_2d", weight_2d)
            # SGLANG_ROCM_VAE_NATIVE_CONV3D=1 is set on the serve command line on MI355X when
            # the native BF16 Conv3d decode is wanted. It keeps the original Conv3d weight, so
            # the VAE runs one F.conv3d instead of the temporal unfold. It is off by default
            # because it was only validated on Wan2.2 T2V 832x480 decode.
            if envs.SGLANG_ROCM_VAE_NATIVE_CONV3D:
                weight_3d = child.weight.data.contiguous()
                child.register_buffer("_weight_3d", weight_3d)

            def _patched_forward(
                self,
                x,
                cache_x=None,
                *,
                residual=None,
                skip_bias=False,
                _padding=padding,
                _stride=stride,
                _kt=kt,
                _bf16=use_bf16,
            ):
                pad = list(_padding)
                if cache_x is not None and _padding[4] > 0:
                    cache_x = cache_x.to(x.device)
                    x = torch.cat([cache_x, x], dim=2)
                    pad[4] -= cache_x.shape[2]
                x = F.pad(x, pad)
                x = x.to(self.weight.dtype)
                # Same contract as WanCausalConv3d.forward: skip_bias leaves the bias
                # to a following fused norm, residual is added to the conv output.
                out = RocmPlatform._conv3d_as_batched_conv2d(
                    x,
                    self._weight_2d,
                    None if skip_bias else self.bias,
                    _stride,
                    _kt,
                    compute_bf16=_bf16,
                    weight_3d=getattr(self, "_weight_3d", None),
                )
                return out if residual is None else out + residual

            def _patched_halo_conv_forward(
                self,
                x,
                *,
                _stride=stride,
                _kt=kt,
                _bf16=use_bf16,
            ):
                # ``x`` is already halo-exchanged and causally padded; only the
                # conv's own ``padding`` is still outstanding.
                pad_t, pad_h, pad_w = self.padding
                if pad_t or pad_h or pad_w:
                    x = F.pad(x, (pad_w, pad_w, pad_h, pad_h, pad_t, pad_t))
                x = x.to(self.weight.dtype)
                return RocmPlatform._conv3d_as_batched_conv2d(
                    x,
                    self._weight_2d,
                    self.bias,
                    _stride,
                    _kt,
                    compute_bf16=_bf16,
                    weight_3d=getattr(self, "_weight_3d", None),
                )

            if is_spatial_parallel:
                child._halo_conv_forward = types.MethodType(
                    _patched_halo_conv_forward, child
                )
                patched_halo += 1
            else:
                child.forward = types.MethodType(_patched_forward, child)
                patched += 1

        logger.info(
            "Conv3D→Conv2D: patched %d CausalConv3d + %d spatial-parallel halo "
            "kernels (3D kernel, compute=%s), skipped %d (1D/pointwise/grouped/"
            "unsupported spatial-parallel)",
            patched,
            patched_halo,
            "BF16" if use_bf16 else "same dtype",
            skipped,
        )
        return patched + patched_halo

    @classmethod
    def enable_dit_layerwise_offload_by_default(cls) -> bool:
        """Whether automatic DiT layerwise offload is enabled on this platform."""
        return False
