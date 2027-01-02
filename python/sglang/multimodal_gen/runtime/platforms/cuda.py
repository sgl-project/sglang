# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/platforms/cuda.py
"""Code inside this file can safely assume cuda platform, e.g. importing
pynvml. However, it should not initialize cuda context.
"""

import os
from collections.abc import Callable
from functools import lru_cache, wraps
from pkgutil import resolve_name
from typing import Any, TypeVar

import psutil
import torch
from typing_extensions import ParamSpec

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.platforms.interface import (
    AttentionBackendEnum,
    DeviceCapability,
    Platform,
    PlatformEnum,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.third_party import pynvml
from sglang.srt.environ import envs as srt_envs

logger = init_logger(__name__)

_SDPA_BACKEND_CLS_STR = (
    "sglang.multimodal_gen.runtime.layers.attention.backends.sdpa.SDPABackend"
)
_CUDNN_SDPA_BACKEND_CLS_STR = (
    "sglang.multimodal_gen.runtime.layers.attention.backends.sdpa.CudnnSDPABackend"
)
_DYNAMIC_CUDNN_SDPA_BACKEND_CLS_STR = "sglang.multimodal_gen.runtime.layers.attention.backends.sdpa.DynamicCudnnSDPABackend"

_P = ParamSpec("_P")
_R = TypeVar("_R")

# pytorch 2.5 uses cudnn sdpa by default, which will cause crash on some models
# see https://github.com/huggingface/diffusers/issues/9704 for details
torch.backends.cuda.enable_cudnn_sdp(False)


@lru_cache(maxsize=None)
def _device_is_integrated(device_index: int) -> bool:
    # A static device property, asked on every planner cost evaluation.
    return bool(torch.cuda.get_device_properties(device_index).is_integrated)


def device_id_to_physical_device_id(device_id: int) -> int:
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        device_ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        if device_ids == [""]:
            msg = (
                "CUDA_VISIBLE_DEVICES is set to empty string, which means"
                " GPU support is disabled. If you are using ray, please unset"
                " the environment variable `CUDA_VISIBLE_DEVICES` inside the"
                " worker/actor. "
                "Check https://github.com/vllm-project/vllm/issues/8402 for"
                " more information."
            )
            raise RuntimeError(msg)
        physical_device_id = device_ids[device_id]
        if not physical_device_id.startswith("GPU-"):
            return int(physical_device_id)
        pynvml.nvmlInit()
        try:
            matches = [
                i
                for i in range(pynvml.nvmlDeviceGetCount())
                if pynvml.nvmlDeviceGetUUID(
                    pynvml.nvmlDeviceGetHandleByIndex(i)
                ).startswith(physical_device_id)
            ]
        finally:
            pynvml.nvmlShutdown()
        if len(matches) != 1:
            raise ValueError(
                f"Cannot uniquely resolve CUDA_VISIBLE_DEVICES entry {physical_device_id!r}"
            )
        return matches[0]
    else:
        return device_id


def with_nvml_context(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    @wraps(fn)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        pynvml.nvmlInit()
        try:
            return fn(*args, **kwargs)
        finally:
            pynvml.nvmlShutdown()

    return wrapper


@with_nvml_context
def query_nvlink_connected(
    physical_device_id0: int, physical_device_id1: int
) -> bool | None:
    """Return whether two physical GPUs have 1-hop NVLink, or None if unknown."""
    p2p_status = pynvml.nvmlDeviceGetP2PStatus(
        pynvml.nvmlDeviceGetHandleByIndex(physical_device_id0),
        pynvml.nvmlDeviceGetHandleByIndex(physical_device_id1),
        pynvml.NVML_P2P_CAPS_INDEX_NVLINK,
    )
    if p2p_status == pynvml.NVML_P2P_STATUS_UNKNOWN:
        return None
    return p2p_status == pynvml.NVML_P2P_STATUS_OK


class _CudaAttentionBackendResolver:
    backend: AttentionBackendEnum

    @classmethod
    def resolve(cls, platform) -> str | AttentionBackendEnum:
        raise NotImplementedError


class _DirectCudaAttentionBackendResolver(_CudaAttentionBackendResolver):
    backend_cls_str: str

    @classmethod
    def resolve(cls, platform) -> str:
        return cls.backend_cls_str


class _AITerAttentionBackendResolver(_DirectCudaAttentionBackendResolver):
    backend = AttentionBackendEnum.AITER
    backend_cls_str = (
        "sglang.multimodal_gen.runtime.layers.attention.backends.aiter.AITerBackend"
    )


class _TorchSDPAAttentionBackendResolver(_DirectCudaAttentionBackendResolver):
    backend = AttentionBackendEnum.TORCH_SDPA
    backend_cls_str = _SDPA_BACKEND_CLS_STR


class _TorchCudnnSDPAAttentionBackendResolver(_DirectCudaAttentionBackendResolver):
    backend = AttentionBackendEnum.TORCH_CUDNN_SDPA
    backend_cls_str = _CUDNN_SDPA_BACKEND_CLS_STR


class _DynamicCudnnSDPAAttentionBackendResolver(_DirectCudaAttentionBackendResolver):
    backend = AttentionBackendEnum.DYNAMIC_CUDNN_SDPA
    backend_cls_str = _DYNAMIC_CUDNN_SDPA_BACKEND_CLS_STR


class _SparseLinearAttentionBackendResolver(_DirectCudaAttentionBackendResolver):
    backend = AttentionBackendEnum.SLA_ATTN
    backend_cls_str = "sglang.multimodal_gen.runtime.layers.attention.backends.sparse_linear_attn.SparseLinearAttentionBackend"


class _SageSparseLinearAttentionBackendResolver(_DirectCudaAttentionBackendResolver):
    backend = AttentionBackendEnum.SAGE_SLA_ATTN
    backend_cls_str = "sglang.multimodal_gen.runtime.layers.attention.backends.sparse_linear_attn.SageSparseLinearAttentionBackend"


class _SlidingTileAttentionBackendResolver(_CudaAttentionBackendResolver):
    backend = AttentionBackendEnum.SLIDING_TILE_ATTN

    @classmethod
    def resolve(cls, platform) -> str:
        try:
            from st_attn import sliding_tile_attention  # noqa: F401

            from sglang.multimodal_gen.runtime.layers.attention.backends.sliding_tile_attn import (  # noqa: F401
                SlidingTileAttentionBackend,
            )

            return "sglang.multimodal_gen.runtime.layers.attention.backends.sliding_tile_attn.SlidingTileAttentionBackend"
        except ImportError as e:
            logger.error("Failed to import Sliding Tile Attention backend: %s", str(e))
            raise ImportError(
                "Sliding Tile Attention backend is not installed. "
            ) from e


class _SageAttentionBackendResolver(_CudaAttentionBackendResolver):
    backend = AttentionBackendEnum.SAGE_ATTN

    @classmethod
    def resolve(cls, platform) -> str | AttentionBackendEnum:
        trtllm_gen = srt_envs.SGLANG_USE_SAGE_ATTENTION_IMPL.get().lower() in {
            "trtllm_gen",
            "trtllm-gen",
        }

        if not trtllm_gen:
            try:
                from sageattention import sageattn  # noqa: F401
            except ImportError:
                logger.info(
                    "Sage Attention backend is not installed (To install it, run `pip install git+https://github.com/thu-ml/SageAttention.git@d9704247a5139ab4c03bf7fc6b35cc0e2cbb5ea4 --no-build-isolation`). Falling back to Flash Attention."
                )
                return AttentionBackendEnum.FA

        if not trtllm_gen and platform.is_hopper():
            try:
                # fixed SM90 bindings retain the fake implementation under its own name
                from sageattention.sm90_compile import (  # noqa: F401
                    qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf_fake_impl,
                )
            except ImportError:
                logger.warning(
                    "Installed Sage Attention is missing the SM90 binding fix. Falling back to Flash Attention. Reinstall with `pip install --force-reinstall git+https://github.com/thu-ml/SageAttention.git@d9704247a5139ab4c03bf7fc6b35cc0e2cbb5ea4 --no-build-isolation`."
                )
                return AttentionBackendEnum.FA

        try:
            from sglang.multimodal_gen.runtime.layers.attention.backends.sage_attn import (  # noqa: F401
                SageAttentionBackend,
            )

            return "sglang.multimodal_gen.runtime.layers.attention.backends.sage_attn.SageAttentionBackend"
        except ImportError:
            logger.info(
                "Sage Attention backend failed to import. Falling back to Flash Attention."
            )
            return AttentionBackendEnum.FA


class _SageAttention3BackendResolver(_CudaAttentionBackendResolver):
    backend = AttentionBackendEnum.SAGE_ATTN_3

    @classmethod
    def resolve(cls, platform) -> str | AttentionBackendEnum:
        try:
            from sglang.multimodal_gen.runtime.layers.attention.backends.sage_attn3 import (  # noqa: F401
                SageAttention3Backend,
            )

            return "sglang.multimodal_gen.runtime.layers.attention.backends.sage_attn3.SageAttention3Backend"
        except ImportError:
            logger.info(
                "Sage Attention 3 backend is not installed (To install it, see https://github.com/thu-ml/SageAttention/tree/main/sageattention3_blackwell#installation). Falling back to Torch SDPA."
            )
            return AttentionBackendEnum.TORCH_SDPA


class _SpargeAttentionBackendResolver(_CudaAttentionBackendResolver):
    backend = AttentionBackendEnum.SPARGE_ATTN
    supported_capabilities = {(8, 0), (8, 6), (8, 7), (8, 9), (9, 0)}

    @classmethod
    def resolve(cls, platform) -> str:
        capability = platform.get_device_capability()
        capability_tuple = (
            (capability.major, capability.minor) if capability is not None else None
        )
        if capability_tuple not in cls.supported_capabilities:
            found = capability.as_version_str() if capability else "unknown"
            raise ValueError(
                "SpargeAttention supports CUDA compute capabilities "
                f"8.0, 8.6, 8.7, 8.9, and 9.0; found {found}."
            )
        try:
            from spas_sage_attn import (  # noqa: F401
                spas_sage2_attn_meansim_topk_cuda,
            )

            from sglang.multimodal_gen.runtime.layers.attention.backends.sparge_attn import (  # noqa: F401
                SpargeAttentionBackend,
            )

            return "sglang.multimodal_gen.runtime.layers.attention.backends.sparge_attn.SpargeAttentionBackend"
        except ImportError as e:
            raise ImportError(
                "SpargeAttention is not installed. Install it with "
                "`pip install git+https://github.com/thu-ml/SpargeAttn.git "
                "--no-build-isolation`."
            ) from e


class _VideoSparseAttentionBackendResolver(_CudaAttentionBackendResolver):
    backend = AttentionBackendEnum.VIDEO_SPARSE_ATTN

    @classmethod
    def resolve(cls, platform) -> str:
        try:
            from vsa import block_sparse_attn  # noqa: F401

            from sglang.multimodal_gen.runtime.layers.attention.backends.video_sparse_attn import (  # noqa: F401
                VideoSparseAttentionBackend,
            )

            return "sglang.multimodal_gen.runtime.layers.attention.backends.video_sparse_attn.VideoSparseAttentionBackend"
        except ImportError as e:
            logger.error("Failed to import Video Sparse Attention backend: %s", str(e))
            raise ImportError("Video Sparse Attention backend is not installed.") from e


# The vendored Triton tile-64 kernel is written against Hopper and Blackwell
# block-sparse geometry. sm80 (A100) is supported too: there the kernel selects
# a raw-pointer load path, because Triton does not lower TMA descriptor loads
# natively before Hopper (see vsa_h3_kernels.py). Older architectures still
# fail closed.
VSA_H3_CAPABILITIES = frozenset({(8, 0), (9, 0), (10, 0), (10, 3)})


class _VideoSparseAttentionH3BackendResolver(_CudaAttentionBackendResolver):
    backend = AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3
    supported_capabilities = VSA_H3_CAPABILITIES

    @classmethod
    def resolve(cls, platform) -> str:
        capability = platform.get_device_capability()
        capability_tuple = (
            (capability.major, capability.minor) if capability is not None else None
        )
        if capability_tuple not in cls.supported_capabilities:
            found = capability.as_version_str() if capability else "unknown"
            raise ValueError(
                "VSA-H3 (video_sparse_attn_h3) needs compute capability 8.0 "
                "(A100), 9.0 (Hopper), 10.0 (B200 / GB200) or 10.3 "
                f"(B300 / GB300); this device reports {found}."
            )
        try:
            from sglang.multimodal_gen.runtime.layers.attention.backends.h3.video_sparse import (  # noqa: F401
                VideoSparseAttentionH3Backend,
            )

            return "sglang.multimodal_gen.runtime.layers.attention.backends.h3.video_sparse.VideoSparseAttentionH3Backend"
        except Exception as e:
            logger.error("Failed to import VSA-H3 attention backend: %s", str(e))
            raise ImportError(
                "VSA-H3 attention needs Triton and the in-tree tile-64 "
                "block-sparse kernel."
            ) from e


class _HybridWindowAttentionH3BackendResolver(_CudaAttentionBackendResolver):
    backend = AttentionBackendEnum.HYBRID_WINDOW_ATTN_H3

    # the window rides FlashAttention varlen: FA4 on SM100 / SM103 / SM120, FA3 on
    # SM90; SM80 / SM86 / SM89 run FA3's Sm80 mainloop (FA2-class throughput)
    supported_capabilities = {
        (8, 0),
        (8, 6),
        (8, 9),
        (9, 0),
        (10, 0),
        (10, 3),
        (12, 0),
    }

    @classmethod
    def resolve(cls, platform) -> str:
        capability = platform.get_device_capability()
        capability_tuple = (
            (capability.major, capability.minor) if capability is not None else None
        )
        if capability_tuple not in cls.supported_capabilities:
            found = capability.as_version_str() if capability else "unknown"
            raise ValueError(
                "hybrid_window_attn_h3 (VDN-H3) needs compute capability 8.0 / "
                "8.6 / 8.9 (Ampere, Ada), 9.0 (Hopper), 10.0 (B200 / GB200), "
                "10.3 (B300 / GB300) or 12.0 (RTX PRO 6000 Blackwell); this "
                f"device reports {found}."
            )
        if not platform._prepare_flash_attention_for_blackwell():
            raise RuntimeError(
                "hybrid_window_attn_h3 requires FlashAttention for its dense legs"
            )
        try:
            from sglang.multimodal_gen.runtime.layers.attention.backends.h3.hybrid_window import (  # noqa: F401
                HybridWindowAttentionH3Backend,
            )

            return "sglang.multimodal_gen.runtime.layers.attention.backends.h3.hybrid_window.HybridWindowAttentionH3Backend"
        except Exception as e:
            logger.error("Failed to import hybrid_window_attn_h3 backend: %s", str(e))
            raise ImportError(
                "hybrid_window_attn_h3 needs FlashAttention and Triton."
            ) from e


class _CubeSparseAttentionBackendResolver(_CudaAttentionBackendResolver):
    backend = AttentionBackendEnum.CUBE_SPARSE_ATTN

    @classmethod
    def resolve(cls, platform) -> str:
        # MiniMax H3's text-only token refiner deliberately stays on the exact
        # FA baseline when the packed multimodal blocks use cube attention.
        # Initialize the Blackwell FA generation on the cube selection path as
        # well, otherwise the refiner can fall into an unavailable FA2 package.
        if not platform._prepare_flash_attention_for_blackwell():
            raise RuntimeError(
                "cube sparse attention requires FlashAttention for H3's dense paths"
            )
        return "sglang.multimodal_gen.runtime.layers.attention.backends.cube_sparse_attn.CubeSparseAttentionBackend"


class _SparseVideoGen2AttentionBackendResolver(_CudaAttentionBackendResolver):
    backend = AttentionBackendEnum.SPARSE_VIDEO_GEN_2_ATTN

    @classmethod
    def resolve(cls, platform) -> str:
        try:
            from svg.kernels.triton.permute import (  # noqa: F401
                apply_inverse_permutation_triton,
                permute_tensor_by_labels_triton,
            )
            from svg.kmeans_utils import (  # noqa: F401
                batch_kmeans_Euclid,
                density_calculation,
                dynamic_block_sparse_fwd_flashinfer,
                identify_dynamic_map,
            )

            from sglang.multimodal_gen.runtime.layers.attention.backends.sparse_video_gen_2_attn import (  # noqa: F401
                SparseVideoGen2AttentionBackend,
            )

            return "sglang.multimodal_gen.runtime.layers.attention.backends.sparse_video_gen_2_attn.SparseVideoGen2AttentionBackend"
        except ImportError as e:
            logger.error(
                "Failed to import Sparse Video Gen 2 (SAP) Attention backend: %s",
                str(e),
            )
            raise ImportError(
                "Sparse Video Gen 2 (SAP) Attention backend is not installed. "
                "Please install it by following the instructions at "
                "https://github.com/svg-project/Sparse-VideoGen"
            ) from e


class _SolAttnBackendResolver(_CudaAttentionBackendResolver):
    backend = AttentionBackendEnum.SOL_ATTN

    @classmethod
    def resolve(cls, platform) -> str:
        try:
            from sol_attn import sol_attn  # noqa: F401

            from sglang.multimodal_gen.runtime.layers.attention.backends.sol_attn import (  # noqa: F401
                SolAttnBackend,
            )

            return (
                "sglang.multimodal_gen.runtime.layers.attention.backends.sol_attn."
                "SolAttnBackend"
            )
        except ImportError as e:
            logger.error("Failed to import Sol-Attn backend: %s", str(e))
            raise ImportError(
                "Sol-Attn backend is not installed. Install it with "
                "`pip install git+https://github.com/NVlabs/Sana.git@sol-engine#subdirectory=techniques/sparse_backends`."
            ) from e


class _VMOBAAttentionBackendResolver(_CudaAttentionBackendResolver):
    backend = AttentionBackendEnum.VMOBA_ATTN

    @classmethod
    def resolve(cls, platform) -> str:
        try:
            # the in-tree VMoBA runs on FlashAttention 2's varlen kernels
            import flash_attn.flash_attn_interface  # noqa: F401

            from sglang.multimodal_gen.runtime.layers.attention.backends.vmoba import (  # noqa: F401
                VMOBAAttentionBackend,
            )

            return "sglang.multimodal_gen.runtime.layers.attention.backends.vmoba.VMOBAAttentionBackend"
        except ImportError as e:
            logger.error("Failed to import Video MoBA Attention backend: %s", str(e))
            raise ImportError(
                "Video MoBA Attention backend requires flash-attn >= 2.7.1."
            ) from e


class _SubBlockSparseAttentionBackendResolver(_CudaAttentionBackendResolver):
    backend = AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN

    dependencies = {
        (9, 0): "SGLang's SM90 CuTe-DSL FlashAttention dependencies",
        (10, 0): "FlashInfer with the SM100 blk64 block-sparse kernel "
        "(flashinfer.cute_dsl.sparse.bsa_attn_blk64_fwd)",
        (10, 3): "FlashInfer with the CuTe-DSL SM103 blk64 kernel "
        "(flashinfer.cute_dsl.sparse.bsa_attn_sm100_blk64)",
        (12, 0): "FlashInfer with the SM120 blk64 block-sparse kernel "
        "(flashinfer.cute_dsl.sparse.bsa_attn_sm120)",
    }
    supported_capabilities = frozenset(dependencies)

    @classmethod
    def resolve(cls, platform) -> str:
        capability = platform.get_device_capability()
        capability_tuple = (
            (capability.major, capability.minor) if capability is not None else None
        )
        if capability_tuple not in cls.supported_capabilities:
            found = capability.as_version_str() if capability else "unknown"
            raise ValueError(
                "SubBlock sparse attention needs compute capability 9.0, 10.0, 10.3, "
                f"or 12.0; this device reports {found}."
            )
        try:
            from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn import (  # noqa: F401
                SubBlockSparseAttentionBackend,
            )

            if capability_tuple == (9, 0):
                # Importing catches missing/incompatible CuTe-DSL and Quack;
                # the CUDA kernel itself is compiled lazily on the first call.
                from sglang.kernels.ops.attention.flash_attn.cute.block_sparsity import (  # noqa: F401
                    BlockSparseTensorsTorch,
                )
                from sglang.kernels.ops.attention.flash_attn.cute.interface import (  # noqa: F401
                    flash_attn_func,
                )
            elif capability_tuple[0] == 10:
                from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse import (
                    load_bsa_attn_blk64_fwd,
                )

                load_bsa_attn_blk64_fwd(require_sm103=capability_tuple == (10, 3))
            else:
                from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse import (
                    load_bsa_attn_sm120_blk64_fwd,
                )

                load_bsa_attn_sm120_blk64_fwd()
            return "sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn.SubBlockSparseAttentionBackend"
        except Exception as e:
            logger.error("Failed to import SubBlock sparse attention: %s", str(e))
            dependency = cls.dependencies[capability_tuple]
            raise ImportError(f"SubBlock sparse attention needs {dependency}.") from e


class _FlashAttention2BackendResolver(_CudaAttentionBackendResolver):
    backend = AttentionBackendEnum.FA2

    @classmethod
    def resolve(cls, platform) -> str:
        from sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn_2 import (  # noqa: F401
            FlashAttention2Backend,
        )

        return "sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn_2.FlashAttention2Backend"


class _FlashInferFA2BackendResolver(_CudaAttentionBackendResolver):
    backend = AttentionBackendEnum.FLASHINFER_FA2

    @classmethod
    def resolve(cls, platform) -> str:
        try:
            from flashinfer import single_prefill_with_kv_cache  # noqa: F401
        except ImportError as error:
            raise ValueError("FlashInfer FA2 requires flashinfer-python.") from error
        return "sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_fa2.FlashInferFA2Backend"


class _FlashInferCuteDSLBackendResolver(_CudaAttentionBackendResolver):
    backend = AttentionBackendEnum.FLASHINFER_CUTE_DSL
    supported_capabilities = {(10, 0), (10, 3)}

    @classmethod
    def resolve(cls, platform) -> str:
        device_id = 0
        if torch.cuda.is_available():
            try:
                device_id = torch.cuda.current_device()
            except (RuntimeError, AssertionError):
                device_id = 0
        capability = platform.get_device_capability(device_id)
        capability_tuple = (
            (capability.major, capability.minor) if capability is not None else None
        )
        if capability_tuple not in cls.supported_capabilities:
            found = capability.as_version_str() if capability else "unknown"
            raise ValueError(
                "FlashInfer cute-dsl attention requires Blackwell compute capability "
                f"10.0 (B200/GB200) or 10.3 (B300/GB300); found {found}."
            )
        try:
            from flashinfer.prefill import (  # noqa: F401
                BatchPrefillWithRaggedKVCacheWrapper,
            )
        except ImportError as error:
            raise ValueError(
                "FlashInfer cute-dsl attention requires flashinfer-python."
            ) from error
        return "sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cute_dsl.FlashInferCuteDSLBackend"


class _FlashAttentionBackendResolver(_CudaAttentionBackendResolver):
    backend = AttentionBackendEnum.FA

    @classmethod
    def resolve(cls, platform) -> AttentionBackendEnum:
        # Explicit FA requests use the native FA4 preparation on Blackwell.
        # The SM12.x default is cuDNN SDPA with a Torch SDPA fallback, set in
        # get_attn_backend_cls_str.
        return AttentionBackendEnum.FA


class _FP8FlashAttentionSM120BackendResolver(_CudaAttentionBackendResolver):
    backend = AttentionBackendEnum.FP8_FA_SM120

    # CuTe-DSL mma.sync FP8 kernel written for SM120 (GeForce RTX 50 / RTX PRO
    # Blackwell) and SM121 (GB10). Dense non-causal head_dim 128 only; it falls
    # back to cuDNN SDPA for other calls.
    @classmethod
    def resolve(cls, platform) -> str | AttentionBackendEnum:
        if platform.get_device_capability() not in ((12, 0), (12, 1)):
            logger.warning(
                "fp8_fa_sm120 attention needs SM120/SM121; falling back to cuDNN SDPA."
            )
            return AttentionBackendEnum.TORCH_CUDNN_SDPA
        try:
            import cutlass.cute  # noqa: F401
            import triton  # noqa: F401

            from sglang.multimodal_gen.runtime.layers.attention.backends.fp8_fa_sm120_attn import (  # noqa: F401
                FP8FlashAttentionSM120Backend,
            )

            return "sglang.multimodal_gen.runtime.layers.attention.backends.fp8_fa_sm120_attn.FP8FlashAttentionSM120Backend"
        except ImportError as error:
            logger.warning(
                "fp8_fa_sm120 attention backend failed to import (%s); falling back to cuDNN SDPA.",
                error,
            )
            return AttentionBackendEnum.TORCH_CUDNN_SDPA


_CUDA_ATTENTION_BACKEND_RESOLVERS = {
    resolver.backend: resolver
    for resolver in (
        _AITerAttentionBackendResolver,
        _TorchSDPAAttentionBackendResolver,
        _TorchCudnnSDPAAttentionBackendResolver,
        _DynamicCudnnSDPAAttentionBackendResolver,
        _SparseLinearAttentionBackendResolver,
        _SageSparseLinearAttentionBackendResolver,
        _SlidingTileAttentionBackendResolver,
        _SageAttentionBackendResolver,
        _SageAttention3BackendResolver,
        _SpargeAttentionBackendResolver,
        _VideoSparseAttentionBackendResolver,
        _VideoSparseAttentionH3BackendResolver,
        _HybridWindowAttentionH3BackendResolver,
        _CubeSparseAttentionBackendResolver,
        _SparseVideoGen2AttentionBackendResolver,
        _SolAttnBackendResolver,
        _VMOBAAttentionBackendResolver,
        _SubBlockSparseAttentionBackendResolver,
        _FlashAttention2BackendResolver,
        _FlashInferFA2BackendResolver,
        _FlashInferCuteDSLBackendResolver,
        _FlashAttentionBackendResolver,
        _FP8FlashAttentionSM120BackendResolver,
    )
}


class CudaPlatformBase(Platform):
    _enum = PlatformEnum.CUDA
    device_name: str = "cuda"
    device_type: str = "cuda"
    dispatch_key: str = "CUDA"

    @classmethod
    def get_local_torch_device(cls) -> torch.device:
        return torch.device(f"cuda:{envs.LOCAL_RANK}")

    @classmethod
    def synchronize(cls) -> None:
        torch.cuda.synchronize()

    @classmethod
    def empty_cache(cls) -> None:
        torch.cuda.empty_cache()

    @classmethod
    def get_device_capability(cls, device_id: int = 0) -> DeviceCapability | None:
        raise NotImplementedError

    @classmethod
    @lru_cache(maxsize=1)
    def get_modelopt_fp4_quantize_op(cls) -> Callable | None:
        try:
            from flashinfer import fp4_quantize

            return fp4_quantize
        except ImportError:
            return None

    @classmethod
    @lru_cache(maxsize=1)
    def get_modelopt_flashinfer_fp4_backend(cls) -> str:
        backend = envs.SGLANG_DIFFUSION_FLASHINFER_FP4_GEMM_BACKEND
        # flashinfer.mm_fp4 rejects backend="trtllm" on sm_120 ("does not support
        # backend 'trtllm' with capability 120"); "auto" resolves to its sm_12x
        # NVFP4 kernel there.
        default_backend = "auto" if cls.is_sm120() else "trtllm"
        if backend is None:
            return default_backend

        backend = backend.lower()
        backend = {
            "flashinfer_cudnn": "cudnn",
            "flashinfer_cutlass": "cutlass",
            "flashinfer_trtllm": "trtllm",
            "trtllm": "trtllm",
            "cudnn": "cudnn",
            "auto": "auto",
        }.get(backend, backend)
        if backend not in {"auto", "cudnn", "cutlass", "trtllm"}:
            logger.warning(
                "Unsupported SGLANG_DIFFUSION_FLASHINFER_FP4_GEMM_BACKEND=%r. "
                "Falling back to %r.",
                backend,
                default_backend,
            )
            return default_backend
        return backend

    @classmethod
    @lru_cache(maxsize=1)
    def get_modelopt_fp4_gemm_op(cls) -> tuple[Callable | None, str | None]:
        requested_backend = envs.SGLANG_DIFFUSION_FLASHINFER_FP4_GEMM_BACKEND

        try:
            from flashinfer import mm_fp4 as flashinfer_mm_fp4

            return flashinfer_mm_fp4, cls.get_modelopt_flashinfer_fp4_backend()
        except ImportError:
            logger.warning(
                "Requested SGLANG_DIFFUSION_FLASHINFER_FP4_GEMM_BACKEND=%r "
                "but flashinfer.mm_fp4 is unavailable.",
                requested_backend or "flashinfer_trtllm (default)",
            )
            return None, None

    @classmethod
    def is_full_nvlink(cls, device_ids: list[int]) -> bool:
        raise NotImplementedError

    @classmethod
    def log_warnings(cls) -> None:
        pass

    @classmethod
    def get_current_memory_usage(
        cls, device: torch.types.Device | None = None
    ) -> float:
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

        device_props = torch.cuda.get_device_properties(device_id)
        if device_props.is_integrated:
            free_gpu_memory = psutil.virtual_memory().available
        else:
            free_gpu_memory, _ = torch.cuda.mem_get_info(device_id)

        if distributed:
            import torch.distributed as dist

            tensor = torch.tensor(free_gpu_memory, dtype=torch.float32, device="cuda")
            dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=cpu_group)
            free_gpu_memory = float(tensor.item())

        return free_gpu_memory / (1 << 30)

    @classmethod
    def device_shares_host_memory(cls) -> bool:
        if not torch.cuda.is_available():
            return False
        try:
            return _device_is_integrated(torch.cuda.current_device())
        except (RuntimeError, AssertionError):
            return False

    @classmethod
    def _resolve_default_attn_backend(cls) -> AttentionBackendEnum:
        if cls.is_sm120():
            # On SM12.x, the sgl-kernel FlashAttention wheels may not include
            # support yet. Default to Torch SDPA for correctness;
            # get_attn_backend_cls_str routes it through cuDNN SDPA first.
            logger.info("Defaulting to Torch SDPA backend on SM12.x")
            return AttentionBackendEnum.TORCH_SDPA
        return AttentionBackendEnum.FA

    @classmethod
    def _prepare_flash_attention_for_blackwell(cls) -> bool:
        # the FA4 CuTe package ships an sm120 forward kernel; the default FA backend
        # still resolves to SDPA on SM120 before reaching this
        if not (cls.is_blackwell() or cls.is_sm120()):
            return True

        try:
            from sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn import (
                set_fa_ver,
            )
        except ImportError:
            logger.info(
                "Cannot use FlashAttention backend because the "
                "flash_attn package is not found. "
                "Make sure that flash_attn was built and installed "
                "(on by default)."
            )
            return False

        set_fa_ver(4)
        return True

    @classmethod
    def _resolve_flash_attention_backend_cls_str(
        cls, target_backend: AttentionBackendEnum, head_size: int, dtype: torch.dtype
    ) -> str:
        if not cls.has_device_capability(80):
            logger.info("Cannot use FlashAttention backend for Volta and Turing GPUs.")
            target_backend = AttentionBackendEnum.TORCH_SDPA
        elif dtype not in (torch.float16, torch.bfloat16):
            logger.info(
                "Cannot use FlashAttention backend for dtype other than "
                "torch.float16 or torch.bfloat16."
            )
            target_backend = AttentionBackendEnum.TORCH_SDPA

        if (
            target_backend == AttentionBackendEnum.FA
            and not cls._prepare_flash_attention_for_blackwell()
        ):
            target_backend = AttentionBackendEnum.TORCH_SDPA

        if target_backend == AttentionBackendEnum.FA:
            try:
                from sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn import (  # noqa: F401
                    FlashAttentionBackend,
                )

                supported_sizes = FlashAttentionBackend.get_supported_head_sizes()
                # FA4 on sm100 serves every multiple of 8 up to 128, e.g. Qwen-VL vision heads (72, 80)
                fa4_head_size = (
                    cls.is_blackwell() and head_size <= 128 and head_size % 8 == 0
                )
                if head_size not in supported_sizes and not fa4_head_size:
                    logger.info(
                        "Cannot use FlashAttention backend for head size %d.",
                        head_size,
                    )
                    target_backend = AttentionBackendEnum.TORCH_SDPA
            except ImportError:
                logger.info(
                    "Cannot use FlashAttention backend because the "
                    "flash_attn package is not found. "
                    "Make sure that flash_attn was built and installed "
                    "(on by default)."
                )
                target_backend = AttentionBackendEnum.TORCH_SDPA

        if target_backend == AttentionBackendEnum.TORCH_SDPA:
            return _SDPA_BACKEND_CLS_STR

        return "sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn.FlashAttentionBackend"

    @classmethod
    def get_attn_backend_cls_str(
        cls,
        selected_backend: AttentionBackendEnum | None,
        head_size: int,
        dtype: torch.dtype,
    ) -> str:
        if selected_backend == AttentionBackendEnum.FLASHINFER_FA2 and dtype not in (
            torch.float16,
            torch.bfloat16,
        ):
            raise ValueError("FlashInfer FA2 requires float16 or bfloat16 inputs.")
        if (
            selected_backend == AttentionBackendEnum.FLASHINFER_CUTE_DSL
            and dtype not in (torch.float16, torch.bfloat16)
        ):
            raise ValueError(
                "FlashInfer cute-dsl attention requires float16 or bfloat16 inputs."
            )
        if selected_backend is None:
            target_backend = cls._resolve_default_attn_backend()
            if (
                target_backend == AttentionBackendEnum.TORCH_SDPA
                and cls.is_sm120()
                and dtype in (torch.float16, torch.bfloat16)
                and "RTX PRO 6000 Blackwell" in cls.get_device_name()
            ):
                # cuDNN is faster on the RTX PRO 6000. Keep the Torch SDPA
                # default on GeForce, where video consistency regresses.
                # DYNAMIC_CUDNN_SDPA keeps Torch SDPA as the fallback for
                # causal/GQA calls and for shapes cuDNN has no kernel for.
                return _DYNAMIC_CUDNN_SDPA_BACKEND_CLS_STR
            if target_backend == AttentionBackendEnum.FA and cls.is_blackwell():
                # cuDNN SDPA is 1.25-1.5x faster than the FA4 CuTe kernels on
                # sm_100 for dense diffusion attention; DYNAMIC_CUDNN_SDPA
                # keeps FA as the fallback for causal/unsupported shapes and
                # cuDNN runtime errors.
                fa_cls_str = cls._resolve_flash_attention_backend_cls_str(
                    target_backend, head_size, dtype
                )
                if fa_cls_str == _SDPA_BACKEND_CLS_STR:
                    return fa_cls_str
                return _DYNAMIC_CUDNN_SDPA_BACKEND_CLS_STR
        else:
            resolver = _CUDA_ATTENTION_BACKEND_RESOLVERS.get(selected_backend)
            if resolver is None:
                raise ValueError(f"Invalid attention backend for {cls.device_name}")

            resolved_backend = resolver.resolve(cls)
            if isinstance(resolved_backend, str):
                if selected_backend == AttentionBackendEnum.SAGE_ATTN:
                    backend_cls = resolve_name(resolved_backend)
                    if head_size not in backend_cls.get_supported_head_sizes():
                        # leave fallback policy to the component-aware selector
                        raise ValueError(
                            f"SageAttention 2 does not support head size {head_size}; "
                            "supported head sizes are 1 through 128"
                        )
                if selected_backend == AttentionBackendEnum.FLASHINFER_CUTE_DSL:
                    backend_cls = resolve_name(resolved_backend)
                    if head_size not in backend_cls.get_supported_head_sizes():
                        raise ValueError(
                            f"FlashInfer cute-dsl attention does not support head size "
                            f"{head_size}; supported head sizes are "
                            f"{backend_cls.get_supported_head_sizes()}"
                        )
                return resolved_backend
            target_backend = resolved_backend

        return cls._resolve_flash_attention_backend_cls_str(
            target_backend, head_size, dtype
        )

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return "sglang.multimodal_gen.runtime.distributed.device_communicators.cuda_communicator.CudaCommunicator"  # noqa

    @classmethod
    def optimize_vae(cls, vae: torch.nn.Module) -> torch.nn.Module:
        """Install the quality-gated FLUX.2 / AutoencoderKL / Wan / Qwen-Image /
        MiniMax-H3 VAE fast paths.

        Requests with quality="lossless" (the default) or "high" run the fast
        paths; "exact" runs the original module path bit-for-bit. See
        flux2_vae_cuda_opt, wan_vae_cuda_opt and minimax_h3_vae_cuda_opt for
        details.
        """
        try:
            from sglang.multimodal_gen.runtime.models.vaes.autoencoder_dc_cuda_opt import (
                maybe_optimize_autoencoder_dc,
            )
            from sglang.multimodal_gen.runtime.models.vaes.flux2_vae_cuda_opt import (
                maybe_optimize_autoencoder_kl,
                maybe_optimize_flux2_vae,
            )
            from sglang.multimodal_gen.runtime.models.vaes.ltx_2_vae_opt import (
                maybe_optimize_ltx2_vae,
            )
            from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_vae_cuda_opt import (
                maybe_optimize_minimax_h3_vae,
            )
            from sglang.multimodal_gen.runtime.models.vaes.qwen_image21_vae_cuda_opt import (
                maybe_optimize_qwen_image21_vae,
            )
            from sglang.multimodal_gen.runtime.models.vaes.wan_vae_cuda_opt import (
                maybe_optimize_qwen_image_vae,
                maybe_optimize_wan_vae,
            )

            vae = maybe_optimize_flux2_vae(vae)
            vae = maybe_optimize_autoencoder_kl(vae)
            vae = maybe_optimize_autoencoder_dc(vae)
            vae = maybe_optimize_wan_vae(vae)
            vae = maybe_optimize_qwen_image_vae(vae)
            vae = maybe_optimize_qwen_image21_vae(vae)
            vae = maybe_optimize_minimax_h3_vae(vae)
            vae = maybe_optimize_ltx2_vae(vae)
        except Exception:
            logger.warning(
                "Failed to apply CUDA VAE optimizations; using the unmodified VAE.",
                exc_info=True,
            )
        return vae


# NVML utils
# Note that NVML is not affected by `CUDA_VISIBLE_DEVICES`,
# all the related functions work on real physical device ids.
# the major benefit of using NVML is that it will not initialize CUDA
class NvmlCudaPlatform(CudaPlatformBase):
    @classmethod
    @lru_cache(maxsize=8)
    @with_nvml_context
    def get_device_capability(cls, device_id: int = 0) -> DeviceCapability | None:
        try:
            physical_device_id = device_id_to_physical_device_id(device_id)
            handle = pynvml.nvmlDeviceGetHandleByIndex(physical_device_id)
            major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
            return DeviceCapability(major=major, minor=minor)
        except RuntimeError:
            return None

    @classmethod
    @lru_cache(maxsize=8)
    @with_nvml_context
    def has_device_capability(
        cls,
        capability: tuple[int, int] | int,
        device_id: int = 0,
    ) -> bool:
        try:
            return bool(super().has_device_capability(capability, device_id))
        except RuntimeError:
            return False

    @classmethod
    @lru_cache(maxsize=8)
    @with_nvml_context
    def get_device_name(cls, device_id: int = 0) -> str:
        physical_device_id = device_id_to_physical_device_id(device_id)
        return cls._get_physical_device_name(physical_device_id)

    @classmethod
    @lru_cache(maxsize=8)
    @with_nvml_context
    def get_device_uuid(cls, device_id: int = 0) -> str:
        physical_device_id = device_id_to_physical_device_id(device_id)
        handle = pynvml.nvmlDeviceGetHandleByIndex(physical_device_id)
        return str(pynvml.nvmlDeviceGetUUID(handle))

    @classmethod
    @lru_cache(maxsize=8)
    @with_nvml_context
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        physical_device_id = device_id_to_physical_device_id(device_id)
        handle = pynvml.nvmlDeviceGetHandleByIndex(physical_device_id)
        try:
            return int(pynvml.nvmlDeviceGetMemoryInfo(handle).total)
        except pynvml.NVMLError_NotSupported:
            return int(torch.cuda.get_device_properties(device_id).total_memory)

    def get_available_gpu_memory_without_context(self, device_id: int = 0) -> float:
        # NVML reads the driver's count, so asking creates no CUDA context
        # (about 0.5 GiB per GPU) in this process. Integrated GPUs share host
        # memory and MIG slices are not the whole GPU; both keep the CUDA query.
        if not _device_is_integrated(device_id):
            try:
                free_bytes = self._get_nvml_free_memory(device_id)
            except pynvml.NVMLError:
                free_bytes = None
            if free_bytes is not None:
                return free_bytes / (1 << 30)
        return super().get_available_gpu_memory_without_context(device_id)

    @classmethod
    @with_nvml_context
    def _get_nvml_free_memory(cls, device_id: int) -> int | None:
        # Match by UUID: CUDA and NVML can number devices differently.
        uuid = torch.cuda.get_device_properties(device_id).uuid
        handle = pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}")
        try:
            mig_mode = pynvml.nvmlDeviceGetMigMode(handle)[0]
        except pynvml.NVMLError_NotSupported:
            mig_mode = None
        if mig_mode == pynvml.NVML_DEVICE_MIG_ENABLE:
            return None
        return int(pynvml.nvmlDeviceGetMemoryInfo(handle).free)

    @classmethod
    @with_nvml_context
    def is_full_nvlink(cls, physical_device_ids: list[int]) -> bool:
        """
        query if the set of gpus are fully connected by nvlink (1 hop)
        """
        handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in physical_device_ids]
        for i, handle in enumerate(handles):
            for j, peer_handle in enumerate(handles):
                if i < j:
                    try:
                        p2p_status = pynvml.nvmlDeviceGetP2PStatus(
                            handle,
                            peer_handle,
                            pynvml.NVML_P2P_CAPS_INDEX_NVLINK,
                        )
                        if p2p_status != pynvml.NVML_P2P_STATUS_OK:
                            return False
                    except pynvml.NVMLError:
                        logger.exception(
                            "NVLink detection failed. This is normal if"
                            " your machine has no NVLink equipped."
                        )
                        return False
        return True

    @classmethod
    def _get_physical_device_name(cls, device_id: int = 0) -> str:
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)
        return str(pynvml.nvmlDeviceGetName(handle))

    @classmethod
    @with_nvml_context
    def log_warnings(cls) -> None:
        device_ids: int = pynvml.nvmlDeviceGetCount()
        if device_ids > 1:
            # This walks every physical GPU, not only the visible ones, and runs
            # at import time, so a GPU that cannot be queried (for example one
            # that has fallen off the bus) must not fail the import over a
            # diagnostic warning.
            device_names = []
            for i in range(device_ids):
                try:
                    device_names.append(cls._get_physical_device_name(i))
                except pynvml.NVMLError as e:
                    logger.warning(
                        "Skipping GPU %d in the device consistency check: %s", i, e
                    )
            if (
                len(set(device_names)) > 1
                and os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
            ):
                logger.warning(
                    "Detected different devices in the system: %s. Please"
                    " make sure to set `CUDA_DEVICE_ORDER=PCI_BUS_ID` to "
                    "avoid unexpected behavior.",
                    ", ".join(device_names),
                )


class NonNvmlCudaPlatform(CudaPlatformBase):
    @classmethod
    def get_device_capability(cls, device_id: int = 0) -> DeviceCapability:
        major, minor = torch.cuda.get_device_capability(device_id)
        return DeviceCapability(major=major, minor=minor)

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return str(torch.cuda.get_device_name(device_id))

    @classmethod
    @lru_cache(maxsize=1)
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        device_props = torch.cuda.get_device_properties(device_id)
        return int(device_props.total_memory)

    @classmethod
    def is_full_nvlink(cls, physical_device_ids: list[int]) -> bool:
        logger.warning(
            "NVLink detection not possible, as context support was"
            " not found. Assuming no NVLink available."
        )
        return False


# Autodetect either NVML-enabled or non-NVML platform
# based on whether NVML is available.
nvml_available = False
try:
    try:
        pynvml.nvmlInit()
        nvml_available = True
    except Exception:
        # On Jetson, NVML is not supported.
        nvml_available = False
finally:
    if nvml_available:
        pynvml.nvmlShutdown()

CudaPlatform = NvmlCudaPlatform if nvml_available else NonNvmlCudaPlatform

try:
    from sphinx.ext.autodoc.mock import _MockModule

    if not isinstance(pynvml, _MockModule):
        CudaPlatform.log_warnings()
except ModuleNotFoundError:
    CudaPlatform.log_warnings()
