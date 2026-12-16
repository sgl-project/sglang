# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-ascend: https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/platform.py

import os
import sys
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import torch

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.platforms.interface import (
    AttentionBackendEnum,
    Platform,
    PlatformEnum,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


def _mindiesd_opp_paths() -> list[str]:
    if torch.npu.is_initialized() or "mindiesd" in sys.modules:
        return []

    from sglang.multimodal_gen.runtime.server_args import get_global_server_args

    try:
        args = get_global_server_args()
    except ValueError:
        return []

    backends = set(args.component_attention_backends.values())
    backends.add((args.attention_backend or "").lower())
    for roles in args.component_attention_backend_roles.values():
        backends.update(roles.values())
    precision = (args.attention_backend_config or {}).get("precision")
    quantized_fa = "fa" in backends and precision not in (None, "bf16")
    if not quantized_fa and "ascend_sparse_attn" not in backends:
        return []

    # Each CANN vendor root contains op_impl. Locate it without importing
    # mindiesd, which can initialize the default NPU before rank binding.
    spec = find_spec("mindiesd")
    if spec is None or not spec.submodule_search_locations:
        return []  # Leave missing SDK diagnostics to the selected backend.
    root = Path(spec.submodule_search_locations[0]).resolve()
    return sorted(str(p.parent) for p in root.rglob("op_impl") if p.is_dir())


class NPUPlatformBase(Platform):
    _enum = PlatformEnum.NPU
    device_name: str = "npu"
    device_type: str = "npu"
    dispatch_key: str = "NPU"

    @classmethod
    @lru_cache(maxsize=1)
    def is_float64_supported(cls) -> bool:
        return False

    def tensor_on_device(self, t: torch.Tensor) -> bool:
        return t.is_npu

    @classmethod
    def get_local_torch_device(cls) -> torch.device:
        return torch.device(f"npu:{envs.LOCAL_RANK}")

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        # CANN 9.2 can cache the vendor list on the first set_device.
        # MindIE-SD will add its own paths permanently when imported.
        paths = _mindiesd_opp_paths()
        if not paths:
            return super().set_device(device)

        import sgl_kernel_npu  # noqa: F401 - registers its bundled operators

        from sglang.srt.utils.common import temp_set_env

        existing = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep)
        opp_path = os.pathsep.join(dict.fromkeys(paths + [p for p in existing if p]))
        with temp_set_env(ASCEND_CUSTOM_OPP_PATH=opp_path):
            super().set_device(device)

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return str(torch.npu.get_device_name(device_id))

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        device_props = torch.npu.get_device_properties(device_id)
        return int(device_props.total_memory)

    @classmethod
    def inference_mode(cls):
        # npu kernels in diffusion paths may need tensor version counters
        return torch.no_grad()

    @classmethod
    def is_full_nvlink(cls, physical_device_ids: list[int]) -> bool:
        logger.exception(
            "NVLink detection not possible, as context support was"
            " not found. Assuming no NVLink available."
        )
        return False

    @classmethod
    def get_available_gpu_memory(
        cls,
        device_id: int | None = None,
        distributed: bool = False,
        empty_cache: bool = True,
        cpu_group: Any = None,
    ) -> float:
        if empty_cache:
            torch.npu.empty_cache()

        if device_id is None:
            device_id = torch.npu.current_device()

        free_gpu_memory, _ = torch.npu.mem_get_info(device_id)

        if distributed:
            import torch.distributed as dist

            tensor = torch.tensor(free_gpu_memory, dtype=torch.float32, device="npu")
            dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=cpu_group)
            free_gpu_memory = float(tensor.item())

        return free_gpu_memory / (1 << 30)

    @classmethod
    def get_current_memory_usage(
        cls, device: torch.types.Device | None = None
    ) -> float:
        torch.npu.reset_peak_memory_stats(device)
        return float(torch.npu.max_memory_allocated(device))

    @classmethod
    def get_attn_backend_cls_str(
        cls,
        selected_backend: AttentionBackendEnum | None,
        head_size: int,
        dtype: torch.dtype,
    ) -> str:
        if selected_backend == AttentionBackendEnum.FA:
            from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_fa import (
                AscendFABackend,
            )
            from sglang.multimodal_gen.runtime.server_args import get_global_server_args

            try:
                server_args = get_global_server_args()
            except ValueError:
                # Standalone native FA does not require global server arguments.
                pass
            else:
                AscendFABackend.prepare_for_server_args(server_args)
            logger.info("Using Ascend Flash Attention backend.")
            return "sglang.multimodal_gen.runtime.layers.attention.backends.ascend_fa.AscendFABackend"

        elif selected_backend == AttentionBackendEnum.ASCEND_SPARSE_ATTN:
            from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_sparse_attn import (  # noqa: F401
                AscendSparseAttentionBackend,
            )

            logger.info("Using Ascend sparse attention backend")
            return "sglang.multimodal_gen.runtime.layers.attention.backends.ascend_sparse_attn.AscendSparseAttentionBackend"

        elif selected_backend == AttentionBackendEnum.LASER_ATTN:
            try:
                from sglang.multimodal_gen.runtime.layers.attention.backends.laser_attn import (  # noqa: F401
                    LaserAttentionBackend,
                )

                logger.info("Using Laser Attention backend")

                return "sglang.multimodal_gen.runtime.layers.attention.backends.laser_attn.LaserAttentionBackend"
            except ImportError as e:
                logger.error(f"Failed to import Laser Attention backend: {e}")
                raise ImportError(
                    "Laser Attention backend is not installed. "
                    "It requires the `sgl_kernel_npu` package with the attention.laser_attention operator. "
                    "Manual installation from source is required. See https://github.com/sgl-project/sgl-kernel-npu."
                ) from e

        elif selected_backend == AttentionBackendEnum.BLOCK_SPARSE_ATTN:
            try:
                from sglang.multimodal_gen.runtime.layers.attention.backends.block_sparse_attn import (  # noqa: F401
                    BlockSparseAttentionBackend,
                )

                logger.info("Using Block Sparse Attention backend")

                return "sglang.multimodal_gen.runtime.layers.attention.backends.block_sparse_attn.BlockSparseAttentionBackend"
            except ImportError as e:
                logger.error(f"Failed to import Block Sparse Attention backend: {e}")
                raise ImportError(
                    "Block Sparse Attention backend is not installed. "
                    "It requires `attentions` for sparse block estimation and `sgl_kernel_npu` "
                    "for block-sparse attention. "
                    "Manual installation from source is required. See https://github.com/sgl-project/sgl-kernel-npu."
                ) from e

        elif selected_backend == AttentionBackendEnum.RAIN_FUSION_ATTN:
            try:
                from sglang.multimodal_gen.runtime.layers.attention.backends.rain_fusion_attn import (  # noqa: F401
                    RainFusionAttentionBackend,
                )

                logger.info("Using Rain Fusion Attention backend")

                return "sglang.multimodal_gen.runtime.layers.attention.backends.rain_fusion_attn.RainFusionAttentionBackend"
            except ImportError as e:
                logger.error(f"Failed to import Rain Fusion Attention backend: {e}")
                raise ImportError(
                    "Rain Fusion Attention backend is not installed. "
                    "It requires the `attentions` module which can be installed along with sgl_kernel_npu. "
                    "Manual installation from source is required. See https://github.com/sgl-project/sgl-kernel-npu."
                ) from e

        logger.info("Using Torch SDPA backend.")
        return (
            "sglang.multimodal_gen.runtime.layers.attention.backends.sdpa.SDPABackend"
        )

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return "sglang.multimodal_gen.runtime.distributed.device_communicators.cuda_communicator.CudaCommunicator"  # noqa

    @classmethod
    def get_all_to_all_communicator_cls(cls) -> str:
        return (
            "sglang.multimodal_gen.runtime.distributed.device_communicators."
            "cpu_communicator.CpuCommunicator"
        )

    @classmethod
    def enable_dit_layerwise_offload_by_default(cls) -> bool:
        """Whether automatic DiT layerwise offload is enabled on this platform."""
        return False
