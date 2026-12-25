"""Startup warmup of the vision tower on every rank, from synthetic images."""

import logging
from typing import List, Protocol, runtime_checkable

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import (
    get_parallel,
    get_serving,
    is_multimodal_disabled,
    is_pure_pd_decode,
)
from sglang.srt.utils import log_info_on_rank0

logger = logging.getLogger(__name__)

# Merged tokens per image side. Arbitrary small size; on Qwen3-VL it is the grid
# the processor gives the 32x32 image of the HTTP startup warmup.
_QWEN_VL_WARMUP_MERGED_SIDE = 8


@runtime_checkable
class VisionWarmupModel(Protocol):
    use_data_parallel: bool

    def vision_warmup_items(self, *, num_images: int) -> List[MultimodalDataItem]:
        """Synthetic images in the processor's layout; empty on a rank without the tower."""
        ...

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor: ...


def qwen_vl_warmup_items(
    *, vision_config, num_images: int, device: torch.device
) -> List[MultimodalDataItem]:
    """Images in the Qwen-VL processor's layout: flattened patches and a grid."""
    side = _QWEN_VL_WARMUP_MERGED_SIDE * vision_config.spatial_merge_size
    patch_dim = (
        vision_config.in_channels
        * vision_config.temporal_patch_size
        * vision_config.patch_size**2
    )
    generator = torch.Generator().manual_seed(0)
    return [
        MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.randn(side * side, patch_dim, generator=generator).to(device),
            model_specific_data={"image_grid_thw": torch.tensor([[1, side, side]])},
        )
        for _ in range(num_images)
    ]


def _should_warm(*, use_data_parallel: bool) -> bool:
    """Only where the one-image HTTP warmup misses a rank; elsewhere it would only
    delay startup. Skipping the server warmup skips this too."""
    if get_serving().skip_server_warmup:
        return False
    # Measured on B200: under the ViT CUDA graph, capturing each new size dominates
    # a first call, and warming another size costs more startup than it saves.
    if envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.get():
        return False
    parallel = get_parallel()
    return parallel.num_dp_ranks > 1 or (
        use_data_parallel and parallel.attn_tp_size > 1
    )


@torch.no_grad()
def warmup_vision_encoder(model: torch.nn.Module) -> None:
    """Encode one synthetic image per encoder shard through the serving path."""
    # Decided by the model class and config, alike on every rank: the
    # data-parallel encoder all-gathers, so a rank that skipped would hang the others.
    if (
        is_pure_pd_decode()
        or is_multimodal_disabled()
        or not isinstance(model, VisionWarmupModel)
        or not _should_warm(use_data_parallel=model.use_data_parallel)
    ):
        return
    num_images = get_parallel().attn_tp_size if model.use_data_parallel else 1
    items = model.vision_warmup_items(num_images=num_images)
    if not items:
        return
    model.get_image_feature(items)
    log_info_on_rank0(
        logger,
        f"Vision encoder warmup: {len(items)} image(s) of grid "
        f"{items[0].image_grid_thw.tolist()[0]}",
    )
