import os

import torch
import torch.nn.functional as F

from sglang.srt.multimodal.deepseek_v41_image_processing import prepare_image

ENV_ON_DEVICE_PREPROCESS = "SGLANG_NPU_DSV4_ON_DEVICE_PREPROCESS"


def is_npu_dsv4_on_device_preprocess_enabled() -> bool:
    return os.environ.get(ENV_ON_DEVICE_PREPROCESS, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def prepare_image_npu(image, args):
    pixels_hwc, plan, n_llm_h, n_llm_w = prepare_image(image, args)
    pixels = torch.from_numpy(pixels_hwc).permute(2, 0, 1).contiguous()
    return pixels, plan, n_llm_h, n_llm_w


def _bicubic_round_pass(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if x.shape[-2:] == size:
        return x
    if x.shape[-1] == 1 and size[1] != 1 and x.shape[-2] == size[0]:
        return x.expand(-1, -1, -1, size[1]).contiguous()
    if x.shape[-2] == 1 and size[0] != 1 and x.shape[-1] == size[1]:
        return x.expand(-1, -1, size[0], -1).contiguous()
    return (
        F.interpolate(x, size=size, mode="bicubic", align_corners=False, antialias=True)
        .round()
        .clamp_(0, 255)
    )


def materialize_image_npu(
    pixels: torch.Tensor, plan: dict, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    if pixels.dim() != 3 or pixels.shape[0] != 3:
        raise ValueError("pixels must have shape [3, H, W]")

    x = pixels.unsqueeze(0).to(torch.float32)
    target_w = plan["resize_w"]
    target_h = plan["resize_h"]
    for size in ((x.shape[-2], target_w), (target_h, target_w)):
        x = _bicubic_round_pass(x, size)

    top = plan["top"]
    left = plan["left"]
    x = F.pad(
        x,
        (
            left,
            plan["width"] - target_w - left,
            top,
            plan["height"] - target_h - top,
        ),
        value=127.0,
    )
    x = x.mul_(1.0 / 127.5).sub_(1.0).to(dtype)

    p = plan["patch_size"]
    h = plan["height"] // p
    w = plan["width"] // p
    return x.reshape(3, h, p, w, p).permute(1, 3, 0, 2, 4).reshape(h * w, 3, p, p)


def preprocess_image_npu(
    image, args, device="cpu", dtype: torch.dtype = torch.bfloat16
):
    pixels, plan, n_llm_h, n_llm_w = prepare_image_npu(image, args)
    pixels = pixels.to(device)
    patches = materialize_image_npu(pixels, plan, dtype=dtype)
    n_vit_h = plan["height"] // plan["patch_size"]
    n_vit_w = plan["width"] // plan["patch_size"]
    return patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w
