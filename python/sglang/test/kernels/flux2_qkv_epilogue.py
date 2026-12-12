import torch

from sglang.multimodal_gen.runtime.layers.layernorm import (
    RMSNorm,
    apply_qk_norm_with_optional_rope,
)

DEVICE = "cuda"
DTYPE = torch.bfloat16
HEAD_DIM = 128


def _packed_qkv(tokens: int, heads: int, generator: torch.Generator):
    source = [
        torch.randn(
            (1, tokens, heads, HEAD_DIM),
            dtype=DTYPE,
            device=DEVICE,
            generator=generator,
        )
        for _ in range(3)
    ]
    packed = torch.cat([tensor.flatten(2) for tensor in source], dim=-1)
    views = [
        tensor.unflatten(-1, (heads, HEAD_DIM)) for tensor in packed.chunk(3, dim=-1)
    ]
    assert all(not tensor.is_contiguous() for tensor in views)
    return views


def make_case(img_tokens: int, txt_tokens: int, heads: int, seed: int | None = None):
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(20260831 + img_tokens if seed is None else seed)
    img_qkv = _packed_qkv(img_tokens, heads, generator)
    txt_qkv = _packed_qkv(txt_tokens, heads, generator)
    norms = [
        RMSNorm(HEAD_DIM, eps=1e-6).to(device=DEVICE, dtype=DTYPE) for _ in range(4)
    ]
    for norm in norms:
        norm.weight.data.normal_(generator=generator)
    angles = torch.randn(
        (img_tokens + txt_tokens, HEAD_DIM // 2),
        device=DEVICE,
        generator=generator,
    )
    cache = torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()
    return img_qkv, txt_qkv, norms, cache


def reference(img_qkv, txt_qkv, norms, cache):
    txt_tokens = txt_qkv[0].shape[1]
    img_reference = [tensor.contiguous() for tensor in img_qkv]
    txt_reference = [tensor.contiguous() for tensor in txt_qkv]
    txt_reference[0], txt_reference[1] = apply_qk_norm_with_optional_rope(
        txt_reference[0],
        txt_reference[1],
        norms[2],
        norms[3],
        HEAD_DIM,
        cache,
        is_neox=False,
    )
    img_reference[0], img_reference[1] = apply_qk_norm_with_optional_rope(
        img_reference[0],
        img_reference[1],
        norms[0],
        norms[1],
        HEAD_DIM,
        cache,
        is_neox=False,
        position_offset=txt_tokens,
    )
    return tuple(
        torch.cat([txt_reference[index], img_reference[index]], dim=1)
        for index in range(3)
    )


def invoke(backend, img_qkv, txt_qkv, norms, cache, **kwargs):
    return backend(
        *img_qkv,
        *txt_qkv,
        norms[0].weight,
        norms[1].weight,
        norms[2].weight,
        norms[3].weight,
        cache,
        1e-6,
        1e-6,
        **kwargs,
    )
