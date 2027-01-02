import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

NORM_CTRL_HIDDEN_SIZE = 2304
NORM_CTRL_ATTN_RES_MAX_TOKENS = 64
NORM_CTRL_ATTN_RES_MAX_BLOCKS = 4
NORM_CTRL_LOOP_MAX_TOKENS = 32
NORM_CTRL_LOOP_MAX_BLOCKS = 3
NORM_CTRL_LOOP_PREV_BLOCKS = 2
NORM_CTRL_GATE_RANK = 64


@cache_once
def _module():
    if not current_arch().is_sm(12):
        raise RuntimeError("inkling2_norm_ctrl_sm120 requires NVIDIA SM12x")
    return load_jit(
        "inkling2_norm_ctrl_sm120",
        cuda_files=["inkling2/norm_ctrl_sm120.cuh"],
        cuda_wrappers=[
            (
                "attn_res_norm_bf16",
                "inkling2_norm_ctrl_sm120::attn_res_norm_bf16",
            ),
            (
                "pre_attn_mix_cross_s1",
                "inkling2_norm_ctrl_sm120::pre_attn_mix_cross_s1",
            ),
            (
                "pre_mlp_mix_s1",
                "inkling2_norm_ctrl_sm120::pre_mlp_mix_s1",
            ),
            (
                "ctrl_bottleneck_rmsnorm",
                "inkling2_norm_ctrl_sm120::ctrl_bottleneck_rmsnorm",
            ),
        ],
    )


def _pad_blocks(blocks, max_blocks: int, *, min_blocks: int = 0):
    if not (min_blocks <= len(blocks) <= max_blocks):
        raise ValueError(
            f"expected between {min_blocks} and {max_blocks} blocks, got {len(blocks)}"
        )
    return (*blocks, *(None,) * (max_blocks - len(blocks)))


def attn_res_norm_bf16(
    blocks,
    partial,
    addend,
    scaled_queries,
    norm_w,
    *,
    eps=1e-6,
    norm_eps=1e-6,
):
    b0, b1, b2, b3 = _pad_blocks(blocks, NORM_CTRL_ATTN_RES_MAX_BLOCKS)
    q = scaled_queries.unsqueeze(0) if scaled_queries.ndim == 1 else scaled_queries
    nw = norm_w.unsqueeze(0) if norm_w.ndim == 1 else norm_w
    num_q = q.shape[0]
    tokens, width = partial.shape
    out = torch.empty(
        (num_q, tokens, width), dtype=torch.bfloat16, device=partial.device
    )
    if tokens:
        _module().attn_res_norm_bf16(
            b0,
            b1,
            b2,
            b3,
            partial,
            addend,
            q,
            nw,
            out,
            eps,
            norm_eps,
        )
    return out


def loop_pre_attn_rmsnorm(
    blocks,
    partial,
    attn_q,
    prev_blocks,
    cross_q,
    ctrl_weights,
    norm_w,
    *,
    is_local,
    eps=1e-6,
    norm_eps=1e-6,
):
    b0, b1, b2 = _pad_blocks(blocks, NORM_CTRL_LOOP_MAX_BLOCKS, min_blocks=1)
    if len(prev_blocks) != NORM_CTRL_LOOP_PREV_BLOCKS:
        raise ValueError(
            f"loop_pre_attn_rmsnorm requires exactly {NORM_CTRL_LOOP_PREV_BLOCKS} "
            f"prev_blocks, got {len(prev_blocks)}"
        )
    tokens, width = partial.shape
    dev = partial.device
    q_attn = attn_q.unsqueeze(0) if attn_q.ndim == 1 else attn_q
    prev0, prev1 = prev_blocks
    mix_qkv = torch.empty(
        (1 if is_local else 3, tokens, width), dtype=torch.float32, device=dev
    )
    msg_buf = torch.empty((4, tokens, width), dtype=torch.float32, device=dev)
    out = torch.empty((3, tokens, width), dtype=torch.bfloat16, device=dev)
    if tokens == 0:
        return out, msg_buf[3]

    cat_3x = torch.empty((3, tokens, 2 * width), dtype=torch.bfloat16, device=dev)
    mod = _module()
    mod.pre_attn_mix_cross_s1(
        b0,
        b1,
        b2,
        partial,
        q_attn,
        prev0,
        prev1,
        cross_q,
        mix_qkv,
        msg_buf,
        cat_3x,
        is_local,
        eps,
    )
    down, gain, forget = ctrl_weights
    nw = norm_w.unsqueeze(0) if norm_w.ndim == 1 else norm_w
    h_buf = torch.empty(
        (3, tokens, NORM_CTRL_GATE_RANK), dtype=torch.bfloat16, device=dev
    )
    fg_buf = torch.empty((3, tokens, 2 * width), dtype=torch.float32, device=dev)
    mod.ctrl_bottleneck_rmsnorm(
        cat_3x,
        down[:3],
        gain[:3],
        forget[:3],
        mix_qkv,
        msg_buf[:3],
        nw,
        h_buf,
        fg_buf,
        out,
        norm_eps,
    )
    return out, msg_buf[3]


def loop_pre_mlp_rmsnorm(
    blocks,
    partial,
    addend,
    mlp_q,
    mlp_msg,
    ctrl_weights,
    norm_w,
    *,
    eps=1e-6,
    norm_eps=1e-6,
):
    b0, b1, b2 = _pad_blocks(blocks, NORM_CTRL_LOOP_MAX_BLOCKS, min_blocks=1)
    tokens, width = partial.shape
    dev = partial.device
    out = torch.empty((1, tokens, width), dtype=torch.bfloat16, device=dev)
    if tokens == 0:
        return out[0]

    q_mlp = mlp_q.unsqueeze(0) if mlp_q.ndim == 1 else mlp_q
    mix_mlp = torch.empty((tokens, width), dtype=torch.float32, device=dev)
    cat_1x = torch.empty((1, tokens, 2 * width), dtype=torch.bfloat16, device=dev)
    mod = _module()
    mod.pre_mlp_mix_s1(
        b0,
        b1,
        b2,
        partial,
        addend,
        q_mlp,
        mlp_msg,
        mix_mlp,
        cat_1x,
        eps,
    )
    down, gain, forget = ctrl_weights
    sl = slice(3, 4) if down.shape[0] == 4 else slice(0, 1)
    nw = norm_w.unsqueeze(0) if norm_w.ndim == 1 else norm_w
    h_buf = torch.empty(
        (1, tokens, NORM_CTRL_GATE_RANK), dtype=torch.bfloat16, device=dev
    )
    fg_buf = torch.empty((1, tokens, 2 * width), dtype=torch.float32, device=dev)
    mod.ctrl_bottleneck_rmsnorm(
        cat_1x,
        down[sl],
        gain[sl],
        forget[sl],
        mix_mlp.unsqueeze(0),
        mlp_msg.unsqueeze(0),
        nw,
        h_buf,
        fg_buf,
        out,
        norm_eps,
    )
    return out[0]
