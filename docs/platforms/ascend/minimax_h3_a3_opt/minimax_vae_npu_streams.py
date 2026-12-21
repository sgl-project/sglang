#!/usr/bin/env python3
"""Run exact single-tile VAE graph replay on Ascend streams."""

from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
import json
from copy import copy
from threading import Lock
from os import environ

import torch


_QK_MODE = "viewsign"
MIB = 1 << 20
GRAPH_COUNTS = (1, 4, 6, 8)


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}), flush=True)


@contextmanager
def matched_npu_settings():
    import torch_npu

    if environ.get("TASK_QUEUE_ENABLE") not in ("0", "1") or environ.get("ASCEND_LAUNCH_BLOCKING") == "1":
        raise RuntimeError("VAE graph probe needs TASK_QUEUE_ENABLE=0 or 1 and ASCEND_LAUNCH_BLOCKING unset or 0")
    npu = torch_npu.npu
    option = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    if isinstance(option, bytes):
        option = option.decode("ascii")
    if option not in ("enable", "disable"):
        raise RuntimeError(f"cannot restore the NPU internal format setting {option!r}")
    with ExitStack() as restore:
        if option == "enable":
            npu.config.allow_internal_format = False
            restore.callback(setattr, npu.config, "allow_internal_format", True)
        if not npu.is_jit_compile_false():
            npu.set_compile_mode(jit_compile=False)
            restore.callback(npu.set_compile_mode, jit_compile=True)
        yield


def decoder_fingerprint(vae):
    return tuple((id(value), value.data_ptr(), value.dtype, value.device)
                 for module in (vae.post_quant_conv, vae.decoder)
                 for value in (*module.parameters(), *module.buffers()))


def bits_equal(reference, actual):
    if reference.shape != actual.shape or reference.dtype != actual.dtype:
        return False
    if reference.dtype == torch.bfloat16:
        bits = torch.int16
    elif reference.dtype == torch.float32:
        bits = torch.int32
    else:
        raise ValueError(f"unexpected decoder dtype {reference.dtype}")
    return torch.equal(reference.cpu().contiguous().view(bits), actual.cpu().contiguous().view(bits))


@dataclass
class GraphSlot:
    stream: object
    graph: object
    static_input: torch.Tensor
    static_output: torch.Tensor


class GraphMemoryBudgetExceeded(RuntimeError):
    """The local graph would breach its reserved-memory budget before tile gathering."""



class _VAEGraphMismatch(RuntimeError):
    """图槽或并发回放与官方单块计算不一致。"""


def _joined_forward(attn, api):
    def forward(x, rope):
        batch, seq, _ = x.shape
        qkv = attn.to_qkv(x).view(batch, seq, attn.heads, 3 * attn.dim_head)
        # 每头有 Q、K、V 三段，保留原始 V 步长并仅取前两段。
        triples = qkv.view(batch, seq, attn.heads, 3, attn.dim_head)
        v = triples[:, :, :, 2]
        pair = api._fp32_norm(attn.norm_q, triples[:, :, :, :2])
        rope = (rope[0].unsqueeze(2), rope[1].unsqueeze(2))
        # 负号已随半区正弦系数计算。两次乘法与加法保留各自的舍入点。
        c, s = (part.to(pair.dtype) for part in rope)
        width = c.shape[-1]
        prefix = pair[..., :width]
        left, right = torch.chunk(prefix, 2, dim=-1)
        other = torch.cat((right, left), dim=-1)
        rotated = prefix * c
        rotated.add_(other.mul_(s))
        pair = rotated if width == pair.shape[-1] else torch.cat((rotated, pair[..., width:]), dim=-1)
        q, k = pair[:, :, :, 0], pair[:, :, :, 1]
        y = api.F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return attn.to_out(y.transpose(1, 2).reshape(batch, seq, -1))
    return forward


def _local_module(module):
    # 仅复制 Python 模块外壳和子模块表。模型参数和缓冲区只读共享。
    local = copy(module)
    local.__dict__["_modules"] = module._modules.copy()
    return local


def _joined_decode(vae):
    from vllm_omni.diffusion.models.minimax_h3 import image_vae as api

    blocks = vae.decoder.transformer_blocks
    if (type(vae.decoder) is not api._ViT2dDecoder or type(blocks) is not torch.nn.ModuleList
            or len(blocks) != 24 or vae.training):
        return None
    local = _local_module(vae.decoder)
    position = vae.decoder.pos_embed
    if type(position) is not api._RotaryEmbedding2d or "forward" in vars(position):
        return None

    def signed_table(ids):
        cos, sin = position(ids)
        lo, hi = torch.chunk(sin, 2, dim=-1)
        return cos, torch.cat((-lo, hi), dim=-1)

    local._modules["pos_embed"] = _local_module(position)
    local.pos_embed.forward = signed_table
    layers = _local_module(blocks)
    local._modules["transformer_blocks"] = layers
    for i, block in enumerate(blocks):
        a = block.attn
        if (type(a) is not api._Attention or "forward" in vars(a) or a.training
                or any(type(n) is not torch.nn.RMSNorm or n.elementwise_affine
                       or n.normalized_shape != (a.dim_head,) for n in (a.norm_q, a.norm_k))
                or a.norm_q.eps != a.norm_k.eps):
            return None
        layer = _local_module(block)
        layer._modules["attn"] = _local_module(a)
        layer.attn.forward = _joined_forward(a, api)
        layers._modules[str(i)] = layer

    def decode(tile):
        return local(vae.post_quant_conv(tile.squeeze(2))).unsqueeze(2)
    return decode


def _fused_batched_decode(vae):
    import torch_npu
    from vllm_omni.diffusion.models.minimax_h3 import image_vae as api

    blocks = vae.decoder.transformer_blocks
    if (type(vae.decoder) is not api._ViT2dDecoder or type(blocks) is not torch.nn.ModuleList
            or len(blocks) != 24 or vae.training):
        return None
    local = _local_module(vae.decoder)
    layers = _local_module(blocks)
    local._modules["transformer_blocks"] = layers
    dim_head = blocks[0].attn.dim_head
    ones_dh = torch.ones(dim_head, device=vae.device, dtype=torch.bfloat16)
    rope_cache = {}
    orig_pos = vae.decoder.pos_embed

    def cached_pos(ids):
        key = (tuple(ids.shape), ids.dtype, ids.device)
        hit = rope_cache.get(key)
        if hit is None:
            c, s_t = orig_pos(ids)
            hit = (c.to(torch.bfloat16).contiguous(), s_t.to(torch.bfloat16).contiguous())
            rope_cache[key] = hit
        return hit

    local._modules["pos_embed"] = _local_module(orig_pos)
    local.pos_embed.forward = cached_pos

    use_vae_nz = environ.get("MINIMAX_H3_VAE_NZ", "1") == "1"

    def wrap_lin(lin):
        if not use_vae_nz or not isinstance(lin, torch.nn.Linear):
            return lin
        w = lin.weight.detach()
        if w.dtype != torch.bfloat16:
            w = w.to(torch.bfloat16)
        prev_fmt = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
        if isinstance(prev_fmt, bytes):
            prev_fmt = prev_fmt.decode("ascii")
        if prev_fmt != "enable":
            torch_npu.npu.config.allow_internal_format = True
        try:
            nz = torch_npu.npu_format_cast(w.t().contiguous(), 29)
        finally:
            if prev_fmt != "enable":
                torch_npu.npu.config.allow_internal_format = False
        b = lin.bias.detach().float().contiguous() if lin.bias is not None else None
        k_in, n_out = int(w.shape[1]), int(w.shape[0])
        if b is not None:
            def fn(x, _nz=nz, _b=b, _k=k_in, _n=n_out):
                y = torch_npu.npu_grouped_matmul([x.reshape(-1, _k)], [_nz], bias=[_b], split_item=0, group_type=-1)[0]
                return y.view(*x.shape[:-1], _n)
        else:
            def fn(x, _nz=nz, _k=k_in, _n=n_out):
                y = torch_npu.npu_grouped_matmul([x.reshape(-1, _k)], [_nz], split_item=0, group_type=-1)[0]
                return y.view(*x.shape[:-1], _n)
        return fn

    def make_block_fwd(blk):
        a = blk.attn
        norm1_w, norm1_eps = blk.norm1.weight, blk.norm1.eps
        norm2_w, norm2_eps = blk.norm2.weight, blk.norm2.eps
        qk_eps = a.norm_q.eps
        scale1, scale2 = blk.scale1, blk.scale2
        heads, dh = a.heads, a.dim_head
        to_qkv, to_out = wrap_lin(a.to_qkv), wrap_lin(a.to_out)
        w1, w2 = wrap_lin(blk.ff.w1), wrap_lin(blk.ff.w2)

        def fwd(x, rope):
            h = torch_npu.npu_rms_norm(x, norm1_w, epsilon=norm1_eps)[0]
            bs, seq, _ = h.shape
            qkv = to_qkv(h).view(bs, seq, heads, 3, dh)
            v = qkv[:, :, :, 2]
            pair = torch_npu.npu_rms_norm(qkv[:, :, :, :2].contiguous(), ones_dh, epsilon=qk_eps)[0]
            q, k = pair[:, :, :, 0], pair[:, :, :, 1]
            cos_b, sin_b = rope
            rot_dim = cos_b.shape[-1]
            if rot_dim == dh:
                q = torch_npu.npu_rotary_mul(q, cos_b, sin_b)
                k = torch_npu.npu_rotary_mul(k, cos_b, sin_b)
            else:
                q = torch.cat((torch_npu.npu_rotary_mul(q[..., :rot_dim].contiguous(), cos_b, sin_b), q[..., rot_dim:]), dim=-1)
                k = torch.cat((torch_npu.npu_rotary_mul(k[..., :rot_dim].contiguous(), cos_b, sin_b), k[..., rot_dim:]), dim=-1)
            y = api.F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            x = x + to_out(y.transpose(1, 2).reshape(bs, seq, -1)) * scale1
            h2 = torch_npu.npu_rms_norm(x, norm2_w, epsilon=norm2_eps)[0]
            ff_out = w2(torch_npu.npu_swiglu(w1(h2), dim=-1))
            return x + ff_out * scale2

        return fwd

    for i, block in enumerate(blocks):
        a = block.attn
        if (type(a) is not api._Attention or "forward" in vars(a) or "forward" in vars(block) or a.training
                or any(type(n) is not torch.nn.RMSNorm or n.elementwise_affine
                       or n.normalized_shape != (dim_head,) for n in (a.norm_q, a.norm_k))
                or a.norm_q.eps != a.norm_k.eps):
            return None
        layer = _local_module(block)
        layer.forward = make_block_fwd(block)
        layers._modules[str(i)] = layer

    def decode_batch(z_batch):
        return local(vae.post_quant_conv(z_batch))

    return decode_batch


_VAE_TRITON_KERNELS = None


def _get_vae_triton_kernels():
    global _VAE_TRITON_KERNELS
    if _VAE_TRITON_KERNELS is not None:
        return _VAE_TRITON_KERNELS
    import triton
    import triton.language as tl

    @triton.jit
    def vae_qkv_norm_rope32_fast(
        qkv_ptr, cos_ptr, sin_ptr,
        oq_ptr, ok_ptr, ov_ptr,
        B, eps: tl.constexpr, WORK: tl.constexpr,
    ):
        total = B * 16
        c64 = tl.arange(0, 64)
        for bh in range(tl.program_id(0), total, WORK):
            h = bh % 16
            b = bh // 16
            for blk in range(4):
                s0 = blk * 64
                cb0 = tl.load(tl.make_block_ptr(cos_ptr + s0 * 32, shape=(64, 32), strides=(32, 1), offsets=(0, 0), block_shape=(64, 16), order=(1, 0))).to(tl.float32)
                cb1 = tl.load(tl.make_block_ptr(cos_ptr + s0 * 32, shape=(64, 32), strides=(32, 1), offsets=(0, 16), block_shape=(64, 16), order=(1, 0))).to(tl.float32)
                sb0 = tl.load(tl.make_block_ptr(sin_ptr + s0 * 32, shape=(64, 32), strides=(32, 1), offsets=(0, 0), block_shape=(64, 16), order=(1, 0))).to(tl.float32)
                sb1 = tl.load(tl.make_block_ptr(sin_ptr + s0 * 32, shape=(64, 32), strides=(32, 1), offsets=(0, 16), block_shape=(64, 16), order=(1, 0))).to(tl.float32)
                sb = (b * 261 + s0) * 3072 + h * 192
                db = (bh * 261 + s0) * 64
                q0 = tl.load(tl.make_block_ptr(qkv_ptr + sb, shape=(64, 192), strides=(3072, 1), offsets=(0, 0), block_shape=(64, 16), order=(1, 0))).to(tl.float32)
                q1 = tl.load(tl.make_block_ptr(qkv_ptr + sb, shape=(64, 192), strides=(3072, 1), offsets=(0, 16), block_shape=(64, 16), order=(1, 0))).to(tl.float32)
                qp = tl.load(tl.make_block_ptr(qkv_ptr + sb, shape=(64, 192), strides=(3072, 1), offsets=(0, 32), block_shape=(64, 32), order=(1, 0))).to(tl.float32)
                qrs = tl.rsqrt((tl.sum(q0 * q0, axis=1) + tl.sum(q1 * q1, axis=1) + tl.sum(qp * qp, axis=1)) / 64.0 + eps)[:, None]
                q0 = (q0 * qrs).to(tl.bfloat16).to(tl.float32)
                q1 = (q1 * qrs).to(tl.bfloat16).to(tl.float32)
                tl.store(tl.make_block_ptr(oq_ptr + db, shape=(64, 64), strides=(64, 1), offsets=(0, 0), block_shape=(64, 16), order=(1, 0)), (q0 * cb0 - q1 * sb0).to(tl.bfloat16))
                tl.store(tl.make_block_ptr(oq_ptr + db, shape=(64, 64), strides=(64, 1), offsets=(0, 16), block_shape=(64, 16), order=(1, 0)), (q1 * cb1 + q0 * sb1).to(tl.bfloat16))
                tl.store(tl.make_block_ptr(oq_ptr + db, shape=(64, 64), strides=(64, 1), offsets=(0, 32), block_shape=(64, 32), order=(1, 0)), (qp * qrs).to(tl.bfloat16))
                k0 = tl.load(tl.make_block_ptr(qkv_ptr + sb, shape=(64, 192), strides=(3072, 1), offsets=(0, 64), block_shape=(64, 16), order=(1, 0))).to(tl.float32)
                k1 = tl.load(tl.make_block_ptr(qkv_ptr + sb, shape=(64, 192), strides=(3072, 1), offsets=(0, 80), block_shape=(64, 16), order=(1, 0))).to(tl.float32)
                kp = tl.load(tl.make_block_ptr(qkv_ptr + sb, shape=(64, 192), strides=(3072, 1), offsets=(0, 96), block_shape=(64, 32), order=(1, 0))).to(tl.float32)
                krs = tl.rsqrt((tl.sum(k0 * k0, axis=1) + tl.sum(k1 * k1, axis=1) + tl.sum(kp * kp, axis=1)) / 64.0 + eps)[:, None]
                k0 = (k0 * krs).to(tl.bfloat16).to(tl.float32)
                k1 = (k1 * krs).to(tl.bfloat16).to(tl.float32)
                tl.store(tl.make_block_ptr(ok_ptr + db, shape=(64, 64), strides=(64, 1), offsets=(0, 0), block_shape=(64, 16), order=(1, 0)), (k0 * cb0 - k1 * sb0).to(tl.bfloat16))
                tl.store(tl.make_block_ptr(ok_ptr + db, shape=(64, 64), strides=(64, 1), offsets=(0, 16), block_shape=(64, 16), order=(1, 0)), (k1 * cb1 + k0 * sb1).to(tl.bfloat16))
                tl.store(tl.make_block_ptr(ok_ptr + db, shape=(64, 64), strides=(64, 1), offsets=(0, 32), block_shape=(64, 32), order=(1, 0)), (kp * krs).to(tl.bfloat16))
                vv = tl.load(tl.make_block_ptr(qkv_ptr + sb, shape=(64, 192), strides=(3072, 1), offsets=(0, 128), block_shape=(64, 64), order=(1, 0)))
                tl.store(tl.make_block_ptr(ov_ptr + db, shape=(64, 64), strides=(64, 1), offsets=(0, 0), block_shape=(64, 64), order=(1, 0)), vv)
            r = 256 + tl.arange(0, 8)
            rm = r[:, None] < 261
            so = (b * 261 + r[:, None]) * 3072 + h * 192
            do = (bh * 261 + r[:, None]) * 64
            qv = tl.load(qkv_ptr + so + c64[None, :], mask=rm, other=0.0).to(tl.float32)
            qrs = tl.rsqrt(tl.sum(qv * qv, axis=1) / 64.0 + eps)[:, None]
            tl.store(oq_ptr + do + c64[None, :], (qv * qrs).to(tl.bfloat16), mask=rm)
            kv = tl.load(qkv_ptr + so + 64 + c64[None, :], mask=rm, other=0.0).to(tl.float32)
            krs = tl.rsqrt(tl.sum(kv * kv, axis=1) / 64.0 + eps)[:, None]
            tl.store(ok_ptr + do + c64[None, :], (kv * krs).to(tl.bfloat16), mask=rm)
            vv = tl.load(qkv_ptr + so + 128 + c64[None, :], mask=rm, other=0.0)
            tl.store(ov_ptr + do + c64[None, :], vv, mask=rm)

    @triton.jit
    def vae_res_scale_norm_aligned(
        x_ptr, y_ptr, sc_ptr, nw_ptr, out_x_ptr, out_h_ptr,
        n_rows, eps: tl.constexpr, T: tl.constexpr, WORK: tl.constexpr,
    ):
        c = tl.arange(0, 1024)
        sc = tl.load(sc_ptr + c).to(tl.float32)[None, :]
        nw = tl.load(nw_ptr + c).to(tl.float32)[None, :]
        n_blk = n_rows // T
        for blk in range(tl.program_id(0), n_blk, WORK):
            r0 = blk * T
            xv = tl.load(tl.make_block_ptr(x_ptr + r0 * 1024, shape=(T, 1024), strides=(1024, 1), offsets=(0, 0), block_shape=(T, 1024), order=(1, 0))).to(tl.float32)
            yv = tl.load(tl.make_block_ptr(y_ptr + r0 * 1024, shape=(T, 1024), strides=(1024, 1), offsets=(0, 0), block_shape=(T, 1024), order=(1, 0))).to(tl.float32)
            nx = (xv + yv * sc).to(tl.bfloat16)
            tl.store(tl.make_block_ptr(out_x_ptr + r0 * 1024, shape=(T, 1024), strides=(1024, 1), offsets=(0, 0), block_shape=(T, 1024), order=(1, 0)), nx)
            nxf = nx.to(tl.float32)
            rs = tl.rsqrt(tl.sum(nxf * nxf, axis=1) / 1024.0 + eps)[:, None]
            nh = (nxf * rs * nw).to(tl.bfloat16)
            tl.store(tl.make_block_ptr(out_h_ptr + r0 * 1024, shape=(T, 1024), strides=(1024, 1), offsets=(0, 0), block_shape=(T, 1024), order=(1, 0)), nh)

    _VAE_TRITON_KERNELS = (vae_qkv_norm_rope32_fast, vae_res_scale_norm_aligned)
    return _VAE_TRITON_KERNELS


def _fused_triton_batched_decode(vae, batch_size):
    import torch_npu
    from vllm_omni.diffusion.models.minimax_h3 import image_vae as api

    dec = vae.decoder
    blocks = dec.transformer_blocks
    if (type(dec) is not api._ViT2dDecoder or type(blocks) is not torch.nn.ModuleList
            or len(blocks) != 24 or vae.training or dec.patch_size != 16
            or tuple(dec.register_tokens.shape) != (1, 4, 1024)
            or (batch_size * 261) % 16 != 0):
        return None
    for blk in blocks:
        a = blk.attn
        if (type(a) is not api._Attention or a.heads != 16 or a.dim_head != 64
                or "forward" in vars(a) or "forward" in vars(blk) or a.training
                or any(type(n) is not torch.nn.RMSNorm or n.elementwise_affine
                       or n.normalized_shape != (64,) for n in (a.norm_q, a.norm_k))
                or a.norm_q.eps != a.norm_k.eps):
            return None
    try:
        qkv_k, rsn_k = _get_vae_triton_kernels()
    except Exception:
        return None

    dev = vae.device
    ids = api._token_ids_2d(16, 16, dev, torch.float32)
    ids = torch.cat([ids, ids.new_zeros(1, 5, 2)], dim=1)
    cos_c, sin_c = dec.pos_embed(ids)
    if cos_c.shape[-1] != 32:
        return None
    cos_c = cos_c.to(torch.bfloat16).contiguous()
    sin_c = sin_c.to(torch.bfloat16).contiguous()
    reg_tok = dec.register_tokens.detach().to(torch.bfloat16)

    prev_fmt = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    if isinstance(prev_fmt, bytes):
        prev_fmt = prev_fmt.decode("ascii")
    if prev_fmt != "enable":
        torch_npu.npu.config.allow_internal_format = True
    blocks_data = []
    try:
        for blk in blocks:
            a = blk.attn
            w1_a, w1_b = [c.t().contiguous() for c in blk.ff.w1.weight.detach().to(torch.bfloat16).chunk(2, 0)]
            w1_2nz = [torch_npu.npu_format_cast(w1_a, 29), torch_npu.npu_format_cast(w1_b, 29)]
            b1_2 = [c.detach().float().contiguous() for c in blk.ff.w1.bias.chunk(2, 0)] if blk.ff.w1.bias is not None else None
            w2_nz = torch_npu.npu_format_cast(blk.ff.w2.weight.detach().to(torch.bfloat16).t().contiguous(), 29)
            b2_f = blk.ff.w2.bias.detach().float().contiguous() if blk.ff.w2.bias is not None else None
            blocks_data.append((
                blk.norm1.weight.detach().to(torch.bfloat16).contiguous(), float(blk.norm1.eps),
                a.to_qkv, a.to_out, float(a.norm_q.eps),
                blk.scale1.detach().to(torch.bfloat16).contiguous(),
                blk.norm2.weight.detach().to(torch.bfloat16).contiguous(), float(blk.norm2.eps),
                w1_2nz, b1_2, w2_nz, b2_f,
                blk.scale2.detach().to(torch.bfloat16).contiguous(),
            ))
    finally:
        if prev_fmt != "enable":
            torch_npu.npu.config.allow_internal_format = False

    oq_buf = torch.empty((batch_size, 16, 261, 64), device=dev, dtype=torch.bfloat16)
    ok_buf = torch.empty((batch_size, 16, 261, 64), device=dev, dtype=torch.bfloat16)
    ov_buf = torch.empty((batch_size, 16, 261, 64), device=dev, dtype=torch.bfloat16)
    x_buf = torch.empty((batch_size, 261, 1024), device=dev, dtype=torch.bfloat16)
    h_buf = torch.empty((batch_size, 261, 1024), device=dev, dtype=torch.bfloat16)
    zero_1 = torch.zeros((batch_size, 1, 1024), device=dev, dtype=torch.bfloat16)
    n_rows = batch_size * 261

    def decode_batch(z_batch):
        z_conv = vae.post_quant_conv(z_batch)
        bs, _, ht, wd = z_conv.shape
        tokens = z_conv.flatten(2).transpose(1, 2).contiguous()
        hidden = dec._linear_no_autocast(dec.x_embedder, tokens, tokens.dtype).to(torch.bfloat16)
        x = torch.cat([hidden, reg_tok.expand(bs, -1, -1), zero_1[:bs]], dim=1).contiguous()
        h = torch_npu.npu_rms_norm(x, blocks_data[0][0], epsilon=blocks_data[0][1])[0]
        for i, (nw1, eps1, to_qkv, to_out, qk_eps, sc1, nw2, eps2, w1_2nz, b1_2, w2_nz, b2_f, sc2) in enumerate(blocks_data):
            qkv = to_qkv(h)
            qkv_k[(40,)](qkv, cos_c, sin_c, oq_buf, ok_buf, ov_buf, bs, qk_eps, 40, num_warps=8)
            y = api.F.scaled_dot_product_attention(oq_buf, ok_buf, ov_buf)
            ao = to_out(y.transpose(1, 2).reshape(bs, 261, 1024))
            rsn_k[(40,)](x, ao, sc1, nw2, x_buf, h_buf, n_rows, eps2, 16, 40, num_warps=8)
            x, h = x_buf, h_buf
            raw = torch_npu.npu_grouped_matmul([h.view(n_rows, 1024)] * 2, w1_2nz, bias=b1_2, split_item=2, group_type=0)[0]
            mid = torch_npu.npu_swiglu(raw, dim=0)
            ff = torch_npu.npu_grouped_matmul([mid], [w2_nz], bias=[b2_f] if b2_f is not None else None, split_item=0, group_type=-1)[0].view(bs, 261, 1024)
            if i + 1 < 24:
                rsn_k[(40,)](x, ff, sc2, blocks_data[i + 1][0], x_buf, h_buf, n_rows, blocks_data[i + 1][1], 16, 40, num_warps=8)
                x, h = x_buf, h_buf
            else:
                x = x + ff * sc2
        x = dec.norm_out(x[:, :256])
        out = dec._linear_no_autocast(dec.proj_out, x, x.dtype)
        return out.view(bs, ht, wd, -1, 16, 16).permute(0, 3, 1, 4, 2, 5).reshape(bs, -1, ht * 16, wd * 16)

    return decode_batch


class BatchedTileGraph:
    """Capture/run fused batched VAE (B=32 aligned Triton or fallback B=37 NPUGraph)."""

    BATCH = 32

    def __init__(self, vae, min_free_mib, max_pool_mib):
        self.vae = vae
        self.device = vae.device
        self.fingerprint = decoder_fingerprint(vae)
        self.min_free = min_free_mib * MIB
        self.max_pool = max_pool_mib * MIB
        self.use_triton = environ.get("MINIMAX_H3_VAE_TRITON", "1") == "1"
        self.decode_fn = _fused_triton_batched_decode(vae, self.BATCH) if self.use_triton else None
        if self.decode_fn is None:
            self.BATCH = 37
            self.use_triton = False
            self.decode_fn = _fused_batched_decode(vae)
        self._lock = Lock()
        self.stream = None
        self.graph = None
        self.eager_mode = False
        self.static_input = None
        self.static_output = None
        self.base_free, _ = torch.npu.mem_get_info(self.device)
        self.base_reserved = torch.npu.memory_reserved(self.device)

    def memory(self):
        free, _ = torch.npu.mem_get_info(self.device)
        reserved = torch.npu.memory_reserved(self.device)
        return free, max(0, self.base_free - free, reserved - self.base_reserved)

    def _memory_guard(self):
        free, extra = self.memory()
        if free < self.min_free or extra > self.max_pool:
            raise GraphMemoryBudgetExceeded(
                f"Batched VAE graph budget exhausted: free={free / MIB:.1f} MiB, pool delta={extra / MIB:.1f} MiB"
            )

    def _capture(self, sample_batch):
        npu = torch.npu
        self._memory_guard()
        stream = npu.Stream(device=self.device)
        stream.wait_stream(npu.current_stream(self.device))
        with npu.stream(stream), torch.autocast("npu", dtype=torch.bfloat16, cache_enabled=False):
            static_in = sample_batch.clone().contiguous()
            for _ in range(2):
                out_warm = self.decode_fn(static_in)
        stream.synchronize()
        if self.use_triton:
            # Fused Triton + grouped_matmul NZ runs faster eagerly without graph capture overhead/restrictions.
            self.stream, self.graph, self.eager_mode = stream, None, True
            self.static_input, self.static_output = static_in, out_warm
            free, extra = self.memory()
            emit("vae_batched_triton_ready", device=str(self.device), batch=self.BATCH,
                 free_mib=free / MIB, pool_delta_mib=extra / MIB)
            return
        graph = npu.NPUGraph()
        with npu.graph(graph, stream=stream), torch.autocast("npu", dtype=torch.bfloat16, cache_enabled=False):
            static_out = self.decode_fn(static_in)
        with npu.stream(stream):
            graph.replay()
        stream.synchronize()
        self._memory_guard()
        self.stream, self.graph, self.static_input, self.static_output = stream, graph, static_in, static_out
        free, extra = self.memory()
        emit("vae_batched_graph_capture", device=str(self.device), batch=self.BATCH,
             free_mib=free / MIB, pool_delta_mib=extra / MIB)

    def map(self, tiles):
        if (self.decode_fn is None or len(tiles) < self.BATCH
                or any(tuple(t.shape) != (1, 24, 1, 16, 16) or t.dtype != torch.float32 or t.device != self.device for t in tiles)):
            raise GraphMemoryBudgetExceeded("Batched VAE shape/dtype mismatch")
        with self._lock:
            npu = torch.npu
            current = npu.current_stream(self.device)
            stacked_in = torch.cat([t.squeeze(2) for t in tiles], dim=0).contiguous()
            if self.stream is None:
                self._capture(stacked_in[:self.BATCH])
            n = len(tiles)
            out = torch.empty((n, 1, 3, 1, 256, 256), device=self.device, dtype=torch.float32)
            self.stream.wait_stream(current)
            try:
                with npu.stream(self.stream), torch.autocast("npu", dtype=torch.bfloat16, cache_enabled=False):
                    for start in range(0, n, self.BATCH):
                        end = min(start + self.BATCH, n)
                        chunk = end - start
                        self.static_input[:chunk].copy_(stacked_in[start:end])
                        if self.eager_mode:
                            res = self.decode_fn(self.static_input)
                            out[start:end, 0, :, 0].copy_(res[:chunk])
                        else:
                            self.graph.replay()
                            out[start:end, 0, :, 0].copy_(self.static_output[:chunk])
                out.record_stream(current)
                stacked_in.record_stream(self.stream)
            finally:
                current.wait_stream(self.stream)
            emit("vae_batched_graph_replay", device=str(self.device), batch=self.BATCH, tiles=n, triton=int(self.use_triton))
            return [out[i] for i in range(n)]


class SingleTileGraphs:
    def __init__(self, vae, min_free_mib, max_pool_mib):
        if min(min_free_mib, max_pool_mib) <= 0:
            raise ValueError("VAE graph memory limits must be positive")
        self.fn = vae._decode_tile
        self.device = vae.device
        self.fingerprint = decoder_fingerprint(vae)
        self.min_free = min_free_mib * MIB
        self.max_pool = max_pool_mib * MIB
        self.route = "base"
        self._lock = Lock()
        self.slots = []
        self.key = None
        self.base_free, _ = torch.npu.mem_get_info(self.device)
        self.base_reserved = torch.npu.memory_reserved(self.device)

    def memory(self):
        free, _ = torch.npu.mem_get_info(self.device)
        reserved = torch.npu.memory_reserved(self.device)
        extra = max(0, self.base_free - free, reserved - self.base_reserved)
        return free, extra

    def _memory_guard(self):
        free, extra = self.memory()
        if free < self.min_free or extra > self.max_pool:
            raise GraphMemoryBudgetExceeded(
                f"VAE graph budget exhausted: free={free / MIB:.1f} MiB, pool delta={extra / MIB:.1f} MiB"
            )

    @staticmethod
    def tile_key(tile):
        return tuple(tile.shape), tile.stride(), tile.dtype, tile.device

    def _capture(self, tile, expected):
        npu = torch.npu
        self._memory_guard()
        stream = npu.Stream(device=tile.device)
        stream.wait_stream(npu.current_stream(tile.device))
        with npu.stream(stream):
            static_input = torch.empty_strided(tile.shape, tile.stride(), dtype=tile.dtype, device=tile.device)
            static_input.copy_(tile)
            with torch.autocast("npu", dtype=torch.bfloat16, cache_enabled=False):
                self.fn(static_input)
        stream.synchronize()
        graph = npu.NPUGraph()
        with npu.graph(graph, stream=stream), torch.autocast("npu", dtype=torch.bfloat16, cache_enabled=False):
            static_output = self.fn(static_input)
        with npu.stream(stream):
            graph.replay()
        stream.synchronize()
        self._memory_guard()
        if not bits_equal(expected, static_output):
            raise _VAEGraphMismatch(f"VAE graph slot {len(self.slots)} differs from the eager single tile")
        self.slots.append(GraphSlot(stream, graph, static_input, static_output))

    def enable(self, tiles, count):
        if len(tiles) < count or count not in GRAPH_COUNTS:
            raise ValueError("VAE graph experiment requires all requested streams to receive a real tile")
        key = self.tile_key(tiles[0])
        if (self.key is not None and self.key != key) or any(self.tile_key(tile) != key for tile in tiles):
            raise ValueError("VAE graph experiment requires the original equal tile shapes and strides")
        if len(self.slots) >= count:
            return
        items = list(tiles[:count])
        selected = None
        with torch.autocast("npu", dtype=torch.bfloat16, cache_enabled=False):
            reference = [self.fn(tile).cpu() for tile in items]
            if (count == 8 and tuple(items[0].shape) == (1, 24, 1, 16, 16)
                    and environ.get("MINIMAX_H3_VAE_QK", "1") == "1"):
                candidate = _joined_decode(self.fn.__self__)
                if candidate is None:
                    emit("vae_qk_rejected", device=str(self.device), reason="layout")
                elif not all(bits_equal(ref, candidate(x)) for ref, x in zip(reference, items, strict=True)):
                    emit("vae_qk_rejected", device=str(self.device), reason="eager")
                else:
                    emit("vae_qk_precheck", device=str(self.device), exact_tiles=count)
                    try:
                        selected = self._verified_slots(candidate, items, reference)
                    except _VAEGraphMismatch as error:
                        emit("vae_qk_rejected", device=str(self.device), reason=str(error))
            route = "qk" if selected is not None else "base"
            if selected is None:
                selected = self._verified_slots(self.fn, items, reference)
        self._memory_guard()
        self.key, self.route, self.slots = key, route, selected
        free, extra = self.memory()
        emit("vae_graph_capture", device=str(self.device), streams=count, exact_tiles=count,
             free_mib=free / MIB, pool_delta_mib=extra / MIB, route=route)

    def _verified_slots(self, fn, items, reference):
        # 先隔离捕获。每个槽验证本块，再用下一个图块并行回放并验证输入更新。
        pending = copy(self)
        pending.fn, pending.slots = fn, []
        for tile, expected in zip(items, reference, strict=True):
            pending._capture(tile, expected)
        actual = pending._replay(items[1:] + items[:1], len(items))
        torch.npu.current_stream(self.device).synchronize()
        for want, got in zip(reference[1:] + reference[:1], actual, strict=True):
            if not bits_equal(want, got):
                raise _VAEGraphMismatch("Concurrent VAE graph tiles differ from eager single-tile output")
        return pending.slots

    def _replay(self, tiles, count):
        npu = torch.npu
        current = npu.current_stream(self.device)
        slots = self.slots[:count]
        for slot in slots:
            slot.stream.wait_stream(current)
        output = []
        try:
            for index, tile in enumerate(tiles):
                slot = slots[index % count]
                with npu.stream(slot.stream):
                    slot.static_input.copy_(tile)
                    slot.graph.replay()
                    decoded = slot.static_output.clone()
                decoded.record_stream(current)
                output.append(decoded)
        finally:
            for slot in slots:
                current.wait_stream(slot.stream)
        return output

    def map(self, tiles, count):
        with self._lock:
            self._memory_guard()
            self.enable(tiles, count)
            return self._replay(tiles, count)


class TileMap:
    def __init__(self, graphs, count):
        self.graphs = graphs
        self.count = count

    def map(self, tiles):
        output = self.graphs.map(tiles, self.count)
        emit("vae_graph_replay", device=str(self.graphs.device), streams=self.count, tiles=len(tiles), route=self.graphs.route, mode=_QK_MODE)
        return output


class EagerTileStreams:
    """Call the original decoder on streams that share its resident weights."""

    def __init__(self, vae, count, min_free_mib, max_pool_mib):
        if count not in (2, 4) or min(min_free_mib, max_pool_mib) <= 0:
            raise ValueError("eager VAE needs two or four streams and positive memory limits")
        self.fn = vae._decode_tile
        self.device = vae.device
        self.count = count
        self.min_free = min_free_mib * MIB
        self.max_pool = max_pool_mib * MIB
        self.base_free, _ = torch.npu.mem_get_info(self.device)
        self.base_reserved = torch.npu.memory_reserved(self.device)
        self.streams = [torch.npu.Stream(device=self.device) for _ in range(count)]
        self.key = None

    def memory(self):
        free, _ = torch.npu.mem_get_info(self.device)
        reserved = torch.npu.memory_reserved(self.device)
        return free, max(0, self.base_free - free, reserved - self.base_reserved)

    def _check_memory(self):
        free, extra = self.memory()
        if free < self.min_free or extra > self.max_pool:
            raise RuntimeError(f"eager VAE stream budget exceeded: free={free / MIB:.1f} MiB, extra={extra / MIB:.1f} MiB")

    def _dispatch(self, tiles):
        npu = torch.npu
        current = npu.current_stream(self.device)
        for stream in self.streams:
            stream.wait_stream(current)
        outputs = []
        try:
            for index, tile in enumerate(tiles):
                stream = self.streams[index % self.count]
                with npu.stream(stream):
                    output = self.fn(tile)
                    tile.record_stream(stream)
                output.record_stream(current)
                outputs.append(output)
                if (index + 1) % 16 == 0:
                    self._check_memory()
            self._check_memory()
        finally:
            for stream in self.streams:
                current.wait_stream(stream)
        return outputs

    def map(self, tiles):
        if len(tiles) < self.count:
            raise ValueError("eager VAE did not receive a real tile for every requested stream")
        key = SingleTileGraphs.tile_key(tiles[0])
        if (self.key is not None and self.key != key) or any(SingleTileGraphs.tile_key(tile) != key for tile in tiles):
            raise ValueError("eager VAE requires the same native 4K tile shape, stride and dtype")
        self._check_memory()
        if self.key is None:
            first_tiles = tiles[:self.count]
            reference = [self.fn(tile).cpu() for tile in first_tiles]
            actual = self._dispatch(first_tiles)
            if not all(bits_equal(want, got) for want, got in zip(reference, actual, strict=True)):
                raise RuntimeError("eager multi-stream VAE differs from the serial official tile output")
            del actual, reference
            self.key = key
            emit("vae_eager_streams_verified", device=str(self.device), streams=self.count, exact_tiles=self.count)
        output = self._dispatch(tiles)
        emit("vae_eager_streams", device=str(self.device), streams=self.count, tiles=len(tiles))
        return output


def choose_decoder(vae, raw, group, eager):
    mode = environ.get("MINIMAX_A3_VAE_GRAPH_MODE", "0")
    if mode == "0":
        return eager, False
    if mode not in ("EAGER", "EAGER2", "EAGER4", *(str(count) for count in GRAPH_COUNTS)):
        raise ValueError("MINIMAX_A3_VAE_GRAPH_MODE must be 0, EAGER, EAGER2, EAGER4, 1, 4, 6, or 8")
    device = raw.device
    if (device.type != "npu" or "".join(torch.npu.get_device_name(device).lower().split()) != "ascend910_9362"
            or group is None or torch.distributed.get_world_size(group) != 2 or vae.training
            or not vae.decoder_tiling or not torch.is_inference_mode_enabled()
            or tuple(raw.shape) != (1, 24, 1, 256, 256)):
        emit("vae_native_shape", mode=mode, device=str(device), latent_shape=tuple(raw.shape))
        return eager, False
    if mode == "EAGER":
        return eager, True
    min_free = int(environ.get("MINIMAX_A3_VAE_MIN_FREE_MIB", "1536"))
    max_pool = int(environ.get("MINIMAX_A3_VAE_MAX_POOL_MIB", "2048"))
    if mode in ("EAGER2", "EAGER4"):
        count = int(mode[-1])
        streams = getattr(vae, "_minimax_a3_eager_streams", None)
        if streams is None or streams.count != count:
            streams = EagerTileStreams(vae, count, min_free, max_pool)
            vae._minimax_a3_eager_streams = streams
        return streams, False
    count = int(mode)
    if count == 8 and environ.get("MINIMAX_H3_VAE_BATCHED", "1") == "1":
        batched = getattr(vae, "_minimax_a3_batched_graph", None)
        if batched is not None and batched.fingerprint != decoder_fingerprint(vae):
            batched = None
        if batched is None:
            cand = BatchedTileGraph(vae, min_free, max_pool)
            if cand.decode_fn is not None:
                vae._minimax_a3_batched_graph = cand
                batched = cand
        if batched is not None:
            return batched, (not batched.use_triton)
    graphs = getattr(vae, "_minimax_a3_single_tile_graphs", None)
    if graphs is not None and graphs.fingerprint != decoder_fingerprint(vae):
        raise RuntimeError("VAE weights moved after capture; restart the isolated experiment")
    free, extra = graphs.memory() if graphs is not None else (torch.npu.mem_get_info(device)[0], 0)
    if free < min_free * MIB or extra > max_pool * MIB:
        torch.npu.empty_cache()
        free, extra = graphs.memory() if graphs is not None else (torch.npu.mem_get_info(device)[0], 0)
        if free < min_free * MIB or extra > max_pool * MIB:
            emit("vae_graph_budget_fallback", device=str(device), free_mib=free / MIB, pool_delta_mib=extra / MIB)
            return eager, False
    if graphs is None:
        graphs = SingleTileGraphs(vae, min_free, max_pool)
        vae._minimax_a3_single_tile_graphs = graphs
    return TileMap(graphs, count), True


def graph_runtime_scope(needs_graph_settings):
    return matched_npu_settings() if needs_graph_settings else nullcontext()
