from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cache, partial
from hashlib import sha256
import logging
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from . import _minimax_mlp_async as mlp_compat
LOG = logging.getLogger(__name__)
ACTIVE = ContextVar("minimax_equal4", default=None)
MODULATION_SHA = "c4011f98fc12a0d7fe105a04cf185729020669d3479aa73a43c0d2ae9f9dc47b"
H, A, F = 5376, 3584, 7168
ND, NZ = 2, 29
MIB = 1024**2
_NZ_WEIGHTS = os.getenv("MINIMAX_H3_NZ_WEIGHTS", "1") == "1"
_AIC_AIV = os.getenv("MINIMAX_H3_AIC_AIV", "1") == "1"
_XPIPE = os.getenv("MINIMAX_H3_XPIPE", "1") == "1"
_AUX_STREAMS = {}
_PRE_VAE_FLUSHED = False


def _get_aux_stream(device):
    key = device.index
    s = _AUX_STREAMS.get(key)
    if s is None:
        s = torch.npu.Stream(device=device)
        _AUX_STREAMS[key] = s
    return s
ROWS = range(16384, 17409, 16)
MODE = "asg"
LAYOUT_ID = 70
SHARD = "full"

def schedule(rows):
    if rows not in ROWS:
        return None
    if MODE[0] == "a":
        # 长输入把超出 4608 行的余量按 128 行分给后三段。
        units = max(0, (rows - 16896 + 127) // 128)
        rest = [4096 + 128 * ((units + 2 - i) // 3) for i in range(3)]
        ends = (0, rows - sum(rest), rows - sum(rest[1:]), rows - rest[2], rows)
        return tuple(slice(x, y) for x, y in zip(ends, ends[1:]))
    return tuple(mlp_compat.chunk_slices(rows))



def cross_layout(rows):
    # 核对双卡分片与两次输出投影的边界（覆盖 16384..17408，含 550-token 提示词）。
    if type(rows) is not int or rows not in ROWS or rows > 17408 or SHARD != "full":
        return False
    first = rows - 12288
    if not 4096 <= first <= 5120 or first % 16:
        return False
    if rows <= 16896:
        bands = schedule(rows)
        expected = (slice(0, first),) + tuple(slice(i, i + 4096) for i in range(first, rows, 4096))
        if bands != expected or Tail(bands).projections != (expected[0], slice(first, rows)):
            return False
    # 双卡 BF16 分片，每次通信的完整张量小于 128 MiB。
    return all(n % 16 == 0 and 0 < n * H * 2 < 128 * MIB for _, n in sequence(rows, True))


def proposal(base, ok):
    # 仅当两秩都同意且模式与行数相同，才会使用这套规约顺序。
    code = LAYOUT_ID * 32768 + base.rows if ok else 0
    agreed = torch.tensor(code, dtype=torch.int32, device="cpu")
    dist.all_reduce(agreed, group=base.cpu_group, op=dist.ReduceOp.SUM)
    return bool(ok) and agreed.item() == 2 * code



@dataclass
class TailCall:
    invoke: object
    used: bool = False

    def __call__(self, activation):
        result = self.invoke(activation)
        self.used = result is not None
        return result


def has_hooks(module):
    own_fwd = vars(module).get("forward")
    if own_fwd is not None and own_fwd is not getattr(module, "_opt9_fwd", None):
        return True
    return bool(module._forward_hooks or module._forward_pre_hooks or module._compiled_call_impl is not None
                or module.training)


def global_hooks():
    registry = torch.nn.modules.module
    return bool(registry._global_forward_hooks or registry._global_forward_pre_hooks)


@cache
def modulation_pinned():
    from vllm_omni.diffusion.layers import indexed_modulation
    return sha256(Path(indexed_modulation.__file__).read_bytes()).hexdigest() == MODULATION_SHA


def nd(tensor, shape, dtype, device, get_format):
    return (tuple(tensor.shape) == shape and tensor.dtype == dtype and tensor.device == device
            and not tensor.requires_grad and tensor.is_contiguous() and tensor.storage_offset() == 0
            and int(get_format(tensor)) == ND)



def _norm_parameter(tensor):
    return (not torch.is_grad_enabled() and isinstance(tensor, torch.nn.Parameter)
            and tensor.is_leaf)


def _norm_nd(block, tensor, device, fmt):
    if tensor is not block.norm2.weight or block.training or block.norm2.training or torch.is_grad_enabled():
        return False
    if tensor.requires_grad:
        if not _norm_parameter(tensor):
            return False
        # Check a detached metadata view. Both kernels still read the original weight.
        tensor = tensor.detach()
    return nd(tensor, (H,), torch.bfloat16, device, fmt)


def _nz_tensor_ok(tensor, shape, device, get_format):
    return (isinstance(tensor, torch.Tensor) and tuple(tensor.shape) == shape
            and tensor.dtype == torch.bfloat16 and tensor.device == device
            and not tensor.requires_grad and int(get_format(tensor)) == NZ)


def _layer_nz_ok(layer, name, device, get_format):
    nz = getattr(layer, "_opt9_nz", None)
    if nz is None:
        return False
    if vars(layer).get("forward") is not getattr(layer, "_opt9_fwd", None):
        return False
    if name == "mlp.fc1":
        return isinstance(nz, tuple) and len(nz) == 2 and all(_nz_tensor_ok(w, (H, F), device, get_format) for w in nz)
    if name == "mlp.fc2":
        return _nz_tensor_ok(nz, (F, H), device, get_format)
    if name == "attn.out_proj":
        return _nz_tensor_ok(nz, (A, H), device, get_format)
    return False


_orig_mlp_layer_failure = mlp_compat.layer_failure
_orig_mlp_execute = mlp_compat.execute


def _opt9_mlp_execute(mlp, x, group, chunks):
    fc2_nz = getattr(mlp.fc2, "_opt9_nz", None)
    if fc2_nz is None:
        return _orig_mlp_execute(mlp, x, group, chunks)
    import torch_npu as ops
    output = x.new_empty(x.shape)
    pending = []

    def send(previous):
        rows, hidden = previous
        target = output[rows]
        target.copy_(ops.npu_grouped_matmul([hidden], [fc2_nz], split_item=0, group_type=-1)[0])
        pending.append(dist.all_reduce(target, group=group, op=dist.ReduceOp.SUM, async_op=True))

    previous = None
    for rows in chunks:
        projected, _ = mlp.fc1(x[rows])
        hidden = mlp.act_fn(projected)
        del projected
        if previous is not None:
            send(previous)
        previous = rows, hidden
    send(previous)
    for work in pending:
        work.wait()
    return output


mlp_compat.execute = _opt9_mlp_execute


def _opt9_mlp_layer_failure(layer, index, name, shape, device, rank, get_format):
    if getattr(layer, "_opt9_nz", None) is not None:
        method = getattr(layer, "quant_method", None)
        if mlp_compat.identity(method) != mlp_compat.ALLOWED.get(mlp_compat.identity(layer)):
            return f"layer class={mlp_compat.identity(layer)!r}, method={mlp_compat.identity(method)!r}"
        weight = layer.weight
        failure = mlp_compat.first_mismatch((
            ("prefix", layer.prefix, f"blocks.{index}.mlp.{name}"), ("tp_size", layer.tp_size, 2),
            ("tp_rank", layer.tp_rank, rank), ("has_bias", layer.bias is not None, False),
            ("disable_tp", bool(getattr(layer, "disable_tp", False)), False),
            ("custom_op", type(getattr(layer, "custom_op", None)).__name__, "NoneType"),
            ("out_dtype", getattr(layer, "out_dtype", None), None),
            ("compiled", layer._compiled_call_impl is not None, False),
            ("forward_hooks", bool(layer._forward_hooks or layer._forward_pre_hooks), False),
            ("instance_apply", "apply" in vars(method), False),
            ("dtype", weight.dtype, torch.bfloat16), ("device", weight.device, device),
            ("requires_grad", weight.requires_grad, False),
            ("opt9_nz", _layer_nz_ok(layer, f"mlp.{name}", device, get_format), True),
        ))
        return failure
    return _orig_mlp_layer_failure(layer, index, name, shape, device, rank, get_format)


mlp_compat.layer_failure = _opt9_mlp_layer_failure


def _ensure_nz_blocks(model, device, tp, ops):
    blocks = model.transformer.blocks
    if not blocks or getattr(blocks[0].mlp.fc1, "_opt9_nz", None) is not None:
        return
    t0 = time.perf_counter()
    prev_fmt = getattr(torch.npu.config, "allow_internal_format", True)
    torch.npu.config.allow_internal_format = True
    converted = 0
    try:
        for block in blocks:
            qkv = block.attn.qkv_proj
            w_qkv = qkv.weight
            if (getattr(qkv, "_opt9_nz", None) is None and w_qkv.shape == (3 * A, H)
                    and w_qkv.dtype == torch.bfloat16 and w_qkv.device == device
                    and w_qkv.is_contiguous() and w_qkv.storage_offset() == 0
                    and int(ops.get_npu_format(w_qkv)) == ND and qkv.bias is None
                    and not qkv._forward_hooks and not qkv._forward_pre_hooks
                    and "forward" not in vars(qkv) and not getattr(qkv, "gather_output", True)):
                qkv_nz = tuple(ops.npu_format_cast(p.t().contiguous(), NZ) for p in w_qkv.chunk(3, 0))
                def _qkv_fwd(x, _layer=qkv, _nz=qkv_nz, _ops=ops):
                    flat = x.reshape(-1, H).contiguous()
                    out = torch.cat(_ops.npu_grouped_matmul([flat] * 3, list(_nz), split_item=0, group_type=-1), dim=-1)
                    out = out.reshape(*x.shape[:-1], 3 * A)
                    return (out, None) if _layer.return_bias else out
                qkv._opt9_nz = qkv_nz
                qkv._opt9_fwd = _qkv_fwd
                qkv.forward = _qkv_fwd
                w_qkv.data = torch.empty(0, dtype=w_qkv.dtype, device=device)
                del qkv_nz
            out_proj = block.attn.out_proj
            w_att = out_proj.weight
            if getattr(out_proj, "_opt9_nz", None) is None:
                att_nz = ops.npu_format_cast(w_att.t().contiguous(), NZ)
                def _att_fwd(x, _layer=out_proj, _nz=att_nz, _tp=tp, _ops=ops):
                    flat = x.reshape(-1, A).contiguous()
                    out = _ops.npu_grouped_matmul([flat], [_nz], split_item=0, group_type=-1)[0]
                    if _layer.reduce_results and _layer.tp_size > 1:
                        out = _tp.all_reduce(out)
                    out = out.reshape(*x.shape[:-1], H)
                    return (out, None) if _layer.return_bias else out
                out_proj._opt9_nz = att_nz
                out_proj._opt9_fwd = _att_fwd
                out_proj.forward = _att_fwd
                w_att.data = torch.empty(0, dtype=w_att.dtype, device=device)
                del att_nz
            fc1 = block.mlp.fc1
            w_fc1 = fc1.weight
            if getattr(fc1, "_opt9_nz", None) is None:
                fc1_nz = tuple(ops.npu_format_cast(p.t().contiguous(), NZ) for p in w_fc1.chunk(2, 0))
                def _fc1_fwd(x, _layer=fc1, _nz=fc1_nz, _ops=ops):
                    flat = x.reshape(-1, H).contiguous()
                    out = torch.cat(_ops.npu_grouped_matmul([flat, flat], list(_nz), split_item=0, group_type=-1), dim=-1)
                    out = out.reshape(*x.shape[:-1], 2 * F)
                    return (out, None) if _layer.return_bias else out
                fc1._opt9_nz = fc1_nz
                fc1._opt9_fwd = _fc1_fwd
                fc1.forward = _fc1_fwd
                w_fc1.data = torch.empty(0, dtype=w_fc1.dtype, device=device)
                del fc1_nz
            fc2 = block.mlp.fc2
            w_fc2 = fc2.weight
            if getattr(fc2, "_opt9_nz", None) is None:
                fc2_nz = ops.npu_format_cast(w_fc2.t().contiguous(), NZ)
                def _fc2_fwd(x, _layer=fc2, _nz=fc2_nz, _tp=tp, _ops=ops):
                    flat = x.reshape(-1, F).contiguous()
                    out = _ops.npu_grouped_matmul([flat], [_nz], split_item=0, group_type=-1)[0]
                    if _layer.reduce_results and _layer.tp_size > 1:
                        out = _tp.all_reduce(out)
                    out = out.reshape(*x.shape[:-1], H)
                    return (out, None) if _layer.return_bias else out
                fc2._opt9_nz = fc2_nz
                fc2._opt9_fwd = _fc2_fwd
                fc2.forward = _fc2_fwd
                w_fc2.data = torch.empty(0, dtype=w_fc2.dtype, device=device)
                del fc2_nz
            ad = getattr(getattr(block, "adaln_proj", None), "linear", None)
            if (ad is not None and getattr(ad, "_opt9_nz", None) is None
                    and not getattr(block.adaln_proj, "_offload_weights", False)
                    and ad.weight.ndim == 2 and ad.weight.dtype == torch.bfloat16
                    and ad.weight.device == device and ad.weight.is_contiguous()
                    and ad.weight.storage_offset() == 0 and int(ops.get_npu_format(ad.weight)) == ND
                    and ad.bias is not None and ad.bias.device == device
                    and ad.bias.dtype == torch.bfloat16 and getattr(ad, "gather_output", False)
                    and getattr(ad, "tp_size", 0) == 2 and not getattr(ad, "disable_tp", False)
                    and getattr(ad, "quant_config", None) is None
                    and not ad._forward_hooks and not ad._forward_pre_hooks
                    and "forward" not in vars(ad)):
                ad_k = int(ad.weight.shape[1])
                ad_nz = ops.npu_format_cast(ad.weight.t().contiguous(), NZ)
                ad_b = ad.bias.detach().float().contiguous()
                def _ad_fwd(x, _layer=ad, _nz=ad_nz, _b=ad_b, _k=ad_k, _tp=tp, _ops=ops):
                    flat = x.reshape(-1, _k).contiguous()
                    out = _ops.npu_grouped_matmul([flat], [_nz], bias=[_b], split_item=0, group_type=-1)[0]
                    out = _tp.all_gather(out, dim=-1)
                    out = out.reshape(*x.shape[:-1], out.shape[-1])
                    return (out, None) if _layer.return_bias else out
                ad._opt9_nz = ad_nz
                ad._opt9_bias = ad_b
                ad._opt9_k = ad_k
                ad._opt9_n = int(ad.weight.shape[0])
                ad._opt9_fwd = _ad_fwd
                ad.forward = _ad_fwd
                ad.weight.data = torch.empty(0, dtype=ad.weight.dtype, device=device)
                del ad_nz, ad_b
            converted += 1
        torch.npu.synchronize(device)
        torch.npu.empty_cache()
        free_after, _ = torch.npu.mem_get_info(device)
        LOG.info("equal4 opt9 FRACTAL_NZ converted %d blocks in %.1f ms on rank %d (free_mib=%.1f)",
                 converted, (time.perf_counter() - t0) * 1000.0, tp.rank_in_group, free_after / MIB)
    finally:
        if not prev_fmt:
            torch.npu.config.allow_internal_format = prev_fmt


def valid_block(block, index, device, tp, get_format):
    identity = mlp_compat.identity
    block_type = mlp_compat.BLOCKS
    if (identity(block) != (block_type, "MiniMaxH3DiTBlock")
            or identity(block.attn) != (block_type, "MiniMaxH3Attention")
            or identity(block.mlp) != (block_type, "MiniMaxH3MLP")
            or block.layer_index != index or block.attn.vdn is not None
            or block.attn.to_gate_compress is not None
            or (block.attn.num_heads, block.attn.num_kv_heads, block.attn.head_dim) != (28, 28, 128)
            or any(has_hooks(module) for module in block.modules())):
        return False
    attention_out = block.attn.out_proj
    up, down = block.mlp.fc1, block.mlp.fc2
    for layer, name, shape in ((attention_out, "attn.out_proj", (H, A)), (up, "mlp.fc1", (2 * F, H)),
                               (down, "mlp.fc2", (H, F))):
        method = layer.quant_method
        if (identity(method) != mlp_compat.ALLOWED.get(identity(layer)) or "apply" in vars(method)
                or layer.prefix != f"blocks.{index}.{name}" or layer.tp_size != 2 or layer.tp_rank != tp.rank_in_group
                or layer.bias is not None or not layer.return_bias or getattr(layer, "disable_tp", False)
                or getattr(layer, "custom_op", None) is not None or getattr(layer, "out_dtype", None) is not None):
            return False
        if getattr(layer, "_opt9_nz", None) is not None:
            if not _layer_nz_ok(layer, name, device, get_format):
                return False
        else:
            weight = layer.weight
            if (not nd(weight, shape, torch.bfloat16, device, get_format)
                    or weight.untyped_storage().nbytes() != weight.nbytes):
                return False
    return (not up.gather_output and all(layer.input_is_parallel and layer.reduce_results for layer in (attention_out, down))
            and _norm_nd(block, block.norm2.weight, device, get_format)
            and block.norm2.variance_epsilon == 1e-5)


def block_fallback(plan, block, activation, residual, norm, gate, shift, scale, final_gate, indices, eps, supported):
    fp, device, fmt = torch.bfloat16, plan.device, plan.format
    if id(block.mlp) not in plan.base.modules or not supported or block.attn.vdn is not None or block.attn.to_gate_compress is not None:
        return "attention_configuration"
    if global_hooks() or any(has_hooks(module) for module in block.modules()):
        return "module_hooks_or_training"
    if eps != 1e-5:
        return "norm_epsilon"
    for name, value, shape, dtype in (
        ("attention", activation, (plan.rows, A), fp), ("residual", residual, (plan.rows, H), fp),
        ("indices", indices, (plan.rows,), torch.int64),
    ):
        if not nd(value, shape, dtype, device, fmt):
            return f"{name} shape={tuple(value.shape)} dtype={value.dtype} stride={value.stride()}"
    if not _norm_nd(block, norm, device, fmt):
        return f"norm_weight shape={tuple(norm.shape)} dtype={norm.dtype} stride={norm.stride()} offset={norm.storage_offset()}"
    count = gate.shape[0]
    for name, value, offset in (("gate", gate, 2), ("shift", shift, 3), ("scale", scale, 4), ("final_gate", final_gate, 5)):
        if (count == 0 or count % 3 or tuple(value.shape) != (count, H) or value.device != device or value.dtype != fp
                or value.requires_grad or value.stride() != (6 * H, 1) or value.storage_offset() != offset * H
                or int(fmt(value)) != ND):
            return f"{name} shape={tuple(value.shape)} dtype={value.dtype} stride={value.stride()} offset={value.storage_offset()}"
    free, _ = torch.npu.mem_get_info(device)
    cfree = max(0, torch.npu.memory_reserved(device) - torch.npu.memory_allocated(device))
    if free < 128 * MIB and cfree >= 384 * MIB:
        torch.npu.empty_cache()
        free, _ = torch.npu.mem_get_info(device)
        cfree = max(0, torch.npu.memory_reserved(device) - torch.npu.memory_allocated(device))
    plan.free_mib = (free + cfree) / MIB
    if free < 128 * MIB or plan.free_mib < plan.minimum_mib:
        return f"free_mib={free / MIB:.1f} cfree_mib={cfree / MIB:.1f} required_mib={plan.minimum_mib}"
    return None


_FAST_MOD = os.getenv("MINIMAX_H3_FAST_MOD", "1") == "1"


@cache
def _fast_mod_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def fast_gate_norm(
        res_out_ptr, mod_out_ptr, res_ptr, gate_ptr, br_ptr, w_ptr, sh_ptr, sc_ptr, idx_ptr,
        rows, eps: tl.constexpr,
        s_res, s_gate, s_br, s_sh, s_sc, s_idx,
        CORES: tl.constexpr,
    ):
        pid = tl.program_id(0)
        per = (rows + CORES - 1) // CORES
        r_start = pid * per
        r_end = tl.minimum(r_start + per, rows)
        c0 = tl.arange(0, 4096)
        c1 = 4096 + tl.arange(0, 1024)
        c2 = 5120 + tl.arange(0, 256)
        w0 = tl.load(w_ptr + c0).to(tl.float32)
        w1 = tl.load(w_ptr + c1).to(tl.float32)
        w2 = tl.load(w_ptr + c2).to(tl.float32)
        last_ix = tl.full((), -1, dtype=tl.int64)
        g0 = tl.zeros((4096,), dtype=tl.float32)
        g1 = tl.zeros((1024,), dtype=tl.float32)
        g2 = tl.zeros((256,), dtype=tl.float32)
        sc0 = tl.zeros((4096,), dtype=tl.float32)
        sc1 = tl.zeros((1024,), dtype=tl.float32)
        sc2 = tl.zeros((256,), dtype=tl.float32)
        sh0 = tl.zeros((4096,), dtype=tl.float32)
        sh1 = tl.zeros((1024,), dtype=tl.float32)
        sh2 = tl.zeros((256,), dtype=tl.float32)
        for row in range(r_start, r_end):
            idx = tl.load(idx_ptr + row * s_idx)
            if idx != last_ix:
                last_ix = idx
                g_off = idx * s_gate
                sh_off = idx * s_sh
                sc_off = idx * s_sc
                g0 = tl.load(gate_ptr + g_off + c0).to(tl.float32)
                g1 = tl.load(gate_ptr + g_off + c1).to(tl.float32)
                g2 = tl.load(gate_ptr + g_off + c2).to(tl.float32)
                sc0 = 1.0 + tl.load(sc_ptr + sc_off + c0).to(tl.float32)
                sc1 = 1.0 + tl.load(sc_ptr + sc_off + c1).to(tl.float32)
                sc2 = 1.0 + tl.load(sc_ptr + sc_off + c2).to(tl.float32)
                sh0 = tl.load(sh_ptr + sh_off + c0).to(tl.float32)
                sh1 = tl.load(sh_ptr + sh_off + c1).to(tl.float32)
                sh2 = tl.load(sh_ptr + sh_off + c2).to(tl.float32)
            r_off = row * s_res
            b_off = row * s_br
            o_off = row * 5376
            u0 = (tl.load(res_ptr + r_off + c0).to(tl.float32) + g0 * tl.load(br_ptr + b_off + c0).to(tl.float32)).to(tl.bfloat16)
            u1 = (tl.load(res_ptr + r_off + c1).to(tl.float32) + g1 * tl.load(br_ptr + b_off + c1).to(tl.float32)).to(tl.bfloat16)
            u2 = (tl.load(res_ptr + r_off + c2).to(tl.float32) + g2 * tl.load(br_ptr + b_off + c2).to(tl.float32)).to(tl.bfloat16)
            tl.store(res_out_ptr + o_off + c0, u0)
            tl.store(res_out_ptr + o_off + c1, u1)
            tl.store(res_out_ptr + o_off + c2, u2)
            f0 = u0.to(tl.float32)
            f1 = u1.to(tl.float32)
            f2 = u2.to(tl.float32)
            sq = tl.sum(f0 * f0, axis=0) + tl.sum(f1 * f1, axis=0) + tl.sum(f2 * f2, axis=0)
            rstd = tl.rsqrt(sq / 5376.0 + eps)
            tl.store(mod_out_ptr + o_off + c0, ((f0 * rstd * w0) * sc0 + sh0).to(tl.bfloat16))
            tl.store(mod_out_ptr + o_off + c1, ((f1 * rstd * w1) * sc1 + sh1).to(tl.bfloat16))
            tl.store(mod_out_ptr + o_off + c2, ((f2 * rstd * w2) * sc2 + sh2).to(tl.bfloat16))

    @triton.jit
    def fast_gate(
        out_ptr, x_ptr, gate_ptr, other_ptr, idx_ptr,
        rows, s_out, s_x, s_gate, s_other, s_idx,
        CORES: tl.constexpr,
    ):
        pid = tl.program_id(0)
        per = (rows + CORES - 1) // CORES
        r_start = pid * per
        r_end = tl.minimum(r_start + per, rows)
        c0 = tl.arange(0, 4096)
        c1 = 4096 + tl.arange(0, 1024)
        c2 = 5120 + tl.arange(0, 256)
        last_ix = tl.full((), -1, dtype=tl.int64)
        g0 = tl.zeros((4096,), dtype=tl.float32)
        g1 = tl.zeros((1024,), dtype=tl.float32)
        g2 = tl.zeros((256,), dtype=tl.float32)
        for row in range(r_start, r_end):
            idx = tl.load(idx_ptr + row * s_idx)
            if idx != last_ix:
                last_ix = idx
                g_off = idx * s_gate
                g0 = tl.load(gate_ptr + g_off + c0).to(tl.float32)
                g1 = tl.load(gate_ptr + g_off + c1).to(tl.float32)
                g2 = tl.load(gate_ptr + g_off + c2).to(tl.float32)
            tl.store(out_ptr + row * s_out + c0, (tl.load(x_ptr + row * s_x + c0).to(tl.float32) + g0 * tl.load(other_ptr + row * s_other + c0).to(tl.float32)).to(tl.bfloat16))
            tl.store(out_ptr + row * s_out + c1, (tl.load(x_ptr + row * s_x + c1).to(tl.float32) + g1 * tl.load(other_ptr + row * s_other + c1).to(tl.float32)).to(tl.bfloat16))
            tl.store(out_ptr + row * s_out + c2, (tl.load(x_ptr + row * s_x + c2).to(tl.float32) + g2 * tl.load(other_ptr + row * s_other + c2).to(tl.float32)).to(tl.bfloat16))

    return fast_gate_norm, fast_gate


def final_gate_into(modulation, output, updated, gate, reduced, indices):
    rows, width = updated.shape
    if _FAST_MOD and width == H and updated.device.type == "npu" and updated.dtype == torch.bfloat16 and rows >= 256:
        _, fast_gate = _fast_mod_kernels()
        fast_gate[(40,)](
            output, updated, gate, reduced, indices, rows,
            output.stride(0), updated.stride(0), gate.stride(0), reduced.stride(0), indices.stride(0),
            40, num_warps=8,
        )
        return
    modulation._launch_row_chunks(
        modulation._indexed_gate_kernel, rows, updated.device.type,
        output, updated, gate, reduced, indices, width, output.stride(0), updated.stride(0), gate.stride(0),
        reduced.stride(0), indices.stride(0), block_n=modulation.triton.next_power_of_2(width), num_warps=8,
    )


def stage_norm(modulation, residual, gate, projected, norm, shift, scale, indices, output, epsilon, normalized=None):
    rows, width = residual.shape
    if normalized is None:
        normalized = residual.new_empty(residual.shape)
    if _FAST_MOD and width == H and residual.device.type == "npu" and residual.dtype == torch.bfloat16 and rows >= 256:
        fast_gate_norm, _ = _fast_mod_kernels()
        fast_gate_norm[(40,)](
            output, normalized, residual, gate, projected, norm, shift, scale, indices, rows, epsilon,
            residual.stride(0), gate.stride(0), projected.stride(0), shift.stride(0), scale.stride(0), indices.stride(0),
            40, num_warps=8,
        )
        return normalized
    modulation._launch_row_chunks(
        modulation._indexed_gate_rms_norm_scale_shift_kernel, rows, residual.device.type,
        output, normalized, residual, gate, projected, norm, shift, scale, indices, width, epsilon,
        residual.stride(0), gate.stride(0), projected.stride(0), shift.stride(0), scale.stride(0), indices.stride(0),
        block_n=modulation.triton.next_power_of_2(width), num_warps=8,
    )
    return normalized


class Tail:
    slots = 1
    def __init__(self, bands):
        self.bands = bands
        self.height = bands[0].stop
        # 第一投影覆盖首个 MLP 段。第二投影完成后才开始其余三段。
        rows = bands[-1].stop
        cut = max(self.height, rows - (12288 if MODE[0] == "a" else 12384))
        self.projections = slice(0, cut), slice(cut, rows)

    def run(self, torch, modulation, reduce_async, attention, residual, indices, gate, norm, shift, scale, final_gate,
            attn_rhs, mlp_up, down_rhs, epsilon, mlp_down, q, result):
        projections = []
        outstanding = {}

        def finish(index):
            band, reduced, work = outstanding.pop(index)
            q.wait(work)
            current = result[band]
            final_gate_into(modulation, current, current, final_gate, reduced, indices[band])

        for part in self.projections:
            local = result[part]
            if callable(attn_rhs):
                local.copy_(attn_rhs(attention[part]))
            else:
                torch.mm(attention[part], attn_rhs, out=local)
            projections.append(reduce_async(local))

        for index, band in enumerate(self.bands):
            if index < len(projections):
                q.wait(projections[index])
            updated = result[band]
            # The pinned row kernel consumes its branch before storing the same row.
            normalized = stage_norm(modulation, residual[band], gate, updated, norm, shift, scale,
                                    indices[band], updated, epsilon)
            hidden = mlp_up(normalized)
            del normalized
            if index >= self.slots:
                finish(index - self.slots)
            down = mlp_down(hidden, down_rhs)
            del hidden
            outstanding[index] = band, down, reduce_async(down)
            del down
        for index in tuple(outstanding):
            finish(index)
        return result


def execute(plan, block, activation, residual, gate, norm, shift, scale, indices, eps, final_gate, q, result):
    from vllm_omni.diffusion.layers import indexed_modulation as modulation

    def reduce_async(value):
        return q.send("A",value,value)

    import torch_npu as ops
    m = block.mlp
    fc1_nz = getattr(m.fc1, "_opt9_nz", None)
    rhs = list(fc1_nz) if fc1_nz is not None else [part.t() for part in m.fc1.weight.chunk(2,0)]
    att_nz = getattr(block.attn.out_proj, "_opt9_nz", None)
    fc2_nz = getattr(m.fc2, "_opt9_nz", None)
    attn_rhs = (lambda inp: ops.npu_grouped_matmul([inp], [att_nz], split_item=0, group_type=-1)[0]) if att_nz is not None else block.attn.out_proj.weight.t()
    down_rhs = fc2_nz if fc2_nz is not None else m.fc2.weight.t()

    def valid(y,n,width=F):
        try:
            return nd(y,(n,width),torch.bfloat16,plan.device,plan.format)
        except (AttributeError,TypeError,ValueError,RuntimeError):
            return False

    def grouped(x):
        size = x.shape[0]
        raw = ops.npu_grouped_matmul([x,x],rhs,split_item=2,group_type=0)
        if isinstance(raw,(tuple,list)) and len(raw)==1 and valid(raw[0],2*size):
            y = ops.npu_swiglu(raw[0],dim=0)
            if valid(y,size):
                return y

    def mlp_up(x):
        y=grouped(x)
        if y is None:
            raise ValueError("unexpected up projection")
        return y

    def mlp_down(hidden,weight):
        value=ops.npu_grouped_matmul([hidden],[weight],split_item=0,group_type=-1)
        if not isinstance(value,(tuple,list)) or len(value)!=1 or not valid(value[0],len(hidden),H):
            raise ValueError("unexpected down projection")
        return value[0]

    return Tail(schedule(plan.rows)).run(
        torch, modulation, reduce_async, activation, residual, indices, gate, norm, shift, scale, final_gate,
        attn_rhs, mlp_up, down_rhs, eps, mlp_down, q, result,
    )

@dataclass
class Plan:
    base: object
    device: object
    format: object
    rows: int
    minimum_mib: int = 768
    rejected: bool = False
    calls: int = 0
    fallbacks: int = 0
    rank: int = 0
    limit: int = 0
    checks: int = 0
    diffs: int = 0
    errors: int = 0
    hits: int = 0
    enabled: bool = False
    free_mib: float = 0
    cross: bool = False
    cross_steps: int = 0
    crosses: int = 0
    attempts: int = 0
    cross_checks: int = 0
    restores: int = 0
    _scratch: object = None
    _fast_step: bool = False
    _fast_cross: bool = False
    _fast_asg: bool = False
    _aux_stream: object = None
    _pending_done: object = None


def flush_pending_done(plan):
    if plan is None:
        return
    pend = plan._pending_done
    if pend is not None:
        plan._pending_done = None
        if len(pend) == 7:
            q, done_idx, _cut, _out, _n1, ev_tail, _keep = pend
            torch.npu.current_stream(plan.device).wait_event(ev_tail)
            q.wait(done_idx)
            q.complete()
        else:
            q, done_idx, _cut, _out, _n1 = pend
            q.wait(done_idx)
            q.complete()


def _start_async_adaln(plan, win, following, t_emb, ops):
    proj = getattr(following, "adaln_proj", None)
    ad = getattr(proj, "linear", None)
    ad_nz = getattr(ad, "_opt9_nz", None)
    ad_b = getattr(ad, "_opt9_bias", None)
    ad_k = getattr(ad, "_opt9_k", 0)
    ad_n = getattr(ad, "_opt9_n", 0)
    if (ad_nz is None or ad_b is None or proj is None
            or getattr(proj, "_offload_weights", False)
            or (getattr(proj, "_adaln_cache", None) is not None and proj._adaln_cache.max_bytes > 0)
            or getattr(proj, "modality_num", 0) != 3 or getattr(proj, "expand_ratio", 0) != 6
            or getattr(proj, "hidden_size", 0) != H
            or t_emb.ndim != 2 or t_emb.shape[1] != ad_k or t_emb.device != plan.device):
        return None
    m = int(t_emb.shape[0])
    x = torch.nn.functional.silu(t_emb).to(torch.bfloat16).contiguous()
    local = ops.npu_grouped_matmul([x], [ad_nz], bias=[ad_b], split_item=0, group_type=-1)[0]
    gathered = torch.empty((2, m, ad_n), dtype=local.dtype, device=plan.device)
    work = dist.all_gather_into_tensor(gathered, local, group=plan.base.device_group, async_op=True)
    return (win, following, gathered, work, local, m)


def _finish_async_adaln(async_ad):
    win, following, gathered, work, _local, m = async_ad
    work.wait()
    full = gathered.permute(1, 0, 2).reshape(m * 3, 6 * H)
    win.ready = tuple(full.chunk(6, dim=-1))
    return (following, win.ready)

def vote(base,ok):
    v = torch.tensor(int(ok),dtype=torch.int32,device='cpu')
    dist.all_reduce(v,group=base.cpu_group,op=dist.ReduceOp.SUM)
    return v.item()==2

@contextmanager
def request_scope(model):
    b=mlp_compat.ACTIVE.get()
    if b is None:
        yield
        return
    try:
        import torch_npu
        from vllm.distributed import get_tp_group
        tp=get_tp_group()
        d=torch.device(model.device)
        if d.index is None:
            d=torch.device('npu',torch.npu.current_device())
        p=Plan(b,d,torch_npu.get_npu_format,b.rows)
        p.rank=dist.get_rank(group=b.device_group)
        value=os.getenv("MINIMAX_H3_SHARD_CHECK","0")
        p.limit=int(value) if value in ("1","2") else 0
        p.enabled=(os.getenv("MINIMAX_H3_SHARD","1")=="1" and p.rank in (0,1)
                   and p.rank==tp.rank_in_group and dist.get_world_size(group=b.device_group)==2
                   and all(callable(getattr(dist,k,None)) for k in ("reduce_scatter_tensor","all_gather_into_tensor")))
        omni_group,_=mlp_compat.canonical_omni_coordinator()
        from vllm_omni.diffusion.layers.activation import SiluAndMul
        def supported(m):
            return (type(m.act_fn) is SiluAndMul and "forward_npu" not in vars(m.act_fn)
                    and all(getattr(x,"quant_config",None) is None for x in (m.fc1,m.fc2)))
        ok=(b.rows in ROWS and all(callable(getattr(torch_npu,k,None)) for k in ("npu_grouped_matmul","npu_swiglu"))
            and all(supported(x.mlp) for x in model.transformer.blocks)
            and os.getenv("MINIMAX_H3_EQUAL4")=="1" and os.getenv("HCCL_BUFFSIZE")=="128"
            and tp.device_group is b.device_group and tp.cpu_group is b.cpu_group
            and not torch.npu.is_current_stream_capturing() and modulation_pinned()
            and type(tp) is omni_group and "all_reduce" not in vars(tp)
        and getattr(tp.all_reduce, "__func__", None) is omni_group.all_reduce
        and len(model.transformer.blocks) == 50 and not global_hooks() and not model.training and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling() and not torch.is_autocast_enabled("npu")
            and all(id(x.mlp) in b.modules and valid_block(x,i,d,tp,p.format)
                    for i,x in enumerate(model.transformer.blocks)))
    except Exception as e:
        LOG.warning("equal4 request check failed %s",e)
        ok=False
    if not proposal(b,ok):
        LOG.info("equal4 rows=%d disabled by request vote",b.rows)
        yield
        return
    if _NZ_WEIGHTS:
        _ensure_nz_blocks(model, d, tp, torch_npu)
    p.cross=vote(b,p.enabled and cross_layout(p.rows) and os.getenv("MINIMAX_H3_CROSS","0")=="1")
    token=ACTIVE.set(p)
    try:
        yield
    finally:
        flush_pending_done(p)
        p._scratch=None
        ACTIVE.reset(token)
        global _PRE_VAE_FLUSHED
        if not _PRE_VAE_FLUSHED:
            _PRE_VAE_FLUSHED = True
            torch.npu.empty_cache()
        LOG.info("equal4 rows=%d calls=%d fallbacks=%d shard=%s rank=%d hits=%d asg=%d checks=%d mismatches=%d errors=%d",
                 p.rows,p.calls,p.fallbacks,SHARD,p.rank,p.hits,p.calls-p.hits,p.checks,p.diffs,p.errors)

        LOG.info("equal4 cross rows=%d rank=%d enabled=%d steps=%d hits=%d attempts=%d bypass=%d checks=%d restores=%d",
                 p.rows,p.rank,p.cross,p.cross_steps,p.crosses,p.attempts,p.attempts-p.crosses,p.cross_checks,p.restores)

def bind_tail(*args,future=None):
    return TailCall(partial(dispatch,ACTIVE.get(),*args,future=future))

class Window:
    # 局部变量只活到本次 Transformer 前向结束。每层投影按原顺序执行一次。
    def __init__(self,plan,blocks):
        self.plan,self.blocks,self.ready=plan,blocks,None

    def take(self,block,t_emb):
        current=self.ready if self.ready is not None else block.adaln_proj(t_emb)
        self.ready=None
        i=block.layer_index+1
        if i==len(self.blocks) or self.plan.rejected or not self.plan.enabled:
            return current,None
        following=self.blocks[i]
        if _XPIPE and _AIC_AIV:
            # Defer following.adaln_proj until dispatch() so its synchronous AllGather
            # does not stall cross-layer AllGather(out[rest]) || QKV(Chunk 0).
            return current,(self,following,t_emb)
        self.ready=following.adaln_proj(t_emb)
        return current,(following,self.ready)


def window(model,x,ids,allowed):
    p=ACTIVE.get()
    if p is None or not p.cross:
        return None
    try:
        good=(allowed and p.enabled and not p.rejected and not model.training
              and not torch.is_grad_enabled() and not global_hooks()
              and len(model.blocks)==50 and len(x)==p.rows
              and nd(ids,(p.rows,),torch.int64,p.device,p.format))
    except Exception:
        good=False
    if not vote(p.base,good):
        return None
    p.cross_steps+=1
    return Window(p,model.blocks)


class Handoff:
    # hidden 在本层注意力结束前只读。回退时复用该空间恢复完整残差。
    def __init__(self,p,hidden,u0,u1):
        self.plan,self.hidden,self.parts=p,hidden,(u0,u1)
        self.restored=False

    def restore(self):
        flush_pending_done(self.plan)
        if not self.restored:
            cut=self.plan.rows-12288
            for dest,src in zip((self.hidden[:cut],self.hidden[cut:]),self.parts):
                try:
                    dist.all_gather_into_tensor(dest,src,group=self.plan.base.device_group,async_op=True).wait()
                except Exception as e:
                    raise BackendFailure("cross residual restore failed") from e
            self.restored=True
            self.plan.restores+=1
        return self.hidden


def can_fuse(p,block,future,count):
    nxt,params=future
    n=nxt.norm1
    weight=n.weight
    if (nxt.layer_index!=block.layer_index+1 or block.layer_index>=49 or nxt.training
            or has_hooks(n) or n.variance_epsilon!=1e-5 or torch.is_grad_enabled()
            or len(params)!=6):
        return False
    if weight.requires_grad:
        if not _norm_parameter(weight):
            return False
        weight=weight.detach()
    if not nd(weight,(H,),torch.bfloat16,p.device,p.format):
        return False
    return all(v.device==p.device and v.dtype==torch.bfloat16 and not v.requires_grad
               and v.shape==(count,H) and v.stride()==(6*H,1) and v.storage_offset()==i*H
               and int(p.format(v))==ND for i,v in enumerate(params[:2]))


def exact(result,ref,ids,future):
    def same(a,b):
        return torch.equal(a.cpu().view(torch.int16),b.cpu().view(torch.int16))
    if not isinstance(result,Handoff):
        return same(result,ref)
    from vllm_omni.diffusion.layers import indexed_modulation as mod
    nxt,params=future
    p=result.plan
    cut=p.rows-12288
    for x,part in zip((ref[:cut],ref[cut:]),result.parts):
        if not same(part,x.chunk(2,0)[p.rank]):
            return False
    expected=mod.rms_norm_indexed_scale_shift(ref,nxt.norm1.weight,params[0],params[1],ids,1e-5)
    return same(result.hidden,expected)



class BackendFailure(RuntimeError):
    pass


def sequence(rows, shard):
    if not shard:
        p=Tail(schedule(rows))
        return tuple(("A",s.stop-s.start) for s in p.projections+p.bands)
    first=rows-12288
    if _AIC_AIV:
        return (("R",first),("G",first),("R",12288),("G",6144),
                ("G",6144),("R",first),("G",first),("R",6144),("R",6144),("G",12288))
    return (("R",first),("G",first),("R",12288),("R",first),
            ("G",6144),("G",6144),("G",first),("R",6144),("R",6144),("G",12288))


class Exchanges:
    # 每个异步操作都保留源和目标，直到对应的流等待已提交。
    def __init__(self,plan,res,out,shard):
        self.group=plan.base.device_group
        self.steps=sequence(plan.rows,shard)
        self.res,self.out=res,out
        self.index=0
        self.live={}

    def send(self,kind,dst,src):
        expected,n=self.steps[self.index]
        if expected!=kind:
            raise ValueError("unexpected collective")
        for v,m in ((dst,n//2 if kind=="R" else n),(src,n//2 if kind=="G" else n)):
            if (v.shape!=(m,H) or v.dtype!=torch.bfloat16 or not v.is_contiguous()
                    or v.device!=self.res.device):
                raise ValueError("unexpected BF16 payload")
        return self.submit(kind,dst,src)

    def submit(self,kind,dst,src):
        try:
            if kind=="R":
                w=dist.reduce_scatter_tensor(dst,src,op=dist.ReduceOp.SUM,group=self.group,async_op=True)
            elif kind=="G":
                w=dist.all_gather_into_tensor(dst,src,group=self.group,async_op=True)
            else:
                w=dist.all_reduce(dst,op=dist.ReduceOp.SUM,group=self.group,async_op=True)
        except Exception as e:
            raise BackendFailure("HCCL launch failed") from e
        i=self.index
        self.index+=1
        self.live[i]=(w,dst,src)
        return i

    def wait(self,i):
        try:
            self.live[i][0].wait()
        except Exception as e:
            raise BackendFailure("HCCL wait failed") from e
        del self.live[i]

    def complete(self):
        if self.live or self.index!=len(self.steps):
            raise ValueError("unfinished collective schedule")

    def discard(self):
        # 本秩算子准备失败时仍按约定参与余下通信。接收结果只写入废弃的输出。
        for i in tuple(self.live):
            self.wait(i)
        for kind,n in self.steps[self.index:]:
            dst=self.out[:n//2 if kind=="R" else n]
            src=self.res[:n//2 if kind=="G" else n]
            if kind=="A":
                dst.copy_(src)
                src=dst
            self.wait(self.submit(kind,dst,src))


_REUSE_SCRATCH = os.getenv("MINIMAX_H3_SHARD_REUSE", "0") == "1"
_FAST_VOTE = os.getenv("MINIMAX_H3_FAST_VOTE", "1") == "1"


def _get_scratch(plan, buf, layer_index):
    sc = plan._scratch
    if sc is None:
        cut = plan.rows - 12288
        h0_n = cut // 2
        sc = (
            (buf.new_empty(buf.shape), buf.new_empty(buf.shape)),
            (buf.new_empty((h0_n, H)), buf.new_empty((h0_n, H))),
            (buf.new_empty((6144, H)), buf.new_empty((6144, H))),
            buf.new_empty((h0_n, H)),
            buf.new_empty((6144, H)),
            buf.new_empty((h0_n, H)),
            buf.new_empty((h0_n, H)),
            (buf.new_empty((3072, H)), buf.new_empty((3072, H))),
        )
        plan._scratch = sc
    slot = layer_index & 1
    return sc[0][slot], sc[1][slot], sc[2][slot], sc[3], sc[4], sc[5], sc[6], sc[7]


def sharded(plan,q,block,x,r,gate,norm,shift,scale,ids,eps,last,future=None,scratch=None,defer_done=False,async_ad=None):
    from vllm_omni.diffusion.layers import indexed_modulation as mod
    import torch_npu as ops
    out=q.out
    cut=plan.rows-12288
    first,rest=slice(0,cut),slice(cut,plan.rows)
    att_nz = getattr(block.attn.out_proj, "_opt9_nz", None)
    att = att_nz if att_nz is not None else block.attn.out_proj.weight.t()
    fc1_nz = getattr(block.mlp.fc1, "_opt9_nz", None)
    up = list(fc1_nz) if fc1_nz is not None else [v.t() for v in block.mlp.fc1.weight.chunk(2,0)]
    fc2_nz = getattr(block.mlp.fc2, "_opt9_nz", None)
    down = fc2_nz if fc2_nz is not None else block.mlp.fc2.weight.t()
    def valid(v,n,h):
        if not nd(v,(n,h),torch.bfloat16,plan.device,plan.format):
            raise ValueError("unexpected grouped projection")
        return v
    def gmm(xs,rhs,kind,n,h):
        values=ops.npu_grouped_matmul(xs,rhs,split_item=2 if kind==0 else 0,group_type=kind)
        if not isinstance(values,(tuple,list)) or len(values)!=1:
            raise ValueError("invalid grouped output count")
        return valid(values[0],n,h)
    def project(s):
        if att_nz is not None or SHARD=="both":
            return gmm([x[s]],[att],-1,s.stop-s.start,H)
        torch.mm(x[s],att,out=out[s])
        return out[s]
    def half(s):
        mid=(s.start+s.stop)//2
        return slice(s.start,mid) if plan.rank==0 else slice(mid,s.stop)
    def rs(z, dst=None):
        y=dst if dst is not None else z.new_empty((len(z)//2,H))
        return y,q.send("R",y,z)
    def post(s,branch,dst=None):
        source=r.parts[int(s.start>=rest.start)] if isinstance(r,Handoff) else r[s]
        return stage_norm(mod,source,gate,branch,norm,shift,scale,ids[s],branch,eps,dst)
    def fuse(s,updated,local,dst=None):
        nxt,params=future
        return stage_norm(mod,updated,last,local,nxt.norm1.weight,params[0],params[1],
                          ids[s],updated,1e-5,dst)
    def finish(s,updated,local):
        final_gate_into(mod,updated,updated,last,local,ids[s])
    def hidden(z):
        raw=gmm([z,z],up,0,2*len(z),F)
        return valid(ops.npu_swiglu(raw,dim=0),len(z),F)
    def lower(y):
        return gmm([y],[down],-1,len(y),H)
    if scratch is not None:
        _, s_u0, s_u1, s_n0, s_n1, s_loc0, s_f0, s_lcs = scratch
    else:
        s_u0 = s_u1 = s_n0 = s_n1 = s_loc0 = s_f0 = s_lcs = None
    h0,h1=half(first),half(rest)
    if _AIC_AIV:
        s_aux = _get_aux_stream(plan.device)
        cur_s = torch.npu.current_stream(plan.device)
        try:
            p0 = project(first)
            u0, w0 = rs(p0, s_u0)
            src0 = r.parts[0] if isinstance(r, Handoff) else r[h0]
            n0_buf = s_n0 if s_n0 is not None else u0.new_empty(u0.shape)
            ev_s0 = cur_s.record_event()
            with torch.npu.stream(s_aux):
                s_aux.wait_event(ev_s0)
                q.wait(w0)
                n0 = stage_norm(mod, src0, gate, u0, norm, shift, scale, ids[h0], u0, eps, n0_buf)
                ready = q.send("G", out[first], n0)
            ev_n0 = s_aux.record_event()
            second = project(rest)
            u1, w1 = rs(second, s_u1)
            src1 = r.parts[1] if isinstance(r, Handoff) else r[h1]
            n1_buf = s_n1 if s_n1 is not None else u1.new_empty(u1.shape)
            ev_s1 = cur_s.record_event()
            sends = []
            with torch.npu.stream(s_aux):
                s_aux.wait_event(ev_s1)
                q.wait(w1)
                n1 = stage_norm(mod, src1, gate, u1, norm, shift, scale, ids[h1], u1, eps, n1_buf)
                pos = 0
                for idx_s, size in enumerate((6144, 6144)):
                    band = slice(rest.start + pos, rest.start + pos + size)
                    sub = slice(pos // 2, (pos + size) // 2)
                    pos += size
                    sends.append((idx_s, band, sub, q.send("G", out[band], n1[sub])))
            ev_n1 = s_aux.record_event()
            cur_s.wait_event(ev_n0)
            del p0, n0
            q.wait(ready)
            low0 = lower(hidden(out[first]))
            local0, w0 = rs(low0, s_loc0)
            cur_s.wait_event(ev_n1)
            del second
            if async_ad is not None:
                future = _finish_async_adaln(async_ad)
                async_ad = None
            if future is None:
                ev_sf0 = cur_s.record_event()
                with torch.npu.stream(s_aux):
                    s_aux.wait_event(ev_sf0)
                    q.wait(w0)
                    finish(h0, u0, local0)
                    restore = q.send("G", out[first], u0)
                f0_src = u0
            else:
                f0_buf = s_f0 if s_f0 is not None else u0.new_empty(u0.shape)
                ev_sf0 = cur_s.record_event()
                with torch.npu.stream(s_aux):
                    s_aux.wait_event(ev_sf0)
                    q.wait(w0)
                    f0_src = fuse(h0, u0, local0, f0_buf)
                    restore = q.send("G", out[first], f0_src)
            ev_f0 = s_aux.record_event()
            # band0 on AIC || fuse/finish(h0)+restore on AIV/HCCL
            idx0, band0, sub0, ready0 = sends[0]
            q.wait(ready0)
            y0 = hidden(out[band0])
            low_b0 = lower(y0)
            lc0, wb0 = rs(low_b0, s_lcs[idx0] if s_lcs is not None else None)
            del y0
            cur_s.wait_event(ev_f0)
            del low0, local0
            if future is None and scratch is None:
                del u0
            # band1 on AIC || fuse/finish(band0) on AIV
            s0 = slice(h1.start + sub0.start, h1.start + sub0.stop)
            ev_sb0 = cur_s.record_event()
            with torch.npu.stream(s_aux):
                s_aux.wait_event(ev_sb0)
                q.wait(wb0)
                if future is None:
                    finish(s0, u1[sub0], lc0)
                else:
                    fuse(s0, u1[sub0], lc0, n1[sub0])
            ev_b0 = s_aux.record_event()
            idx1, band1, sub1, ready1 = sends[1]
            q.wait(ready1)
            y1 = hidden(out[band1])
            low_b1 = lower(y1)
            lc1, wb1 = rs(low_b1, s_lcs[idx1] if s_lcs is not None else None)
            del y1
            s1 = slice(h1.start + sub1.start, h1.start + sub1.stop)
            if defer_done and future is not None:
                ev_sb1 = cur_s.record_event()
                with torch.npu.stream(s_aux):
                    s_aux.wait_event(ev_sb1)
                    q.wait(wb1)
                    fuse(s1, u1[sub1], lc1, n1[sub1])
                    done = q.send("G", out[rest], n1)
                ev_tail = s_aux.record_event()
                q.wait(restore)
                valid(u0, (plan.rows - 12288) // 2, H)
                valid(u1, 6144, H)
                plan._pending_done = (q, done, cut, out, n1, ev_tail, (low_b0, lc0, low_b1, lc1, f0_src))
                return Handoff(plan, out, u0, u1)
            q.wait(wb1)
            del low_b1
            if future is None:
                finish(s1, u1[sub1], lc1)
            else:
                fuse(s1, u1[sub1], lc1, n1[sub1])
            del lc1
            cur_s.wait_event(ev_b0)
            del low_b0, lc0
            done = q.send("G", out[rest], n1 if future is not None else u1)
            q.wait(restore)
            q.wait(done)
            if future is not None:
                valid(u0, (plan.rows - 12288) // 2, H)
                valid(u1, 6144, H)
                return Handoff(plan, out, u0, u1)
            return out
        except BaseException:
            if async_ad is not None:
                try:
                    async_ad[3].wait()
                except Exception:
                    pass
            cur_s.wait_stream(s_aux)
            raise
    u0,w0=rs(project(first), s_u0)
    second=project(rest)
    q.wait(w0)
    ready=q.send("G",out[first],post(h0,u0,s_n0))
    u1,w1=rs(second, s_u1)
    del second
    q.wait(ready)
    local0,w0=rs(lower(hidden(out[first])), s_loc0)
    q.wait(w1)
    n1=post(h1,u1,s_n1)
    sends=[]
    pos=0
    for idx_s, size in enumerate((6144, 6144)):
        band=slice(rest.start+pos,rest.start+pos+size)
        sub=slice(pos//2,(pos+size)//2)
        pos+=size
        sends.append((idx_s,band,sub,q.send("G",out[band],n1[sub])))
    q.wait(w0)
    if future is None:
        if scratch is None:
            del n1
        finish(h0,u0,local0)
        restore=q.send("G",out[first],u0)
        if scratch is None:
            del u0
    else:
        restore=q.send("G",out[first],fuse(h0,u0,local0,s_f0))
    if scratch is None:
        del local0
    def drain(sub,local,w):
        q.wait(w)
        s=slice(h1.start+sub.start,h1.start+sub.stop)
        if future is None:
            finish(s,u1[sub],local)
        else:
            fuse(s,u1[sub],local,n1[sub])
    pending=None
    for idx_s,band,sub,ready in sends:
        q.wait(ready)
        y=hidden(out[band])
        lc_dst = s_lcs[idx_s] if s_lcs is not None else None
        current=(sub,*rs(lower(y), lc_dst))
        del y
        if pending is not None:
            drain(*pending)
        pending=current
        del current
    drain(*pending)
    done=q.send("G",out[rest],n1 if future is not None else u1)
    q.wait(restore)
    q.wait(done)
    if future is not None:
        valid(u0,(plan.rows-12288)//2,H)
        valid(u1,6144,H)
        return Handoff(plan,out,u0,u1)
    return out


def dispatch(p,block,res,gate,norm,shift,scale,ids,eps,last,supported,x,future=None):
    if p is not None:
        flush_pending_done(p)
    carry=res if isinstance(res,Handoff) else None
    buf=carry.hidden if carry is not None else res
    p.attempts+=int(future is not None)
    li=block.layer_index
    if li==0:
        p._fast_step=False
        p._fast_cross=False
        p._fast_asg=False
    if _FAST_VOTE and p._fast_step and li>0 and not p.rejected and p.checks>=p.limit:
        cross=(future is not None and p._fast_cross)
        async_ad=None
        if future is not None and len(future)==3:
            win, following, t_emb = future
            if cross and _AIC_AIV and _XPIPE:
                import torch_npu as _ops
                async_ad = _start_async_adaln(p, win, following, t_emb, _ops)
            if async_ad is not None:
                future = None
            else:
                win.ready = following.adaln_proj(t_emb)
                future = (following, win.ready)
        sc=_get_scratch(p, buf, li) if _REUSE_SCRATCH else None
        out=sc[0] if sc is not None else buf.new_empty(buf.shape)
        q=Exchanges(p,buf,out,True)
        result=sharded(p,q,block,x,res,gate,norm,shift,scale,ids,eps,last,future=future if cross else None,scratch=sc,defer_done=_XPIPE and _AIC_AIV and cross,async_ad=async_ad)
        if p._pending_done is None:
            q.complete()
        p.calls+=1
        p.hits+=1
        p.crosses+=int(cross)
        if li==49:
            p._scratch=None
            p._fast_step=False
        return result
    if future is not None and len(future) == 3:
        win, following, t_emb = future
        win.ready = following.adaln_proj(t_emb)
        future = (following, win.ready)
    if _FAST_VOTE and p._fast_asg and li>0 and not p.rejected and carry is None:
        out=buf.new_empty(buf.shape)
        q=Exchanges(p,res,out,False)
        ref=execute(p,block,x,res,gate,norm,shift,scale,ids,eps,last,q,out)
        q.complete()
        p.calls+=1
        if li==49:
            p._fast_asg=False
        return ref
    fuse=False
    reason=None
    eligible=check=False
    sc=None
    try:
        reason="planes" if p.rejected else block_fallback(p,block,x,buf,norm,gate,shift,scale,last,ids,eps,supported)
        if reason is None:
            check=p.checks<p.limit
            eligible=(p.enabled and p.rows<=17408 and p.free_mib>=(1536 if check else 1280))
            if eligible and not check and _REUSE_SCRATCH:
                sc=_get_scratch(p, buf, li)
                out=sc[0]
            else:
                out=buf.new_empty(buf.shape)
            if eligible and future is not None and p.cross:
                try:
                    fuse=can_fuse(p,block,future,len(gate))
                except Exception as error:
                    if p.attempts==1:
                        LOG.warning("cross guard failed at layer %d %s",li,error)
                if not fuse and p.attempts==1:
                    LOG.info("cross guard rejected layer %d",li)
    except Exception as e:
        reason=repr(e)
    # 一次入口投票同时选择联调模式、显存是否足够、是否抽检。
    headroom=int(p.free_mib>=1536)
    route=torch.tensor([int(reason is None),int(eligible),int(check),li,int(fuse),int(carry is not None),headroom],
                       dtype=torch.int32,device="cpu")
    dist.all_reduce(route,group=p.base.cpu_group,op=dist.ReduceOp.SUM)
    ok,selected,sample,layer,joined,arrived,hr=route.tolist()
    if arrived==1:
        raise RuntimeError("inconsistent cross input across ranks")
    if ok!=2 or layer!=2*li:
        p.fallbacks+=1
        if p.fallbacks==1:
            LOG.info("equal4 fallback %s",reason or "peer")
        return None
    use=selected==2
    verify=use and sample==2
    cross=use and joined==2
    # 抽检和全量路径需要完整残差。两秩先完成相同的恢复操作。
    original=res.restore() if carry is not None and (verify or not use) else res
    args=(p,block,x,res,gate,norm,shift,scale,ids,eps,last)
    ref=result=None
    failed=mismatch=False
    if not use or verify:
        q=Exchanges(p,original,out,False)
        try:
            ref=execute(p,block,x,original,*args[4:],q,buf.new_empty(buf.shape) if verify else out)
            q.complete()
        except BackendFailure:
            raise
        except Exception as e:
            LOG.warning("equal4 asg preparation failed at layer %d: %s",li,e)
            q.discard()
            failed=True
    if use:
        q=Exchanges(p,buf,out,True)
        try:
            result=sharded(p,q,*args[1:],future=future if cross else None,scratch=None if verify else sc,defer_done=_XPIPE and _AIC_AIV and cross and not verify)
            if p._pending_done is None:
                q.complete()
            if verify and not failed:
                mismatch=not exact(result,ref,ids,future)
        except BackendFailure:
            raise
        except Exception as e:
            LOG.warning("equal4 shard preparation failed at layer %d stage %d: %s",li,q.index,e)
            q.discard()
            failed=True
    # 全层通信排完后一起判定是否能使用输出。中间不插入 CPU 同步。
    status=torch.tensor([int(failed),int(mismatch)],dtype=torch.int32,device="cpu")
    dist.all_reduce(status,group=p.base.cpu_group,op=dist.ReduceOp.SUM)
    errors,diffs=status.tolist()
    if errors:
        p.errors+=1
        p.fallbacks+=1
        p.rejected=True
        p._scratch=None
        return None
    p.calls+=1
    if verify:
        p.checks+=1
        p.cross_checks+=int(cross)
        LOG.info("equal4 verify layer=%d rank=%d cross=%d mismatch=%d",li,p.rank,cross,diffs)
        if diffs:
            p.diffs+=1
            p.enabled=False
            LOG.warning("equal4 shard mismatch at layer %d; using asg",li)
    if use and not diffs:
        p.hits+=1
        p.crosses+=int(cross)
        if li==0 and _FAST_VOTE and not verify and hr==2 and p.checks>=p.limit:
            p._fast_step=True
            p._fast_cross=cross
        if li==49:
            p._scratch=None
        return result
    if not use and li==0 and _FAST_VOTE and not verify and hr==2:
        p._fast_asg=True
    if li==49:
        p._scratch=None
    return ref
