# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MAGI-2 Ascend helpers for MindIE-SD attention, local MoE and projection prefetch."""

import logging
import math
from contextlib import contextmanager
from functools import lru_cache

import msgspec
import torch
import torch.distributed as dist
from torch import nn

from sglang.multimodal_gen.runtime.platforms import current_platform

logger = logging.getLogger(__name__)
_BLOCK_SIZE = 128
_failed = set()
_used = set()


def _try(name, call):
    if name in _failed:
        return None
    try:
        result = call()
    except torch.OutOfMemoryError:
        raise
    except Exception as exc:
        # Plugin versions use different exception types for missing ACLNN symbols.
        if "out of memory" in str(exc).lower():
            raise
        _failed.add(name)
        logger.warning("[magi2] %s unavailable, falling back (%s)", name, exc)
        return None
    if result is not None and name not in _used:
        logger.info("[magi2] using %s", name)
        _used.add(name)
    return result


# Adapted from the Apache-2.0 vLLM-Omni MAGI-2 Ascend operators.
def _nd(x, *others):
    import torch_npu

    return all(
        t.device == x.device
        and t.layout == torch.strided
        and t.is_contiguous()
        and torch_npu.get_npu_format(t) == 2
        for t in (x, *others)
    )


def is_npu_tensor(x: torch.Tensor) -> bool:
    return current_platform.is_npu() and current_platform.tensor_on_device(x)


def _eligible(x):
    from sglang.srt.hardware_backend.npu.utils import is_ascend_950

    return (
        is_npu_tensor(x)
        and x.dtype == torch.bfloat16
        and not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and not torch.are_deterministic_algorithms_enabled()
        and is_ascend_950()
    )


def mhc_ops(streams):
    if not (
        streams.shape[1:] == (4, 6144)
        and 0 < len(streams) <= 65535
        and _eligible(streams)
        and _nd(streams)
    ):
        return None
    import torch_npu

    return torch_npu if callable(getattr(torch_npu, "npu_mhc_sinkhorn", None)) else None


def try_mhc_projection(ops, streams, weight, bias):
    if (
        weight.shape != (24, 24576)
        or bias.shape != (24,)
        or weight.dtype != torch.float32
        or bias.dtype != torch.float32
        or not callable(getattr(ops, "npu_mhc_pre", None))
        or not _nd(weight, bias)
        or weight.device != streams.device
    ):
        return None
    # The fused output mixes before BF16 gate rounding. Reuse only the gates
    # and logits so the existing Triton readout can fuse the branch RMSNorm.
    _, post, residual, _, _, read = ops.npu_mhc_pre(
        streams,
        weight,
        bias.new_ones(3),
        bias,
        gamma=None,
        norm_eps=1e-6,
        hc_eps=0.0,
        out_flag=1,
    )
    return read.reshape(-1, 4).bfloat16(), post.reshape(-1, 4).bfloat16(), residual


def mhc_sinkhorn(ops, residual):
    matrix = ops.npu_mhc_sinkhorn(
        residual.reshape(-1, 4, 4).contiguous(), eps=1e-12, num_iters=20, out_flag=0
    )
    if isinstance(matrix, (tuple, list)):
        matrix = matrix[0]
    # CANN ends on a column normalization. Base ends on a row normalization.
    return matrix / (matrix.sum(-1, keepdim=True) + 1e-12)


@lru_cache(maxsize=1)
def _eagle_norm_rope():
    # Some releases expose V2 but reject FP32 gamma on the packed input.
    try:
        from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2

        qkv = torch.empty(1, 80, 128, device="meta", dtype=torch.bfloat16)
        gamma = torch.empty(128, device="meta", dtype=torch.float32)
        phase = torch.empty(1, 48, device="meta", dtype=torch.float32)
        _eagle_call(eagle_split_norm_rope_concat_v2, qkv, gamma, gamma, phase, phase)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        return None
    return eagle_split_norm_rope_concat_v2


def _eagle_call(op, qkv, wq, wk, cos, sin):
    return op(
        qkv,
        wq,
        wk,
        cos,
        sin,
        split_sizes=[64, 8, 8],
        norm_type=3,
        rope_mode=1,
        rotary_dim=[96],
        epsilon=1e-6,
        output_bnsd=False,
        norm_out_fp32=True,
    )


def try_norm_rope(qkv, q_norm, k_norm, rope):
    cos, sin = rope
    wq, wk = q_norm.weight, k_norm.weight
    if not (
        qkv.shape[1:] == (80 * 128,)
        and 0 < qkv.numel() <= torch.iinfo(torch.int32).max
        and wq.shape == wk.shape == (128,)
        and q_norm.eps == k_norm.eps == 1e-6
        and cos.shape == sin.shape == (len(qkv), 48)
        and wq.dtype == wk.dtype == cos.dtype == sin.dtype == torch.float32
        and _eligible(qkv)
        and _nd(qkv, wq, wk, cos, sin)
    ):
        return None
    op = _eagle_norm_rope()
    if op is None:
        return None
    return tuple(
        t.unsqueeze(0) for t in _eagle_call(op, qkv.view(-1, 80, 128), wq, wk, cos, sin)
    )


@lru_cache(maxsize=1)
def _mindiesd_available():
    def load():
        import mindiesd

        return mindiesd

    return _try("MindIE-SD", load) is not None


@lru_cache(maxsize=1)
def preflight_mixed_attention() -> bool:
    """Prefer the native QMode1 sink when both bindings support it."""
    from inspect import signature

    try:
        from mindiesd.layers._custom_ops import eagle_quant_block_sparse_attention

        schema = torch.ops.mindiesd.eagle_quant_block_sparse_attention.default._schema
        params = signature(eagle_quant_block_sparse_attention).parameters
        args = {arg.name for arg in schema.arguments}
    except (ImportError, AttributeError, RuntimeError, ValueError) as exc:
        raise RuntimeError("MAGI-2 MIX requires MindIE-SD EagleQBSA") from exc
    sink = params.get("learnable_sink")
    if sink is not None and "learnable_sink" in args:
        logger.info("[magi2] using native EQBSA learnable_sink")
        return True
    if sink is not None and sink.default is not None:
        raise RuntimeError("MindIE-SD wrapper requires an unsupported learnable_sink")
    if "softmax_lse_flag" not in args or "softmax_lse_flag" not in params:
        raise RuntimeError("MindIE-SD MIX lacks both sink and LSE support")
    logger.warning(
        "[magi2] native EQBSA sink unavailable, using external LSE correction"
    )
    return False


@lru_cache(maxsize=1)
def _full_mask(device, heads, blocks):
    return torch.ones((1, heads, blocks, blocks), device=device, dtype=torch.int8)


def _pool_blocks(x):
    # BSND, one request. Average the last block over real tokens only.
    rows = x[0]
    end = rows.size(0) // _BLOCK_SIZE * _BLOCK_SIZE
    pooled = rows[:end].unflatten(0, (-1, _BLOCK_SIZE)).mean(dim=1)
    if end < rows.size(0):
        pooled = torch.cat((pooled, rows[end:].mean(dim=0, keepdim=True)))
    return pooled.transpose(0, 1).contiguous()


def _kept_blocks(blocks, sparsity):
    if (
        isinstance(sparsity, bool)
        or not isinstance(sparsity, (float, int))
        or not 0 <= sparsity < 1
    ):
        raise ValueError("MAGI-2 attention sparsity must be a number in [0, 1)")
    return blocks - math.floor(blocks * sparsity)


def magi2_mix_sparsity(config):
    """MAGI-2 uses a constant pooled top-k mask over the packed sequence."""
    config = config or {}
    if config.get("modality_protection", "off") != "off":
        raise ValueError(
            "MAGI-2 MIX uses a single top-k mask. Remove modality_protection."
        )
    if (
        config.get("sparsity_schedule") is not None
        or config.get("sink_mode", "auto") != "auto"
    ):
        raise ValueError(
            "MAGI-2 MIX supports constant sparsity and automatic sink selection"
        )
    sparsity = config.get("sparsity", 0.0)
    _kept_blocks(1, sparsity)
    return sparsity


def _block_mask(q, k, sparsity):
    """Select KV blocks per query head in MAGI's original packed token order."""
    _, length, heads, dim = q.shape
    blocks = (length + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    keep = _kept_blocks(blocks, sparsity)
    if keep == blocks:
        return _full_mask(q.device, heads, blocks)

    kv_heads = k.size(2)
    if not kv_heads or heads % kv_heads or k.size(1) != length:
        raise ValueError(
            "MAGI-2 sparse attention requires matching lengths and valid GQA heads"
        )
    # RF-style pooled scores. Scaling and softmax preserve the top-k ordering.
    # Group query heads by KV head, without repeating the keys.
    queries = _pool_blocks(q)
    keys = _pool_blocks(k).transpose(1, 2)
    mask = torch.zeros((1, heads, blocks, blocks), device=q.device, dtype=torch.int8)
    # Bound score and top-k scratch for long videos. Scatter indices directly
    # so ties cannot inflate the number of retained blocks.
    for start in range(0, blocks, 256):
        rows = slice(start, start + 256)
        group = queries[:, rows].reshape(kv_heads, -1, dim)
        scores = torch.bmm(group, keys).view(heads, -1, blocks)
        indices = scores.topk(keep, dim=-1, sorted=False).indices
        mask[0, :, rows].scatter_(-1, indices, 1)
        del scores, indices
    return mask


def _mix_attention(q, k, v, sink, *, sparsity):
    native_sink = preflight_mixed_attention()
    _, length, heads, dim = q.shape
    mask = _block_mask(q, k, sparsity)
    kwargs = dict(
        block_sparse_mask=mask,
        block_shape=[_BLOCK_SIZE, _BLOCK_SIZE],
        actual_seq_lengths=[length],
        actual_seq_lengths_kv=[length],
        num_key_value_heads=k.shape[2],
        scale_value=dim**-0.5,
    )
    sink = sink.to(device=q.device, dtype=torch.float32).reshape(heads).contiguous()
    if native_sink:
        kwargs["learnable_sink"] = sink
    import torch_npu
    from mindiesd.layers._custom_ops import eagle_quant_block_sparse_attention
    from mindiesd.layers.flash_attn.sparse_flash_attn_rf_v3 import (
        eagle_qbsa_quant_qkv,
    )

    # The helper accepts BSND and returns BNSD with per-block INT8 Q/K
    # and per-channel FP8 V.
    x, y, z, xs, ys, zs = eagle_qbsa_quant_qkv(q, k, v, layout="BSND")
    out, lse = eagle_quant_block_sparse_attention(
        x,
        y,
        z.view(torch.int8),
        **kwargs,
        query_scale=xs,
        key_scale=ys,
        value_scale=zs,
        query_dtype=torch.int8,
        key_dtype=torch.int8,
        value_dtype=torch_npu.float8_e4m3fn,
        output_dtype=torch.bfloat16,
        inner_precise=4,
        softmax_lse_flag=0 if native_sink else 1,
    )
    del x, y, z, xs, ys, zs, kwargs, mask
    if not native_sink:
        if lse is None or lse.shape != (1, heads, length, 1):
            raise RuntimeError(
                "Expected EQBSA softmax LSE shaped [1, heads, tokens, 1]"
            )
        # A zero-value sink changes only the softmax denominator.
        for start in range(0, length, 4096):
            rows = slice(start, start + 4096)
            scale = torch.sigmoid(lse[0, :, rows].float() - sink[:, None, None])
            part = out[0, :, rows]
            part.copy_(part.float() * scale)
        del part, scale
    del lse
    return out.transpose(1, 2).contiguous()


def full_attention(q, k, v, sink, *, sparsity=0.0):
    """EagleQBSA MIX over the full valid sequence, optionally pruning KV blocks.

    ``--attention-backend ascend_sparse_attn`` requests it. The caller has
    already confirmed the request quality allows precision changes.
    """
    if (
        q.shape[0] != 1
        or not q.shape[1]
        or q.shape[-1] != 128
        or q.dtype != torch.bfloat16
    ):
        return None
    out = _mix_attention(q, k, v, sink, sparsity=sparsity)
    if "EagleQBSA mix" not in _used:
        blocks = (q.shape[1] + _BLOCK_SIZE - 1) // _BLOCK_SIZE
        logger.info(
            "[magi2] using EagleQBSA mix, sparsity=%s, KV blocks kept per row=%d/%d",
            sparsity,
            _kept_blocks(blocks, sparsity),
            blocks,
        )
        _used.add("EagleQBSA mix")
    return out


@lru_cache(maxsize=3)
def _mh_ops(kind):
    # The optional local expert operator requires a matching device plugin.
    if not current_platform.is_npu():
        return None
    from sglang.srt.hardware_backend.npu.utils import is_ascend_950

    if not is_ascend_950() or not _mindiesd_available():
        return None

    def load():
        from mindiesd.layers import mhmoe

        name = f"local_moe_ffn_{kind}"
        # Some wheels ship Python wrappers without the ACLNN plugin. Probe
        # before reordering hundreds of MiB of expert rows at checkpoint load.
        try:
            from mindiesd.layers.mhmoe.mhmoe_common import is_op_backend_available
        except ImportError:
            return None
        symbol = {
            "bf16": "aclnnLocalMoeFfnBf16D512",
            "w8a8": "aclnnLocalMoeFfnW8a8D512",
            "w4a4": "aclnnLocalMoeFfnW4a4D512",
        }[kind]
        if not is_op_backend_available(name, symbol):
            return None
        return getattr(mhmoe, f"is_{name}_supported"), getattr(mhmoe, name)

    return _try(f"mhMoE {kind} bindings", load)


def try_mhmoe_route(router, tokens):
    if not _eligible(tokens) or not _mindiesd_available():
        return None

    def run():
        from mindiesd.layers.mhmoe import MHMoEConfig
        from mindiesd.layers.mhmoe.routing import route_heads_fused

        config = MHMoEConfig(
            num_heads=router.num_heads,
            head_dim=router.head_dim,
            num_experts=router.num_experts,
            top_k=router.top_k,
            intermediate_size=2048,
            hidden_size=6144,
            score_func=router.score_func,
            route_norm=router.route_norm,
            route_scale=router.route_scale,
        )
        probs, ids = route_heads_fused(
            tokens, router.gate, config=config, expert_bias=router.expert_bias
        )
        return ids, probs

    return _try("MHMoE routing", run)


def pack_w13(tensor):
    # SRT [E,K,2N,...] -> contiguous [2,E,N,K,...], including paired E8M0.
    src = tensor.transpose(1, 2).view(torch.uint8)
    return src.unflatten(1, (-1, 2)).movedim(2, 0).contiguous()


def unpack_w13(packed, dtype):
    return packed.movedim(0, 2).contiguous().flatten(1, 2).view(dtype).transpose(1, 2)


def try_mhmoe(
    tokens, ids, probs, w13, down, scales=None, *, kind="w8a8", prepacked=False
):
    if scales is None:
        kind = "bf16"
    if (
        tokens.ndim != 2
        or tokens.shape[-1] != 512
        or ids.shape[-1] != 8
        or not tokens.shape[0]
        or down.shape[0] != 256
    ):
        return None
    ops = _mh_ops(kind)
    if ops is None:
        return None

    def run():
        check, execute = ops
        if scales is None:
            weights = (
                w13[:, ::2].transpose(1, 2).contiguous(),
                w13[:, 1::2].transpose(1, 2).contiguous(),
                down.transpose(1, 2).contiguous(),
            )
        elif kind == "w4a4":
            weights = (w13[0], scales[0][0], w13[1], scales[0][1], down, scales[1])
        elif prepacked:
            gate_scale, up_scale = scales[0]
            weights = (
                w13[0],
                gate_scale,
                w13[1],
                up_scale,
                down,
                scales[1],
            )
        else:
            gate_scale, up_scale = scales[0].flatten(-2).unbind(0)
            weights = (
                w13[0],
                gate_scale,
                w13[1],
                up_scale,
                down.transpose(1, 2).contiguous().view(torch.uint8),
                scales[1].transpose(1, 2).flatten(-2).contiguous().view(torch.uint8),
            )
        args = (
            tokens.bfloat16().contiguous(),
            probs.float().contiguous(),
            ids.int().contiguous(),
            256,
            *weights,
        )
        if not check(*args):
            if kind not in _used:
                logger.info(
                    "[magi2] mhMoE %s declined input, using grouped matmul", kind
                )
                _used.add(kind)
            return None
        out, _ = execute(*args)
        return out.to(tokens.dtype)

    return _try(f"mhMoE {kind}", run)


class _ProjectionSlot(msgspec.Struct):
    buffer: torch.Tensor
    index: int = -1
    ready: object = None
    free: object = None


class ProjectionPipeline:
    """Prefetch BF16 projection shards into two reusable all-gather slots."""

    def __init__(self, blocks, group, rank, size, linear_cls):
        self.group = group
        self.size = size
        self.shards = nn.ParameterList()
        self.layouts = []
        self.stream = None
        self.slots = []
        self.gathers = 0
        self.bound = 0
        self.wasted_gathers = 0
        for i, block in enumerate(blocks):
            layout = []
            total = 0
            for name, module in block.named_modules():
                if not isinstance(module, linear_cls) or name.startswith("mhc_"):
                    continue
                weight = module.weight
                if not weight.is_contiguous() or not weight.numel():
                    raise ValueError("Projection prefetch requires dense Base weights")
                if total % weight.element_size():
                    # bind() views the gathered bytes as the original dtype.
                    raise ValueError(
                        "MAGI-2 projection bytes must stay aligned for every weight"
                    )
                layout.append((module, weight.shape, total, weight.nbytes))
                total += weight.nbytes
            if not total:
                self.shards.append(
                    nn.Parameter(torch.empty(0, dtype=torch.uint8), requires_grad=False)
                )
                self.layouts.append([])
                continue
            if total % size:
                raise ValueError(
                    "MAGI-2 projection bytes must divide evenly across EP ranks"
                )
            # Copy only this rank's intersection, without a full packed staging tensor.
            length = total // size
            begin = rank * length
            shard = torch.empty(
                length, device=layout[0][0].weight.device, dtype=torch.uint8
            )
            for module, _, offset, count in layout:
                left, right = max(begin, offset), min(begin + length, offset + count)
                if left < right:
                    raw = module.weight.detach().view(torch.uint8).flatten()
                    shard[left - begin : right - begin].copy_(
                        raw[left - offset : right - offset]
                    )
                module.weight.data = module.weight.new_empty(0)
            self.shards.append(nn.Parameter(shard, requires_grad=False))
            self.layouts.append(layout)
            block.projection_pipeline = self
            block.projection_index = i
        self.capacity = max(s.numel() for s in self.shards) * size
        logger.info(
            "[magi2] rank=%d resident projection shards %.2f GiB, gather slots %.2f GiB",
            rank,
            sum(s.nbytes for s in self.shards) / 2**30,
            2 * self.capacity / 2**30,
        )

    def _schedule(self, index):
        slot = self.slots[index % len(self.slots)]
        if slot.index == index:
            return slot
        local = self.shards[index].detach()
        # A gather for a block that Cache-DiT skipped is replaced, not reused.
        self.wasted_gathers += slot.index not in (-1, index)
        self.gathers += 1
        with torch.npu.stream(self.stream):
            if slot.free is not None:
                self.stream.wait_event(slot.free)
            # HCCL wait orders this side stream. The consumer joins at ready.
            full = slot.buffer[: local.numel() * self.size]
            dist.all_gather_into_tensor(
                full, local, group=self.group, async_op=True
            ).wait()
            slot.ready = self.stream.record_event()
            slot.index = index
        return slot

    def prime(self, index):
        if self.stream is None:
            self.stream = torch.npu.Stream()
            self.stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(self.stream):
                self.slots = [
                    _ProjectionSlot(self.shards[0].new_empty(self.capacity))
                    for _ in range(2)
                ]
        return self._schedule(index)

    @contextmanager
    def bind(self, index):
        if not self.layouts[index]:
            yield
            return
        current = torch.npu.current_stream()
        # Cache-DiT may skip from the front blocks straight to the tail.
        slot = self.prime(index)
        current.wait_event(slot.ready)
        self.bound += 1
        previous = []
        try:
            if index + 1 < len(self.shards) and self.layouts[index + 1]:
                self._schedule(index + 1)
            for module, shape, offset, count in self.layouts[index]:
                param = module.weight
                previous.append((param, param.data))
                param.data = (
                    slot.buffer[offset : offset + count].view(param.dtype).view(shape)
                )
            yield
        finally:
            for param, data in previous:
                param.data = data
            slot.free = current.record_event()
            slot.index = -1

    def release(self):
        if self.stream is None:
            return
        # Join speculative gathers before parking the shards. The allocator
        # must also see the last compute consumer of each side-stream buffer.
        current = torch.npu.current_stream()
        current.wait_stream(self.stream)
        for slot in self.slots:
            slot.buffer.record_stream(current)
        self.slots.clear()
        self.stream = None
        logger.info(
            "[magi2] rank=%d projection gathers issued=%d blocks=%d skipped=%d",
            dist.get_rank(self.group) if dist.is_initialized() else 0,
            self.gathers,
            self.bound,
            self.wasted_gathers,
        )
        self.gathers = self.bound = self.wasted_gathers = 0
