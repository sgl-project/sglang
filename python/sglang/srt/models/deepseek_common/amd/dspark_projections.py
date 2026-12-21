"""gfx1250 DeepSeek-V4.1 Flash draft projection dispatch and packed weights."""

import functools
import logging
from dataclasses import dataclass
from typing import Callable

import torch
import triton
import triton.language as tl

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.layers.linear import ColumnParallelLinear, ReplicatedLinear
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8 import (
    quant_wo_a_act_mxfp8,
)
from sglang.srt.runtime_context import get_exec, get_forward, get_lora, get_parallel
from sglang.srt.speculative.ragged_verify import (
    RaggedVerifyMode,
    read_ragged_verify_mode,
)
from sglang.srt.utils import is_gfx1250_supported
from sglang.srt.utils.aiter import use_aiter

logger = logging.getLogger(__name__)

HIDDEN, Q_RANK, HEAD_DIM, LOCAL_HEADS = 5120, 1280, 512, 16
BLOCK, WINDOW, MAX_BATCH, TP = 32, 5, 64, 4
RELOAD_ERROR = "Restart to reload gfx1250 DSpark packed draft projection weights."
PREPARE_ERRORS = (
    ImportError,
    AttributeError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
    KeyError,
)


def eligible_model(model):
    if not (is_gfx1250_supported() and use_aiter()):
        return False
    c, p, e, lora = model.config, get_parallel(), get_exec(), get_lora()
    return (
        c.model_type == "deepseek_v41"
        and (c.hidden_size, c.q_lora_rank, c.head_dim, c.num_attention_heads)
        == (HIDDEN, Q_RANK, HEAD_DIM, TP * LOCAL_HEADS)
        and model.gamma == WINDOW
        and model.sample_from_anchor
        and len(model.stages) == 3
        and p.tp_size == p.attn_tp_size == TP
        and p.pp_size == p.moe_ep_size == p.attn_dp_size == p.attn_cp_size == 1
        and not p.attn_dp_enabled
        and e.offload.cpu_offload_gb == 0
        and e.offload.offload_group_size <= 0
        and not e.graph.enable_torch_compile
        and not e.overlap.enable_two_batch_overlap
        and not e.deterministic.enable_deterministic_inference
        and not e.kernel.enable_amd_monokernel
        and e.graph.cuda_graph_config.decode.backend in (Backend.DISABLED, Backend.FULL)
        and not (lora.enable_lora or lora.lora_paths)
        and not is_batch_invariant_mode_enabled()
        and read_ragged_verify_mode() is RaggedVerifyMode.STATIC
    )


def eligible_rows(batch, rows, max_batch=MAX_BATCH):
    if not (
        0 < batch.batch_size <= max_batch
        and rows == batch.batch_size * WINDOW
        and batch.forward_mode.is_target_verify()
        and batch.spec_algorithm is not None
        and batch.spec_algorithm.is_dspark()
    ):
        return False
    flags = get_forward()
    return not (flags.sp_active or flags.attn_input_scattered)


def matrix_is(tensor, shape, dtype):
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.is_cuda
        and tensor.shape == shape
        and tensor.dtype == dtype
        and tensor.stride() == (shape[1], 1)
        and tensor.data_ptr() % 16 == 0
    )


def encode_scale(scale):
    # Never round checkpoint scales. Accept exactly the finite normal FP32
    # powers of two represented by their biased exponent.
    bits = scale.contiguous().view(torch.int32)
    if not ((bits > 0) & (bits < 0x7F800000) & ((bits & 0x7FFFFF) == 0)).all().item():
        return None
    return (bits >> 23).to(torch.uint8)


def read_weight(layer, layer_type, n, k):
    if type(layer) is not layer_type or layer.bias is not None:
        raise ValueError("expected a bias-free draft projection")
    method = layer.quant_method
    if not (
        type(method) is Fp8LinearMethod
        and method.is_checkpoint_fp8_serialized
        and method.block_quant
        and method.weight_block_size == [BLOCK, BLOCK]
        and method.quant_config.scale_fmt == "ue8m0"
        and not (method.use_marlin or method.use_mxfp8 or method.block_fp8_as_mxfp8)
        and not getattr(layer, "aiter_bpreshuffled", False)
        and not getattr(layer.weight, "is_shuffled", False)
    ):
        raise ValueError("expected unshuffled E4M3FN block32 weights")
    weight, scale = layer.weight.detach(), layer.weight_scale_inv.detach()
    if not (
        matrix_is(weight, (n, k), torch.float8_e4m3fn)
        and matrix_is(scale, (n // BLOCK, k // BLOCK), torch.float32)
        and weight.device == scale.device
    ):
        raise ValueError("unexpected draft weight or scale layout")
    scale = encode_scale(scale)
    if scale is None:
        raise ValueError("expected exact UE8M0 weight scales")
    return weight, scale


def supported_rows(n, k, lookup, pick, parse, max_batch):
    rows = set()
    for m in range(WINDOW, max_batch * WINDOW + 1, WINDOW):
        config = lookup(m, n, k, "32x32")
        if config is None:
            name = pick(1, m, n, k, w_scale_32x32=True)
        elif (config["libtype"], str(config["kernelId"])) == ("flydsl", "bmm"):
            name = str(config["kernelName"])
        else:
            continue
        if not name:
            continue
        tile = parse(name)
        if (
            tile is not None
            and tile["split_k"] == tile["cluster_m"] == tile["cluster_n"] == 1
            and tile["tile_n"] > 0
            and tile["tile_k"] > 0
            and n % tile["tile_n"] == tile["tile_n"] % BLOCK == 0
            and 0 < tile["num_buffers"] <= triton.cdiv(k, tile["tile_k"])
        ):
            rows.add(m)
    return frozenset(rows)


@dataclass(frozen=True)
class NativeGroup32:
    gemm: Callable
    shuffle: Callable
    rows: Callable

    def pack(self, weight, scale):
        packed = self.shuffle(weight, (16, 16))
        if not (
            matrix_is(packed, weight.shape, weight.dtype)
            and packed.device == weight.device == scale.device
        ):
            raise ValueError("unexpected AITER preshuffle result")
        return packed, scale

    def run(self, values, scales, weight, weight_scale):
        return self.gemm(
            values,
            weight,
            scales,
            weight_scale,
            dtype=torch.bfloat16,
            isBpreshuffled=True,
            split_k=None,
        )


@functools.cache
def resolve_native_group32():
    # Probe the same provider and eligible row selections as the public GEMM.
    # Older AITER builds (or builds without FlyDSL) keep the stock projections.
    try:
        from aiter import gemm_a8w8_blockscale
        from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
        from aiter.ops.flydsl.batched_gemm_a8w8_gfx1250 import (
            _lazy_import,
            parse_bmm_mx32_kernel_name,
            pick_bmm_mx32_kernel_name,
        )
        from aiter.ops.gemm_op_a8w8 import (
            gemm_a8w8_blockscale_group32_supported,
            get_mxscale_bpreshuffle_config,
        )
        from aiter.ops.shuffle import shuffle_weight

        schema = torch.ops.aiter.gemm_a8w8_blockscale.default._schema
        if not (
            get_gfx_runtime() == "gfx1250"
            and get_cu_num() == 256
            and {"isBpreshuffled", "split_k"} <= {a.name for a in schema.arguments}
            and gemm_a8w8_blockscale_group32_supported("32x32", bpreshuffle=True)
        ):
            return None
        _lazy_import()
    except PREPARE_ERRORS as err:
        logger.debug("gfx1250 DSpark AITER group32 unavailable: %s", err)
        return None
    return NativeGroup32(
        gemm_a8w8_blockscale,
        shuffle_weight,
        functools.partial(
            supported_rows,
            lookup=get_mxscale_bpreshuffle_config,
            pick=pick_bmm_mx32_kernel_name,
            parse=parse_bmm_mx32_kernel_name,
        ),
    )


def quantize_bf16(x):
    q, scale = quant_wo_a_act_mxfp8(x.unsqueeze(1), BLOCK)
    return q.squeeze(1), scale.squeeze(1)


@triton.jit
def _norm_quant_q_copy_kv(
    QKV,
    W,
    Q,
    SCALE,
    KV,
    EPS: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    Q_PAD: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, Q_PAD)
    base = row * (R + D)
    q = tl.load(QKV + base + col, col < R, other=0).to(tl.float32)
    w = tl.load(W + col, col < R, other=0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(q * q, axis=0) / R + EPS)
    # Keep the BF16 boundary of the standalone Q normalization.
    q = (q * inv * w).to(tl.bfloat16).to(tl.float32)
    group = tl.reshape(q, (Q_PAD // 32, 32))
    raw = tl.maximum(tl.max(tl.abs(group), 1) / 448.0, 1.0e-10)
    bits = raw.to(tl.int32, bitcast=True)
    code = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    code = tl.minimum(tl.maximum(code, 1), 254)
    scale = (code << 23).to(tl.float32, bitcast=True)
    q = tl.minimum(tl.maximum(group / scale[:, None], -448.0), 448.0)
    tl.store(Q + row * R + col, tl.reshape(q, (Q_PAD,)).to(Q.dtype.element_ty), col < R)
    idx = tl.arange(0, Q_PAD // 32)
    tl.store(SCALE + row * (R // 32) + idx, code.to(tl.uint8), idx < R // 32)
    # The existing SWA writer still performs KV norm, RoPE and store.
    kv_col = tl.arange(0, D)
    tl.store(KV + row * D + kv_col, tl.load(QKV + base + R + kv_col))


@dataclass(frozen=True)
class DraftQkv:
    ops: NativeGroup32
    rows: frozenset

    def project(self, attn, x, positions, batch):
        rows = x.shape[0]
        wa = attn._draft_wqkv_a_weight
        if not (
            rows in self.rows
            and eligible_rows(batch, rows)
            and attn.n_local_heads == LOCAL_HEADS
            and attn.attn_tp_size == TP
            and matrix_is(x, (rows, HIDDEN), torch.bfloat16)
            and positions.shape == (rows,)
            and positions.device == x.device == wa.device
        ):
            return None
        values, scales = quantize_bf16(x)
        qkv = self.ops.run(values, scales, wa, attn._draft_wqkv_a_scale)
        q = qkv.new_empty((rows, Q_RANK), dtype=torch.float8_e4m3fn)
        qs = qkv.new_empty((rows, Q_RANK // BLOCK), dtype=torch.uint8)
        kv = qkv.new_empty((rows, HEAD_DIM))
        _norm_quant_q_copy_kv[(rows,)](
            qkv,
            attn.q_norm.weight,
            q,
            qs,
            kv,
            attn.q_norm.variance_epsilon,
            Q_RANK,
            HEAD_DIM,
            triton.next_power_of_2(Q_RANK),
            num_warps=4,
        )
        return self.ops.run(q, qs, attn._draft_wq_b_weight, attn._draft_wq_b_scale), kv


def _pack_qkv(attn, ops):
    if not (
        attn.is_dsv41
        and attn.compress_ratio == 0
        and not attn.fuse_wqa_wkv
        and not attn.q_head_norm
        and attn.n_local_heads == LOCAL_HEADS
        and attn.wq_b.parallel_group == "attn_tp"
        and not attn.wq_b.gather_output
        and not attn.q_norm.cast_x_before_out_mul
        and attn.q_norm.variance_size_override is None
    ):
        raise ValueError("unexpected draft attention layout")
    wq, sq = read_weight(attn.wq_a, ReplicatedLinear, Q_RANK, HIDDEN)
    wk, sk = read_weight(attn.wkv, ReplicatedLinear, HEAD_DIM, HIDDEN)
    wb, sb = read_weight(
        attn.wq_b, ColumnParallelLinear, LOCAL_HEADS * HEAD_DIM, Q_RANK
    )
    norm = attn.q_norm.weight
    if not (
        norm.shape == (Q_RANK,)
        and norm.dtype == torch.bfloat16
        and norm.is_contiguous()
        and norm.device == wq.device == wk.device == wb.device
    ):
        raise ValueError("unexpected draft Q normalization weight")
    fused = torch.cat((wq.view(torch.uint8), wk.view(torch.uint8))).view(wq.dtype)
    return (*ops.pack(fused, torch.cat((sq, sk))), *ops.pack(wb, sb))


@torch.no_grad()
def prepare_qkv(model, ops):
    try:
        rows = ops.rows(Q_RANK + HEAD_DIM, HIDDEN, max_batch=MAX_BATCH) & ops.rows(
            LOCAL_HEADS * HEAD_DIM, Q_RANK, max_batch=MAX_BATCH
        )
        if not rows:
            return
        attns = [stage.self_attn for stage in model.stages]
        packed = [_pack_qkv(attn, ops) for attn in attns]
    except PREPARE_ERRORS as err:
        logger.debug("gfx1250 DSpark Q/KV preparation declined: %s", err)
        return
    dispatch = DraftQkv(ops, rows)
    for attn, buffers in zip(attns, packed):
        names = (
            "_draft_wqkv_a_weight",
            "_draft_wqkv_a_scale",
            "_draft_wq_b_weight",
            "_draft_wq_b_scale",
        )
        for name, value in zip(names, buffers):
            attn.register_buffer(name, value, persistent=False)
        attn._draft_qkv_dispatch = dispatch
    model._derived_weight_cache_error = RELOAD_ERROR
    logger.info("gfx1250 DSpark Q/KV prepared for row counts %s", sorted(rows))
