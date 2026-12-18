"""Inference-only Qwen4-Exp (text + VL) on the Qwen3.5 backbone."""

import functools
import math
import re
import os
import sys
import types
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Any, Iterable, Optional, Set, Tuple, Union

import msgspec
import sympy
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig, Qwen4ExpTextConfig
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.layers.attention.linear.utils import (
    select_verify_intermediate_state_indices,
)
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.cp.utils import (
    cp_gather_after_forward,
    cp_shard_hidden_states,
    cp_split_before_forward,
    is_cp_active,
)
from sglang.srt.layers.dp_attention import (
    attn_tp_all_reduce,
    dp_gather_replicate,
    dp_scatter,
    get_dp_global_num_tokens,
    is_allocation_symmetric,
    is_dp_attention_enabled,
    is_sm103_tep,
    is_sm107_tep,
    set_dp_buffer_len,
)
from sglang.srt.layers.hyperconnection import (
    _HC_AR_COMBINE_NORM,
    GatedResidual,
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
    hc_first2_mode as _hc_first2_mode,
    hc_tep_pdl as _hc_tep_pdl,
)
from sglang.srt.layers.layer_boundary import (
    GatedResidualState,
    SumGroup,
    append_stages,
    declare_attn,
    declare_ffn,
    get_attn_tp_context,
)
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.layers.ple_short_conv import chunked_packed_short_conv
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptMixedPrecisionConfig,
)
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
from sglang.srt.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
    get_embedding_tp_kwargs,
)
from sglang.srt.mem_cache.ple_state_pool import NGRAM_PART, SHORT_CONV_PART
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    ForwardMode,
    PPProxyTensors,
)
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    _current_capture_var,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock
from sglang.srt.models.qwen3_5 import (
    Qwen3_5AttentionDecoderLayer,
    Qwen3_5ForCausalLM,
    Qwen3_5GatedDeltaNet,
    Qwen3_5LinearDecoderLayer,
    _qwen3_5_is_moe,
)
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.models import qwen4_exp_ple_fused as _ple_fused
from sglang.srt.models.qwen4_exp_ple_table import (
    allocate_ple_host_table,
    make_ple_file_prefetcher,
    make_ple_file_rss_trimmer,
)
from sglang.srt.runtime_context import get_parallel, linear_attn_parallel_group
from sglang.srt.utils import get_bool_env_var, is_hip, logger

from sglang.kernels.ops.pdl_small import ENABLED as _PDL_SMALL
from sglang.srt.models import qwen4_exp_ple_gather as _ple_gather
from sglang.srt.models import qwen4_exp_ple_codec as _ple_codec

_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and is_hip()

# Decode/verify-sized batches only: at prefill sizes both chains are compute
# bound and serializing them on one stream is faster than contending.
_QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD = 1024
_Q38_QSA_EARLY_INDEXER = get_bool_env_var("Q38_QSA_EARLY_INDEXER", "False")
_Q38_ATTN_GATE_V2 = get_bool_env_var("Q38_ATTN_GATE_V2", "False")
_Q38_QSA_PDL_INDEX = get_bool_env_var("Q38_QSA_PDL_INDEX", "False")
_Q38_QSA_KV_PRESTORE = get_bool_env_var("SGLANG_QSA_QPF_KV_PRESTORE", "False")
_Q38_MK_MTP = get_bool_env_var("SGLANG_Q38C_MK_MTP", "False")
# L41: index_qk_proj rows appended to qkv_proj's weight (TRT layout [qkv | index]); graph decode
# runs one GEMM and the indexer reads the index plane strided off the fused rows.
_L41_IDXQK_FOLD = get_bool_env_var("SGLANG_L41_IDXQK_FOLD", "False")
# fused GEMM only wins at <=16 indexer rows (fold-mb: +1.1-1.3 us/layer at 24-32 rows under overlap)
_L41_IDXQK_FOLD_MAXROWS = int(os.environ.get("SGLANG_L41_IDXQK_FOLD_MAXROWS", "16"))
_L41_FOLD_LOGGED = set()  # row counts already logged (per-row engage gate)
# L38: TRT-style attention prologue (q/k norm+rope, gate, index fold, K/V append) on the side stream.
_QSA_TRT_PROLOGUE = get_bool_env_var("SGLANG_Q38_QSA_TRT_PROLOGUE", "False")
_L38_PRO_LOGGED: set = set()
# In the MTP draft extend, only each request's last accepted row (select_index) feeds the
# lm_head and the next draft step; the rows after attention run on those rows only.
_K14_EXTEND_PRUNE = get_bool_env_var("SGLANG_K14_DRAFT_EXTEND_PRUNE", "False")
# SGLANG_Q38_DRAFT_EXTEND_LAST_ROW: the same prune under attention DP; the DP gather sizes follow the kept rows.
_L67_DRAFT_LAST = get_bool_env_var("SGLANG_Q38_DRAFT_EXTEND_LAST_ROW", "False")
_K14_EXTEND_PRUNE = _K14_EXTEND_PRUNE or _L67_DRAFT_LAST
_K14_LOGGED: set = set()


def _draftx1_mode() -> int:
    """With the prune on and attention TP > 1 (the o_proj output still owes its TP sum): 1 (Rubin TEP) = cut before
    o_proj (gate partials joined, the HCPF attention fold re-armed at the kept rows), so everything after attention
    runs the rows-1 forms; 0 = the cut after o_proj."""
    return 1 if is_sm107_tep() else 0


_SPEC_GLUE = os.environ.get("SGLANG_Q38_SPEC_GLUE", "0").lower() in ("1", "true", "yes")
if _SPEC_GLUE:
    from sglang.kernels.ops.memory import spec_glue
# SGLANG_QSA_PREFILL_TOPK_BRIDGE_DIRECT: see qsa_indexer.prefill_topk_output (read there too).
_QSA_TOPK_BRIDGE_DIRECT = get_bool_env_var("SGLANG_QSA_PREFILL_TOPK_BRIDGE_DIRECT", "False")
_QSA_TOPK_BRIDGE_LOGGED = [False]
# SGLANG_PLE_PREFILL_FUSED_GATE: the prefill PLE gate after its reduction (scale, signed sqrt,
# sigmoid, broadcast multiply by value) as one kernel (kernels/ops/elementwise/qwen4_gate.py).
_PLE_PREFILL_FUSED_GATE = get_bool_env_var("SGLANG_PLE_PREFILL_FUSED_GATE", "False")
# SGLANG_K46_PLE_TAIL: the breakable prefill PLE tail -- `gated_value + conv_output`, torch.where(valid),
# _pad_token_rows and the caller's torch.add(hidden, ., out=) -- as one pass with every BF16 rounding kept (bitwise).
_K46_PLE_TAIL = get_bool_env_var("SGLANG_K46_PLE_TAIL", "False")
_K46_PLE_TAIL_LOGGED = [False]


@triton.jit
def _k46_ple_tail_kernel(h_ptr, gv_ptr, conv_ptr, valid_ptr, out_ptr, live_rows,
                         N: tl.constexpr, BLOCK: tl.constexpr, HAS_VALID: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = cols < N
    h = tl.load(h_ptr + row * N + cols, mask=m, other=0.0).to(tl.float32)
    live = row < live_rows
    if HAS_VALID:
        live = live & (tl.load(valid_ptr + row, mask=row < live_rows, other=0) != 0)
    lm = m & live
    g = tl.load(gv_ptr + row * N + cols, mask=lm, other=0.0).to(tl.float32)
    c = tl.load(conv_ptr + row * N + cols, mask=lm, other=0.0).to(tl.float32)
    s = (g + c).to(tl.bfloat16).to(tl.float32)
    s = tl.where(lm, s, 0.0)
    tl.store(out_ptr + row * N + cols, (h + s).to(tl.bfloat16), mask=m)


def _k46_contract(full_hidden, gated_value, valid, out, batch) -> bool:
    """_k46_ple_tail's contract with conv_output shaped like gated_value (SGLANG_Q38_PLE_CONV_TAIL)."""
    return (
        full_hidden.dim() == 2 and out.shape == full_hidden.shape
        and gated_value.dim() == 2 and gated_value.shape[1] == full_hidden.shape[1]
        and gated_value.shape[0] <= full_hidden.shape[0] and batch.physical_tokens == full_hidden.shape[0]
        and all(t.dtype == torch.bfloat16 and t.is_cuda and t.is_contiguous() for t in (full_hidden, gated_value, out))
        and (valid is None or (valid.dtype == torch.bool and valid.shape == (gated_value.shape[0],)
                               and valid.is_contiguous()))
    )


def _k46_ple_tail(full_hidden, gated_value, conv_output, valid, out, batch) -> bool:
    """out = full_hidden + pad(where(valid, gated_value + conv_output, 0)); False (nothing launched) off-contract."""
    total = full_hidden.shape[0]
    live = gated_value.shape[0]
    if not (
        full_hidden.dim() == 2 and out.shape == full_hidden.shape
        and gated_value.dim() == 2 and conv_output.shape == gated_value.shape
        and gated_value.shape[1] == full_hidden.shape[1] and live <= total
        and batch.physical_tokens == total
        and all(t.dtype == torch.bfloat16 and t.is_cuda and t.is_contiguous()
                for t in (full_hidden, gated_value, conv_output, out))
        and (valid is None or (valid.dtype == torch.bool and valid.shape == (live,) and valid.is_contiguous()))
    ):
        return False
    if total:
        n = full_hidden.shape[1]
        _k46_ple_tail_kernel[(total, triton.cdiv(n, 4096))](
            full_hidden, gated_value, conv_output,
            valid.view(torch.uint8) if valid is not None else full_hidden, out, live,
            N=n, BLOCK=4096, HAS_VALID=valid is not None, num_warps=8,
        )
    if not _K46_PLE_TAIL_LOGGED[0]:
        _K46_PLE_TAIL_LOGGED[0] = True
        logger.info("K46 PLE tail fused: first call live=%d total=%d valid=%s", live, total, valid is not None)
    return True
def _ple_early() -> bool:
    """Rubin TEP: PLE work that does not read the hidden states (batch layout, n-gram ids, gather, table all-reduce,
    scale, key/value projections, key norm) runs on the PLE prefetch stream off the decode critical chain (bitwise)."""
    return is_sm107_tep()


# Opt-in, read once: target-verify PLE layout in one launch at any batch.
_Q38_PLE_VERIFY_PREPARE_BATCHED = get_bool_env_var(
    "SGLANG_ENABLE_Q38_PLE_VERIFY_PREPARE_BATCHED", "False"
)
# Opt-in, read once: pass the attention output gate to the QSA pool-decode merge.
_QSA_POOL_MERGE_GATE = get_bool_env_var("SGLANG_ENABLE_QSA_POOL_MERGE_GATE", "False")
# PKERN8: the attention output gate fused with o_proj's FP8D per-token quant, bit-identical.
_Q38_GATE_QUANT = os.environ.get("SGLANG_Q38_GATE_QUANT", "0") == "1"
_Q38_GATE_QUANT_LOGGED = set()


def _q38_gate_quant(o_proj, attn_output, gate, head_dim):
    """(codes, scales) = FP8D quant_act(fused_sigmoid_mul(attn_output, gate)) in one launch for o_proj's FP8
    path, or None when o_proj would not take it for these rows."""
    if not _Q38_GATE_QUANT or o_proj.__dict__.get("_q38_fp8d") is None or o_proj.bias is not None:
        return None
    from sglang.srt.layers.quantization import q38_fp8d

    if not q38_fp8d.rows_ok(attn_output):
        return None
    if gate.dim() == 2:
        if not gate.is_contiguous():
            return None
        gate = gate.view(gate.shape[0], -1, head_dim)
    from sglang.kernels.ops.attention import qsa_gate_quant as gq

    if not gq.supported(attn_output, gate):
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing not in _Q38_GATE_QUANT_LOGGED:
        _Q38_GATE_QUANT_LOGGED.add(capturing)
        logger.info("Q38_GATE_QUANT engaged (%s): %d rows", "captured" if capturing else "eager", attn_output.shape[0])
    return gq.sigmoid_mul_quant_fp8(attn_output, gate)


def _q38_gate_quant_warm(model):
    """JIT-compile the fused gate quant at load (as FP8D does its quant), not in the first prefill capture."""
    if not _Q38_GATE_QUANT:
        return
    for m in model.modules():
        if getattr(m, "is_qsa", False) and m.o_proj.__dict__.get("_q38_fp8d") is not None:
            from sglang.kernels.ops.attention import qsa_gate_quant as gq
            from sglang.srt.layers.quantization import q38_fp8d

            a = torch.zeros(q38_fp8d.MIN_ROWS, m.num_heads * m.head_dim, dtype=torch.bfloat16,
                            device=m.o_proj._q38_fp8d[0].device)
            gq.sigmoid_mul_quant_fp8(a, a.view(a.shape[0], m.num_heads, m.head_dim))
            torch.cuda.synchronize()
            return


# QSA4 K14F: MTP draft decode hands the output gate to the K14 merge (the backend says if it applied it).
_QSA4_K14F = get_bool_env_var("SGLANG_QSA4_K14F", "False")
# Rubin TEP (is_sm107_tep): the draft extend and the MTP draft decode hand the output gate to the pool path's merge
# (the backend says if it applied it), and the draft extend's MTP seed capture runs on the indexer stream after the
# attention join (off the attention's critical path), joined back after o_proj.


def _mask_state_indices(
    valid: torch.Tensor, state_indices: torch.Tensor
) -> torch.Tensor:
    """state_indices where valid, else 0 (the state pools' reserved dummy slot)."""
    # A multiply records one kernel in captured CUDA graphs; where() with
    # zeros_like adds a memset node. Exact for int64 times bool.
    if envs.SGLANG_ENABLE_PLE_STATE_INDEX_MASK.get():
        return state_indices * valid
    return torch.where(valid, state_indices, torch.zeros_like(state_indices))


def _ple_table_is_fp8(
    config: Qwen4ExpTextConfig,
    quant_config: Optional[QuantizationConfig],
    prefix: str,
) -> bool:
    """fp8 PLE shards: declared by config, an fp8 checkpoint, or a ModelOpt
    MIXED_PRECISION entry for the ngram table (nvidia/*-Flash-Next-NVFP4)."""
    if config.ple_embedding_dtype == "float8_e4m3fn":
        return True
    if quant_config is None:
        return False
    if quant_config.get_name() == "fp8":
        return True
    if isinstance(quant_config, ModelOptMixedPrecisionConfig):
        return quant_config.resolve_quant_algo(prefix) == "FP8"
    return False


@eager_on_graph(True)
def _breakable_qsa_indexer(layer, hidden_states, positions, output):
    """Writes the top-k into ``output``, the caller's rows of the layer's bridge;
    allocates a new bridge when ``output`` is None."""
    # Read the live batch on every replay of this eager break.
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    if output is not None and _QSA_TOPK_BRIDGE_DIRECT:
        from sglang.srt.layers.attention.qsa.qsa_indexer import prefill_topk_output

        # The selection writes the bridge's rows itself; rows past it end zero,
        # as the stock fill_(0) + copy_ leaves them.
        with prefill_topk_output(output):
            topk = layer._compute_qsa_topk_indices_eager(
                hidden_states=hidden_states,
                positions=positions,
                forward_batch=forward_batch,
            )
        if (
            topk.data_ptr() == output.data_ptr()
            and topk.shape[1] == output.shape[1]
            and topk.shape[0] <= output.shape[0]
        ):
            if not _QSA_TOPK_BRIDGE_LOGGED[0]:
                _QSA_TOPK_BRIDGE_LOGGED[0] = True
                logger.info(
                    "QSA prefill top-k written into the graph bridge "
                    "(SGLANG_QSA_PREFILL_TOPK_BRIDGE_DIRECT; rows=%d of %d, width=%d)",
                    topk.shape[0],
                    output.shape[0],
                    output.shape[1],
                )
            output[topk.shape[0] :].fill_(0)
            return
        output.fill_(0)
        output[: topk.shape[0]].copy_(topk)
        return
    topk = layer._compute_qsa_topk_indices_eager(
        hidden_states=hidden_states,
        positions=positions,
        forward_batch=forward_batch,
    )
    if output is None:
        # Separate buffers cost up to buckets * max_tokens * block_topk * 4B * QSA
        # layers. For 8 buckets / 16K tokens / topk512 / 12 layers: 3 GiB -> 384 MiB
        # shared. Graphs captured on a smaller bridge keep writing and reading it.
        output = topk.new_empty((hidden_states.shape[0], topk.shape[1]))
        layer._qsa_prefill_topk_bridges.insert(0, output)
    output.fill_(0)
    output[: topk.shape[0]].copy_(topk)


def _get_ple_forward_mode(forward_batch: ForwardBatch) -> ForwardMode:
    if forward_batch._original_forward_mode is not None:
        return forward_batch._original_forward_mode
    return forward_batch.forward_mode


def _get_processed_token_count(
    forward_batch: ForwardBatch, physical_tokens: int
) -> int:
    processed_tokens = forward_batch.global_num_token_non_padded_cpu
    if processed_tokens is None and forward_batch.extend_seq_lens_cpu is not None:
        processed_tokens = sum(forward_batch.extend_seq_lens_cpu)
    if processed_tokens is None:
        return physical_tokens
    processed_tokens = int(processed_tokens)
    if not 0 <= processed_tokens <= physical_tokens:
        raise RuntimeError(
            f"invalid PLE token counts: {processed_tokens=}, {physical_tokens=}"
        )
    return processed_tokens


class _PLEBatch(msgspec.Struct, frozen=True):
    mode: ForwardMode
    use_decode_fast_path: bool
    physical_tokens: int
    processed_tokens: int
    lengths: torch.Tensor
    row_width: int
    req_indices: torch.Tensor
    token_offsets: torch.Tensor
    valid_tokens: torch.Tensor
    state_indices: torch.Tensor
    ngram_context: Optional[torch.Tensor]
    ngram_eos_token_id: Optional[int]


class _BreakablePLEBatch:
    """The live batch's PLE layout for the PLE breaks of one forward. A capture
    records this holder, and ``_breakable_prepare_ple_batch`` refills it at every
    replay."""

    def __init__(self):
        self.batch: Optional[_PLEBatch] = None


@eager_on_graph(True)
def _breakable_prepare_ple_batch(
    input_ids, *, ngram_size, ngram_eos_token_id, holder: _BreakablePLEBatch
):
    holder.batch = _prepare_ple_batch(
        input_ids=input_ids,
        forward_batch=get_tc_piecewise_forward_context().forward_batch,
        ngram_size=ngram_size,
        ngram_eos_token_id=ngram_eos_token_id,
    )


@eager_on_graph(True)
def _breakable_ple_prefetch(ple, batch):
    ple.start_prefetch(
        batch=batch.batch,
        forward_batch=get_tc_piecewise_forward_context().forward_batch,
    )


@eager_on_graph(True)
def _breakable_ple_forward(ple, hidden_states, batch, output):
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    if batch.batch is None:
        # Idle batch replayed as a dummy extend: join the collective, add nothing.
        ple.forward_idle(forward_batch)
        output.copy_(hidden_states)
        return
    # PLE pads its output to the token bucket after applying the live layout.
    if _K46_PLE_TAIL:
        embedding = ple(
            hidden_states=hidden_states,
            forward_batch=forward_batch,
            batch=batch.batch,
            k46_residual_out=output,
        )
        if embedding is not None:
            torch.add(hidden_states, embedding, out=output)
        return
    torch.add(
        hidden_states,
        ple(
            hidden_states=hidden_states,
            forward_batch=forward_batch,
            batch=batch.batch,
        ),
        out=output,
    )


@eager_on_graph(True)
def _breakable_commit_ple_batch(batch):
    _commit_ple_batch(
        batch=batch.batch,
        forward_batch=get_tc_piecewise_forward_context().forward_batch,
    )


def _glue8_side_stream(model):
    """The prefetch stream of the first PLE layer after layer 0 (GLUE8), or None."""
    if not torch.cuda.is_current_stream_capturing() or is_in_breakable_cuda_graph():
        return None
    for i in range(model.start_layer + 1, model.end_layer):
        ple = model.layers[i].ple
        if ple is not None:
            return None if ple.ple_embedding.gather_dp_tokens else ple._prefetch_stream
    return None


def _prepare_ple_batch(
    input_ids: torch.Tensor,
    forward_batch: ForwardBatch,
    *,
    ngram_size: Optional[int],
    ngram_eos_token_id: Optional[int],
) -> Optional[_PLEBatch]:
    """Prepare the token layout and the shared N-gram history once per forward."""

    if forward_batch.tbo_parent_token_range is not None:
        raise NotImplementedError("Qwen4 PLE is not compatible with two-batch overlap")
    spec_algorithm = forward_batch.spec_algorithm
    if spec_algorithm is not None and spec_algorithm.is_ngram():
        raise NotImplementedError("Qwen4 PLE does not support NGRAM speculation")
    if (
        forward_batch.spec_info is not None
        and getattr(forward_batch.spec_info, "topk", 1) != 1
    ):
        raise NotImplementedError("Qwen4 PLE speculative decoding supports only topk=1")

    mode = _get_ple_forward_mode(forward_batch)
    get_req_to_token_pool().ple_window_cache = None
    if mode.is_idle():
        return None
    use_decode_fast_path = (
        envs.SGLANG_ENABLE_QWEN4_PLE_FUSION.get() and mode.is_decode()
    )

    if input_ids.dim() > 1:
        input_ids = input_ids.reshape(-1)
    physical_tokens = input_ids.shape[0]
    processed_tokens = _get_processed_token_count(forward_batch, physical_tokens)
    tokens = input_ids[:processed_tokens]
    if _Q38_MK_MTP:
        from sglang.kernels.ops.speculative.q38_mk_mtp.metadata import (
            try_prepare_verify_layout,
        )

        mk_layout = try_prepare_verify_layout(
            input_ids, forward_batch, mode, get_req_to_token_pool(),
            ngram_size=ngram_size, ngram_eos_token_id=ngram_eos_token_id,
            processed_tokens=processed_tokens,
        )
        if mk_layout is not None:
            return _PLEBatch(
                mode=mode, use_decode_fast_path=False,
                physical_tokens=physical_tokens, processed_tokens=processed_tokens,
                lengths=mk_layout.lengths, row_width=4,
                req_indices=mk_layout.req_indices, token_offsets=mk_layout.token_offsets,
                valid_tokens=mk_layout.valid_tokens, state_indices=mk_layout.state_indices,
                ngram_context=mk_layout.ngram_context,
                ngram_eos_token_id=ngram_eos_token_id,
            )
    if _Q38_PLE_VERIFY_PREPARE_BATCHED:
        batched = _try_prepare_ple_verify_batched(
            tokens,
            forward_batch,
            mode,
            physical_tokens=physical_tokens,
            processed_tokens=processed_tokens,
            ngram_size=ngram_size,
            ngram_eos_token_id=ngram_eos_token_id,
        )
        if batched is not None:
            return batched
    positions = torch.arange(processed_tokens, device=tokens.device, dtype=torch.long)

    if mode.is_target_verify():
        assert forward_batch.spec_info is not None
        row_width = int(forward_batch.spec_info.draft_token_num)
        if row_width <= 0 or processed_tokens % row_width != 0:
            raise RuntimeError(
                "target verify rows must contain complete draft strides: "
                f"{processed_tokens=} {row_width=}"
            )
        sequence_count = processed_tokens // row_width
        # Eager verify rows can be shorter than the row stride;
        # ignore the synthetic one-token lengths from DP attention's verify-as-EXTEND.
        lengths = (
            forward_batch.extend_seq_lens[:sequence_count].long()
            if forward_batch.forward_mode.is_target_verify()
            and forward_batch.extend_seq_lens is not None
            else torch.full(
                (sequence_count,),
                row_width,
                dtype=torch.long,
                device=tokens.device,
            )
        )
        if lengths.shape[0] != sequence_count:
            raise RuntimeError(
                "target verify length metadata does not match its fixed rows: "
                f"{lengths.shape[0]=} {sequence_count=}"
            )
        req_indices = torch.div(positions, row_width, rounding_mode="floor")
        token_offsets = positions - req_indices * row_width
    elif mode.is_decode():
        lengths = torch.ones(processed_tokens, dtype=torch.long, device=tokens.device)
        row_width = 1
        req_indices = positions
        token_offsets = torch.zeros_like(positions)
    else:
        if forward_batch.extend_seq_lens is None:
            raise RuntimeError(f"PLE requires sequence lengths in {mode!r}")
        lengths = forward_batch.extend_seq_lens.long()
        extend_seq_lens_cpu = forward_batch.extend_seq_lens_cpu
        row_width = (
            max(extend_seq_lens_cpu, default=0)
            if extend_seq_lens_cpu is not None
            else processed_tokens
        )
        query_start_loc = torch.cat(
            [lengths.new_zeros(1), torch.cumsum(lengths, dim=0)]
        )
        sequence_count = lengths.shape[0]
        req_indices = torch.searchsorted(query_start_loc, positions, right=True) - 1
        if processed_tokens:
            req_indices = req_indices.clamp(min=0, max=sequence_count - 1)
        token_offsets = positions - query_start_loc.index_select(0, req_indices)

    sequence_count = lengths.shape[0]
    if use_decode_fast_path:
        # One token per decode row: every offset is valid, no index-select needed.
        valid_tokens = torch.ones(
            processed_tokens, dtype=torch.bool, device=tokens.device
        )
    else:
        valid_tokens = token_offsets < lengths.index_select(0, req_indices)

    state_indices = (
        get_req_to_token_pool()
        .get_mamba_indices(forward_batch.req_pool_indices[:sequence_count])
        .long()
    )

    # CUDA graph padding uses request slot 0, which may belong to a real request.
    # Map padded sequences to the state pools' reserved dummy slot instead.
    out_cache_loc = forward_batch.out_cache_loc
    if use_decode_fast_path:
        if out_cache_loc is not None:
            state_indices = _mask_state_indices(
                out_cache_loc[:sequence_count].ne(0), state_indices
            )
    else:
        valid = lengths.ne(0)
        if out_cache_loc is not None and mode.is_decode():
            valid = valid & out_cache_loc[:sequence_count].ne(0)
        elif out_cache_loc is not None and mode.is_target_verify():
            valid = valid & out_cache_loc[:processed_tokens].reshape(
                sequence_count, row_width
            ).ne(0).any(dim=1)
        state_indices = _mask_state_indices(valid, state_indices)

    ngram_context = None
    if ngram_size is not None:
        assert ngram_eos_token_id is not None
        if use_decode_fast_path:
            # One token per decode row:
            # this view is the padded tensor the general path would materialize.
            padded = tokens.unsqueeze(1)
        else:
            padded = tokens.new_full((sequence_count, row_width), ngram_eos_token_id)
            if processed_tokens:
                padded[req_indices, token_offsets] = torch.where(
                    valid_tokens,
                    tokens,
                    tokens.new_full((), ngram_eos_token_id),
                )
        # Read once, before the layer loop: wait for the layer whose host
        # load-back restores the context.
        router = get_token_to_kv_pool().layer_router
        router.wait_for_part(NGRAM_PART)
        history = router.part_view(NGRAM_PART).get_context(state_indices)
        if history.shape[1] != ngram_size - 1:
            raise RuntimeError(
                "Qwen4 PLE N-gram cache has the wrong context width: "
                f"{history.shape[1]=} {ngram_size=}"
            )
        ngram_context = torch.cat([history, padded], dim=1)

    return _PLEBatch(
        mode=mode,
        use_decode_fast_path=use_decode_fast_path,
        physical_tokens=physical_tokens,
        processed_tokens=processed_tokens,
        lengths=lengths,
        row_width=row_width,
        req_indices=req_indices,
        token_offsets=token_offsets,
        valid_tokens=valid_tokens,
        state_indices=state_indices,
        ngram_context=ngram_context,
        ngram_eos_token_id=ngram_eos_token_id,
    )


def _try_prepare_ple_verify_batched(
    tokens: torch.Tensor,
    forward_batch: ForwardBatch,
    mode: ForwardMode,
    *,
    physical_tokens: int,
    processed_tokens: int,
    ngram_size: Optional[int],
    ngram_eos_token_id: Optional[int],
) -> Optional[_PLEBatch]:
    """The target-verify branch of ``_prepare_ple_batch`` in one launch, bit-identical;
    None (nothing launched) outside its contract, so the caller runs the torch ops."""
    from sglang.kernels.ops.embeddings import qwen4_ple_verify_prepare as ple_prepare
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool

    if not (
        mode.is_target_verify()
        and forward_batch.forward_mode.is_target_verify()
        and not is_in_breakable_cuda_graph()
        and get_parallel().pp_size == 1
        and not is_cp_active(forward_batch)
        and forward_batch.spec_info is not None
        and ngram_size is not None
        and ngram_eos_token_id is not None
    ):
        return None
    width = int(forward_batch.spec_info.draft_token_num)
    if width <= 0 or processed_tokens == 0 or processed_tokens % width:
        return None
    count = processed_tokens // width
    pool = get_req_to_token_pool()
    router = get_token_to_kv_pool().layer_router
    view = router.part_view(NGRAM_PART)
    if type(pool) is not HybridReqToTokenPool or view is None:
        return None
    requests = forward_batch.req_pool_indices[:count]
    lengths = forward_batch.extend_seq_lens
    if lengths is not None:
        lengths = lengths[:count]
    locations = forward_batch.out_cache_loc
    if locations is not None:
        locations = locations[:processed_tokens]
    history = view.context
    if not ple_prepare.can_prepare(
        tokens,
        lengths,
        requests,
        locations,
        pool.req_index_to_mamba_index_mapping,
        history,
        width,
        ngram_size,
    ):
        return None
    # The torch branch waits here, before its history read.
    router.wait_for_part(NGRAM_PART)
    layout = ple_prepare.prepare_verify_layout(
        tokens,
        lengths,
        requests,
        locations,
        pool.req_index_to_mamba_index_mapping,
        history,
        width,
        ngram_eos_token_id,
    )
    batch = _PLEBatch(
        mode=mode,
        use_decode_fast_path=False,
        physical_tokens=physical_tokens,
        processed_tokens=processed_tokens,
        lengths=layout.lengths,
        row_width=width,
        req_indices=layout.req_indices,
        token_offsets=layout.token_offsets,
        valid_tokens=layout.valid_tokens,
        state_indices=layout.state_indices,
        ngram_context=layout.ngram_context,
        ngram_eos_token_id=ngram_eos_token_id,
    )
    # compute_ngram_ids' unfold + index for this batch, already written by the kernel.
    pool.ple_window_cache = (batch, layout.contexts, None)
    return batch


def _commit_ple_batch(batch: Optional[_PLEBatch], forward_batch: ForwardBatch) -> None:
    """Commit the shared N-gram history after every PLE layer consumed it."""

    if batch is None or batch.ngram_context is None or not batch.processed_tokens:
        return

    pool = get_req_to_token_pool()
    ngram = get_token_to_kv_pool().layer_router.part_view(NGRAM_PART)
    context = batch.ngram_context
    context_len = context.shape[1] - batch.row_width
    if batch.mode.is_target_verify():
        step_contexts = context.unfold(1, context_len, 1)[:, 1:]
        valid_steps = batch.valid_tokens.reshape(
            batch.lengths.shape[0], batch.row_width
        )
        dst_indices_raw = select_verify_intermediate_state_indices(
            None,
            forward_batch.req_pool_indices,
            batch.lengths.ne(0),
            pool.size,
        )
        ngram.set_intermediate_context(
            torch.where(
                valid_steps.unsqueeze(-1),
                step_contexts,
                torch.full_like(step_contexts, batch.ngram_eos_token_id),
            ),
            dst_indices_raw,
        )
        return

    if batch.use_decode_fast_path:
        # Decode advances every two-token history by exactly one column.  Slicing
        # preserves the int64 values while avoiding arange + gather launches.
        next_context = context[:, batch.row_width :]
        ngram.set_context(batch.state_indices, next_context)
        track = _ple_track_targets(forward_batch, batch)
        if track is not None:
            track_indices, _ = track
            ngram.set_context(track_indices, next_context)
        return

    context_cols = torch.arange(context_len, device=context.device, dtype=torch.long)
    next_context = context.gather(
        1, batch.lengths.unsqueeze(1) + context_cols.unsqueeze(0)
    )
    ngram.set_context(batch.state_indices, next_context)

    track = _ple_track_targets(forward_batch, batch)
    if track is not None:
        track_indices, track_offsets = track
        ngram.set_context(
            track_indices,
            context.gather(1, track_offsets.unsqueeze(1) + context_cols.unsqueeze(0)),
        )


def _ple_track_targets(
    forward_batch: ForwardBatch, batch: _PLEBatch
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Destination slots and gather offsets for the extra-buffer track snapshot.

    With extra_buffer the radix tree caches the ping-pong track slot,
    not the working slot.
    Both PLE side states are laid out [incoming_state | chunk tokens],
    so the boundary value is the state's own gather at a smaller offset;
    callers differ only in tensor rank, hence offsets rather than a gather.
    Masked-off rows route to reserved slot 0, so the shape stays graph-capturable.
    None when tracking is inactive or its metadata is absent.
    """
    track_indices = forward_batch.mamba_track_indices
    track_mask = forward_batch.mamba_track_mask
    if track_indices is None or track_mask is None:
        return None

    rows = batch.lengths.shape[0]
    track_indices = track_indices[:rows]
    dst = torch.where(track_mask[:rows], track_indices, torch.zeros_like(track_indices))

    if batch.mode.is_decode():
        # One token per step, so the boundary offset is the current one. Decode never
        # carries mamba_track_seqlens, so this path must not consult it.
        return dst, batch.lengths

    aligned = forward_batch.mamba_track_aligned_lens()
    if aligned is None:
        return None

    return dst, aligned[:rows].clamp(min=0).minimum(batch.lengths)


def _pad_token_rows(x: torch.Tensor, total_tokens: int) -> torch.Tensor:
    if x.shape[0] == total_tokens:
        return x
    out = x.new_zeros((total_tokens, *x.shape[1:]))
    out[: x.shape[0]] = x
    return out


def _use_attn_tp_ngram() -> bool:
    return is_dp_attention_enabled() and envs.SGLANG_USE_ATTN_TP_NGRAM.get()


# PLE on DEP decode: SHARED_DP_ROLE makes TP rank 0 the node table's creator and the other ranks attachers
# (--ple-offload-backend shared); AB_SYMM allocates the lookup output in symmetric memory on attention-TP ranks.
_PLE_SHARED_DP_ROLE = os.environ.get("SGLANG_Q38_PLE_SHARED_DP_ROLE") == "1"
_PLE_AB_SYMM = os.environ.get("SGLANG_Q38_PLE_AB_SYMM") == "1"


class Qwen4ExpPLEGroupedNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        group_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})"
            )
        self.eps = eps
        self.group_size = group_size
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        # The JIT kernel requires group_size to be a multiple of 512; this is
        # init-static, so resolve it once here (device/dtype stay per-call).
        effective_group_size = group_size if group_size is not None else hidden_size
        self._jit_group_size = (
            effective_group_size if effective_group_size % 512 == 0 else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._jit_group_size is not None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
                grouped_gemma_rmsnorm,
            )

            return grouped_gemma_rmsnorm(x, self.weight, self._jit_group_size, self.eps)
        compute_dtype = x.dtype
        x_float = x.float()
        if self.group_size is None:
            variance = x_float.pow(2).mean(dim=-1, keepdim=True)
        else:
            group_shape = x_float.shape[:-1] + (-1, self.group_size)
            variance = x_float.reshape(group_shape).pow(2).mean(dim=-1, keepdim=True)
            variance = variance.expand(group_shape).reshape_as(x_float)
        x_norm = x_float * torch.rsqrt(variance + self.eps)
        weight = self.weight.float() + 1.0
        return (x_norm * weight).to(compute_dtype)


class Qwen4ExpNGramEmbedding(nn.Module):
    _MASK64 = (1 << 64) - 1
    _SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
    _SPLITMIX_M1 = 0xBF58476D1CE4E5B9
    _SPLITMIX_M2 = 0x94D049BB133111EB
    _PRIME_1 = 10007

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        embedding_dim: int,
        ple_layer_index: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.ngram_embed_dim = int(embedding_dim)
        self.ngram_size = int(config.ngram_size)
        self.heads_per_ngram = int(config.heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = int(ple_layer_index)
        self.unigram_vocab_size = int(config.vocab_size)
        if self.ngram_size < 2:
            raise ValueError(f"ngram_size must be >= 2, got {self.ngram_size}")
        if self.heads_per_ngram <= 0:
            raise ValueError(f"heads_per_ngram must be > 0, got {self.heads_per_ngram}")
        if self.ngram_embed_dim % self.ngram_heads != 0:
            raise ValueError(
                "ple_embed_dim must be divisible by total ngram heads: "
                f"{self.ngram_embed_dim} % {self.ngram_heads} != 0"
            )
        self.ngram_vocab_size_base = int(config.ngram_vocab_size_base)
        if self.ngram_vocab_size_base <= 0:
            raise ValueError("ngram_vocab_size_base must be > 0")
        self.make_ngram_vocab_size_divisible_by = int(
            config.make_ngram_vocab_size_divisible_by
        )
        self.head_dim_per_ngram = self.ngram_embed_dim // self.ngram_heads
        self.eos_token_id = int(config.eos_token_id)
        self.enable_ple_fusion = envs.SGLANG_ENABLE_QWEN4_PLE_FUSION.get()

        self.register_buffer(
            "layer_multipliers",
            self._build_layer_multipliers(self.ngram_size),
            persistent=True,
        )
        head_vocab_sizes, head_offsets, total_vocab_size = (
            self._build_head_vocab_and_offsets()
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(head_vocab_sizes, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(head_offsets, dtype=torch.long),
            persistent=True,
        )
        padded_vocab_size = (
            (total_vocab_size + self.make_ngram_vocab_size_divisible_by - 1)
            // self.make_ngram_vocab_size_divisible_by
        ) * self.make_ngram_vocab_size_divisible_by
        self.use_attn_tp_ngram = _use_attn_tp_ngram()
        self.gather_dp_tokens = (
            is_dp_attention_enabled()
            and get_parallel().attn_dp_size > 1
            and not self.use_attn_tp_ngram
        )
        ngram_prefix = f"{prefix}.ngram_embedding" if prefix else "ngram_embedding"
        offload_embedding = bool(config.ple_offload_embedding)
        # Offload only needs this embedding's metadata: build it on meta so the
        # shard is never allocated on the device.
        with torch.device("meta") if offload_embedding else nullcontext():
            ngram_embedding = VocabParallelEmbedding(
                padded_vocab_size,
                self.head_dim_per_ngram,
                params_dtype=(
                    torch.float8_e4m3fn
                    if _ple_table_is_fp8(config, quant_config, ngram_prefix)
                    else torch.bfloat16
                ),
                output_dtype=torch.bfloat16,
                use_attn_tp_group=self.use_attn_tp_ngram,
            )
        # weight_scale stays a real device tensor.
        ngram_embedding.register_buffer(
            "weight_scale", torch.ones(1, dtype=torch.bfloat16), persistent=True
        )
        if offload_embedding:
            ngram_embedding = Qwen4ExpPinnedHostEmbedding(
                ngram_embedding,
                backend=getattr(config, "ple_offload_backend", "pinned"),
                table_dir=getattr(config, "ple_offload_dir", None),
                shared_name=getattr(config, "ple_offload_shared_name", None),
                shared_role=getattr(config, "ple_offload_shared_role", "auto"),
            )
        self.ngram_embedding = ngram_embedding

    @classmethod
    def _splitmix64(cls, x: int) -> int:
        x = (x + cls._SPLITMIX_GAMMA) & cls._MASK64
        x = ((x ^ (x >> 30)) * cls._SPLITMIX_M1) & cls._MASK64
        x = ((x ^ (x >> 27)) * cls._SPLITMIX_M2) & cls._MASK64
        return (x ^ (x >> 31)) & cls._MASK64

    def _build_layer_multipliers(self, size: int) -> torch.Tensor:
        seed = int(getattr(self.config, "seed", 1234))
        max_long = (1 << 63) - 1
        m_max = max_long // max(self.unigram_vocab_size, 1)
        half_bound = max(1, m_max // 2)
        values = []
        base_seed = seed + self._PRIME_1 * self.ple_layer_index
        for idx in range(size):
            x0 = (base_seed + self._SPLITMIX_GAMMA * (idx + 1)) & self._MASK64
            mixed = self._splitmix64(x0)
            values.append(int(2 * (mixed % half_bound) + 1))
        return torch.tensor(values, dtype=torch.long)

    @staticmethod
    def _find_nth_prime_after(start: int, n: int) -> int:
        prime = int(start)
        for _ in range(n):
            prime = int(sympy.nextprime(prime))
        return prime

    def _build_head_vocab_and_offsets(self):
        sizes = []
        offsets = []
        total = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = self._find_nth_prime_after(
                self.ngram_vocab_size_base - 1, global_head_idx + 1
            )
            sizes.append(size)
            offsets.append(total)
            total += size
        return sizes, offsets, total

    def _embed_ngram_ids(
        self,
        ngram_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> torch.Tensor:
        lookup_ids, semantic_tokens = self._prepare_embedding_lookup(
            ngram_ids, forward_batch, physical_tokens
        )
        embeddings = self.ngram_embedding(lookup_ids)
        embeddings = embeddings * self.ngram_embedding.weight_scale
        return self._finish_embedding_lookup(
            embeddings, semantic_tokens, forward_batch, physical_tokens
        )

    def _prepare_embedding_lookup(
        self,
        ngram_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> Tuple[torch.Tensor, int]:
        semantic_tokens = ngram_ids.shape[0]
        if not self.gather_dp_tokens:
            return ngram_ids, semantic_tokens

        padded_ngram_ids = _pad_token_rows(ngram_ids, physical_tokens)
        global_tokens = forward_batch.global_dp_buffer_len
        if global_tokens is None:
            raise RuntimeError(
                "global-TP Qwen4 N-gram lookup under DP attention requires a "
                "DP token layout; set SGLANG_USE_ATTN_TP_NGRAM=1 to shard the "
                "table within each attention-TP group"
            )

        global_ngram_ids = ngram_ids.new_empty((global_tokens, *ngram_ids.shape[1:]))
        dp_gather_replicate(
            global_ngram_ids, padded_ngram_ids.contiguous(), forward_batch
        )
        return global_ngram_ids, semantic_tokens

    def _finish_embedding_lookup(
        self,
        embeddings: torch.Tensor,
        semantic_tokens: int,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> torch.Tensor:
        if not self.gather_dp_tokens:
            return embeddings
        local_embeddings = embeddings.new_empty(
            (physical_tokens, *embeddings.shape[1:])
        )
        dp_scatter(local_embeddings, embeddings.contiguous(), forward_batch)
        return local_embeddings[:semantic_tokens]

    def _hash_contexts(
        self, contexts: torch.Tensor, *, decode_sized: bool = False
    ) -> torch.Tensor:
        contexts = contexts.to(torch.long)
        if self.enable_ple_fusion and decode_sized:
            from sglang.kernels.ops.embeddings.qwen4_ngram import (
                can_fuse_qwen4_ngram_hash,
                fused_qwen4_ngram_hash,
            )

            if can_fuse_qwen4_ngram_hash(
                contexts,
                self.layer_multipliers,
                self.ngram_heads_vocab_sizes,
                self.ngram_heads_offsets,
            ):
                return fused_qwen4_ngram_hash(
                    contexts,
                    self.layer_multipliers,
                    self.ngram_heads_vocab_sizes,
                    self.ngram_heads_offsets,
                    self.eos_token_id,
                )

        pool = get_req_to_token_pool()
        cached = pool.ple_window_cache
        if cached is not None and cached[1] is contexts and cached[2] is not None:
            shifted_tokens = cached[2]
            assert len(shifted_tokens) == self.ngram_size
        else:
            shifted_tokens = [contexts]
            for shift in range(1, self.ngram_size):
                shifted_tokens.append(self._shift_right_ignore_eos(contexts, shift))
            if cached is not None and cached[1] is contexts:
                pool.ple_window_cache = (cached[0], contexts, shifted_tokens)

        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            ngram_idx = ngram - 2
            start_idx = ngram_idx * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mix = shifted_tokens[0] * self.layer_multipliers[0]
            for pos in range(1, ngram):
                mix = torch.bitwise_xor(
                    mix, shifted_tokens[pos] * self.layer_multipliers[pos]
                )
            head_vocab_sizes = self.ngram_heads_vocab_sizes[start_idx:end_idx]
            head_offsets = self.ngram_heads_offsets[start_idx:end_idx]
            ngram_ids = torch.remainder(
                mix[:, -1:].unsqueeze(-1), head_vocab_sizes.view(1, 1, -1)
            )
            ngram_ids = ngram_ids + head_offsets.view(1, 1, -1)
            blocks.append(ngram_ids[:, 0])
        return torch.cat(blocks, dim=-1)

    def _shift_right_ignore_eos(self, tensor: torch.Tensor, n: int) -> torch.Tensor:
        if n == 0:
            return tensor
        batch_size, seq_len = tensor.shape
        idx = torch.arange(seq_len, device=tensor.device, dtype=torch.long)
        eos_mask = tensor == self.eos_token_id
        eos_pos = torch.where(eos_mask, idx, -1)
        if seq_len <= 8 and os.environ.get("SGLANG_Q38_PLE_SMALL_CUMMAX", "0") == "1":
            # The n-gram window is 3 wide; torch's innermost-dim scan takes ~180 us for [32K, 3] longs (bitwise).
            cols = [eos_pos[:, 0]]
            for j in range(1, seq_len):
                cols.append(torch.maximum(cols[-1], eos_pos[:, j]))
            prev_eos_inclusive = torch.stack(cols, dim=1)
        else:
            prev_eos_inclusive = torch.cummax(eos_pos, dim=1).values
        prev_eos = torch.cat(
            [eos_pos.new_full((batch_size, 1), -1), prev_eos_inclusive[:, :-1]],
            dim=1,
        )
        segment_start = prev_eos + 1
        pos_in_segment = idx.unsqueeze(0) - segment_start
        src_idx = idx - n
        gather_idx = torch.clamp(src_idx, min=0).unsqueeze(0).expand(batch_size, -1)
        shifted = tensor.gather(dim=1, index=gather_idx)
        valid_mask = (pos_in_segment >= n) & (src_idx.unsqueeze(0) >= 0)
        return torch.where(valid_mask, shifted, tensor.new_full((), self.eos_token_id))

    def forward_idle(self, forward_batch: ForwardBatch) -> None:
        if not self.gather_dp_tokens:
            return
        input_ids = forward_batch.input_ids.reshape(-1)
        dummy_ids = input_ids.new_zeros((input_ids.shape[0], self.ngram_heads))
        self._embed_ngram_ids(dummy_ids, forward_batch, input_ids.shape[0])

    def forward(
        self,
        batch: _PLEBatch,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        ngram_ids = self.compute_ngram_ids(batch)
        embeddings = self._embed_ngram_ids(
            ngram_ids, forward_batch, batch.physical_tokens
        )
        return embeddings.flatten(start_dim=-2)

    def compute_ngram_ids(self, batch: _PLEBatch) -> torch.Tensor:
        assert batch.ngram_context is not None
        pool = get_req_to_token_pool()
        cached = pool.ple_window_cache
        if cached is not None and cached[0] is batch:
            contexts = cached[1]
        else:
            if batch.use_decode_fast_path:
                contexts = batch.ngram_context
            else:
                contexts = batch.ngram_context.unfold(1, self.ngram_size, 1)[
                    batch.req_indices, batch.token_offsets
                ]
            contexts = contexts.to(torch.long)
            pool.ple_window_cache = (batch, contexts, None)
        return self._hash_contexts(
            contexts,
            decode_sized=batch.mode.is_decode() or batch.mode.is_target_verify(),
        )


@triton.jit
def _gather_ple_embedding_from_pinned_kernel(
    weight_ptr,
    ids_ptr,
    output_ptr,
    embedding_dim,
    tp_vocab_start,
    tp_vocab_end,
    is_fp8: tl.constexpr,
    BLOCK_D: tl.constexpr,
    PDL_SMALL: tl.constexpr = False,
):
    # Protect dynamic reads and reused-buffer writes before relaxing this edge.
    if PDL_SMALL:
        tl.extra.cuda.gdc_wait()
    row_id = tl.program_id(0)
    global_idx = tl.load(ids_ptr + row_id)
    in_range = (global_idx >= tp_vocab_start) & (global_idx < tp_vocab_end)
    local_idx = tl.where(in_range, global_idx - tp_vocab_start, 0)
    offsets = tl.arange(0, BLOCK_D)
    mask = offsets < embedding_dim
    if is_fp8:
        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.float8e4nv))
    else:
        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    values = tl.load(
        weight_ptr + local_idx * embedding_dim + offsets,
        mask=mask,
        other=0.0,
    ).to(tl.bfloat16)
    tl.store(
        output_ptr + row_id * embedding_dim + offsets,
        tl.where(in_range, values, 0.0),
        mask=mask,
    )
    if PDL_SMALL:
        tl.extra.cuda.gdc_launch_dependents()


class Qwen4ExpPinnedHostEmbedding(VocabParallelEmbedding):
    """PLE table read directly from host memory (pinned, or a file-backed mmap).

    The table stays in its checkpoint storage dtype (fp8 with a per-tensor
    weight_scale for fp8 checkpoints, bf16 otherwise); gathers emit bf16.

    The source weight may be on the meta device; only its metadata is used.
    """

    _COPIED_ATTRIBUTES = (
        "quant_config",
        "enable_tp",
        "use_attn_tp_group",
        "tp_size",
        "num_embeddings",
        "org_vocab_size",
        "padding_size",
        "num_added_embeddings",
        "use_presharded_weights",
        "org_vocab_size_padded",
        "num_embeddings_padded",
        "shard_indices",
        "embedding_dim",
        "num_embeddings_per_partition",
        "num_org_embeddings_per_partition",
        "num_added_embeddings_per_partition",
    )

    def __init__(
        self,
        embedding: VocabParallelEmbedding,
        *,
        backend: str = "pinned",
        table_dir: Optional[str] = None,
        shared_name: Optional[str] = None,
        shared_role: str = "auto",
    ) -> None:
        nn.Module.__init__(self)
        if not isinstance(embedding.quant_method, UnquantizedEmbeddingMethod):
            raise NotImplementedError(
                "PLE embedding offload requires an unquantized embedding table"
            )
        if embedding.weight.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise TypeError(
                "PLE embedding offload requires bfloat16 or fp8 weights, got "
                f"{embedding.weight.dtype}"
            )
        if embedding.num_added_embeddings:
            raise NotImplementedError(
                "PLE embedding offload does not support added vocabulary rows"
            )
        for name in self._COPIED_ATTRIBUTES:
            setattr(self, name, getattr(embedding, name))
        # The unquantized CUDA post-load hook is a no-op. Exclude this CPU-only
        # table so the generic loader does not stage it back to GPU unnecessarily.
        self.quant_method = None

        if _PLE_SHARED_DP_ROLE and backend == "shared" and self.use_attn_tp_group and is_dp_attention_enabled():
            # One DEP server holds the node's table: TP rank 0 creates it, the other ranks attach.
            shared_role = "creator" if get_parallel().tp_rank == 0 else "attacher"
        source_weight = embedding.weight
        tag = (
            f"rows{self.shard_indices.org_vocab_start_index}"
            f"-{self.shard_indices.org_vocab_end_index}"
        )
        # SGLANG_PLE_COMPRESS + shared backend: the node shares the compressed table, built by
        # qwen4_exp_ple_codec after loading. The creator loads a private table and compresses it
        # into the shared one; an attacher loads nothing (a 0-row stub) and maps it.
        self._ple_share = _ple_codec.shared_plan(
            backend, source_weight.shape, source_weight.dtype, tag, table_dir, shared_name, shared_role
        )
        if self._ple_share is not None and not self._ple_share.creator:
            host_table = torch.empty(
                (0, source_weight.shape[1]), dtype=source_weight.dtype, device="cpu"
            )
        else:
            host_table = allocate_ple_host_table(
                shape=source_weight.shape,
                dtype=source_weight.dtype,
                backend="pinned" if self._ple_share is not None else backend,
                table_dir=table_dir,
                # Each TP rank holds a different vocabulary shard of the same shape.
                tag=tag,
                shared_name=shared_name,
                shared_role=shared_role,
            )
        # Shared backend only: an attaching server skips the copy and checks the
        # creator's table once loading ends.
        self._shared_table = getattr(host_table, "_sglang_ple_shared", None)
        # Only the file backend has anything to prefetch (rows live on storage).
        self._file_prefetcher = make_ple_file_prefetcher(host_table)
        # ... and only it needs its resident set bounded: a fault maps a whole
        # folio, so the mapping would otherwise creep towards the full table.
        self._file_rss_trimmer = make_ple_file_rss_trimmer(host_table)
        cpu_weight = nn.Parameter(host_table, requires_grad=False)
        for name, value in vars(source_weight).items():
            setattr(cpu_weight, name, value)
        cpu_weight.weight_loader = self.weight_loader
        self.register_parameter("weight", cpu_weight)
        # The scale is tiny; keep it with the model instead of offloading it
        # with the table.
        self.register_buffer("weight_scale", embedding.weight_scale, persistent=True)
        del embedding.weight
        self._block_d = triton.next_power_of_2(self.embedding_dim)
        # SGLANG_PLE_COMPRESS: set after loading (qwen4_exp_ple_codec); the table is then a stub.
        self._ple_codec = None

    def allocate_output(
        self, shape: Tuple[int, ...], device: torch.device
    ) -> torch.Tensor:
        allocation_context = nullcontext()
        if self.tp_size > 1 or (_PLE_AB_SYMM and self.use_attn_tp_group):
            allocation_context = use_symmetric_memory(
                get_parallel().tp_group, disabled=not is_allocation_symmetric()
            )
        with allocation_context, torch.inference_mode(False):
            # The gather kernel emits bf16 rows regardless of the table dtype.
            return torch.empty(shape, dtype=torch.bfloat16, device=device)

    def gather(
        self, input_ids: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        expected_shape = (*input_ids.shape, self.embedding_dim)
        if out is None:
            output = self.allocate_output(expected_shape, input_ids.device)
        else:
            if tuple(out.shape) != expected_shape:
                raise ValueError(
                    f"invalid PLE prefetch output shape: {tuple(out.shape)} != "
                    f"{expected_shape}"
                )
            if out.dtype != torch.bfloat16 or out.device != input_ids.device:
                raise ValueError(
                    "PLE prefetch output must be bfloat16 on the id device"
                )
            output = out

        flat_ids = input_ids.reshape(-1).long()
        if flat_ids.numel():
            if self._ple_codec is not None:
                self._ple_codec.gather(
                    flat_ids,
                    output,
                    self.shard_indices.org_vocab_start_index,
                    self.shard_indices.org_vocab_end_index,
                    pdl=_PDL_SMALL,
                )
                return output
            if self._file_prefetcher is not None:
                self._file_prefetcher.enqueue(
                    flat_ids,
                    vocab_start=self.shard_indices.org_vocab_start_index,
                    vocab_end=self.shard_indices.org_vocab_end_index,
                )
            if _ple_gather.ROWS:
                _ple_gather.gather_rows(
                    weight_ptr=self.weight.data_ptr(),
                    flat_ids=flat_ids,
                    output=output,
                    embedding_dim=self.embedding_dim,
                    tp_vocab_start=self.shard_indices.org_vocab_start_index,
                    tp_vocab_end=self.shard_indices.org_vocab_end_index,
                    is_fp8=self.weight.dtype == torch.float8_e4m3fn,
                    block_d=self._block_d,
                    pdl_small=_PDL_SMALL,
                )
                return output
            _gather_ple_embedding_from_pinned_kernel[(flat_ids.numel(),)](
                self.weight.data_ptr(),
                flat_ids,
                output,
                embedding_dim=self.embedding_dim,
                tp_vocab_start=self.shard_indices.org_vocab_start_index,
                tp_vocab_end=self.shard_indices.org_vocab_end_index,
                is_fp8=self.weight.dtype == torch.float8_e4m3fn,
                BLOCK_D=self._block_d,
                launch_pdl=_PDL_SMALL,
                PDL_SMALL=_PDL_SMALL,
            )
        return output

    def reduce(self, output: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1 and not get_attn_tp_context().input_scattered:
            if self.use_attn_tp_group:
                return attn_tp_all_reduce(output)
            return tensor_model_parallel_all_reduce(output)
        return output

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.reduce(self.gather(input_ids))


def _ple_scale(embedding: nn.Module):
    """SGLANG_Q38_PLE_SCALE_SCALAR=1 (read per call): the PLE weight scale as a Python float, cached once outside
    capture. A bf16 tensor times that float is torch's vectorized kernel with the same FP32 product and one BF16
    rounding (bitwise); times the [1] device tensor it is the broadcast elementwise_kernel (221 us per 32K rows)."""
    if os.environ.get("SGLANG_Q38_PLE_SCALE_SCALAR", "0") != "1":
        return embedding.weight_scale
    value = getattr(embedding, "_q38_scale_float", None)
    if value is None:
        ws = embedding.weight_scale
        if ws.numel() != 1 or ws.dtype != torch.bfloat16 or (ws.is_cuda and torch.cuda.is_current_stream_capturing()):
            return embedding.weight_scale
        value = embedding._q38_scale_float = float(embedding.weight_scale.float().item())
    return value


class Qwen4ExpPLELayer(nn.Module):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        layer_id: Optional[int] = None,
        ple_layer_index: int = 0,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.ple_embed_dim = config.ple_embed_dim
        self.conv_kernel_size = config.ple_conv_kernel_size
        self.hc_count = config.hc_count
        self.hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embedding = Qwen4ExpNGramEmbedding(
            config,
            self.ple_embed_dim,
            ple_layer_index=ple_layer_index,
            quant_config=quant_config,
            prefix=f"{prefix}.ple_embedding" if prefix else "ple_embedding",
        )
        self.short_conv_dilation = self.ple_embedding.ngram_size
        self.short_conv_state_len = (
            self.conv_kernel_size - 1
        ) * self.short_conv_dilation
        self.conv_channels = self.hc_hidden_size
        self.key_proj = ReplicatedLinear(
            self.ple_embed_dim,
            self.conv_channels,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.key_proj",
        )
        self.value_proj = ReplicatedLinear(
            self.ple_embed_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.value_proj",
        )
        norm_hidden = self.hc_hidden_size
        norm_group = self.hidden_size
        self.norm_key = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.norm_query = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.norm_conv = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_channels,
            out_channels=self.conv_channels,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_channels,
            padding=(self.conv_kernel_size - 1) * self.short_conv_dilation,
            dilation=self.short_conv_dilation,
            bias=False,
        )
        nn.init.zeros_(self.conv1d.weight)
        from sglang.srt.runtime_context import new_forward_helper_stream

        self._prefetch_stream = (
            new_forward_helper_stream() if config.ple_offload_embedding else None
        )
        self._graph_prefetch_buffers = {}
        self._eager_prefetch_buffer = None
        self._prefetch_state = None

    def _apply_ple_norm(self, norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
        y = norm(x.flatten(-2, -1))
        return y.unflatten(-1, (self.hc_count, self.hidden_size))

    def _fused_gate_chain(self, key, query, value, batch):
        """SGLANG_Q38_PLE_GATE_CHAIN=1: (gated_value, norm_conv(gated_value)) as [T, HC * H] from one kernel on the
        stock JIT-norm + fused-gate-post prefill path, else None."""
        if not _ple_fused.gate_chain_on() or batch.use_decode_fast_path or not _PLE_PREFILL_FUSED_GATE:
            return None
        if self.ple_embedding.enable_ple_fusion and batch.mode.is_target_verify():
            return None
        from sglang.kernels.ops.elementwise import qwen4_gate as qg

        norms = (self.norm_key, self.norm_query, self.norm_conv)
        if not (
            key.is_cuda
            and key.dtype == torch.bfloat16
            and query.dtype == key.dtype
            and value.dtype == key.dtype
            and self.hidden_size == 2560
            and key.shape == query.shape
            and key.shape[1] == self.hc_count * self.hidden_size
            and key.stride(1) == 1
            and query.stride(1) == 1
            and value.is_contiguous()
            and value.shape == (key.shape[0], self.hidden_size)
            and all(n._jit_group_size == 2560 and n.weight.dtype == key.dtype for n in norms)
            and len({n.eps for n in norms}) == 1
            and qg.qwen4_gate_post_ready(key.device)
        ):
            return None
        divide = qg._POST_STATE["divide"]
        return _ple_fused.fused_gate_chain(
            key, query, value, self.norm_key.weight, self.norm_query.weight, self.norm_conv.weight,
            self.norm_key.eps, divide, *qg._post_consts(divide),
        )

    def _short_conv(
        self,
        x: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
        tail: Optional[tuple] = None,
    ) -> Optional[torch.Tensor]:
        """``tail`` = (hidden, gated_value, valid, out): SGLANG_Q38_PLE_CONV_TAIL may write the K46 tail into
        ``out`` from the conv pass and return None."""
        if x.shape[0] == 0:
            return x
        short_conv = get_token_to_kv_pool().layer_router.read(
            self.layer_id, SHORT_CONV_PART
        )
        conv_state = short_conv.view.layer_cache(short_conv.view_layer_id)

        if batch.use_decode_fast_path:
            # With row_width=1 the padded/transpose path is x.unsqueeze(-1),
            # and each state boundary is a one-column shift; conv and SiLU stay native.
            from sglang.kernels.ops.mamba.qwen4_short_conv import (
                can_fuse_qwen4_short_conv_state,
                fused_qwen4_short_conv_state,
            )

            fused_state = can_fuse_qwen4_short_conv_state(
                conv_state, batch.state_indices, x
            )
            if fused_state:
                conv_input = fused_qwen4_short_conv_state(
                    conv_state, batch.state_indices, x
                )
            else:
                state = conv_state.index_select(0, batch.state_indices).to(
                    dtype=x.dtype
                )
                conv_input = torch.cat([state, x.unsqueeze(-1)], dim=-1)
            conv_output = F.conv1d(
                conv_input,
                self.conv1d.weight.to(dtype=x.dtype),
                bias=None,
                dilation=self.short_conv_dilation,
                groups=self.conv_channels,
            ).squeeze(-1)
            next_state = conv_input[:, :, batch.row_width :]
            if not fused_state:
                conv_state[batch.state_indices] = next_state.to(dtype=conv_state.dtype)

            track = _ple_track_targets(forward_batch, batch)
            if track is not None:
                track_indices, _ = track
                conv_state[track_indices] = next_state.to(dtype=conv_state.dtype)
            return F.silu(conv_output)

        if _ple_fused.CONV_ENABLED and _ple_fused.conv_engages(
            x,
            batch,
            forward_batch.extend_seq_lens_cpu,
            weight=(weight := self.conv1d.weight.to(dtype=x.dtype)),
            conv_state=conv_state,
            channels=self.conv_channels,
            state_len=self.short_conv_state_len,
        ):
            # SGLANG_PLE_FUSED_EXTEND_CONV: stock's conv bytes from one launch over
            # the token rows, without the padded [B, C, S + W] input.
            state = conv_state.index_select(0, batch.state_indices).to(dtype=x.dtype)
            track = _ple_track_targets(forward_batch, batch)
            offsets = (batch.lengths,) if track is None else (batch.lengths, track[1])
            if tail is not None and _ple_fused.conv_tail_on():
                states = _ple_fused.fused_short_conv_extend_tail(
                    x, state, weight, batch, dilation=self.short_conv_dilation, state_offsets=offsets,
                    hidden=tail[0], gated=tail[1], valid=tail[2], out=tail[3],
                )
                del state
                conv_state[batch.state_indices] = states[0].to(dtype=conv_state.dtype)
                if track is not None:
                    conv_state[track[0]] = states[1].to(dtype=conv_state.dtype)
                return None
            conv_tokens, states = _ple_fused.fused_short_conv_extend(
                x,
                state,
                weight,
                batch,
                dilation=self.short_conv_dilation,
                state_offsets=offsets,
            )
            del state
            conv_state[batch.state_indices] = states[0].to(dtype=conv_state.dtype)
            if track is not None:
                conv_state[track[0]] = states[1].to(dtype=conv_state.dtype)
            return F.silu(conv_tokens)

        state = conv_state.index_select(0, batch.state_indices).to(dtype=x.dtype)
        padded_seq = x.new_zeros(
            (batch.lengths.shape[0], batch.row_width, self.conv_channels)
        )
        padded_seq[batch.req_indices, batch.token_offsets] = x
        conv_input = torch.cat([state, padded_seq.transpose(1, 2)], dim=-1)
        conv_chunk_size = envs.SGLANG_PLE_PREFILL_CONV_CHUNK_SIZE.get()
        conv_lengths = (
            forward_batch.extend_seq_lens_cpu if conv_chunk_size > 0 else None
        )
        chunked = (
            conv_chunk_size > 0
            and batch.row_width > conv_chunk_size
            and x.dtype == torch.bfloat16
            and batch.mode.is_extend_without_speculative()
            # BCG runs this body eagerly with the live layout at each break.
            # A fully captured graph must not bake in host request boundaries.
            and (not get_is_capture_mode() or is_in_breakable_cuda_graph())
            and conv_lengths is not None
            and len(conv_lengths) == batch.lengths.shape[0]
            and all(0 <= length <= batch.row_width for length in conv_lengths)
            and sum(conv_lengths) == x.shape[0]
        )
        if chunked:
            # conv_input owns the history and padding needed by state commits.
            del padded_seq
            conv_output = chunked_packed_short_conv(
                conv_input,
                self.conv1d.weight.to(dtype=x.dtype),
                conv_lengths,
                dilation=self.short_conv_dilation,
                chunk_size=conv_chunk_size,
            )
        else:
            conv_output = F.conv1d(
                conv_input,
                self.conv1d.weight.to(dtype=x.dtype),
                bias=None,
                dilation=self.short_conv_dilation,
                groups=self.conv_channels,
            ).transpose(1, 2)

        if batch.mode.is_target_verify():
            intermediate_cache = short_conv.view.layer_intermediate_cache(
                short_conv.view_layer_id
            )
            if intermediate_cache is not None:
                if self.short_conv_state_len:
                    intermediate_state = (
                        conv_input.unfold(2, self.short_conv_state_len, 1)[
                            :, :, 1 : batch.row_width + 1
                        ]
                        .permute(0, 2, 1, 3)
                        .contiguous()
                    )
                else:
                    intermediate_state = x.new_empty(
                        (
                            batch.lengths.shape[0],
                            batch.row_width,
                            self.conv_channels,
                            0,
                        )
                    )
                valid_steps = batch.valid_tokens.reshape(
                    batch.lengths.shape[0], batch.row_width, 1, 1
                )
                intermediate_state = torch.where(
                    valid_steps,
                    intermediate_state,
                    torch.zeros_like(intermediate_state),
                )
                intermediate_state = intermediate_state.to(
                    dtype=intermediate_cache.dtype
                )
                dst_indices_raw = select_verify_intermediate_state_indices(
                    None,
                    forward_batch.req_pool_indices,
                    batch.lengths.ne(0),
                    get_req_to_token_pool().size,
                )
                if dst_indices_raw is None:
                    intermediate_cache[
                        : batch.lengths.shape[0], : batch.row_width
                    ].copy_(intermediate_state)
                else:
                    intermediate_cache[
                        dst_indices_raw.to(dtype=torch.long), : batch.row_width
                    ] = intermediate_state
        else:
            state_cols = torch.arange(
                self.short_conv_state_len, device=x.device, dtype=torch.long
            )

            def _gather_at(offsets: torch.Tensor) -> torch.Tensor:
                return conv_input.gather(
                    2,
                    (offsets.unsqueeze(1) + state_cols.unsqueeze(0))
                    .unsqueeze(1)
                    .expand(-1, self.conv_channels, -1),
                )

            next_state = _gather_at(batch.lengths)
            conv_state[batch.state_indices] = next_state.to(dtype=conv_state.dtype)

            # Same boundary mamba uses, into the slot the radix tree reads.
            track = _ple_track_targets(forward_batch, batch)
            if track is not None:
                track_indices, track_offsets = track
                conv_state[track_indices] = _gather_at(track_offsets).to(
                    dtype=conv_state.dtype
                )

        if chunked:
            return F.silu(conv_output)
        return F.silu(conv_output[batch.req_indices, batch.token_offsets])

    def forward_idle(self, forward_batch: ForwardBatch) -> None:
        if self._prefetch_state is not None:
            self._consume_prefetched_embeddings(forward_batch)
        else:
            self.ple_embedding.forward_idle(forward_batch)

    def _allocate_prefetch_buffer(
        self, lookup_tokens: int, lookup_ids: torch.Tensor
    ) -> torch.Tensor:
        offloaded_embedding = self.ple_embedding.ngram_embedding
        return offloaded_embedding.allocate_output(
            (lookup_tokens, self.ple_embed_dim), lookup_ids.device
        )

    def _get_prefetch_buffer(
        self, lookup_tokens: int, lookup_ids: torch.Tensor
    ) -> torch.Tensor:
        # Breakable replays keep capture mode on but prefetch inside an eager
        # break with live token counts, so only real capture uses graph buffers.
        if get_is_capture_mode() and not is_in_breakable_cuda_graph():
            buffer = self._graph_prefetch_buffers.get(lookup_tokens)
            if buffer is None:
                buffer = self._allocate_prefetch_buffer(lookup_tokens, lookup_ids)
                self._graph_prefetch_buffers[lookup_tokens] = buffer
            return buffer

        buffer = self._eager_prefetch_buffer
        if buffer is None or buffer.shape[0] < lookup_tokens:
            buffer = self._allocate_prefetch_buffer(lookup_tokens, lookup_ids)
            self._eager_prefetch_buffer = buffer
        return buffer[:lookup_tokens]

    def start_prefetch(
        self,
        batch: Optional[_PLEBatch],
        forward_batch: ForwardBatch,
    ) -> None:
        """Gather PLE rows via UVA while the preceding decoder layer runs."""
        if self._prefetch_stream is None:
            return
        if self._prefetch_state is not None:
            raise RuntimeError("PLE prefetch state was not consumed before reuse")
        if (
            batch is not None
            and not self.ple_embedding.gather_dp_tokens
            and torch.cuda.is_current_stream_capturing()
            and not is_in_breakable_cuda_graph()
            and torch.cuda.current_stream() != self._prefetch_stream
            and _ple_early()
        ):
            stream = self._prefetch_stream
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.start_prefetch(batch, forward_batch)
                if self._prefetch_state is not None:
                    self._glue8_early_projections(forward_batch, batch)
            return
        if batch is None:
            if not self.ple_embedding.gather_dp_tokens:
                return
            physical_tokens = forward_batch.input_ids.numel()
            ngram_ids = forward_batch.input_ids.new_zeros(
                (physical_tokens, self.ple_embedding.ngram_heads)
            )
        else:
            physical_tokens = batch.physical_tokens
            ngram_ids = self.ple_embedding.compute_ngram_ids(batch)

        lookup_ids, semantic_tokens = self.ple_embedding._prepare_embedding_lookup(
            ngram_ids, forward_batch, physical_tokens
        )
        lookup_tokens = lookup_ids.shape[0]
        if lookup_tokens == 0:
            return
        prefetched = self._get_prefetch_buffer(lookup_tokens, lookup_ids)
        output_view = prefetched.view(lookup_tokens, self.ple_embedding.ngram_heads, -1)
        offloaded_embedding = self.ple_embedding.ngram_embedding

        stream = self._prefetch_stream
        if torch.cuda.current_stream() != stream:
            stream.wait_stream(torch.cuda.current_stream())
            lookup_ids.record_stream(stream)
        with torch.cuda.stream(stream):
            offloaded_embedding.gather(lookup_ids, out=output_view)
        self._prefetch_state = prefetched, semantic_tokens, physical_tokens

    def _glue8_early_projections(self, forward_batch: ForwardBatch, batch: _PLEBatch) -> None:
        """GLUE8 mode 2, on the prefetch stream: everything of forward() that reads only the embeddings."""
        hcpf = sys.modules.get("sglang.srt.layers.q38_hcpf")
        if hcpf is not None and getattr(hcpf, "_arm", None) is not None:
            return  # an armed attention fold would take this all-reduce; keep mode 1
        embeddings, semantic_tokens, physical_tokens = self._prefetch_state
        embeddings = self.ple_embedding.ngram_embedding.reduce(embeddings)
        embeddings = embeddings * self.ple_embedding.ngram_embedding.weight_scale
        embeddings = self.ple_embedding._finish_embedding_lookup(
            embeddings, semantic_tokens, forward_batch, physical_tokens
        )
        key, _ = self.key_proj(embeddings)
        value, _ = self.value_proj(embeddings)
        token_count = batch.processed_tokens
        key = key.reshape(key.shape[0], self.hc_count, self.hidden_size)
        key_normed = self._apply_ple_norm(self.norm_key, key)
        self._prefetch_state = ("glue8", key_normed, value, token_count)

    def _consume_prefetched_embeddings(
        self, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if self._prefetch_state is None:
            raise RuntimeError("PLE prefetch state is missing")
        embeddings, semantic_tokens, physical_tokens = self._prefetch_state
        torch.cuda.current_stream().wait_stream(self._prefetch_stream)
        embeddings = self.ple_embedding.ngram_embedding.reduce(embeddings)
        embeddings = embeddings * _ple_scale(self.ple_embedding.ngram_embedding)
        embeddings = self.ple_embedding._finish_embedding_lookup(
            embeddings,
            semantic_tokens,
            forward_batch,
            physical_tokens,
        )
        self._prefetch_state = None
        return embeddings

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
        k46_residual_out: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        full_hidden = hidden_states
        hidden_states = hidden_states[: batch.processed_tokens]
        token_count = hidden_states.shape[0]
        hidden_size = self.hidden_size
        hc_count = self.hc_count
        state = self._prefetch_state
        early = state is not None and isinstance(state[0], str)
        chain = None
        if early and state[1].shape[0] != token_count:
            raise RuntimeError(f"GLUE8 PLE early rows {state[1].shape[0]} != {token_count}")
        if (
            not early
            and self._prefetch_stream is not None
            and torch.cuda.is_current_stream_capturing()
            and _ple_early()
        ):
            # GLUE8: the batch layout may come from the prefetch stream.
            torch.cuda.current_stream().wait_stream(self._prefetch_stream)
        if early:
            # GLUE8 mode 2: key_normed / value were made on the prefetch stream; the query norm runs before the join.
            self._prefetch_state = None
            key_normed, value = state[1], state[2]
            if hidden_states.shape[-1] != hc_count * hidden_size:
                raise RuntimeError(
                    "PLE hidden size does not match its hyper-connection layout: "
                    f"expected {hc_count * hidden_size}, got {hidden_states.shape[-1]}"
                )
            query = hidden_states.reshape(token_count, hc_count, hidden_size)
            query_normed = self._apply_ple_norm(self.norm_query, query)
            main = torch.cuda.current_stream()
            main.wait_stream(self._prefetch_stream)
            key_normed.record_stream(main)
            value.record_stream(main)
        else:
            if self._prefetch_state is not None:
                embeddings = self._consume_prefetched_embeddings(forward_batch)
            else:
                embeddings = self.ple_embedding(batch, forward_batch)
            key, _ = self.key_proj(embeddings)
            value, _ = self.value_proj(embeddings)
            if hidden_states.shape[-1] != hc_count * hidden_size:
                raise RuntimeError(
                    "PLE hidden size does not match its hyper-connection layout: "
                    f"expected {hc_count * hidden_size}, got {hidden_states.shape[-1]}"
                )
            # SGLANG_Q38_PLE_GATE_CHAIN: the key / query norms, the gate and norm_conv in one kernel.
            chain = self._fused_gate_chain(key, hidden_states, value, batch)
            if chain is None:
                key = key.reshape(token_count, hc_count, hidden_size)
                query = hidden_states.reshape(token_count, hc_count, hidden_size)
                key_normed = self._apply_ple_norm(self.norm_key, key)
                query_normed = self._apply_ple_norm(self.norm_query, query)
        if chain is not None:
            gated_value, gated_value_normed = chain
        else:
            from sglang.kernels.ops.elementwise.qwen4_gate import (
                can_fuse_qwen4_gate_reduce,
                fused_qwen4_gate_reduce,
            )

            fused_gate_reduce = (
                self.ple_embedding.enable_ple_fusion
                and batch.mode.is_target_verify()
                and can_fuse_qwen4_gate_reduce(key_normed, query_normed, value)
            )
            fused_gate_post = False
            if fused_gate_reduce:
                gated_value = fused_qwen4_gate_reduce(key_normed, query_normed, value)
            else:
                gate = (key_normed * query_normed).sum(dim=-1, keepdim=True)
                if _PLE_PREFILL_FUSED_GATE and not batch.use_decode_fast_path:
                    from sglang.kernels.ops.elementwise.qwen4_gate import (
                        can_fuse_qwen4_gate_post,
                        fused_qwen4_gate_post,
                        qwen4_gate_post_ready,
                    )

                    # The reduction above stays torch's; the rest of the chain is one
                    # kernel, bitwise to it (self-tested over every BF16 gate input).
                    fused_gate_post = can_fuse_qwen4_gate_post(
                        gate, value
                    ) and qwen4_gate_post_ready(gate.device)
            if fused_gate_post:
                gated_value = fused_qwen4_gate_post(gate, value)
            elif not fused_gate_reduce:
                gate = gate / math.sqrt(hidden_size)
                fused_gate_value = False
                if batch.use_decode_fast_path:
                    from sglang.kernels.ops.elementwise.qwen4_gate import (
                        can_fuse_qwen4_gate_value,
                        fused_qwen4_gate_value,
                    )

                    fused_gate_value = can_fuse_qwen4_gate_value(gate, value)
                if fused_gate_value:
                    gated_value = fused_qwen4_gate_value(gate, value)
                else:
                    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                    gate = torch.sigmoid(gate)
                    gated_value = gate * value.unsqueeze(-2)
            gated_value_normed = self._apply_ple_norm(self.norm_conv, gated_value)
            gated_value = gated_value.flatten(-2)
            gated_value_normed = gated_value_normed.flatten(-2)
        if self.ple_embedding.enable_ple_fusion and batch.mode.is_target_verify():
            from sglang.kernels.ops.mamba.qwen4_short_conv import (
                can_fuse_qwen4_verify_conv,
                fused_qwen4_verify_conv,
            )

            short_conv = get_token_to_kv_pool().layer_router.read(
                self.layer_id, SHORT_CONV_PART
            )
            conv_args = (
                gated_value_normed,
                gated_value,
                self.conv1d.weight,
                short_conv.view.layer_cache(short_conv.view_layer_id),
                batch.state_indices,
                batch.valid_tokens,
                batch.row_width,
                self.short_conv_dilation,
                short_conv.view.layer_intermediate_cache(short_conv.view_layer_id),
            )
            if can_fuse_qwen4_verify_conv(*conv_args):
                output = fused_qwen4_verify_conv(*conv_args)
                return _pad_token_rows(output, batch.physical_tokens)
        valid = None if batch.use_decode_fast_path else batch.valid_tokens
        conv_output = self._short_conv(
            gated_value_normed,
            forward_batch,
            batch,
            tail=(full_hidden, gated_value, valid, k46_residual_out)
            if k46_residual_out is not None and _k46_contract(full_hidden, gated_value, valid, k46_residual_out, batch)
            else None,
        )
        if conv_output is None:
            return None
        if k46_residual_out is not None and _k46_ple_tail(
            full_hidden,
            gated_value,
            conv_output,
            None if batch.use_decode_fast_path else batch.valid_tokens,
            k46_residual_out,
            batch,
        ):
            return None
        output = gated_value + conv_output
        if not batch.use_decode_fast_path:
            output = torch.where(
                batch.valid_tokens.unsqueeze(-1),
                output,
                torch.zeros_like(output),
            )
        return _pad_token_rows(output, batch.physical_tokens)


class _MixStreams:
    """The layer stack's terminal read: the gated mix down to one stream. The
    stack ends on the mix, with no final norm after it."""

    def __init__(self, hyper_connection_mixer, normalized_input=None):
        self.hyper_connection_mixer = hyper_connection_mixer
        self.normalized_input = normalized_input

    def __call__(self, hidden_states):
        hcpf = _hcpf()
        if hcpf is not None and self.normalized_input is not None:
            folded = hcpf.mix(self.normalized_input, self.hyper_connection_mixer, None)
            if folded is not None:  # DRAFTS1: the last write-back was folded; the terminal read is down' / up'
                return folded[0]
        return self.hyper_connection_mixer.mix(
            hidden_states, normalized_input=self.normalized_input
        )[0]


_L1B_HC = os.environ.get("SGLANG_Q38_HC_INJECT_NORM", "0") == "1"
_SHARED_EXPERT_FOLD = os.environ.get("SGLANG_Q38_SHARED_EXPERT_FOLD", "0") == "1"
if os.environ.get("SGLANG_Q38_DP_LAMPORT", "0") == "1":  # L42 arm B: Lamport DP gather / RS
    from sglang.srt.layers.q38_dp import lamport as _dp_lamport

    _dp_lamport.install()
_RS_INJECT = os.environ.get("SGLANG_Q38_DP_RS_INJECT", "0") == "1"  # arm C (needs LAMPORT + SHARED_FOLD)
_HC_FOLD = None
if os.environ.get("SGLANG_Q38_HC_OUT_PROJ_FOLD", "0") == "1":  # L49: GDN out_proj + MoE-side HC site in 3 launches (TRT DP_OUT_PROJ_INJECT)
    from sglang.srt.layers.q38_dp import hc_fold as _HC_FOLD


@functools.lru_cache(maxsize=1)
def _hcpf():
    """Rubin TEP4 decode: the HC write-back folded into the all-reduce epilogues (layers/q38_hcpf.py), else None."""
    if not is_sm107_tep():
        return None
    from sglang.srt.layers import q38_hcpf

    return q38_hcpf


def _hcpf_join(hc, part, rows):
    """DRAFTS1: a served read's side-stream gate partials go to a folded write-back (the served combine joins them)."""
    if (part is not None and part.dim() == 3 and hc._gate_stream is not None and not hc._macro_rows(rows)
            and (rows <= hc._gate_max_rows or hc._fused_combine_rows(rows))):
        current = torch.cuda.current_stream()
        current.wait_stream(hc._gate_stream)
        part.record_stream(current)


# L42 (SGLANG_Q38_HC_QSA_FOLD=1): the L49 fold also at the attention o_proj (no-gate GEMM + HC inject; target layers only).
_L42_QSA_FOLD = _HC_FOLD is not None and os.environ.get("SGLANG_Q38_HC_QSA_FOLD", "0") == "1"
_l42_qsa_seen = set()
_L42_RSD = _RS_INJECT and os.environ.get("SGLANG_Q38_DP_RS_FINALIZE", "0") == "1"  # arm D: MoE finalize folded into the fused RS


def _tep_decode_moe_max_rows() -> int:
    """TEP decode MoE (fused finalize + shared gate + TP4 push all-reduce) row cap; the kernel takes up to 512."""
    return 48 if is_sm107_tep() else 16

_L47_PACK = _L42_RSD and os.environ.get("SGLANG_Q38_DP_PACKED_GATHER", "0") == "1"  # L47: TRT packed gather (+ OWNK) on D2
if _L47_PACK:
    from sglang.srt.layers.q38_dp import packed_moe as _packed_moe

    _packed_moe.install()
_HC_PDL_CHAIN = os.environ.get("SGLANG_Q38_HC_PDL_CHAIN", "0") == "1"
_MID_ROWS_GEMM = os.environ.get("SGLANG_Q38_MID_ROWS_GEMM", "0") == "1"  # L48: mid_rows in_proj / out_proj + early release of the up kernel
if _MID_ROWS_GEMM:
    from sglang.kernels.ops.gemm.mid_rows import INPROJ_MAX_ROWS as _L48_INPROJ_MAX_ROWS


@dataclass
class _HCNorms:
    """Prepared norms for one layer invocation; never carried across PLE or PP.

    Each prepared norm may come with its read's gate partials (the decode HC
    boundary macro-fusion); those are None wherever the norm is.
    """

    attn_input: Optional[torch.Tensor]
    next_norm: Optional[GroupedGemmaRMSNorm]
    attn_partials: Optional[torch.Tensor] = None
    # The next read's gate weight: prepares its partials with next_norm.
    next_inject_weight: Optional[torch.Tensor] = None
    ffn_input: Optional[torch.Tensor] = None
    ffn_partials: Optional[torch.Tensor] = None
    output: Optional[torch.Tensor] = None
    output_partials: Optional[torch.Tensor] = None
    # The next read's module: with the one-launch HC boundary its mix runs inside this layer's FFN write-back.
    next_mix: Optional[GatedResidual] = None
    # L3 first2: this forward may run TRT's two-launch HC site at the write-backs (hc_first2_mode).
    first2: bool = False


def _has_ple(layer_id, config) -> bool:
    return (layer_id + 1) in config.ple_layer_ids


def _shards_rows_over_cp(forward_batch: ForwardBatch) -> bool:
    """A CP extend under CP-TP group sharing: every layer runs on this rank's
    zigzag token rows, and the GDN and the PLE gather the sequence in global
    token order where they need it. The batch metadata stays global."""
    return (
        get_parallel().enable_cp_tp_group_sharing
        and forward_batch.attn_cp_metadata is not None
        and is_cp_active(forward_batch)
    )


def _linear_attn_options():
    """Linear attention scans the sequence in token order, and its output owes
    the sum over the group its heads are partitioned over."""
    return dict(
        tp_group=(
            SumGroup.TP if linear_attn_parallel_group() == "tp" else SumGroup.ATTN_TP
        ),
        in_token_order=True,
    )


def _qwen4_exp_stage_facts(config, layer_id, *, residual=None, linear_attention=False):
    """The attention and FFN stages a gated hyper-connection layer of either
    kind declares: the model's shared declaration function (see make_layers),
    which the layer declares itself with. ``residual`` is the layer's own
    reads and updates of the streams; without it, the stages declare what
    those do. A PLE layer's attention read needs every row, for the PLE
    embedding is computed for all of them. ``linear_attention`` for a GDN
    layer."""
    if residual is None:
        residual = GatedResidualState.facts(
            attn_reads_every_row=_has_ple(layer_id, config)
        )
    sparse = _qwen3_5_is_moe(config)
    return (
        declare_attn(
            read=residual.attn_readout,
            update=residual.attn_update,
            **(_linear_attn_options() if linear_attention else {}),
        ),
        declare_ffn(
            sparse=sparse,
            next_layer_sparse=sparse,
            read=residual.ffn_readout,
            update=residual.ffn_update,
        ),
    )


def _build_qwen4_exp_stages(config, layer_id, residual, *, linear_attention=False):
    """The attention and FFN stage boundaries of one gated hyper-connection
    layer, declared by _qwen4_exp_stage_facts with the layer's own reads and
    updates (``residual``).

    Each read normalizes the streams itself, so neither stage binds a norm, and
    the writes are gated injections, so neither stage offers a fused
    add-and-norm candidate.
    """
    attn, ffn = _qwen4_exp_stage_facts(
        config, layer_id, residual=residual, linear_attention=linear_attention
    )
    return append_stages((attn, None), (ffn, None))


class Qwen4ExpLayerExtensionMixin:
    stage_facts = staticmethod(_qwen4_exp_stage_facts)

    def _init_qwen4_exp_layer_extensions(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        linear_attention: bool = False,
    ) -> None:
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.ple = None
        self._ple_forward_batch = None
        self._ple_batch = None
        self._hc_norms = None

        # The gated reads normalize the streams themselves, so these layers
        # have neither of the norms their base class builds.
        for attr_name in ("input_layernorm", "post_attention_layernorm"):
            if hasattr(self, attr_name):
                delattr(self, attr_name)

        if _has_ple(layer_id, config):
            ple_layer_ids_sorted = sorted(set(config.ple_layer_ids))
            ple_layer_index = {
                abs_id: index for index, abs_id in enumerate(ple_layer_ids_sorted)
            }[layer_id + 1]
            # Strip the block-type segment like the dense mlp (PLE is attn's sibling);
            # else the quant prefix misses the ckpt skip-list -> NaN.
            ple_prefix = prefix.replace(".linear_attn", "").replace(".self_attn", "")
            self.ple = Qwen4ExpPLELayer(
                config,
                quant_config=quant_config,
                prefix=f"{ple_prefix}.ple" if ple_prefix else "ple",
                layer_id=layer_id,
                ple_layer_index=ple_layer_index,
            )

        hc_config = HyperConnectionConfig(
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.attn_hyper_connection = GatedResidual(
            hc_config,
            use_mix=True,
            use_combine=True,
        )
        self.mlp_hyper_connection = GatedResidual(
            hc_config,
            use_mix=True,
            use_combine=True,
        )
        self._hc_state = GatedResidualState(
            expand=self._widen_streams,
            attn_mix=self._attn_mix,
            ffn_mix=self._ffn_mix,
            attn_combine=self._attn_combine,
            ffn_combine=self._ffn_combine,
            # The PLE embedding is computed for every row.
            attn_reads_every_row=_has_ple(layer_id, config),
            **self._combines_owing_sum(),
        )
        self.attn_boundary, self.ffn_boundary = _build_qwen4_exp_stages(
            config,
            layer_id,
            self._hc_state.residual_ops(),
            linear_attention=linear_attention,
        )

        import os
        self._shared_out_on = (
            os.environ.get("Q38_SHARED_OUT", "0") == "1"
            and isinstance(self.mlp, Qwen2MoeSparseMoeBlock)
            and get_parallel().tp_size == 1
            and get_parallel().moe_ep_size == 1
            and self.hc_count == 4 and self.hidden_size == 2560
        )
        if self._shared_out_on:
            self.mlp._q38_push_shared = True
            self.mlp._q38_shared_pending = None

        from sglang.srt.layers.moe.qwen4_decode import prepare_qwen4_decode_comm

        self._decode_moe_comm = (
            prepare_qwen4_decode_comm(self.mlp)
            if isinstance(self.mlp, Qwen2MoeSparseMoeBlock)
            else None
        )

    @contextmanager
    def hc_norms(
        self, normalized_input, next_norm, partials=None, next_inject_weight=None, next_mix=None, rows=None,
        first2=False,
    ):
        norms = _HCNorms(
            attn_input=normalized_input,
            next_norm=next_norm,
            attn_partials=partials if normalized_input is not None else None,
            next_inject_weight=next_inject_weight if next_norm is not None else None,
            next_mix=next_mix if next_norm is not None else None,
            first2=first2,
        )
        # A prepared norm can only follow its residual without row movement.
        # SGLANG_Q38_HC_INJECT_NORM: under attention-DP with attn_tp 1 the a2a hands each rank back its own rows,
        # so the residual rows do not move between a write-back and the next read.
        l1b_ok = (
            _L1B_HC
            and rows is not None
            and rows >= int(os.environ.get("SGLANG_Q38_HC_INJECT_NORM_MIN_ROWS", "129"))
            and get_parallel().attn_tp_size == 1
            and get_parallel().attn_cp_size == 1
            and get_parallel().attn_dp_size > 1
            and not get_attn_tp_context().input_scattered
            and (not get_moe_a2a_backend().is_none()
                 # L42 A/B: a2a none (DP gather + RS) also returns this rank's rows in order.
                 or os.environ.get("SGLANG_Q38_HC_INJECT_NORM_ANY_A2A", "0") == "1")
        )
        self._hc_norms = (
            norms
            if l1b_ok
            or get_parallel().attn_dp_size == 1
            and get_parallel().attn_cp_size == 1
            and (get_parallel().moe_ep_size == 1 or is_sm103_tep())
            and not get_attn_tp_context().input_scattered
            and get_moe_a2a_backend().is_none()
            else None
        )
        try:
            yield norms
        finally:
            self._hc_norms = None

    def _widen_streams(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Open the layer stack's input into one stream per hyper connection.
        An MTP draft is handed streams that are already widened."""
        hc_dim = self.hc_count * self.hidden_size
        if hidden_states.shape[-1] == hc_dim:
            return hidden_states
        assert hidden_states.shape[-1] == self.hidden_size
        return torch.cat([hidden_states for _ in range(self.hc_count)], dim=-1)

    def _attn_mix(self, residual: torch.Tensor):
        """The attention stage's read. A PLE layer's embedding is this layer's
        own contribution to the streams and joins them before the read."""
        if self.ple is not None:
            residual = self._add_ple_embedding(residual)
        prepared = self._hc_norms is not None and self.ple is None
        nextn = getattr(self, "_q38_mtp_is_nextn", False)
        # DRAFTS1: not in a pruned draft extend (K14 cuts rows between this read and its write-back), unless DRAFTX1
        # moves the cut before o_proj and re-arms the fold there (1) or turns the prune off (2)
        dx1 = getattr(self, "_q38_dx1", 0)
        hcpf = _hcpf() if prepared and (not nextn or dx1 or not getattr(self, "_q38_dext", False)) else None
        folded = (hcpf.mix(self._hc_norms.attn_input, self.attn_hyper_connection, self.mlp_hyper_connection)
                  if hcpf is not None else None)
        if folded is not None:  # LLHC2: the previous write-back was folded; this read is down' / up'
            out = folded[0], (residual, self._hc_norms.attn_input, folded[1])
        else:
            entry = (hcpf.entry(residual, self.attn_hyper_connection, self.mlp_hyper_connection)
                     if hcpf is not None and nextn and self._hc_norms.attn_input is None else None)
            if entry is not None:  # DRAFTS1 site A: yw_ss + down' / up', no grouped norm or side-stream gate
                out = entry[0], (residual, entry[1], entry[2])
            else:
                out = self._attn_mix_served(residual, prepared)
                # DRAFTX1 1: the cut gathers these partials on the current stream, so a side-stream gate is joined
                if (hcpf is not None or dx1 == 1) and nextn:
                    _hcpf_join(self.attn_hyper_connection, out[1][2], residual.shape[0])
        if hcpf is not None:
            hcpf.arm("attn", out[1][0], out[1][2], self.mlp_hyper_connection)
        return out

    def _attn_mix_served(self, residual, prepared):
        out = self.attn_hyper_connection.mix(
            residual,
            normalized_input=self._hc_norms.attn_input if prepared else None,
            partials=self._hc_norms.attn_partials if prepared else None,
            # L48: the mixer's in_proj is a mid_rows GEMM at 17..256 rows; let it stream its weight early.
            release=(_MID_ROWS_GEMM and 17 <= residual.shape[0] <= _L48_INPROJ_MAX_ROWS)
            or _hc_tep_pdl(residual.shape[0]),  # TEP: the in-proj / QKV GEMMs wait before reading the mix
            # L3 draftfix b: the same condition as _attn_combine's first2 (this read's write-back asks for First2)
            first2_lead=self._hc_norms is not None and self._hc_norms.first2 and self._hc_norms.next_norm is not None,
            # PKERN5: an unprepared read whose write-back is _attn_combine's combine_and_normalize (hc_norms set).
            **({"rstd_read": True} if self._hc_norms is not None else {}),
        )
        # L49: the FFN write-back must take the L1B route (next_norm carried), as the fold's read state is (hc', None, gate).
        qsa_fold = _L42_QSA_FOLD and "o_proj" in self._modules and not getattr(self, "_q38_mtp_is_nextn", False)
        if _HC_FOLD is not None and self._hc_norms is not None and self._hc_norms.next_norm is not None and ("linear_attn" in self._modules or qsa_fold):
            hc, _, gate = out[1]
            norm_w = self.mlp_hyper_connection.hc_norm.weight
            if (_HC_FOLD.LO <= hc.shape[0] <= _HC_FOLD.HI and hc.shape[0] % 4 == 0 and hc.is_contiguous() and gate is not None
                    and gate.dim() == 2 and gate.dtype == torch.bfloat16 and gate.is_contiguous() and norm_w.dtype == torch.bfloat16):
                _HC_FOLD.arm(self.o_proj.weight if qsa_fold else self.linear_attn.out_proj.weight, hc, gate, norm_w)
        return out

    def _attn_combine(self, hidden_states, residuals):
        if self._hc_norms is None:
            return self.attn_hyper_connection.combine(hidden_states, residuals)
        if _hcpf() is not None:
            fold = _hcpf().combine(hidden_states)
            if fold is not None:  # LLHC2: the TP sum already wrote combined and y_w
                self._hc_norms.ffn_partials = None
                hidden_states, self._hc_norms.ffn_input = fold
                return hidden_states
        if _HC_FOLD is not None:
            fold = _HC_FOLD.combine(hidden_states)
            if fold is not None:
                if _L42_QSA_FOLD and "o_proj" in self._modules and hidden_states.shape[0] not in _l42_qsa_seen:
                    _l42_qsa_seen.add(hidden_states.shape[0])
                    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
                    print(f"L42_QSA_FOLD_ENGAGED rank={rank} rows={hidden_states.shape[0]} layer={self.layer_id}", flush=True)
                if _RS_INJECT:
                    _dp_lamport.flush()
                self._hc_norms.ffn_partials = None
                hidden_states, self._hc_norms.ffn_input = fold
                return hidden_states
        mlp_hc = self.mlp_hyper_connection
        (
            hidden_states,
            self._hc_norms.ffn_input,
            self._hc_norms.ffn_partials,
        ) = self.attn_hyper_connection.combine_and_normalize(
            hidden_states,
            residuals,
            mlp_hc.hc_norm,
            mlp_hc.block_inject_weight.weight,
            next_mix=mlp_hc,
            # L3 first2 hands mlp_hc a zero-size normalized stand-in: only when the FFN write-back carries a next norm
            # (L1B route); before a PLE layer it recomputes the gate from the normalized streams.
            **({"first2": True} if self._hc_norms.first2 and self._hc_norms.next_norm is not None else {}),
        )
        return hidden_states

    def _combines_owing_sum(self) -> dict:
        """SGLANG_HC_AR_COMBINE_NORM: write-backs that complete their input's
        TP all-reduce themselves; none otherwise, which keeps the stages stock."""
        parallel = get_parallel()
        if not (_HC_AR_COMBINE_NORM and parallel.tp_size > 1):
            return {}
        from sglang.kernels.ops.communication import hc_all_reduce_combine_norm

        # The JIT build runs here, before any rank can reach a fused call.
        hc_all_reduce_combine_norm.warmup_on_all_ranks(
            group=parallel.tp_group,
            world_sizes=(parallel.tp_size, parallel.attn_tp_size, parallel.moe_tp_size),
        )
        return dict(
            attn_combine_owing_sum=self._attn_combine_owing_sum,
            ffn_combine_owing_sum=self._ffn_combine_owing_sum,
        )

    def _attn_combine_owing_sum(self, hidden_states, residuals, coordinator):
        """_attn_combine of an output that still owes its sum; None, with
        nothing launched, where the fused kernel does not apply."""
        if self._hc_norms is None:
            return None
        result = self.attn_hyper_connection.all_reduce_combine_and_normalize(
            hidden_states,
            residuals,
            self.mlp_hyper_connection.hc_norm,
            coordinator,
            site=f"attn{self.layer_id}",
        )
        if result is None:
            return None
        hidden_states, self._hc_norms.ffn_input, self._hc_norms.ffn_partials = result
        return hidden_states

    def _ffn_combine_owing_sum(self, hidden_states, residuals, coordinator):
        """_ffn_combine of an output that still owes its sum; None, with
        nothing launched, where the fused kernel does not apply."""
        if self._hc_norms is None or (
            self._shared_out_on and self.mlp._q38_shared_pending is not None
        ):
            return None
        result = self.mlp_hyper_connection.all_reduce_combine_and_normalize(
            hidden_states,
            residuals,
            self._hc_norms.next_norm,
            coordinator,
            site=f"ffn{self.layer_id}",
        )
        if result is None:
            return None
        hidden_states, self._hc_norms.output, self._hc_norms.output_partials = result
        return hidden_states

    def _ffn_mix(self, residual):
        prepared = self._hc_norms is not None
        nextn = getattr(self, "_q38_mtp_is_nextn", False)
        hcpf = _hcpf() if prepared else None
        if hcpf is None:
            return self._ffn_mix_served(residual, prepared)
        nxt = self._hc_norms.next_mix if self._decode_moe_comm is not None else None
        if nxt is not None and self._hc_norms.next_inject_weight is None and (
                "block_inject_weight" in nxt._modules):  # a terminal mix (no block_inject_weight) still folds
            nxt = None
        folded = hcpf.mix(self._hc_norms.ffn_input, self.mlp_hyper_connection, nxt)
        if folded is not None:  # LLHC2: the attention write-back was folded; this read is down' / up'
            out = folded[0], (residual, self._hc_norms.ffn_input, folded[1])
        else:
            out = self._ffn_mix_served(residual, prepared)
            if nxt is not None and nextn:
                _hcpf_join(self.mlp_hyper_connection, out[1][2], residual.shape[0])
        if nxt is not None:
            hcpf.arm("ffn", out[1][0], out[1][2], nxt)
        return out

    def _ffn_mix_served(self, residual, prepared):
        if _HC_FOLD is not None and prepared:
            folded = _HC_FOLD.mix(self._hc_norms.ffn_input, self.mlp_hyper_connection)
            if folded is not None:
                return folded[0], (residual, None, folded[1])
        return self.mlp_hyper_connection.mix(
            residual,
            normalized_input=self._hc_norms.ffn_input if prepared else None,
            partials=self._hc_norms.ffn_partials if prepared else None,
            # L65: the next launch is the Lamport gather (PDL, waits first) up to its 512 rows.
            # TEP: the decode MoE front and shared-expert gate wait before reading the mix.
            **({"release": True} if (_HC_PDL_CHAIN and 1 <= residual.shape[0] <= 512)
               or _hc_tep_pdl(residual.shape[0]) else {}),
        )

    def _ffn_combine(self, hidden_states, residuals):
        if _hcpf() is not None and self._hc_norms is not None:
            fold = _hcpf().combine(hidden_states)
            if fold is not None:  # LLHC2: the decode MoE all-reduce already wrote combined and y_w
                hidden_states, self._hc_norms.output = fold
                self._hc_norms.output_partials = None
                return hidden_states
        if _RS_INJECT and _dp_lamport.pending_for(hidden_states):
            # Arm C keeps the RS deferred only into the L42 shared-fold + L1B inject_norm route.
            # Arm C keeps the RS deferred only into the L1B inject_norm route (combine_and_normalize with
            # bf16 gate logits); with a pending shared combine, only into the L42 shared fold.
            pend = self.mlp._q38_shared_pending if self._shared_out_on else None
            part = residuals[2]
            l1b = self._hc_norms is not None and part is not None and part.dim() == 2 and part.dtype == torch.bfloat16
            fold = (_SHARED_EXPERT_FOLD and pend[0].is_contiguous() and pend[1].is_contiguous()
                    and pend[0].shape == pend[1].shape == hidden_states.shape) if pend is not None else True
            if not (l1b and fold):
                _dp_lamport.flush()
        if self._shared_out_on and self.mlp._q38_shared_pending is not None:
            hidden, shared = self.mlp._q38_shared_pending
            self.mlp._q38_shared_pending = None
            res, _, partials = residuals
            if partials is not None and not (partials.dim() == 2 and partials.dtype == torch.bfloat16):
                # _ffn_mix returns the native tuple unchanged: a non-None
                # partial tensor is the native side-stream producer's result.
                current = torch.cuda.current_stream()
                if not self.mlp_hyper_connection._macro_rows(hidden_states.shape[0]):
                    current.wait_stream(self.mlp_hyper_connection._gate_stream)
                    partials.record_stream(current)
                next_norm = self._hc_norms.next_norm if self._hc_norms is not None else None
                if (next_norm is not None
                    and next_norm.group_size == self.hidden_size
                    and next_norm.weight.dtype == torch.bfloat16
                    and hidden_states.dtype == torch.bfloat16):
                    from sglang.kernels.ops.elementwise.hc_combine_decode import hc_shared_combine_apply_norm
                    combined, self._hc_norms.output = hc_shared_combine_apply_norm(
                        hidden, shared, hidden_states, res, partials,
                        self.mlp.shared_expert_gate.weight.squeeze(), next_norm.weight,
                        next_norm.variance_epsilon,
                        parts=4,
                    )
                    return combined
                # PLE/absent context forbids carrying the next HC norm.
                from sglang.kernels.ops.elementwise.q38_shared_hc import shared_hc
                if self._hc_norms is not None:
                    self._hc_norms.output = None
                return shared_hc(hidden, self.mlp.shared_expert_gate.weight.squeeze(),
                                 shared, hidden_states, res, partials, self.layer_id)
            # No native side partials: retain the native gate/add and HC path.
            if (_SHARED_EXPERT_FOLD
                and self._hc_norms is not None
                and partials is not None and partials.dim() == 2 and partials.dtype == torch.bfloat16
                and hidden.is_contiguous() and shared.is_contiguous()
                and hidden.shape == shared.shape == hidden_states.shape):
                # L42: the L1B inject_norm forms routed + sigmoid(hidden . w) * shared itself.
                self.mlp_hyper_connection._folded_shared = (
                    hidden, self.mlp.shared_expert_gate.weight.squeeze(), shared)
            else:
                from sglang.kernels.ops.elementwise.elementwise import fused_gate_sigmoid_mul_add
                fused_gate_sigmoid_mul_add(hidden, self.mlp.shared_expert_gate.weight.squeeze(),
                                           shared, hidden_states)
        if self._hc_norms is None:
            return self.mlp_hyper_connection.combine(hidden_states, residuals)
        (
            hidden_states,
            self._hc_norms.output,
            self._hc_norms.output_partials,
        ) = self.mlp_hyper_connection.combine_and_normalize(
            hidden_states, residuals, self._hc_norms.next_norm,
            self._hc_norms.next_inject_weight,
            next_mix=self._hc_norms.next_mix,
            # The read First2 feeds here (next layer's attention) writes back with its FFN norm: L1B or First2.
            **({"first2": True} if self._hc_norms.first2 else {}),
        )
        return hidden_states

    def _add_ple_embedding(self, residual: torch.Tensor) -> torch.Tensor:
        forward_batch, ple_batch = self._ple_forward_batch, self._ple_batch
        if is_in_breakable_cuda_graph() and forward_batch.forward_mode.is_extend():
            output = torch.empty_like(residual)
            _breakable_ple_forward(
                ple=self.ple, hidden_states=residual, batch=ple_batch, output=output
            )
            return output
        if ple_batch is None:
            if not _get_ple_forward_mode(forward_batch).is_idle():
                raise RuntimeError("non-idle Qwen4 PLE forward is missing its batch")
            self.ple.forward_idle(forward_batch)
            return residual
        if _shards_rows_over_cp(forward_batch):
            # The n-gram window and the short conv read the sequence in global
            # token order: run on the gathered rows, keep this rank's rows.
            full_rows = cp_gather_after_forward(residual, forward_batch)
            embedding = self.ple(full_rows, forward_batch, ple_batch)
            return residual + cp_shard_hidden_states(embedding, forward_batch)
        return residual + self.ple(residual, forward_batch, ple_batch)

    def _prepare_attn_stage(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        ple_batch: Optional[Union[_PLEBatch, _BreakablePLEBatch]],
    ) -> torch.Tensor:
        # The read runs inside prepare and reaches the PLE batch through the
        # layer for the duration of that call.
        if self.ple is None:
            return self.attn_boundary.prepare(hidden_states, forward_batch)
        self._ple_forward_batch, self._ple_batch = forward_batch, ple_batch
        try:
            return self.attn_boundary.prepare(hidden_states, forward_batch)
        finally:
            self._ple_forward_batch = self._ple_batch = None

    def _run_ffn_stage(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if (_L47_PACK and self._hc_norms is not None and isinstance(self.mlp, Qwen2MoeSparseMoeBlock)
                and (forward_batch.forward_mode.is_decode() or forward_batch.forward_mode.is_target_verify())):
            _packed_moe.arm(self.mlp)  # the prepare's DP gather becomes the packed gather
        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)
        l47 = _packed_moe.take() if _L47_PACK else None
        if (
            self._decode_moe_comm is not None
            and (
                hidden_states.shape[0] == 1
                or (is_sm103_tep() and 1 <= hidden_states.shape[0] <= _tep_decode_moe_max_rows())
            )
            and hidden_states.dtype == torch.bfloat16
            and not get_attn_tp_context().input_scattered
            and not torch.compiler.is_compiling()
        ):
            from sglang.srt.layers.moe.qwen4_decode import qwen4_decode_moe

            hidden_states = qwen4_decode_moe(
                hidden_states, self.mlp, self._decode_moe_comm
            )
            return self.ffn_boundary.complete_now(
                hidden_states, forward_batch, already_reduced=True
            )
        with self.ffn_boundary.exit(forward_batch) as ffn_exit:
            if isinstance(self.mlp, Qwen2MoeSparseMoeBlock):
                # Arm D: take the runner's unfinalized output; the fused RS forms the finalize (+ gated
                # shared partial) itself, else sgl materializes it before any reader of the placeholder.
                stage = (
                    _L42_RSD
                    and self._hc_norms is not None
                    and not ffn_exit.defer_moe_finalize
                    and _dp_lamport.fin_rows_ok(hidden_states.shape[0], forward_batch)
                    and self.mlp.supports_deferred_finalize
                )
                if l47 is not None:
                    hidden_states = _packed_moe.moe(self.mlp, hidden_states, l47)
                    stage = True
                else:
                    hidden_states = self.mlp(
                        hidden_states,
                        forward_batch,
                        defer_finalize=ffn_exit.defer_moe_finalize or stage,
                    )
                if stage:
                    hidden_states = _dp_lamport.stage_fin(hidden_states)
            else:
                hidden_states = self.mlp(hidden_states)
        if _RS_INJECT and self._hc_norms is not None:
            _dp_lamport.arm_defer()  # arm C: this layer's RS may run fused into the next site's inject + norm
            try:
                return ffn_exit.finish(hidden_states)
            finally:
                _dp_lamport.disarm()
                if _L42_RSD:
                    _dp_lamport.finish_stage()  # a placeholder no RS took is materialized here
        return ffn_exit.finish(hidden_states)


class Qwen4ExpLinearDecoderLayer(
    Qwen4ExpLayerExtensionMixin, Qwen3_5LinearDecoderLayer
):
    stage_facts = staticmethod(partial(_qwen4_exp_stage_facts, linear_attention=True))

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
    ) -> None:
        super().__init__(
            config,
            layer_id,
            quant_config,
            prefix,
            alt_stream,
            is_nextn,
            build_stages=False,
        )
        self._init_qwen4_exp_layer_extensions(
            config, layer_id, quant_config, prefix, linear_attention=True
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        **kwargs,
    ):
        forward_batch = kwargs.get("forward_batch", None)

        hidden_states = self._prepare_attn_stage(
            hidden_states, forward_batch, kwargs.get("ple_batch")
        )

        if not forward_batch.forward_mode.is_idle():
            hidden_states = self.linear_attn(hidden_states, forward_batch)

        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        return self._run_ffn_stage(hidden_states, forward_batch)


class Qwen4ExpAttentionDecoderLayer(
    Qwen4ExpLayerExtensionMixin, Qwen3_5AttentionDecoderLayer
):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
    ) -> None:
        config.attn_output_gate = True
        super().__init__(
            config,
            layer_id,
            quant_config,
            prefix,
            alt_stream,
            is_nextn,
            build_stages=False,
        )
        from sglang.srt.layers.attention.qsa.config import is_qwen_qsa
        from sglang.srt.layers.attention.qsa.glue import build_qsa_indexer

        self.is_qsa = is_qwen_qsa(config)
        self._q38_mtp_is_nextn = is_nextn
        # The prefill graphs' top-k bridges, newest first. Buckets share the newest.
        self._qsa_prefill_topk_bridges: list = []
        if self.is_qsa:
            self.indexer = build_qsa_indexer(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=f"{prefix}.indexer" if prefix else "indexer",
                rotary_emb=self.rotary_emb,
            )
        self._init_qwen4_exp_layer_extensions(config, layer_id, quant_config, prefix)

    def _compute_qsa_topk_indices(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        projected_qk: Optional[torch.Tensor] = None,
        trt_index_q: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if is_in_breakable_cuda_graph() and forward_batch.forward_mode.is_extend():
            rows = hidden_states.shape[0]
            bridges = self._qsa_prefill_topk_bridges
            output = (
                bridges[0][:rows] if bridges and bridges[0].shape[0] >= rows else None
            )
            # A capture records the bridge it is given; the warmup before it
            # allocates one.
            assert output is not None or _current_capture_var.get() is None, (
                "qsa top-k bridge not allocated before capture"
            )
            _breakable_qsa_indexer(
                layer=self,
                hidden_states=hidden_states,
                positions=positions,
                output=output,
            )
            if output is None:  # first run: the break allocated the bridge
                output = bridges[0][:rows]
            return output
        return self._compute_qsa_topk_indices_eager(
            hidden_states=hidden_states,
            positions=positions,
            forward_batch=forward_batch,
            projected_qk=projected_qk,
            trt_index_q=trt_index_q,
        )

    def _compute_qsa_topk_indices_eager(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        projected_qk: Optional[torch.Tensor] = None,
        trt_index_q: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from sglang.srt.layers.attention.qsa.glue import (
            get_qsa_indexer_metadata,
            resolve_qsa_sparse_backend,
        )

        backend = get_attn_backend()
        sparse_backend = resolve_qsa_sparse_backend(backend)
        should_reuse = getattr(sparse_backend, "should_reuse_mtp_sparse_indices", None)
        if should_reuse is not None and should_reuse(forward_batch):
            # MTP decode steps reuse the draft-extend's target-aligned
            # selection; the indexer never runs inside the decode graph.
            self._qpf_bypass_observe(forward_batch, hidden_states.shape[0], "mtp_index_share")
            return sparse_backend.lookup_mtp_sparse_indices(
                forward_batch, self.layer_id
            )
        indexer_metadata = get_qsa_indexer_metadata(
            backend, self.layer_id, forward_batch
        )
        indexer_kwargs = {}
        if projected_qk is not None:
            indexer_kwargs["projected_qk"] = projected_qk
        if trt_index_q is not None:
            indexer_kwargs["trt_index_q"] = trt_index_q
        if _shards_rows_over_cp(forward_batch):
            # Prefill CP: this rank's rows select against the index keys of the
            # whole sequence, gathered in token order with the RoPE positions
            # the model split (the batch keeps them whole).
            indexer_kwargs["cp_global_rope_positions"] = (
                forward_batch.mrope_positions
                if positions.ndim == 2
                else forward_batch.positions
            )
        topk_indices = self.indexer(
            hidden_states,
            positions,
            forward_batch,
            indexer_metadata,
            **indexer_kwargs,
        )
        should_capture = getattr(
            sparse_backend, "should_capture_mtp_sparse_indices", None
        )
        if should_capture is not None and should_capture(forward_batch):
            if (
                forward_batch.forward_mode.is_draft_extend_v2()
                and is_sm107_tep()
                and self.alt_stream is not None
                and get_is_capture_mode()
                and torch.cuda.current_stream().cuda_stream == self.alt_stream.cuda_stream
            ):
                self._qsa5_dcap = (sparse_backend, topk_indices, indexer_metadata)
            else:
                sparse_backend.capture_mtp_sparse_indices(
                    topk_indices, forward_batch, self.layer_id, metadata=indexer_metadata
                )
        return topk_indices

    def _l38_prologue_inputs(self, positions, hidden_states, forward_batch):
        """SGLANG_Q38_QSA_TRT_PROLOGUE: trt_attn_prologue's operands when the indexer's fold would run on
        these rows, with the FP8 K/V pool for target verify; else None (the stock path runs)."""
        if not (
            self.attn_output_gate
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and positions.dtype == torch.int64
            and positions.stride(-1) == 1
        ):
            return None
        from sglang.srt.layers.attention.qsa.glue import (
            get_qsa_indexer_metadata,
            resolve_qsa_sparse_backend,
        )

        backend = get_attn_backend()
        sparse_backend = resolve_qsa_sparse_backend(backend)
        should_reuse = getattr(sparse_backend, "should_reuse_mtp_sparse_indices", None)
        if should_reuse is not None and should_reuse(forward_batch):
            return None
        metadata = get_qsa_indexer_metadata(backend, self.layer_id, forward_batch)
        args = self.indexer.trt_prologue_inputs(hidden_states, positions, forward_batch, metadata)
        if args is None:
            return None
        if positions.dim() == 2:
            # One axis map serves both planes; check once, outside capture, that they agree.
            axis_ok = getattr(self, "_l38_axis_ok", None)
            if axis_ok is None:
                if torch.cuda.is_current_stream_capturing():
                    return None
                axis_ok = self._l38_axis_ok = bool(torch.equal(
                    self.rotary_emb.axis_map.to(args["axis_map"]), args["axis_map"]))
                if not axis_ok:
                    logger.warning("L38 TRT prologue off: main and index mRoPE axis maps differ (layer %s)", self.layer_id)
            if not axis_ok:
                return None
        kv_cache = None
        if forward_batch.forward_mode.is_target_verify():
            pool = sparse_backend.token_to_kv_pool
            kc = pool.layer_router.read(self.attn.layer_id).key()
            vc = pool.layer_router.read(self.attn.layer_id).value()
            loc = forward_batch.out_cache_loc
            if (
                kc.dtype == torch.float8_e4m3fn
                and vc.dtype == kc.dtype
                and kc.ndim == 3
                and vc.shape == kc.shape
                and tuple(kc.shape[1:]) == (self.num_kv_heads, self.head_dim)
                and kc.is_contiguous()
                and vc.is_contiguous()
                and isinstance(loc, torch.Tensor)
                and loc.ndim == 1
                and loc.numel() == hidden_states.shape[0]
            ):
                kv_cache = (kc, vc, loc)
        args["kv_cache"] = kv_cache
        return args

    def _qpf_bypass_observe(self, forward_batch, rows, reason, prestore=False):
        from sglang.srt.layers.attention.qsa.observability import observe
        from sglang.srt.layers.attention.qsa.prologue_fold import QPF_ENABLED

        if QPF_ENABLED:
            observe(
                "QPF", self.layer_id, forward_batch, rows,
                result="FALLBACK", reason=reason,
                graph=get_is_capture_mode(),
                capturing=torch.cuda.is_current_stream_capturing(),
            )
        if prestore and _Q38_QSA_KV_PRESTORE:
            observe(
                "KV_PRESTORE", self.layer_id, forward_batch, rows,
                result="FALLBACK", reason="not_target_verify",
                graph=get_is_capture_mode(),
                capturing=torch.cuda.is_current_stream_capturing(),
            )

    def _try_mk_mtp_self_attention(self, positions, hidden_states, forward_batch):
        if not (
            self._q38_mtp_is_nextn and self.is_qsa and self.attn_output_gate
            and forward_batch.forward_mode.is_decode()
            and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
            and hidden_states.shape == (1, 2560)
            and self.num_heads == 6 and self.num_kv_heads == 1
            and self.head_dim == 256 and self.rotary_emb.rotary_dim == 64
            and not is_in_breakable_cuda_graph()
        ):
            return None
        from sglang.srt.layers.attention.qsa.glue import resolve_qsa_sparse_backend

        backend = resolve_qsa_sparse_backend(get_attn_backend())
        make_plan = getattr(backend, "get_mtp_front_plan", None)
        if (make_plan is None or not backend._q38c_lookup_native
                or not backend.should_reuse_mtp_sparse_indices(forward_batch)):
            return None
        indices = backend.lookup_mtp_sparse_indices(forward_batch, self.layer_id)
        plan = make_plan(self.attn, forward_batch, indices)
        if plan is None:
            return None
        qkv, _ = self.qkv_proj(hidden_states)
        q_gate, k, v = qkv.split([self.q_size * 2, self.kv_size, self.kv_size], dim=-1)
        q, gate = plan.prepare(
            q_gate, k, v, self.q_norm.weight.data, self.k_norm.weight.data,
            self.rotary_emb.cos_sin_cache, positions,
            self.rotary_emb.axis_map if positions.dim() == 2 else None,
            eps=self.q_norm.variance_epsilon,
        )
        output = self.attn(
            q.reshape(1, -1), None, None, forward_batch, save_kv_cache=False,
            topk_indices=indices, q38_mtp_prepared=plan.prepared_kv,
        )
        output = fused_sigmoid_mul(output, gate, inplace=True)
        output, _ = self.o_proj(output)
        return output

    def _l41_fold_weights(self) -> bool:
        """Re-point qkv_proj / index_qk_proj weights at row slices of one [qkv; index] tensor."""
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        if not self.is_qsa:
            return False
        qkv, idx = self.qkv_proj, self.indexer.index_qk_proj
        wq, wi = qkv.weight, idx.weight
        if not (
            isinstance(qkv.quant_method, UnquantizedLinearMethod)
            and isinstance(idx.quant_method, UnquantizedLinearMethod)
            and getattr(qkv, "bias", None) is None
            and getattr(idx, "bias", None) is None
            and wq.dtype == torch.bfloat16
            and wi.dtype == torch.bfloat16
            and wq.is_cuda
            and wi.device == wq.device
            and wq.dim() == 2
            and tuple(wi.shape) == (640, wq.shape[1])
            and wq.shape[0] % 8 == 0
        ):
            return False
        n_qkv = wq.shape[0]
        fused = torch.cat([wq.data, wi.data], 0)
        wq.data = fused[:n_qkv]
        wi.data = fused[n_qkv:]
        self._l41_fold = (types.SimpleNamespace(weight=fused), n_qkv)
        return True

    def _l41_fold_rows(self, hidden_states, forward_batch) -> int:
        """Indexer rows if this graph-decode call can take the fused GEMM, else 0."""
        if getattr(self, "_l41_fold", None) is None:
            return 0
        mode = forward_batch.forward_mode
        if not (
            isinstance(hidden_states, torch.Tensor)
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and self.attn_output_gate
            and (mode.is_decode() or mode.is_target_verify() or mode.is_draft_extend_v2())
        ):
            return 0
        from sglang.srt.layers.attention.qsa.glue import (
            get_qsa_indexer_metadata,
            resolve_qsa_sparse_backend,
        )

        backend = get_attn_backend()
        should_reuse = getattr(
            resolve_qsa_sparse_backend(backend), "should_reuse_mtp_sparse_indices", None
        )
        if should_reuse is not None and should_reuse(forward_batch):
            return 0
        from sglang.srt.distributed.utils import get_group_rank_size
        from sglang.srt.runtime_context import get_forward

        # qkv_proj.forward adds an SP all-gather or an output gather in these cases.
        if self.qkv_proj.gather_output or (
            get_forward().sp_active and get_group_rank_size(self.qkv_proj.tp_group)[1] > 1
        ):
            return 0
        metadata = get_qsa_indexer_metadata(backend, self.layer_id, forward_batch)
        rows = metadata.get_token_to_batch_idx().numel()
        if not 0 < rows <= min(hidden_states.shape[0], _L41_IDXQK_FOLD_MAXROWS) or not self.indexer._use_fused_prep(hidden_states):
            return 0
        return rows

    def _qsa12_prepare(self, positions, hidden_states, kv_fold):
        """QSA12 QKF: the QKV projection only; q / k / gate are placeholders the backend fills (materialize) unless
        its split-K folds the norm-rope in. qkf None: the stock launch ran (a shape the fold does not take)."""
        from sglang.srt.layers.attention.qsa import pool_decode_e4m3_qkf as qkf_mod

        qkv, _ = self.qkv_proj(hidden_states)
        q_gate, k, v = qkv.split([self.q_size * 2, self.kv_size, self.kv_size], dim=-1)
        kc, vc, loc = kv_fold
        axis_map = self.rotary_emb.axis_map if positions.dim() == 2 else None
        q_w, k_w = self.q_norm.weight.data, self.k_norm.weight.data
        if not qkf_mod.admits(q_gate, k, v, q_w, k_w, self.rotary_emb.cos_sin_cache, positions, axis_map,
                              self.num_heads, self.num_kv_heads, self.head_dim, self.rotary_emb.rotary_dim, kc, loc):
            q, k, v, gate = self.forward_prepare_cuda_fused(positions, hidden_states, kv_fold=kv_fold, qkv=qkv)
            return q, k, v, gate, None
        rows = q_gate.shape[0]
        q = q_gate.new_empty(rows, self.q_size)
        k_out = k.new_empty(rows, self.kv_size)
        gate = q_gate.new_empty(rows, self.q_size)
        qkf = qkf_mod.QkfArgs(q_gate, k, v, q_w, k_w, self.rotary_emb.cos_sin_cache, positions, axis_map,
                              self.q_norm.variance_epsilon, self.num_heads, self.num_kv_heads, kc, vc, loc, q, k_out,
                              gate)
        return q, k_out, v, gate, qkf

    def self_attention(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if _Q38_MK_MTP:
            output = self._try_mk_mtp_self_attention(positions, hidden_states, forward_batch)
            if output is not None:
                self._qpf_bypass_observe(forward_batch, hidden_states.shape[0], "mtp_front_bypass", prestore=True)
                return output
        overlap_indexer = (
            self.is_qsa
            and self.alt_stream is not None
            and get_is_capture_mode()
            # Graph breaks must stay off the decode overlap stream.
            and not is_in_breakable_cuda_graph()
            and hidden_states.shape[0] < _QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD
        )
        early_indexer = (
            overlap_indexer
            and _Q38_QSA_EARLY_INDEXER
            and self.attn_output_gate
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and self.indexer._use_fused_prep(hidden_states)
        )
        attention_kwargs = {}
        projected_qk = None
        projection_nodes = None
        l38_pro = None
        dcap = None
        if _QSA_TRT_PROLOGUE and overlap_indexer and not early_indexer:
            l38_pro = self._l38_prologue_inputs(positions, hidden_states, forward_batch)
        if overlap_indexer:
            # Safe to overlap: the indexer reads only hidden_states/positions,
            # and writes QSA-private pool buffers.
            current_stream = torch.cuda.current_stream()
            if (
                _Q38_QSA_PDL_INDEX
                and self.attn_output_gate
                and hidden_states.is_cuda
                and hidden_states.dtype == torch.bfloat16
                and (
                    forward_batch.forward_mode.is_target_verify()
                    or forward_batch.forward_mode.is_draft_extend_v2()
                )
            ):
                from sglang.srt.layers.attention.qsa.glue import get_qsa_indexer_metadata
                from sglang.srt.layers.quantization.unquant import (
                    UnquantizedLinearMethod,
                    get_bf16_gemm_backend,
                    should_enable_bf16_splitk_gemm,
                    use_bf16_splitk_gemm,
                )

                metadata = get_qsa_indexer_metadata(
                    get_attn_backend(), self.layer_id, forward_batch
                )
                rows = metadata.get_token_to_batch_idx().numel()
                projection = self.indexer.index_qk_proj
                if (
                    0 < rows <= 16
                    and rows <= hidden_states.shape[0]
                    and self.indexer._use_fused_prep(hidden_states)
                    and isinstance(projection.quant_method, UnquantizedLinearMethod)
                    and projection.weight.dtype == torch.bfloat16
                    and tuple(projection.weight.shape) == (640, 2560)
                    and should_enable_bf16_splitk_gemm(get_bf16_gemm_backend())
                    and use_bf16_splitk_gemm(rows, 640, 2560)
                ):
                    # Native BF16 SplitK already waits for its HC-mix producer
                    # and triggers dependents from the weight-loader warp.
                    # Keep it directly on this stream before main QKV, then
                    # fork only Qprep/compress/score/top-k to the side stream.
                    projected_qk, _ = projection(hidden_states[:rows])
                    from sglang.srt.layers.attention.qsa.capture_fork import projection_frontier

                    projection_nodes = projection_frontier(current_stream)
            if projected_qk is None:
                self.alt_stream.wait_stream(current_stream)
            if early_indexer and projected_qk is None:
                # Independent index Q/K projection reads the already-prepared
                # HC/PLE hidden state, positions and QSA-private metadata/cache.
                # Main QKV does not produce any of those inputs. Enqueue first
                # to test SM scheduling order, without synchronously joining.
                with torch.cuda.stream(self.alt_stream):
                    topk_indices = self._compute_qsa_topk_indices(
                        hidden_states, positions, forward_batch,
                        projected_qk=projected_qk,
                    )

        kv_fold = None
        if l38_pro is None and self.is_qsa and self.attn_output_gate and is_sm103_tep():
            # GB300 TEP verify: the q/k norm-rope launch also writes the new K/V into the E4M3 pool.
            from sglang.srt.layers.attention.qsa.glue import resolve_qsa_sparse_backend

            kv_fold = resolve_qsa_sparse_backend(get_attn_backend()).rope_kv_write_target(
                self.attn, forward_batch, hidden_states.shape[0]
            )
            if kv_fold is not None:
                attention_kwargs["q38_kv_prestored"] = True
        qkf = None
        if (kv_fold is not None and not _Q38_QSA_KV_PRESTORE
                and forward_batch.forward_mode.is_decode() and is_sm107_tep()):
            # Rubin TEP MTP draft decode: the attention's split-K does the q/k norm-rope and the new-K/V store (no
            # separate launch); verify / draft extend at rows 4 are slower folded.
            q, k, v, gate, qkf = self._qsa12_prepare(positions, hidden_states, kv_fold)
            if qkf is not None:
                attention_kwargs["q38_qkf"] = qkf
        if qkf is not None:
            pass
        elif l38_pro is not None:
            # L57 (DEP8, from the TEP4 port): L38's one-launch TRT-style prologue. Main stream: the QKV GEMM only; side stream:
            # q/k norm+rope, gate copy, index fold and (target verify) the FP8 K/V append, then the indexer.
            from sglang.srt.layers.attention.qsa.attn_prologue import trt_attn_prologue

            qkv, _ = self.qkv_proj(hidden_states)
            q_gate, k, v = qkv.split([self.q_size * 2, self.kv_size, self.kv_size], dim=-1)
            if projected_qk is None:
                with torch.cuda.stream(self.alt_stream):
                    projected_qk, _ = self.indexer.index_qk_proj(hidden_states)
            self.alt_stream.wait_stream(current_stream)
            with torch.cuda.stream(self.alt_stream):
                q, k, gate, trt_index_q = trt_attn_prologue(
                    q_gate, k, v, projected_qk, positions,
                    q_weight=self.q_norm.weight.data, k_weight=self.k_norm.weight.data,
                    eps_q=self.q_norm.variance_epsilon, eps_k=self.k_norm.variance_epsilon,
                    num_q_heads=self.num_heads, num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim, rotary_dim=self.rotary_emb.rotary_dim, **l38_pro,
                )
                topk_indices = self._compute_qsa_topk_indices(
                    hidden_states, positions, forward_batch,
                    projected_qk=projected_qk, trt_index_q=trt_index_q,
                )
            qkv.record_stream(self.alt_stream)
            projected_qk.record_stream(self.alt_stream)
            for t in (q, k, gate):
                t.record_stream(current_stream)
            gate = gate.view(gate.shape[0], -1)
            if l38_pro["kv_cache"] is not None:
                attention_kwargs["q38_kv_prestored"] = True
            key = (str(forward_batch.forward_mode), l38_pro["kv_cache"] is not None, q.shape[0])
            if key not in _L38_PRO_LOGGED:
                _L38_PRO_LOGGED.add(key)
                logger.info("L57 L38 prologue engaged layer=%s mode=%s rows=%d kv_store=%s",
                            self.layer_id, key[0], key[2], key[1])
        else:
            q, k, v, gate = self._prepare_qkv_gate(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                kv_fold=kv_fold,
            )

        if _Q38_QSA_KV_PRESTORE and self.is_qsa:
            if not overlap_indexer or not forward_batch.forward_mode.is_target_verify():
                from sglang.srt.layers.attention.qsa.observability import observe

                observe(
                    "KV_PRESTORE", self.layer_id, forward_batch, q.shape[0],
                    result="FALLBACK",
                    reason="indexer_overlap_inactive" if not overlap_indexer else "not_target_verify",
                    graph=get_is_capture_mode(),
                    capturing=torch.cuda.is_current_stream_capturing(),
                )

        if overlap_indexer:
            if projected_qk is not None and l38_pro is None:
                # There is no ordinary event between native index projection
                # and QKV: their same-stream PDL chain stays intact. Join the
                # capture here, then give the side stream a full projection
                # completion edge instead of the temporary QKV event edge.
                # Outside capture, the full QKV wait is a safe warmup path.
                self.alt_stream.wait_stream(current_stream)
                if projection_nodes is not None:
                    from sglang.srt.layers.attention.qsa.capture_fork import fork_after_projection

                    fork_after_projection(self.alt_stream, projection_nodes)
                with torch.cuda.stream(self.alt_stream):
                    topk_indices = self._compute_qsa_topk_indices(
                        hidden_states, positions, forward_batch,
                        projected_qk=projected_qk,
                    )
                projected_qk.record_stream(self.alt_stream)
            if not early_indexer and projected_qk is None:
                with torch.cuda.stream(self.alt_stream):
                    topk_indices = self._compute_qsa_topk_indices(
                        hidden_states, positions, forward_batch
                    )
            if _Q38_QSA_KV_PRESTORE and l38_pro is None and forward_batch.forward_mode.is_target_verify():
                # Persist main-QKV before joining the independent indexer.
                from sglang.srt.layers.attention.qsa.glue import resolve_qsa_sparse_backend
                prestore = getattr(
                    resolve_qsa_sparse_backend(get_attn_backend()), "q38_prestore_new_kv", None
                )
                prestore_gate = gate if (_Q38_ATTN_GATE_V2 and q.shape[0] == 4) else None
                if prestore is None:
                    from sglang.srt.layers.attention.qsa.observability import observe

                    observe(
                        "KV_PRESTORE", self.layer_id, forward_batch, q.shape[0],
                        result="FALLBACK", reason="missing_consumer_hook",
                        graph=get_is_capture_mode(),
                        capturing=torch.cuda.is_current_stream_capturing(),
                    )
                if prestore is not None and prestore(
                    q, k, v, self.attn, forward_batch, topk_indices, output_gate=prestore_gate
                ):
                    attention_kwargs["q38_kv_prestored"] = True
            # Preserve all QSA state/store/top-k work before KV preparation.
            current_stream.wait_stream(self.alt_stream)
            # Allocated on alt_stream, consumed by attention on the current
            # stream; tell the caching allocator before alt_stream is reused.
            topk_indices.record_stream(current_stream)
            attention_kwargs["topk_indices"] = topk_indices
            dcap = self.__dict__.pop("_qsa5_dcap", None)
            if dcap is not None:
                with torch.cuda.stream(self.alt_stream):
                    dcap[0].capture_mtp_sparse_indices(dcap[1], forward_batch, self.layer_id, metadata=dcap[2])
        elif self.is_qsa:
            if _shards_rows_over_cp(forward_batch) and not get_is_capture_mode():
                from sglang.srt.layers.attention.qsa.glue import (
                    resolve_qsa_sparse_backend,
                )

                # Every CP rank issues the K/V gather before the index-key
                # gather, overlapping it with the indexer's local computation.
                resolve_qsa_sparse_backend(get_attn_backend()).prefetch_cp_kv(
                    self.attn, k, v, forward_batch
                )
            attention_kwargs["topk_indices"] = self._compute_qsa_topk_indices(
                hidden_states, positions, forward_batch
            )

        # Request only the original BF16 M4 chain-verify core. Backend confirms
        # actual fusion with a Python bool; fallback still receives native gate.
        if (_Q38_ATTN_GATE_V2 and gate is not None and self.is_qsa
            and q.is_cuda and q.dtype == torch.bfloat16 and q.shape[0] == 4
            and forward_batch.forward_mode.is_target_verify()):
            attention_kwargs["q38_output_gate"] = gate
        elif (_QSA_POOL_MERGE_GATE and gate is not None and self.is_qsa
              and q.is_cuda and q.dtype == torch.bfloat16
              and forward_batch.forward_mode.is_target_verify()):
            # Only the pool-decode merge consumes it (and says so); others leave it to us.
            attention_kwargs["q38_output_gate"] = gate
        elif ((_QSA4_K14F or is_sm107_tep()) and gate is not None and self.is_qsa
              and q.is_cuda and q.dtype == torch.bfloat16
              and forward_batch.forward_mode.is_decode()):
            attention_kwargs["q38_output_gate"] = gate
        elif (gate is not None and self.is_qsa
              and q.is_cuda and q.dtype == torch.bfloat16
              and forward_batch.forward_mode.is_draft_extend_v2() and is_sm107_tep()):
            attention_kwargs["q38_output_gate"] = gate
        attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)
        if qkf is not None and not qkf.used:
            raise RuntimeError("QSA q/k fold: the attention path neither folded nor materialized q/k")
        gate_applied = False
        if isinstance(attn_output, tuple):
            attn_output, gate_applied = attn_output
        if (
            gate is not None
            and getattr(forward_batch, "_k14_attn_selected", False)
            and attn_output.shape[0] != gate.shape[0]
        ):
            # The backend attended only the select_index rows (SGLANG_K14_DRAFT_EXTEND_SELECT_ATTN).
            gate = gate.index_select(0, forward_batch.spec_info.select_index.to(torch.int64))
        if gate is not None and not gate_applied:
            if attn_output.is_cuda:
                fused = _q38_gate_quant(self.o_proj, attn_output, gate, self.head_dim)
                if fused is not None:
                    return self.o_proj(fused)[0]
                # The strided 3D gate view feeds the kernel directly, so the
                # gate reshape copy disappears along with the sigmoid + mul.
                attn_output = fused_sigmoid_mul(attn_output, gate, inplace=True)
            else:
                gate = gate.reshape(gate.shape[0], -1) if gate.ndim == 3 else gate
                attn_output = attn_output * torch.sigmoid(gate)
        if getattr(self, "_q38_dx1", 0) == 1:
            # DRAFTX1: K/V, index keys and the sparse-index capture are written for every row; o_proj and its TP sum on
            attn_output = self._k14_keep_selected_rows(attn_output, forward_batch)  # need only the kept rows
        output, _ = self.o_proj(attn_output)
        if dcap is not None:
            current_stream.wait_stream(self.alt_stream)
        return output

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        **kwargs: Any,
    ):
        self._q38_dext = (_K14_EXTEND_PRUNE and self._q38_mtp_is_nextn
                          and forward_batch.forward_mode.is_draft_extend_v2())
        self._q38_dx1 = _draftx1_mode() if self._q38_dext and get_parallel().attn_tp_size > 1 else 0
        hidden_states = self._prepare_attn_stage(
            hidden_states, forward_batch, kwargs.get("ple_batch")
        )

        if not forward_batch.forward_mode.is_idle():
            hidden_states = self.self_attention(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )
            if _K14_EXTEND_PRUNE and self._q38_mtp_is_nextn and not self._q38_dx1:
                hidden_states = self._k14_keep_selected_rows(hidden_states, forward_batch)

        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        return self._run_ffn_stage(hidden_states, forward_batch)

    def _k14_keep_selected_rows(self, hidden_states, forward_batch):
        """MTP draft extend: keep the attention output and the streams of the rows
        select_index names (K/V of every row are already written); the model's
        caller then skips its own select_index gather (forward_batch._k14_pruned)."""
        spec_info = forward_batch.spec_info
        select = getattr(spec_info, "select_index", None)
        stream = forward_batch.residual_stream
        state = self._hc_state
        rows = stream.residual.shape[0] if stream is not None and stream.residual is not None else -1
        selected = getattr(forward_batch, "_k14_attn_selected", False)
        dx1 = getattr(self, "_q38_dx1", 0) == 1
        if _L67_DRAFT_LAST and forward_batch.forward_mode.is_draft_extend_v2():
            refusal = self._l67_refusal(forward_batch, select, stream, state, rows, dx1)
            if refusal is not None:
                key = ("refused", rows, refusal)
                if key not in _K14_LOGGED:
                    _K14_LOGGED.add(key)
                    logger.info("L67_DRAFT_LAST_REFUSED rows=%d reason=%s", rows, refusal)
                if selected:
                    raise RuntimeError("K14: select_index-row attention without the matching stream gather")
                return hidden_states
        if (
            not forward_batch.forward_mode.is_draft_extend_v2()
            or select is None
            or getattr(forward_batch, "_q38_full_tail", False)
            or not isinstance(hidden_states, torch.Tensor)
            or select.numel() >= rows
            or hidden_states.shape[0] != (select.numel() if selected else rows)
            or stream is None
            or stream.pending is not None
            or stream.transport is not None
            or stream.residual is None
            or stream.residual.shape[0] != rows
            or state.normed is None
            or state.normed.shape[0] != rows
            # Gate partials exist only at <= 128 rows (macro / side-stream gate); keep those batches stock.
            # L67 checked them itself (row-major, cut below with the streams).
            or (state.gate_partials is not None and not _L67_DRAFT_LAST)
            or self._hc_norms is None
            or self._hc_norms.attn_input is not None
        ):
            if selected:
                raise RuntimeError("K14: select_index-row attention without the matching stream gather")
            return hidden_states
        select = select.to(torch.int64)
        gathered = gathered_hidden = None
        if _SPEC_GLUE:
            # The same index_select calls as below, in one launch (L44).
            sources = [stream.residual, state.normed]
            if _L67_DRAFT_LAST and state.gate_partials is not None:
                sources.append(state.gate_partials)
            if not selected:
                sources.append(hidden_states)
            gathered = spec_glue.gather_rows_multi(sources, select)
        if gathered is not None:
            stream.residual, state.normed = gathered[0], gathered[1]
            if _L67_DRAFT_LAST and state.gate_partials is not None:
                state.gate_partials = gathered[2]
            if not selected:
                gathered_hidden = gathered[-1]
        else:
            stream.residual = stream.residual.index_select(0, select)
            state.normed = state.normed.index_select(0, select)
            if _L67_DRAFT_LAST and state.gate_partials is not None:
                state.gate_partials = state.gate_partials.index_select(0, select)
        forward_batch._k14_pruned = True
        if dx1:  # the cut sits before o_proj: the armed attention fold follows the rows (TP sum at the kept rows)
            if _hcpf() is not None:
                _hcpf().follow_rows("attn", rows, stream.residual, state.gate_partials, self.mlp_hyper_connection)
        dp_note = ""
        if _L67_DRAFT_LAST and getattr(forward_batch, "global_dp_buffer_len", None):
            dp_note = self._l67_shrink_dp_gather(forward_batch, select.numel())
        if rows not in _K14_LOGGED:  # once per row count, at graph capture
            _K14_LOGGED.add(rows)
            logger.info("K14 draft-extend prune engaged rows=%d kept=%d attn_selected=%s", rows, select.numel(), selected)
            if _L67_DRAFT_LAST:
                logger.info(
                    "L67_DRAFT_LAST_ENGAGED rank=%d rows=%d kept=%d%s",
                    get_parallel().tp_rank, rows, select.numel(), dp_note,
                )
        if gathered_hidden is not None:
            return gathered_hidden
        return hidden_states if selected else hidden_states.index_select(0, select)

    def _l67_refusal(self, forward_batch, select, stream, state, rows, dx1=False):
        """Why the K14 prune cannot run on this batch (None when it can). Every input is the same on
        all attention-DP ranks (graph row counts, the DP token lists, static config), so ranks agree.
        dx1 (DRAFTX1 cut before o_proj): _attn_mix joined any side-stream gate, so the partials need not be L1B's;
        an armed HCPF attention fold must be able to re-arm at the kept rows."""
        if select is None:
            return "no_select_index"
        if getattr(forward_batch, "_q38_full_tail", False):
            return "full_tail"
        if select.numel() >= rows:
            return "nothing_to_cut"
        if stream is None or stream.residual is None or stream.residual.shape[0] != rows:
            return "stream_rows"
        if stream.pending is not None:
            return "stream_pending"
        if stream.transport is not None:
            return "stream_transport"
        if state.normed is None or state.normed.shape[0] != rows:
            return "normed_rows"
        if state.gate_partials is not None:
            if state.gate_partials.shape[0] != rows:
                return "gate_partials_rows"
            # Only the L1B wide mix makes the gate logits on the current stream (the others may use a side stream).
            from sglang.srt.layers import hyperconnection as _hcmod

            hc = self.attn_hyper_connection
            if not dx1 and not (
                _hcmod._HC_INJECT_NORM
                and getattr(hc, "_jit_mix_ok", False)
                and _hcmod._HC_INJECT_NORM_MIN_ROWS <= rows <= getattr(hc, "_splitk_mix_wide_max_rows", 0)
            ):
                return "gate_not_l1b"
        hcpf = _hcpf() if dx1 else None
        if hcpf is not None and hcpf.wants("attn", rows) and not hcpf.can_follow(
                select.numel(), self.mlp_hyper_connection):
            return "hcpf_kept_rows"
        if self._hc_norms is None:
            return "no_hc_norms"
        if self._hc_norms.attn_input is not None:
            return "prepared_attn_input"
        if getattr(forward_batch, "global_dp_buffer_len", None):
            dp = get_parallel().attn_dp_size
            if forward_batch.dp_padding_mode is None or not forward_batch.dp_padding_mode.is_max_len():
                return "dp_not_max_len"
            if get_parallel().attn_tp_size != 1 or get_parallel().attn_cp_size != 1:
                return "attn_tp_or_cp"
            counts = get_dp_global_num_tokens()
            if counts is None or list(counts) != [rows] * dp:
                return f"dp_counts={counts}"
            kept = forward_batch.global_num_tokens_for_logprob_cpu
            if kept is None or list(kept) != [select.numel()] * dp:
                return f"dp_kept={kept}"
            if forward_batch.global_num_tokens_for_logprob_gpu is None:
                return "no_logprob_gpu_counts"
        return None

    def _l67_shrink_dp_gather(self, forward_batch, kept):
        """The FFN's DP gather and scatter now move ``kept`` rows per rank: publish the logprob
        (one row per request) counts as the gather sizes."""
        dp = get_parallel().attn_dp_size
        forward_batch.global_num_tokens_gpu = forward_batch.global_num_tokens_for_logprob_gpu
        forward_batch.global_dp_buffer_len = kept * dp
        forward_batch.dp_local_start_pos = forward_batch.dp_local_num_tokens = None
        if forward_batch.global_num_tokens_cpu is not None:
            forward_batch.global_num_tokens_cpu = [kept] * dp
        set_dp_buffer_len(kept * dp, kept, True, [kept] * dp)
        return f" dp_gather={kept}x{dp}"


ALL_DECODER_LAYER_TYPES = {
    "attention": Qwen4ExpAttentionDecoderLayer,
    "full_attention": Qwen4ExpAttentionDecoderLayer,
    "linear_attention": Qwen4ExpLinearDecoderLayer,
}


class Qwen4ExpModel(Qwen3_5ForCausalLM):
    decoder_layer_types = ALL_DECODER_LAYER_TYPES

    def _build_embed_tokens(self, config: Qwen4ExpTextConfig) -> nn.Module:
        if not self.pp_group.is_first_rank:
            return PPMissingLayer()
        # SGLANG_ENABLE_EMBED_REPLICATION=1: full table per rank, no embed all-reduce (target and MTP draft alike).
        return VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            org_num_embeddings=config.vocab_size,
            **get_embedding_tp_kwargs(),
        )

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        is_nextn: bool = False,
    ) -> None:
        super().__init__(config, quant_config, prefix, is_nextn)
        _hcpf()  # load the HC write-back fold before the first all-reduce sees it (Rubin TEP)
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.has_ple = any(
            self.layers[layer_id].ple is not None
            for layer_id in range(self.start_layer, self.end_layer)
        )
        self.ple_ngram_size = int(config.ngram_size) if self.has_ple else None
        self.ple_ngram_eos_token_id = (
            int(config.eos_token_id) if self.ple_ngram_size is not None else None
        )
        if hasattr(self, "norm"):
            delattr(self, "norm")
        hc_config = HyperConnectionConfig(
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.hyper_connection_mixer = (
            GatedResidual(hc_config, use_combine=False)
            if self.pp_group.is_last_rank
            else PPMissingLayer()
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        inputs_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], PPProxyTensors]:
        if self.pp_group.is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_tokens(input_ids)
            residual_batch.start(forward_batch)
        else:
            assert pp_proxy_tensors is not None
            # Only the first stage embeds multimodal inputs; the last stage needs
            # them for the MTP draft prefill, so relay them with the hidden states.
            mm_input_embeds = pp_proxy_tensors.tensors.get("mm_input_embeds")
            if mm_input_embeds is not None:
                forward_batch.mm_input_embeds = mm_input_embeds
            hidden_states = self.layers[self.start_layer].attn_boundary.from_pp(
                pp_proxy_tensors, forward_batch
            )

        shards_rows = _shards_rows_over_cp(forward_batch)
        if shards_rows:
            hidden_states, positions = cp_split_before_forward(
                hidden_states, positions, forward_batch
            )

        breakable_ple = (
            self.has_ple
            and is_in_breakable_cuda_graph()
            and forward_batch.forward_mode.is_extend()
        )
        ple_batch = None
        if breakable_ple:
            ple_batch = _BreakablePLEBatch()
            _breakable_prepare_ple_batch(
                input_ids=input_ids,
                ngram_size=self.ple_ngram_size,
                ngram_eos_token_id=self.ple_ngram_eos_token_id,
                holder=ple_batch,
            )
        elif self.has_ple:
            side = _glue8_side_stream(self) if _ple_early() else None
            if side is not None:
                side.wait_stream(torch.cuda.current_stream())  # fork before switching (the side joins the capture)
            with (torch.cuda.stream(side) if side is not None else nullcontext()):
                ple_batch = _prepare_ple_batch(
                    input_ids=input_ids,
                    forward_batch=forward_batch,
                    ngram_size=self.ple_ngram_size,
                    ngram_eos_token_id=self.ple_ngram_eos_token_id,
                )
        aux_hidden_states = AuxHiddenStateList()
        normalized_input = None
        gate_partials = None
        first2 = _hc_first2_mode(forward_batch.forward_mode)  # L3 first2: decode / target-verify / draft-extend
        for i in range(self.start_layer, self.end_layer):
            layer = self.layers[i]
            if i + 1 < self.end_layer:
                next_ple = self.layers[i + 1].ple
                if next_ple is not None:
                    if breakable_ple:
                        _breakable_ple_prefetch(ple=next_ple, batch=ple_batch)
                    else:
                        next_ple.start_prefetch(
                            batch=ple_batch, forward_batch=forward_batch
                        )
            next_norm = None
            next_inject_weight = None
            next_mix = None
            if i + 1 < self.end_layer:
                next_layer = self.layers[i + 1]
                if next_layer.ple is None:
                    next_hc = next_layer.attn_hyper_connection
                    next_norm = next_hc.hc_norm
                    next_inject_weight = next_hc.block_inject_weight.weight
                    next_mix = next_hc
            elif self.pp_group.is_last_rank:
                # The terminal mix has no gate, so no partials to prepare.
                next_norm = self.hyper_connection_mixer.hc_norm
                next_mix = self.hyper_connection_mixer
            with (
                get_global_expert_distribution_recorder().with_current_layer(i),
                layer.hc_norms(
                    normalized_input,
                    next_norm,
                    partials=gate_partials,
                    next_inject_weight=next_inject_weight,
                    next_mix=next_mix,
                    rows=hidden_states.shape[0],
                    first2=first2,
                ) as norms,
            ):
                hidden_states = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    forward_batch=forward_batch,
                    ple_batch=ple_batch,
                    captured_last_layer_outputs=(
                        aux_hidden_states
                        if getattr(layer, "_is_layer_to_capture", False)
                        else None
                    ),
                )

            normalized_input = norms.output
            gate_partials = norms.output_partials

        if breakable_ple:
            _breakable_commit_ple_batch(batch=ple_batch)
        else:
            _commit_ple_batch(batch=ple_batch, forward_batch=forward_batch)

        if not self.pp_group.is_last_rank:
            # The streams ride in the widened hidden state: the FFN write-back
            # already wrote them, so to_pp sends no separate residual.
            proxy_tensors = residual_batch.to_pp(hidden_states, forward_batch)
            if forward_batch.mm_input_embeds is not None:
                proxy_tensors["mm_input_embeds"] = forward_batch.mm_input_embeds
            return proxy_tensors

        hc_hidden_states = hidden_states
        hidden_states = residual_batch.final_norm(
            hidden_states,
            forward_batch,
            _MixStreams(self.hyper_connection_mixer, normalized_input),
        )
        if shards_rows:
            hidden_states = cp_gather_after_forward(hidden_states, forward_batch)
            # Only hidden-state capture reads the streams; gather them for it.
            capture = forward_batch.capture_hidden_mode
            hc_hidden_states = (
                cp_gather_after_forward(hc_hidden_states, forward_batch)
                if capture is not None and capture.need_capture()
                else None
            )
        if not forward_batch.forward_mode.is_idle():
            return hidden_states, hc_hidden_states

        if len(aux_hidden_states) == 0:
            return hidden_states
        return hidden_states, aux_hidden_states


class Qwen4ExpVLModel(Qwen4ExpModel):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        self.last_hc_hidden_states = None

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[Any] = None,
        input_deepstack_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.last_hc_hidden_states = None
        # mm routine passes input_ids=None; PLE needs the real ids.
        if input_ids is None:
            input_ids = forward_batch.input_ids
        model_output = super().forward(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            inputs_embeds=input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        if isinstance(model_output, PPProxyTensors):
            return model_output
        if isinstance(model_output, tuple):
            hidden_states, self.last_hc_hidden_states = model_output
            return hidden_states
        return model_output


class Qwen4ExpForConditionalGeneration(Qwen3VLForConditionalGeneration):
    packed_modules_mapping = Qwen3_5ForCausalLM.packed_modules_mapping
    hf_to_sglang_mapper = None

    def should_apply_lora(self, module_name: str) -> bool:
        return module_name.startswith("model.layers.")

    _L71_EXPERT_PROJ = re.compile(r"experts\.\d+\.(?:gate_proj|up_proj|down_proj)\.")
    _L71_EXPERT_KEY = re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.")

    def checkpoint_key_filter(self, name: str) -> bool:
        # Mirrors load_weights + FusedMoE.weight_loader: input_scale needs every expert.
        if "mtp" in name:
            return False
        m = self._L71_EXPERT_KEY.search(name)
        if m is None or name.endswith("input_scale"):
            return True
        if not hasattr(self, "_l71_moe"):
            from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
            from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

            self._l71_meta = get_global_expert_location_metadata()
            self._l71_moe = {
                mod.layer_id: mod
                for mod in self.modules()
                if isinstance(mod, FusedMoE) and not getattr(mod, "is_draft", False)
            }
        moe = self._l71_moe.get(int(m.group(1)))
        if moe is None:
            return True
        e = int(m.group(2))
        if moe._has_fused_shared and e >= moe._num_global_routed:
            return True
        phys = (
            self._l71_meta.logical_to_all_physical(moe.layer_id, e)
            if moe.uses_expert_location and self._l71_meta is not None
            else [e]
        )
        lo = moe._expert_storage_rank * moe._num_local_routed
        return any(lo <= p < lo + moe._num_local_routed for p in phys)

    @staticmethod
    def shared_experts_fusion_disable_reason(hf_config, quant_config):
        return Qwen4ExpVLModel.shared_experts_fusion_disable_reason(
            hf_config, quant_config
        )

    def __init__(
        self,
        config: Qwen4ExpConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        language_model_cls=Qwen4ExpVLModel,
    ) -> None:
        super().__init__(config, quant_config, prefix, language_model_cls)
        rope_config = getattr(self.config, "rope_parameters", None) or getattr(
            self.config, "rope_scaling", {}
        )
        self.is_mrope_enabled = (
            "mrope_section" in rope_config and not self.language_model_only
        )
        self.deepstack_visual_indexes = (
            self.visual.deepstack_visual_indexes if self.visual is not None else []
        )

    def get_embed_and_head(self):
        embed = self.model.embed_tokens.weight if self.pp_group.is_first_rank else None
        head = self.lm_head.weight if self.pp_group.is_last_rank else None
        return embed, head

    def wants_prefill_autotune(self) -> bool:
        from sglang.srt.layers.moe.prefill_autotune import (
            wants_qwen_moe_prefill_autotune,
        )

        return wants_qwen_moe_prefill_autotune(self)

    def autotune_prefill_kernels(self, num_tokens: int, *, dtype: torch.dtype) -> int:
        from sglang.srt.layers.moe.prefill_autotune import autotune_qwen_moe_prefill

        return autotune_qwen_moe_prefill(self, num_tokens, dtype=dtype)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        get_embedding: bool = False,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        output = super().forward(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            get_embedding=get_embedding,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        hc_hidden_states = self.model.last_hc_hidden_states
        if hc_hidden_states is not None and isinstance(output, LogitsProcessorOutput):
            output.hidden_states = hc_hidden_states
        return output

    def _load_qwen4_exp_ple_buffer(
        self,
        name: str,
        loaded_weight: torch.Tensor,
        buffers: dict,
        loaded_buffers: Set[str],
    ) -> bool:
        if ".ple.ple_embedding." not in name:
            return False
        buffer_name = name.rsplit(".", 1)[-1]
        if buffer_name.startswith("hashstats_"):
            return True
        if buffer_name == "token_lookup":
            return True
        if buffer_name not in {
            "layer_multipliers",
            "ngram_heads_offsets",
            "ngram_heads_vocab_sizes",
            "weight_scale",
        }:
            return False
        buffer = buffers.get(name)
        if buffer is None:
            return False
        if buffer.shape != loaded_weight.shape:
            raise ValueError(
                f"Shape mismatch for {name}: expected {tuple(buffer.shape)}, "
                f"got {tuple(loaded_weight.shape)}"
            )
        buffer.copy_(loaded_weight.to(device=buffer.device, dtype=buffer.dtype))
        loaded_buffers.add(name)
        return True

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
            # Checkpoints use the qwen3.5 head-first in_proj layout,
            # matching Qwen3_5GatedDeltaNet's forward, not qwen3-next's group-first.
            ("in_proj_qkvz.", "in_proj_qkv.", (0, 1, 2)),
            ("in_proj_qkvz.", "in_proj_z.", 3),
            ("in_proj_ba.", "in_proj_b.", 0),
            ("in_proj_ba.", "in_proj_a.", 1),
        ]

        num_experts = getattr(self.config, "num_experts", None)
        # A fused shared expert lives in routed slot `num_experts`, so the
        # mapping has to cover one more expert than the config declares.
        num_fused_shared_experts = 0
        if _use_aiter:
            for module in self.modules():
                fused = getattr(module, "num_fused_shared_experts", 0)
                if fused:
                    num_fused_shared_experts = fused
                    break
        expert_params_mapping = (
            FusedMoE.make_expert_params_mapping(
                ckpt_gate_proj_name="gate_proj",
                ckpt_down_proj_name="down_proj",
                ckpt_up_proj_name="up_proj",
                num_experts=num_experts + num_fused_shared_experts,
            )
            if num_experts is not None
            else []
        )
        fused_expert_params_mapping = [
            ("experts.w13_weight", "experts.gate_up_proj", 0, "w1"),
            ("experts.w2_weight", "experts.down_proj", 0, "w2"),
        ]
        ignore_suffixes = (
            ".bias",
            "_bias",
            ".k_scale",
            "_k_scale",
            ".v_scale",
            "_v_scale",
            ".weight_scale_inv",
            "_weight_scale_inv",
            ".input_scale_inv",
            "_input_scale_inv",
            "_weight_scale",
            "_input_scale",
        )

        def load_fused_expert_weights(
            name: str,
            params_dict: dict,
            loaded_weight: torch.Tensor,
            shard_id: str,
            num_experts: int,
        ) -> bool:
            if name not in params_dict:
                return False
            param = params_dict[name]
            weight_loader = param.weight_loader
            for expert_id in range(num_experts):
                weight_loader(
                    param,
                    loaded_weight[expert_id],
                    name,
                    shard_id,
                    expert_id,
                )
            return True

        def copy_ple_rows_to_tp_embedding(
            emb, loaded_weight: torch.Tensor, row_start: int, row_end: int
        ) -> None:
            tp_start = emb.shard_indices.org_vocab_start_index
            tp_end = emb.shard_indices.org_vocab_end_index
            ov_start = max(row_start, tp_start)
            ov_end = min(row_end, tp_end)
            if ov_start < ov_end:
                local_start = ov_start - tp_start
                src_start = ov_start - row_start
                n_rows = ov_end - ov_start
                emb.weight.data[local_start : local_start + n_rows].copy_(
                    loaded_weight[src_start : src_start + n_rows].to(
                        device=emb.weight.device, dtype=emb.weight.dtype
                    )
                )

        def load_qwen4_exp_ple_shard(name: str, loaded_weight: torch.Tensor) -> bool:
            if ".ngram_embedding.shard_" not in name:
                return False
            import re

            match = re.search(r"\.ngram_embedding\.shard_(\d+)\.weight$", name)
            if not match:
                return False
            shard_idx = int(match.group(1))
            mod_prefix = name[: name.index(".ngram_embedding.shard_")]
            ple_mod = ple_modules.get(mod_prefix)
            if ple_mod is None:
                return False
            emb = ple_mod.ngram_embedding
            if (
                loaded_weight.dtype == torch.float8_e4m3fn
                and emb.weight.dtype != torch.float8_e4m3fn
            ):
                if isinstance(emb, Qwen4ExpPinnedHostEmbedding):
                    # offload gathers from pinned host memory; a swapped-in
                    # pageable tensor would fault in the Triton kernel.
                    raise ValueError(
                        "fp8 PLE auto-switch is unsupported with "
                        "ple_offload_embedding; set "
                        'text_config.ple_embedding_dtype="float8_e4m3fn" instead'
                    )
                logger.info(
                    "PLE embedding switched to fp8 storage: %s (%s)",
                    mod_prefix,
                    tuple(emb.weight.data.shape),
                )
                old_weight_data = emb.weight.data
                # StartupWeightLoadManager enforces tensor identity/dtype; this
                # swap breaks that contract if the model is ever enrolled.
                emb.weight = torch.nn.Parameter(
                    torch.empty_like(old_weight_data, dtype=torch.float8_e4m3fn),
                    requires_grad=False,
                )
                del old_weight_data
                # params_dict was snapshotted before the loop; drop the stale
                # entry or it pins the old bf16 storage until load end.
                params_dict.pop(f"{mod_prefix}.ngram_embedding.weight", None)
                torch.cuda.empty_cache()
            if (
                emb.weight.dtype == torch.float8_e4m3fn
                and loaded_weight.dtype != torch.float8_e4m3fn
            ):
                if not getattr(load_qwen4_exp_ple_shard, "_warned_downcast", False):
                    load_qwen4_exp_ple_shard._warned_downcast = True
                    logger.warning(
                        "PLE checkpoint shards are %s but the embedding storage "
                        "is fp8 (ple_embedding_dtype / fp8 quant config); "
                        "downcasting is lossy",
                        loaded_weight.dtype,
                    )
            shard_size = (
                emb.org_vocab_size + ple_num_sync_shards - 1
            ) // ple_num_sync_shards
            shard_start = shard_idx * shard_size
            actual_rows = loaded_weight.shape[0]
            shard_end = shard_start + actual_rows
            shared = getattr(emb, "_shared_table", None)
            share = getattr(emb, "_ple_share", None)
            if (shared is None or shared.creator) and (share is None or share.creator):
                copy_ple_rows_to_tp_embedding(emb, loaded_weight, shard_start, shard_end)
            loaded_shard_params.add(f"{mod_prefix}.ngram_embedding.weight")
            return True

        params_dict = dict(self.named_parameters(remove_duplicate=False))
        buffers = dict(self.named_buffers())

        ple_modules = {
            mod_name: mod
            for mod_name, mod in self.named_modules()
            if isinstance(mod, Qwen4ExpNGramEmbedding)
        }
        text_config = getattr(self.config, "text_config", self.config)
        ple_num_sync_shards = int(
            getattr(
                text_config,
                "split_ngram_parts",
                getattr(self.config, "split_ngram_parts", 512),
            )
        )
        loaded_params: Set[str] = set()
        loaded_buffers: Set[str] = set()
        loaded_shard_params: Set[str] = set()
        skipped_visual_count = 0

        _l71_fast = os.environ.get("SGLANG_Q38_LOAD_FAST") == "1"
        _l71_meta = None
        _l71_emap = {}
        if _l71_fast:
            from sglang.srt.eplb.expert_location import get_global_expert_location_metadata

            _l71_meta = get_global_expert_location_metadata()
            if _l71_meta is not None:
                object.__setattr__(_l71_meta, "_load_l2p", {})
            _l71_emap = {m[1]: m for m in expert_params_mapping}

        _l71_slab = None
        if os.environ.get("SGLANG_Q38_LOAD_SLAB") == "1":
            from sglang.srt.model_loader.slab_loader import SlabLoader

            _l71_slab = SlabLoader(self)

        def _l71_mappings(name, mappings):
            # the one mapping whose "experts.<id>.<proj>." occurs in name; the full scan otherwise
            if not _l71_fast or mappings is not expert_params_mapping:
                return mappings
            m = self._L71_EXPERT_PROJ.search(name)
            hit = _l71_emap.get(m.group(0)) if m else None
            return (hit,) if hit is not None else mappings

        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if "mtp" in name:
                continue
            if "visual" in name and self.language_model_only:
                skipped_visual_count += 1
                continue
            if "language_model" in name:
                name = name.replace("model.language_model.", "model.")
            if ".self_attn." in name:
                name = name.replace(".self_attn", "")
            if name.endswith(".k_proj.k_scale"):
                name = name.replace(".k_proj.k_scale", ".attn.k_scale")
            elif name.endswith(".v_proj.v_scale"):
                name = name.replace(".v_proj.v_scale", ".attn.v_scale")

            layer_id = get_layer_id(name)
            if layer_id is not None and (
                layer_id < self.start_layer or layer_id >= self.end_layer
            ):
                continue

            if self._load_qwen4_exp_ple_buffer(
                name, loaded_weight, buffers, loaded_buffers
            ):
                continue
            if load_qwen4_exp_ple_shard(name, loaded_weight):
                continue
            if ".ple.ple_embedding.ngram_embedding." in name and name.endswith(
                ".weight"
            ):
                raise ValueError(
                    f"unsupported PLE weight layout (expected shard_N shards): {name}"
                )

            if (
                self.config.tie_word_embeddings
                and self.pp_group.is_last_rank
                and "model.embed_tokens.weight" in name
                and "lm_head.weight" in params_dict
            ):
                lm_head_param = params_dict["lm_head.weight"]
                weight_loader = getattr(
                    lm_head_param, "weight_loader", default_weight_loader
                )
                weight_loader(lm_head_param, loaded_weight)

            if (
                not self.pp_group.is_last_rank
                and "model.hyper_connection_mixer." in name
            ):
                continue

            if (
                _use_aiter
                and num_fused_shared_experts > 0
                and "mlp.shared_expert." in name
            ):
                # Map mlp.shared_expert.xx_proj to mlp.experts.{num_experts}.xx_proj
                name = name.replace(
                    "mlp.shared_expert.",
                    f"mlp.experts.{num_experts}.",
                )

            is_fused_expert = (
                "experts.gate_up_proj" in name or "experts.down_proj" in name
            )

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if "visual" in name or "mlp.experts" in name:
                    continue
                mapped_name = name.replace(weight_name, param_name)
                if (
                    mapped_name.endswith(ignore_suffixes)
                    and mapped_name not in params_dict
                ):
                    continue
                if mapped_name not in params_dict:
                    continue
                param = params_dict[mapped_name]
                param.weight_loader(param, loaded_weight, shard_id)
                name = mapped_name
                break
            else:
                is_expert_weight = False
                current_expert_params_mapping = (
                    fused_expert_params_mapping
                    if is_fused_expert
                    else expert_params_mapping
                )
                for mapping in _l71_mappings(name, current_expert_params_mapping):
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    if "visual" in name or self.config.encoder_only:
                        continue
                    is_expert_weight = True
                    mapped_name = name.replace(weight_name, param_name)
                    if is_fused_expert:
                        if "experts.gate_up_proj" in name:
                            gate_weight, up_weight = loaded_weight.chunk(2, dim=-2)
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                gate_weight,
                                "w1",
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                up_weight,
                                "w3",
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                        else:
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                loaded_weight,
                                shard_id,
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                    else:
                        if (
                            mapped_name.endswith(ignore_suffixes)
                            and mapped_name not in params_dict
                        ):
                            continue
                        param = params_dict[mapped_name]
                        weight_loader = param.weight_loader
                        weight_loader(
                            param,
                            loaded_weight,
                            mapped_name,
                            shard_id=shard_id,
                            expert_id=expert_id,
                        )
                    name = mapped_name
                    break
                else:
                    if is_expert_weight:
                        continue
                    if "visual" in name:
                        name = name.replace("attn.qkv.", "attn.qkv_proj.")
                        name = name.replace("model.visual.", "visual.")
                    if name.endswith(ignore_suffixes) and name not in params_dict:
                        continue
                    if name.endswith("_scale") and name not in params_dict:
                        assert abs(loaded_weight.item() - 1.0) < 1e-6, (
                            f"Expected 1.0, got {loaded_weight.item()} in skipped {name}"
                        )
                        continue
                    if name in params_dict:
                        param = params_dict[name]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, loaded_weight)
                    else:
                        logger.warning(
                            "Parameter %s not found while loading Qwen4-Exp VL weights",
                            name,
                        )
                        continue
            loaded_params.add(name)

        loaded_params.update(loaded_buffers)
        loaded_params.update(loaded_shard_params)
        for ple_mod in ple_modules.values():
            shared = getattr(ple_mod.ngram_embedding, "_shared_table", None)
            if shared is not None:
                shared.finish_load()

        if skipped_visual_count > 0:
            logger.info(
                f"[language_model_only] Qwen4 load_weights: skipped "
                f"{skipped_visual_count} visual weights"
            )

        for module in self.modules():
            if isinstance(module, Qwen3_5GatedDeltaNet):
                module.finalize_fused_in_proj()
        from sglang.srt.layers.quantization import q38_fp8d

        q38_fp8d.attach(self)
        _q38_gate_quant_warm(self)

        if _l71_meta is not None:
            object.__setattr__(_l71_meta, "_load_l2p", None)
        if _l71_slab is not None:
            _l71_slab.close()
        return loaded_params

    def precompile_kernels_after_loading(self) -> None:
        from sglang.srt.layers.quantization.unquant import precompile_splitk_tactics

        if _L41_IDXQK_FOLD:
            folded = sum(
                m._l41_fold_weights()
                for m in self.modules()
                if isinstance(m, Qwen4ExpAttentionDecoderLayer)
            )
            logger.info("L41_IDXQK_FOLD weights folded layers=%d", folded)

        _ple_codec.compress_offloaded_tables(self, Qwen4ExpPinnedHostEmbedding)

        if precompile_splitk_tactics():
            logger.info("Precompiled BF16 split-K GEMM tactics for Qwen4-Exp")

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        text_config = getattr(config, "text_config", config)
        if getattr(text_config, "num_experts", None) is None:
            return None
        return ModelConfigForExpertLocation(
            num_layers=text_config.num_hidden_layers,
            num_logical_experts=text_config.num_experts,
            num_groups=None,
        )


EntryClass = [Qwen4ExpForConditionalGeneration]
if os.environ.get("SGLANG_Q38_DP_LAMPORT", "0") == "1":
    _dp_lamport.wrap_forward(Qwen4ExpForConditionalGeneration)
