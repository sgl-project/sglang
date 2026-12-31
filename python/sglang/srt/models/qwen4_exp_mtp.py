"""Inference-only Qwen4-Exp MTP speculative decoding."""

import copy
import logging
from contextlib import ExitStack
from typing import Optional

import torch
import triton
import triton.language as tl
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.configs.model_execution import target_model_quantization
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.moe.utils import get_num_fused_shared_experts
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.quantization.unquant_hip import a16w16_is_tuned
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
from sglang.srt.models.qwen4_exp import Qwen4ExpModel
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_gfx1250_supported, is_hip, is_npu
from sglang.srt.utils.aiter import use_aiter
from sglang.srt.utils.async_probe import maybe_detect_oob

logger = logging.getLogger(__name__)
# The fused MTP input projection and the embedding row gather were validated on gfx1250.
_is_gfx1250 = is_hip() and is_gfx1250_supported()


@triton.jit
def _embed_rows_kernel(
    ids_ptr,
    weight_ptr,
    out_ptr,
    num_rows,
    stride_w,
    stride_out,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Row ids[t] of the table; an id outside [0, num_rows) reads nothing and gives zeros.
    t = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(ids_ptr + t).to(tl.int64)
    in_range = (row >= 0) & (row < num_rows)
    vals = tl.load(
        weight_ptr + row * stride_w + cols,
        mask=tl.where(in_range, cols < H, False),
        other=0.0,
    )
    tl.store(out_ptr + t.to(tl.int64) * stride_out + cols, vals, mask=cols < H)


def _linear(layer: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """``layer(x)``; on gfx1250 through aiter's BF16 GEMM table where it has the shape
    (nn.Linear runs hipBLASLt)."""
    weight = layer.weight
    if (
        _is_gfx1250
        and use_aiter()
        and not torch.compiler.is_compiling()
        and x.is_cuda
        and x.dtype == weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.numel() > 0
    ):
        rows = x.view(-1, x.shape[-1])
        if a16w16_is_tuned(rows.shape[0], *weight.shape, False):
            from aiter.tuned_gemm import tgemm

            out = tgemm.mm(rows, weight.detach(), otype=x.dtype)
            return out.view(*x.shape[:-1], weight.shape[0])
    return layer(x)


def _embed_rows(weight: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """weight[ids] as one program per row (index_select on a large table loops over the
    ids inside each thread). Rows are copied unchanged."""
    assert ids.dim() == 1 and ids.is_contiguous() and weight.stride(1) == 1
    num, hidden = ids.numel(), weight.shape[1]
    out = torch.empty((num, hidden), dtype=weight.dtype, device=weight.device)
    if num:
        block = 1024
        _embed_rows_kernel[(num, triton.cdiv(hidden, block))](
            ids,
            weight,
            out,
            weight.shape[0],
            weight.stride(0),
            out.stride(0),
            H=hidden,
            BLOCK=block,
        )
    return out


@triton.jit
def _mtp_fused_norm_linear_kernel(
    xe_ptr,
    xh_ptr,
    ge_ptr,
    gh_ptr,
    we_ptr,
    wh_ptr,
    out_ptr,
    ws_ptr,
    counter_ptr,
    num_rows,
    stride_xe,
    stride_xh,
    stride_out,
    eps,
    H: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    # Row r of the output is (token r // HC, stream r % HC):
    #   out[r] = rms(xe[t]) (1 + ge) We^T + rms(xh[t])[stream] (1 + gh[stream]) Wh^T
    # The per-token rstd is a row scale, so it is applied after the dot products;
    # a block holds whole tokens (BLOCK_M % HC == 0), so the hidden rstd over all
    # HC streams is summed inside the block.
    # SPLIT_K > 1: each program covers H / SPLIT_K of K and stores fp32 partials
    # (two accumulators and two sums of squares) to ws; the last program of an
    # output tile, found by an acq_rel counter, reduces them, writes the output
    # and resets the counter for the next launch.
    tl.static_assert(BLOCK_M % HC == 0, "a block holds whole tokens")
    tl.static_assert(H % BLOCK_N == 0, "unmasked weight rows")
    tl.static_assert(H % (SPLIT_K * BLOCK_K) == 0, "unmasked K tiles")
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_m = tl.program_id(2)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    tok = rows // HC
    stream = rows % HC
    row_mask = rows < num_rows
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    K_CHUNK: tl.constexpr = H // SPLIT_K

    xh_rows = xh_ptr + tok[:, None] * stride_xh + stream[:, None] * H
    xe_rows = xe_ptr + tok[:, None] * stride_xe
    gh_rows = gh_ptr + stream[:, None] * H
    acc_h = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_e = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    ss_h = tl.zeros((BLOCK_M,), dtype=tl.float32)
    ss_e = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k0 in range(pid_s * K_CHUNK, (pid_s + 1) * K_CHUNK, BLOCK_K):
        k = k0 + offs_k
        wh = tl.load(wh_ptr + offs_n[None, :] * H + k[:, None])
        we = tl.load(we_ptr + offs_n[None, :] * H + k[:, None])
        xh = tl.load(xh_rows + k[None, :], mask=row_mask[:, None], other=0.0)
        xe = tl.load(xe_rows + k[None, :], mask=row_mask[:, None], other=0.0)
        xh = xh.to(tl.float32)
        xe = xe.to(tl.float32)
        ss_h += tl.sum(xh * xh, axis=1)
        ss_e += tl.sum(xe * xe, axis=1)
        gh = tl.load(gh_rows + k[None, :]).to(tl.float32)
        ge = tl.load(ge_ptr + k).to(tl.float32)
        xh = (xh * (1.0 + gh)).to(wh.dtype)
        xe = (xe * (1.0 + ge[None, :])).to(we.dtype)
        acc_h = tl.dot(xh, wh, acc_h)
        acc_e = tl.dot(xe, we, acc_e)

    is_last = True
    if SPLIT_K > 1:
        tile = pid_m * tl.num_programs(0) + pid_n
        ACC: tl.constexpr = BLOCK_M * BLOCK_N
        PART: tl.constexpr = 2 * ACC + 2 * BLOCK_M
        acc_offs = (
            tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
        )
        row_offs = tl.arange(0, BLOCK_M)
        part = ws_ptr + (tile * SPLIT_K + pid_s).to(tl.int64) * PART
        tl.store(part + acc_offs, acc_h)
        tl.store(part + ACC + acc_offs, acc_e)
        tl.store(part + 2 * ACC + row_offs, ss_h)
        tl.store(part + 2 * ACC + BLOCK_M + row_offs, ss_e)
        # The atomic below is issued by one thread: the barrier orders every warp's
        # partial stores before it, so the last program reads complete partials.
        tl.debug_barrier()
        arrived = tl.atomic_add(counter_ptr + tile, 1, sem="acq_rel", scope="gpu")
        is_last = arrived == SPLIT_K - 1
        if is_last:
            acc_h = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            acc_e = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            ss_h = tl.zeros((BLOCK_M,), dtype=tl.float32)
            ss_e = tl.zeros((BLOCK_M,), dtype=tl.float32)
            tile_ws = ws_ptr + (tile * SPLIT_K).to(tl.int64) * PART
            for s in range(SPLIT_K):
                p = tile_ws + s * PART
                acc_h += tl.load(p + acc_offs, volatile=True)
                acc_e += tl.load(p + ACC + acc_offs, volatile=True)
                ss_h += tl.load(p + 2 * ACC + row_offs, volatile=True)
                ss_e += tl.load(p + 2 * ACC + BLOCK_M + row_offs, volatile=True)
            tl.atomic_xchg(counter_ptr + tile, 0, sem="relaxed", scope="gpu")

    if is_last:
        ss_tok = tl.sum(tl.reshape(ss_h, (BLOCK_M // HC, HC)), axis=1)
        ss_h = tl.reshape(
            tl.broadcast_to(ss_tok[:, None], (BLOCK_M // HC, HC)), (BLOCK_M,)
        )
        rstd_h = tl.rsqrt(ss_h / (H * HC) + eps)
        rstd_e = tl.rsqrt(ss_e / H + eps)
        out = acc_h * rstd_h[:, None] + acc_e * rstd_e[:, None]
        out_ptrs = out_ptr + tok[:, None] * stride_out + stream[:, None] * H
        tl.store(
            out_ptrs + offs_n[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=row_mask[:, None],
        )


# Tile counters of the split-K path. Every launch leaves them at zero, so launches that
# share them must not overlap: one set per (device, stream), as launches on one stream are
# ordered. The warmup forwards in front of a capture run on the capture stream and allocate
# its set. A capture on a stream without one gets a set of its own, not kept: the zero fill
# inside the capture runs at each of its replays, ahead of the kernel. Not allocated at
# model init: the memory saver would release them with the weights, and nothing would zero
# them again on resume.
_MTP_FUSED_COUNTERS: dict = {}
_MTP_FUSED_MAX_TILES = 4096


def _mtp_fused_counters(device: torch.device) -> torch.Tensor:
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    counters = _MTP_FUSED_COUNTERS.get(key)
    if counters is None:
        counters = torch.zeros(_MTP_FUSED_MAX_TILES, dtype=torch.int32, device=device)
        if not torch.cuda.is_current_stream_capturing():
            _MTP_FUSED_COUNTERS[key] = counters
    return counters


# Above this many rows (tokens x hc) the unfused sequence (hipBLASLt GEMMs) is faster.
_MTP_FUSED_MAX_ROWS = 384


def mtp_fused_norm_linear_supported(
    hidden: int, hc: int, num_tokens: int, dtype: torch.dtype
) -> bool:
    """Shapes and dtypes mtp_fused_norm_linear serves: every config's BLOCK_N (64) and
    SPLIT_K * BLOCK_K (512) divide hidden, hc divides the smallest BLOCK_M (16)."""
    return (
        dtype in (torch.bfloat16, torch.float16)
        and hidden % 512 == 0
        and 16 % hc == 0
        and num_tokens * hc <= _MTP_FUSED_MAX_ROWS
    )


def _mtp_fused_norm_linear_config(num_rows: int):
    # (BLOCK_M, BLOCK_N, BLOCK_K, SPLIT_K, num_warps, num_stages), tuned on MI455X with
    # weights read cold.
    if num_rows <= 16:
        return 16, 64, 128, 4, 4, 2
    if num_rows <= 32:
        return 32, 64, 128, 4, 8, 3
    if num_rows <= 96:
        return 32, 64, 128, 4, 4, 2
    if num_rows <= 192:
        return 64, 64, 128, 4, 4, 2
    return 64, 64, 128, 2, 4, 2


def mtp_fused_norm_linear(
    xe: torch.Tensor,
    xh: torch.Tensor,
    ge: torch.Tensor,
    gh: torch.Tensor,
    we: torch.Tensor,
    wh: torch.Tensor,
    eps_e: float,
    eps_h: float,
    hc: int,
) -> torch.Tensor:
    """fc_embedding(gemma_rms(xe)) broadcast-added to fc_hidden(gemma_rms(xh))
    viewed as [T, hc, H], in one launch. xe [T, H], xh [T, hc * H] (the hidden norm
    spans all hc streams), ge [H], gh [hc * H], we / wh [H, H]. Returns [T, hc * H]."""
    assert eps_e == eps_h
    num_tokens, hidden = xe.shape
    assert xh.shape == (num_tokens, hc * hidden)
    assert xe.stride(-1) == 1 and xh.stride(-1) == 1
    # The kernel reads these without masks: shapes must be exact.
    assert ge.shape == (hidden,) and gh.shape == (hc * hidden,)
    assert ge.is_contiguous() and gh.is_contiguous()
    assert we.shape == (hidden, hidden) and wh.shape == (hidden, hidden)
    assert we.is_contiguous() and wh.is_contiguous()
    assert mtp_fused_norm_linear_supported(hidden, hc, num_tokens, xh.dtype)
    out = torch.empty((num_tokens, hc * hidden), dtype=xh.dtype, device=xh.device)
    num_rows = num_tokens * hc
    if num_rows == 0:
        return out
    block_m, block_n, block_k, split_k, num_warps, num_stages = (
        _mtp_fused_norm_linear_config(num_rows)
    )
    grid = (hidden // block_n, split_k, triton.cdiv(num_rows, block_m))
    if split_k > 1:
        num_tiles = grid[0] * grid[2]
        assert num_tiles <= _MTP_FUSED_MAX_TILES
        ws = torch.empty(
            num_tiles * split_k * (2 * block_m * block_n + 2 * block_m),
            dtype=torch.float32,
            device=xh.device,
        )
        counters = _mtp_fused_counters(xh.device)
    else:
        ws = counters = out
    _mtp_fused_norm_linear_kernel[grid](
        xe,
        xh,
        ge,
        gh,
        we,
        wh,
        out,
        ws,
        counters,
        num_rows,
        xe.stride(0),
        xh.stride(0),
        out.stride(0),
        eps_e,
        H=hidden,
        HC=hc,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        SPLIT_K=split_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


class Qwen4ExpForCausalLMMTP(Qwen3_5ForCausalLMMTP):
    draft_extend_hidden_only = False

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        quant_config = self.own_quant_config(config, quant_config)

        self.is_mrope_enabled = self._is_mrope_enabled(config)
        self.is_multimodal = hasattr(config, "text_config")
        if self.is_multimodal:
            config = config.text_config

        # Deepcopy so MTP-only mutations below don't leak into the main model.
        config = copy.deepcopy(config)
        config.num_hidden_layers = 1
        config.layer_types = ["full_attention"]
        config.full_attention_interval = 1
        config.ple_layer_ids = []

        self.config = config
        self.quant_config = quant_config
        self.pp_group = get_parallel().pp_group
        # A fused shared expert is loaded into routed slot `num_experts`.
        self.num_fused_shared_experts = get_num_fused_shared_experts()
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        # The draft passes the fused HC stream in the inputs_embeds position.
        # Register the replay slot at HC width, not the token embedding width.
        self.input_embeds_hidden_size = self.hidden_size * self.hc_count
        self._mtp_input_fusion = self._init_mtp_input_fusion(config)

        self.model = Qwen4ExpModel(
            config,
            quant_config,
            prefix=add_prefix("mtp", prefix),
            is_nextn=True,
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("model.shared_head.head", prefix),
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
        )
        self.logits_processor = LogitsProcessor(config)

    def _init_pre_fc_norms(self, config: PretrainedConfig) -> None:
        self.pre_fc_norm_embedding = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        hidden_norm_size = (
            self.hc_count * config.hidden_size
            if self.hc_count > 1
            else config.hidden_size
        )
        self.pre_fc_norm_hidden = GemmaRMSNorm(
            hidden_norm_size, eps=config.rms_norm_eps
        )

    def _init_linear_projections(self, config: PretrainedConfig) -> None:
        self.fc_embedding = nn.Linear(
            config.hidden_size, config.hidden_size, bias=False
        )
        self.fc_hidden = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def _init_standard_fusion(self, config: PretrainedConfig):
        self.fc = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self._init_pre_fc_norms(config)
        return self._fuse_standard

    def _init_mtp_input_fusion(self, config: PretrainedConfig):
        if self.hc_count <= 1:
            return self._init_standard_fusion(config)

        self._init_linear_projections(config)
        self._init_pre_fc_norms(config)
        return self._fuse_residual_linear_shared

    def _fuse_residual_linear_shared(
        self, input_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        if (
            _is_gfx1250
            and not torch.compiler.is_compiling()
            and input_embeds.is_cuda
            and input_embeds.dim() == 2
            and hidden_states.dim() == 2
            and hidden_states.shape
            == (input_embeds.shape[0], self.hc_count * input_embeds.shape[1])
            and input_embeds.stride(-1) == 1
            and hidden_states.stride(-1) == 1
            and self.fc_embedding.weight.dtype == input_embeds.dtype
            and self.fc_hidden.weight.dtype == input_embeds.dtype
            and self.fc_embedding.weight.is_contiguous()
            and self.fc_hidden.weight.is_contiguous()
            and self.pre_fc_norm_embedding.weight.shape == (input_embeds.shape[1],)
            and self.pre_fc_norm_hidden.weight.shape == (hidden_states.shape[1],)
            and self.pre_fc_norm_embedding.variance_epsilon
            == self.pre_fc_norm_hidden.variance_epsilon
            and mtp_fused_norm_linear_supported(
                input_embeds.shape[1],
                self.hc_count,
                input_embeds.shape[0],
                input_embeds.dtype,
            )
        ):
            return mtp_fused_norm_linear(
                input_embeds,
                hidden_states,
                self.pre_fc_norm_embedding.weight,
                self.pre_fc_norm_hidden.weight,
                self.fc_embedding.weight,
                self.fc_hidden.weight,
                self.pre_fc_norm_embedding.variance_epsilon,
                self.pre_fc_norm_hidden.variance_epsilon,
                self.hc_count,
            )
        input_embeds = _linear(
            self.fc_embedding, self.pre_fc_norm_embedding(input_embeds)
        )
        orig_shape = hidden_states.shape
        hidden_states = self.pre_fc_norm_hidden(hidden_states)
        decoder_view = hidden_states.view(
            *hidden_states.shape[:-1], self.hc_count, self.hidden_size
        )
        encoder_inputs = _linear(self.fc_hidden, decoder_view)
        return (input_embeds.unsqueeze(-2) + encoder_inputs).view(orig_shape)

    def _fuse_standard(
        self, input_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        input_embeds = self.pre_fc_norm_embedding(input_embeds)
        hidden_states = self.pre_fc_norm_hidden(hidden_states)
        return self.fc(torch.cat((input_embeds, hidden_states), dim=-1))

    def _npu_quant_context(self):
        exit_stack = ExitStack()
        if (
            is_npu()
            and self.quant_config is None
            and target_model_quantization() is not None
        ):
            exit_stack.enter_context(envs.SGLANG_DEEPEP_BF16_DISPATCH.override(True))
            exit_stack.enter_context(
                envs.DEEP_NORMAL_MODE_USE_INT8_QUANT.override(False)
            )
        return exit_stack

    def _prepare_input_embeds(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor],
    ) -> torch.Tensor:
        assert input_embeds is None
        input_embeds = forward_batch.mm_input_embeds
        if (
            forward_batch.forward_mode.is_extend()
            and forward_batch.contains_mm_inputs()
            and not forward_batch.forward_mode.is_draft_extend_v2()
        ):
            assert input_embeds is not None
            last_indices = (
                forward_batch.extend_start_loc + forward_batch.extend_seq_lens - 1
            ).long()
            input_embeds[last_indices] = self.model.embed_tokens(
                input_ids[last_indices]
            )
        if input_embeds is None:
            embed = self.model.embed_tokens
            # What embed() computes at TP1 unquantized: F.embedding with no output cast.
            if (
                _is_gfx1250
                and not torch.compiler.is_compiling()
                and getattr(embed, "tp_size", 1) == 1
                and isinstance(
                    getattr(embed, "quant_method", None), UnquantizedEmbeddingMethod
                )
                and getattr(embed, "output_dtype", None) is None
                and input_ids.dim() == 1
                and input_ids.is_contiguous()
                and embed.weight.is_cuda
                and embed.weight.stride(1) == 1
            ):
                maybe_detect_oob(
                    input_ids,
                    0,
                    embed.num_embeddings,
                    "VocabParallelEmbedding input id",
                )
                input_embeds = _embed_rows(embed.weight, input_ids)
            else:
                input_embeds = embed(input_ids)
        return input_embeds

    def _set_hc_logits_hidden_states(
        self,
        logits_output,
        hc_hidden_states: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
    ) -> None:
        if hc_hidden_states is None:
            return

        # The EAGLE v2 future map holds one hidden state per request;
        # reduce a token-shaped draft-extend HC tensor to its last token per request.
        if forward_batch.forward_mode.is_draft_extend_v2():
            # Mirror LogitsProcessor: the graph path selects rows via
            # spec_info.select_index and the worker no longer re-indexes them.
            select_index = forward_batch.spec_info.select_index
            if select_index is not None:
                hc_hidden_states = hc_hidden_states[select_index]
        elif (
            forward_batch.extend_seq_lens is not None
            and hc_hidden_states.shape[0] != forward_batch.extend_seq_lens.shape[0]
        ):
            last_index = (
                torch.cumsum(forward_batch.extend_seq_lens.to(torch.int64), dim=0) - 1
            )
            hc_hidden_states = hc_hidden_states[last_index]

        assert hc_hidden_states.shape[-1] == self.hc_count * self.hidden_size
        logits_output.hidden_states = hc_hidden_states

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if self.is_mrope_enabled and forward_batch.mrope_positions is not None:
            positions = forward_batch.mrope_positions
        with self._npu_quant_context():
            input_embeds = self._prepare_input_embeds(
                input_ids, forward_batch, input_embeds
            )
            hidden_states = forward_batch.spec_info.hidden_states
            if not forward_batch.forward_mode.is_idle():
                hidden_states = self._mtp_input_fusion(input_embeds, hidden_states)

            with get_global_expert_distribution_recorder().disable_this_region():
                hidden_states, hc_hidden_states, _ = self.model(
                    input_ids,
                    positions,
                    forward_batch,
                    hidden_states,
                )

        if (
            self.draft_extend_hidden_only
            and hc_hidden_states is not None
            and forward_batch.forward_mode.is_draft_extend_v2()
        ):
            logits_output = LogitsProcessorOutput(next_token_logits=None)
        else:
            logits_output = self.logits_processor(
                input_ids, hidden_states, self.lm_head, forward_batch
            )
        self._set_hc_logits_hidden_states(
            logits_output, hc_hidden_states, forward_batch
        )
        return logits_output


EntryClass = [Qwen4ExpForCausalLMMTP]
