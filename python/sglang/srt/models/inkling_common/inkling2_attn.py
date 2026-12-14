from functools import partial
from typing import NamedTuple

import torch
from torch import nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.attention.inkling2_attn import (
    combine_gate_sink,
    compute_log_scaling_tau,
    gate_sink,
    pad_head_groups,
)
from sglang.kernels.ops.attention.inkling2_attn_prologue import attention_prologue
from sglang.kernels.ops.communication.inkling2_comm import (
    all_reduce,
    oneshot_all_reduce,
    oneshot_all_reduce_input,
)
from sglang.kernels.ops.gemm.inkling2_linear import (
    linear,
    linear_k_group_partials_pair,
    uses_k_groups,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.layers.linear import MergedColumnParallelLinear, RowParallelLinear
from sglang.srt.layers.moe.utils import is_draft_moe_model
from sglang.srt.layers.quantization.unquant import (
    UnquantizedLinearMethod,
    get_bf16_gemm_backend,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
from sglang.srt.mem_cache.kv_cache_dtype import mxfp8_kv_via_bf16
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.models.inkling_common.attn import (
    RelLogitsProj,
    get_inkling_relative_attention_score_mod,
    serving_attention_backend,
)
from sglang.srt.models.inkling_common.inkling2_sconv import ShortConvolution
from sglang.srt.models.inkling_common.sconv import SconvType
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_forward,
    get_model,
    get_parallel,
    get_platform,
    get_spec,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import get_device_core_count

PADDED_DECODE_MIN_TOKENS = 8
# linear() sums split-K partials up to this many rows (its tiles < 256 branch).
PAIRED_PARTIALS_MAX_TOKENS = 2048
VERIFY_REL_BIAS_MAX_TOKENS = 32
# Use the static query bucket, never a host read of replay-time KV lengths.
# 2816 is a common partial chunk with 8K prefill. Shorter queries can lose
# more to the extra FA4 launch and merge than they save on the far segment.
SPLIT_PREFILL_MIN_TOKENS = 2816
QKVR_SHARD_K = 0
QKVR_SHARD_V = 1
QKVR_SHARD_Q = 2
QKVR_SHARD_R = 3
QKVR_SHARD_GATE = 4
QKVR_SHARD_SINK = 5
QKVR_SHARD_PAD = 6
QKVR_PROJECTION_NAMES = (
    "wk_dv",
    "wv_dv",
    "wq_du",
    "wr_du",
    "gate_attn",
    "attn_sink_proj",
)
# Cold-L2 3-slice vs stacked-3M crossover on SM12x.
SLICED_QKVR_MIN_TOKENS = 256


def wave_fill_splits(tiles, sms, max_splits=128, min_fill=0.9):
    """Smallest KV split count whose CTAs fill at least ``min_fill`` of the last
    SM wave; the fullest count up to ``max_splits`` otherwise."""
    best, best_fill = 1, 0.0
    for splits in range(1, max_splits + 1):
        ctas = tiles * splits
        fill = ctas / (-(-ctas // sms) * sms)
        if fill >= min_fill:
            return splits
        if fill > best_fill:
            best, best_fill = splits, fill
    return best


def _worker_can_decode():
    # A PD prefill worker decodes only after a role switch or in a decode graph
    # capture, and capture_decode_graph skips that capture for a speculative target.
    disagg = get_disagg()
    if disagg.disaggregation_mode != "prefill" or disagg.enable_pd_role_switch:
        return True
    # A draft model is built with its draft MoE choices selected.
    speculative_target = (
        SpeculativeAlgorithm.from_string(
            get_spec().speculative_algorithm
        ).is_speculative()
        and not is_draft_moe_model()
    )
    return not (
        speculative_target or check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED)
    )


def _check_mxfp8_decode_prologue(fused_decode_prologue):
    # SM90 and SM120 decode an MXFP8 cache only through the relative-bias decode
    # kernel, which runs on the fused decode prologue.
    if (
        not fused_decode_prologue
        and get_model().kv_cache_dtype == "mxfp8"
        and mxfp8_kv_via_bf16(platform=get_platform())
        and _worker_can_decode()
    ):
        raise ValueError(
            f"--kv-cache-dtype mxfp8 on SM{get_platform().device_sm} needs Inkling 2's "
            "fused decode prologue, which this attention config does not allow "
            "(for example use_value_norm_no_gamma=false)."
        )


class AttentionSources(NamedTuple):
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor


def _stacked(sources):
    """torch.cat(sources) without a copy when the sources are adjacent in memory."""
    q = sources.q
    storage = q.untyped_storage().data_ptr()
    adjacent = all(
        x.is_contiguous()
        and x.shape == q.shape
        and x.dtype == q.dtype
        and x.untyped_storage().data_ptr() == storage
        and x.data_ptr() == q.data_ptr() + i * q.nbytes
        for i, x in enumerate(sources)
    )
    if adjacent and q.ndim == 2:
        return q.as_strided((3 * q.shape[0], q.shape[1]), q.stride())
    return torch.cat(sources)


class QKL2Clip(nn.Module):
    def __init__(self, dim, threshold, eps, num_heads, learnable_scale, *, tp_rank=0):
        super().__init__()
        self.threshold = threshold
        self.eps = eps
        self.tp_rank = tp_rank
        self.hip = get_platform().is_hip
        if learnable_scale:
            self.scale = nn.Parameter(torch.empty(num_heads, dim), requires_grad=False)
            set_weight_attrs(self.scale, {"weight_loader": self.weight_loader})
        else:
            self.register_parameter("scale", None)

    def weight_loader(self, param, loaded_weight):
        if loaded_weight.shape != param.shape:
            loaded_weight = loaded_weight.narrow(
                0, self.tp_rank * param.shape[0], param.shape[0]
            )
        assert loaded_weight.shape == param.shape
        param.data.copy_(loaded_weight)

    def forward(self, x, *, output_scale=None):
        if self.hip:
            from sglang.kernels.ops.layernorm.inkling2_norm_hip import l2_clip

            return l2_clip(
                x, self.threshold, self.eps, scale=self.scale, output_scale=output_scale
            ).view(x.shape)
        from sglang.kernels.ops.layernorm.inkling2_qk_l2_clip import (
            qk_l2_clip_fwd_cutedsl,
        )

        output = qk_l2_clip_fwd_cutedsl(
            x, self.threshold, self.eps, scale=self.scale, output_scale=output_scale
        )
        return output.view(x.shape)


class Inkling2Attention(nn.Module):
    def __init__(self, config, layer_id, is_local, prefix=""):
        super().__init__()
        parallel = get_parallel()
        self.tp_rank, self.tp_size = parallel.attn_tp_rank, parallel.attn_tp_size
        self.hidden_size = config.hidden_size
        self.num_total_heads = (
            config.swa_num_attention_heads if is_local else config.num_attention_heads
        )
        self.num_total_kv_heads = (
            config.swa_num_key_value_heads if is_local else config.num_key_value_heads
        )
        self.head_dim = config.swa_head_dim if is_local else config.head_dim
        assert self.num_total_heads % self.tp_size == 0
        assert self.num_total_kv_heads % self.tp_size == 0, (
            "Attention TP must divide the number of KV heads"
        )
        self.num_tp_heads = self.num_total_heads // self.tp_size
        self.num_tp_kv_heads = self.num_total_kv_heads // self.tp_size
        self.d_rel = config.d_rel
        self.is_local = is_local
        self.layer_id = layer_id
        self.hip = get_platform().is_hip
        self.scaling = self.head_dim**-0.5
        self.rel_extent = config.sliding_window_size if is_local else config.rel_extent
        self.log_scaling_n_floor = config.log_scaling_n_floor
        self.log_scaling_alpha = config.log_scaling_alpha
        self.split_sizes = [
            self.num_tp_kv_heads * self.head_dim,
            self.num_tp_kv_heads * self.head_dim,
            self.num_tp_heads * self.head_dim,
            self.num_tp_heads * self.d_rel,
            self.num_tp_heads * self.head_dim,
            self.num_tp_heads,
        ]
        qkvr_pad_size = -sum(self.split_sizes) % 8
        if qkvr_pad_size:
            self.split_sizes.append(qkvr_pad_size)
        self.kvqr = MergedColumnParallelLinear(
            config.hidden_size,
            [size * self.tp_size for size in self.split_sizes],
            bias=config.q_bias,
            parallel_group="attn_tp",
            prefix=add_prefix("kvqr", prefix),
        )
        if qkvr_pad_size:
            self.kvqr.weight.data[-qkvr_pad_size:].zero_()
        if self.kvqr.bias is not None:
            self.kvqr.bias.data.zero_()
        self.wo_ud = RowParallelLinear(
            self.head_dim * self.num_total_heads,
            config.hidden_size,
            bias=config.o_bias,
            parallel_group="attn_tp",
            reduce_results=False,
            use_dp_attention_reduce=True,
            prefix=add_prefix("wo_ud", prefix),
        )
        self.rel_logits_proj = RelLogitsProj(self.d_rel, self.rel_extent)
        self.q_l2_clip = QKL2Clip(
            self.head_dim,
            config.qk_l2_clip_threshold,
            1e-6,
            self.num_tp_heads,
            True,
            tp_rank=self.tp_rank,
        )
        self.k_l2_clip = QKL2Clip(
            self.head_dim,
            config.qk_l2_clip_threshold,
            1e-6,
            self.num_tp_kv_heads,
            False,
        )
        self.rel_l2_clip = QKL2Clip(
            self.d_rel,
            config.rel_l2_clip_threshold,
            1e-6,
            self.num_tp_heads,
            True,
            tp_rank=self.tp_rank,
        )
        if config.use_value_norm_no_gamma:
            from sglang.srt.models.inkling_common.inkling2_norm import RMSNorm

            self.v_norm = RMSNorm(
                self.head_dim, config.rms_norm_eps, elementwise_affine=False
            )
        else:
            self.v_norm = None
        conv_args = {
            "hidden_size": self.head_dim * self.num_tp_kv_heads,
            "kernel_size": config.sconv_kernel_size,
            "layer_id": layer_id,
            "tp_rank": self.tp_rank,
            "tp_size": self.tp_size,
            "is_dynamic": not is_local,
            "dynamic_input_size": config.hidden_size,
            "n_heads": self.num_tp_kv_heads,
        }
        self.k_sconv = ShortConvolution(
            sconv_type=SconvType.K_LOCAL if is_local else SconvType.K_FULL, **conv_args
        )
        self.v_sconv = ShortConvolution(
            sconv_type=SconvType.V_LOCAL if is_local else SconvType.V_FULL, **conv_args
        )
        # A looped core layer visits num_passes times. Each visit keeps its own
        # conv state; KV is per pass too unless the passes share the cache.
        num_passes = (
            config.loop_config["num_passes"]
            if layer_id in config.loop_core_layers
            else 1
        )
        self.conv_layer_ids = tuple(
            config.conv_layer_id(layer_id, pass_idx) for pass_idx in range(num_passes)
        )
        pass_cache_layer_ids = [
            config.cache_layer_id(layer_id, pass_idx) for pass_idx in range(num_passes)
        ]
        cache_layer_ids = list(dict.fromkeys(pass_cache_layer_ids))
        self.pass_attn_index = tuple(
            cache_layer_ids.index(cache_layer_id)
            for cache_layer_id in pass_cache_layer_ids
        )
        attention = [
            RadixAttention(
                self.num_tp_heads,
                self.head_dim,
                self.scaling,
                self.num_tp_kv_heads,
                cache_layer_id,
                sliding_window_size=config.sliding_window_size - 1 if is_local else -1,
                prefix=add_prefix("attn", prefix),
                out_dtype=torch.float32,
                num_splits=1,
                pack_gqa=False,
                strided_lse=True,
            )
            for cache_layer_id in cache_layer_ids
        ]
        self.attn = attention[0] if len(attention) == 1 else nn.ModuleList(attention)
        # FA4 packs GQA heads only for group sizes dividing 128, so decode pads
        # each KV group with zero query heads up to the next power of two.
        group = self.num_tp_heads // self.num_tp_kv_heads
        self.padded_group = 1 << (group - 1).bit_length()
        kv_heads = self.num_tp_kv_heads
        pad_rows = kv_heads * (self.padded_group - group)
        self.fused_decode_prologue = (
            self.head_dim == 128
            and self.d_rel == 16
            and self.rel_extent % 128 == 0
            and kv_heads & (kv_heads - 1) == 0
            and pad_rows & (pad_rows - 1) == 0
            and self.v_norm is not None
            and self.v_norm.weight is None
            and self.v_norm.pre_weight is None
            and self.q_l2_clip.threshold == self.k_l2_clip.threshold
            and self.q_l2_clip.eps == self.k_l2_clip.eps == self.rel_l2_clip.eps
            and self.k_sconv.use_residual
            and self.v_sconv.use_residual
            # ROCm: its decode prologue rounds differently from the prefill route
            and not (
                self.hip and get_exec().deterministic.enable_deterministic_inference
            )
        )
        _check_mxfp8_decode_prologue(self.fused_decode_prologue)
        self.attn_padded = (
            nn.ModuleList(
                RadixAttention(
                    self.num_tp_kv_heads * self.padded_group,
                    self.head_dim,
                    self.scaling,
                    self.num_tp_kv_heads,
                    cache_layer_id,
                    sliding_window_size=(
                        config.sliding_window_size - 1 if is_local else -1
                    ),
                    prefix=add_prefix("attn_padded", prefix),
                    out_dtype=torch.float32,
                    num_splits=0 if get_platform().is_sm90 else 1,
                    pack_gqa=True,
                    strided_lse=True,
                )
                for cache_layer_id in cache_layer_ids
            )
            if group > 1 and 128 % group
            else None
        )
        self.verify_wave_splits = not get_platform().is_sm90
        self.verify_max_splits = (
            -(-config.sliding_window_size // 128) + 1 if is_local else 128
        )
        # SM120 has no NVLink multicast.
        self.group_all_reduce = get_platform().is_sm120

    def _pad_heads(self, x):
        return pad_head_groups(
            x, self.num_tp_heads // self.num_tp_kv_heads, self.padded_group
        )

    def _prologue(self, q, k, v, r, sources, positions, forward_batch):
        tokens = q.shape[0]
        k = self.k_sconv(
            k,
            positions,
            forward_batch,
            dynamic_input=None if self.is_local else sources.k,
        )
        v = self.v_sconv(
            v,
            positions,
            forward_batch,
            dynamic_input=None if self.is_local else sources.v,
        )
        tau = (
            compute_log_scaling_tau(
                positions, self.log_scaling_n_floor, self.log_scaling_alpha
            )
            if not self.is_local and self.log_scaling_n_floor is not None
            else None
        )
        q = self.q_l2_clip(
            q.reshape(tokens, self.num_tp_heads, self.head_dim), output_scale=tau
        )
        k = self.k_l2_clip(k.reshape(tokens, self.num_tp_kv_heads, self.head_dim))
        v = v.reshape(tokens, self.num_tp_kv_heads, self.head_dim)
        if self.v_norm is not None:
            v = self.v_norm(v)
        r = self.rel_l2_clip(
            r.reshape(tokens, self.num_tp_heads, self.d_rel), output_scale=tau
        )
        return q, k, v, r

    def _decode_prologue(
        self,
        q,
        k,
        v,
        r,
        sources,
        positions,
        forward_batch,
        padded,
        *,
        verify=False,
        shear=None,
        kv_pool=None,
    ):
        """_prologue and rel_logits_proj in one kernel; q and the rel bias come out
        padded when padded. With verify (MTP verify tokens), the K/V conv windows
        are saved instead of updating the conv cache; shear: see attention_prologue.
        kv_pool (k_buffer, v_buffer, loc) also stores K and V into the KV cache."""
        meta = self.k_sconv._conv_state(forward_batch)
        if self.is_local:
            k_weight, v_weight = self.k_sconv._weight_2d(), self.v_sconv._weight_2d()
            k_dynamic = v_dynamic = None
        else:
            k_weight, v_weight = self.k_sconv.static_w, self.v_sconv.static_w
            k_source, v_source = sources.k.to(k.dtype), sources.v.to(v.dtype)
            k_proj = self.k_sconv.weight_proj.to(k.dtype)
            v_proj = self.v_sconv.weight_proj.to(v.dtype)
            if (
                uses_k_groups(k_source, k_proj, partials=True)
                and k_source.shape[0] <= PAIRED_PARTIALS_MAX_TOKENS
                and k_source.stride() == v_source.stride()
                and k_proj.stride() == v_proj.stride()
            ):
                k_dynamic, v_dynamic = linear_k_group_partials_pair(
                    k_source, k_proj, v_source, v_proj
                )
            else:
                k_dynamic = linear(k_source, k_proj)
                v_dynamic = linear(v_source, v_proj)
        tau = not self.is_local and self.log_scaling_n_floor is not None
        group = self.num_tp_heads // self.num_tp_kv_heads
        return attention_prologue(
            q,
            k,
            v,
            r,
            self.num_tp_heads,
            self.num_tp_kv_heads,
            self.d_rel,
            self.padded_group if padded else group,
            k_weight,
            v_weight,
            self.k_sconv._sconv_cache(),
            self.v_sconv._sconv_cache(),
            meta.precomputed,
            self.q_l2_clip.scale,
            self.rel_l2_clip.scale,
            self.rel_logits_proj.proj,
            forward_batch.seq_lens,
            self.is_local,
            self.q_l2_clip.threshold,
            self.rel_l2_clip.threshold,
            self.q_l2_clip.eps,
            self.v_norm.eps,
            k_dynamic=k_dynamic,
            v_dynamic=v_dynamic,
            positions=positions if tau else None,
            tau_floor=self.log_scaling_n_floor,
            tau_alpha=self.log_scaling_alpha,
            track_mask=None if verify else forward_batch.mamba_track_mask,
            track_indices=None if verify else meta.track_cache_indices,
            shear=shear,
            verify_windows=(
                (
                    self.k_sconv._intermediate_window(),
                    self.v_sconv._intermediate_window(),
                )
                if verify
                else None
            ),
            verify_window_rows=(
                self.k_sconv.verify_scratch_rows(forward_batch) if verify else None
            ),
            kv_pool=kv_pool,
        )

    @torch.no_grad()
    def kvqr_to_canonical(self, tensor: torch.Tensor) -> torch.Tensor:
        """Permute rank-local [k, v, q, r, gate, sink(, pad)] rows to [q, k, v, ...]."""
        data = tensor.detach()
        q_lo = self.split_sizes[QKVR_SHARD_K] + self.split_sizes[QKVR_SHARD_V]
        q_w = self.split_sizes[QKVR_SHARD_Q]
        rest_lo = q_lo + q_w
        return torch.cat(
            [
                data.narrow(0, q_lo, q_w),
                data.narrow(0, 0, q_lo),
                data.narrow(0, rest_lo, data.shape[0] - rest_lo),
            ],
            dim=0,
        ).contiguous()

    @torch.no_grad()
    def canonical_to_kvqr(self, tensor: torch.Tensor) -> torch.Tensor:
        """Permute rank-local [q, k, v, r, gate, sink(, pad)] rows to [k, v, q, ...]."""
        data = tensor.detach()
        kv_w = self.split_sizes[QKVR_SHARD_K] + self.split_sizes[QKVR_SHARD_V]
        q_w = self.split_sizes[QKVR_SHARD_Q]
        rest_lo = q_w + kv_w
        return torch.cat(
            [
                data.narrow(0, q_w, kv_w),
                data.narrow(0, 0, q_w),
                data.narrow(0, rest_lo, data.shape[0] - rest_lo),
            ],
            dim=0,
        ).contiguous()

    def _split_qkvr(self, projected):
        k, v, q, r, gate, sinks = projected.split(self.split_sizes, dim=-1)[:6]
        return q, k, v, r, gate, sinks

    def _project_qkvr(self, x):
        projected, _ = self.kvqr(x)
        return self._split_qkvr(projected)

    def _can_use_qkvr_fast_path(self) -> bool:
        return not (
            type(self.kvqr) is not MergedColumnParallelLinear
            or type(self.kvqr.quant_method) is not UnquantizedLinearMethod
            or type(self.kvqr.weight.data) is not torch.Tensor
            or (
                self.kvqr.bias is not None
                and type(self.kvqr.bias.data) is not torch.Tensor
            )
            or self.kvqr.gather_output
            or self.kvqr.skip_bias_add
            or self.kvqr._forward_hooks
            or self.kvqr._forward_pre_hooks
            or nn.modules.module._global_forward_hooks
            or nn.modules.module._global_forward_pre_hooks
            or (get_forward().sp_active and self.tp_size > 1)
            or torch.compiler.is_compiling()
            or is_batch_invariant_mode_enabled()
            or get_exec().deterministic.enable_deterministic_inference
            or not get_bf16_gemm_backend().is_auto()
        )

    def _can_slice_qkvr_prefill(self, *, sources, weight, bias, v_lo, q_lo) -> bool:
        q, k, v = sources.q, sources.k, sources.v
        return (
            bias is None
            and q.is_cuda
            and q.ndim == 2
            and q.shape[0] >= SLICED_QKVR_MIN_TOKENS
            and k.shape == q.shape
            and v.shape == q.shape
            and weight.ndim == 2
            and 0 < q.shape[1] == weight.shape[1]
            and weight.shape[0] == sum(self.split_sizes)
            and 0 < v_lo < q_lo < weight.shape[0]
            and q.dtype == k.dtype == v.dtype == weight.dtype == torch.bfloat16
            and q.device == k.device == v.device == weight.device
            and all(
                t.stride(1) == 1 and t.stride(0) >= t.shape[1]
                for t in (q, k, v, weight)
            )
            and not (
                torch.is_grad_enabled()
                and (
                    q.requires_grad
                    or k.requires_grad
                    or v.requires_grad
                    or weight.requires_grad
                )
            )
            and not torch.is_autocast_enabled("cuda")
        )

    def _project_qkvr_3src_sliced(self, *, sources, weight, v_lo, q_lo):
        n = weight.shape[0]
        projected = sources.q.new_empty((sources.q.shape[0], n))
        for src, lo, hi in (
            (sources.k, 0, v_lo),
            (sources.v, v_lo, q_lo),
            (sources.q, q_lo, n),
        ):
            torch.mm(src, weight[lo:hi].t(), out=projected[:, lo:hi])
        return projected

    def _project_sources(self, sources, forward_mode=None):
        if (
            sources.q.shape[0] > 0
            and len({id(sources.q), id(sources.k), id(sources.v)}) == 3
            and type(self.kvqr) is MergedColumnParallelLinear
        ):
            if get_platform().is_sm120 and self._can_use_qkvr_fast_path():
                v_lo = self.split_sizes[QKVR_SHARD_K]
                q_lo = v_lo + self.split_sizes[QKVR_SHARD_V]
                weight = self.kvqr.weight
                bias = self.kvqr.bias
                if get_is_capture_mode() and (
                    forward_mode is None
                    or forward_mode.is_decode()
                    or forward_mode.is_target_verify()
                ):
                    from sglang.kernels.ops.gemm.sm12x_bf16_gemv import (
                        sm12x_bf16_gemv_3src,
                        use_sm12x_bf16_gemv_3src,
                    )

                    gemv_kwargs = dict(
                        xq=sources.q,
                        xk=sources.k,
                        xv=sources.v,
                        weight=weight,
                        k_lo=0,
                        v_lo=v_lo,
                        r_lo=q_lo,
                        bias=bias,
                    )
                    if use_sm12x_bf16_gemv_3src(**gemv_kwargs):
                        projected = sm12x_bf16_gemv_3src(
                            **gemv_kwargs, use_pdl=current_arch().is_sm(12, 0)
                        )
                        return self._split_qkvr(projected)
                if self._can_slice_qkvr_prefill(
                    sources=sources,
                    weight=weight,
                    bias=bias,
                    v_lo=v_lo,
                    q_lo=q_lo,
                ):
                    projected = self._project_qkvr_3src_sliced(
                        sources=sources,
                        weight=weight,
                        v_lo=v_lo,
                        q_lo=q_lo,
                    )
                    return self._split_qkvr(projected)
            q_proj, k_proj, v_proj = (
                self._split_qkvr(projected)
                for projected in self.kvqr(_stacked(sources))[0].chunk(3)
            )
            q, _, _, r, gate, sinks = q_proj
            return q, k_proj[1], v_proj[2], r, gate, sinks
        q_proj = self._project_qkvr(sources.q)
        k_proj = q_proj if sources.k is sources.q else self._project_qkvr(sources.k)
        v_proj = (
            q_proj
            if sources.v is sources.q
            else k_proj
            if sources.v is sources.k
            else self._project_qkvr(sources.v)
        )
        q, _, _, r, gate, sinks = q_proj
        return q, k_proj[1], v_proj[2], r, gate, sinks

    def forward(self, hidden_states, positions, forward_batch, *, pass_idx=0):
        index = self.pass_attn_index[pass_idx]
        attn = self.attn[index] if isinstance(self.attn, nn.ModuleList) else self.attn
        attn_padded = None if self.attn_padded is None else self.attn_padded[index]
        conv_layer_id = self.conv_layer_ids[pass_idx]
        with (
            self.k_sconv.state_layer_override(conv_layer_id),
            self.v_sconv.state_layer_override(conv_layer_id),
        ):
            return self._forward(
                hidden_states,
                positions,
                forward_batch,
                attn=attn,
                attn_padded=attn_padded,
            )

    def _try_split_prefill(self, attn, q, k, v, rel_bias, batch):
        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionBackend,
        )
        from sglang.srt.layers.attention.graph_utils import padded_extend_real_tokens
        from sglang.srt.mem_cache.layout.paged_view import paged_view
        from sglang.srt.mem_cache.memory_pool import KVWriteLoc
        from sglang.srt.model_executor.runner_utils.prefill_graph import (
            is_in_full_prefill_graph,
            is_in_prefill_graph_scope,
        )

        backend = get_attn_backend().resolve(batch.forward_mode)
        if (
            not isinstance(backend, FlashAttentionBackend)
            or backend.fa_impl_ver != 4
            or backend.page_size != 128
            or (is_in_prefill_graph_scope() and not is_in_full_prefill_graph())
            or padded_extend_real_tokens(q.shape[0], batch) is not None
            or is_batch_invariant_mode_enabled()
            or get_exec().deterministic.enable_deterministic_inference
        ):
            return None

        # Use the same eligibility contract as the fused KV writers. This
        # excludes sharded, translated, CP, and non-BF16 caches before any write.
        buffers = backend.get_fused_kv_write_buffers(attn, batch)
        if buffers is None:
            return None
        k_buffer, v_buffer, _ = buffers

        from sglang.kernels.ops.attention.inkling2_rel_prefill_sm120 import (
            split_rel_prefill,
        )

        meta = backend.forward_metadata
        # Both calls read the same global pages. Write the current chunk once.
        backend.kv_layers.layer(attn.layer_id).store(
            attn, KVWriteLoc.for_layer(batch, attn), k, v, attn.k_scale, attn.v_scale
        )
        return split_rel_prefill(
            q,
            paged_view(k_buffer, backend.page_size),
            paged_view(v_buffer, backend.page_size),
            rel_bias,
            page_table=meta.page_table,
            cache_seqlens=meta.cache_seqlens_int32,
            cu_seqlens_q=meta.cu_seqlens_q,
            max_seqlen_q=meta.max_seq_len_q,
            softmax_scale=attn.scaling,
        )

    def _forward(self, hidden_states, positions, forward_batch, *, attn, attn_padded):
        assert serving_attention_backend(forward_batch) == (
            "triton" if self.hip else "fa4"
        ), "Inkling2 requires FA4 attention (Triton on ROCm)"
        mxfp8 = get_model().kv_cache_dtype == "mxfp8"
        fa4_mxfp8 = mxfp8 and not mxfp8_kv_via_bf16(platform=get_platform())
        sources = (
            AttentionSources(hidden_states, hidden_states, hidden_states)
            if isinstance(hidden_states, torch.Tensor)
            else hidden_states
        )
        mode = forward_batch.forward_mode
        q, k, v, r, gate, sinks = self._project_sources(sources, mode)
        tokens = q.shape[0]
        if self.hip:
            from sglang.srt.models.inkling_common.inkling2_attn_hip import forward

            return forward(
                self, attn, q, k, v, r, gate, sinks, sources, positions, forward_batch
            )
        verify = mode.is_target_verify()
        compact = (
            not fa4_mxfp8
            and self.fused_decode_prologue
            and (
                mode.is_decode()
                or verify
                and (
                    get_platform().is_sm90
                    or mxfp8
                    or envs.SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL.get()
                    and tokens <= VERIFY_REL_BIAS_MAX_TOKENS
                )
            )
        )
        padded = (
            attn_padded is not None
            and not compact
            and (get_platform().is_sm90 or tokens >= PADDED_DECODE_MIN_TOKENS)
            and (mode.is_decode() or verify)
        )
        presheared = False
        if compact:
            q, k, v, rel_bias = self._decode_prologue(
                q, k, v, r, sources, positions, forward_batch, False, verify=verify
            )
        elif padded and verify and self.fused_decode_prologue:
            fa_meta = get_attn_backend().forward_metadata
            # The MXFP8 score modifier consumes the unsheared relative-bias row;
            # SM120 FA4 tiles differ from the 128-row preshear layout, so it shears.
            presheared = (
                not mxfp8
                and not get_platform().is_sm90
                and not get_platform().is_sm120
                and fa_meta.swa_spec_metadata is None
                and fa_meta.max_seq_len_q * self.padded_group <= 128
            )
            shear = (
                (
                    fa_meta.cache_seqlens_int32,
                    attn.sliding_window_size if self.is_local else None,
                )
                if presheared
                else None
            )
            q, k, v, rel_bias = self._decode_prologue(
                q,
                k,
                v,
                r,
                sources,
                positions,
                forward_batch,
                True,
                verify=True,
                shear=shear,
            )
        else:
            q, k, v, r = self._prologue(q, k, v, r, sources, positions, forward_batch)
            rel_bias = self.rel_logits_proj(r)
            if padded:
                q, rel_bias = self._pad_heads(q), self._pad_heads(rel_bias)
        bias_kwargs = {"rel_bias_presheared": True} if presheared else {}
        output_dtype = q.dtype
        if fa4_mxfp8:
            from sglang.kernels.ops.quantization.mxfp8_quant import to_mxfp8

            quantized_q = to_mxfp8(q.reshape(tokens, -1, self.head_dim))
            q = quantized_q.data
            # MXFP8 dequant buffers leave no room for shared-memory bias staging.
            attention_kwargs = dict(
                score_mod=get_inkling_relative_attention_score_mod(self.rel_extent),
                aux_tensors=[rel_bias],
                q_descale=quantized_q.scale.view(torch.float8_e8m0fnu),
            )
        else:
            attention_kwargs = dict(rel_bias=rel_bias, **bias_kwargs)
        split = None
        if (
            not self.is_local
            and tokens >= SPLIT_PREFILL_MIN_TOKENS
            and get_platform().is_sm120
            and mode == ForwardMode.EXTEND
            and not mxfp8
            and self.tp_size == 1
            and self.head_dim == 128
            and self.rel_extent == 1024
            and q.dtype == torch.bfloat16
            and not torch.compiler.is_compiling()
        ):
            split = self._try_split_prefill(attn, q, k, v, rel_bias, forward_batch)
        if split is not None:
            output, lse = split
            head_groups = None
        elif compact:
            output = attn(
                q,
                k,
                v,
                forward_batch,
                rel_bias=rel_bias,
                rel_bias_compact_decode=True,
                rel_bias_decode_epilogue=partial(
                    combine_gate_sink, gate=gate, sinks=sinks
                ),
            )
        elif padded:
            if self.verify_wave_splits:
                num_splits = 1
                if verify and (not self.is_local or forward_batch.batch_size == 1):
                    num_splits = wave_fill_splits(
                        forward_batch.batch_size
                        * self.num_tp_kv_heads
                        * -(
                            -tokens
                            * self.padded_group
                            // (128 * forward_batch.batch_size)
                        ),
                        get_device_core_count(q.device.index),
                        self.verify_max_splits,
                    )
                attn_padded.num_splits = num_splits
            output, lse = attn_padded(
                q,
                k,
                v,
                forward_batch,
                return_lse=True,
                **attention_kwargs,
            )
            head_groups = (self.num_tp_heads // self.num_tp_kv_heads, self.padded_group)
        else:
            output, lse = attn(
                q,
                k,
                v,
                forward_batch,
                return_lse=True,
                **attention_kwargs,
            )
            head_groups = None
        if not compact:
            output = gate_sink(
                output.reshape(tokens, -1),
                gate,
                lse,
                sinks,
                output_dtype=output_dtype,
                head_groups=head_groups,
            )
        parallel = get_parallel()
        multicast = parallel.moe_ep_size > 1
        if self.group_all_reduce or (
            multicast
            and (mode.is_decode() or verify)
            and envs.SGLANG_OPT_INKLING2_ATTN_PUSH_ALL_REDUCE.get()
        ):
            output, _ = self.wo_ud(output)
            return parallel.attn_tp_group.all_reduce(output)
        buffer = (
            oneshot_all_reduce_input(
                parallel.attn_tp_group, tokens, self.hidden_size, output.dtype
            )
            if multicast
            else None
        )
        if buffer is not None:
            self.wo_ud(output, output_tensor=buffer)
            return oneshot_all_reduce(buffer, parallel.attn_tp_group)
        output, _ = self.wo_ud(output)
        return all_reduce(output, parallel.attn_tp_group, multicast=multicast)
