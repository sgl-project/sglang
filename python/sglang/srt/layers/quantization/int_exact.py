"""Integer-exact inference (quantization="int_exact").

Every large sum is an exact integer sum and every other operation a fixed sequence of
correctly rounded IEEE operations, so a model's output depends only on its weights and the
prompt: not on the batch, chunked prefill, prefix caching, kernel tiling or the device.

- Linear layers: weights quantized once at load to int8 per output channel (scale =
  amax / 127 by true division, round half to even); each activation row quantized the same
  way at run time; an exact int32 GEMM; dequantization ((acc * s_x) * s_w) in fp32.
- RMSNorm, SiLU-and-mul, RoPE, QK-norm + RoPE and the sampler take exact forms
  (sglang.kernels: portable exp / rsqrt, fixed reduction trees, a CPU-built RoPE table).
- Attention: the int_exact attention backend (--attention-backend int_exact).

Covered here: dense decoder models at tensor-parallel size 1.
"""

from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.nn.parameter import Parameter

from sglang.kernels.ops.activation.int_exact_silu_and_mul import int_exact_silu_and_mul
from sglang.kernels.ops.attention.int_exact_rope import (
    int_exact_qk_norm_rope,
    int_exact_rope,
    int_exact_rope_torch,
)
from sglang.kernels.ops.gemm.int_exact_gemm import (
    int_exact_gemm,
    split_k_workspace_numel,
)
from sglang.kernels.ops.layernorm.int_exact_rmsnorm import int_exact_rmsnorm
from sglang.kernels.ops.quantization.int_exact_quant import int_exact_quant8
from sglang.kernels.ops.sampling.int_exact_sampling import (
    greedy_rows,
    int_exact_argmax,
    int_exact_log_softmax,
    int_exact_sample,
)
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.base_config import (
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.utils.common import set_weight_attrs

# Hidden-size norms feed int_exact linear layers, so their codes come out of the same
# kernel; head-size QK-norms (at most 256 wide) feed none.
_NORM_CODES_MIN_WIDTH = 257

# --- int8 codes handed from a producer (norm, activation) to the next linear layer ---


def _remember_codes(y: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> None:
    # Stale once y is changed in place: the version counter tells. Inference tensors keep
    # no version counter; the next layer quantizes them again (the same bits).
    if y.is_inference():
        return
    y._int_exact_codes = (codes, scales, y._version)


def _codes_of(x: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if x.is_inference():
        return None
    codes = x.__dict__.get("_int_exact_codes")
    if codes is not None and codes[2] == x._version:
        return codes[0], codes[1]
    return None


# --- weights and the linear method ---


def quantize_weight(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """[N, K] weight -> (int8 codes [N, K], fp32 scales [N]) per output channel, the same
    on every device: scale = amax / 127 by true division, codes rounded half to even."""
    wf = w.to(torch.float32)
    tiny = torch.finfo(torch.float32).tiny
    wf = torch.where(wf.abs() < tiny, torch.zeros_like(wf), wf)
    amax = wf.abs().amax(dim=1)
    s = torch.where(
        amax > 0, torch.div(amax, torch.full_like(amax, 127.0)), torch.ones_like(amax)
    ).clamp(min=tiny)
    q = torch.clamp(torch.round(torch.div(wf, s.unsqueeze(1))), -127.0, 127.0)
    return q.to(torch.int8).contiguous(), s


class _GemmWorkspaces:
    """One model's split-K workspace per device (each call writes every partial it reads).
    Grown only at weight loading, before any CUDA graph is captured."""

    def __init__(self):
        self._by_device: Dict[torch.device, torch.Tensor] = {}

    def reserve(self, device: torch.device, n: int) -> None:
        split = self._by_device.get(device)
        if split is None or split.numel() < split_k_workspace_numel(n):
            self._by_device[device] = torch.empty(
                split_k_workspace_numel(n), dtype=torch.int32, device=device
            )

    def get(self, device: torch.device) -> Optional[torch.Tensor]:
        return self._by_device.get(device)


class IntExactConfig(QuantizationConfig):
    """Re-encodes a bf16 / fp16 checkpoint at load; the KV cache holds int8 codes."""

    def __init__(self):
        super().__init__()
        # A one-byte KV pool (FP8 under --kv-cache-dtype auto): the attention backend keeps
        # its int8 codes in that storage. Nothing is ever written to the pool as FP8.
        self.kv_cache_quant_algo = "FP8"
        self._gemm_workspaces = _GemmWorkspaces()

    def get_name(self) -> str:
        return "int_exact"

    def get_supported_act_dtypes(self) -> List[torch.dtype]:
        return [torch.bfloat16, torch.float16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames() -> List[str]:
        return []

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "IntExactConfig":
        return cls()

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

        if isinstance(layer, LinearBase):
            return IntExactLinearMethod(
                fp32_out=False, workspaces=self._gemm_workspaces
            )
        if isinstance(layer, ParallelLMHead):
            # logits stay fp32
            return IntExactLinearMethod(fp32_out=True, workspaces=self._gemm_workspaces)
        if isinstance(layer, FusedMoE):
            # Without a method it would run the bf16 fused MoE, whose tiling follows the batch.
            raise NotImplementedError(f"int_exact: mixture-of-experts layer {prefix}")
        return None

    def get_scaled_act_names(self) -> List[str]:
        return []


class IntExactLinearMethod(LinearMethodBase):
    def __init__(self, fp32_out: bool, workspaces: _GemmWorkspaces):
        self.fp32_out = fp32_out
        self.workspaces = workspaces

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        weight = Parameter(
            torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from sglang.srt.layers.linear import RowParallelLinear

        if (
            isinstance(layer, RowParallelLinear)
            and layer.tp_group is not None
            and layer.tp_group.world_size > 1
        ):
            # A K shard needs the whole row's scales and an exact join of the partial
            # sums: not covered yet.
            raise NotImplementedError(
                "int_exact: row-parallel layers under tensor parallelism"
            )
        # [N, K]: decode GEMMs read each output channel's weights in one run.
        q, s = quantize_weight(layer.weight.data)
        layer.weight = Parameter(q, requires_grad=False)
        layer.weight_scale = Parameter(s, requires_grad=False)
        # Online updates would write float weights over the int8 codes; the weight
        # updater refuses every update path while a module carries this.
        layer._derived_weight_cache_error = (
            "Online weight updates are not supported with --quantization int_exact: "
            "the weights are stored as int8 codes with per-channel scales."
        )
        self.workspaces.reserve(q.device, q.shape[0])

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        codes = _codes_of(x)
        xq, sx = codes if codes is not None else int_exact_quant8(x)
        split = self.workspaces.get(x.device)
        y = int_exact_gemm(
            xq,
            sx,
            layer.weight,
            layer.weight_scale,
            out_dtype=torch.float32 if self.fp32_out else x.dtype,
            bias=bias,
            split_workspace=split,
        )
        return y.view(*x.shape[:-1], layer.weight.shape[0])


def _listed(value: Any) -> List[Any]:
    """A per-request field as a list (a batch request gives one entry per prompt)."""
    return value if isinstance(value, list) else [value]


def _penalized(params: Dict[str, Any]) -> bool:
    return (
        (params.get("frequency_penalty") or 0.0) != 0.0
        or (params.get("presence_penalty") or 0.0) != 0.0
        or (params.get("repetition_penalty") or 1.0) != 1.0
    )


def request_problem(
    return_sampling_mask: Any,
    sampling_params: Any,
    *,
    watermark: Any = None,
    top_logprobs_num: Any = None,
    token_ids_logprob: Any = None,
) -> Optional[str]:
    """Why int_exact cannot serve a request, or None: options outside the exact sampler and
    log-softmax, which would run their rows (or the whole batch) in float."""
    if any(m is True for m in _listed(return_sampling_mask)):
        return "return_sampling_mask"
    params = [p for p in _listed(sampling_params) if isinstance(p, dict)]
    if watermark is not None or any(p.get("watermark") is not None for p in params):
        return "watermark"
    if any(_penalized(p) for p in params):
        return "frequency / presence / repetition penalties"
    if any((p.get("beam_width") or 1) > 1 for p in params):
        return "beam search"
    scored = any((n or 0) > 0 for n in _listed(top_logprobs_num)) or bool(
        token_ids_logprob
    )
    if scored and any(p.get("max_new_tokens") == 0 for p in params):
        return "top / token-id logprobs with max_new_tokens=0 (the scoring path)"
    return None


# --- exact forwards of RMSNorm, SiluAndMul and RotaryEmbedding ---


def check_rmsnorm(norm: torch.nn.Module) -> None:
    """Refuse RMSNorm variants the exact kernel does not implement."""
    from sglang.srt.layers.layernorm import RMSNorm

    if (
        type(norm) is not RMSNorm
        or not norm.has_weight
        or norm.variance_size_override is not None
        or norm.cast_x_before_out_mul
        or norm.fp32_residual
        or norm.override_orig_dtype is not None
    ):
        raise NotImplementedError(f"int_exact: this RMSNorm variant ({norm})")


def rmsnorm_forward(
    norm: torch.nn.Module,
    x: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    post_residual_addition: Optional[torch.Tensor] = None,
    quant_linear: Optional[torch.nn.Module] = None,
):
    if post_residual_addition is not None or quant_linear is not None:
        raise NotImplementedError("int_exact: RMSNorm with a post-residual addend")
    y, new_residual, codes, scales = int_exact_rmsnorm(
        x,
        norm.weight.data,
        norm.variance_epsilon,
        residual=residual,
        quant=x.shape[-1] >= _NORM_CODES_MIN_WIDTH,
    )
    if codes is not None:
        _remember_codes(y, codes, scales)
    return y if residual is None else (y, new_residual)


def silu_and_mul_forward(op: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    a, codes, scales = int_exact_silu_and_mul(x, quant=True)
    if codes is not None:
        _remember_codes(a, codes, scales)
    return a


class _CacheProxy:
    """Stands in for a rotary embedding with its own cos_sin_cache: reads everything else
    from the module, so the class's _ensure_cos_sin_cache_length extends a CPU table
    without touching the module."""

    def __init__(self, module, cache):
        object.__setattr__(self, "_module", module)
        object.__setattr__(self, "cos_sin_cache", cache)

    def __getattr__(self, name):
        return getattr(self._module, name)


def _plain_rope_table(rope: torch.nn.Module) -> torch.Tensor:
    """The plain RoPE table in float64, rounded once to fp32: the same bits with every torch
    build (fp32 CPU pow / cos / sin differ between builds in ~13% of Qwen3-8B's entries)."""
    n = rope.cos_sin_cache.shape[0]
    inv_freq = 1.0 / (
        float(rope.base)
        ** (torch.arange(0, rope.rotary_dim, 2, dtype=torch.float64) / rope.rotary_dim)
    )
    t = torch.arange(rope.position_start, rope.position_start + n, dtype=torch.float64)
    freqs = t[:, None] * inv_freq[None, :]
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(torch.float32)


def _build_cos_sin_table(rope: torch.nn.Module) -> torch.Tensor:
    """The fp32 cos / sin table, computed on the CPU so it is the same on every device
    (SGLang's cache is built with the device's pow / cos). Scaled variants (subclasses) use
    their own fp32 formula, which follows the torch build's CPU math."""
    from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding

    if type(rope) is RotaryEmbedding:
        return _plain_rope_table(rope)
    own_device = "device" in rope.__dict__
    saved = rope.__dict__.get("device")
    try:
        if own_device:
            rope.device = "cpu"
        with torch.device("cpu"):
            tab = rope._compute_cos_sin_cache().to(torch.float32)
            n = rope.cos_sin_cache.shape[0]
            if tab.shape[0] < n:  # SGLang extended its cache: the class's own extension
                proxy = _CacheProxy(rope, tab)
                type(rope)._ensure_cos_sin_cache_length(proxy, n - 1)
                tab = proxy.cos_sin_cache.to(torch.float32)
    finally:
        if own_device:
            rope.device = saved
    if (
        tab.device.type != "cpu"
        or tab.shape[-1] != rope.rotary_dim
        or tab.shape[0] < rope.cos_sin_cache.shape[0]
    ):
        raise RuntimeError(
            f"int_exact: no CPU cos / sin table for {type(rope).__name__}"
        )
    return tab


def cos_sin_table(rope: torch.nn.Module, device: torch.device) -> torch.Tensor:
    """The rotary embedding's exact table on device, (re)built when SGLang has grown its
    cache past it."""
    tab = rope.int_exact_cos_sin
    if tab is None or tab.shape[0] < rope.cos_sin_cache.shape[0]:
        if tab is not None:
            rope.int_exact_retired_tables = rope.int_exact_retired_tables + (tab,)
        tab = rope.int_exact_cos_sin = _build_cos_sin_table(rope).to(device)
    return tab


def rope_forward(
    rope: torch.nn.Module,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    offsets: Optional[torch.Tensor] = None,
    fused_set_kv_buffer_arg=None,
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if fused_set_kv_buffer_arg is not None:
        raise NotImplementedError("int_exact: RoPE fused with the KV-cache write")
    if offsets is not None:
        positions = positions + offsets
    positions = positions.flatten()
    shape = dict(
        head_size=rope.head_size,
        rotary_dim=rope.rotary_dim,
        is_neox_style=rope.is_neox_style,
    )
    table = cos_sin_table(rope, positions.device)
    out = int_exact_rope(positions, query, key, table, **shape)
    if out is None:
        out = int_exact_rope_torch(positions, query, key, table, **shape)
    return out


def can_fuse_qk_norm_rope(
    q_norm, k_norm, rotary_emb, positions, q, k, head_dim
) -> bool:
    """Whether int_exact_qk_norm_rope takes this QK-norm + RoPE (else the exact norm and
    RoPE apart, which give the same bits)."""
    from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding

    return (
        type(rotary_emb) is RotaryEmbedding
        and rotary_emb.is_neox_style
        and rotary_emb.rotary_dim == rotary_emb.head_size == head_dim
        and head_dim >= 4
        and head_dim & (head_dim - 1) == 0
        and positions.dim() == 1
        and q.dim() == 2
        and k.dim() == 2
        and q.stride(-1) == 1
        and k.stride(-1) == 1
    )


def qk_norm_rope(q, k, q_norm, k_norm, rotary_emb, positions, head_dim):
    """Exact QK-norm + RoPE of q and k, one kernel each."""
    table = cos_sin_table(rotary_emb, positions.device)
    q = int_exact_qk_norm_rope(
        q, q_norm.weight.data, q_norm.variance_epsilon, table, positions, head_dim
    )
    k = int_exact_qk_norm_rope(
        k, k_norm.weight.data, k_norm.variance_epsilon, table, positions, head_dim
    )
    return q, k


def pin_exact_forward(op: torch.nn.Module, forward) -> None:
    """Route a fused op's forward to its exact form (BaseFusedOp honors a pinned
    _forward_method, as for force_native)."""
    op._forward_method = partial(forward, op)
    op.int_exact = True


# --- sampling ---


# Arbitrary; about 20 MB per float64 temporary at a 150k vocabulary.
_SAMPLER_ROWS = 16


def sampler_forward(
    sampler: torch.nn.Module,
    logits_output,
    sampling_info,
    return_logprob: bool,
    top_logprobs_nums: List[int],
    token_ids_logprobs: List[List[int]],
    positions: torch.Tensor,
) -> torch.Tensor:
    """Sampler.forward with the device-independent sampler and log-softmax."""
    logits = logits_output.next_token_logits
    B = logits.shape[0]
    ids = torch.empty((B,), dtype=torch.int64, device=logits.device)
    greedy = sampling_info.facts.all_greedy
    seeds = sampling_info.sampling_seeds
    # Row blocks keep the float64 / int64 temporaries small; rows are independent.
    for i in range(0, B, _SAMPLER_ROWS):
        rows = slice(i, i + _SAMPLER_ROWS)
        if greedy:
            ids[rows] = int_exact_argmax(logits[rows])
        else:
            ids[rows] = int_exact_sample(
                logits[rows],
                sampling_info.temperatures[rows],
                sampling_info.top_ks[rows],
                sampling_info.top_ps[rows],
                sampling_info.min_ps[rows],
                seeds if seeds is None else seeds[rows],
                positions[rows],
            )
    if return_logprob:
        logprobs = torch.empty(logits.shape, dtype=torch.float32, device=logits.device)
        for i in range(0, B, _SAMPLER_ROWS):
            rows = slice(i, i + _SAMPLER_ROWS)
            temperatures = None
            # greedy rows report unscaled logprobs, as an all-greedy batch does; with
            # SGLANG_RETURN_ORIGINAL_LOGPROB every row does, as in the float sampler
            if not greedy and not envs.SGLANG_RETURN_ORIGINAL_LOGPROB.get():
                t = sampling_info.temperatures[rows]
                temperatures = torch.where(
                    greedy_rows(sampling_info.top_ks[rows]).reshape(t.shape),
                    torch.ones_like(t),
                    t,
                )
            logprobs[rows] = int_exact_log_softmax(logits[rows], temperatures)
        sampler.output_logprob_processor.compute_logprobs(
            logprobs, top_logprobs_nums, token_ids_logprobs, ids
        ).write_output_to(logits_output)
    sampler._sync_token_ids_across_tp(ids, sampling_info)
    return ids
