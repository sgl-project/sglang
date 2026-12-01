"""Model-aware FLOP and HBM-byte estimate for ``--enable-mfu-metrics``.

The default estimator in ``metrics_reporter.py`` assumes dense multi-head
attention, a dense ``intermediate_size`` MLP and weights in the model dtype that
are read once per token. MoE and MLA models with quantized weights are far off
under those assumptions. This estimator is built from the HF config and the
quant config instead, and counts per GPU and per forward:

* MoE: the top-k routed experts plus the shared experts for FLOPs, and the
  distinct routed experts that the step's tokens touch for weight bytes;
* MLA (q / kv LoRA ranks), DeepSeek-V4 attention (q LoRA, grouped o LoRA, a
  single KV head) and sparse attention (sliding window plus index top-k keys);
* weight bytes from the quant config: FP8 with its block scales, MXFP4 / NVFP4
  with theirs;
* weights read once per forward, not once per token;
* every token a speculative-decoding verify step runs.

FLOPs are model FLOPs (MLA in its non-absorbed form), the usual MFU definition.
Not counted: the speculative draft model, router gates, norms and the sparse
attention indexer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

_FP8_QUANT_METHODS = ("fp8", "fbgemm_fp8", "w8a8_fp8", "modelopt_fp8")
_MXFP4_BYTES = 0.5 + 1.0 / 32  # E2M1 values plus one E8M0 scale per 32
_NVFP4_BYTES = 0.5 + 1.0 / 16  # E2M1 values plus one FP8 scale per 16


def _get(config: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        value = getattr(config, name, None)
        if value is not None:
            return value
    return default


def weight_bytes_per_param(
    quant_config: Optional[dict], dtype_bytes: float, fp4_experts: bool = False
) -> Tuple[float, float]:
    """Bytes per parameter of (dense linear weights, routed expert weights)."""
    quant_config = quant_config or {}
    method = str(quant_config.get("quant_method") or "").lower()
    linear = dtype_bytes
    if method in _FP8_QUANT_METHODS:
        linear = 1.0
        block = quant_config.get("weight_block_size")
        if block:
            scale_bytes = 1.0 if quant_config.get("scale_fmt") == "ue8m0" else 4.0
            linear += scale_bytes / (block[0] * block[1])
    elif method == "modelopt_fp4":
        linear = _NVFP4_BYTES
    expert = linear
    expert_dtype = str(quant_config.get("expert_dtype") or "").lower()
    if fp4_experts or method == "mxfp4" or expert_dtype in ("fp4", "mxfp4"):
        expert = _MXFP4_BYTES
    return linear, expert


@dataclass(frozen=True)
class ModelPerfEstimator:
    """Per-GPU FLOPs and HBM bytes of one forward. See the module docstring."""

    # Attention projections plus the active MLP / experts, per token.
    linear_flops_per_token: float
    # LM head, per token that produces logits.
    lm_head_flops_per_token: float
    # QK^T and AV of one query-key pair, summed over layers.
    attn_flops_per_pair: float
    # Keys one query attends to at most (sparse attention), or None.
    max_keys_per_query: Optional[int]
    # Sparse attention selects keys per query, so each query reads its own.
    sparse_attention: bool
    # Weights every forward reads: attention, shared experts, dense MLPs, LM head.
    dense_weight_bytes: float
    # One routed expert, summed over MoE layers.
    expert_weight_bytes: float
    num_experts: int
    top_k: int
    # KV cache of one token, summed over layers.
    kv_bytes_per_token: float
    # Residual-stream activations one token reads (and writes), all layers.
    act_bytes_per_token: float

    @classmethod
    def from_hf_config(
        cls,
        config: Any,
        quant_config: Optional[dict],
        tp_size: int,
        dtype_bytes: float = 2.0,
        kv_cache_bytes: Optional[float] = None,
        fp4_experts: bool = False,
    ) -> Optional[ModelPerfEstimator]:
        """Build from an HF text config, or return None for a model without MoE
        or low-rank attention (the default estimator covers those)."""
        num_experts = int(
            _get(config, "n_routed_experts", "num_experts", "num_local_experts") or 0
        )
        top_k = int(_get(config, "num_experts_per_tok", default=0) or 0)
        is_moe = num_experts > 0 and top_k > 0
        kv_lora_rank = _get(config, "kv_lora_rank")
        o_lora_rank = _get(config, "o_lora_rank")
        if not (is_moe or kv_lora_rank or o_lora_rank):
            return None

        tp = float(tp_size)
        if kv_cache_bytes is None:
            kv_cache_bytes = dtype_bytes
        h = config.hidden_size
        num_layers = config.num_hidden_layers
        num_heads = config.num_attention_heads
        num_kv_heads = _get(config, "num_key_value_heads", default=num_heads)
        # KV heads are split over TP ranks; a single KV head or latent is not.
        kv_heads_per_gpu = max(num_kv_heads / tp, 1.0)
        q_lora_rank = _get(config, "q_lora_rank")
        max_keys = None
        index_topk = _get(config, "index_topk")

        if o_lora_rank:
            # DeepSeek-V4: q LoRA, one shared K=V head, grouped o LoRA. Sparse:
            # each query sees the sliding window plus the index top-k blocks.
            head_dim = config.head_dim
            qk_dim = v_dim = head_dim
            attn_params = (
                (h * q_lora_rank + q_lora_rank * num_heads * head_dim)
                + h * num_kv_heads * head_dim
                + num_heads * head_dim * o_lora_rank
                + config.o_groups * o_lora_rank * h
            )
            kv_per_layer = kv_heads_per_gpu * head_dim * kv_cache_bytes
            if index_topk:
                max_keys = int(index_topk) + int(
                    _get(config, "sliding_window", "window_size", default=0)
                )
        elif kv_lora_rank:
            # MLA (DeepSeek-V2/V3): compressed latent KV, one per token.
            rope = config.qk_rope_head_dim
            nope = config.qk_nope_head_dim
            v_dim = config.v_head_dim
            qk_dim = nope + rope
            q_params = (
                h * q_lora_rank + q_lora_rank * num_heads * qk_dim
                if q_lora_rank
                else h * num_heads * qk_dim
            )
            attn_params = (
                q_params
                + h * (kv_lora_rank + rope)
                + kv_lora_rank * num_heads * (nope + v_dim)
                + num_heads * v_dim * h
            )
            kv_per_layer = (kv_lora_rank + rope) * kv_cache_bytes
            if index_topk:
                max_keys = int(index_topk)
        else:
            head_dim = _get(config, "head_dim") or h // num_heads
            qk_dim = v_dim = head_dim
            attn_params = (
                h * head_dim * (num_heads + 2 * num_kv_heads) + num_heads * head_dim * h
            )
            kv_per_layer = 2 * kv_heads_per_gpu * head_dim * kv_cache_bytes

        num_moe_layers = 0
        expert_params = shared_params = 0
        if is_moe:
            if o_lora_rank:
                num_moe_layers = num_layers  # V4 runs MoE in every layer
            else:
                first_dense = _get(config, "first_k_dense_replace", default=0)
                freq = _get(config, "moe_layer_freq", default=1)
                num_moe_layers = sum(
                    1 for i in range(num_layers) if i >= first_dense and i % freq == 0
                )
            moe_inter = _get(config, "moe_intermediate_size", "intermediate_size")
            expert_params = 3 * h * moe_inter
            if _get(config, "n_shared_experts"):
                shared_params = config.n_shared_experts * expert_params
            elif _get(config, "shared_expert_intermediate_size"):
                shared_params = 3 * h * config.shared_expert_intermediate_size
        num_dense_layers = num_layers - num_moe_layers
        dense_mlp_params = (
            3 * h * _get(config, "intermediate_size", default=0)
            if num_dense_layers
            else 0
        )

        linear_bytes, expert_bytes = weight_bytes_per_param(
            quant_config, dtype_bytes, fp4_experts
        )
        lm_head_params = config.vocab_size * h
        linear_params = (
            num_layers * attn_params
            + num_moe_layers * shared_params
            + num_dense_layers * dense_mlp_params
        )
        active_params = linear_params + num_moe_layers * top_k * expert_params
        residual_width = h * _get(config, "hc_mult", default=1)

        return cls(
            linear_flops_per_token=2.0 * active_params / tp,
            lm_head_flops_per_token=2.0 * lm_head_params / tp,
            attn_flops_per_pair=2.0 * (qk_dim + v_dim) * num_heads * num_layers / tp,
            max_keys_per_query=max_keys,
            sparse_attention=max_keys is not None,
            dense_weight_bytes=(
                linear_params * linear_bytes + lm_head_params * dtype_bytes
            )
            / tp,
            expert_weight_bytes=num_moe_layers * expert_params * expert_bytes / tp,
            num_experts=num_experts if is_moe else 0,
            top_k=top_k if is_moe else 0,
            kv_bytes_per_token=num_layers * kv_per_layer,
            act_bytes_per_token=2.0 * num_layers * residual_width * dtype_bytes,
        )

    def distinct_experts(self, num_tokens: int) -> float:
        """Expected distinct routed experts per layer for ``num_tokens`` tokens,
        with independent routing (an upper bound: real routing is correlated)."""
        if self.num_experts == 0:
            return 0.0
        return self.num_experts * (
            1.0 - (1.0 - self.top_k / self.num_experts) ** num_tokens
        )

    def _keys(self, context_len: int) -> int:
        if self.max_keys_per_query is None:
            return context_len
        return min(context_len, self.max_keys_per_query)

    def _attention_pairs(self, prefix_len: int, extend_len: int) -> int:
        """Query-key pairs of a causal chunk: query i (1-based) sees
        prefix_len + i keys, capped at max_keys_per_query."""
        cap = self.max_keys_per_query
        if cap is None or prefix_len + extend_len <= cap:
            return extend_len * prefix_len + extend_len * (extend_len + 1) // 2
        below = min(extend_len, max(0, cap - prefix_len))
        return (
            below * prefix_len + below * (below + 1) // 2 + (extend_len - below) * cap
        )

    def _weight_bytes(self, num_tokens: int) -> float:
        return (
            self.dense_weight_bytes
            + self.distinct_experts(num_tokens) * self.expert_weight_bytes
        )

    def estimate_prefill(
        self, extend_lens: Sequence[int], prefix_lens: Sequence[int]
    ) -> Tuple[float, float, float]:
        tokens = sum(extend_lens)
        if tokens <= 0:
            return 0.0, 0.0, 0.0
        pairs = sum(
            self._attention_pairs(p, e)
            for p, e in zip(prefix_lens, extend_lens, strict=True)
        )
        # Prefill computes logits only for the last token of each sequence.
        num_seqs = sum(1 for e in extend_lens if e > 0)
        flops = (
            tokens * self.linear_flops_per_token
            + num_seqs * self.lm_head_flops_per_token
            + pairs * self.attn_flops_per_pair
        )
        # The chunk's queries share one pass over the cached prefix.
        read_bytes = (
            self._weight_bytes(tokens)
            + sum(prefix_lens) * self.kv_bytes_per_token
            + tokens * self.act_bytes_per_token
        )
        write_bytes = tokens * (self.kv_bytes_per_token + self.act_bytes_per_token)
        return flops, read_bytes, write_bytes

    def estimate_decode(
        self, seq_lens: Sequence[int], tokens_per_req: int = 1
    ) -> Tuple[float, float, float]:
        """``tokens_per_req`` is 1 for plain decode and the verify width
        (``speculative_num_draft_tokens``) for a speculative verify step."""
        tokens = len(seq_lens) * tokens_per_req
        if tokens <= 0:
            return 0.0, 0.0, 0.0
        keys = sum(self._keys(s) for s in seq_lens)
        pairs = tokens_per_req * keys
        flops = (
            tokens * (self.linear_flops_per_token + self.lm_head_flops_per_token)
            + pairs * self.attn_flops_per_pair
        )
        # Dense attention reads a request's KV once for all its tokens; sparse
        # attention reads the keys each query selects.
        kv_read_tokens = pairs if self.sparse_attention else keys
        read_bytes = (
            self._weight_bytes(tokens)
            + kv_read_tokens * self.kv_bytes_per_token
            + tokens * self.act_bytes_per_token
        )
        write_bytes = tokens * (self.kv_bytes_per_token + self.act_bytes_per_token)
        return flops, read_bytes, write_bytes

    @classmethod
    def from_model_config(
        cls, model_config: Any, tp_size: int, kv_cache_dtype: Optional[str] = None
    ) -> Optional[ModelPerfEstimator]:
        dtype_bytes = float(getattr(model_config.dtype, "itemsize", None) or 2)
        quant_config = getattr(model_config.hf_config, "quantization_config", None)
        if quant_config is not None and not isinstance(quant_config, dict):
            quant_config = quant_config.to_dict()
        if not quant_config and getattr(model_config, "quantization", None):
            quant_config = {"quant_method": model_config.quantization}
        return cls.from_hf_config(
            model_config.hf_text_config,
            quant_config,
            tp_size,
            dtype_bytes=dtype_bytes,
            kv_cache_bytes=_kv_cache_bytes(kv_cache_dtype, dtype_bytes),
            fp4_experts=bool(getattr(model_config, "is_fp4_experts", False)),
        )


def _kv_cache_bytes(kv_cache_dtype: Optional[str], dtype_bytes: float) -> float:
    name = str(kv_cache_dtype or "auto").lower()
    if "fp8" in name:
        return 1.0
    if "fp4" in name:
        return 0.5
    if name in ("bf16", "bfloat16", "fp16", "float16"):
        return 2.0
    return dtype_bytes
