"""Independent, from-scratch Ergo forward for correctness testing."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


class NaiveErgoConfig:
    """The Ergo hyperparameters the naive forward needs (dense and MoE)."""

    def __init__(self, config: dict):
        self.hidden_size = config["hidden_size"]
        self.num_heads = config["num_attention_heads"]
        self.num_kv_heads = config.get("num_key_value_heads", self.num_heads)
        self.head_dim = config.get("head_dim", 128)
        self.num_layers = config["num_hidden_layers"]
        self.vocab_size = config["vocab_size"]
        self.rope_theta = config.get("rope_theta", 1_000_000.0)
        self.rms_norm_eps = config.get("rms_norm_eps", 1e-12)
        self.global_every = config.get("global_attention_every_n_layers", 4)
        self.global_attention_scale = config.get("global_attention_scale")
        if self.global_attention_scale is not None:
            if isinstance(self.global_attention_scale, bool):
                raise ValueError(
                    "global_attention_scale must be a finite positive float"
                )
            self.global_attention_scale = float(self.global_attention_scale)
            if (
                not math.isfinite(self.global_attention_scale)
                or self.global_attention_scale <= 0
            ):
                raise ValueError(
                    "global_attention_scale must be a finite positive float"
                )
        self.local_window = config.get("local_attention_window", 512)
        self.max_position_embeddings = config.get("max_position_embeddings", 16384)
        dtype = config.get("torch_dtype", "bfloat16")
        self.compute_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype

        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_attention_heads {self.num_heads} must be divisible by "
                f"num_key_value_heads {self.num_kv_heads}"
            )

        # MoE fields (mirrors ErgoBlock / ErgoMoEFeedForward). num_dense_blocks
        # leading layers are dense ReLU² (ErgoDenseReluFeedForward); the rest are
        # top-k ReLU² experts. Dense-only checkpoints leave num_experts == 0.
        self.num_experts = config.get("num_experts", 0)
        self.is_moe = self.num_experts > 0
        if self.is_moe:
            self.top_k = config["num_experts_per_tok"]
            self.num_dense_blocks = config["num_dense_blocks"]
            self.moe_intermediate_size = config["moe_intermediate_size"]
            self.shared_intermediate_size = config["shared_intermediate_size"]
            self.first_dense_intermediate_size = config["first_dense_intermediate_size"]
            self.routed_scaling_factor = config["moe_routed_scaling_factor"]
            self.use_router_bias = config["moe_load_balance_strategy"] == "deepseek"
            if not config.get("moe_expert_output_rms_norm", False):
                raise ValueError(
                    "naive reference requires moe_expert_output_rms_norm=true"
                )

    def is_local_layer(self, layer_id: int) -> bool:
        """Local (windowed + RoPE) vs global (full-causal + NoPE).

        Mirrors ``ErgoBlock``: a layer is *global* every ``global_every`` layers
        (1-indexed), i.e. when ``(layer_id + 1) % global_every == 0``. Global
        layers use no RoPE and unbounded causal attention; every other layer is
        local: RoPE plus a left window of ``local_window - 1``.
        """
        return (layer_id + 1) % self.global_every != 0

    def is_moe_layer(self, layer_id: int) -> bool:
        """MoE vs dense FFN for ``layer_id`` (mirrors ``ErgoBlock.is_moe``).

        A layer runs the mixture of experts iff the model is MoE *and* the layer
        is past the leading dense block(s): ``layer_id >= num_dense_blocks``.
        Earlier layers use the dense ReLU² FFN; a fully-dense model has none.
        """
        return self.is_moe and layer_id >= self.num_dense_blocks


def load_naive_state(
    checkpoint_dir: Path, device: torch.device, model_overrides: dict | None = None
) -> tuple[NaiveErgoConfig, dict]:
    """Load config + all weights on ``device``, keyed by name, in stored dtype."""
    config_dict = json.loads((checkpoint_dir / "config.json").read_text())
    if model_overrides:
        config_dict.update(model_overrides)
    config = NaiveErgoConfig(config_dict)
    state = _load_safetensors(checkpoint_dir / "model.safetensors", device)
    return config, state


def naive_forward_logits(
    config: NaiveErgoConfig,
    state: dict,
    input_ids: list[int],
) -> torch.Tensor:
    """Full-sequence forward returning fp32 logits ``[L, vocab]``."""
    cd = config.compute_dtype
    device = state["norm.weight"].device
    ids = torch.tensor(input_ids, device=device, dtype=torch.long)
    h = F.embedding(ids, state["tok_embeddings.weight"]).float()  # [L, H] fp32
    freqs_cis = _precompute_freqs_cis(
        config.head_dim, config.max_position_embeddings, config.rope_theta
    ).to(device)

    for layer in range(config.num_layers):
        p = lambda name: state[f"layers.{layer}.{name}"]  # noqa: E731

        # --- attention sublayer (pre-norm, gated residual) ---
        attn_in = h
        x = _rms_norm(attn_in, p("attention_norm.weight"), config.rms_norm_eps)
        attn_out = _attention(
            x.to(cd),
            config=config,
            layer=layer,
            wqkv=p("attention.wqkv.weight"),
            wo=p("attention.wo.weight"),
            q_norm=p("attention.q_norm.weight"),
            k_norm=p("attention.k_norm.weight"),
            freqs_cis=freqs_cis,
        ).float()
        attn_out = _rms_norm(
            attn_out, p("post_attention_norm.weight"), config.rms_norm_eps
        )
        h = _gated_residual(attn_out, attn_in, p("post_attention_residual.scale"))

        # --- FFN sublayer (pre-norm, gated residual) ---
        ffn_in = h
        x = _rms_norm(ffn_in, p("ffn_norm.weight"), config.rms_norm_eps)
        ffn_out = _feed_forward(x.to(cd), config=config, layer=layer, p=p).float()
        ffn_out = _rms_norm(ffn_out, p("post_ffn_norm.weight"), config.rms_norm_eps)
        h = _gated_residual(ffn_out, ffn_in, p("post_ffn_residual.scale"))

    h = _rms_norm(h, state["norm.weight"], config.rms_norm_eps)
    logits = F.linear(h.to(cd).float(), state["output.weight"].float())
    return logits


# --------------------------------------------------------------------------- #
# Building blocks — each a plain-PyTorch transcription of the Ergo math.
# --------------------------------------------------------------------------- #


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # fp32 RMSNorm, matching ErgoRMSNorm (weights are fp32 in the checkpoint).
    return F.rms_norm(x.float(), (weight.numel(),), weight.float(), eps)


def _gated_residual(
    branch: torch.Tensor, residual: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """ErgoResidual: ``sigmoid(scale)·branch + sqrt_gate(scale)·residual`` (fp32).

    ``sqrt_gate`` is the numerically-stable form used by ``ergo.py``: for the
    tail (``scale >= 1``) it avoids ``sqrt(1 - sigmoid²)`` cancellation.
    """
    scale = scale.float()
    s = torch.sigmoid(scale)
    branch_coeff = s
    residual_coeff = torch.where(
        scale < 1.0,
        torch.sqrt(1.0 - s * s),
        s * torch.sqrt(2.0 * torch.exp(-scale) + torch.exp(-2.0 * scale)),
    )
    return branch_coeff * branch.float() + residual_coeff * residual.float()


def _feed_forward(x, *, config: NaiveErgoConfig, layer: int, p) -> torch.Tensor:
    """Dispatch to the FFN variant for ``layer`` (mirrors ``ErgoBlock``).

    ``x`` is ``[L, H]`` in compute dtype; output is ``[L, H]`` in compute dtype.
    Dense flavors always take the SwiGLU branch. MoE flavors take the dense
    ReLU² branch for the leading ``num_dense_blocks`` layer(s) and the mixture
    of ReLU² experts for the rest. ``p(name)`` fetches ``layers.{layer}.{name}``.
    """
    if config.is_moe_layer(layer):
        return _moe_ffn(x, config=config, p=p)
    if config.is_moe:
        # Leading dense block of a MoE model: non-gated ReLU², not SwiGLU.
        return _dense_relu2_ffn(
            x, up=p("feed_forward.up.weight"), down=p("feed_forward.down.weight")
        )
    return _swiglu_ffn(
        x, up_gate=p("feed_forward.up_gate.weight"), down=p("feed_forward.down.weight")
    )


def _swiglu_ffn(
    x: torch.Tensor, up_gate: torch.Tensor, down: torch.Tensor
) -> torch.Tensor:
    up_gate_out = F.linear(x, up_gate.to(x.dtype))
    up, gate = up_gate_out.chunk(2, dim=-1)
    return F.linear(up * F.silu(gate), down.to(x.dtype))


def _relu2(x: torch.Tensor) -> torch.Tensor:
    """ReLU-squared in fp32, matching ``ergo.py``'s ``_relu2``."""
    return torch.square(F.relu(x.float()))


def _dense_relu2_ffn(
    x: torch.Tensor, up: torch.Tensor, down: torch.Tensor
) -> torch.Tensor:
    """Non-gated ReLU² FFN: ``down(relu(up(x))²)`` (ErgoDenseReluFeedForward).

    ``up``/``down`` are Linear ``[out, in]`` weights. The up projection is
    rounded to compute dtype before the down projection, mirroring ``ergo.py``.
    """
    h = _relu2(F.linear(x, up.to(x.dtype))).to(x.dtype)
    return F.linear(h, down.to(x.dtype))


def _moe_ffn(x: torch.Tensor, *, config: NaiveErgoConfig, p) -> torch.Tensor:
    """Mixture of ReLU² experts + shared expert (ErgoMoEFeedForward).

    ``x`` is ``[L, H]`` compute dtype; returns ``[L, H]`` compute dtype. This is
    a plain dense-loop reference:

    Routing (``biased_grouped_topk_impl`` / ``fused_topk_torch_native``):
      1. ``gate_logits = x.float() @ gate_kernel``   (gate_kernel is ``[H, E]``)
      2. ``scores = sigmoid(gate_logits)``
      3. select top-k experts by ``scores + router_bias``
      4. combine weights gather the **unbiased** ``scores`` at the chosen ids,
      5. renormalize by their sum and scale by ``routed_scaling_factor``.

    The per-expert RMSNorm output rounds to compute dtype (matching the fused
    bf16-in/bf16-out kernel) before the fp32 weighted sum; the routed sum and
    shared-expert add accumulate in fp32.
    """
    cd = x.dtype
    gate_kernel = p("feed_forward.gate_kernel").float()  # [H, E]
    gate_logits = x.float() @ gate_kernel  # [L, E]
    scores = torch.sigmoid(gate_logits)  # [L, E]

    scores_for_choice = scores
    if config.use_router_bias:
        scores_for_choice = scores + p("feed_forward.router_bias").float()  # [E]
    topk_ids = torch.topk(scores_for_choice, k=config.top_k, dim=-1).indices  # [L, k]
    weights = scores.gather(1, topk_ids)  # unbiased scores at chosen experts
    weights = weights / weights.sum(dim=-1, keepdim=True)
    weights = weights * config.routed_scaling_factor  # [L, k] fp32

    up_proj = p("feed_forward.up_proj")  # [E, D, I]
    down_proj = p("feed_forward.down_proj")  # [E, I, D]
    expert_scale = p("feed_forward.expert_output_norm.scale").float()  # [E, D]

    routed = torch.zeros(
        (x.shape[0], config.hidden_size), device=x.device, dtype=torch.float32
    )
    for slot in range(config.top_k):
        for e in topk_ids[:, slot].unique().tolist():
            rows = (topk_ids[:, slot] == e).nonzero(as_tuple=True)[0]
            y = _one_expert(
                x[rows],
                up=up_proj[e],
                down=down_proj[e],
                scale=expert_scale[e],
                eps=config.rms_norm_eps,
            ).float()
            routed[rows] += weights[rows, slot, None] * y

    shared = _one_expert(
        x,
        up=p("feed_forward.shared_up_proj"),
        down=p("feed_forward.shared_down_proj"),
        scale=p("feed_forward.shared_expert_output_norm.scale").float(),
        eps=config.rms_norm_eps,
    ).float()
    return (routed + shared).to(cd)


def _one_expert(
    x: torch.Tensor,
    *,
    up: torch.Tensor,
    down: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """One ReLU² expert: ``rms_norm(down(relu(up(x))²), scale)`` (canonical layout)."""
    h = _relu2(x @ up.to(x.dtype)).to(x.dtype)  # [N, inner]
    out = h @ down.to(x.dtype)  # [N, H]
    return F.rms_norm(out, (out.shape[-1],), scale, eps)


def _attention(
    x: torch.Tensor,
    *,
    config: NaiveErgoConfig,
    layer: int,
    wqkv: torch.Tensor,
    wo: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> torch.Tensor:
    """Single-sequence attention: QK-norm, optional RoPE, dense causal SDPA.

    ``x`` is ``[L, H]`` in compute dtype. Output is ``[L, H]`` in compute dtype.
    Handles GQA (``num_kv_heads < num_heads``): the packed ``wqkv`` splits
    asymmetrically into ``n_heads`` query heads and ``n_kv_heads`` key/value
    heads, and each kv head is repeat-interleaved ``n_heads // n_kv_heads`` times
    to pair with its query-head group before attention. MHA is the ``n_kv_heads
    == n_heads`` special case (repeat factor 1).
    """
    seq_len = x.shape[0]
    n_heads, n_kv_heads, head_dim = (
        config.num_heads,
        config.num_kv_heads,
        config.head_dim,
    )

    qkv = F.linear(x, wqkv.to(x.dtype))  # [L, (n_heads + 2*n_kv_heads)*head_dim]
    q, k, v = qkv.split(
        [n_heads * head_dim, n_kv_heads * head_dim, n_kv_heads * head_dim], dim=-1
    )
    q = q.view(seq_len, n_heads, head_dim)
    k = k.view(seq_len, n_kv_heads, head_dim)
    v = v.view(seq_len, n_kv_heads, head_dim)

    # Per-head QK-RMSNorm (fp32 weights). ergo.py's fused kernel rounds the norm
    # output back to the input dtype before RoPE; F.rms_norm on a bf16 input
    # does the same, so cast weights to fp32 but keep q/k in compute dtype.
    q = F.rms_norm(q, (head_dim,), q_norm.float(), config.rms_norm_eps)
    k = F.rms_norm(k, (head_dim,), k_norm.float(), config.rms_norm_eps)

    if config.is_local_layer(layer):
        q, k = _apply_rope(q, k, freqs_cis[:seq_len])

    # Broadcast each kv head across its query-head group (no-op when MHA), then
    # [n_heads, L, head_dim] fp32 for the reference attention.
    n_rep = n_heads // n_kv_heads
    k = k.repeat_interleave(n_rep, dim=1)
    v = v.repeat_interleave(n_rep, dim=1)
    q = q.transpose(0, 1).float()
    k = k.transpose(0, 1).float()
    v = v.transpose(0, 1).float()
    attn_mask = _causal_window_mask(
        seq_len,
        window_left=(config.local_window - 1 if config.is_local_layer(layer) else -1),
        device=x.device,
    )
    softmax_scale = head_dim**-0.5
    if not config.is_local_layer(layer) and config.global_attention_scale is not None:
        softmax_scale *= config.global_attention_scale
    with sdpa_kernel(SDPBackend.MATH):
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, scale=softmax_scale
        )  # [n_heads, L, head_dim]

    out = out.transpose(0, 1).reshape(seq_len, n_heads * head_dim).to(x.dtype)
    return F.linear(out, wo.to(x.dtype))


def _causal_window_mask(
    seq_len: int, *, window_left: int, device: torch.device
) -> torch.Tensor:
    """Additive fp32 mask: 0 where attention is allowed, -inf where forbidden.

    Causal (``col <= row``) always; when ``window_left >= 0`` also require
    ``col >= row - window_left`` (sliding window for local layers).
    """
    rows = torch.arange(seq_len, device=device)[:, None]
    cols = torch.arange(seq_len, device=device)[None, :]
    allowed = cols <= rows
    if window_left >= 0:
        allowed &= cols >= rows - window_left
    mask = torch.zeros((seq_len, seq_len), device=device, dtype=torch.float32)
    return mask.masked_fill(~allowed, float("-inf"))


def _apply_rope(
    q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Complex-exponential RoPE, matching ``_apply_rotary_emb_complex``.

    ``q``/``k`` are ``[L, n_heads, head_dim]``; ``freqs_cis`` is ``[L, head_dim/2]``
    complex. Adjacent feature pairs are rotated in fp32 then cast back.
    """
    q_c = torch.view_as_complex(q.float().reshape(*q.shape[:-1], -1, 2))
    k_c = torch.view_as_complex(k.float().reshape(*k.shape[:-1], -1, 2))
    freqs = freqs_cis.view(freqs_cis.shape[0], 1, freqs_cis.shape[1])
    q_out = torch.view_as_real(q_c * freqs).flatten(-2).type_as(q)
    k_out = torch.view_as_real(k_c * freqs).flatten(-2).type_as(k)
    return q_out, k_out


def _precompute_freqs_cis(dim: int, max_seq_len: int, theta: float) -> torch.Tensor:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_seq_len)
    freqs = torch.outer(t, freqs).float()
    return torch.polar(torch.ones_like(freqs), freqs)


def _load_safetensors(path: Path, device: torch.device) -> dict:
    """Load every tensor in its stored dtype on ``device``, keyed by name.

    No upcast: the checkpoint already stores norms/scales/router as fp32 and
    matmul weights/embeddings as bf16, and the forward casts at the same
    boundaries ``ergo.py`` does. A bf16→fp32→bf16 round-trip is lossless, so this
    is bit-identical to the old fp32-everything loader for the dense path while
    halving MoE memory.
    """
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device=str(device)) as f:
        return {key: f.get_tensor(key) for key in f.keys()}
