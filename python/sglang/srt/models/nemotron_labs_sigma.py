"""Native backbone and diffusion projections for Nemotron-Labs-Sigma."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class SigmaLatentInputProjection(nn.Linear):
    """Map a noisy latent block to hidden states before time/self conditioning."""

    def __init__(self, embed_dim: int, hidden_size: int):
        super().__init__(embed_dim, hidden_size, bias=False, dtype=torch.float32)

    def forward(self, z: torch.Tensor, gamma_t: torch.Tensor) -> torch.Tensor:
        """Project [..., embed_dim] latents at a shared scalar log noise ratio."""
        gamma = gamma_t.reshape(()).to(torch.float64)
        variance = torch.sigmoid(-gamma) / self.in_features + torch.sigmoid(gamma)
        with torch.autocast(device_type=z.device.type, enabled=False):
            normalized = (z.to(torch.float64) / variance.sqrt()).float()
            return F.linear(normalized, self.weight.float())


class SigmaLatentOutputProjection(nn.Module):
    """Diffusion readout using the released head and latent embedding weights."""

    def __init__(
        self,
        diffusion_head: nn.Linear,
        embedding_matrix: torch.Tensor,
        *,
        use_output_prior: bool = True,
    ):
        super().__init__()
        self.diffusion_head = diffusion_head
        self.use_output_prior = use_output_prior
        # The same normalized table is used throughout inference, both for the
        # latent-dependent prior and for the posterior mean over token embeddings.
        matrix = embedding_matrix.detach().float()
        self.register_buffer(
            "embedding_matrix",
            matrix / (torch.linalg.vector_norm(matrix, dim=-1, keepdim=True) + 1e-8),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        z: torch.Tensor,
        gamma_t: torch.Tensor,
        *,
        output_mode: str = "both",
        fused: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return requested logits/mean; preserve the legacy two-output default."""
        if output_mode not in ("both", "mean", "logits"):
            raise ValueError("output_mode must be both, mean, or logits")
        if fused and output_mode != "mean":
            raise ValueError("Fused expectation is intermediate/mean-only")
        if fused and torch.is_grad_enabled():
            raise RuntimeError("Sigma fused expectation is inference-only")
        with torch.autocast(device_type=z.device.type, enabled=False):
            if fused:
                from sglang.srt.layers.sigma_fused_expectation import (
                    fused_sigma_expectation,
                )

                scaled_z = None
                if self.use_output_prior:
                    gamma = gamma_t.reshape(()).double()
                    scale = torch.sigmoid(-gamma).sqrt() / torch.sigmoid(gamma)
                    scaled_z = (
                        (scale.float() * z.float())
                        .reshape(-1, z.shape[-1])
                        .contiguous()
                    )
                mean = fused_sigma_expectation(
                    hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous(),
                    self.diffusion_head.weight,
                    self.embedding_matrix,
                    scaled_z,
                )
                return None, mean.reshape(
                    *hidden_states.shape[:-1], self.embedding_matrix.shape[-1]
                )
            logits = self.diffusion_head(hidden_states).float()
            if self.use_output_prior:
                gamma = gamma_t.reshape(()).double()
                scale = torch.sigmoid(-gamma).sqrt() / torch.sigmoid(gamma)
                logits = logits + (scale.float() * z.float()) @ self.embedding_matrix.T
            if output_mode == "logits":
                return logits, None
            mean = logits.softmax(dim=-1) @ self.embedding_matrix
            return (logits if output_mode == "both" else None), mean


class SigmaAttention(nn.Module):
    def __init__(self, config, layer_id):
        super().__init__()
        from sglang.srt.layers.radix_attention import AttentionType, RadixAttention

        self.dim = config.head_dim
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.native_fusions = getattr(config, "sigma_native_fusions", False)
        if self.native_fusions:
            from sglang.srt.layers.linear import QKVParallelLinear, RowParallelLinear

            self.qkv_proj = QKVParallelLinear(
                config.hidden_size, self.dim, self.heads, self.kv_heads, bias=False
            )
        else:
            self.q_proj = nn.Linear(
                config.hidden_size, self.heads * self.dim, bias=False
            )
            self.k_proj = nn.Linear(
                config.hidden_size, self.kv_heads * self.dim, bias=False
            )
            self.v_proj = nn.Linear(
                config.hidden_size, self.kv_heads * self.dim, bias=False
            )
        if self.native_fusions:
            self.o_proj = RowParallelLinear(
                self.heads * self.dim, config.hidden_size, bias=False
            )
        else:
            self.o_proj = nn.Linear(
                self.heads * self.dim, config.hidden_size, bias=False
            )
        args = (self.heads, self.dim, self.dim**-0.5, self.kv_heads, layer_id)
        self.causal = RadixAttention(*args)
        self.block = RadixAttention(
            *args, attn_type=AttentionType.DECODER_BIDIRECTIONAL
        )

    def forward(self, x, cos, sin, batch, cfg_batch_size=0, rope=None):
        def rotate(p):
            a, b = p.chunk(2, dim=-1)
            return p * cos + torch.cat((-b, a), dim=-1) * sin

        if getattr(self, "native_fusions", False):
            qkv, _ = self.qkv_proj(x)
            q, k, v = qkv.split(
                (
                    self.heads * self.dim,
                    self.kv_heads * self.dim,
                    self.kv_heads * self.dim,
                ),
                dim=-1,
            )
        else:
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        q = q.unflatten(-1, (self.heads, self.dim))
        k = k.unflatten(-1, (self.kv_heads, self.dim))
        v = v.unflatten(-1, (self.kv_heads, self.dim))
        if rope is not None:
            from sglang.kernels.ops.attention.rope import (
                apply_rope_with_cos_sin_cache_inplace,
            )

            positions, cache = rope
            apply_rope_with_cos_sin_cache_inplace(
                q.reshape(-1, self.heads, self.dim),
                k.reshape(-1, self.kv_heads, self.dim),
                cache,
                positions.reshape(-1),
                is_neox=True,
            )
        else:
            q, k = rotate(q), rotate(k)
        if cfg_batch_size:
            # Batch projections/MLP, but retain the two distinct attention domains.
            # Only conditional rows enter paged attention or write noisy KV.
            n = q.shape[0] // 2
            conditional = self.block(
                q[:n].flatten(-2), k[:n].flatten(-2), v[:n].flatten(-2), batch
            ).reshape(n, self.heads, self.dim)

            def rows(tensor):
                return (
                    tensor[n:]
                    .reshape(cfg_batch_size, -1, tensor.shape[-2], self.dim)
                    .transpose(1, 2)
                )

            unconditional = (
                F.scaled_dot_product_attention(
                    rows(q), rows(k), rows(v), enable_gqa=True
                )
                .transpose(1, 2)
                .reshape(n, self.heads, self.dim)
            )
            attn = torch.cat((conditional, unconditional), dim=0)
        elif batch is None:
            # CFG's unconditional block sees neither the prefix nor other requests.
            attn = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), enable_gqa=True
            ).transpose(1, 2)
        else:
            kernel = self.block if batch.forward_mode.is_dllm_extend() else self.causal
            attn = kernel(q.flatten(-2), k.flatten(-2), v.flatten(-2), batch)
        output = self.o_proj(attn.reshape(*x.shape[:-1], self.heads * self.dim))
        return output[0] if self.native_fusions else output


class SigmaLayer(nn.Module):
    def __init__(self, config, layer_id):
        super().__init__()
        from transformers.models.llama.modeling_llama import LlamaMLP, LlamaRMSNorm

        self.native_fusions = getattr(config, "sigma_native_fusions", False)
        norm_cls, mlp_cls = LlamaRMSNorm, LlamaMLP
        if self.native_fusions:
            from sglang.srt.models.sigma_optimizations import (
                SigmaPackedMLP,
                SigmaRMSNorm,
            )

            norm_cls, mlp_cls = SigmaRMSNorm, SigmaPackedMLP
        self.self_attn = SigmaAttention(config, layer_id)
        self.mlp = mlp_cls(config)
        self.input_layernorm = norm_cls(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = norm_cls(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(self, x, cos, sin, batch, cfg_batch_size=0, rope=None):
        attention = self.self_attn(
            self.input_layernorm(x), cos, sin, batch, cfg_batch_size, rope
        )
        if self.native_fusions:
            normalized, residual = self.post_attention_layernorm(attention, x)
            return residual + self.mlp(normalized)
        x = x + attention
        return x + self.mlp(self.post_attention_layernorm(x))

    def forward_stream(self, x, residual, cos, sin, batch, cfg_batch_size=0, rope=None):
        if residual is None:
            residual = x
            normalized = self.input_layernorm(x)
        else:
            normalized, residual = self.input_layernorm(x, residual)
        attention = self.self_attn(normalized, cos, sin, batch, cfg_batch_size, rope)
        normalized, residual = self.post_attention_layernorm(attention, residual)
        return self.mlp(normalized), residual


class NemotronLabsSigmaModel(nn.Module):
    """Eager TP1 backbone with causal context and blockwise diffusion forwards."""

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        from copy import copy

        from transformers.models.llama.modeling_llama import LlamaRMSNorm

        from sglang.srt.runtime_context import get_exec

        algorithm = get_exec().dllm.dllm_algorithm
        self.self_spec = algorithm == "SigmaSelfSpec"
        if self.self_spec and quant_config is not None:
            raise ValueError("SigmaSelfSpec requires unquantized weights")
        if not self.self_spec and (
            algorithm != "SigmaDiffusion" or quant_config is not None
        ):
            raise ValueError(
                "Base Sigma requires --dllm-algorithm SigmaDiffusion and unquantized weights"
            )
        config = copy(config)
        config.mlp_bias = False
        options = {}
        if path := getattr(get_exec().dllm, "dllm_algorithm_config", None):
            import yaml

            with open(path) as stream:
                options = yaml.safe_load(stream) or {}
        config.sigma_native_fusions = options.get("native_fusions", False)
        config.sigma_fused_rope = options.get("fused_rope", False)
        config.sigma_residual_stream = options.get("residual_stream", False)
        from collections import OrderedDict

        self._sigma_graph_cache = OrderedDict()
        self._sigma_cache_limit = options.get(
            "graph_cache_limit", 24 if self.self_spec else 8
        )
        if self.self_spec:
            self.sigma_self_spec_graphs = {
                phase: {"captures": 0, "cache_hits": 0, "eager_fallbacks": 0}
                for phase in ("draft", "verify")
            }
        self.sigma_graph_captures = 0
        self.sigma_graph_hits = 0
        self.begin_sigma_block(False)
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            SigmaLayer(config, i) for i in range(config.num_hidden_layers)
        )
        norm = LlamaRMSNorm
        if config.sigma_native_fusions:
            from sglang.srt.models.sigma_optimizations import SigmaRMSNorm

            norm = SigmaRMSNorm
        self.norm = norm(config.hidden_size, eps=config.rms_norm_eps)
        self.replaid_input_linear = SigmaLatentInputProjection(
            config.embed_dim, config.hidden_size
        )
        self.replaid_selfcond_linear = nn.Linear(
            config.embed_dim, config.hidden_size, bias=False, dtype=torch.float32
        )
        self.replaid_gamma_linear = nn.Linear(
            64, config.hidden_size, bias=False, dtype=torch.float32
        )
        self.diffusion_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False
        )
        if self.self_spec:
            self.ar_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.register_buffer("gamma_bounds", torch.empty(2, dtype=torch.float32))
        self.register_buffer(
            "time_freq",
            torch.linspace(-5, 5, 32, dtype=torch.float32).exp(),
            persistent=False,
        )

        p = config.rope_parameters
        original = p["original_max_position_embeddings"]
        dim = config.head_dim
        base = p["rope_theta"]
        # The released checkpoint uses effective context ratio for YaRN interpolation.
        factor = config.max_position_embeddings / original
        frequency = base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)

        def correction(beta):
            return (
                dim * math.log(original / (2 * math.pi * beta)) / (2 * math.log(base))
            )

        low = max(math.floor(correction(p["beta_fast"])), 0)
        high = min(math.ceil(correction(p["beta_slow"])), dim - 1)
        ramp = (
            (torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 0.001)
        ).clamp(0, 1)
        self.register_buffer(
            "inv_freq",
            ramp / (factor * frequency) + (1 - ramp) / frequency,
            persistent=False,
        )

        if config.sigma_fused_rope:
            positions = torch.arange(
                config.max_position_embeddings + config.block_size,
                device=self.inv_freq.device,
                dtype=torch.float32,
            )
            angles = positions[:, None] * self.inv_freq
            self.register_buffer(
                "sigma_rope_cache",
                torch.cat((angles.cos(), angles.sin()), dim=-1),
                persistent=False,
            )

    def load_weights(self, weights):
        from sglang.srt.model_loader.weight_utils import default_weight_loader

        params = dict(self.named_parameters())
        gamma_name = "gamma_bounds.endpoint_values"
        matrix_name = "replaid_embedding_matrix.matrix"
        shards = {}
        for name in params:
            if name.endswith(".qkv_proj.weight"):
                head_dim = self.config.head_dim
                sizes = (
                    self.config.num_attention_heads * head_dim,
                    self.config.num_key_value_heads * head_dim,
                    self.config.num_key_value_heads * head_dim,
                )
                offset = 0
                for component, size in zip(
                    ("q_proj", "k_proj", "v_proj"), sizes, strict=True
                ):
                    shards[name.replace("qkv_proj", component)] = params[name].narrow(
                        0, offset, size
                    )
                    offset += size
            elif name.endswith(".gate_up_proj.weight"):
                for index, component in enumerate(("gate_proj", "up_proj")):
                    size = self.config.intermediate_size
                    shards[name.replace("gate_up_proj", component)] = params[
                        name
                    ].narrow(0, index * size, size)
        expected = (
            {
                name
                for name in params
                if not name.endswith((".qkv_proj.weight", ".gate_up_proj.weight"))
            }
            | set(shards)
            | {gamma_name, matrix_name}
        )
        loaded = set()
        matrix = None
        for name, tensor in weights:
            name = name.removeprefix("encoder.")
            if name == "noise_schedule.increment_values":
                continue  # The serving schedules use the learned endpoints.
            if name not in expected:
                raise ValueError(f"Unexpected Sigma weight: {name}")
            if name in loaded:
                raise ValueError(f"Duplicate Sigma weight: {name}")
            if name == gamma_name:
                default_weight_loader(self.gamma_bounds, tensor)
            elif name == matrix_name:
                shape = (self.config.vocab_size, self.config.embed_dim)
                if tuple(tensor.shape) != shape:
                    raise ValueError(
                        f"Invalid Sigma latent embedding shape: {tensor.shape}"
                    )
                matrix = tensor.to(device=self.gamma_bounds.device, dtype=torch.float32)
            else:
                default_weight_loader(
                    shards[name] if name in shards else params[name], tensor
                )
            loaded.add(name)
        if missing := expected - loaded:
            raise ValueError(f"Missing Sigma weights: {sorted(missing)}")
        self.readout = SigmaLatentOutputProjection(self.diffusion_head, matrix)

    def encode(self, x, positions, batch, cfg_batch_size=0):
        rope = None
        if (
            getattr(self.config, "sigma_fused_rope", False)
            and x.is_cuda
            and not torch.is_grad_enabled()
        ):
            rope = (positions, self.sigma_rope_cache)
            cos = sin = None
        else:
            angles = positions.float().unsqueeze(-1) * self.inv_freq
            angles = torch.cat((angles, angles), dim=-1).unsqueeze(-2)
            cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        if getattr(self.config, "sigma_residual_stream", False):
            residual = None
            for layer in self.layers:
                x, residual = layer.forward_stream(
                    x, residual, cos, sin, batch, cfg_batch_size, rope
                )
            return self.norm(x, residual)[0]
        for layer in self.layers:
            x = layer(x, cos, sin, batch, cfg_batch_size, rope)
        return self.norm(x)

    def begin_sigma_block(self, enabled, persistent=False, step_settings=None):
        self._sigma_graph = None
        self._sigma_active_graphs = {}
        self._sigma_graph_enabled = enabled
        self._sigma_persistent = persistent
        self._sigma_step_settings = step_settings

    def persistent_sigma_graph(
        self, kind, inputs, positions, batch, factory, *, self_spec=False
    ):
        import logging

        from sglang.srt.model_executor.forward_context import get_attn_backend
        from sglang.srt.models.sigma_optimizations import (
            SigmaGraphSnapshot,
            SigmaTensorGraph,
        )

        backend = get_attn_backend()
        stats = self.sigma_self_spec_graphs[kind] if self_spec else None
        if not SigmaGraphSnapshot.eligible(
            backend, batch, max_batch_size=4 if self_spec else 2
        ):
            if stats is not None:
                stats["eager_fallbacks"] += 1
            return None
        if kind not in self._sigma_active_graphs:
            key = (
                kind,
                self._sigma_step_settings,
                SigmaGraphSnapshot.key(backend, batch, positions),
                tuple((tuple(x.shape), x.dtype, x.device) for x in inputs),
            )
            cached = self._sigma_graph_cache.pop(key, None)
            if cached is None:
                # Keep already captured self-spec shapes when a new shape exceeds the budget.
                if (
                    stats is not None
                    and len(self._sigma_graph_cache) >= self._sigma_cache_limit
                ):
                    stats["eager_fallbacks"] += 1
                    return None
                snapshot = SigmaGraphSnapshot(backend, batch, positions)
                live = backend.forward_metadata
                try:
                    backend.forward_metadata = snapshot.metadata
                    graph = SigmaTensorGraph(factory(snapshot), inputs, (snapshot,))
                finally:
                    backend.forward_metadata = live
                cached = (snapshot, graph)
                self.sigma_graph_captures += 1
                if stats is not None:
                    stats["captures"] += 1
                    logging.getLogger(__name__).info(
                        "SigmaSelfSpec graph capture phase=%s batch=%d width=%d prefix_capacity=%d",
                        kind,
                        batch.batch_size,
                        batch.extend_seq_lens_cpu[0],
                        snapshot.capacity,
                    )
                else:
                    logging.getLogger(__name__).info(
                        "Sigma persistent capture kind=%s prefix_capacity=%s total=%s",
                        kind,
                        snapshot.capacity,
                        self.sigma_graph_captures,
                    )
            else:
                cached[0].update(backend, batch, positions)
                self.sigma_graph_hits += 1
                if stats is not None:
                    stats["cache_hits"] += 1
            self._sigma_graph_cache[key] = cached
            while len(self._sigma_graph_cache) > self._sigma_cache_limit:
                self._sigma_graph_cache.popitem(last=False)
            self._sigma_active_graphs[kind] = cached
        return self._sigma_active_graphs[kind][1](*inputs)

    def encode_inference(self, x, positions, batch, cfg_batch_size, *, graph_kind=None):
        if not self._sigma_graph_enabled and graph_kind is None:
            return self.encode(x, positions, batch, cfg_batch_size)
        if self._sigma_persistent or graph_kind is not None:
            output = self.persistent_sigma_graph(
                graph_kind or ("encode", cfg_batch_size),
                (x,),
                positions,
                batch,
                lambda state: (
                    lambda inputs: self.encode(
                        inputs, state.positions, state.batch, cfg_batch_size
                    )
                ),
                self_spec=graph_kind is not None,
            )
            if output is not None:
                return output
            return self.encode(x, positions, batch, cfg_batch_size)
        from sglang.srt.model_executor.forward_context import get_attn_backend
        from sglang.srt.models.sigma_optimizations import SigmaBlockGraph

        if self._sigma_graph is None:
            backend = get_attn_backend()
            static_positions = positions.clone()
            self._sigma_graph = SigmaBlockGraph(
                lambda inputs: self.encode(
                    inputs, static_positions, batch, cfg_batch_size
                ),
                x,
                (batch, backend.forward_metadata, static_positions),
            )
        if x.shape != self._sigma_graph.inputs.shape:
            # Final conditional-only readout after a batched CFG loop.
            return self.encode(x, positions, batch, cfg_batch_size)
        output = self._sigma_graph(x)
        return output

    def compute_sigma_step(
        self, z, gamma, previous, next_gamma, noise, positions, batch, final
    ):
        guidance, temperature, sampler, fused_readout = self._sigma_step_settings
        cond, uncond = self.prepare_latents(z, gamma, previous)
        b, block, _ = cond.shape
        paired = guidance != 1 and not final
        x = (
            torch.cat((cond, uncond), dim=0).flatten(0, 1)
            if paired
            else cond.flatten(0, 1)
        )
        pos = torch.cat((positions, positions)) if paired else positions
        hidden = self.encode(x, pos, batch, b if paired else 0)
        if final:
            logits, _ = self.readout(
                hidden.reshape_as(cond), z, gamma, output_mode="logits"
            )
            return hidden, logits, z, previous
        shape = (2 * b if paired else b, block, cond.shape[-1])
        _, means = self.readout(
            hidden.reshape(shape),
            torch.cat((z, z)) if paired else z,
            gamma,
            output_mode="mean",
            fused=fused_readout,
        )
        if paired:
            previous, baseline = means.chunk(2, dim=0)
            estimate = baseline + guidance * (previous - baseline)
        else:
            previous = means
            estimate = previous
        alpha = (-gamma).sigmoid().sqrt()
        sigma = gamma.sigmoid().sqrt()
        estimate = estimate.double()
        eps = (z - alpha * estimate) / sigma
        if temperature != 1:
            eps = eps / temperature
            estimate = (z - sigma * eps) / alpha
        alpha_next = (-next_gamma).sigmoid().sqrt()
        sigma_next = next_gamma.sigmoid().sqrt()
        if sampler == "ddim":
            updated = alpha_next * estimate + sigma_next * eps
        else:
            c = -(next_gamma - gamma).expm1()
            updated = (
                (1 - c) * alpha_next / alpha * z
                + c * alpha_next * estimate
                + c.sqrt() * sigma_next * noise
            )
        return hidden[: b * block], previous, updated, previous

    def sigma_step_inference(self, inputs, positions, batch, final):
        output = self.persistent_sigma_graph(
            ("step", final),
            inputs,
            positions,
            batch,
            lambda state: (
                lambda *args: self.compute_sigma_step(
                    *args, state.positions, state.batch, final
                )
            ),
        )
        if output is None:
            return self.compute_sigma_step(*inputs, positions, batch, final)
        return output

    def prepare_latents(self, z, gamma, previous):
        x = self.replaid_input_linear(z, gamma)
        angles = gamma.float() * self.time_freq
        time = self.replaid_gamma_linear(torch.cat((angles.sin(), angles.cos())))
        conditional = x
        if previous is not None:
            conditional = x + self.replaid_selfcond_linear(
                previous * self.config.embed_dim**0.5
            )
        dtype = self.embed_tokens.weight.dtype
        return (conditional + time).to(dtype), (x + time).to(dtype)

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        if getattr(forward_batch, "sigma_step_inputs", None) is not None:
            hidden, logits, z, previous = self.sigma_step_inference(
                forward_batch.sigma_step_inputs,
                positions,
                forward_batch,
                forward_batch.sigma_step_final,
            )
            output = LogitsProcessorOutput(
                next_token_logits=logits, hidden_states=hidden
            )
            output.sigma_step_outputs = (z, previous)
            return output
        if forward_batch.forward_mode.is_dllm_extend() or (
            self.self_spec and forward_batch.bidir_blocks is not None
        ):
            x = input_embeds if input_embeds is not None else forward_batch.input_embeds
            cfg_batch_size = getattr(forward_batch, "sigma_cfg_batch_size", 0)
            if cfg_batch_size:
                expected = cfg_batch_size * self.config.block_size
                if x.shape[0] != 2 * expected or positions.numel() != expected:
                    raise ValueError(
                        "Batched CFG expects conditional then unconditional block rows"
                    )
                positions = torch.cat((positions, positions))
            hidden = self.encode_inference(
                x,
                positions,
                forward_batch,
                cfg_batch_size,
                graph_kind=forward_batch.sigma_self_spec_graph
                if self.self_spec
                else None,
            )
            return LogitsProcessorOutput(next_token_logits=None, hidden_states=hidden)
        x = self.embed_tokens(input_ids)
        if self.self_spec and forward_batch.sigma_self_spec_graph is not None:
            hidden = self.encode_inference(
                x,
                positions,
                forward_batch,
                0,
                graph_kind=forward_batch.sigma_self_spec_graph,
            )
        else:
            hidden = self.encode(x, positions, forward_batch)
        if self.self_spec:
            return LogitsProcessorOutput(next_token_logits=None, hidden_states=hidden)
        return None


EntryClass = NemotronLabsSigmaModel
