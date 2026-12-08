"""One-step LAFA drafts using the native DFLASH selector and verifier."""

# Portions incorporate MIT-licensed LAFA code. Original notice:
#
# MIT License
#
# Copyright (c) 2026 Udbhav Bamba
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import math
from typing import Iterable, Tuple

import torch
from torch import nn

from sglang.kernels.ops.speculative.lafa import (
    lafa_gated_residual,
    lafa_grouped_conv,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.models.dflash import (
    DFlash2DraftModel,
    DFlashAttention,
    DFlashDecoderLayer,
)


def validate_lafa_config(config) -> dict:
    """Reject unsupported flow semantics before allocating the model."""
    flow = getattr(config, "lafa_config", None)
    if not isinstance(flow, dict):
        raise ValueError("LAFA requires lafa_config in the draft checkpoint.")
    required = {
        "block_size",
        "input_embedding_scale",
        "noise_scale_mult",
        "adaln_share_layers",
        "own_embed_tokens",
        "own_lm_head",
        "inference_steps",
        "self_condition",
    }
    if missing := required - flow.keys():
        raise ValueError(f"LAFA configuration is missing {sorted(missing)}.")
    if (
        type(flow["inference_steps"]) is not int
        or flow["inference_steps"] != 1
        or flow["self_condition"] is not False
        or flow.get("flowmap_two_time", False)
        or flow["own_lm_head"] is not False
        or flow["own_embed_tokens"] is not True
    ):
        raise ValueError(
            "LAFA currently supports one step, no self-conditioning, a "
            "checkpoint-owned embedding and a shared target LM head."
        )
    if type(flow["adaln_share_layers"]) is not bool:
        raise ValueError("LAFA adaln_share_layers must be a boolean.")
    block = flow["block_size"]
    if type(block) is not int or block < 2:
        raise ValueError("LAFA block_size must be an integer greater than one.")
    for key in ("input_embedding_scale", "noise_scale_mult"):
        value = flow[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"LAFA {key} must be finite and positive.")
    draft = getattr(config, "dflash_config", {})
    if draft.get("block_size", getattr(config, "block_size", block)) != block:
        raise ValueError("LAFA and DFLASH block sizes differ.")
    if getattr(config, "use_gemma_norm", False):
        raise ValueError("LAFA requires ordinary RMSNorm.")
    return flow


def timestep_embedding(times: torch.Tensor) -> torch.Tensor:
    """Sinusoidal timestep encoding with 256 channels and maximum period 10,000."""
    frequencies = torch.exp(
        -math.log(10000)
        * torch.arange(128, device=times.device, dtype=torch.float32)
        / 128
    )
    phases = times.float()[:, None] * 1000.0 * frequencies
    return torch.cat((phases.cos(), phases.sin()), dim=-1)


class LAFAAttention(DFlashAttention):
    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self.attn.causal_anchor_block_size = config.lafa_config["block_size"]

    def forward(self, *args, **kwargs):
        if not getattr(get_attn_backend(), "supports_causal_draft_anchor", False):
            raise NotImplementedError("LAFA draft attention requires FA3.")
        return super().forward(*args, **kwargs)


class LAFADecoderLayer(DFlashDecoderLayer):
    """DFlash attention and MLP wrapped by learned timestep scales and gates."""

    attention_cls = LAFAAttention

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for name in ("scale_attn", "gate_attn", "scale_mlp", "gate_mlp"):
            self.register_buffer(f"flow_{name}", None, persistent=False)

    @property
    def flow_modulation(self):
        return (
            self.flow_scale_attn,
            self.flow_gate_attn,
            self.flow_scale_mlp,
            self.flow_gate_mlp,
        )

    @staticmethod
    def _convolve(conv, hidden, dynamic, side):
        return lafa_grouped_conv(
            hidden,
            dynamic,
            conv.base_kernel[side],
            block_size=conv.block_size,
            group_size=conv.group_size,
        )

    def _branch(self, hidden, norm, scale, conv, operation):
        shape = hidden.shape
        blocks = norm(hidden).view(-1, self.flow_block_size, shape[-1])
        normalized = (blocks * scale).reshape(shape)
        coefficients = None
        if conv is not None:
            # Keep the projection's [batch, block, hidden] GEMM layout.
            dynamic = conv.kernel_projection(
                normalized.view(-1, self.flow_block_size, shape[-1])
            )[0].reshape(shape[0], 2, conv.taps, conv.num_groups)
            normalized = self._convolve(conv, normalized, dynamic[:, 0], side=0)
            coefficients = dynamic[:, 1]
        output = operation(normalized)
        if coefficients is not None:
            output = self._convolve(conv, output, coefficients, side=1)
        return output.view(-1, self.flow_block_size, shape[-1])

    def forward(
        self,
        positions,
        hidden_states,
        forward_batch,
        residual=None,
        input_conv=None,
        **attn_kwargs,
    ):
        if residual is not None or input_conv is not None:
            raise ValueError("LAFA owns its gated residual and convolution state.")
        if hidden_states.numel() == 0:
            return hidden_states, None, None
        scale_attn, gate_attn, scale_mlp, gate_mlp = self.flow_modulation
        shape = hidden_states.shape
        attention = self._branch(
            hidden_states,
            self.input_layernorm,
            scale_attn,
            self.attention_conv,
            lambda x: self.self_attn(
                positions=positions,
                hidden_states=x,
                forward_batch=forward_batch,
                **attn_kwargs,
            ),
        )
        hidden = lafa_gated_residual(
            hidden_states.view_as(attention), attention, gate_attn
        )
        branch = self._branch(
            hidden.reshape(shape),
            self.post_attention_layernorm,
            scale_mlp,
            self.mlp_conv,
            self.mlp,
        )
        return (
            lafa_gated_residual(hidden, branch, gate_mlp).reshape(shape),
            None,
            None,
        )


class LAFADraftModel(DFlash2DraftModel):
    """FLOW backbone with the native DFlash2 top-k conditional proposal policy.

    The DFLASH worker supplies target features, scheduling, greedy/sample dispatch,
    rejection sampling and hybrid-state commit. No custom worker or verifier is
    required. Proposal randomness never changes the requested target distribution.
    """

    decoder_layer_cls = LAFADecoderLayer

    def __init__(self, config, quant_config=None, prefix=""):
        flow = validate_lafa_config(config)
        if quant_config is not None:
            raise ValueError("LAFA quantized draft weights are not supported.")
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        hidden = int(config.hidden_size)
        self.embed_tokens = nn.Embedding(int(config.vocab_size), hidden)
        self.time_embed = nn.Module()
        self.time_embed.mlp = nn.Sequential(
            nn.Linear(256, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.adaln_layers = nn.ModuleList()
        count = 1 if flow["adaln_share_layers"] else int(config.num_hidden_layers)
        for _ in range(count):
            layer = nn.Module()
            layer.adaLN_modulation = nn.Sequential(
                nn.SiLU(), nn.Linear(hidden, 4 * hidden)
            )
            self.adaln_layers.append(layer)
        self.flow_config = flow
        self.register_buffer("_flow_sigma", None, persistent=False)
        self._flow_ready = False

    def set_block_size(self, block_size: int) -> None:
        if block_size != self.flow_config["block_size"]:
            raise ValueError(
                "LAFA must serve the checkpoint's block size "
                f"({self.flow_config['block_size']})."
            )
        super().set_block_size(block_size)

    @torch.no_grad()
    def prepare_flow(self):
        """Cache fixed anchor/proposal conditioning before graph capture."""
        weight = self.embed_tokens.weight
        times = torch.zeros(self.block_size, device=weight.device)
        times[0] = 1
        condition = self.time_embed.mlp(timestep_embedding(times).to(weight.dtype))
        for i, layer in enumerate(self.layers):
            modulator = self.adaln_layers[
                0 if self.flow_config["adaln_share_layers"] else i
            ]
            values = modulator.adaLN_modulation(condition).chunk(4, -1)
            for name, value in zip(
                ("scale_attn", "gate_attn", "scale_mlp", "gate_mlp"), values
            ):
                if name.startswith("scale"):
                    value = 1 + value
                self._copy_buffer(layer, f"flow_{name}", value.contiguous())
            layer.flow_block_size = self.block_size
        self._flow_input_scale = float(self.flow_config["input_embedding_scale"])
        sigma = (weight.detach() * self._flow_input_scale).float().std() * float(
            self.flow_config["noise_scale_mult"]
        )
        self._copy_buffer(self, "_flow_sigma", sigma)
        self._flow_ready = True

    @staticmethod
    def _copy_buffer(module, name, value):
        previous = getattr(module, name)
        if previous is None:
            setattr(module, name, value)
        else:
            # Keep captured addresses valid after native weight updates.
            previous.copy_(value)

    def post_load_weights(self):
        super().post_load_weights()
        self.prepare_flow()

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        """Require complete flow weights, including every stacked projection shard."""
        expected = {
            name
            for name, _ in self.named_parameters()
            if not name.startswith("lm_head.")
        }
        seen = set()
        loaded = set()
        shards = {}
        mappings = (
            ("q_proj", "qkv_proj", "q"),
            ("k_proj", "qkv_proj", "k"),
            ("v_proj", "qkv_proj", "v"),
            ("gate_proj", "gate_up_proj", "gate"),
            ("up_proj", "gate_up_proj", "up"),
        )

        def checked_weights():
            for raw_name, value in weights:
                name = raw_name.removeprefix("model.")
                if name in seen:
                    raise ValueError(f"Duplicate LAFA weight: {name}")
                seen.add(name)
                mapped = name
                for source, destination, shard in mappings:
                    if f".{source}." in name:
                        mapped = name.replace(f".{source}.", f".{destination}.")
                        shards.setdefault(mapped, set()).add(shard)
                        break
                if mapped not in expected:
                    raise ValueError(f"Unexpected LAFA weight: {name}")
                loaded.add(mapped)
                yield name, value

        super().load_weights(checked_weights())
        if missing := expected - loaded:
            raise ValueError(f"Missing LAFA weights: {sorted(missing)}")
        for name, parts in shards.items():
            required = {"q", "k", "v"} if ".qkv_proj." in name else {"gate", "up"}
            if parts != required or name in seen:
                raise ValueError(
                    f"Incomplete or duplicated stacked LAFA weight: {name}"
                )
        return loaded

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        get_embedding=False,
        pp_proxy_tensors=None,
    ):
        if not self._flow_ready:
            raise RuntimeError("Load LAFA weights before running the draft.")
        if input_ids.numel() % self.block_size:
            raise ValueError("LAFA input must contain complete draft blocks.")
        ids = input_ids.view(-1, self.block_size)
        anchor = self.embed_tokens(ids[:, :1]) * self._flow_input_scale
        noise = (
            torch.randn(
                (ids.shape[0], self.block_size - 1, anchor.shape[-1]),
                device=anchor.device,
                dtype=anchor.dtype,
            )
            * self._flow_sigma
        )
        hidden = torch.cat((anchor, noise), dim=1).flatten(0, 1)
        for layer in self.layers:
            hidden, _, _ = layer(positions, hidden, forward_batch)
        if hidden.numel():
            hidden = self.norm(hidden)
        return LogitsProcessorOutput(next_token_logits=None, hidden_states=hidden)


EntryClass = [LAFADraftModel]
