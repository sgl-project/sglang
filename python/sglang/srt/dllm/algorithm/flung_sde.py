# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""FLUNG's sampler: a flow-map SDE over a 128-token canvas, self-conditioned on
the previous clean estimate, with an early stop once the argmax settles."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

import torch

from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.dllm.algorithm.base import DllmAlgorithm, DllmRunOutput
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.sampling.sampling_params import TOP_K_ALL

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.server_args import ServerArgs

BLOCK_SIZE = 128
DEFAULT_STEPS = 64
DEFAULT_STABLE_STOP = 4
SDE_GAMMA = 5.0
T_MIN = 0.01
# 2**64 / golden ratio: the blocks of one request get seeds far apart.
BLOCK_SEED_STRIDE = 0x9E3779B97F4A7C15
# The checkpoint's fixed sampler settings this implementation is written for.
FIXED_SAMPLER = {
    "block_size": BLOCK_SIZE,
    "sde_gamma": SDE_GAMMA,
    "t_min": T_MIN,
    "eps_min": 0.001,
    "time_grid": "linear",
    "noise": "fresh",
    "self_cond_guidance": 1.0,
    "flow_residual_scale": 1.0,
}


@dataclass(frozen=True)
class FlungStep:
    keep: float
    noise_std: float
    noise_level: float
    ref_noise_level: float


@dataclass
class FlungBlockState:
    generator: torch.Generator
    temperature: float
    top_p: float
    # [block, hidden] float32 canvas, before the next step's backtrack
    x: torch.Tensor
    hint: Optional[torch.Tensor] = None
    noise_levels: Tuple[float, float] = (1.0, 1.0)
    step: int = 0
    ids: Optional[torch.Tensor] = None
    unchanged: int = 0
    finished: bool = False


def flung_schedule(steps: int, device: torch.device) -> List[FlungStep]:
    """Each step re-noises the canvas from t up to s = 1 - keep * (1 - t), which
    keeps it on the path (1 - s) x0 + s eps, then the forward jumps from s to the
    next grid level."""
    grid = torch.linspace(1.0, T_MIN, steps + 1, device=device).tolist()
    schedule = []
    for t, t_next in zip(grid[:-1], grid[1:]):
        keep = min(1.0, max(0.0, 1.0 - SDE_GAMMA * max(0.0, t - t_next)))
        noise_level = 1.0 - keep * (1.0 - t)
        noise_std = math.sqrt(max(0.0, noise_level * noise_level - (keep * t) ** 2))
        schedule.append(FlungStep(keep, noise_std, noise_level, t_next))
    return schedule


def clean_probabilities(
    logits: torch.Tensor, temperature: float, top_p: float
) -> torch.Tensor:
    """softmax(top_p(logits / temperature)), top-1 always kept; at temperature 0,
    its limit: all mass on the argmax."""
    if temperature == 0.0:
        argmax_ids = logits.argmax(dim=-1)
        return torch.nn.functional.one_hot(argmax_ids, logits.shape[-1]).float()
    scaled = logits / temperature
    if top_p < 1.0:
        sorted_logits, sorted_ids = scaled.sort(dim=-1, descending=True)
        cumulative = torch.softmax(sorted_logits, dim=-1, dtype=torch.float32).cumsum(
            dim=-1
        )
        drop = cumulative > top_p
        drop[..., 1:] = drop[..., :-1].clone()
        drop[..., 0] = False
        mask = torch.zeros_like(drop).scatter_(-1, sorted_ids, drop)
        scaled = scaled.masked_fill(mask, float("-inf"))
    return torch.softmax(scaled, dim=-1, dtype=torch.float32)


def block_seed(request_seed: int, block_start: int) -> int:
    return (request_seed + block_start * BLOCK_SEED_STRIDE) % (1 << 64)


class FlungSDE(DllmAlgorithm):
    supported_architectures = ("FlungModel",)
    requires_separate_context_encoding = True
    required_attention_backend = "triton"
    reuse_forward_metadata = True
    supported_attention_backends = ("triton",)

    @classmethod
    def configure_server_args(cls, server_args: ServerArgs) -> None:
        cfg = resolving_view(server_args)
        if cfg.device != "cuda":
            raise ValueError("FlungSDE requires a CUDA GPU")
        if cfg.tp_size > 1 or cfg.pp_size > 1:
            raise ValueError("FlungSDE supports tensor and pipeline parallel size 1")
        if cfg.dcp_size > 1 or cfg.attn_cp_size > 1:
            raise ValueError("FlungSDE does not support context parallelism")
        if cfg.speculative_algorithm is not None:
            raise ValueError("FlungSDE does not support speculative decoding")

        model_config = model_config_of(server_args)
        if model_config.quantization is not None:
            raise ValueError("FlungSDE does not support quantized weights")
        fixed = getattr(model_config.hf_config, "sampler_fixed", None) or {}
        mismatched = sorted(
            name
            for name, value in FIXED_SAMPLER.items()
            if fixed.get(name, value) != value
        )
        if mismatched:
            raise ValueError(
                f"FlungSDE implements the released FLUNG sampler; the checkpoint "
                f"changes its fixed settings {mismatched}"
            )

        # Denoising forwards replay decode graphs. A context pass builds its
        # block-causal mask from the batch's lengths, which a graph cannot replay.
        graph_config = with_phase(
            cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
        )
        declare_resolution(
            server_args,
            cls.__name__,
            disable_radix_cache=True,
            chunked_prefill_size=-1,
            cuda_graph_config=graph_config,
        )

    @classmethod
    def validate_request(cls, req: Req) -> Optional[str]:
        sp = req.sampling_params
        unsupported = [
            name
            for name, value, default in (
                ("frequency_penalty", sp.frequency_penalty, 0.0),
                ("presence_penalty", sp.presence_penalty, 0.0),
                ("repetition_penalty", sp.repetition_penalty, 1.0),
                ("min_new_tokens", sp.min_new_tokens, 0),
                ("min_p", sp.min_p, 0.0),
            )
            if value != default
        ]
        # top_k 1 is how SGLang encodes temperature 0.
        if sp.top_k not in (1, TOP_K_ALL):
            unsupported.append("top_k")
        if sp.logit_bias:
            unsupported.append("logit_bias")
        unsupported.extend(
            name
            for name in ("json_schema", "regex", "ebnf", "structural_tag")
            if getattr(sp, name) is not None
        )
        unsupported.extend(
            name
            for name, value in (
                ("return_logprob", req.return_logprob),
                ("top_logprobs_num", req.logprob.top_logprobs_num),
                ("token_ids_logprob", req.logprob.token_ids_logprob),
                (
                    "return_flat_raw_top_logprobs",
                    req.return_flat_raw_top_logprobs,
                ),
                ("custom_logit_processor", req.custom_logit_processor),
                ("return_sampling_mask", req.return_sampling_mask),
            )
            if value
        )
        if not unsupported:
            return None
        return (
            "FLUNG with FlungSDE does not support request-level "
            + ", ".join(unsupported)
            + "; it samples with temperature, top_p and seed only."
        )

    def __init__(self, config: DllmConfig):
        super().__init__(config)
        if self.block_size != BLOCK_SIZE:
            raise ValueError(f"FlungSDE requires block_size {BLOCK_SIZE}")
        algorithm_config = config.algorithm_config or {}
        unknown = sorted(set(algorithm_config) - {"block_size", "steps", "stable_stop"})
        if unknown:
            raise ValueError(f"Unknown FlungSDE settings: {unknown}")
        self.steps = algorithm_config.get("steps", DEFAULT_STEPS)
        self.stable_stop = algorithm_config.get("stable_stop", DEFAULT_STABLE_STOP)
        # The released sampler refuses fewer than 2 steps.
        if type(self.steps) is not int or self.steps < 2:
            raise ValueError(
                f"FlungSDE steps must be an integer >= 2, got {self.steps!r}"
            )
        if type(self.stable_stop) is not int or not 0 <= self.stable_stop <= self.steps:
            raise ValueError(
                f"FlungSDE stable_stop must be an integer in [0, steps], "
                f"got {self.stable_stop!r}"
            )
        self.model = None
        self.schedule: Optional[List[FlungStep]] = None
        self.arrival_keep: Optional[torch.Tensor] = None
        self.zero_hint: Optional[torch.Tensor] = None

    def run(
        self,
        model_runner: ModelRunner,
        forward_batch: ForwardBatch,
        algo_states: Optional[List[Any]] = None,
    ) -> DllmRunOutput:
        if not forward_batch.forward_mode.is_dllm_extend():
            if forward_batch.input_ids.numel() == 0:
                return None, [], None, None, False
            out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
            return out.logits_output, [], None, None, out.can_run_graph

        self.model = model_runner.model
        if self.schedule is None:
            device = forward_batch.input_ids.device
            self.schedule = flung_schedule(self.steps, device)
            self.arrival_keep = torch.tensor(
                [1.0 - step.ref_noise_level for step in self.schedule],
                dtype=torch.float32,
                device=device,
            )
            self.zero_hint = self.model.self_cond_hints.new_zeros(
                self.block_size, self.model.config.hidden_size
            )
        return super().run(model_runner, forward_batch, algo_states)

    def _block_start_list(self, forward_batch: ForwardBatch) -> List[int]:
        return [0] * forward_batch.batch_size

    def max_steps(self, block_size: int) -> int:
        return self.steps

    @staticmethod
    def _request_seeds(forward_batch: ForwardBatch) -> List[int]:
        seeds = forward_batch.sampling_info.sampling_seeds
        if seeds is not None:
            return seeds.tolist()
        # No request in the batch has a seed: each draws its own.
        return [
            int.from_bytes(
                hashlib.blake2b(rid.encode(), digest_size=8).digest(), "little"
            )
            for rid in forward_batch.rids
        ]

    def init_step_state(self, forward_batch: ForwardBatch) -> List[Any]:
        device = forward_batch.input_ids.device
        hidden_size = self.model.config.hidden_size
        block_starts = forward_batch.positions.view(-1, self.block_size)[:, 0].tolist()
        sampling_info = forward_batch.sampling_info
        temperatures = sampling_info.temperatures.view(-1).tolist()
        greedy = (sampling_info.top_ks.view(-1) == 1).tolist()
        top_ps = sampling_info.top_ps.view(-1).tolist()
        states = []
        for request_seed, block_start, temperature, is_greedy, top_p in zip(
            self._request_seeds(forward_batch),
            block_starts,
            temperatures,
            greedy,
            top_ps,
        ):
            if is_greedy:
                temperature = 0.0
            generator = torch.Generator(device=device)
            generator.manual_seed(block_seed(request_seed, block_start))
            x = torch.randn(
                (self.block_size, hidden_size),
                device=device,
                dtype=torch.float32,
                generator=generator,
            )
            states.append(FlungBlockState(generator, temperature, top_p, x))
        return states

    @torch.no_grad()
    def prepare_inputs(
        self,
        model_runner: ModelRunner,
        forward_batch: ForwardBatch,
        states: List[Any],
    ) -> None:
        for state in states:
            if state.finished:
                continue
            step = self.schedule[state.step]
            noise = torch.randn(
                state.x.shape,
                device=state.x.device,
                dtype=torch.float32,
                generator=state.generator,
            )
            state.x = step.keep * state.x + step.noise_std * noise
            state.noise_levels = (step.noise_level, step.ref_noise_level)

        model = model_runner.model
        num_requests = len(states)
        hidden_size = states[0].x.shape[-1]
        forward_batch.input_embeds = torch.stack([state.x for state in states]).view(
            -1, hidden_size
        )
        # In place: a captured CUDA graph reads the model's buffers, not new tensors.
        torch.stack(
            [self.zero_hint if state.hint is None else state.hint for state in states],
            out=model.self_cond_hints[: num_requests * self.block_size].view(
                num_requests, self.block_size, hidden_size
            ),
        )
        # Pinned and non-blocking: a pageable host-to-device copy waits for the GPU.
        noise_levels = torch.tensor(
            [state.noise_levels for state in states],
            dtype=torch.float32,
            pin_memory=model.noise_levels.is_cuda,
        )
        model.noise_levels[:num_requests].copy_(noise_levels, non_blocking=True)

    @torch.no_grad()
    def step(
        self,
        forward_batch: ForwardBatch,
        full_logits: torch.Tensor,
        states: List[Any],
    ) -> List[bool]:
        logits = full_logits.view(len(states), self.block_size, -1)
        argmax_ids = logits.argmax(dim=-1)
        active = [index for index, state in enumerate(states) if not state.finished]

        compared = [index for index in active if states[index].ids is not None]
        if compared:
            # One device-to-host synchronization for the whole batch.
            unchanged = torch.stack(
                [(argmax_ids[index] == states[index].ids).all() for index in compared]
            ).tolist()
            for index, same in zip(compared, unchanged):
                states[index].unchanged = states[index].unchanged + 1 if same else 0

        for index in active:
            state = states[index]
            state.ids = argmax_ids[index]
            state.step += 1
            state.finished = state.step == self.steps or (
                self.stable_stop > 0 and state.unchanged >= self.stable_stop
            )
            if not state.finished:
                self._arrive(state, logits[index])

        forward_batch.input_ids.view(len(states), self.block_size).copy_(
            torch.stack([state.ids for state in states])
        )
        return [state.finished for state in states]

    def _arrive(self, state: FlungBlockState, logits: torch.Tensor) -> None:
        step_index = state.step - 1
        t_next = self.schedule[step_index].ref_noise_level
        x0 = self.model.expected_state(
            clean_probabilities(logits, state.temperature, state.top_p)
        )
        noise = torch.randn(
            state.x.shape,
            device=state.x.device,
            dtype=torch.float32,
            generator=state.generator,
        )
        state.hint = x0
        # A float32 tensor, not a Python float: as in the reference, the product
        # rounds this coefficient to the dtype of the estimate.
        state.x = self.arrival_keep[step_index] * x0 + t_next * noise


Algorithm = FlungSDE
