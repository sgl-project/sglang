"""Blockwise sampler for the undistilled Nemotron-Labs-Sigma checkpoint."""

import hashlib
import json
import logging
import math

import torch

from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.dllm.algorithm.base import DllmAlgorithm
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
from sglang.srt.sampling.sampling_params import TOP_K_ALL

logger = logging.getLogger(__name__)


def validate_sigma_config_keys(algorithm, options, keys):
    shared = {"block_size", "capture_input_preparation"}
    unknown = options.keys() - (shared | set(keys))
    if unknown:
        names = ", ".join(sorted(map(repr, unknown)))
        raise ValueError(f"{algorithm} unknown configuration keys: {names}")
    block_size = options.get("block_size", 32)
    if type(block_size) is not int or block_size != 32:
        raise ValueError(f"{algorithm} requires block_size=32")
    if type(options.get("capture_input_preparation", True)) is not bool:
        raise ValueError("capture_input_preparation must be a boolean")


def validate_sigma_request(req, algorithm):
    sp = req.sampling_params
    if req.return_logprob or req.return_sampling_mask or req.custom_logit_processor:
        return f"{algorithm} supports token generation with fixed argmax readout."
    if any(
        getattr(sp, name) is not None
        for name in ("regex", "ebnf", "json_schema", "structural_tag")
    ):
        return f"{algorithm} does not support constrained requests."
    if (
        sp.logit_bias
        or sp.frequency_penalty
        or sp.presence_penalty
        or sp.repetition_penalty != 1
        or sp.min_new_tokens
        or sp.min_p
        or sp.temperature != 1
        or sp.top_p != 1
        or sp.top_k not in (1, TOP_K_ALL)
    ):
        return f"{algorithm} does not support token-level sampling modifiers."
    return None


def sigma_noise_generators(batch, *, prefix_offset=0):
    # Reconstruct each request's stream from its clean prefix on replay.
    device = batch.input_ids.device
    request_seeds = getattr(batch, "dllm_sampling_seeds", None)
    generators = []
    for row, (rid, offset) in enumerate(
        zip(batch.rids, batch.extend_prefix_lens_cpu, strict=True)
    ):
        offset += prefix_offset
        if request_seeds is None or request_seeds[row] is None:
            key = f"{torch.initial_seed()}:{offset}:{rid}".encode()
        else:
            key = f"{request_seeds[row]}:{offset}".encode()
        seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
        generators.append(torch.Generator(device=device).manual_seed(seed))
    return generators


class SigmaDiffusion(DllmAlgorithm):
    supported_architectures = ("NemotronLabsSigmaModel",)
    requires_separate_context_encoding = True
    required_attention_backend = "triton"

    @classmethod
    def configure_server_args(cls, server_args):
        cfg = resolving_view(server_args)
        model = model_config_of(server_args).hf_config
        if getattr(model, "native_family", None) or model.block_size != 32:
            raise ValueError(
                "SigmaDiffusion supports the undistilled 32-position checkpoint"
            )
        if cfg.tp_size != 1 or cfg.pp_size != 1:
            raise ValueError(
                "SigmaDiffusion requires TP1, PP1 and synchronous block decoding"
            )
        graphs = with_phase(
            cfg.cuda_graph_config, Phase.DECODE, backend=Backend.DISABLED
        )
        options = {}
        if cfg.dllm_algorithm_config is not None:
            import yaml

            with open(cfg.dllm_algorithm_config) as config_file:
                loaded = yaml.safe_load(config_file)
                options = {} if loaded is None else loaded
            if not isinstance(options, dict):
                raise ValueError("The dLLM algorithm config must be a YAML mapping")
        cls.validate_algorithm_config(options)
        declare_resolution(
            server_args,
            cls.__name__,
            dllm_fdfo=False,
            disable_radix_cache=not options.get("radix_prefix_reuse", False),
            chunked_prefill_size=-1,
            cuda_graph_config=with_phase(
                graphs, Phase.PREFILL, backend=Backend.DISABLED
            ),
        )

    @classmethod
    def validate_request(cls, req):
        return validate_sigma_request(req, cls.__name__)

    _optimization_flags = (
        "native_fusions",
        "fused_rope",
        "residual_stream",
        "fused_readout",
        "cuda_graphs",
        "persistent_graphs",
        "step_graphs",
    )

    @classmethod
    def validate_algorithm_config(cls, options):
        flags = (
            *cls._optimization_flags,
            "radix_prefix_reuse",
            "static_batching",
            "batch_cfg",
            "inter_request_telemetry",
        )
        validate_sigma_config_keys(
            cls.__name__,
            options,
            (
                *flags,
                "steps",
                "guidance_scale",
                "score_temp",
                "sampler",
                "time_schedule",
                "graph_cache_limit",
                "idle_batch_coalesce_ms",
            ),
        )
        for name in flags:
            if type(options.get(name, False)) is not bool:
                raise ValueError(f"{name} must be a boolean")

        for name, default, upper in (("steps", 32, None), ("graph_cache_limit", 8, 16)):
            value = options.get(name, default)
            if (
                type(value) is not int
                or value < 1
                or (upper is not None and value > upper)
            ):
                bounds = (
                    "a positive integer"
                    if upper is None
                    else f"an integer in [1, {upper}]"
                )
                raise ValueError(f"{name} must be {bounds}")

        for name, default, lower, upper in (
            ("idle_batch_coalesce_ms", 0, 0, 1000),
            ("score_temp", 0.3, 0, 1),
            ("guidance_scale", 3.0, 1, None),
        ):
            value = options.get(name, default)
            if (
                type(value) not in (int, float)
                or value < lower
                or (upper is not None and value > upper)
                or (name == "score_temp" and value == 0)
                or not math.isfinite(value)
            ):
                raise ValueError(f"Invalid {name}: {value!r}")

        if options.get("sampler", "ddim") not in ("ddim", "ddpm"):
            raise ValueError("Sigma sampler must be ddim or ddpm")
        if options.get("time_schedule", "edm_sigma") not in ("edm_sigma", "log_snr"):
            raise ValueError("Sigma time_schedule must be edm_sigma or log_snr")
        if options.get("residual_stream") and not options.get("native_fusions"):
            raise ValueError("residual_stream requires native_fusions")
        if options.get("persistent_graphs") and not options.get("cuda_graphs"):
            raise ValueError("persistent_graphs requires cuda_graphs")
        if options.get("step_graphs") and (
            not options.get("persistent_graphs")
            or not (options.get("batch_cfg") or options.get("guidance_scale", 3.0) == 1)
        ):
            raise ValueError(
                "step_graphs requires persistent_graphs and batched CFG or guidance 1"
            )

    def __init__(self, config):
        super().__init__(config)
        opts = config.algorithm_config
        self.validate_algorithm_config(opts)
        if type(self.block_size) is not int or self.block_size != 32:
            raise ValueError("Sigma requires block_size=32")
        self.steps = opts.get("steps", 32)
        self.guidance = opts.get("guidance_scale", 3.0)
        self.temperature = opts.get("score_temp", 0.3)
        self.sampler = opts.get("sampler", "ddim")
        self.time_schedule = opts.get("time_schedule", "edm_sigma")
        self.batch_cfg = opts.get("batch_cfg", False)
        self.inter_request_telemetry = opts.get("inter_request_telemetry", False)
        self._batch_sequence = 0
        for name in self._optimization_flags:
            setattr(self, name, opts.get(name, False))

    def run(self, model_runner, forward_batch, algo_states=None):
        batch = forward_batch
        if not batch.forward_mode.is_dllm_extend():
            if batch.input_ids.numel():
                model_runner.forward(batch)
            return None, [], None, None, False

        model = model_runner.model
        if self.inter_request_telemetry:
            self._batch_sequence += 1
            graph_before = (model.sigma_graph_captures, model.sigma_graph_hits)
            logger.info(
                "sigma_matched_execution_json=%s",
                json.dumps(
                    {
                        "sequence": self._batch_sequence,
                        "request_ids": list(batch.rids),
                        "steps": self.steps,
                        "sampler": self.sampler,
                    }
                ),
            )
        shape = (batch.batch_size, self.block_size, model.config.embed_dim)
        device = batch.input_ids.device
        generators = sigma_noise_generators(batch)

        def draw_noise():
            return torch.stack(
                [
                    torch.randn(
                        shape[1:], dtype=torch.float64, device=device, generator=g
                    )
                    for g in generators
                ]
            )

        if self.cuda_graphs:
            model.begin_sigma_block(
                True,
                persistent=self.persistent_graphs,
                step_settings=(
                    self.guidance,
                    self.temperature,
                    self.sampler,
                    self.fused_readout,
                )
                if self.step_graphs
                else None,
            )
        z = draw_noise()
        clean, noisy = model.gamma_bounds.double().unbind()
        if self.time_schedule == "log_snr":
            grid = torch.linspace(
                noisy, clean, self.steps + 1, dtype=z.dtype, device=z.device
            )
        else:
            # EDM sigma discretization (rho=7), from the noisy to clean endpoint.
            t = (
                torch.arange(self.steps + 1, dtype=z.dtype, device=z.device)
                / self.steps
            )
            lo, hi = (clean / 2).exp() ** (1 / 7), (noisy / 2).exp() ** (1 / 7)
            grid = 2 * ((hi + t * (lo - hi)) ** 7).log()
        previous = None
        for i, gamma in enumerate(grid):
            if self.step_graphs:
                if previous is None:
                    previous = torch.zeros_like(z, dtype=torch.float32)
                final = i == self.steps
                noise = (
                    draw_noise()
                    if self.sampler == "ddpm" and not final
                    else torch.zeros_like(z)
                )
                batch.input_embeds = None
                batch.sigma_step_inputs = (
                    z,
                    gamma,
                    previous,
                    gamma if final else grid[i + 1],
                    noise,
                )
                batch.sigma_step_final = final
                try:
                    out = model_runner.forward(batch).logits_output
                finally:
                    batch.sigma_step_inputs = None
                    batch.sigma_step_final = False
                z, previous = out.sigma_step_outputs
                out.sigma_step_outputs = None
                if final:
                    logits = out.next_token_logits
                    out.next_token_logits = None
                    break
                continue
            cond, uncond = model.prepare_latents(z, gamma, previous)
            batched_cfg = self.batch_cfg and self.guidance != 1 and i != self.steps
            batch.input_embeds = (
                torch.cat((cond, uncond), dim=0).flatten(0, 1)
                if batched_cfg
                else cond.flatten(0, 1)
            )
            # Keep runner attention metadata at the real request count. The model
            # splits conditional paged attention from unconditional block SDPA.
            old_cfg_size = getattr(batch, "sigma_cfg_batch_size", 0)
            try:
                batch.sigma_cfg_batch_size = batch.batch_size if batched_cfg else 0
                out = model_runner.forward(batch).logits_output
            finally:
                batch.sigma_cfg_batch_size = old_cfg_size
            if batched_cfg:
                hidden = out.hidden_states.reshape(2 * shape[0], *cond.shape[1:])
                all_logits, means = (
                    model.readout(
                        hidden, torch.cat((z, z)), gamma, output_mode="mean", fused=True
                    )
                    if self.fused_readout
                    else model.readout(hidden, torch.cat((z, z)), gamma)
                )
                logits = all_logits[: shape[0]] if all_logits is not None else None
                previous, baseline = means.chunk(2, dim=0)
                # Downstream consumers expect conditional hidden states only.
                out.hidden_states = out.hidden_states[: cond.numel() // cond.shape[-1]]
            else:
                hidden = out.hidden_states.view_as(cond)
                if self.fused_readout:
                    logits, previous = model.readout(
                        hidden,
                        z,
                        gamma,
                        output_mode="logits" if i == self.steps else "mean",
                        fused=i != self.steps,
                    )
                else:
                    logits, previous = model.readout(hidden, z, gamma)
            if i == self.steps:
                break
            estimate = previous
            if self.guidance != 1:
                if not batched_cfg:
                    hidden = model.encode(uncond, batch.positions.view(shape[:2]), None)
                    _, baseline = (
                        model.readout(hidden, z, gamma, output_mode="mean", fused=True)
                        if self.fused_readout
                        else model.readout(hidden, z, gamma)
                    )
                estimate = baseline + self.guidance * (previous - baseline)
            alpha = (-gamma).sigmoid().sqrt()
            sigma = gamma.sigmoid().sqrt()
            estimate = estimate.double()
            eps = (z - alpha * estimate) / sigma
            if self.temperature != 1:
                eps = eps / self.temperature
                estimate = (z - sigma * eps) / alpha
            next_gamma = grid[i + 1]
            alpha_next = (-next_gamma).sigmoid().sqrt()
            sigma_next = next_gamma.sigmoid().sqrt()
            if self.sampler == "ddim":
                z = alpha_next * estimate + sigma_next * eps
            else:
                c = -(next_gamma - gamma).expm1()
                z = (
                    (1 - c) * alpha_next / alpha * z
                    + c * alpha_next * estimate
                    + c.sqrt() * sigma_next * draw_noise()
                )
        tokens = logits.argmax(-1)
        if self.inter_request_telemetry:
            logger.info(
                "sigma_matched_completion_json=%s",
                json.dumps(
                    {
                        "sequence": self._batch_sequence,
                        "request_ids": list(batch.rids),
                        "output_shape": list(tokens.shape),
                        **(
                            {"completed_denoising_steps": i}
                            if self.sampler == "ddpm"
                            else {}
                        ),
                        "graph_captures_delta": model.sigma_graph_captures
                        - graph_before[0],
                        "graph_hits_delta": model.sigma_graph_hits - graph_before[1],
                    }
                ),
            )
        return out, list(tokens.unbind()), None, None, False


Algorithm = SigmaDiffusion
