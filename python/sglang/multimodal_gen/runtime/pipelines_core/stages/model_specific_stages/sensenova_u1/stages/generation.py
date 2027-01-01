# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from sglang.kernels.ops.diffusion import SENSENOVA_SM120_GEMM
from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows
from sglang.multimodal_gen.configs.sensenova_u1 import (
    DEFAULT_CFG_INTERVAL,
    DEFAULT_CFG_NORM,
    DEFAULT_ENABLE_TIMESTEP_SHIFT,
    DEFAULT_T_EPS,
    DEFAULT_THINK_MODE,
    DEFAULT_TIMESTEP_SHIFT,
    SENSENOVA_U1_REQUEST_EXTRA_KEY,
)
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.generation_graph import (
    generation_graph,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import (
    OutputBatch,
    Req,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.server_args import ServerArgs


def _denorm_sensenova_output(x: torch.Tensor) -> torch.Tensor:
    """Convert SenseNova's normalized image tensor from [-1, 1] to [0, 1]."""
    return ((x.float() + 1.0) * 0.5).clamp(0, 1)


@dataclass(frozen=True)
class SenseNovaU1GenerationOptions:
    cfg_norm: str = DEFAULT_CFG_NORM
    timestep_shift: float = DEFAULT_TIMESTEP_SHIFT
    enable_timestep_shift: bool = DEFAULT_ENABLE_TIMESTEP_SHIFT
    cfg_interval: tuple[float, float] = DEFAULT_CFG_INTERVAL
    t_eps: float = DEFAULT_T_EPS
    think_mode: bool = DEFAULT_THINK_MODE

    @classmethod
    def from_batch(cls, batch: Req) -> SenseNovaU1GenerationOptions:
        extra = batch.extra.get(SENSENOVA_U1_REQUEST_EXTRA_KEY, {})
        return cls(
            cfg_norm=extra.get("cfg_norm", DEFAULT_CFG_NORM),
            timestep_shift=float(extra.get("timestep_shift", DEFAULT_TIMESTEP_SHIFT)),
            enable_timestep_shift=bool(
                extra.get("enable_timestep_shift", DEFAULT_ENABLE_TIMESTEP_SHIFT)
            ),
            cfg_interval=tuple(extra.get("cfg_interval", DEFAULT_CFG_INTERVAL)),
            t_eps=float(extra.get("t_eps", DEFAULT_T_EPS)),
            think_mode=bool(extra.get("think_mode", DEFAULT_THINK_MODE)),
        )


class SenseNovaU1GenerationStage(PipelineStage):
    def __init__(self, model: torch.nn.Module, tokenizer: Any):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer

    def _graph_for_batch(self, batch, server_args, options, batch_size):
        if (
            not getattr(server_args, "enable_breakable_cuda_graph", False)
            or server_args.warmup_mode != "server"
            or batch_size not in (1, 2)
            or options.think_mode
            or batch.sampling_params.quality not in ("lossless", "high")
            or batch.sampling_params.enable_cache_dit
            or envs.SGLANG_CACHE_DIT_ENABLED
        ):
            return None
        get_graph = getattr(
            self.model.language_model.model, "generation_graph_for_request", None
        )
        return get_graph(batch.is_warmup) if get_graph is not None else None

    def drop_breakable_cuda_graphs(self, reason):
        release = getattr(self.model.language_model.model, "release_cuda_graphs", None)
        if release is not None:
            release()

    @property
    def role_affinity(self) -> RoleType:
        return RoleType.DENOISER

    def forward(self, batch: Req, server_args: ServerArgs) -> OutputBatch:
        options = SenseNovaU1GenerationOptions.from_batch(batch)
        if int(batch.num_outputs_per_prompt) != 1:
            raise ValueError(
                "SenseNova-U1 expects output expansion before generation; "
                f"got num_outputs_per_prompt={batch.num_outputs_per_prompt}."
            )
        prompts = batch.prompt if isinstance(batch.prompt, list) else [batch.prompt]
        batch_size = len(prompts)
        if batch_size == 0:
            raise ValueError(
                "SenseNova-U1 dynamic batch must contain at least one prompt"
            )
        if batch_size > 1 and options.think_mode:
            raise ValueError(
                "SenseNova-U1 dynamic batching does not support think_mode"
            )

        dynamic_seeds = batch.extra.get("dynamic_batch_seeds")
        if dynamic_seeds is None:
            # A pair warmup skips the scheduler merge. Input validation already
            # expanded the scalar seed to one seed per prompt.
            dynamic_seeds = (
                batch.seeds if batch_size == 2 and batch.is_warmup else batch.seed
            )
        if not isinstance(dynamic_seeds, list):
            dynamic_seeds = [dynamic_seeds]
        seeds = []
        for seed in dynamic_seeds:
            if isinstance(seed, list):
                if len(seed) != 1:
                    raise ValueError(
                        "SenseNova-U1 dynamic batching requires one seed per request"
                    )
                seed = seed[0]
            seeds.append(int(seed))
        if len(seeds) != batch_size:
            raise ValueError(
                "SenseNova-U1 dynamic batch requires one seed per prompt; "
                f"got {len(seeds)} seeds for {batch_size} prompts"
            )
        seed = seeds[0] if batch_size == 1 else seeds

        graph = self._graph_for_batch(batch, server_args, options, batch_size)
        active = (graph, batch.is_warmup) if graph is not None else None
        # Only high quality allows changing the projection batch dimension.
        pair_cfg = active is not None and batch.sampling_params.quality == "high"
        sampling_params = getattr(batch, "sampling_params", None)
        quality = getattr(sampling_params, "quality", None)
        is_nn_module = isinstance(self.model, torch.nn.Module)
        mount_sm120 = (
            is_nn_module and quality is not None and quality_allows(quality, "lossless")
        )
        if is_nn_module:
            if mount_sm120:
                SENSENOVA_SM120_GEMM.mount(self.model)
            else:
                SENSENOVA_SM120_GEMM.unmount(self.model)
        token = generation_graph.set(None if pair_cfg else active)
        try:
            out = self.model.t2i_generate(
                self.tokenizer,
                batch.prompt,
                image_size=(int(batch.width), int(batch.height)),
                cfg_scale=float(batch.guidance_scale),
                cfg_norm=options.cfg_norm,
                timestep_shift=options.timestep_shift,
                enable_timestep_shift=options.enable_timestep_shift,
                cfg_interval=options.cfg_interval,
                num_steps=int(batch.num_inference_steps),
                batch_size=batch_size,
                t_eps=options.t_eps,
                think_mode=options.think_mode,
                seed=seed,
                cfg_graph=active if pair_cfg else None,
            )
        finally:
            generation_graph.reset(token)
            if mount_sm120:
                SENSENOVA_SM120_GEMM.unmount(self.model)
        think_text = None
        if options.think_mode:
            images, think_text = out
        else:
            images = out

        images = _denorm_sensenova_output(images)
        samples = [sample.contiguous() for sample in images]
        usage = {"think_text": think_text} if think_text is not None else None
        return OutputBatch(
            output=samples,
            metrics=batch.metrics,
            usage=usage,
        )
