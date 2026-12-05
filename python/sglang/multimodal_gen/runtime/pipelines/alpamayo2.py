# SPDX-License-Identifier: Apache-2.0
"""NVIDIA Alpamayo 2 Super: camera frames + ego history -> reasoning and a
future ego trajectory."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

import torch

from sglang.multimodal_gen.configs.pipeline_configs.alpamayo2 import (
    Alpamayo2PipelineConfig,
)
from sglang.multimodal_gen.configs.sample.alpamayo2 import Alpamayo2SamplingParams
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.loader.utils import set_default_torch_dtype
from sglang.multimodal_gen.runtime.loader.weight_utils import (
    safetensors_weights_iterator,
)
from sglang.multimodal_gen.runtime.models.vlas.alpamayo2 import (
    Alpamayo2Model,
    Alpamayo2SamplingConfig,
)
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import maybe_download_model
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.vla.alpamayo2 import (
    Alpamayo2InputProcessor,
    parse_observation,
)

logger = init_logger(__name__)

_DTYPES = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp32": torch.float32}


def _request_seed(batch: Req, default: int) -> int:
    seeds = getattr(batch, "seeds", None)
    if seeds:
        return int(seeds[0])
    seed = getattr(batch, "seed", None)
    if isinstance(seed, (list, tuple)):
        seed = seed[0] if seed else None
    return default if seed is None else int(seed)


class Alpamayo2TrajectoryStage(PipelineStage):
    def __init__(
        self,
        model: Alpamayo2Model,
        processor: Alpamayo2InputProcessor,
        config: Alpamayo2PipelineConfig,
    ) -> None:
        super().__init__()
        self.model = model
        self.processor = processor
        self.config = config

    def _sampling(
        self, options: dict[str, Any], steps: int | None
    ) -> Alpamayo2SamplingConfig:
        def pick(name: str, default: Any) -> Any:
            value = options.get(name)
            return default if value is None else value

        config = self.config
        return Alpamayo2SamplingConfig(
            temperature=float(pick("temperature", config.temperature)),
            top_p=float(pick("top_p", config.top_p)),
            top_k=pick("top_k", config.top_k),
            max_new_tokens=int(
                pick("max_generation_length", config.max_generation_length)
            ),
            num_samples=int(pick("num_traj_samples", 1)),
            num_inference_steps=int(steps or config.default_num_inference_steps),
        )

    def forward(self, batch: Req, server_args: ServerArgs) -> OutputBatch:
        request = batch.extra.get("alpamayo2") or {}
        options = request.get("options") or {}
        sampling = self._sampling(options, batch.num_inference_steps)
        payload: dict[str, Any] = {
            "request_id": batch.request_id,
            "parameters": {
                "num_inference_steps": sampling.num_inference_steps,
                "temperature": sampling.temperature,
                "top_p": sampling.top_p,
                "num_traj_samples": sampling.num_samples,
            },
        }
        if batch.is_warmup:
            payload["actions"] = [
                [0.0] * self.config.output_action_dim
            ] * self.config.action_horizon
            return OutputBatch(output=[payload], metrics=batch.metrics)

        timings: dict[str, float] = {}
        start = perf_counter()
        try:
            observation = parse_observation(
                request.get("observation") or {}, num_frames=self.config.num_frames
            )
            inputs = self.processor(observation)
        except ValueError as exc:
            raise ValueError(f"invalid Alpamayo 2 observation: {exc}") from exc
        timings["preprocess_ms"] = (perf_counter() - start) * 1000

        device = self.model.lm_head.weight.device
        generator = torch.Generator(device=device).manual_seed(
            _request_seed(batch, self.config.inference_seed)
        )
        result = self.model.predict(
            inputs,
            observation.history_xyz,
            observation.history_rot,
            sampling,
            generator=generator,
        )
        timings.update(result.timings)

        xyz = result.xyz.float().cpu().numpy()
        rot = result.rot.float().cpu().numpy()
        if sampling.num_samples == 1:
            xyz, rot = xyz[0], rot[0]
        numpy_output = options.get("output_format") == "numpy"
        payload["actions"] = xyz if numpy_output else xyz.tolist()
        reasoning = [
            self.processor.decode_reasoning(tokens) for tokens in result.generated
        ]
        payload["extras"] = {
            "rotation": rot if numpy_output else rot.tolist(),
            "chain_of_causation": [r["cot"] for r in reasoning],
            "meta_action": [r["meta_action"] for r in reasoning],
            "reasoning_tokens": [len(tokens) for tokens in result.generated],
            "cameras": observation.cameras,
        }
        if options.get("return_timing", True):
            payload["timings"] = timings
        return OutputBatch(output=[payload], metrics=batch.metrics)


class Alpamayo2Pipeline(ComposedPipelineBase):
    """SGLang Diffusion pipeline for NVIDIA Alpamayo 2 Super."""

    pipeline_name = "Alpamayo2Pipeline"
    pipeline_config_cls = Alpamayo2PipelineConfig
    sampling_params_cls = Alpamayo2SamplingParams
    _required_config_modules: list[str] = []

    def validate_disagg_role(self, role: RoleType) -> None:
        if role != RoleType.MONOLITHIC:
            raise ValueError("Alpamayo2Pipeline requires monolithic execution")

    def load_modules(
        self,
        server_args: ServerArgs,
        loaded_modules: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if loaded_modules is not None:
            return loaded_modules
        config: Alpamayo2PipelineConfig = server_args.pipeline_config
        local_path = maybe_download_model(
            self.model_path,
            force_diffusers_model=False,
            allow_patterns=["*.json", "*.jinja", "*.txt", "*.safetensors"],
            revision=server_args.revision,
        )
        checkpoint_config = Alpamayo2Model.read_config(local_path)
        dtype = _DTYPES[config.materialize_dtype.lower()]
        device = get_local_torch_device()
        start = perf_counter()
        with set_default_torch_dtype(dtype), torch.device(device):
            model = Alpamayo2Model(
                checkpoint_config, use_tensor_parallel=server_args.tp_size > 1
            )
        files = sorted(str(p) for p in Path(local_path).glob("*.safetensors"))
        model.load_weights(safetensors_weights_iterator(files, to_cpu=False))
        model.eval().requires_grad_(False)
        # Graph capture does not cover the tensor-parallel collectives yet.
        model.use_cuda_graph = (
            config.enable_cuda_graph
            and device.type == "cuda"
            and (server_args.tp_size or 1) <= 1
        )
        generation_config = Path(local_path) / "generation_config.json"
        if generation_config.exists():
            eos = json.loads(generation_config.read_text()).get("eos_token_id") or []
            model.set_text_eos_ids([eos] if isinstance(eos, int) else eos)
        processor = Alpamayo2InputProcessor(local_path, checkpoint_config)
        logger.info(
            "Loaded Alpamayo 2 from %s in %.1f s (dtype=%s, tp=%d, cuda_graph=%s)",
            local_path,
            perf_counter() - start,
            dtype,
            server_args.tp_size,
            model.use_cuda_graph,
        )
        return {"alpamayo2_model": model, "alpamayo2_processor": processor}

    def create_pipeline_stages(self, server_args: ServerArgs) -> None:
        self.add_stage(
            Alpamayo2TrajectoryStage(
                self.get_module("alpamayo2_model"),
                self.get_module("alpamayo2_processor"),
                server_args.pipeline_config,
            ),
            "alpamayo2_trajectory",
        )


EntryClass = Alpamayo2Pipeline
