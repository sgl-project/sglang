# SPDX-License-Identifier: Apache-2.0
"""SGLang diffusion pipeline for Dexmal DM1-Flash vision-language-action serving."""

from __future__ import annotations

from typing import ClassVar

import torch

from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import (
    DM1FlashPipelineConfig,
    dm1_flash_default_joint_units,
)
from sglang.multimodal_gen.configs.sample.dm1_flash import DM1FlashSamplingParams
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.distributed import (
    get_local_torch_device,
    get_tp_group,
    get_tp_rank,
    get_tp_world_size,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.ipc.shared_frames import frames_attached
from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_geometry import (
    compile_joint_planner,
)
from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_policy import (
    DM1FlashPolicy,
)
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.precision import precision_to_dtype


class DM1FlashActionStage(PipelineStage):
    """Run one DM1-Flash observation through vision, hybrid VLM, expert, and geometry."""

    def __init__(self, policy: DM1FlashPolicy) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, batch: Req, server_args: ServerArgs) -> OutputBatch:
        request = batch.extra["vla"]
        obs = request["observation"]
        options = request["options"]
        frames = [*obs["images"].values()]
        for entries in obs["history_frames"].values():
            frames.extend(frame for _, frame in entries)
        group = get_tp_group().cpu_group if self.policy.tp_size > 1 else None
        if not frames_attached(frames, group):
            raise RuntimeError("DM1-Flash could not map the shared camera frames")
        result = self.policy.predict(
            instruction=obs["prompt"],
            images=obs["images"],
            state=obs["state"],
            robot=obs["robot"],
            mode=obs["mode"],
            control=obs["control"],
            state_space=obs["state_space"],
            history_frames=obs.get("history_frames"),
            history_steps=obs.get("history_steps"),
            current_action_step=obs.get("current_action_step", 0),
            noise=obs.get("noise"),
            seed=batch.seed,
            num_inference_steps=batch.num_inference_steps,
            max_cot_tokens=obs["max_cot_tokens"],
            enable_cuda_graph=options.get("enable_cuda_graph", True),
            joint_units=obs.get(
                "joint_units",
                dm1_flash_default_joint_units(obs["robot"], obs["state_space"]),
            ),
            calibration=obs.get("calibration"),
            franka_rpy=obs.get("franka_rpy", False),
            yam_joint_values=obs.get("yam_joint_values"),
            include_joint_commands=obs.get("include_joint_commands", False),
            include_ik_diagnostics=obs.get("include_ik_diagnostics", False),
            include_history_diagnostics=obs.get("include_history_diagnostics", False),
            so101_eef_joint=obs.get("so101_eef_joint", False),
        )
        actions = result["actions"]
        payload = {
            "request_id": batch.request_id,
            "actions": actions
            if options["output_format"] == "numpy"
            else actions.tolist(),
            "parameters": {
                "num_inference_steps": batch.num_inference_steps,
                "mode": obs["mode"],
                "robot": obs["robot"],
                "control": obs["control"],
            },
            "extras": {
                "dexinf": result["dexinf"],
                "cot": result["cot"],
            },
        }
        if options["return_timing"]:
            payload["timings"] = result["timings"]
        return OutputBatch(output=[payload], metrics=batch.metrics)


class DM1FlashPipeline(ComposedPipelineBase):
    """Serve Dexmal DM1-Flash across single-GPU or TP/DP diffusion workers."""

    pipeline_name = "DM1FlashPipeline"
    pipeline_config_cls = DM1FlashPipelineConfig
    sampling_params_cls = DM1FlashSamplingParams
    _required_config_modules: ClassVar[list[str]] = []

    def validate_disagg_role(self, role: RoleType) -> None:
        if role != RoleType.MONOLITHIC:
            raise ValueError("DM1-Flash requires monolithic diffusion workers")

    def load_modules(self, server_args: ServerArgs, loaded_modules=None):
        if loaded_modules is not None:
            return loaded_modules
        device = get_local_torch_device()
        if device.type != "cuda":
            raise ValueError("DM1-Flash serving requires a CUDA GPU")
        config = server_args.pipeline_config
        tp_size = get_tp_world_size() if model_parallel_is_initialized() else 1
        tp_rank = get_tp_rank() if model_parallel_is_initialized() else 0
        with torch.inference_mode(False), torch.no_grad():
            policy = DM1FlashPolicy.from_pretrained(
                self.model_path,
                device=device,
                dtype=precision_to_dtype(config.dit_precision, "dit_precision"),
                enable_action_cuda_graph=config.enable_action_cuda_graph,
                revision=server_args.revision,
                tp_size=tp_size,
                tp_rank=tp_rank,
                vision_feature_cache_bytes=config.vision_feature_cache_bytes,
            )
            if config.enable_action_cuda_graph:
                policy.warmup_cuda_graphs()
        compile_joint_planner()
        return {"policy": policy}

    def create_pipeline_stages(self, server_args: ServerArgs) -> None:
        self.add_stage(
            DM1FlashActionStage(self.get_module("policy")),
            "dm1_flash_action_policy",
        )


EntryClass = DM1FlashPipeline
