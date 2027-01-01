# SPDX-License-Identifier: Apache-2.0

from time import perf_counter
from typing import ClassVar

import torch

from sglang.multimodal_gen.configs.pipeline_configs import LingBotVLA2PipelineConfig
from sglang.multimodal_gen.configs.sample import LingBotVLA2SamplingParams
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.models.vlas import LingbotVlaV2Policy
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.lingbot_vla_v2_preprocess import (
    LingBotVLA2Processor,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.vla import (
    VLAObservationPreprocessStage,
    vla_timings,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.precision import precision_to_dtype
from sglang.multimodal_gen.runtime.vla.overlap import (
    configure_overlap_graphs,
    current_overlap,
)


class LingBotActionStage(PipelineStage):
    def __init__(self, model, processor):
        super().__init__()
        self.model = model
        self.processor = processor

    def forward(self, batch: Req, server_args: ServerArgs) -> OutputBatch:
        request = batch.extra["vla"]
        options = request["options"]
        start = perf_counter()
        canonical = self.model.predict(
            request["observation_batch"],
            noise=request["observation"].get("noise"),
            num_steps=batch.num_inference_steps,
            seed=batch.seed,
            quality=batch.quality,
            enable_cuda_graph=options.get("enable_cuda_graph", True),
        )
        return self._output(batch, canonical, start)

    def run_grouped_requests(self, batches, server_args):
        results = [None] * len(batches)
        for (steps, quality), group in self._group_requests_by_fingerprint(
            batches, lambda req: (req.num_inference_steps, req.quality)
        ):
            if len(group) == 1:
                index, req = group[0]
                results[index] = self(req, server_args)
                continue
            start = perf_counter()
            states = [req.extra["vla"] for _, req in group]
            canonical = self.model.predict_grouped(
                [s["observation_batch"] for s in states],
                [s["observation"].get("noise") for s in states],
                [req.seed for _, req in group],
                steps,
                quality=quality,
                enable_cuda_graph=all(
                    s["options"].get("enable_cuda_graph", True) for s in states
                ),
            )
            if current_overlap() is None:
                canonical = self.processor.decode(canonical).numpy()
            for (index, req), row in zip(group, canonical, strict=True):
                results[index] = self._output(req, row, start)
        return results

    def _output(self, batch, actions, start):
        output = OutputBatch(output=[(actions, start)], metrics=batch.metrics)
        if current_overlap() is None:
            self.finish(batch, output)
        return output

    def finish(self, batch: Req, output: OutputBatch) -> None:
        # In overlap mode, calibration and validation must wait for the host copy.
        actions, start = output.output[0]
        if torch.is_tensor(actions):
            actions = self.processor.decode(actions).numpy()
        options = batch.extra["vla"]["options"]
        payload = {
            "request_id": batch.request_id,
            "actions": actions
            if options["output_format"] == "numpy"
            else actions.tolist(),
            "parameters": {"num_inference_steps": batch.num_inference_steps},
        }
        if options["return_timing"]:
            payload["timings"] = {
                "policy_ms": vla_timings(batch)["preprocess_ms"]
                + (perf_counter() - start) * 1000
            }
        output.output = [payload]


class LingBotVLA2Pipeline(ComposedPipelineBase):
    """Serve Robbyant's flow-matching action policy within the diffusion worker."""

    pipeline_name = "LingBotVLA2Pipeline"
    pipeline_config_cls = LingBotVLA2PipelineConfig
    sampling_params_cls = LingBotVLA2SamplingParams
    _required_config_modules: ClassVar[list[str]] = []

    def build_batch_overlap(self, scheduler, local_rank: int, gpus_per_replica: int):
        if not self.server_args.pipeline_config.enable_context_action_overlap:
            return None

        from sglang.multimodal_gen.runtime.managers.scheduler_components.vla_overlap_scheduler import (
            VLAOverlapScheduler,
        )

        return VLAOverlapScheduler.create(
            scheduler,
            local_rank,
            gpus_per_replica,
            first_stage_sms={
                ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 188): 176,
            },
            can_overlap=lambda req: isinstance(
                req.sampling_params, LingBotVLA2SamplingParams
            ),
            finish=self.get_stage("action_policy").finish,
        )

    def validate_disagg_role(self, role: RoleType) -> None:
        if role != RoleType.MONOLITHIC:
            raise ValueError("LingBot-VLA-2.0 requires a monolithic worker")

    def load_modules(self, server_args: ServerArgs, loaded_modules=None):
        if loaded_modules is not None:
            return loaded_modules
        device = get_local_torch_device()
        if device.type != "cuda":
            raise ValueError("LingBot-VLA-2.0 serving requires a CUDA GPU")
        config = server_args.pipeline_config
        with torch.inference_mode(False), torch.no_grad():
            model = LingbotVlaV2Policy.from_pretrained(
                self.model_path,
                device=device,
                revision=server_args.revision,
                inputs_normalized=config.inputs_normalized,
                enable_action_cuda_graph=config.enable_action_cuda_graph,
                dtype=precision_to_dtype(config.dit_precision, "dit_precision"),
            )
        return {"policy": model}

    def initialize_pipeline(self, server_args: ServerArgs) -> None:
        config = server_args.pipeline_config
        if config.enable_context_action_overlap:
            model = self.get_module("policy")
            configure_overlap_graphs(
                model.device, model.action_graph, model.grouped_action_graph
            )
        self.processor = LingBotVLA2Processor.from_pretrained(
            robotwin=not config.inputs_normalized, image_size=config.image_size[0]
        )

    def create_pipeline_stages(self, server_args: ServerArgs):
        self.add_stage(
            VLAObservationPreprocessStage(self.processor), "lingbot_preprocess"
        )
        self.add_stage(
            LingBotActionStage(self.get_module("policy"), self.processor),
            "action_policy",
        )


EntryClass = LingBotVLA2Pipeline
