# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from time import perf_counter
from typing import ClassVar

import torch

from sglang.multimodal_gen.configs.pipeline_configs import RDT2PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.rdt2 import (
    RDT2_VQ_REPO,
    RDT2_VQ_REVISION,
    UMI_NORMALIZER_FILE,
    UMI_NORMALIZER_REPO,
    UMI_NORMALIZER_REVISION,
)
from sglang.multimodal_gen.configs.sample import RDT2SamplingParams
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.models.vlas import RDT2Policy
from sglang.multimodal_gen.runtime.models.vlas.rdt2_policy import backbone_shards
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.rdt2_preprocess import (
    RDT2Processor,
    collate_observations,
    load_action_normalizer,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.vla import (
    VLAObservationPreprocessStage,
    vla_action_output,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
    hf_hub_download,
    maybe_download_model,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.precision import precision_to_dtype

logger = init_logger(__name__)

_BACKBONE_METADATA = ["config.json", "model.safetensors.index.json"]
_EXPERT_FILES = ["config.json", "model.safetensors", "pytorch_model.bin"]


def _local(spec: str) -> Path | None:
    path = Path(spec).expanduser()
    return path if path.exists() else None


def _download(spec: str, revision: str | None, patterns: list[str]) -> Path:
    local = _local(spec)
    if local is not None:
        return local
    return Path(maybe_download_model(spec, revision=revision, allow_patterns=patterns))


def _download_backbone(spec: str, revision: str | None, num_layers: int) -> Path:
    """Fetch the shards holding the vision tower and the cross-attended layers."""
    root = _download(spec, revision, _BACKBONE_METADATA)
    index = root / "model.safetensors.index.json"
    shards = (
        backbone_shards(index, num_layers) if index.is_file() else ["*.safetensors"]
    )
    return _download(spec, revision, _BACKBONE_METADATA + shards)


def _hub_file(repo: str, filename: str, revision: str | None) -> Path:
    try:
        return Path(hf_hub_download(repo, filename, revision=revision))
    except Exception as error:
        raise ValueError(
            f"Cannot fetch the RDT2 action normalizer {filename} from {repo}; "
            "set normalizer_path to a local copy"
        ) from error


def _is_qwen2_5_vl_dir(path: Path) -> bool:
    try:
        config = json.loads((path / "config.json").read_bytes())
    except (OSError, ValueError):
        return False
    return config.get("model_type") == "qwen2_5_vl" and any(path.glob("*.safetensors"))


class RDT2ActionStage(PipelineStage):
    def __init__(self, model: RDT2Policy, processor: RDT2Processor):
        super().__init__()
        self.model = model
        self.processor = processor

    def forward(self, batch: Req, server_args: ServerArgs) -> OutputBatch:
        start = perf_counter()
        request = batch.extra["vla"]
        noise = self.model.make_noise(request["observation"]["noise"], batch.seed)
        actions = self.model.predict(
            request["observation_batch"],
            noise[None],
            num_steps=batch.num_inference_steps,
            enable_cuda_graph=request["options"]["enable_cuda_graph"],
        )
        return vla_action_output(
            batch, self.processor.decode(actions)[0].numpy(), start
        )

    def run_grouped_requests(self, batches, server_args):
        # Requests share one backbone pass when their prompts tokenize to the
        # same length, so no padding changes the attention kernels.
        results = [None] * len(batches)
        for (steps, _), group in self._group_requests_by_fingerprint(
            batches,
            lambda req: (
                req.num_inference_steps,
                tuple(req.extra["vla"]["observation_batch"]["input_ids"].shape),
            ),
        ):
            if len(group) == 1:
                index, req = group[0]
                results[index] = self(req, server_args)
                continue
            start = perf_counter()
            states = [req.extra["vla"] for _, req in group]
            noise = torch.stack(
                [
                    self.model.make_noise(s["observation"]["noise"], req.seed)
                    for s, (_, req) in zip(states, group, strict=True)
                ]
            )
            actions = self.model.predict(
                collate_observations([s["observation_batch"] for s in states]),
                noise,
                num_steps=steps,
                enable_cuda_graph=all(
                    s["options"]["enable_cuda_graph"] for s in states
                ),
            )
            rows = self.processor.decode(actions).numpy()
            for (index, req), row in zip(group, rows, strict=True):
                results[index] = vla_action_output(req, row, start)
        return results


class RDT2Pipeline(ComposedPipelineBase):
    """Serve the RDT2-FM flow-matching action expert on its RDT2-VQ backbone."""

    pipeline_name = "RDT2Pipeline"
    pipeline_config_cls = RDT2PipelineConfig
    sampling_params_cls = RDT2SamplingParams
    _required_config_modules: ClassVar[list[str]] = []

    def validate_disagg_role(self, role: RoleType) -> None:
        if role != RoleType.MONOLITHIC:
            raise ValueError("RDT2 requires a monolithic worker")

    def _package_root(self, server_args: ServerArgs, patterns: list[str]) -> Path:
        return _download(self.model_path, server_args.revision, patterns)

    def load_modules(self, server_args: ServerArgs, loaded_modules=None):
        if loaded_modules is not None:
            return loaded_modules
        device = get_local_torch_device()
        if device.type != "cuda":
            raise ValueError("RDT2 serving requires a CUDA GPU")
        config: RDT2PipelineConfig = server_args.pipeline_config
        subdir = config.expert_subdir
        prefix = f"{subdir}/" if subdir else ""
        root = self._package_root(server_args, [prefix + f for f in _EXPERT_FILES])
        expert_dir = root / subdir if subdir else root
        expert_config = json.loads((expert_dir / "config.json").read_bytes())
        backbone_dir = self._backbone_dir(server_args, config, root)
        logger.info(
            "Loading RDT2 expert from %s, backbone from %s", expert_dir, backbone_dir
        )
        with torch.inference_mode(False), torch.no_grad():
            model = RDT2Policy.from_pretrained(
                expert_dir=expert_dir,
                expert_config=expert_config,
                backbone_dir=backbone_dir,
                device=device,
                dtype=precision_to_dtype(config.dit_precision, "dit_precision"),
                enable_action_cuda_graph=config.enable_action_cuda_graph,
            )
        return {"policy": model}

    def _backbone_dir(self, server_args, config, root: Path) -> Path:
        layers = config.num_backbone_layers
        override = server_args.component_paths.get("vlm") or config.vlm_path
        if override is not None:
            return _download_backbone(override, config.vlm_revision, layers)
        if config.expert_subdir:
            # Fine-tunes that ship the backbone beside fm/.
            root = _download_backbone(self.model_path, server_args.revision, layers)
            if _is_qwen2_5_vl_dir(root):
                return root
            logger.warning(
                "%s has %s/ but no Qwen2.5-VL weights at its root; using %s",
                self.model_path,
                config.expert_subdir,
                RDT2_VQ_REPO,
            )
        return _download_backbone(RDT2_VQ_REPO, RDT2_VQ_REVISION, layers)

    def _normalizer_file(self, server_args, config: RDT2PipelineConfig) -> Path:
        spec = config.normalizer_path
        if spec is None:
            if config.action_dim != 20:
                raise ValueError(
                    "This RDT2 expert needs its action normalizer: set "
                    "normalizer_path or return_normalized_actions"
                )
            logger.info("Using the UMI action normalizer for a 20-d expert")
            return _hub_file(
                UMI_NORMALIZER_REPO, UMI_NORMALIZER_FILE, UMI_NORMALIZER_REVISION
            )
        path = Path(spec).expanduser()
        if path.is_absolute():
            return path
        # A relative path names a file of the checkpoint.
        root = _local(self.model_path)
        if root is not None:
            return root / path
        return _hub_file(self.model_path, spec, server_args.revision)

    def initialize_pipeline(self, server_args: ServerArgs) -> None:
        config: RDT2PipelineConfig = server_args.pipeline_config
        normalizer = None
        if not config.return_normalized_actions:
            normalizer = load_action_normalizer(
                self._normalizer_file(server_args, config), config.action_dim
            )
        self.processor = RDT2Processor.from_pretrained(
            config.processor_path,
            config.resolved_processor_revision(),
            image_keys=config.image_keys,
            state_dim=config.state_dim,
            action_dim=config.action_dim,
            normalizer=normalizer,
        )

    def create_pipeline_stages(self, server_args: ServerArgs):
        self.add_stage(VLAObservationPreprocessStage(self.processor), "rdt2_preprocess")
        self.add_stage(
            RDT2ActionStage(self.get_module("policy"), self.processor), "action_policy"
        )


EntryClass = RDT2Pipeline
