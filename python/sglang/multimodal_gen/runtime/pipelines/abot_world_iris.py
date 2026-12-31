# SPDX-License-Identifier: Apache-2.0
"""Offline and interactive image + keyboard actions to video for ABot-World 0.5 Iris."""

from pathlib import Path

import torch
from transformers import AutoTokenizer

from sglang.multimodal_gen.configs.pipeline_configs.abot_world_iris import (
    IrisPipelineConfig,
)
from sglang.multimodal_gen.configs.sample.abot_world_iris import IrisSamplingParams
from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.loader.fsdp_load import maybe_load_fsdp_model
from sglang.multimodal_gen.runtime.loader.utils import (
    get_memory_usage_of_component,
    initialize_model,
)
from sglang.multimodal_gen.runtime.loader.wan_vae_weights import map_wan22_vae_key
from sglang.multimodal_gen.runtime.loader.weights.hub import maybe_download_model
from sglang.multimodal_gen.runtime.models.dits.abot_world_iris import (
    IrisTransformer3DModel,
)
from sglang.multimodal_gen.runtime.models.encoders.t5 import UMT5EncoderModel
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_self_forcing_flow_match import (
    SelfForcingFlowMatchScheduler,
)
from sglang.multimodal_gen.runtime.models.vaes.abot_world_iris import IrisWanVAE
from sglang.multimodal_gen.runtime.pipelines.wan_causal_dmd_pipeline import (
    WanCausalDMDPipeline,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.abot_world_iris import (
    IrisDenoisingStage,
    IrisFirstFrameStage,
    IrisInputStage,
    IrisTextEncodingStage,
    IrisTextQKVMethod,
)


class ABotWorldIrisPipeline(WanCausalDMDPipeline):
    pipeline_name = "ABotWorldIrisPipeline"
    pipeline_config_cls = IrisPipelineConfig
    sampling_params_cls = IrisSamplingParams

    def load_modules(self, server_args, loaded_modules=None):
        if loaded_modules is not None:
            return loaded_modules
        config = server_args.pipeline_config
        dit_name = "diffusion_pytorch_model.safetensors"
        text_name = "models_t5_umt5-xxl-enc-bf16.pth"
        vae_name = "Wan2.2_VAE.pth"
        root = Path(
            maybe_download_model(
                self.model_path,
                revision=server_args.revision,
                allow_patterns=[dit_name, text_name, vae_name, "google/umt5-xxl/*"],
            )
        )
        device = get_local_torch_device()
        transformer = maybe_load_fsdp_model(
            model_cls=IrisTransformer3DModel,
            init_params={"config": config.dit_config, "hf_config": {}},
            weight_dir_list=[str(root / dit_name)],
            device=device,
            hsdp_replicate_dim=server_args.hsdp_replicate_dim,
            hsdp_shard_dim=server_args.hsdp_shard_dim,
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            component_starts_on_cpu=server_args.should_start_component_on_cpu(
                "transformer"
            ),
            fsdp_inference=server_args.should_use_fsdp_for_component("transformer"),
            pin_cpu_memory=server_args.pin_cpu_memory,
            strict=True,
        )
        with torch.device("meta"):
            vae = IrisWanVAE(config.vae_config)
        state = torch.load(
            root / vae_name, map_location="cpu", mmap=True, weights_only=True
        )
        vae.load_state_dict(
            {map_wan22_vae_key(k)[0]: v for k, v in state.items()}, assign=True
        )
        vae.to(
            device="cpu"
            if server_args.should_start_component_on_cpu("vae")
            else device,
            dtype=torch.bfloat16,
        )
        text_encoder = initialize_model(
            UMT5EncoderModel,
            {"config": config.text_encoder_configs[0]},
            torch.bfloat16,
            torch.device("cpu"),
        )
        text_state = torch.load(
            root / text_name, map_location="cpu", mmap=True, weights_only=True
        )
        loaded = text_encoder.load_weights(text_state.items())
        missing = set(dict(text_encoder.named_parameters())) - loaded
        if missing:
            raise ValueError(
                f"Incomplete Iris UMT5 checkpoint, missing {sorted(missing)}"
            )
        for block in text_encoder.encoder.block:
            block.layer[0].SelfAttention.qkv_proj.quant_method = IrisTextQKVMethod()
        if not server_args.should_start_component_on_cpu("text_encoder"):
            text_encoder.to(device)
        modules = {"transformer": transformer, "vae": vae, "text_encoder": text_encoder}
        for name, module in modules.items():
            module.eval().requires_grad_(False)
            self.memory_usages[name] = get_memory_usage_of_component(module)
        modules["tokenizer"] = AutoTokenizer.from_pretrained(root / "google/umt5-xxl")
        modules["scheduler"] = SelfForcingFlowMatchScheduler(
            num_inference_steps=1000,
            shift=config.flow_shift,
            sigma_min=0.0,
            extra_one_step=True,
        )
        return modules

    def create_pipeline_stages(self, server_args):
        self.add_stage(IrisInputStage())
        self.add_stage(
            IrisTextEncodingStage(
                text_encoders=[self.get_module("text_encoder")],
                tokenizers=[self.get_module("tokenizer")],
            )
        )
        self.add_stage(IrisFirstFrameStage(self.get_module("vae")))
        self.add_stage(
            IrisDenoisingStage(
                self.get_module("transformer"), self.get_module("scheduler")
            )
        )
        self.add_standard_decoding_stage()


EntryClass = ABotWorldIrisPipeline
