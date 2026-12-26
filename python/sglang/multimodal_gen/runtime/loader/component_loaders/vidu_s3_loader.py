# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoConfig

from sglang.multimodal_gen.runtime.distributed import (
    get_decode_parallel_group_coordinator,
    get_local_torch_device,
    get_replica_group,
    get_sp_group,
    get_tp_group,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.component_loader import (
    ComponentLoader,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    RESIDENT,
)


class ViduS3TransformerLoader(ComponentLoader):
    expected_library = "diffusers"

    def component_load_precision(self, server_args, component_name):
        precision = server_args.component_precisions.get(component_name)
        if precision is None:
            return None
        variant = server_args.model_variant.split("-")[1]
        if precision != "bf16" or (
            component_name == "transformer" and variant == "pro"
        ):
            raise ValueError(
                "Vidu S3 accepts --component-precisions bf16 only for the INT8 Mini "
                "backbone and the refiners"
            )
        return precision

    def load_customized(self, component_model_path, server_args, component_name):
        model = self._build(component_model_path, server_args, component_name)
        if self.component_load_precision(server_args, component_name) == "bf16":
            # Approximate: dense BF16 weights and unquantized activations
            # instead of the checkpoint's groupwise W8A8 projections.
            from sglang.multimodal_gen.runtime.models.dits.vidu_s3.layers import (
                dequantize_int8_linears,
            )

            dequantize_int8_linears(model, torch.bfloat16)
            torch.cuda.empty_cache()
        return model

    def _build(self, component_model_path, server_args, component_name):
        from sglang.multimodal_gen.runtime.models.dits.vidu_s3.mini import (
            ViduS3DenseBackbone,
        )
        from sglang.multimodal_gen.runtime.models.dits.vidu_s3.pro import (
            ViduS3MoEBackbone,
        )
        from sglang.multimodal_gen.runtime.models.dits.vidu_s3.refiner import (
            ViduS3DenseRefiner,
        )

        task, variant = server_args.model_variant.split("-")
        kwargs = {
            "path": component_model_path,
            "task": task,
            "device": get_local_torch_device(),
        }
        group = get_replica_group().device_group
        if variant == "mini":
            group = get_sp_group().device_group
            kwargs["tp_group"] = (
                get_tp_group() if get_tp_group().world_size > 1 else None
            )
        if component_name == "transformer_2":
            return ViduS3DenseRefiner(**kwargs, cp_group=group)
        if task == "avatar":
            config = server_args.pipeline_config
            kwargs.update(
                i0_renoise_t=config.i0_renoise_t, sink_clean=config.sink_clean
            )
        if variant == "mini":
            return ViduS3DenseBackbone(
                **kwargs,
                cp_group=group,
                reuse_editing_source_kv=server_args.residency_mode(component_name)
                == RESIDENT,
            )
        return ViduS3MoEBackbone(**kwargs, tp_group=group)


class ViduS3VAELoader(ComponentLoader):
    expected_library = "diffusers"

    def load_customized(self, component_model_path, server_args, component_name):
        from sglang.multimodal_gen.runtime.models.vaes.vidu_s3 import ViduS3VideoCodec
        from sglang.multimodal_gen.runtime.utils.precision_types import (
            PRECISION_TO_TYPE,
        )

        config = server_args.pipeline_config
        root = Path(component_model_path)
        filename = "Wan2.2_VAE.pth"
        teacher = root / "local/video_vae" / filename
        if not teacher.is_file():
            teacher = Path(hf_hub_download("Wan-AI/Wan2.2-TI2V-5B", filename))
        return ViduS3VideoCodec(
            teacher,
            root / "lightvae/decoder.safetensors",
            get_decode_parallel_group_coordinator().device_group,
            config.vae_config,
            encode_dtype=PRECISION_TO_TYPE[config.vae_precision],
            decode_dtype=PRECISION_TO_TYPE[
                config.vae_decode_precision or config.vae_precision
            ],
        )


class ViduS3TextLoader(ComponentLoader):
    expected_library = "transformers"

    def load_customized(self, component_model_path, server_args, component_name):
        from sglang.multimodal_gen.configs.pipeline_configs.vidu_s3 import (
            fold_text_encoder,
            keep_unfolded_text_encoder_on_gpu,
        )
        from sglang.multimodal_gen.runtime.models.encoders.vidu_s3_text import (
            ViduS3TextEncoder,
        )

        fold = fold_text_encoder(server_args)
        self._native_load_manages_placement = (
            not fold and server_args.explicit_residency_mode(component_name) is None
        )
        config = AutoConfig.from_pretrained(component_model_path)
        config.is_encoder_decoder = False
        model = ViduS3TextEncoder.from_pretrained(
            component_model_path,
            config=config,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        if fold:
            model.shard_projections(get_replica_group())
        else:
            device = get_local_torch_device()
            if keep_unfolded_text_encoder_on_gpu(server_args, device):
                model.to(device)
        return model


class ViduS3AudioLoader(ComponentLoader):
    expected_library = ("diffusers", "transformers")

    def load_customized(self, component_model_path, server_args, component_name):
        # Without an explicit residency the small audio encoders stay on the GPU,
        # as in the reference live engine; on the CPU they take about a second
        # per request.
        self._native_load_manages_placement = (
            server_args.explicit_residency_mode(component_name) is None
        )
        device = (
            get_local_torch_device() if self._native_load_manages_placement else "cpu"
        )
        if component_name == "audio_vae":
            from sglang.multimodal_gen.runtime.models.vaes.vidu_s3_audio import (
                DacAudioVAE,
            )

            model = DacAudioVAE(component_model_path, device=device, dtype="fp32")
        else:
            from sglang.multimodal_gen.runtime.models.encoders.vidu_s3_speech import (
                Wav2Vec2Encoder,
            )

            model = Wav2Vec2Encoder(component_model_path, device=device, dtype="bf16")
        return model
