from types import MappingProxyType

import torch

from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.mrope_rope_index import (
    _glm4v_uses_mrope,
    get_rope_index_glm4v,
)
from sglang.srt.multimodal.serving_preprocessing import retry_on_cpu_after_gpu_oom
from sglang.srt.multimodal.token_space_mm_process.process_strategy import (
    TokenSpaceProcessStrategy,
)
from sglang.srt.multimodal.token_space_mm_process.serving_spec import (
    TokenSpaceServingSpec,
)

_GLM5_NEXT_MODELS = ("Glm5NextForConditionalGeneration",)


class Glm5NextTokenSpaceServingSpec(TokenSpaceServingSpec):
    models = _GLM5_NEXT_MODELS
    pixel_values_in_model_dtype = True

    def build_mm_tokens(self, processor):
        # Keep serving imports out of trainer registration.
        from sglang.srt.multimodal.processors.base_processor import (
            MultimodalSpecialTokens,
        )

        return MultimodalSpecialTokens(
            image_token="<|image|>",
            image_token_id=self.hf_config.image_token_id,
        ).build(processor)


class Glm5NextTokenSpaceProcessStrategy(TokenSpaceProcessStrategy):
    """Expand each GLM-5.3 <|image|> in place, preserving caller BOS and delimiters."""

    models = _GLM5_NEXT_MODELS
    smart_rgb_conversion = True
    mm_item_fields = MappingProxyType(
        {"pixel_values": Modality.IMAGE, "image_grid_thw": Modality.IMAGE}
    )
    mm_feature_fields = frozenset({"pixel_values"})

    def __init__(self, hf_config, processor, *, mm_process_config=None):
        super().__init__(hf_config, processor, mm_process_config=mm_process_config)
        if getattr(processor, "image_processor", None) is None:
            raise ValueError(
                "GLM-5.3 token-space processing requires Glm5NextProcessor "
                f"(transformers>=5.19), got {type(processor).__name__}"
            )
        self.mm_token_expansion_params = {
            "image_token_id": hf_config.image_token_id,
            "merge_size": processor.image_processor.merge_size,
        }
        # HF defaults are identical across worker clones.
        merged = processor._merge_kwargs(
            processor.valid_processor_kwargs,
            tokenizer_init_kwargs=processor.tokenizer.init_kwargs,
            return_tensors="pt",
            padding=True,
        )
        self.image_config = {**merged["images_kwargs"], **self.image_config}
        self.trainer_mm_token_type_ids = merged["text_kwargs"].get(
            "return_mm_token_type_ids", False
        )

    def process_image(self, image, processor, preprocess_kwargs, **kwargs):
        kwargs.update(preprocess_kwargs)
        device = kwargs.get("device")
        if device is not None and torch.device(device).type != "cuda":
            device = None
        return retry_on_cpu_after_gpu_oom(
            lambda: dict(processor.image_processor([image], **kwargs)),
            lambda: dict(
                processor.image_processor([image], **{**kwargs, "device": "cpu"})
            ),
            device=device,
            what="GLM-5.3 image processing",
        )

    def process_video(self, video, processor, preprocess_kwargs, **kwargs):
        # shortcut: reject video until we support timestamped image-token runs.
        raise ValueError("GLM-5.3 token-space processing does not support video")

    def get_mm_token_expansion_spec(self, media_features, *, encode_expansion_text):
        image_id = self.mm_token_expansion_params["image_token_id"]
        merge = self.mm_token_expansion_params["merge_size"]
        return {
            image_id: [
                [image_id] * (t * (h // merge) * (w // merge))
                for t, h, w in media_features.get("image_grid_thw", ())
            ]
        }

    def compute_mrope_positions(self, output):
        if not _glm4v_uses_mrope(self.hf_config):
            return None, None

        input_ids = torch.as_tensor(output["input_ids"], dtype=torch.long)
        positions, delta = get_rope_index_glm4v(
            input_ids=input_ids.reshape(1, -1),
            hf_config=self.hf_config,
            image_grid_thw=output.get("image_grid_thw"),
            video_grid_thw=None,
            attention_mask=None,
        )
        return positions.squeeze(1), delta
