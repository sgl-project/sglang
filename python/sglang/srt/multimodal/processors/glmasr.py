from sglang.srt.managers.req_types import MultimodalProcessorOutput
from sglang.srt.models.glmasr import GlmAsrForConditionalGeneration
from sglang.srt.multimodal.processors.base_processor import (
    AudioTranscriptionMixin,
    BaseMultimodalProcessor,
    _init_audio_tokens,
)


class GlmAsrProcessor(AudioTranscriptionMixin, BaseMultimodalProcessor):
    models = [GlmAsrForConditionalGeneration]

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        _init_audio_tokens(
            self,
            _processor,
            start_token="<|begin_of_audio|>",
            audio_token="<|pad|>",
            end_token="<|end_of_audio|>",
            token_regex=r"<\|begin_of_audio\|><\|pad\|><\|end_of_audio\|>",
        )

    # GLM-ASR's chat template keys on ``{"type": "audio"}`` (or any mapping
    # containing an ``audio`` key) to emit its audio placeholder span.
    _TRANSCRIPTION_CONVERSATION = [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": ""},
                {"type": "text", "text": "Transcribe the audio."},
            ],
        }
    ]

    async def process_mm_data_async(
        self,
        audio_data,
        input_text,
        **kwargs,
    ):
        prompt = self._build_transcription_prompt(input_text)
        base_output = await self.load_mm_data(
            prompt=prompt,
            audio_data=audio_data,
            multimodal_tokens=self.mm_tokens,
        )
        if base_output is None:
            return None
        mm_items, input_ids, ret = await self.process_and_combine_mm_data_async(
            base_output, self.mm_tokens
        )
        return MultimodalProcessorOutput(
            mm_items=mm_items,
            input_ids=input_ids.tolist(),
            audio_start_id=self.audio_start_id,
            audio_token_id=self.audio_token_id,
            audio_end_id=self.audio_end_id,
        )
