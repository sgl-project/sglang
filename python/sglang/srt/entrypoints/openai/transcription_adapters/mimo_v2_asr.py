from __future__ import annotations

from sglang.srt.entrypoints.openai.protocol import (
    TranscriptionRequest,
    TranscriptionUsage,
    TranscriptionVerboseResponse,
)
from sglang.srt.entrypoints.openai.transcription_adapters.base import (
    TranscriptionAdapter,
    register_transcription_adapter,
)


@register_transcription_adapter("MiMoV2ASR")
class MiMoV2ASRAdapter(TranscriptionAdapter):
    """Adapter for MiMo-V2-ASR."""

    _AUDIO_PLACEHOLDER = "<|sosp|><|empty|><|eosp|>"
    _EN_TEMPLATE = "Please transcribe this audio file"
    _ZH_TEMPLATE = "请将这段语音转换为文字"

    @staticmethod
    def _language_prompt(language: str | None) -> tuple[str, str]:
        lang = (language or "").strip().lower()
        if lang.startswith("zh") or "chinese" in lang:
            return "<chinese>", MiMoV2ASRAdapter._ZH_TEMPLATE
        if lang.startswith("en") or "english" in lang:
            return "<english>", MiMoV2ASRAdapter._EN_TEMPLATE
        # Match the official ``asr_sft`` prompt shape.  Keep the template
        # deterministic when the caller does not request a language.
        return "", MiMoV2ASRAdapter._EN_TEMPLATE

    def build_prompt(self, request: TranscriptionRequest, tokenizer) -> str:
        audio_tag, template = self._language_prompt(request.language)
        return (
            "<|im_start|>user\n"
            f"{self._AUDIO_PLACEHOLDER}"
            f"{template}"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
            f"<think>\n\n</think>\n{audio_tag}"
        )

    def build_sampling_params(self, request: TranscriptionRequest) -> dict:
        return {
            "temperature": request.temperature,
            "max_new_tokens": 448,
        }

    @property
    def model_sample_rate(self) -> int:
        return 24000

    def postprocess_text(self, text: str) -> str:
        return text.replace("<chinese>", "").replace("<english>", "").strip()

    def build_verbose_response(
        self,
        request: TranscriptionRequest,
        text: str,
        ret: dict,
        tokenizer,
        usage: TranscriptionUsage,
    ) -> TranscriptionVerboseResponse:
        # MiMo-V2-ASR does not emit timestamp tokens; segments stay empty
        # until a forced-aligner path is added.
        return TranscriptionVerboseResponse(
            language=request.language or "auto",
            duration=round(request.audio_duration_s, 2),
            text=text,
            segments=[],
            usage=usage,
        )
