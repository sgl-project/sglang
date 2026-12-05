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
from sglang.srt.multimodal.processors.qwen3_asr import DEFAULT_ASR_PROMPT


@register_transcription_adapter("Qwen3ASR")
class Qwen3ASRAdapter(TranscriptionAdapter):
    ASR_TEXT_TAG = "<asr_text>"
    # Qwen's reference ASR implementation splits aligned audio at 180 seconds.
    word_alignment_clip_s = 180
    _decode_tokens_per_second = 15

    def configure_word_alignment(self, available_tokens: int) -> None:
        # The encoder produces at most 13 tokens per second (100 mel frames).
        # Reserve both the 256-token decoder floor and its duration-based budget.
        self.word_alignment_clip_s = min(
            self.word_alignment_clip_s,
            (available_tokens - 256) // 13,
            available_tokens // (13 + self._decode_tokens_per_second),
        )

    @property
    def supports_chunked_streaming(self) -> bool:
        return True

    @property
    def chunked_streaming_config(self) -> dict:
        # Qwen3-ASR paper (arXiv:2601.21337), Table 8 uses 4 unfixed chunks.
        # We use 2 here for lower latency; tune based on quality needs.
        # TODO: allow users to override these via API request parameters.
        return {
            "chunk_size_sec": 2.0,
            "unfixed_chunk_num": 2,
            "unfixed_token_num": 5,
        }

    @property
    def prompt_template(self) -> str:
        return DEFAULT_ASR_PROMPT

    def build_sampling_params(self, request: TranscriptionRequest) -> dict:
        temperature = request.temperature
        if temperature == 0.0:
            temperature = 0.01  # Qwen3-ASR recommended near-greedy temperature
        max_new_tokens = 256
        if "word" in (request.timestamp_granularities or []):
            # Keep enough decoder space for the longest aligned chunk. Other
            # speech-LM transcription adapters budget 15 tokens per second.
            clip_seconds = min(request.audio_duration_s, self.word_alignment_clip_s)
            max_new_tokens = max(
                max_new_tokens, int(self._decode_tokens_per_second * clip_seconds)
            )
        return {
            "temperature": temperature,
            "max_new_tokens": max_new_tokens,
        }

    @classmethod
    def split_output(cls, text: str) -> tuple[str | None, str]:
        prefix, tag, transcript = text.partition(cls.ASR_TEXT_TAG)
        if not tag:
            return None, text
        label = prefix.strip().split(maxsplit=1)
        language = (
            label[1] if len(label) == 2 and label[0].lower() == "language" else None
        )
        return language, transcript

    def postprocess_text(self, text: str) -> str:
        return self.split_output(text)[1]

    def build_verbose_response(
        self,
        request: TranscriptionRequest,
        text: str,
        ret: dict,
        tokenizer,
        usage: TranscriptionUsage,
    ) -> TranscriptionVerboseResponse:
        return TranscriptionVerboseResponse(
            language=request.language or "auto",
            duration=round(request.audio_duration_s, 2),
            text=text,
            segments=[],
            usage=usage,
        )
