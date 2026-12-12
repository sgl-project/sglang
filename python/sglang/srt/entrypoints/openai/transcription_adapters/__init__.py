# Re-export the public API from base so callers can do:
#   from ...transcription_adapters import TranscriptionAdapter, register_transcription_adapter
from sglang.srt.entrypoints.openai.transcription_adapters.base import (  # noqa: F401
    TranscriptionAdapter,
    TranscriptionPrompt,
    register_transcription_adapter,
    resolve_adapter,
)

# Import built-in adapters so they self-register via @register_transcription_adapter.
from sglang.srt.entrypoints.openai.transcription_adapters.lfm3_audio import (  # noqa: F401
    Lfm3AudioAdapter,
)
from sglang.srt.entrypoints.openai.transcription_adapters.mimo_v2_asr import (  # noqa: F401
    MiMoV2ASRAdapter,
)
from sglang.srt.entrypoints.openai.transcription_adapters.qwen3_asr import (  # noqa: F401
    Qwen3ASRAdapter,
)
from sglang.srt.entrypoints.openai.transcription_adapters.speech_lm import (  # noqa: F401
    Gemma4Adapter,
    GlmAsrAdapter,
    GraniteSpeechAdapter,
    Qwen2AudioAdapter,
    Qwen3OmniAdapter,
    SpeechLMAdapter,
)
from sglang.srt.entrypoints.openai.transcription_adapters.whisper import (  # noqa: F401
    WhisperAdapter,
)

__all__ = [
    "TranscriptionAdapter",
    "TranscriptionPrompt",
    "register_transcription_adapter",
    "resolve_adapter",
    "WhisperAdapter",
    "Qwen3ASRAdapter",
    "MiMoV2ASRAdapter",
    "SpeechLMAdapter",
    "GraniteSpeechAdapter",
    "Qwen2AudioAdapter",
    "Lfm3AudioAdapter",
    "GlmAsrAdapter",
    "Gemma4Adapter",
    "Qwen3OmniAdapter",
]
