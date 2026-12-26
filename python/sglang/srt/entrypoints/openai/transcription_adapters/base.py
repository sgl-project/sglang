from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Union

import msgspec

from sglang.srt.entrypoints.openai.protocol import (
    TranscriptionRequest,
    TranscriptionUsage,
    TranscriptionVerboseResponse,
)


class TranscriptionPrompt(msgspec.Struct, frozen=True):
    """The ASR chat turn the server renders and sends as the request text.

    ``content_format`` picks how the audio placeholder gets into the turn:
    ``"parts"`` passes ``[audio, text]`` content parts to the HF processor's chat
    template, which emits the placeholder itself; ``"text"`` inlines the
    processor's audio token into a string turn rendered by the tokenizer's chat
    template, for templates that only take string content.
    """

    instruction: str
    audio_first: bool = True
    system: Optional[str] = None
    content_format: str = "text"


class TranscriptionAdapter(ABC):
    """Abstract base for model-specific transcription logic.

    Subclass this and decorate with ``@register_transcription_adapter("Key")``
    to add support for a new ASR model. Decoder-only speech LMs that only need a
    prompt, sampling settings and output cleanup subclass ``SpeechLMAdapter``
    (``speech_lm.py``) and set data attributes; Whisper and Qwen3-ASR keep their
    own modules.
    """

    @abstractmethod
    def build_sampling_params(self, request: TranscriptionRequest) -> dict:
        """Return the ``sampling_params`` dict for ``GenerateReqInput``."""

    def build_prompt(
        self, request: TranscriptionRequest, tokenizer
    ) -> Union[str, TranscriptionPrompt]:
        """The request text, or a ``TranscriptionPrompt`` for the server to render.

        A ``TranscriptionPrompt`` is rendered with the model's own chat template
        (see ``SpeechLMAdapter``). Empty text, the default, leaves the prompt to
        the multimodal processor, as Whisper, Qwen3-ASR and MiMo-V2-ASR need for
        their decoder prefixes.
        """
        return ""

    @property
    def supports_language_detection(self) -> bool:
        """Whether this model supports automatic language detection.

        When True, the adapter must implement the fused autodetect methods
        and the standalone detection methods below.
        """
        return False

    # -- Fused detect+transcribe (used by the server) ----------------------

    def build_fused_autodetect_params(self, request) -> dict:
        """Return ``sampling_params`` dict for a fused detect+transcribe request.

        Uses structured generation (``regex``) to constrain the output prefix
        to a valid language + task token sequence while allowing free
        transcription afterwards — all in a single request.
        """
        raise NotImplementedError

    @staticmethod
    def parse_fused_output(
        text: str, *, ts_variant: bool = False, strip: bool = True
    ) -> tuple[Optional[str], Optional[str]]:
        """Parse the fused output into ``(language_code, user_visible_text)``.

        Called by both streaming and non-streaming handlers with the same
        contract. ``ts_variant`` indicates which forced-prefix shape was
        requested (the caller knows from ``request.timestamp_granularities``);
        adapters use it to disambiguate variants whose detokenized prefix
        differs in shape from their token-id prefix.

        * ``(None, None)`` — the forced prefix is not yet locatable.
          Streaming callers keep buffering; non-streaming / end-of-stream
          callers treat this as a parse failure and fall back to
          ``strip_special_tokens`` on the raw text.
        * ``(lang, visible)`` — prefix parsed. ``visible`` is fully
          user-visible (prefix removed, embedded special tokens scrubbed).
          It must grow monotonically across cumulative streaming snapshots
          so callers can compute deltas against it directly.
        """
        raise NotImplementedError

    @staticmethod
    def strip_special_tokens(text: str) -> str:
        """Best-effort scrub of model-specific special-token strings.

        Used as a fallback when ``parse_fused_output`` reports a parse
        failure (e.g. FSM abort). Default is an identity pass-through;
        adapters that request generation with ``skip_special_tokens=False``
        should override to strip their special-token syntax.
        """
        return text

    @property
    def max_audio_clip_s(self) -> Optional[float]:
        """Maximum audio duration (seconds) the model can ingest per request.

        Audio longer than this is split at low-energy points into
        contiguous chunks (see ``audio_chunking.split_audio_energy_aware``),
        transcribed as independent requests, and stitched back in order.
        ``None`` disables chunking.
        """
        return None

    @property
    def supports_chunked_streaming(self) -> bool:
        """Whether this model uses chunk-based streaming instead of token-level streaming."""
        return False

    @property
    def model_sample_rate(self) -> int:
        """Target sample rate in Hz the model expects. Realtime WS path
        resamples client PCM to this rate before chunking. Default 16000
        matches Whisper / Qwen3-ASR; override for models expecting other rates.
        """
        return 16000

    @property
    def prompt_template(self) -> str:
        """Prompt template for chunked streaming requests.

        Only used when ``supports_chunked_streaming`` is True.
        The default returns an empty string.
        """
        return ""

    @property
    def chunked_streaming_config(self) -> dict:
        """Parameters for ``StreamingASRState`` when using chunked streaming.

        Only used when ``supports_chunked_streaming`` is True.
        Keys: ``chunk_size_sec``, ``unfixed_chunk_num``, ``unfixed_token_num``.
        """
        return {}

    def postprocess_text(self, text: str) -> str:
        """Strip model-specific markers from raw decoded text.

        The default implementation is a no-op pass-through.
        """
        return text

    def chunk_separator(self, left: str, right: str) -> str:
        """Text to insert between the transcripts of two adjacent audio chunks.

        The default inserts nothing: Whisper-style decoders emit the boundary
        whitespace themselves (a leading space for spaced scripts, none for
        spaceless ones).
        """
        return ""

    @abstractmethod
    def build_verbose_response(
        self,
        request: TranscriptionRequest,
        text: str,
        ret: dict,
        tokenizer,
        usage: TranscriptionUsage,
    ) -> TranscriptionVerboseResponse:
        """Build a ``verbose_json`` response with segments / timestamps."""

    def build_verbose_response_chunked(
        self,
        request: TranscriptionRequest,
        text: str,
        rets: List[dict],
        chunk_offsets_s: List[float],
        tokenizer,
        usage: TranscriptionUsage,
    ) -> TranscriptionVerboseResponse:
        """Build a ``verbose_json`` response from multiple chunk results.

        Called instead of ``build_verbose_response`` when the audio was
        longer than ``max_audio_clip_s`` and split into chunks;
        ``chunk_offsets_s[i]`` is chunk *i*'s start time in the original
        audio. The default implementation returns the stitched text with
        no segment timing.
        """
        return TranscriptionVerboseResponse(
            language=request.language,
            duration=round(request.audio_duration_s, 2),
            text=text,
            segments=[],
            usage=usage,
        )


_ADAPTER_REGISTRY: dict[str, type[TranscriptionAdapter]] = {}
# ``SpeechLMAdapter`` is registered under this key, which no HF architecture name
# contains, and serves every architecture without a matching adapter. Whisper's
# adapter adds sampling keys only the Whisper processor consumes.
_DEFAULT_ADAPTER_KEY = "__speech_lm_default__"


def register_transcription_adapter(
    key: str,
) -> callable:
    """Class decorator that registers a ``TranscriptionAdapter`` subclass.

    *key* is matched as a substring against the model's HF ``architectures``
    list at init time (e.g. ``"Whisper"`` matches
    ``"WhisperForConditionalGeneration"``).
    """

    def decorator(cls: type[TranscriptionAdapter]) -> type[TranscriptionAdapter]:
        _ADAPTER_REGISTRY[key] = cls
        return cls

    return decorator


def resolve_adapter(architectures: List[str]) -> TranscriptionAdapter:
    """Pick the right adapter by matching architecture names against the registry."""
    for arch in architectures or []:
        for key, adapter_cls in _ADAPTER_REGISTRY.items():
            if key in arch:
                return adapter_cls()
    default_cls = _ADAPTER_REGISTRY.get(_DEFAULT_ADAPTER_KEY)
    if default_cls is None:
        raise RuntimeError(
            "No transcription adapters registered. "
            "Make sure 'transcription_adapters' package is importable."
        )
    return default_cls()
