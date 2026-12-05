from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor

from sglang.srt.entrypoints.openai.protocol import (
    TranscriptionRequest,
    TranscriptionSegment,
    TranscriptionUsage,
    TranscriptionVerboseResponseWithWords,
    TranscriptionWord,
)
from sglang.srt.entrypoints.openai.streaming_asr import needs_space
from sglang.srt.entrypoints.openai.transcription_adapters.qwen3_asr import (
    Qwen3ASRAdapter,
)


class Qwen3WordAligner:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = None
        # The processor and CPU model are shared by requests in this HTTP worker.
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr-align")

    async def align(
        self,
        request: TranscriptionRequest,
        results: list[dict],
        usage: TranscriptionUsage,
    ) -> TranscriptionVerboseResponseWithWords:
        return await asyncio.get_running_loop().run_in_executor(
            self._worker, self._align, request, results, usage
        )

    def _align(self, request, results, usage):
        from sglang.srt.multimodal.media_io import load_audio

        chunks = getattr(request, "_audio_chunks", [request.audio_data])
        offsets = getattr(request, "_chunk_offsets_s", [0.0])
        segments = []
        words = []
        text = ""
        language = request.language
        for audio, offset, result in zip(chunks, offsets, results, strict=True):
            finish_reason = result.get("meta_info", {}).get("finish_reason") or {}
            if finish_reason.get("type") == "length":
                raise ValueError(
                    "The transcript reached the decoding limit before alignment. "
                    "Use a shorter recording or increase the model context length."
                )
            detected, transcript = Qwen3ASRAdapter.split_output(result.get("text", ""))
            if not transcript.strip():
                continue
            clip_language = request.language or detected
            if not clip_language:
                raise ValueError(
                    "Could not detect a language for word timestamps. "
                    "Pass the transcription language explicitly."
                )
            if needs_space(text, transcript):
                text += " "
            text += transcript
            language = language or detected
            aligned = self._align_clip(
                load_audio(audio, sr=16000, mono=True), transcript, clip_language
            )
            chunk_words = [
                TranscriptionWord(
                    word=item["text"],
                    start=offset + item["start_time"],
                    end=offset + item["end_time"],
                )
                for item in aligned
            ]
            if chunk_words and "segment" in request.timestamp_granularities:
                segments.append(
                    TranscriptionSegment(
                        id=len(segments),
                        text=transcript,
                        start=chunk_words[0].start,
                        end=chunk_words[-1].end,
                    )
                )
            words.extend(chunk_words)
        return TranscriptionVerboseResponseWithWords(
            text=text,
            language=language,
            duration=round(request.audio_duration_s, 2),
            segments=segments,
            words=words,
            usage=usage,
        )

    def _align_clip(self, waveform, transcript, language):
        import torch
        from transformers import Qwen3ASRForTokenClassification, Qwen3ASRProcessor

        if self.model is None:
            self.processor = Qwen3ASRProcessor.from_pretrained(self.model_path)
            self.model = Qwen3ASRForTokenClassification.from_pretrained(
                self.model_path, dtype=torch.float32
            ).eval()
        inputs, word_lists = self.processor.prepare_forced_aligner_inputs(
            audio=waveform,
            transcript=transcript,
            language=language,
            return_tensors="pt",
        )
        with torch.inference_mode():
            logits = self.model(**inputs).logits
        return self.processor.decode_forced_alignment(
            logits,
            inputs.input_ids,
            word_lists,
            self.model.config.timestamp_token_id,
            self.model.config.timestamp_segment_time,
        )[0]
