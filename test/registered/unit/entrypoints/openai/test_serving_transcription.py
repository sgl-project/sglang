"""Unit tests for OpenAIServingTranscription's streaming fused-autodetect path.

Exercises the streaming handler: buffer deltas until the forced-prefix
sentinel lands, emit the scrubbed user-visible text, and never leak
Whisper special tokens. Covers both streaming modes — cumulative
(``incremental_streaming_output=False``, the default) and incremental
(``incremental_streaming_output=True``).

The tests mock ``TokenizerManager.generate_request`` to yield synthetic
``text`` chunks for each of the happy, abort, and boundary cases.
Realtime session tests also cover preserving omitted transcription settings
when the client sends a partial update.
"""

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

import asyncio
import io
import json
import re
import unittest
from types import MethodType, SimpleNamespace
from typing import List
from unittest.mock import AsyncMock, Mock

import numpy as np
import soundfile as sf

from sglang.srt.entrypoints.openai.protocol import (
    TranscriptionRequest,
    TranscriptionResponse,
)
from sglang.srt.entrypoints.openai.realtime.protocol import SessionUpdateEvent
from sglang.srt.entrypoints.openai.realtime.session import RealtimeConnection
from sglang.srt.entrypoints.openai.serving_transcription import (
    OpenAIServingTranscription,
)
from sglang.srt.entrypoints.openai.transcription_adapters.qwen3_asr import (
    Qwen3ASRAdapter,
)
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.multimodal.token_space_mm_process.serving_processor import (
    TokenSpaceSGLangProcessor,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import get_or_create_event_loop
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _chunk(text: str, finish: str = None) -> dict:
    """Shape of what TokenizerManager.generate_request yields per step."""
    return {
        "text": text,
        "meta_info": {
            "finish_reason": {"type": finish} if finish else None,
        },
    }


class _MockTokenizerManager:
    """Minimal mock satisfying OpenAIServingTranscription.__init__ and stream loop."""

    def __init__(self, stream_chunks: List[dict]):
        self.model_config = Mock()
        self.model_config.hf_config = Mock()
        self.model_config.hf_config.architectures = ["WhisperForConditionalGeneration"]
        # Not a real ServerArgs, so base class sets allowed_custom_labels=None.
        # Default tests assume cumulative-text streaming (the sglang upstream
        # default); tests for incremental_streaming_output=True override this.
        self.server_args = Mock(
            incremental_streaming_output=False,
            asr_max_concurrent_sessions=32,
        )
        self.tokenizer = Mock()
        self._stream_chunks = stream_chunks

    def generate_request(self, adapted_request, raw_request):
        chunks = self._stream_chunks

        async def gen():
            for c in chunks:
                yield c

        return gen()

    def create_abort_task(self, adapted_request):
        return None


def _deltas_from_sse(sse_lines: List[str]) -> List[str]:
    """Extract ``choices[0].delta.content`` strings from a list of SSE frames."""
    out = []
    for line in sse_lines:
        if not line.startswith("data: "):
            continue
        payload = line[len("data: ") :].strip()
        if payload == "[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue
        for choice in obj.get("choices", []):
            content = (choice.get("delta") or {}).get("content")
            if content:
                out.append(content)
    return out


class TestStreamingFusedAutodetect(CustomTestCase):
    """_generate_transcription_stream with _fused_autodetect=True."""

    def setUp(self):
        # The transcription serving layer reads its config from the bags, so
        # the fixture publishes one instead of hanging values off a mock.
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", asr_max_concurrent_sessions=32),
            role="tokenizer",
        )

    def _run_stream(
        self, chunks: List[dict], fused: bool = True, ts_variant: bool = False
    ):
        tm = _MockTokenizerManager(chunks)
        serving = OpenAIServingTranscription(tm)

        kwargs = {"model": "whisper", "stream": True}
        if ts_variant:
            kwargs["timestamp_granularities"] = ["segment"]
        request = TranscriptionRequest(**kwargs)
        if fused:
            request._fused_autodetect = True
            request._fused_ts_variant = ts_variant
        adapted = GenerateReqInput(text="", modalities=["audio"])
        raw_request = Mock()

        async def drive():
            frames = []
            async for frame in serving._generate_transcription_stream(
                adapted, request, raw_request
            ):
                frames.append(frame)
            return frames

        loop = get_or_create_event_loop()
        frames = loop.run_until_complete(drive())
        return request, frames

    def test_fsm_abort_before_sentinel_emits_error_frame(self):
        # Sentinel never arrives; stream terminates on finish_reason. The
        # handler must surface this as a real SSE error frame so the client
        # can distinguish "detection failed" from "silent audio with zero
        # transcription". language stays unset.
        chunks = [
            _chunk("<|en|>"),
            _chunk("<|en|><|transcribe|>", finish="length"),
        ]
        request, frames = self._run_stream(chunks)
        self.assertEqual(_deltas_from_sse(frames), [])
        error_frames = [f for f in frames if f.startswith("data: ") and '"error"' in f]
        self.assertTrue(
            error_frames, f"expected an SSE error frame, got frames={frames!r}"
        )
        self.assertIn("language auto-detect failed", error_frames[0])
        self.assertIsNone(request.language)


class _MockChunkTokenizerManager:
    """Mock TM scripting one result list per dispatched request, in order."""

    def __init__(self, results_per_request: List):
        self.model_config = Mock()
        self.model_config.hf_config = Mock()
        self.model_config.hf_config.architectures = ["WhisperForConditionalGeneration"]
        self.server_args = Mock(
            incremental_streaming_output=False,
            asr_max_concurrent_sessions=32,
        )
        self.request_logger = Mock(log_requests=False)
        self.tokenizer = Mock()
        self.requests: List[GenerateReqInput] = []
        self.aborted: List[str] = []
        self._results = results_per_request
        self.active_dispatches = 0
        self.max_active_dispatches = 0

    def generate_request(self, adapted_request, raw_request):
        idx = len(self.requests)
        # Mimic the real generate_request assigning a rid (via
        # normalize_batch_and_arguments) so abort-by-rid is exercisable.
        adapted_request.rid = f"rid{idx}"
        self.requests.append(adapted_request)
        results = self._results[idx]

        async def gen():
            self.active_dispatches += 1
            self.max_active_dispatches = max(
                self.max_active_dispatches, self.active_dispatches
            )
            # Give concurrently scheduled generators a chance to overlap at
            # dispatch, then record that this request reached the engine.
            await asyncio.sleep(0)
            self.active_dispatches -= 1
            for r in results:
                # A bare exception entry simulates a chunk request failing.
                if isinstance(r, BaseException):
                    raise r
                yield r

        return gen()

    def abort_request(self, rid: str = "", abort_all: bool = False):
        self.aborted.append(rid)

    def create_abort_task(self, adapted_request):
        return None


def _long_wav_bytes(duration_s: float = 65.0) -> bytes:
    """A 16 kHz tone with silence gaps inside each 30 s stride's split-search
    window, so the energy-aware splitter cuts at ~29.2 s and ~58.5 s."""
    sr = 16000
    t = np.arange(int(duration_s * sr)) / sr
    wav = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    for gap_start, gap_end in ((29.2, 29.5), (58.5, 58.8)):
        wav[int(gap_start * sr) : int(gap_end * sr)] = 0.0
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV")
    return buf.getvalue()


class TestLongAudioChunkedNonStreaming(CustomTestCase):
    """Audio longer than Whisper's 30 s window must be split into chunk
    requests and the transcripts stitched in order — without chunking the
    feature extractor silently truncates everything past 30 s."""

    def setUp(self):
        # The transcription serving layer reads its config from the bags, so
        # the fixture publishes one instead of hanging values off a mock.
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", asr_max_concurrent_sessions=32),
            role="tokenizer",
        )

    def _create_transcription(self, tm, audio_bytes, language="en", **kwargs):
        serving = OpenAIServingTranscription(tm)
        loop = get_or_create_event_loop()
        return loop.run_until_complete(
            serving.create_transcription(
                audio_data=audio_bytes,
                model="whisper",
                language=language,
                response_format=kwargs.pop("response_format", "json"),
                temperature=0.0,
                stream=False,
                raw_request=Mock(),
                **kwargs,
            )
        )

    def test_long_audio_is_chunked_and_stitched(self):
        texts = [" part one.", " part two.", " part three."]
        tm = _MockChunkTokenizerManager(
            [
                [{"text": t, "meta_info": {"finish_reason": {"type": "stop"}}}]
                for t in texts
            ]
        )
        result = self._create_transcription(tm, _long_wav_bytes(65.0))

        self.assertIsInstance(result, TranscriptionResponse, result)
        # In-order plain concatenation (vLLM-parity stitching).
        self.assertEqual(result.text, " part one. part two. part three.")
        self.assertEqual(result.usage.seconds, 65)
        self.assertEqual(len(tm.requests), 3)
        self.assertEqual(tm.max_active_dispatches, 1)

        # Each chunk request is independent: own audio payload, own
        # sampling_params dict (the multimodal processor pops keys out of
        # it per request), stream=False, audio modality.
        params_ids = {id(req.sampling_params) for req in tm.requests}
        self.assertEqual(len(params_ids), len(tm.requests))
        total_samples = 0
        for req in tm.requests:
            self.assertFalse(req.stream)
            self.assertEqual(req.modalities, ["audio"])
            data, sr = sf.read(io.BytesIO(req.audio_data), dtype="float32")
            self.assertEqual(sr, 16000)
            self.assertLessEqual(len(data), 30 * 16000)
            total_samples += len(data)
        self.assertEqual(total_samples, 65 * 16000)

    def test_chunk_failure_returns_error_and_stops_dispatch(self):
        # When one chunk request fails, create_transcription must return an
        # error response (not a partial transcript), abort the in-flight
        # request, and leave later chunks undispatched.
        tm = _MockChunkTokenizerManager(
            [
                [
                    {
                        "text": " part one.",
                        "meta_info": {"finish_reason": {"type": "stop"}},
                    }
                ],
                [ValueError("chunk boom")],
                [
                    {
                        "text": " part three.",
                        "meta_info": {"finish_reason": {"type": "stop"}},
                    }
                ],
            ]
        )
        result = self._create_transcription(tm, _long_wav_bytes(65.0))
        # Error response, not a TranscriptionResponse.
        self.assertNotIsInstance(result, TranscriptionResponse)
        # Sequential dispatch means the third chunk never reaches the engine.
        self.assertEqual(len(tm.requests), 2)
        self.assertIn(tm.requests[-1].rid, tm.aborted)
        self.assertEqual(tm.max_active_dispatches, 1)

    def test_speech_lm_chunks_get_a_seam_and_a_clip_budget(self):
        # Gemma answers each 30 s clip in a fresh turn with no leading space, and
        # every clip reuses the upload's sampling params.
        texts = ["Good morning", "everyone", "and goodbye."]
        tm = _MockChunkTokenizerManager(
            [
                [{"text": t, "meta_info": {"finish_reason": {"type": "stop"}}}]
                for t in texts
            ]
        )
        tm.model_config.hf_config.architectures = ["Gemma4ForConditionalGeneration"]
        tm.mm_processor = Mock()
        tm.mm_processor.render_transcription_prompt.return_value = "<prompt>"
        result = self._create_transcription(tm, _long_wav_bytes(65.0))

        self.assertIsInstance(result, TranscriptionResponse, result)
        self.assertEqual(result.text, "Good morning everyone and goodbye.")
        self.assertEqual(result.usage.seconds, 65)
        self.assertEqual(len(tm.requests), 3)
        for req in tm.requests:
            self.assertEqual(req.text, "<prompt>")
            self.assertEqual(req.sampling_params["max_new_tokens"], 450)

    def test_chunked_fused_spaceless_script_not_space_joined(self):
        # zh/ja/th chunk texts carry no boundary whitespace; stitching must
        # not inject an ASCII space the model never emitted.
        tm = _MockChunkTokenizerManager(
            [
                [
                    {
                        "text": "<|zh|><|transcribe|><|notimestamps|>你好",
                        "meta_info": {"finish_reason": {"type": "stop"}},
                    }
                ],
                [
                    {
                        "text": "<|zh|><|transcribe|><|notimestamps|>世界",
                        "meta_info": {"finish_reason": {"type": "stop"}},
                    }
                ],
            ]
        )
        result = self._create_transcription(tm, _long_wav_bytes(40.0), language=None)
        self.assertIsInstance(result, TranscriptionResponse, result)
        self.assertEqual(result.text, "你好世界")
        self.assertEqual(len(tm.requests), 2)


class TestTranscriptionPromptThroughTokenSpaceProcessor(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", asr_max_concurrent_sessions=32),
            role="tokenizer",
        )

    def test_qwen3_omni_prompt_renders_with_token_space_processor(self):
        # --enable-token-space-processor serves Qwen3-Omni with a processor that
        # is not a BaseMultimodalProcessor; it must render the same ASR turn.
        hf_processor = Mock()
        hf_processor.apply_chat_template.side_effect = lambda messages, **_: "".join(
            "<|audio_pad|>" if part["type"] == "audio" else part["text"]
            for part in messages[-1]["content"]
        )
        # The method only reads these fields, so a namespace stands in for the
        # processor and its constructor's model and server setup.
        mm_processor = SimpleNamespace(
            _core=SimpleNamespace(
                _processor=hf_processor, _tokenizer=hf_processor.tokenizer
            ),
            mm_tokens=SimpleNamespace(
                audio_token="<|audio_pad|>",
                audio_token_regex=re.compile(re.escape("<|audio_pad|>")),
            ),
        )
        mm_processor.render_transcription_prompt = MethodType(
            TokenSpaceSGLangProcessor.render_transcription_prompt, mm_processor
        )
        tm = _MockChunkTokenizerManager([])
        tm.model_config.hf_config.architectures = [
            "Qwen3OmniMoeForConditionalGeneration"
        ]
        tm.mm_processor = mm_processor
        serving = OpenAIServingTranscription(tm)

        adapted, _ = serving._convert_to_internal_request(
            TranscriptionRequest(
                model="m", language="en", audio_data=b"x", audio_duration_s=5.0
            )
        )
        self.assertEqual(
            adapted.text, "<|audio_pad|>Transcribe the English audio into text."
        )


class TestLongAudioChunkedStreaming(CustomTestCase):
    """_generate_long_audio_stream: chunks transcribed sequentially, deltas
    emitted in audio order, exactly one finish frame."""

    def setUp(self):
        # The transcription serving layer reads its config from the bags, so
        # the fixture publishes one instead of hanging values off a mock.
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", asr_max_concurrent_sessions=32),
            role="tokenizer",
        )

    def _run_stream(
        self,
        results_per_request,
        fused=False,
        n_chunks=2,
        architecture="WhisperForConditionalGeneration",
    ):
        tm = _MockChunkTokenizerManager(results_per_request)
        tm.model_config.hf_config.architectures = [architecture]
        serving = OpenAIServingTranscription(tm)
        request = TranscriptionRequest(model="whisper", stream=True)
        if fused:
            request._fused_autodetect = True
            request._fused_ts_variant = False
        request._audio_chunks = [b"chunk%d" % i for i in range(n_chunks)]
        # Streaming has no segment timing, so the offsets are intentionally
        # not set here — only the non-streaming verbose_json path reads them.
        adapted = GenerateReqInput(
            text="", modalities=["audio"], sampling_params={"temperature": 0.0}
        )
        raw_request = Mock()
        raw_request.is_disconnected = AsyncMock(return_value=False)

        async def drive():
            frames = []
            async for frame in serving._generate_long_audio_stream(
                adapted, request, raw_request
            ):
                frames.append(frame)
            return frames

        loop = get_or_create_event_loop()
        return tm, request, loop.run_until_complete(drive())

    @staticmethod
    def _finish_reasons(frames: List[str]) -> List[str]:
        out = []
        for line in frames:
            if not line.startswith("data: ") or line.strip() == "data: [DONE]":
                continue
            obj = json.loads(line[len("data: ") :])
            for choice in obj.get("choices", []):
                if choice.get("finish_reason"):
                    out.append(choice["finish_reason"])
        return out

    def test_chunks_streamed_in_order_with_single_finish(self):
        tm, _, frames = self._run_stream(
            [
                [_chunk(" Hello"), _chunk(" Hello world", finish="stop")],
                [_chunk(" Again"), _chunk(" Again done", finish="stop")],
            ]
        )
        self.assertEqual(
            _deltas_from_sse(frames), [" Hello", " world", " Again", " done"]
        )
        self.assertEqual(self._finish_reasons(frames), ["stop"])
        self.assertEqual(frames[-1], "data: [DONE]\n\n")
        # Both chunk requests were dispatched and streamed.
        self.assertEqual(len(tm.requests), 2)
        self.assertTrue(all(req.stream for req in tm.requests))

    def test_speech_lm_stream_separates_chunks(self):
        _, _, frames = self._run_stream(
            [
                [_chunk("Good"), _chunk("Good morning", finish="stop")],
                [_chunk("everyone", finish="stop")],
            ],
            architecture="Gemma4ForConditionalGeneration",
        )
        self.assertEqual(_deltas_from_sse(frames), ["Good", " morning", " everyone"])

    def test_disconnect_between_chunks_stops_and_aborts(self):
        # Client disconnects after the first chunk: the second chunk is
        # never dispatched, and the in-flight request from chunk 0 is
        # already done so nothing is left decoding.
        tm = _MockChunkTokenizerManager(
            [
                [_chunk(" Hello", finish="stop")],
                [_chunk(" world", finish="stop")],
            ]
        )
        serving = OpenAIServingTranscription(tm)
        request = TranscriptionRequest(model="whisper", stream=True)
        request._audio_chunks = [b"chunk0", b"chunk1"]
        adapted = GenerateReqInput(
            text="", modalities=["audio"], sampling_params={"temperature": 0.0}
        )
        raw_request = Mock()
        # Connected for the first chunk, disconnected before the second.
        raw_request.is_disconnected = AsyncMock(side_effect=[False, True])

        async def drive():
            return [
                f
                async for f in serving._generate_long_audio_stream(
                    adapted, request, raw_request
                )
            ]

        frames = get_or_create_event_loop().run_until_complete(drive())
        self.assertEqual(_deltas_from_sse(frames), [" Hello"])
        # Only the first chunk was dispatched.
        self.assertEqual(len(tm.requests), 1)

    def test_abnormal_chunk_finish_reason_not_masked(self):
        # A non-final chunk truncated at the token cap (finish="length")
        # must surface in the single final frame even though later chunks
        # stop cleanly — otherwise silently missing transcript content
        # reads as success.
        _, _, frames = self._run_stream(
            [
                [_chunk(" Hello", finish="length")],
                [_chunk(" world", finish="stop")],
            ]
        )
        self.assertEqual(_deltas_from_sse(frames), [" Hello", " world"])
        self.assertEqual(self._finish_reasons(frames), ["length"])


class TestRealtimeTranscriptionSessionUpdates(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        self.server_args = ServerArgs(model_path="dummy")
        publish(self.server_args, role="tokenizer")

    def _update(self, connection, transcription):
        event = SessionUpdateEvent.model_validate(
            {
                "type": "session.update",
                "session": {
                    "type": "transcription",
                    "audio": {"input": {"transcription": transcription}},
                },
            }
        )
        get_or_create_event_loop().run_until_complete(
            connection._on_session_update(event)
        )
        response = json.loads(connection.websocket.send_text.call_args.args[0])
        self.assertEqual(response["type"], "session.updated")
        return response["session"]["audio"]["input"]["transcription"]

    def test_partial_updates_preserve_omitted_transcription_fields(self):
        """Updating one setting or sending an empty block erased other settings."""
        cases = (
            ({"model": "local-asr"}, "fr", "local-asr"),
            ({"language": "de"}, "de", "local-asr"),
            ({}, "fr", "local-asr"),
            ({"language": None}, None, "local-asr"),
            ({"model": None}, "fr", None),
        )
        for update, expected_language, expected_model in cases:
            with self.subTest(update=update):
                connection = RealtimeConnection(
                    websocket=Mock(send_text=AsyncMock()),
                    tokenizer_manager=Mock(served_model_name="local-asr"),
                    adapter=Qwen3ASRAdapter(),
                )
                self._update(connection, {"language": "fr", "model": "local-asr"})
                response = self._update(connection, update)

                self.assertEqual(connection.config.language, expected_language)
                self.assertEqual(connection.config.client_model, expected_model)
                self.assertEqual(response["language"], expected_language)
                self.assertEqual(response["model"], expected_model)


if __name__ == "__main__":
    unittest.main()
