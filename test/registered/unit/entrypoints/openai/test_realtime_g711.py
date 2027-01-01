"""Unit tests for G.711 (PCMU / PCMA) input on the realtime ASR path.

Expected sample values are ITU-T G.711 reference values, written as literals
so the test does not depend on the deprecated `audioop` module (removed in
Python 3.13) or on the implementation under test.
"""

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import importlib
import json
import sys
import types
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pybase64
from openai.types.realtime import (
    InputAudioBufferAppendEvent,
    InputAudioBufferClearEvent,
)

from sglang.srt.entrypoints.openai.g711 import (
    G711_SAMPLE_RATE,
    decode_alaw,
    decode_ulaw,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import get_or_create_event_loop
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def pcm16_values(data: bytes) -> list[int]:
    return [int(value) for value in np.frombuffer(data, dtype=np.int16)]


class TestG711Decode(CustomTestCase):
    def test_ulaw_reference_values(self):
        decoded = pcm16_values(decode_ulaw(bytes([0x00, 0x55, 0x7F, 0x80, 0xFF])))
        self.assertEqual(decoded, [-32124, -716, 0, 32124, 0])

    def test_alaw_reference_values(self):
        decoded = pcm16_values(decode_alaw(bytes([0x00, 0x55, 0x80, 0xAA, 0xD5])))
        self.assertEqual(decoded, [-5504, -8, 5504, 32256, 8])

    def test_decode_is_signed_little_endian_pcm16(self):
        self.assertEqual(decode_ulaw(bytes([0x80, 0xFF])), b"\x7c\x7d\x00\x00")

    def test_empty_input_decodes_to_empty_output(self):
        self.assertEqual(decode_ulaw(b""), b"")
        self.assertEqual(decode_alaw(b""), b"")


class TestRealtimeG711Session(CustomTestCase):
    """Drive real protocol and session events, without loading model code."""

    def setUp(self):
        # The adapter only needs this prompt constant. Importing the processor
        # would initialize the model quantization registry, which is outside
        # this CPU-only session test and unavailable without the full runtime.
        processor = types.ModuleType("sglang.srt.multimodal.processors.qwen3_asr")
        processor.DEFAULT_ASR_PROMPT = (
            "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        tokenizer_manager = types.ModuleType("sglang.srt.managers.tokenizer_manager")
        tokenizer_manager.TokenizerManager = Mock
        with patch.dict(
            sys.modules,
            {
                "sglang.srt.multimodal.processors.qwen3_asr": processor,
                "sglang.srt.managers.tokenizer_manager": tokenizer_manager,
            },
        ):
            session_module = importlib.import_module(
                "sglang.srt.entrypoints.openai.realtime.session"
            )
            adapter_module = importlib.import_module(
                "sglang.srt.entrypoints.openai.transcription_adapters.qwen3_asr"
            )
        self.realtime_connection = session_module.RealtimeConnection
        self.session_update_event = session_module.SessionUpdateEvent
        self.adapter = adapter_module.Qwen3ASRAdapter()

        reset_context()
        self.addCleanup(reset_context)
        with patch(
            "sglang.srt.server_args.validate_mps_runtime",
            return_value=None,
        ):
            publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def _connection(self):
        return self.realtime_connection(
            websocket=Mock(send_text=AsyncMock()),
            tokenizer_manager=Mock(served_model_name="local-asr"),
            adapter=self.adapter,
        )

    def _run(self, coroutine):
        return get_or_create_event_loop().run_until_complete(coroutine)

    def _response(self, connection):
        return json.loads(connection.websocket.send_text.call_args.args[0])

    def _session_update(self, connection, audio_format):
        event = self.session_update_event.model_validate(
            {
                "type": "session.update",
                "session": {
                    "type": "transcription",
                    "audio": {"input": {"format": audio_format}},
                },
            }
        )
        self._run(connection._on_session_update(event))
        return self._response(connection)

    def _append(self, connection, data):
        event = InputAudioBufferAppendEvent(
            type="input_audio_buffer.append",
            audio=pybase64.b64encode(data).decode("ascii"),
        )
        terminate = self._run(connection._on_input_audio_buffer_append(event))
        self.assertFalse(terminate)

    def _clear(self, connection):
        self._run(
            connection._on_input_audio_buffer_clear(
                InputAudioBufferClearEvent(type="input_audio_buffer.clear")
            )
        )

    def test_g711_session_updates_accept_format_and_echo_8k(self):
        for audio_format in ("audio/pcmu", "audio/pcma"):
            with self.subTest(audio_format=audio_format):
                connection = self._connection()

                response = self._session_update(connection, {"type": audio_format})

                self.assertEqual(response["type"], "session.updated")
                self.assertEqual(
                    response["session"]["audio"]["input"]["format"],
                    {"type": audio_format, "rate": G711_SAMPLE_RATE},
                )
                self.assertEqual(connection.config.input_sample_rate, G711_SAMPLE_RATE)

    def test_g711_decodes_then_resamples_and_allows_odd_byte_frames(self):
        expected_samples = {
            "audio/pcmu": [-31808, -20554, -1008, 5382, 235, -2462],
            "audio/pcma": [-5455, -3603, -51, 1524, 880, 88],
        }
        for audio_format in ("audio/pcmu", "audio/pcma"):
            with self.subTest(audio_format=audio_format):
                connection = self._connection()
                self._session_update(connection, {"type": audio_format})

                self._append(connection, bytes([0x00, 0x55, 0xFF]))

                self.assertEqual(
                    pcm16_values(connection.audio.pcm_buffer),
                    expected_samples[audio_format],
                )
                self.assertEqual(connection.bytes_per_second, 32000)

    def test_pcm16_still_rejects_odd_byte_frames(self):
        connection = self._connection()
        self._session_update(connection, {"type": "audio/pcm", "rate": 24000})

        self._append(connection, b"\x00" * 3)

        self.assertEqual(
            self._response(connection)["error"]["code"], "invalid_audio_format"
        )
        self.assertEqual(connection.audio.pcm_buffer, b"")

    def test_pcm16_rate_switch_preserves_original_error_envelope(self):
        connection = self._connection()
        self._session_update(connection, {"type": "audio/pcm", "rate": 24000})
        self._append(connection, np.array([100], dtype=np.int16).tobytes())
        buffered_audio = bytes(connection.audio.pcm_buffer)

        self._session_update(connection, {"type": "audio/pcm", "rate": 16000})

        error = self._response(connection)["error"]
        self.assertEqual(error["code"], "invalid_state")
        self.assertEqual(error["param"], "session.audio.input.format.rate")
        self.assertEqual(
            error["message"],
            "Cannot change audio.input.format.rate while audio is buffered; "
            "commit or clear the current item first.",
        )
        self.assertEqual(connection.audio.pcm_buffer, buffered_audio)

    def test_g711_matches_equivalent_pcm16_input(self):
        pcmu_connection = self._connection()
        response = self._session_update(pcmu_connection, {"type": "audio/pcmu"})
        self.assertEqual(response["type"], "session.updated")
        self._append(pcmu_connection, bytes([0x80]))
        pcmu_samples = np.frombuffer(pcmu_connection.audio.pcm_buffer, dtype=np.int16)
        self.assertEqual(len(pcmu_samples), 2)
        self.assertTrue(np.all(pcmu_samples > 20000))

    def test_switching_format_requires_clearing_buffered_audio(self):
        connection = self._connection()
        self._session_update(connection, {"type": "audio/pcmu"})
        self._append(connection, bytes([0x80]))
        buffered_audio = bytes(connection.audio.pcm_buffer)
        self.assertTrue(buffered_audio)

        self._session_update(connection, {"type": "audio/pcm", "rate": 24000})
        self.assertEqual(self._response(connection)["error"]["code"], "invalid_state")
        self.assertEqual(connection.audio.pcm_buffer, buffered_audio)

        self._clear(connection)
        response = self._session_update(
            connection, {"type": "audio/pcm", "rate": 24000}
        )
        self.assertEqual(response["type"], "session.updated")


if __name__ == "__main__":
    unittest.main()
