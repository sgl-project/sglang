import asyncio
import unittest
from unittest.mock import patch

import httpx
import numpy as np
from bench_sglang import (
    normalize_for_cer,
    process_dataset,
    run_asr_transcription_stream_sync,
)
from openai import OpenAI
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast


class TestCharacterErrorRate(unittest.TestCase):
    def test_transcript_normalization(self):
        self.assertEqual(normalize_for_cer(" 言語、Ａ１２（３） ｶﾞ。"), "言語a123ガ")
        self.assertNotEqual(normalize_for_cer("十二"), normalize_for_cer("12"))

    def test_qwen_chat_prefix_is_only_removed_from_predictions(self):
        output = "language Chinese<asr_text>你好，世界！"
        self.assertEqual(normalize_for_cer(output, chat_output=True), "你好世界")
        self.assertNotEqual(normalize_for_cer(output), "你好世界")
        self.assertEqual(
            normalize_for_cer("  Language None\n<asr_text>", chat_output=True), ""
        )
        self.assertEqual(
            normalize_for_cer("<asr_text>こんにちは", chat_output=True), "こんにちは"
        )
        self.assertEqual(
            normalize_for_cer("Language lessons", chat_output=True), "languagelessons"
        )


class TestAudioThroughput(unittest.TestCase):
    def test_batch_window_and_successful_audio(self):
        # The warmup takes 40 seconds. The measured batch spends 1 + 2 + 3,
        # including two seconds on a failed request.
        calls = iter([(40, 200), (1, 200), (2, 400), (3, 200)])
        now = 0

        def transcribe(request):
            nonlocal now
            duration, status = next(calls)
            now += duration
            return httpx.Response(status, json={"text": "hello"})

        samples = [
            {"audio": {"array": np.zeros(frames), "sampling_rate": rate}, "text": "hi"}
            for frames, rate in [(8000, 8000), (44100, 44100), (24000, 16000)]
        ]
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"hello": 0, "[UNK]": 1}, "[UNK]"))
        )
        with (
            httpx.Client(transport=httpx.MockTransport(transcribe)) as http,
            patch("bench_sglang.AutoTokenizer.from_pretrained", return_value=tokenizer),
            patch("bench_sglang.time.perf_counter", side_effect=lambda: now),
        ):
            client = OpenAI(api_key="test", http_client=http, max_retries=0)
            results, elapsed = asyncio.run(
                process_dataset("whisper", client, samples, 1, api_type="transcription")
            )
        self.assertEqual(elapsed, 6)
        self.assertEqual([row[4] for row in results], [1, 1.5])


class TestStreamingTranscription(unittest.TestCase):
    def transcribe(self, status, body):
        transport = httpx.MockTransport(
            lambda request: httpx.Response(status, text=body)
        )
        with (
            httpx.Client(transport=transport) as client,
            patch("bench_sglang.httpx.stream", client.stream),
        ):
            return run_asr_transcription_stream_sync(
                "http://test", "whisper", np.zeros(1600), 16000
            )[1]

    def test_finished_audio_may_have_no_speech(self):
        self.assertEqual(self.transcribe(200, "data: [DONE]\n\n"), "")

    def test_failed_streams_are_not_successful_audio(self):
        with self.assertRaises(httpx.HTTPStatusError):
            self.transcribe(503, "temporarily unavailable")
        with self.assertRaises(ValueError):
            self.transcribe(
                200, 'data: {"error":{"message":"failed"}}\n\ndata: [DONE]\n\n'
            )
        with self.assertRaises(ValueError):
            self.transcribe(
                200, 'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
            )
        with self.assertRaises(ValueError):
            self.transcribe(200, "data: invalid json\n\ndata: [DONE]\n\n")
