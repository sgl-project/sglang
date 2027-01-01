"""Unit tests for TokenizerControlMixin request normalization."""

import asyncio
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from sglang.srt.managers import tokenizer_control_mixin
from sglang.srt.managers.communicator import FanOutCommunicator
from sglang.srt.managers.io_struct import (
    AddExternalCorpusReqInput,
    AddExternalCorpusReqOutput,
    FlushCacheReqOutput,
    ProfileReq,
    ProfileReqOutput,
    ProfileReqType,
)
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.srt.platforms.interface import SRTPlatform
from sglang.srt.speculative.cpp_ngram.external_corpus import SEPARATOR_TOKEN
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestFlushCache(CustomTestCase):
    def test_busy_dp_replica_prevents_success(self):
        manager = MagicMock()
        busy = FlushCacheReqOutput(success=False, message="busy")
        manager.flush_cache_communicator = AsyncMock(
            return_value=[FlushCacheReqOutput(success=True), busy]
        )

        self.assertIs(asyncio.run(TokenizerControlMixin.flush_cache(manager)), busy)
        manager.mm_processor.clear_preprocess_cache.assert_not_called()


class _QuietProfilePlatform(SRTPlatform):
    def apply_profile_request_defaults(self, req: ProfileReq) -> None:
        if req.with_stack is None:
            req.with_stack = False
        if req.record_shapes is None:
            req.record_shapes = False
        if req.num_steps is None:
            req.num_steps = 2


class TestStartProfilePlatformDefaults(CustomTestCase):
    def _start_profile(self, req):
        manager = MagicMock()
        manager._execute_profile = AsyncMock(
            return_value=ProfileReqOutput(success=True, message="")
        )
        with (
            patch.object(
                tokenizer_control_mixin, "current_platform", _QuietProfilePlatform()
            ),
            patch.dict(
                "os.environ",
                {
                    "SGLANG_PROFILE_WITH_STACK": "true",
                    "SGLANG_PROFILE_RECORD_SHAPES": "true",
                },
            ),
        ):
            asyncio.run(TokenizerControlMixin.start_profile(manager, req))
        return manager._execute_profile.call_args.args[0]

    def test_platform_sees_unset_fields_before_env_defaults(self):
        """Platform defaults apply only to fields the caller left unset;
        the env defaults must not fill them first."""
        for req in (None, ProfileReq()):
            with self.subTest(req=req):
                sent = self._start_profile(req)
                self.assertEqual(sent.req_type, ProfileReqType.START_PROFILE)
                self.assertFalse(sent.with_stack)
                self.assertFalse(sent.record_shapes)
                self.assertEqual(sent.num_steps, 2)


class _GatedIntTokenizer:
    def __init__(self):
        self.in_flight = threading.Event()
        self.release_encode = threading.Event()
        self.calls = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        self.calls += 1
        if self.calls == 1:
            self.in_flight.set()
            try:
                self.release_encode.wait(timeout=0.5)
            finally:
                self.in_flight.clear()
        return [int(piece) for piece in text.split()]


class _CorpusControlHost(TokenizerControlMixin):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.dispatched: list[AddExternalCorpusReqInput] = []
        self.add_external_corpus_communicator = FanOutCommunicator(self._send, 1)

    def auto_create_handle_loop(self):
        pass

    def _send(self, obj: AddExternalCorpusReqInput):
        self.dispatched.append(obj)
        reply = AddExternalCorpusReqOutput(
            success=True,
            corpus_id=obj.corpus_id,
            message="Loaded",
            loaded_token_count=sum(len(chunk) for chunk in obj.token_chunks),
        )
        asyncio.get_running_loop().call_soon(
            self.add_external_corpus_communicator.handle_recv, reply
        )


class TestAddExternalCorpus(CustomTestCase):
    def _spec_cfg(self, max_tokens: int):
        return SimpleNamespace(
            speculative_algorithm="NGRAM",
            speculative_ngram_external_corpus_max_tokens=max_tokens,
        )

    def test_preparation_yields_event_loop_and_preserves_chunks(self):
        """Corpus file reading and tokenization must not block the tokenizer
        event loop, while preserving inter-document separators and truncation."""

        async def run_case(req: AddExternalCorpusReqInput, max_tokens: int):
            tokenizer = _GatedIntTokenizer()
            host = _CorpusControlHost(tokenizer)
            loop_progressed_during_encode = False

            async def release_when_encoding():
                nonlocal loop_progressed_during_encode
                for _ in range(100):
                    if tokenizer.in_flight.is_set():
                        loop_progressed_during_encode = True
                        tokenizer.release_encode.set()
                        return
                    await asyncio.sleep(0.005)

            with patch.object(
                tokenizer_control_mixin,
                "get_spec",
                return_value=self._spec_cfg(max_tokens),
            ):
                load_task = asyncio.create_task(host.add_external_corpus(req))
                releaser = asyncio.create_task(release_when_encoding())
                out = await load_task
                await releaser

            return out, host.dispatched, loop_progressed_during_encode

        out_docs, dispatched_docs, progressed_docs = asyncio.run(
            run_case(
                AddExternalCorpusReqInput(
                    corpus_id="inline",
                    documents=["1 2", "3 4", "5 6"],
                ),
                max_tokens=5,
            )
        )
        self.assertTrue(progressed_docs)
        self.assertTrue(out_docs.success)
        self.assertEqual(out_docs.loaded_token_count, 5)
        self.assertIn("truncated: exceeded 5 token limit", out_docs.message)
        self.assertEqual(
            dispatched_docs[0].token_chunks,
            [[1, 2], [SEPARATOR_TOKEN, 3, 4]],
        )

        with tempfile.TemporaryDirectory() as tmp:
            corpus_file = Path(tmp) / "corpus.jsonl"
            corpus_file.write_text(
                "".join(json.dumps(doc) + "\n" for doc in ("10 20", "30 40")),
                encoding="utf-8",
            )
            out_file, dispatched_file, progressed_file = asyncio.run(
                run_case(
                    AddExternalCorpusReqInput(
                        corpus_id="jsonl",
                        file_path=str(corpus_file),
                    ),
                    max_tokens=10,
                )
            )
        self.assertTrue(progressed_file)
        self.assertTrue(out_file.success)
        self.assertEqual(out_file.loaded_token_count, 5)
        self.assertEqual(
            dispatched_file[0].token_chunks,
            [[10, 20], [SEPARATOR_TOKEN, 30, 40]],
        )

    def test_cancellation_stops_background_preparation_before_dispatch(self):
        """Cancelling an in-flight corpus upload must stop background
        tokenization without dispatching to the scheduler."""

        async def run_cancel():
            tokenizer = _GatedIntTokenizer()
            host = _CorpusControlHost(tokenizer)
            req = AddExternalCorpusReqInput(
                corpus_id="cancel-me",
                documents=["1 2"] * 500,
            )
            with patch.object(
                tokenizer_control_mixin,
                "get_spec",
                return_value=self._spec_cfg(max_tokens=100_000),
            ):
                task = asyncio.create_task(host.add_external_corpus(req))
                for _ in range(100):
                    if tokenizer.in_flight.is_set():
                        break
                    await asyncio.sleep(0.005)
                self.assertTrue(tokenizer.in_flight.is_set())
                task.cancel()
                tokenizer.release_encode.set()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                # Drain the single-worker executor so any post-cancel work settles.
                await asyncio.get_running_loop().run_in_executor(
                    tokenizer_control_mixin._EXTERNAL_CORPUS_LOADER, lambda: None
                )
            self.assertEqual(host.dispatched, [])
            self.assertLess(tokenizer.calls, 20)

        asyncio.run(run_cancel())


if __name__ == "__main__":
    unittest.main()
