"""Unit tests for TokenizerControlMixin request normalization."""

import asyncio
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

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
from sglang.srt.runtime_context import get_context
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


class _PausedTokenizer(PreTrainedTokenizerFast):
    entered = threading.Event()
    active = threading.Event()
    resume = threading.Event()
    texts = []

    def encode(self, text, **kwargs):
        cls = type(self)
        cls.texts.append(text)
        if not cls.entered.is_set():
            cls.entered.set()
            cls.active.set()
            try:
                cls.resume.wait(timeout=1)
            finally:
                cls.active.clear()
        return super().encode(text, **kwargs)


class _CorpusManager(TokenizerControlMixin):
    def __init__(self):
        backend = Tokenizer(
            models.WordLevel(
                {
                    "[UNK]": 0,
                    "alpha": 1,
                    "beta": 2,
                    "gamma": 3,
                    "delta": 4,
                    "extra": 5,
                    "word": 6,
                },
                unk_token="[UNK]",
            )
        )
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        self.tokenizer = _PausedTokenizer(tokenizer_object=backend, unk_token="[UNK]")
        self.sent = []
        self.add_external_corpus_communicator = FanOutCommunicator(self.send, 1)
        _PausedTokenizer.entered.clear()
        _PausedTokenizer.active.clear()
        _PausedTokenizer.resume.clear()
        _PausedTokenizer.texts.clear()

    def auto_create_handle_loop(self):
        pass

    def send(self, obj):
        self.sent.append(obj)
        asyncio.get_running_loop().call_soon(
            self.add_external_corpus_communicator.handle_recv,
            AddExternalCorpusReqOutput(
                success=True,
                corpus_id=obj.corpus_id,
                loaded_token_count=sum(map(len, obj.token_chunks)),
            ),
        )


async def _encoding_in_progress(task):
    while not _PausedTokenizer.active.is_set() and not task.done():
        await asyncio.sleep(0)
    return _PausedTokenizer.active.is_set()


class TestExternalCorpusPreparation(CustomTestCase):
    def test_upload_allows_event_loop_progress(self):
        """Both corpus input paths keep the event loop live during tokenization,
        and retain separator and inline-truncation behavior."""

        async def run(request):
            manager = _CorpusManager()
            with get_context().override_server_args(
                speculative_algorithm="NGRAM",
                speculative_ngram_external_corpus_max_tokens=5,
            ):
                task = asyncio.create_task(manager.add_external_corpus(request))
                try:
                    progressed = await _encoding_in_progress(task)
                    manager.tokenizer.backend_tokenizer.enable_padding(
                        length=8, pad_id=0, pad_token="[UNK]"
                    )
                    manager.tokenizer.backend_tokenizer.enable_truncation(max_length=1)
                finally:
                    _PausedTokenizer.resume.set()
                result = await task
            self.assertTrue(progressed)
            self.assertTrue(result.success, result.message)
            self.assertEqual(manager.tokenizer.backend_tokenizer.padding["length"], 8)
            self.assertEqual(
                manager.tokenizer.backend_tokenizer.truncation["max_length"], 1
            )
            self.assertEqual(
                manager.sent[0].token_chunks, [[1, 2], [SEPARATOR_TOKEN, 3, 4]]
            )
            self.assertEqual(result.loaded_token_count, 5)
            return result

        with self.subTest(mode="documents"):
            result = asyncio.run(
                run(
                    AddExternalCorpusReqInput(
                        documents=["alpha beta", "", "gamma delta", "extra word"]
                    )
                )
            )
            self.assertIn("truncated: exceeded 5 token limit", result.message)
        with self.subTest(mode="file"), tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            path.write_text('"alpha beta"\n\n"gamma delta"\n', encoding="utf-8")
            result = asyncio.run(run(AddExternalCorpusReqInput(file_path=str(path))))
            self.assertNotIn("truncated", result.message)

    def test_upload_uses_replacement_tokenizer(self):
        """Replacing the live tokenizer must replace the corpus token mapping."""

        async def run():
            manager = _CorpusManager()
            _PausedTokenizer.resume.set()
            with get_context().override_server_args(speculative_algorithm="NGRAM"):
                first = await manager.add_external_corpus(
                    AddExternalCorpusReqInput(documents=["alpha beta"])
                )
                backend = Tokenizer(
                    models.WordLevel(
                        {"[UNK]": 0, "other": 1, "extra": 2, "alpha": 3, "beta": 4},
                        unk_token="[UNK]",
                    )
                )
                backend.pre_tokenizer = pre_tokenizers.Whitespace()
                manager.tokenizer = PreTrainedTokenizerFast(
                    tokenizer_object=backend, unk_token="[UNK]"
                )
                second = await manager.add_external_corpus(
                    AddExternalCorpusReqInput(documents=["alpha beta"])
                )
            self.assertTrue(first.success, first.message)
            self.assertTrue(second.success, second.message)
            self.assertEqual(
                [obj.token_chunks for obj in manager.sent], [[[1, 2]], [[3, 4]]]
            )

        asyncio.run(run())

    def test_cancelled_uploads_do_not_dispatch_or_keep_encoding(self):
        """Cancelling active and queued uploads never dispatches a corpus and
        stops encoding after the active document."""

        async def run(request):
            manager = _CorpusManager()
            with get_context().override_server_args(speculative_algorithm="NGRAM"):
                active = asyncio.create_task(manager.add_external_corpus(request))
                try:
                    self.assertTrue(await _encoding_in_progress(active))
                    queued = asyncio.create_task(
                        manager.add_external_corpus(
                            AddExternalCorpusReqInput(documents=["extra word"])
                        )
                    )
                    await asyncio.sleep(0)
                    active.cancel()
                    queued.cancel()
                    results = await asyncio.gather(
                        active, queued, return_exceptions=True
                    )
                    self.assertTrue(
                        all(isinstance(r, asyncio.CancelledError) for r in results)
                    )
                finally:
                    _PausedTokenizer.resume.set()
                    await asyncio.get_running_loop().run_in_executor(
                        tokenizer_control_mixin._CORPUS_PREPARER, lambda: None
                    )
                self.assertEqual(manager.sent, [])
                self.assertEqual(_PausedTokenizer.texts, ["alpha beta"])

        with self.subTest(mode="documents"):
            asyncio.run(
                run(AddExternalCorpusReqInput(documents=["alpha beta", "gamma delta"]))
            )
        with self.subTest(mode="file"), tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            path.write_text('"alpha beta"\n"gamma delta"\n', encoding="utf-8")
            asyncio.run(run(AddExternalCorpusReqInput(file_path=str(path))))


if __name__ == "__main__":
    unittest.main()
