import argparse
import asyncio
import base64
import functools
import io
import itertools
import json
import pickle
import random
import subprocess
import sys
import tempfile
import threading
import unittest
import wave
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from sglang.benchmark.datasets import DATASET_MAPPING, get_dataset
from sglang.benchmark.datasets.agentic_trace import (
    DEFAULT_AGENTIC_OUTPUT_LEN,
    AgenticTraceDataset,
)
from sglang.benchmark.datasets.audio import (
    AudioDataset,
    gen_audio_data_uri,
    sample_audio_requests,
)
from sglang.benchmark.datasets.common import DatasetRow, gen_mm_prompt
from sglang.benchmark.datasets.custom import sample_custom_requests
from sglang.benchmark.datasets.generated_shared_prefix import (
    GeneratedSharedPrefixDataset,
    _zipf_group_probs,
    get_gen_prefix_cache_path,
    sample_generated_shared_prefix_requests,
)
from sglang.benchmark.datasets.image import (
    ImageDataset,
    get_image_token_id,
    parse_random_image_resolution,
    sample_image_requests,
)
from sglang.benchmark.datasets.mmmu import sample_mmmu_requests
from sglang.benchmark.datasets.mooncake import get_mooncake_request_over_time
from sglang.benchmark.datasets.openai_dataset import sample_openai_requests
from sglang.benchmark.datasets.random import sample_random_requests
from sglang.benchmark.datasets.sharegpt import sample_sharegpt_requests
from sglang.benchmark.traffic_args import (
    TrafficArgs,
    _finite_positive_float,
    validate_parsed_gsp_args,
)
from sglang.benchmark.traffic_requests import (
    ASYNC_REQUEST_FUNCS,
    BACKEND_API_PATHS,
    EMBEDDING_BACKENDS,
    RequestFuncInput,
    async_request_openai_chat_completions,
    async_request_openai_embeddings,
    async_request_sglang_generate,
    build_openai_chat_messages,
    flush_server_cache,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
register_cpu_ci(est_time=46, suite="extra-test-cpu-intel")


_SERVER_TRAFFIC_CLI_CASES = {
    "flush_cache_timeout": ["--flush-cache-timeout", "inf"],
    "zipf_without_alpha": [
        "--dataset-name",
        "generated-shared-prefix",
        "--gsp-group-distribution",
        "zipf",
        "--ready-check-timeout-sec",
        "0",
    ],
    "uniform_with_alpha": [
        "--dataset-name",
        "generated-shared-prefix",
        "--gsp-group-distribution",
        "uniform",
        "--gsp-zipf-alpha",
        "1.0",
        "--ready-check-timeout-sec",
        "0",
    ],
}


@functools.lru_cache(maxsize=1)
def _server_traffic_cli_results():
    def run(args):
        return subprocess.run(
            [sys.executable, "-m", "sglang.benchmark.server_traffic", *args],
            capture_output=True,
            text=True,
            timeout=180,
        )

    with ThreadPoolExecutor(max_workers=len(_SERVER_TRAFFIC_CLI_CASES)) as pool:
        futures = {
            name: pool.submit(run, args)
            for name, args in _SERVER_TRAFFIC_CLI_CASES.items()
        }
    return {name: future.result() for name, future in futures.items()}


class _DummyTokenTensor:
    def __init__(self, value: int):
        self.value = value

    def numel(self) -> int:
        return self.value


def create_lightweight_tokenizer() -> PreTrainedTokenizerFast:
    """Create a local lightweight tokenizer for CPU-only dataset tests."""
    vocab = {"[UNK]": 0, "[PAD]": 1, "[BOS]": 2, "[EOS]": 3}
    vocab.update({f"tok_{i}": i + 4 for i in range(2048)})

    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()

    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
    )
    hf_tokenizer.chat_template = (
        "{% for message in messages %}"
        "{{ message['role'] }}:"
        "{% if message['content'] is string %}"
        "{{ message['content'] }}"
        "{% else %}"
        "{% for item in message['content'] %}"
        "{% if item['type'] == 'text' %}{{ item['text'] }}"
        "{% elif item['type'] in ['audio', 'audio_url'] %}[AUDIO]"
        "{% else %}[IMAGE]{% endif %}"
        "{% endfor %}"
        "{% endif %}\n"
        "{% endfor %}"
        "{% if add_generation_prompt %}assistant:{% endif %}"
    )
    return hf_tokenizer


class TestEmbeddingBenchmarkBackends(CustomTestCase):
    def test_vllm_embedding_reuses_the_openai_embedding_request_path(self):
        self.assertIn("vllm-embedding", EMBEDDING_BACKENDS)
        self.assertIs(
            ASYNC_REQUEST_FUNCS["vllm-embedding"], async_request_openai_embeddings
        )
        self.assertEqual(BACKEND_API_PATHS["vllm-embedding"], "/v1/embeddings")


class TestBenchmarkCacheFlush(CustomTestCase):
    def test_sglang_cache_flush_waits_for_idle(self):
        """A busy server can become idle before the benchmark's flush times out."""
        request_received = threading.Event()
        server_idle = threading.Event()

        class DeferredFlushHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                url = urlparse(self.path)
                timeout = float(parse_qs(url.query).get("timeout", ["0"])[0])
                if timeout <= 0:
                    status = 400
                    request_received.set()
                else:
                    request_received.set()
                    status = 200 if server_idle.wait(timeout) else 400
                self.send_response(status)
                self.end_headers()

            def log_message(self, format, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), DeferredFlushHandler)
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        base_url = f"http://127.0.0.1:{server.server_port}"

        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                flush = executor.submit(
                    flush_server_cache,
                    base_url,
                    "sglang",
                    5.0,
                )
                self.assertTrue(request_received.wait(timeout=5))
                self.assertFalse(flush.done())
                server_idle.set()
                flush.result(timeout=5)
        finally:
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=5)


class DummyProcessor:
    def __init__(self, tokenizer: PreTrainedTokenizerFast):
        self.tokenizer = tokenizer
        self.image_token_id = None

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        return self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            return_dict=False,
        )

    def __call__(
        self,
        text,
        images=None,
        audio=None,
        audios=None,
        sampling_rate=None,
        padding=False,
        return_tensors="pt",
    ):
        prompt = text[0] if isinstance(text, list) else text
        text_len = len(self.tokenizer.encode(prompt))
        image_tokens = 4 * len(images) if images else 0
        clips = audio if audio is not None else audios
        audio_tokens = 8 * len(clips) if clips else 0
        return {"input_ids": _DummyTokenTensor(text_len + image_tokens + audio_tokens)}


class KimiK3Processor(DummyProcessor):
    """Mimics the Kimi K3 HF processor's media-kwargs interface (#32541)."""

    def __init__(self, tokenizer: PreTrainedTokenizerFast):
        super().__init__(tokenizer)
        self.media_call_count = 0

    def __call__(self, text, medias=None, **kwargs):
        if medias is None:
            raise ValueError("Kimi K3 requires medias with text")
        self.media_call_count += 1
        text_len = len(self.tokenizer.encode(text))
        return {"input_ids": _DummyTokenTensor(text_len + 4 * len(medias))}


class _FakeMMMUDataset:
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def select(self, indices):
        if isinstance(indices, range):
            indices = list(indices)
        return _FakeMMMUDataset([self.records[i] for i in indices])

    def __iter__(self):
        return iter(self.records)


def make_args(**overrides):
    args = {
        "dataset_name": "sharegpt",
        "dataset_path": "",
        "num_prompts": 2,
        "sharegpt_output_len": None,
        "sharegpt_context_len": None,
        "prompt_suffix": "",
        "apply_chat_template": False,
        "tokenize_prompt": False,
        "random_input_len": 8,
        "random_output_len": 4,
        "random_range_ratio": 0.0,
        "image_count": 1,
        "random_image_count": False,
        "image_format": "png",
        "image_content": "blank",
        "image_resolution": "8x8",
        "audio_count": 1,
        "random_audio_count": False,
        "audio_duration": 0.05,
        "audio_sample_rate": 16000,
        "audio_content": "silence",
        "backend": "sglang",
        "gsp_num_groups": 2,
        "gsp_prompts_per_group": 2,
        "gsp_system_prompt_len": 8,
        "gsp_question_len": 4,
        "gsp_output_len": 4,
        "gsp_range_ratio": 0.0,
        "gsp_fast_prepare": False,
        "gsp_send_routing_key": False,
        "gsp_num_turns": 1,
        "gsp_ordered": False,
        "gsp_group_distribution": "uniform",
        "gsp_zipf_alpha": None,
        "seed": 1,
        "mooncake_workload": "conversation",
        "speed_bench_category": None,
        "speed_bench_output_len": 512,
        "dataset_offset": 0,
        "agentic_max_turns": None,
    }
    args.update(overrides)
    return SimpleNamespace(**args)


class TestBenchmarkDatasetsAPI(CustomTestCase):
    def setUp(self):
        self.tokenizer = create_lightweight_tokenizer()
        self.processor = DummyProcessor(self.tokenizer)
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmpdir_path = Path(self.tmpdir.name)
        # Redirect ~ for the GSP on-disk cache to the per-test tempdir, so
        # tests never read/write the real ~/.cache/sglang/benchmark. The Zipf
        # tests in particular compare freshly generated rows against the
        # uniform path, and a stale cache file from prior runs would silently
        # short-circuit the uniform path and break that comparison.
        self._home_patch = patch(
            "sglang.benchmark.datasets.generated_shared_prefix.Path.home",
            return_value=self.tmpdir_path,
        )
        self._home_patch.start()

    def tearDown(self):
        self._home_patch.stop()
        self.tmpdir.cleanup()

    def _write_sharegpt_json(self):
        data = [
            {
                "conversations": [
                    {"value": "hello world"},
                    {"value": "answer one"},
                ]
            },
            {
                "conversations": [
                    {"value": "how are you"},
                    {"value": "answer two"},
                ]
            },
            {
                "conversations": [
                    {"value": "third prompt"},
                    {"value": "answer three"},
                ]
            },
        ]
        path = self.tmpdir_path / "sharegpt.json"
        with open(path, "w") as f:
            json.dump(data, f)
        return str(path)

    def _write_custom_jsonl(self):
        rows = [
            {
                "conversations": [
                    {"content": "custom prompt 1"},
                    {"content": "custom answer 1"},
                ]
            },
            {
                "conversations": [
                    {"value": "custom prompt 2"},
                    {"value": "custom answer 2"},
                ]
            },
        ]
        path = self.tmpdir_path / "custom.jsonl"
        with open(path, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        return str(path)

    def _write_openai_jsonl(self):
        rows = [
            {
                "messages": [{"role": "user", "content": "What is 1+1?"}],
                "max_tokens": 7,
                "temperature": 0.3,
            },
            {
                "messages": [{"role": "user", "content": "What is 2+2?"}],
                "max_tokens": 8,
                "tools": [{"type": "function", "function": {"name": "tool_a"}}],
            },
        ]
        path = self.tmpdir_path / "openai.jsonl"
        with open(path, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        return str(path)

    def _write_speed_bench_jsonl(self):
        rows = [
            {
                "question_id": "sb_001",
                "category": "low_entropy",
                "turns": ["Complete this Python function: def add(a, b):"],
            },
            {
                "question_id": "sb_002",
                "category": "mixed",
                "turns": [
                    "Explain the concept of attention mechanisms in transformers."
                ],
            },
            {
                "question_id": "sb_003",
                "category": "high_entropy",
                "turns": ["Write a short story about a robot discovering music."],
            },
            {
                "question_id": "sb_004",
                "category": "low_entropy",
                "turns": [
                    "Sort the following list in ascending order: [5, 2, 8, 1, 9]"
                ],
            },
        ]
        path = self.tmpdir_path / "speed_bench.jsonl"
        with open(path, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        return str(path)

    def _write_mooncake_jsonl(self):
        rows = [
            {"timestamp": 1000, "hash_ids": [1, 2], "output_length": 5},
            {"timestamp": 2000, "hash_ids": [3, 4], "output_length": 6},
        ]
        path = self.tmpdir_path / "mooncake.jsonl"
        with open(path, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        return str(path)

    def _write_agentic_trace_json(self):
        trace = {
            "metadata": {"source": "test"},
            "conversations": [
                [
                    {
                        "messages": [
                            {"role": "system", "content": "You are an agent."},
                            {"role": "user", "content": "Fix the bug."},
                        ],
                        "prompt_tokens": 100,
                    },
                    {
                        "messages": [{"role": "user", "content": "Tool output: ok."}],
                        "prompt_tokens": 200,
                    },
                    {"messages": []},
                ],
                [
                    {
                        "messages": [{"role": "user", "content": "Run the tests."}],
                        "prompt_tokens": 50,
                    },
                ],
            ],
        }
        path = self.tmpdir_path / "agentic_trace.json"
        with open(path, "w") as f:
            json.dump(trace, f)
        return str(path)

    async def _collect_mooncake_rows(self, records):
        out = []
        async for row in get_mooncake_request_over_time(
            input_requests=records,
            tokenizer=self.tokenizer,
            slowdown_factor=0.0,
            num_rounds=1,
        ):
            out.append(row)
        return out

    def test_sharegpt_sampler(self):
        dataset_path = self._write_sharegpt_json()
        rows = sample_sharegpt_requests(
            dataset_path=dataset_path,
            num_requests=2,
            tokenizer=self.tokenizer,
        )
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(isinstance(row, DatasetRow) for row in rows))

    def test_random_sampler(self):
        dataset_path = self._write_sharegpt_json()
        rows_text = sample_random_requests(
            input_len=8,
            output_len=4,
            num_prompts=2,
            range_ratio=0.0,
            tokenizer=self.tokenizer,
            dataset_path=dataset_path,
            random_sample=False,
            return_text=True,
        )
        rows_ids = sample_random_requests(
            input_len=8,
            output_len=4,
            num_prompts=2,
            range_ratio=0.0,
            tokenizer=self.tokenizer,
            dataset_path=dataset_path,
            random_sample=False,
            return_text=False,
        )
        self.assertTrue(all(isinstance(row, DatasetRow) for row in rows_text))
        self.assertTrue(all(isinstance(row.prompt, list) for row in rows_ids))

    def test_custom_sampler(self):
        dataset_path = self._write_custom_jsonl()
        rows = sample_custom_requests(
            dataset_path=dataset_path,
            num_requests=2,
            tokenizer=self.tokenizer,
        )
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(isinstance(row, DatasetRow) for row in rows))

    def test_openai_sampler(self):
        dataset_path = self._write_openai_jsonl()
        rows = sample_openai_requests(
            dataset_path=dataset_path,
            num_requests=2,
            tokenizer=self.tokenizer,
        )
        self.assertEqual(len(rows), 2)
        self.assertIn("temperature", rows[0].extra_request_body)
        self.assertIn("tools", rows[1].extra_request_body)

        for row in rows:
            rendered = self.tokenizer.apply_chat_template(
                row.prompt, tokenize=False, add_generation_prompt=True
            )
            expected_prompt_len = len(self.tokenizer.encode(rendered))
            tools = row.extra_request_body.get("tools")
            if tools:
                expected_prompt_len += len(self.tokenizer.encode(json.dumps(tools)))
            self.assertEqual(row.prompt_len, expected_prompt_len)

    def test_generated_shared_prefix_sampler(self):
        args = make_args(gsp_num_groups=2, gsp_prompts_per_group=2)
        rows = sample_generated_shared_prefix_requests(
            num_groups=args.gsp_num_groups,
            prompts_per_group=args.gsp_prompts_per_group,
            system_prompt_len=args.gsp_system_prompt_len,
            question_len=args.gsp_question_len,
            output_len=args.gsp_output_len,
            range_ratio=args.gsp_range_ratio,
            tokenizer=self.tokenizer,
            seed=args.seed,
        )
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(isinstance(row, DatasetRow) for row in rows))

    def test_image_sampler(self):
        rows = sample_image_requests(
            num_requests=2,
            image_count=1,
            input_len=8,
            output_len=4,
            range_ratio=0.0,
            processor=self.processor,
            image_content="blank",
            image_format="png",
            image_resolution="8x8",
            backend="sglang",
            random_image_count=False,
        )
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(isinstance(row, DatasetRow) for row in rows))
        self.assertTrue(all(row.image_data for row in rows))

    def test_image_sampler_excludes_image_token_id_from_text(self):
        image_token_id = 100
        rows = sample_image_requests(
            num_requests=4,
            image_count=1,
            input_len=4000,
            output_len=4,
            range_ratio=1.0,
            processor=self.processor,
            image_content="blank",
            image_format="png",
            image_resolution="8x8",
            backend="sglang-oai-chat",
            random_image_count=False,
            image_token_id=image_token_id,
        )
        for row in rows:
            ids = self.tokenizer.encode(row.prompt, add_special_tokens=False)
            self.assertNotIn(image_token_id, ids)

    def test_get_image_token_id_reads_config_for_bare_tokenizer(self):
        with patch(
            "sglang.benchmark.datasets.image.AutoConfig.from_pretrained",
            return_value=SimpleNamespace(image_token_id=7),
        ) as from_pretrained:
            # A checkpoint without a multimodal processor loads as a bare tokenizer.
            self.assertEqual(get_image_token_id(self.tokenizer, "test-model"), 7)
            # A real processor keeps its own (here unset) image token id.
            self.assertIsNone(get_image_token_id(self.processor, "test-model"))
        from_pretrained.assert_called_once_with("test-model", trust_remote_code=True)

    def test_image_sampler_chat_backends_use_raw_prompt(self):
        for backend in ("sglang-oai-chat", "vllm-chat", "lmdeploy-chat"):
            with self.subTest(backend=backend):
                rows = sample_image_requests(
                    num_requests=1,
                    image_count=1,
                    input_len=8,
                    output_len=4,
                    range_ratio=0.0,
                    processor=self.processor,
                    image_content="blank",
                    image_format="png",
                    image_resolution="8x8",
                    backend=backend,
                    random_image_count=False,
                )
                self.assertEqual(len(rows), 1)
                self.assertTrue(rows[0].image_data)
                for marker in ("user:", "assistant:", "[IMAGE]"):
                    self.assertNotIn(marker, rows[0].prompt)

    def test_image_sampler_uses_kimi_k3_media_contract(self):
        processor = KimiK3Processor(self.tokenizer)
        rows = sample_image_requests(
            num_requests=1,
            image_count=1,
            input_len=8,
            output_len=4,
            range_ratio=0.0,
            processor=processor,
            image_content="blank",
            image_format="png",
            image_resolution="8x8",
            backend="sglang-oai-chat",
            random_image_count=False,
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(processor.media_call_count, 1)
        self.assertTrue(rows[0].image_data)

    def test_image_sampler_random_resolution(self):
        state = np.random.get_state()
        np.random.seed(20260711)
        try:
            rows = sample_image_requests(
                num_requests=4,
                image_count=1,
                input_len=8,
                output_len=4,
                range_ratio=0.0,
                processor=self.processor,
                image_content="blank",
                image_format="png",
                image_resolution="random:8x16-16x32",
                backend="sglang",
            )
        finally:
            np.random.set_state(state)

        image_sizes = []
        for row in rows:
            encoded = row.image_data[0].split(",", maxsplit=1)[1]
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
                image_sizes.append(image.size)

        self.assertGreater(len(set(image_sizes)), 1)
        for width, height in image_sizes:
            self.assertGreaterEqual(width, 16)
            self.assertLessEqual(width, 32)
            self.assertGreaterEqual(height, 8)
            self.assertLessEqual(height, 16)

    def test_image_dataset_seed_is_independent_of_processor_initialization(self):
        dataset = ImageDataset.from_args(
            make_args(
                num_prompts=3,
                image_resolution="random:8x16-16x32",
                seed=20260717,
            )
        )
        processor_init_count = 0

        def get_processor_with_rng_side_effects(_model_id):
            nonlocal processor_init_count
            processor_init_count += 1
            random.random()
            np.random.random(processor_init_count)
            return self.processor

        with patch(
            "sglang.benchmark.datasets.image.get_processor",
            side_effect=get_processor_with_rng_side_effects,
        ):
            first = dataset.load(model_id="test-model")
            random.seed(999)
            np.random.seed(999)
            second = dataset.load(model_id="test-model")

        self.assertEqual(
            [
                (row.prompt, row.prompt_len, row.output_len, row.image_data)
                for row in first
            ],
            [
                (row.prompt, row.prompt_len, row.output_len, row.image_data)
                for row in second
            ],
        )

    def test_parse_random_image_resolution(self):
        self.assertEqual(
            parse_random_image_resolution("random:256x384-1024x1536"),
            ((384, 256), (1536, 1024)),
        )
        self.assertIsNone(parse_random_image_resolution("256x384"))
        with self.assertRaisesRegex(ValueError, "minimum cannot exceed"):
            parse_random_image_resolution("random:1024x1024-256x256")

    def _decode_wav_uri(self, uri: str):
        self.assertTrue(uri.startswith("data:audio/wav;base64,"))
        raw = base64.b64decode(uri.split(",", maxsplit=1)[1])
        with wave.open(io.BytesIO(raw), "rb") as wav_file:
            return {
                "channels": wav_file.getnchannels(),
                "sampwidth": wav_file.getsampwidth(),
                "framerate": wav_file.getframerate(),
                "nframes": wav_file.getnframes(),
                "frames": wav_file.readframes(wav_file.getnframes()),
            }

    def test_audio_wav_generation_round_trip(self):
        samples, uri, nbytes = gen_audio_data_uri("silence", 0.05, 16000)
        decoded = self._decode_wav_uri(uri)
        self.assertEqual(decoded["channels"], 1)
        self.assertEqual(decoded["sampwidth"], 2)
        self.assertEqual(decoded["framerate"], 16000)
        self.assertEqual(decoded["nframes"], 800)
        self.assertEqual(len(samples), 800)
        self.assertGreater(nbytes, 0)
        self.assertEqual(decoded["frames"], b"\x00\x00" * 800)

        random_samples, random_uri, _ = gen_audio_data_uri("random", 0.05, 16000)
        random_decoded = self._decode_wav_uri(random_uri)
        self.assertEqual(random_decoded["nframes"], 800)
        self.assertTrue(np.any(random_samples != 0))

    def test_audio_sampler(self):
        rows = sample_audio_requests(
            num_requests=2,
            audio_count=1,
            input_len=8,
            output_len=4,
            range_ratio=0.0,
            processor=self.processor,
            audio_content="silence",
            audio_duration=0.05,
            sample_rate=16000,
            backend="sglang",
            random_audio_count=False,
        )
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(isinstance(row, DatasetRow) for row in rows))
        self.assertTrue(all(row.audio_data for row in rows))
        self.assertTrue(all("[AUDIO]" in row.prompt for row in rows))
        self.assertTrue(all(row.audio_prompt_len > 0 for row in rows))
        self.assertTrue(
            all(
                row.prompt_len == row.text_prompt_len + row.audio_prompt_len
                for row in rows
            )
        )
        decoded = self._decode_wav_uri(rows[0].audio_data[0])
        self.assertEqual(decoded["nframes"], 800)

    def test_audio_sampler_chat_backends_use_raw_prompt(self):
        for backend in ("sglang-oai-chat", "vllm-chat", "lmdeploy-chat"):
            with self.subTest(backend=backend):
                rows = sample_audio_requests(
                    num_requests=1,
                    audio_count=1,
                    input_len=8,
                    output_len=4,
                    range_ratio=0.0,
                    processor=self.processor,
                    audio_content="silence",
                    audio_duration=0.05,
                    sample_rate=16000,
                    backend=backend,
                    random_audio_count=False,
                )
                self.assertEqual(len(rows), 1)
                self.assertTrue(rows[0].audio_data)
                for marker in ("user:", "assistant:", "[AUDIO]"):
                    self.assertNotIn(marker, rows[0].prompt)

    def test_audio_sampler_random_clip_count(self):
        state = np.random.get_state()
        np.random.seed(20261225)
        try:
            rows = sample_audio_requests(
                num_requests=8,
                audio_count=3,
                input_len=8,
                output_len=4,
                range_ratio=0.0,
                processor=self.processor,
                audio_content="silence",
                audio_duration=0.05,
                sample_rate=16000,
                backend="sglang-oai-chat",
                random_audio_count=True,
            )
        finally:
            np.random.set_state(state)

        counts = [len(row.audio_data) for row in rows]
        self.assertTrue(all(1 <= count <= 3 for count in counts))
        self.assertGreater(len(set(counts)), 1)

    def test_audio_dataset_seed_is_independent_of_processor_initialization(self):
        dataset = AudioDataset.from_args(
            make_args(
                num_prompts=3,
                audio_content="random",
                seed=20261225,
            )
        )
        processor_init_count = 0

        def get_processor_with_rng_side_effects(_model_id):
            nonlocal processor_init_count
            processor_init_count += 1
            random.random()
            np.random.random(processor_init_count)
            return self.processor

        with patch(
            "sglang.benchmark.datasets.audio.get_processor",
            side_effect=get_processor_with_rng_side_effects,
        ):
            first = dataset.load(model_id="test-model")
            random.seed(999)
            np.random.seed(999)
            second = dataset.load(model_id="test-model")

        self.assertEqual(
            [
                (row.prompt, row.prompt_len, row.output_len, row.audio_data)
                for row in first
            ],
            [
                (row.prompt, row.prompt_len, row.output_len, row.audio_data)
                for row in second
            ],
        )

    def test_audio_cli_args_and_payload_construction(self):
        parser = argparse.ArgumentParser()
        TrafficArgs.add_cli_args(parser)
        parsed = parser.parse_args(
            [
                "--dataset-name",
                "audio",
                "--audio-count",
                "2",
                "--audio-duration",
                "1.5",
                "--audio-sample-rate",
                "8000",
                "--audio-content",
                "silence",
                "--random-audio-count",
            ]
        )
        args = TrafficArgs.from_cli_args(parsed)
        self.assertEqual(args.dataset_name, "audio")
        self.assertEqual(args.audio_count, 2)
        self.assertEqual(args.audio_duration, 1.5)
        self.assertEqual(args.audio_sample_rate, 8000)
        self.assertEqual(args.audio_content, "silence")
        self.assertTrue(args.random_audio_count)

        with self.assertRaises(SystemExit):
            parser.parse_args(["--dataset-name", "audio", "--audio-content", "noise"])

        audio_uri = "data:audio/wav;base64,AAAA"
        messages = build_openai_chat_messages(
            prompt="transcribe",
            audio_data=[audio_uri],
        )
        self.assertEqual(
            messages,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio_url", "audio_url": {"url": audio_uri}},
                        {"type": "text", "text": "transcribe"},
                    ],
                }
            ],
        )

    def test_audio_requests_send_chat_and_generate_payloads(self):
        audio_uri = "data:audio/wav;base64,AAAA"
        captured = {}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                captured[self.path] = body
                if self.path.endswith("/generate"):
                    payload = {
                        "text": "ok",
                        "meta_info": {"prompt_tokens": 4, "completion_tokens": 1},
                    }
                else:
                    payload = {
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "ok"},
                                "finish_reason": "length",
                            }
                        ],
                        "usage": {"prompt_tokens": 4, "completion_tokens": 1},
                    }
                raw = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, fmt, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            chat_req = RequestFuncInput(
                prompt="transcribe",
                api_url=f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                prompt_len=4,
                output_len=1,
                model="dummy-model",
                lora_name="",
                image_data=None,
                extra_request_body={},
                audio_data=[audio_uri],
                args=TrafficArgs(disable_stream=True, disable_ignore_eos=True),
            )
            chat_out = asyncio.run(async_request_openai_chat_completions(chat_req))
            self.assertTrue(chat_out.success, chat_out.error)
            chat_body = captured["/v1/chat/completions"]
            self.assertEqual(
                chat_body["messages"][0]["content"][0],
                {"type": "audio_url", "audio_url": {"url": audio_uri}},
            )
            self.assertEqual(
                chat_body["messages"][0]["content"][1],
                {"type": "text", "text": "transcribe"},
            )

            gen_req = RequestFuncInput(
                prompt="<audio>transcribe",
                api_url=f"http://127.0.0.1:{server.server_port}/generate",
                prompt_len=4,
                output_len=1,
                model="dummy-model",
                lora_name="",
                image_data=None,
                extra_request_body={},
                audio_data=[audio_uri],
                args=TrafficArgs(disable_stream=True, disable_ignore_eos=True),
            )
            gen_out = asyncio.run(async_request_sglang_generate(gen_req))
            self.assertTrue(gen_out.success, gen_out.error)
            self.assertEqual(captured["/generate"]["audio_data"], [audio_uri])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_gen_mm_prompt_excludes_special_tokens(self):
        tokenizer = create_lightweight_tokenizer()
        multimodal_special_tokens = [
            "<|image_pad|>",
            "<|video_pad|>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|vision_pad|>",
        ]
        tokenizer.add_special_tokens(
            {"additional_special_tokens": multimodal_special_tokens}
        )
        special_token_ids = set(
            tokenizer.convert_tokens_to_ids(multimodal_special_tokens)
        )
        image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        captured_population = {}

        def fake_choices(population, k):
            captured_population["tokens"] = population
            return population[:k]

        with patch(
            "sglang.benchmark.datasets.common.random.choices",
            side_effect=fake_choices,
        ):
            gen_mm_prompt(tokenizer, image_pad_id, token_num=8)

        sampled_pool = set(captured_population["tokens"])
        self.assertFalse(special_token_ids & sampled_pool)
        self.assertTrue(sampled_pool)

    def test_gen_mm_prompt_is_independent_of_vocab_order(self):
        class OrderedVocabTokenizer:
            all_special_ids = []

            def __init__(self, items):
                self.vocab = dict(items)

            def get_vocab(self):
                return self.vocab

            def decode(self, token_ids):
                return " ".join(map(str, token_ids))

        items = [(f"token_{token_id}", token_id) for token_id in range(32)]
        first = OrderedVocabTokenizer(items)
        second = OrderedVocabTokenizer(reversed(items))

        random.seed(20260717)
        first_prompt = gen_mm_prompt(first, image_pad_id=None, token_num=16)
        random.seed(20260717)
        second_prompt = gen_mm_prompt(second, image_pad_id=None, token_num=16)

        self.assertEqual(first_prompt, second_prompt)

    def test_mmmu_sampler(self):
        fake_records = [
            {"image_1": Image.new("RGB", (4, 4), color="white"), "question": "q1"},
            {"image_1": Image.new("RGB", (4, 4), color="white"), "question": "q2"},
            {"image_1": Image.new("RGB", (4, 4), color="white"), "question": "q3"},
        ]
        fake_dataset = _FakeMMMUDataset(fake_records)
        with patch(
            "sglang.benchmark.datasets.mmmu.load_dataset", return_value=fake_dataset
        ):
            rows = sample_mmmu_requests(
                num_requests=2,
                processor=self.processor,
                backend="sglang",
                fixed_output_len=6,
                random_sample=False,
            )
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(isinstance(row, DatasetRow) for row in rows))

    def test_mooncake_scheduler(self):
        records = [
            {"timestamp": 1000, "hash_ids": [1], "output_length": 5},
            {"timestamp": 2000, "hash_ids": [2], "output_length": 6},
        ]
        rows = asyncio.run(self._collect_mooncake_rows(records))
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(isinstance(row, DatasetRow) for row in rows))

    def test_speed_bench_sampler(self):
        """Each row's prompt_len is the token count of its chat-templated prompt."""
        dataset_path = self._write_speed_bench_jsonl()
        args = make_args(
            dataset_name="speed-bench",
            dataset_path=dataset_path,
            num_prompts=3,
        )
        from sglang.benchmark.datasets.speed_bench import SpeedBenchDataset

        dataset = SpeedBenchDataset.from_args(args)
        rows = dataset.load(self.tokenizer)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(isinstance(row, DatasetRow) for row in rows))
        self.assertTrue(all(row.output_len == 512 for row in rows))

        with open(dataset_path) as f:
            source_prompts = [json.loads(line)["turns"][0] for line in f]
        templated_lens = {
            len(
                self.tokenizer.encode(
                    self.tokenizer.apply_chat_template(
                        [{"role": "user", "content": text}],
                        tokenize=False,
                        add_generation_prompt=True,
                    ),
                    add_special_tokens=False,
                )
            )
            for text in source_prompts
        }
        for row in rows:
            self.assertIn(row.prompt_len, templated_lens)

    def test_speed_bench_category_filter(self):
        dataset_path = self._write_speed_bench_jsonl()
        args = make_args(
            dataset_name="speed-bench",
            dataset_path=dataset_path,
            num_prompts=2,
            speed_bench_category="low_entropy",
        )
        from sglang.benchmark.datasets.speed_bench import SpeedBenchDataset

        dataset = SpeedBenchDataset.from_args(args)
        rows = dataset.load(self.tokenizer)
        # Only 2 low_entropy rows in the fixture, num_prompts=2
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(isinstance(row, DatasetRow) for row in rows))

    def test_speed_bench_output_len_override(self):
        dataset_path = self._write_speed_bench_jsonl()
        args = make_args(
            dataset_name="speed-bench",
            dataset_path=dataset_path,
            num_prompts=2,
            speed_bench_output_len=128,
        )
        from sglang.benchmark.datasets.speed_bench import SpeedBenchDataset

        dataset = SpeedBenchDataset.from_args(args)
        rows = dataset.load(self.tokenizer)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row.output_len == 128 for row in rows))

    def test_speed_bench_empty_category_raises(self):
        dataset_path = self._write_speed_bench_jsonl()
        args = make_args(
            dataset_name="speed-bench",
            dataset_path=dataset_path,
            num_prompts=1,
            speed_bench_category="nonexistent_category",
        )
        from sglang.benchmark.datasets.speed_bench import SpeedBenchDataset

        dataset = SpeedBenchDataset.from_args(args)
        with self.assertRaises(ValueError):
            dataset.load(self.tokenizer)

    def test_speed_bench_no_path_raises(self):
        args = make_args(
            dataset_name="speed-bench",
            dataset_path="",
            num_prompts=1,
        )
        from sglang.benchmark.datasets.speed_bench import SpeedBenchDataset

        with self.assertRaises(ValueError):
            SpeedBenchDataset.from_args(args)

    def test_agentic_trace_sampler(self):
        dataset_path = self._write_agentic_trace_json()
        args = make_args(
            dataset_name="agentic-trace",
            dataset_path=dataset_path,
            num_prompts=10,
        )
        dataset = AgenticTraceDataset.from_args(args)
        rows = dataset.load(self.tokenizer)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(isinstance(row, DatasetRow) for row in rows))
        self.assertTrue(
            all(row.output_len == DEFAULT_AGENTIC_OUTPUT_LEN for row in rows)
        )
        # Multi-turn shape: prompt is a list of per-turn message lists, with
        # the empty third turn of the first conversation dropped.
        self.assertEqual(len(rows[0].prompt), 2)
        self.assertEqual(len(rows[1].prompt), 1)
        self.assertEqual(rows[0].prompt[0][0]["role"], "system")
        self.assertEqual(rows[0].prompt_len, 100)
        self.assertEqual(rows[1].prompt_len, 50)

    def test_agentic_trace_offset_and_max_turns(self):
        dataset_path = self._write_agentic_trace_json()
        args = make_args(
            dataset_name="agentic-trace",
            dataset_path=dataset_path,
            num_prompts=10,
            sharegpt_output_len=64,
            dataset_offset=1,
            agentic_max_turns=1,
        )
        dataset = AgenticTraceDataset.from_args(args)
        rows = dataset.load(self.tokenizer)
        self.assertEqual(len(rows), 2)
        # offset=1 rotates the second (single-turn) conversation to the front.
        self.assertEqual(rows[0].prompt_len, 50)
        self.assertTrue(all(len(row.prompt) == 1 for row in rows))
        self.assertTrue(all(row.output_len == 64 for row in rows))

    def test_agentic_trace_invalid_input_raises(self):
        args = make_args(
            dataset_name="agentic-trace",
            dataset_path=str(self.tmpdir_path / "missing.json"),
            num_prompts=1,
        )
        with self.assertRaises(FileNotFoundError):
            AgenticTraceDataset.from_args(args).load(self.tokenizer)

        empty_path = self.tmpdir_path / "empty_trace.json"
        with open(empty_path, "w") as f:
            json.dump({"metadata": {}, "conversations": []}, f)
        args = make_args(
            dataset_name="agentic-trace",
            dataset_path=str(empty_path),
            num_prompts=1,
        )
        with self.assertRaises(ValueError):
            AgenticTraceDataset.from_args(args).load(self.tokenizer)

    def test_dataset_mapping_and_dispatch(self):
        expected = {
            "agentic-trace",
            "sharegpt",
            "custom",
            "openai",
            "random",
            "random-ids",
            "generated-shared-prefix",
            "mmmu",
            "image",
            "audio",
            "mooncake",
            "speed-bench",
        }
        self.assertTrue(expected.issubset(set(DATASET_MAPPING.keys())))

        sharegpt_path = self._write_sharegpt_json()
        mooncake_path = self._write_mooncake_jsonl()

        random_args = make_args(dataset_name="random-ids", tokenize_prompt=True)
        random_rows = get_dataset(random_args, self.tokenizer, model_id="dummy-model")
        self.assertEqual(len(random_rows), random_args.num_prompts)
        self.assertTrue(all(isinstance(row.prompt, list) for row in random_rows))

        sharegpt_args = make_args(dataset_name="sharegpt", dataset_path=sharegpt_path)
        sharegpt_rows = get_dataset(
            sharegpt_args, self.tokenizer, model_id="dummy-model"
        )
        self.assertEqual(len(sharegpt_rows), sharegpt_args.num_prompts)

        mooncake_args = make_args(
            dataset_name="mooncake",
            dataset_path=mooncake_path,
            num_prompts=1,
        )
        mooncake_rows = get_dataset(
            mooncake_args, self.tokenizer, model_id="dummy-model"
        )
        self.assertEqual(len(mooncake_rows), 1)
        self.assertIsInstance(mooncake_rows[0], dict)

        with patch(
            "sglang.benchmark.datasets.image.get_processor",
            return_value=self.processor,
        ):
            image_args = make_args(dataset_name="image")
            image_rows = get_dataset(image_args, self.tokenizer, model_id="dummy-model")
        self.assertEqual(len(image_rows), image_args.num_prompts)

        with patch(
            "sglang.benchmark.datasets.audio.get_processor",
            return_value=self.processor,
        ):
            audio_args = make_args(dataset_name="audio")
            audio_rows = get_dataset(audio_args, self.tokenizer, model_id="dummy-model")
        self.assertEqual(len(audio_rows), audio_args.num_prompts)
        self.assertTrue(all(row.audio_data for row in audio_rows))

        fake_mmmu_dataset = _FakeMMMUDataset(
            [{"image_1": Image.new("RGB", (4, 4), color="white"), "question": "q"}]
        )
        with (
            patch(
                "sglang.benchmark.datasets.mmmu.get_processor",
                return_value=self.processor,
            ),
            patch(
                "sglang.benchmark.datasets.mmmu.load_dataset",
                return_value=fake_mmmu_dataset,
            ),
        ):
            mmmu_args = make_args(dataset_name="mmmu", num_prompts=1)
            mmmu_rows = get_dataset(mmmu_args, self.tokenizer, model_id="dummy-model")
        self.assertEqual(len(mmmu_rows), 1)

        gsp_args = make_args(
            dataset_name="generated-shared-prefix",
            gsp_num_groups=2,
            gsp_prompts_per_group=2,
        )
        gsp_rows = get_dataset(gsp_args, self.tokenizer, model_id="dummy-model")
        self.assertEqual(len(gsp_rows), 4)
        self.assertTrue(all(isinstance(row, DatasetRow) for row in gsp_rows))

        speed_bench_path = self._write_speed_bench_jsonl()
        speed_bench_args = make_args(
            dataset_name="speed-bench",
            dataset_path=speed_bench_path,
            num_prompts=2,
        )
        speed_bench_rows = get_dataset(
            speed_bench_args, self.tokenizer, model_id="dummy-model"
        )
        self.assertEqual(len(speed_bench_rows), 2)
        self.assertTrue(all(isinstance(row, DatasetRow) for row in speed_bench_rows))

        agentic_args = make_args(
            dataset_name="agentic-trace",
            dataset_path=self._write_agentic_trace_json(),
            num_prompts=2,
        )
        agentic_rows = get_dataset(agentic_args, self.tokenizer, model_id="dummy-model")
        self.assertEqual(len(agentic_rows), 2)
        self.assertTrue(all(isinstance(row, DatasetRow) for row in agentic_rows))

    def test_gsp_token_ids_have_exact_lengths_and_statistics(self):
        args = make_args(
            tokenize_prompt=True,
            gsp_system_prompt_len=8,
            gsp_question_len=4,
            gsp_range_ratio=1.0,
            gsp_fast_prepare=True,
            gsp_send_routing_key=True,
        )
        dataset = GeneratedSharedPrefixDataset.from_args(args)
        with (
            patch.object(self.tokenizer, "encode", side_effect=AssertionError),
            patch.object(self.tokenizer, "decode", side_effect=AssertionError),
            patch("builtins.print") as print_mock,
        ):
            rows = dataset.load(self.tokenizer)
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(len(row.prompt), 12)
            self.assertEqual(row.prompt_len, 12)
            self.assertTrue(all(isinstance(token, int) for token in row.prompt))
        printed = "\n".join(str(call.args[0]) for call in print_mock.call_args_list)
        self.assertIn(f"Total input tokens: {12 * len(rows)}", printed)
        self.assertIn("Average system prompt length: 8.0 tokens", printed)
        self.assertIn("Average question length: 4.0 tokens", printed)

    def test_gsp_token_ids_reject_multiple_turns(self):
        parser = argparse.ArgumentParser()
        with (
            patch("sys.stderr", new_callable=io.StringIO) as stderr,
            self.assertRaises(SystemExit) as error,
        ):
            validate_parsed_gsp_args(
                parser,
                make_args(
                    dataset_name="generated-shared-prefix",
                    tokenize_prompt=True,
                    gsp_num_turns=2,
                ),
            )
        self.assertEqual(error.exception.code, 2)
        self.assertIn("--gsp-num-turns=1", stderr.getvalue())
        with self.assertRaisesRegex(ValueError, "--gsp-num-turns=1"):
            GeneratedSharedPrefixDataset.from_args(
                make_args(tokenize_prompt=True, gsp_num_turns=2)
            )
        with self.assertRaisesRegex(ValueError, "num_turns=1"):
            sample_generated_shared_prefix_requests(
                num_groups=2,
                prompts_per_group=2,
                system_prompt_len=8,
                question_len=4,
                output_len=2,
                range_ratio=1.0,
                tokenizer=self.tokenizer,
                seed=42,
                input_ids=True,
                num_turns=2,
            )

    def test_get_dataset_unknown_dataset(self):
        args = make_args(dataset_name="not-a-dataset")
        with self.assertRaises(ValueError):
            get_dataset(args, self.tokenizer, model_id="dummy-model")

    # ------------------------------------------------------------------
    # Generated-shared-prefix Zipf sampling
    # ------------------------------------------------------------------

    def _run_gsp(
        self,
        *,
        mode="uniform",
        alpha=None,
        seed=42,
        num_groups=4,
        prompts_per_group=5,
        num_turns=1,
        send_routing_key=False,
        ordered=True,
        range_ratio=1.0,
        system_prompt_len=4,
        question_len=3,
        output_len=2,
        fast_prepare=True,
        global_seed=None,
    ):
        # GSP's own `seed` kwarg only feeds the cache filename; reproducibility
        # of compute_random_lens / gen_prompt comes from seeding the module
        # globals before calling. Tests must seed both random and numpy here.
        seed_for_globals = global_seed if global_seed is not None else seed
        random.seed(seed_for_globals)
        np.random.seed(seed_for_globals)
        return sample_generated_shared_prefix_requests(
            num_groups=num_groups,
            prompts_per_group=prompts_per_group,
            system_prompt_len=system_prompt_len,
            question_len=question_len,
            output_len=output_len,
            range_ratio=range_ratio,
            tokenizer=self.tokenizer,
            seed=seed,
            send_routing_key=send_routing_key,
            num_turns=num_turns,
            fast_prepare=fast_prepare,
            ordered=ordered,
            group_distribution=mode,
            zipf_alpha=alpha,
        )

    @staticmethod
    def _row_fields(rows):
        return [(r.prompt, r.prompt_len, r.output_len, r.routing_key) for r in rows]

    def test_gsp_uniform_default_unchanged(self):
        # Uniform mode returns the documented number of rows and is
        # bit-reproducible under fixed seeding of the global RNGs.
        rows_a = self._run_gsp(
            mode="uniform", num_groups=3, prompts_per_group=4, seed=7
        )
        rows_b = self._run_gsp(
            mode="uniform", num_groups=3, prompts_per_group=4, seed=7
        )
        self.assertEqual(len(rows_a), 3 * 4)
        self.assertEqual(self._row_fields(rows_a), self._row_fields(rows_b))

    def test_gsp_default_ignores_legacy_fast_cache(self):
        common = dict(num_groups=3, prompts_per_group=4, seed=7)
        fast_rows = self._run_gsp(ordered=False, fast_prepare=True, **common)
        legacy_path = (
            self.tmpdir_path
            / ".cache"
            / "sglang"
            / "benchmark"
            / f"gen_shared_prefix_7_3_4_4_3_2_{type(self.tokenizer).__name__}.pkl"
        )
        with legacy_path.open("wb") as handle:
            pickle.dump(fast_rows, handle)

        rows = self._run_gsp(ordered=False, fast_prepare=False, **common)
        self.assertEqual(len(rows), len(fast_rows))
        for row in rows:
            self.assertEqual(row.prompt_len, len(self.tokenizer.encode(row.prompt)))

    def test_zipf_group_probs_helper(self):
        # Rank-based probability vector: weight(rank) = 1 / rank ** alpha,
        # normalized to sum to 1, with rank starting at 1.
        probs_n3_a1 = _zipf_group_probs(3, 1.0)
        expected_n3_a1 = np.array([6.0, 3.0, 2.0]) / 11.0
        np.testing.assert_allclose(probs_n3_a1, expected_n3_a1, atol=1e-12)
        self.assertAlmostEqual(float(probs_n3_a1.sum()), 1.0, places=12)

        probs_n4_a15 = _zipf_group_probs(4, 1.5)
        ranks = np.arange(1, 5, dtype=np.float64)
        ref = 1.0 / ranks**1.5
        ref = ref / ref.sum()
        np.testing.assert_allclose(probs_n4_a15, ref, atol=1e-12)
        # Three-decimal pin against a hand-computable reference.
        np.testing.assert_allclose(
            np.round(probs_n4_a15, 3),
            np.array([0.598, 0.212, 0.115, 0.075]),
            atol=1e-3,
        )

    def test_zipf_group_probs_not_lora_skewed_formula(self):
        # The helper must NOT use the LoRA `skewed` alpha**-i exponential
        # formula; for alpha=1.5, N=4 the two formulas differ noticeably.
        actual = _zipf_group_probs(4, 1.5)
        lora_weights = np.array([1.5**-i for i in range(4)], dtype=np.float64)
        lora_probs = lora_weights / lora_weights.sum()
        self.assertFalse(
            np.allclose(actual, lora_probs, atol=1e-3),
            "Zipf helper must use rank-based 1/rank**alpha, not LoRA alpha**-i",
        )

    def test_zipf_reproducible_with_seed(self):
        # Same seed + same args -> identical rows, including order, under
        # both the in-order and shuffled paths.
        kwargs = dict(
            mode="zipf", alpha=1.7, seed=11, num_groups=4, prompts_per_group=10
        )
        rows_a = self._run_gsp(**kwargs)
        rows_b = self._run_gsp(**kwargs)
        self.assertEqual(len(rows_a), 4 * 10)
        self.assertEqual(self._row_fields(rows_a), self._row_fields(rows_b))

        # Also under the shuffled path.
        rows_c = self._run_gsp(ordered=False, **kwargs)
        rows_d = self._run_gsp(ordered=False, **kwargs)
        self.assertEqual(self._row_fields(rows_c), self._row_fields(rows_d))

    def test_zipf_different_seeds_differ(self):
        # Different seeds -> at least one differing slot under Zipf sampling.
        base = dict(mode="zipf", alpha=1.7, num_groups=4, prompts_per_group=10)
        rows_a = self._run_gsp(seed=11, **base)
        rows_b = self._run_gsp(seed=12, **base)
        self.assertEqual(len(rows_a), len(rows_b))
        self.assertNotEqual(self._row_fields(rows_a), self._row_fields(rows_b))

    def test_zipf_does_not_perturb_global_random_state(self):
        # The Zipf branch must consume zero draws from the global random /
        # numpy.random state. Therefore the per-slot generated questions and
        # system prompts under uniform and Zipf modes for the same args and
        # the same global seed are byte-equal.
        common = dict(
            num_groups=4,
            prompts_per_group=6,
            system_prompt_len=4,
            question_len=3,
            output_len=2,
            range_ratio=1.0,
            seed=99,
            ordered=True,
            send_routing_key=False,
            fast_prepare=True,
            global_seed=99,
        )
        uniform_rows = self._run_gsp(mode="uniform", **common)
        zipf_rows = self._run_gsp(mode="zipf", alpha=1.3, **common)

        # Slot i in uniform mode pairs system_prompts[i // P] with
        # questions[i // P][i % P], so the question substring after the
        # delimiter is exactly the i-th question. Same construction is used by
        # the Zipf branch (only the system prompt changes per slot), so the
        # question substrings must match slot-by-slot under the same global
        # seed.
        delim = "\n\n"

        def question_of(prompt):
            return prompt.split(delim, 1)[1]

        uniform_questions = [question_of(r.prompt) for r in uniform_rows]
        zipf_questions = [question_of(r.prompt) for r in zipf_rows]
        self.assertEqual(uniform_questions, zipf_questions)

        # The set of system prompts (which the gen_prompt path generates) must
        # also match between modes (set equality, since Zipf reuses prefixes).
        def system_of(prompt):
            return prompt.split(delim, 1)[0]

        self.assertEqual(
            set(system_of(r.prompt) for r in uniform_rows),
            set(system_of(r.prompt) for r in zipf_rows),
        )

    def test_zipf_deterministic_per_group_counts(self):
        # The per-group counts are deterministic and pinned for a known
        # (num_groups, prompts_per_group, alpha, seed) tuple. Any drift in
        # the Zipf sampling implementation will trip this assertion.
        rows = self._run_gsp(
            mode="zipf",
            alpha=2.0,
            seed=0,
            num_groups=4,
            prompts_per_group=25,
            send_routing_key=True,
            ordered=True,
        )
        self.assertEqual(len(rows), 4 * 25)
        # routing_key format is "<uuid8>_<timestamp>_<group_idx>".
        per_group = Counter(int(r.routing_key.rsplit("_", 1)[-1]) for r in rows)
        # Pinned counts derived from the implementation for
        # (N=4, P=25, alpha=2.0, seed=0) using numpy.random.default_rng(seed)
        # and rng.choice over _zipf_group_probs(N, alpha).
        self.assertEqual(
            dict(per_group),
            {0: 63, 1: 18, 2: 12, 3: 7},
        )
        # Independent skew sanity check: rank-1 (hottest) > rank-N (coldest).
        self.assertGreater(per_group[0], per_group[3])

    def test_zipf_uses_distinct_cache_from_uniform(self):
        # The on-disk cache key includes group_distribution and zipf_alpha,
        # so uniform mode, zipf alpha=1.0, and zipf alpha=2.0 each get their
        # own file. Uniform mode never reads a zipf cache and vice versa.
        from sglang.benchmark.datasets import generated_shared_prefix as gsp_mod

        fake_home = self.tmpdir_path / "fakehome"
        fake_home.mkdir()

        common = dict(
            num_groups=2,
            prompts_per_group=3,
            system_prompt_len=4,
            question_len=3,
            output_len=2,
            range_ratio=1.0,
            seed=5,
            send_routing_key=False,
            num_turns=1,
            fast_prepare=True,
            ordered=True,
        )

        with patch.object(gsp_mod.Path, "home", return_value=fake_home):
            uniform_path = get_gen_prefix_cache_path(
                seed=common["seed"],
                num_groups=common["num_groups"],
                prompts_per_group=common["prompts_per_group"],
                system_prompt_len=common["system_prompt_len"],
                question_len=common["question_len"],
                output_len=common["output_len"],
                tokenizer=self.tokenizer,
                ordered=common["ordered"],
                fast_prepare=common["fast_prepare"],
            )
            zipf_path_a = get_gen_prefix_cache_path(
                seed=common["seed"],
                num_groups=common["num_groups"],
                prompts_per_group=common["prompts_per_group"],
                system_prompt_len=common["system_prompt_len"],
                question_len=common["question_len"],
                output_len=common["output_len"],
                tokenizer=self.tokenizer,
                group_distribution="zipf",
                zipf_alpha=1.5,
                ordered=common["ordered"],
                fast_prepare=common["fast_prepare"],
            )
            zipf_path_b = get_gen_prefix_cache_path(
                seed=common["seed"],
                num_groups=common["num_groups"],
                prompts_per_group=common["prompts_per_group"],
                system_prompt_len=common["system_prompt_len"],
                question_len=common["question_len"],
                output_len=common["output_len"],
                tokenizer=self.tokenizer,
                group_distribution="zipf",
                zipf_alpha=2.0,
                ordered=common["ordered"],
                fast_prepare=common["fast_prepare"],
            )
            self.assertNotEqual(uniform_path, zipf_path_a)
            self.assertNotEqual(zipf_path_a, zipf_path_b)

            # Run each mode; each writes its own cache file.
            self._run_gsp(mode="uniform", **common)
            self._run_gsp(mode="zipf", alpha=1.5, **common)
            self._run_gsp(mode="zipf", alpha=2.0, **common)
            self.assertTrue(uniform_path.exists())
            self.assertTrue(zipf_path_a.exists())
            self.assertTrue(zipf_path_b.exists())

            # Sentinel into the uniform cache: zipf must not read it.
            sentinel = [DatasetRow(prompt="SENTINEL", prompt_len=1, output_len=1)]
            with open(uniform_path, "wb") as f:
                pickle.dump(sentinel, f)
            zipf_rows = self._run_gsp(mode="zipf", alpha=1.5, **common)
            self.assertNotEqual(zipf_rows, sentinel)

            # Second zipf call with same args must load from cache (no
            # regeneration). Mutate the zipf cache to a sentinel and confirm.
            zipf_sentinel = [
                DatasetRow(prompt="ZIPF_SENTINEL", prompt_len=1, output_len=1)
            ]
            with open(zipf_path_a, "wb") as f:
                pickle.dump(zipf_sentinel, f)
            reloaded = self._run_gsp(mode="zipf", alpha=1.5, **common)
            self.assertEqual(reloaded, zipf_sentinel)

    def test_gsp_cache_is_keyed_by_ordered_and_fast_prepare(self):
        """A cached run must not be served to a run that differs in --gsp-ordered
        or --gsp-fast-prepare: the first decides whether rows are shuffled, the
        second stores prompt_len=1 in every row."""
        common = dict(num_groups=3, prompts_per_group=4, seed=11)

        default_rows = self._run_gsp(ordered=False, fast_prepare=False, **common)
        self.assertTrue(all(row.prompt_len > 1 for row in default_rows))

        ordered_rows = self._run_gsp(ordered=True, fast_prepare=False, **common)
        system_prompts = [row.prompt.split("\n\n")[0] for row in ordered_rows]
        runs = [prompt for prompt, _ in itertools.groupby(system_prompts)]
        self.assertEqual(len(runs), len(set(runs)))

        fast_rows = self._run_gsp(ordered=False, fast_prepare=True, **common)
        self.assertEqual({row.prompt_len for row in fast_rows}, {1})

        cached_rows = self._run_gsp(ordered=False, fast_prepare=False, **common)
        self.assertEqual(self._row_fields(cached_rows), self._row_fields(default_rows))

    def test_zipf_total_rows_and_unique_prompts(self):
        # Total returned row count under Zipf equals num_groups *
        # prompts_per_group (identical to uniform mode) and every prompt
        # string is unique even when groups repeat.
        rows = self._run_gsp(
            mode="zipf",
            alpha=2.5,
            seed=3,
            num_groups=4,
            prompts_per_group=10,
            send_routing_key=False,
        )
        self.assertEqual(len(rows), 4 * 10)
        self.assertEqual(len({r.prompt for r in rows}), len(rows))

    def test_zipf_ordered_preserves_generation_order(self):
        # With ordered=True, output preserves the sampled order and matches
        # an independently re-derived group sequence from default_rng(seed).
        rows = self._run_gsp(
            mode="zipf",
            alpha=1.5,
            seed=21,
            num_groups=3,
            prompts_per_group=8,
            send_routing_key=True,
            ordered=True,
        )
        observed_groups = [int(r.routing_key.rsplit("_", 1)[-1]) for r in rows]

        # Independently reproduce the expected group sequence: an isolated
        # default_rng(seed) over _zipf_group_probs(N, alpha) sampling
        # N * P slots.
        expected_rng = np.random.default_rng(21)
        expected_probs = _zipf_group_probs(3, 1.5)
        expected_groups = expected_rng.choice(
            3, size=3 * 8, replace=True, p=expected_probs
        ).tolist()
        self.assertEqual(observed_groups, expected_groups)

    def test_zipf_shuffle_path_matches_uniform_shuffle(self):
        # When ordered=False, both modes go through random.shuffle on a list
        # of equal length, so the same global RNG seed yields the same
        # permutation. Verified indirectly: two Zipf calls with the same
        # global seed produce identical orderings.
        kwargs = dict(
            mode="zipf",
            alpha=1.2,
            seed=8,
            num_groups=4,
            prompts_per_group=6,
            send_routing_key=False,
            ordered=False,
            global_seed=8,
        )
        rows_a = self._run_gsp(**kwargs)
        rows_b = self._run_gsp(**kwargs)
        self.assertEqual(self._row_fields(rows_a), self._row_fields(rows_b))

    # ------------------------------------------------------------------
    # CLI / from_args validation
    # ------------------------------------------------------------------

    def test_from_args_rejects_invalid_distribution_and_alpha(self):
        # Defensive validation in from_args protects in-process callers
        # that build a Namespace by hand and bypass the argparse boundary
        # in server_traffic.py. Covers: unknown distribution, zipf without
        # alpha, uniform with alpha, and non-finite/non-positive alpha.
        cases = [
            {"gsp_group_distribution": "not-a-distribution", "gsp_zipf_alpha": None},
            {"gsp_group_distribution": "zipf", "gsp_zipf_alpha": None},
            {"gsp_group_distribution": "uniform", "gsp_zipf_alpha": 1.0},
            {"gsp_group_distribution": "zipf", "gsp_zipf_alpha": 0.0},
            {"gsp_group_distribution": "zipf", "gsp_zipf_alpha": -0.5},
            {"gsp_group_distribution": "zipf", "gsp_zipf_alpha": float("nan")},
            {"gsp_group_distribution": "zipf", "gsp_zipf_alpha": float("inf")},
            {"gsp_group_distribution": "zipf", "gsp_zipf_alpha": float("-inf")},
        ]
        for case in cases:
            args = make_args(dataset_name="generated-shared-prefix", **case)
            with self.assertRaises(ValueError, msg=f"case={case}"):
                GeneratedSharedPrefixDataset.from_args(args)

    def test_serving_benchmark_cli_rejects_invalid_flush_cache_timeout(self):
        """Invalid timeouts fail before the benchmark contacts a server or hangs."""
        res = _server_traffic_cli_results()["flush_cache_timeout"]
        self.assertEqual(res.returncode, 2, res.stderr)
        self.assertIn("expected a finite float > 0", res.stderr)

        for value in ("1e999", "0", "-1"):
            with self.subTest(value=value):
                with self.assertRaises(argparse.ArgumentTypeError):
                    _finite_positive_float(value)

    def test_server_traffic_cli_rejects_zipf_without_alpha_before_server(self):
        # Malformed CLI combinations (zipf with no alpha) must fail at
        # argparse time so users see the GSP-flag error directly, not a
        # downstream connection or model-fetch failure.
        res = _server_traffic_cli_results()["zipf_without_alpha"]
        # parser.error() exits with code 2 (argparse convention).
        self.assertEqual(res.returncode, 2, res.stderr)
        stderr = res.stderr + res.stdout
        self.assertIn("--gsp-group-distribution", stderr)
        self.assertIn("--gsp-zipf-alpha", stderr)
        # The error must mention the GSP flags directly, not a network or
        # model-discovery problem masquerading as the failure.
        for forbidden in [
            "HTTPConnectionPool",
            "HTTPSConnectionPool",
            "Connection refused",
            "Failed to fetch model",
            "Traceback",
        ]:
            self.assertNotIn(forbidden, stderr)

    def test_server_traffic_cli_rejects_uniform_with_alpha_before_server(self):
        # The complementary malformation: uniform distribution with an
        # explicit alpha value. Must also fail at argparse time.
        res = _server_traffic_cli_results()["uniform_with_alpha"]
        self.assertEqual(res.returncode, 2, res.stderr)
        stderr = res.stderr + res.stdout
        self.assertIn("--gsp-group-distribution", stderr)
        self.assertIn("--gsp-zipf-alpha", stderr)
        for forbidden in [
            "HTTPConnectionPool",
            "HTTPSConnectionPool",
            "Connection refused",
            "Failed to fetch model",
            "Traceback",
        ]:
            self.assertNotIn(forbidden, stderr)


class TestDatasetSpecificResultArgs(unittest.TestCase):
    """`dataset_specific_args` should only surface args for the active dataset."""

    def _args(self, dataset_name: str) -> SimpleNamespace:
        return SimpleNamespace(
            dataset_name=dataset_name,
            sharegpt_output_len=None,
            random_input_len=1024,
            random_output_len=1024,
            random_range_ratio=0.0,
            gsp_num_groups=64,
            gsp_prompts_per_group=16,
            gsp_system_prompt_len=2048,
            gsp_question_len=128,
            gsp_output_len=256,
            gsp_range_ratio=1.0,
            gsp_group_distribution="uniform",
            gsp_zipf_alpha=None,
            audio_count=1,
            audio_duration=5.0,
            audio_sample_rate=16000,
            audio_content="random",
        )

    def test_random_dataset_omits_gsp_and_sharegpt(self):
        from sglang.benchmark.traffic_args import dataset_specific_args

        result = dataset_specific_args(self._args("random"))
        self.assertEqual(
            result,
            {
                "random_input_len": 1024,
                "random_output_len": 1024,
                "random_range_ratio": 0.0,
            },
        )

    def test_audio_dataset_reports_audio_shaping_args(self):
        from sglang.benchmark.traffic_args import dataset_specific_args

        result = dataset_specific_args(self._args("audio"))
        self.assertEqual(
            result,
            {
                "random_input_len": 1024,
                "random_output_len": 1024,
                "random_range_ratio": 0.0,
                "audio_count": 1,
                "audio_duration": 5.0,
                "audio_sample_rate": 16000,
                "audio_content": "random",
            },
        )

    def test_mmmu_dataset_reports_only_output_len(self):
        from sglang.benchmark.traffic_args import dataset_specific_args

        result = dataset_specific_args(self._args("mmmu"))
        self.assertEqual(result, {"random_output_len": 1024})

    def test_gsp_dataset_omits_random_and_sharegpt(self):
        from sglang.benchmark.traffic_args import dataset_specific_args

        result = dataset_specific_args(self._args("generated-shared-prefix"))
        self.assertNotIn("random_input_len", result)
        self.assertNotIn("sharegpt_output_len", result)
        self.assertEqual(result["gsp_system_prompt_len"], 2048)
        self.assertEqual(result["gsp_output_len"], 256)
        self.assertEqual(result["gsp_group_distribution"], "uniform")
        self.assertIsNone(result["gsp_zipf_alpha"])

    def test_sharegpt_like_datasets_report_only_sharegpt_output_len(self):
        from sglang.benchmark.traffic_args import dataset_specific_args

        for dataset_name in (
            "agentic-trace",
            "sharegpt",
            "custom",
            "autobench",
            "openai",
            "longbench_v2",
        ):
            result = dataset_specific_args(self._args(dataset_name))
            self.assertEqual(result, {"sharegpt_output_len": None}, dataset_name)

    def test_agentic_trace_reports_sharegpt_output_len_override(self):
        from sglang.benchmark.traffic_args import dataset_specific_args

        args = self._args("agentic-trace")
        args.sharegpt_output_len = 64
        self.assertEqual(dataset_specific_args(args), {"sharegpt_output_len": 64})

    def test_every_registered_dataset_is_classified(self):
        """A new dataset must get result keys or join the deliberate exceptions."""
        from sglang.benchmark.datasets import DATASET_MAPPING, DATASET_RESULT_ARG_KEYS

        unlisted = set(DATASET_MAPPING) - set(DATASET_RESULT_ARG_KEYS)
        self.assertEqual(unlisted, {"mooncake", "speed-bench"})

    def test_other_dataset_returns_empty(self):
        from sglang.benchmark.traffic_args import dataset_specific_args

        for dataset_name in ("mooncake", "speed-bench"):
            self.assertEqual(
                dataset_specific_args(self._args(dataset_name)), {}, dataset_name
            )


if __name__ == "__main__":
    unittest.main()
