"""A live decode stream survives retracting a prefill under Mooncake."""

import json
import re
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
)
from sglang.test.test_utils import ADMIN_LAUNCH_ARGS_FOR_TEST, admin_post

register_cuda_ci(est_time=130, stage="extra-a", runner_config="2-gpu-large")


class TestMooncakePrefillRetractPause(PDDisaggregationServerBase):
    capture_per_side_logs = True
    extra_prefill_env = {"SGLANG_ENABLE_DISAGG_PREFILL_RETRACT_PAUSE": "1"}
    extra_decode_env = {"SGLANG_ENABLE_DISAGG_PREFILL_RETRACT_PAUSE": "1"}

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        directory = tempfile.TemporaryDirectory(prefix="sglang-pd-retract-pause-")
        cls.addClassCleanup(directory.cleanup)
        root = Path(directory.name)
        cls.model = str(root / "before")
        cls.new_model = str(root / "after")
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
        config = LlamaConfig(
            vocab_size=len(tokenizer),
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=1,
            num_key_value_heads=1,
            max_position_embeddings=4096,
            # Tied random embeddings can make both checkpoints echo the prompt.
            tie_word_embeddings=False,
        )
        for seed, checkpoint in enumerate((cls.model, cls.new_model)):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                LlamaForCausalLM(config).to(torch.float16).save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
        common = [
            "--disable-overlap-schedule",
            "--disable-radix-cache",
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
            "--incremental-streaming-output",
            "--enable-memory-saver",
            "--disaggregation-enable-kv-checksum",
            "--chunked-prefill-size",
            "128",
            "--context-length",
            "4096",
            "--max-total-tokens",
            "8192",
            "--max-running-requests",
            "8",
            *ADMIN_LAUNCH_ARGS_FOR_TEST,
        ]
        cls.extra_prefill_args = list(common)
        cls.extra_decode_args = [*common, "--hicache-ratio", "1"]
        cls.launch_all()

    def _admin(self, url, path, **payload):
        response = admin_post(url + path, json=payload, timeout=45)
        self.assertEqual(response.status_code, 200, response.text)
        return response

    def _generate(self):
        payload = {
            "input_ids": list(range(200, 328)) * 18,
            "stream": True,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": 16,
                "ignore_eos": True,
            },
        }
        with requests.post(
            self.lb_url + "/generate", json=payload, stream=True, timeout=120
        ) as response:
            response.raise_for_status()
            result = None
            output_ids = []
            done = False
            for line in response.iter_lines():
                if line == b"data: [DONE]":
                    done = True
                elif line.startswith(b"data: "):
                    result = json.loads(line[6:])
                    self.assertNotIn("error", result)
                    output_ids.extend(result["output_ids"])
            self.assertTrue(done)
        self.assertIsNotNone(result)
        meta = result["meta_info"]
        self.assertEqual(meta["completion_tokens"], 16, result)
        self.assertEqual(meta["finish_reason"]["type"], "length", result)
        self.assertEqual(len(output_ids), 16)
        return {**result, "output_ids": output_ids}

    def _prefill_batches(self):
        return sum(
            len(re.findall(r"Prefill batch[^\n]*#new-token: 128,", buf.getvalue()))
            for buf in (self._prefill_stdout_buf, self._prefill_stderr_buf)
        )

    def _release_when_drained(self, url):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            response = admin_post(
                url + "/release_memory_occupation",
                json={"tags": ["kv_cache"]},
                timeout=10,
            )
            if response.ok:
                return
            self.assertIn("still running or queued", response.text)
            time.sleep(0.05)
        self.fail(f"Transfer still owns KV on {url}: {response.text}")

    def test_resume_recomputes_mid_chunk_with_new_weights(self):
        before = self._generate()
        self._admin(self.prefill_url, "/slow_down", forward_sleep_time=0.15)
        initial_batches = self._prefill_batches()
        paused = []
        released = []
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(self._generate)
            try:
                # The second chunk can launch only after the first chunk was
                # queued for KV transfer. The forward delay leaves many more
                # chunks after the pause reaches the scheduler.
                deadline = time.monotonic() + 15
                while self._prefill_batches() < initial_batches + 2:
                    self.assertFalse(pending.done(), "Request finished before pause")
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.01)
                for url in (self.prefill_url, self.decode_url):
                    self._admin(url, "/pause_generation", mode="retract")
                    paused.append(url)
                for url in paused:
                    self._release_when_drained(url)
                    released.append(url)
                for url in list(released):
                    self._admin(url, "/resume_memory_occupation", tags=["kv_cache"])
                    released.remove(url)
                    self._admin(
                        url,
                        "/update_weights_from_disk",
                        model_path=self.new_model,
                        keep_pause=True,
                    )
                self._admin(self.prefill_url, "/slow_down", forward_sleep_time=0)
                for url in list(paused):
                    self._admin(url, "/continue_generation", torch_empty_cache=False)
                    paused.remove(url)
                replay = pending.result(timeout=60)
            finally:
                for url in released:
                    self._admin(url, "/resume_memory_occupation", tags=["kv_cache"])
                for url in paused:
                    self._admin(url, "/continue_generation", torch_empty_cache=False)
        fresh = self._generate()
        self.assertEqual(replay["meta_info"]["num_retractions"], 1, replay)
        self.assertEqual(replay["output_ids"], fresh["output_ids"])
        self.assertNotEqual(before["output_ids"], fresh["output_ids"])


if __name__ == "__main__":
    unittest.main()
