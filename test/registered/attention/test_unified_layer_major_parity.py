"""Unified memory on layer-major pages (`--unified-memory-page-layout
layer-major`) serves the tokens and logprobs of token-major pages, bit for
bit, with the Triton backend: an MHA sliding-window model (gpt-oss-20b), a
GDN + MHA hybrid and a KDA + MLA hybrid under deterministic inference; the
GDN hybrid also on the default path, mixed prefill and decode batches
included, and the KDA hybrid also with FP8 rows.

Prompts span several pages and decode crosses page boundaries. The first
round sends one prompt at a time, so the second prompt reads the first one's
shared pages; the second round reads each prompt's own pages back from the
radix cache. Each server logs its sub-pools' layouts at boot, and a
layer-major view's flat getters raise, so a reader or writer that did not take
the paged rows would fail the request rather than misread it.
"""

import os
import tempfile
import threading
import time
import unittest

import requests
import zmq

from sglang.srt.observability import forward_pass_metrics
from sglang.srt.utils import kill_process_tree
from sglang.srt.utils.device import is_sm100_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=420, stage="extra-a", runner_config="1-gpu-large")
# gpt-oss-20b's case runs on Blackwell only (`TestGptOssLayerMajorParity`).
register_cuda_ci(est_time=540, stage="extra-b", runner_config="8-gpu-b300")

_SERVER_ENV = {"SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM": "0"}
_MAX_NEW_TOKENS = 40
_COMMON_ARGS = [
    "--skip-tokenizer-init",
    "--random-seed",
    "1",
    "--attention-backend",
    "triton",
]
# Two prompts that share 640 tokens, then prompts ending just short of, on,
# and well past a page boundary; ids stay inside every model's vocabulary.
_SHARED = [1] + [100 + (i * 37) % 900 for i in range(639)]
_PROMPTS = [
    _SHARED + [200 + i % 50 for i in range(57)],
    _SHARED + [300 + i % 50 for i in range(130)],
    [1] + [400 + (i * 11) % 500 for i in range(62)],
    [1] + [500 + (i * 13) % 400 for i in range(127)],
    [1] + [600 + (i * 7) % 300 for i in range(1500)],
]


class _MixedForwards:
    """Counts the forwards a server ran with prefill and decode requests in
    one batch (ForwardMode.MIXED), from the forward pass metrics it publishes
    on ``endpoint`` (--enable-forward-pass-metrics), while the block runs."""

    def __init__(self, endpoint: str):
        self.count = 0
        self._socket = zmq.Context.instance().socket(zmq.SUB)
        self._socket.setsockopt(zmq.SUBSCRIBE, b"")
        self._socket.setsockopt(zmq.RCVTIMEO, 100)
        self._socket.connect(endpoint)
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._receive, daemon=True)

    def __enter__(self):
        self._thread.start()
        # A subscriber only sees what is published after it has joined.
        time.sleep(1)
        return self

    def __exit__(self, *exc):
        # A forward's metrics follow it once its GPU time is read.
        time.sleep(1)
        self._done.set()
        self._thread.join()
        self._socket.close(linger=0)

    def _receive(self):
        while not self._done.is_set():
            try:
                *_, payload = self._socket.recv_multipart()
            except zmq.Again:
                continue
            scheduled = forward_pass_metrics.decode(payload).scheduled_requests
            if scheduled.num_prefill_requests and scheduled.num_decode_requests:
                self.count += 1


class LayerMajorParityBase(CustomTestCase):
    model: str = ""
    page_size: int = 64
    # Patterns of the token sub-pools the model's plan holds, each logged with
    # its layout.
    sub_pools: tuple = ("full",)
    extra_args: list = []
    # Under deterministic inference outputs do not depend on the batch, so the
    # second round sends every prompt in one request and compares logprobs bit
    # for bit. Without it, the second round's one request asks for each output
    # token's final hidden state instead: --enable-mixed-chunk can then put
    # prefill chunks in one batch with running decodes (it leaves out a request
    # that asks for logprobs, not one that asks for hidden states), each
    # server must be seen running such a forward, and the hidden states are
    # compared bit for bit.
    deterministic: bool = True
    # Another pattern each server's boot log must show, if any.
    boot_pattern: str = ""

    @classmethod
    def setUpClass(cls):
        if cls is LayerMajorParityBase:
            raise unittest.SkipTest("base class")
        cls.base_url = DEFAULT_URL_FOR_TEST

    def _serve(self, layout: str):
        """Two rounds of every prompt on one server, its boot log, and the
        mixed forwards it ran in the second round (None under deterministic
        inference)."""
        log = tempfile.NamedTemporaryFile(
            mode="w+", suffix=f".{layout}.log", delete=False
        )
        metrics = (
            None
            if self.deterministic
            else f"ipc://{tempfile.mkdtemp(prefix='layer_major_fpm_')}/fpm"
        )
        process = popen_launch_server(
            self.model,
            self.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=_COMMON_ARGS
            + (
                ["--enable-deterministic-inference"]
                if self.deterministic
                else [
                    "--enable-return-hidden-states",
                    "--enable-forward-pass-metrics",
                    "--forward-pass-metrics-ipc-name",
                    metrics,
                ]
            )
            + self.extra_args
            + [
                "--enable-unified-memory",
                "--page-size",
                str(self.page_size),
                "--unified-memory-page-layout",
                layout,
            ],
            env=_SERVER_ENV,
            return_stdout_stderr=(log, log),
        )
        mixed = None
        try:
            alone = [item for prompt in _PROMPTS for item in self._generate([prompt])]
            if self.deterministic:
                together = self._generate(_PROMPTS)
            else:
                # The first rank's endpoint (dp rank 0).
                with _MixedForwards(f"{metrics}.0") as forwards:
                    together = self._generate(_PROMPTS, logprobs=False)
                mixed = forwards.count
        finally:
            kill_process_tree(process.pid, wait_timeout=60)
        log.seek(0)
        text = log.read()
        log.close()
        os.unlink(log.name)
        return [alone, together], text, mixed

    def _generate(self, prompts, *, logprobs: bool = True):
        """Each prompt's (output tokens, their logprobs or else their final
        hidden states, cached tokens)."""
        response = requests.post(
            self.base_url + "/generate",
            json={
                "input_ids": prompts,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": _MAX_NEW_TOKENS,
                    "ignore_eos": True,
                },
                "return_logprob": logprobs,
                "return_hidden_states": not logprobs,
            },
            timeout=600,
        )
        response.raise_for_status()
        items = response.json()
        self.assertEqual(len(items), len(prompts))
        outputs = []
        for item in items:
            meta = item["meta_info"]
            if logprobs:
                values = [logprob for logprob, _, _ in meta["output_token_logprobs"]]
            else:
                values = meta["hidden_states"]
            self.assertEqual(len(item["output_ids"]), _MAX_NEW_TOKENS)
            self.assertEqual(len(values), _MAX_NEW_TOKENS)
            outputs.append((item["output_ids"], values, meta["cached_tokens"]))
        return outputs

    def test_layer_major_pages_match_token_major_pages(self):
        token_major, token_log, token_mixed = self._serve("token-major")
        layer_major, layer_log, layer_mixed = self._serve("layer-major")
        if not self.deterministic:
            # Both servers ran the second round's prefill chunks beside
            # running decodes.
            self.assertGreater(token_mixed, 0)
            self.assertGreater(layer_mixed, 0)
        for sub_pool in self.sub_pools:
            for layout, log in (("token_major", token_log), ("layer_major", layer_log)):
                self.assertRegex(log, rf"\b{sub_pool} \({layout}\)")
        if self.boot_pattern:
            for log in (token_log, layer_log):
                self.assertRegex(log, self.boot_pattern)
        # The second round read cached pages back (a prompt of under a page
        # has none to read).
        self.assertGreater(sum(cached for *_, cached in layer_major[1]), 0)
        for round_index, (expected, got) in enumerate(
            zip(token_major, layer_major, strict=True)
        ):
            for prompt, (want, have) in enumerate(zip(expected, got, strict=True)):
                with self.subTest(round=round_index, prompt=prompt):
                    # Tokens, logprobs or hidden states bit for bit, and
                    # cached tokens.
                    self.assertEqual(have, want)


class TestGptOssLayerMajorParity(LayerMajorParityBase):
    """MHA full and sliding-window sub-pools."""

    model = "openai/gpt-oss-20b"
    sub_pools = ("full", r"window_\d+")
    extra_args = ["--mem-fraction-static", "0.70"]

    @classmethod
    def setUpClass(cls):
        if not is_sm100_supported():
            # Measured on an H200: two launches of one token-major pool, or of
            # the static pool, already differ in logprobs.
            raise unittest.SkipTest(
                "gpt-oss-20b does not repeat its logprobs from launch to launch "
                "before Blackwell under deterministic inference"
            )
        super().setUpClass()


class TestGdnHybridLayerMajorParity(LayerMajorParityBase):
    """MHA full attention beside gated-delta-net state."""

    model = "yujiepan/qwen3.5-tiny-random"
    extra_args = [
        "--trust-remote-code",
        "--linear-attn-backend",
        "triton",
        "--mamba-backend",
        "triton",
        "--max-mamba-cache-size",
        "32",
        "--mem-fraction-static",
        "0.6",
    ]


class TestKdaMlaHybridLayerMajorParity(LayerMajorParityBase):
    """MLA latent rows beside KDA state."""

    model = "yujiepan/kimi-linear-tiny-random"
    extra_args = [
        "--trust-remote-code",
        "--linear-attn-backend",
        "triton",
        "--mamba-backend",
        "triton",
        "--max-mamba-cache-size",
        "32",
        "--max-total-tokens",
        "16384",
    ]


class TestGdnHybridDefaultPathLayerMajorParity(TestGdnHybridLayerMajorParity):
    """The GDN + MHA hybrid on the default, non-deterministic path: Triton's
    two-stage extend kernel and decode's split configuration. The first round
    sends each prompt alone, so its logprobs still repeat bit for bit; the
    long prompt prefills in 256-token chunks. In the second round those
    chunks share their batches with the other prompts' decodes
    (--enable-mixed-chunk, which deterministic inference turns off), as each
    server's forward pass metrics must show; the batches repeat because the
    prompts reach the scheduler in one message."""

    deterministic = False
    extra_args = TestGdnHybridLayerMajorParity.extra_args + [
        "--enable-mixed-chunk",
        "--chunked-prefill-size",
        "256",
    ]


class TestKdaMlaHybridFp8LayerMajorParity(TestKdaMlaHybridLayerMajorParity):
    """The KDA + MLA hybrid with FP8 latent rows (`--kv-cache-dtype
    fp8_e4m3`)."""

    extra_args = TestKdaMlaHybridLayerMajorParity.extra_args + [
        "--kv-cache-dtype",
        "fp8_e4m3",
    ]
    boot_pattern = r"\bfull \((token|layer)_major\).*float8_e4m3fn"


if __name__ == "__main__":
    unittest.main()
