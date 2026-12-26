"""
Disaggregation integration tests for the Mooncake and NIXL transfer backends on Intel XPU.

Launches a prefill server, a decode server, and a load-balancer, then verifies
that basic text completion works end-to-end. Mooncake runs on the TENT engine
(MC_USE_TENT=1), which copies KV card to card through Level Zero IPC on one
node, so no RDMA NIC is needed. NIXL runs on UCX with the
Level Zero transport; device addresses there have bit 63 set, which exercises
the np.uint64 pointer arithmetic in disaggregation/nixl/conn.py.

The decode radix cache classes run with --disaggregation-decode-enable-radix-cache:
decode reports the prefix it holds and prefill sends only the pages after it,
optionally through the deferred destination publish path.

Requirements:
    The ``sgl-router`` binary, a mooncake-transfer-engine built with
    -DUSE_XPU=ON -DUSE_TENT=ON, and NIXL on a UCX built --with-ze (all installed
    by docker/xpu.Dockerfile).

Usage:
    python3 -m pytest test/registered/disaggregation/test_disaggregation_xpu.py -v
"""

import importlib
import time
import unittest

import requests
import torch

from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
)
from sglang.test.test_utils import DEFAULT_SMALL_MODEL_NAME_FOR_TEST_QWEN, is_in_ci

register_xpu_ci(est_time=400, suite="nightly-kernel-main-test-2-gpu-xpu", nightly=True)

_XPU_AVAILABLE = torch.xpu.is_available()
# PD disaggregation needs two devices: the fixture puts decode on
# decode_base_gpu_id=1 while prefill holds device 0.
_XPU_DEVICE_COUNT = torch.xpu.device_count() if _XPU_AVAILABLE else 0
_SKIP_REASON = (
    "Intel XPU not available (torch.xpu.is_available() returned False)"
    if not _XPU_AVAILABLE
    else f"PD disaggregation needs 2 XPUs, found {_XPU_DEVICE_COUNT}"
)
# Outside CI, skip when fewer than 2 XPUs are visible; in CI the class runs and
# setUpClass fails, so a runner with a missing card is not silently green.
_requires_two_xpus = unittest.skipUnless(
    _XPU_DEVICE_COUNT >= 2 or is_in_ci(), _SKIP_REASON
)

# XPU support lives in Mooncake's TENT engine; with MOONCAKE_PROTOCOL left at
# its default it copies KV card to card through Level Zero IPC.
_MOONCAKE_XPU_ENV = {"MC_USE_TENT": "1"}
# Deferred destination publish is on by default but needs the WAR barrier,
# which is on by default only on CUDA.
_DEFERRED_PUBLISH_ENV = {
    "SGLANG_ENABLE_WAR_BARRIER": "1",
    "SGLANG_ENABLE_DISAGG_DECODE_DEFERRED_PUBLISH": "1",
}

_METRIC = "sglang:kv_transfer_total_mb"
# ~900 tokens: seven 128-token intel_xpu pages, several prefill chunks.
_FILLER = "The sky was clear and the market was quiet that day. " * 80


def _prompt(code: str, question: str) -> str:
    return f"Remember this: the secret code is {code}.\n{_FILLER}\n{question}"


def _read_histogram(url: str) -> tuple[float, float]:
    """(sum, count) of the prefill KV transfer size histogram, over all labels."""
    text = requests.get(f"{url}/metrics", timeout=10).text
    total, count = 0.0, 0.0
    for line in text.splitlines():
        if line.startswith(f"{_METRIC}_sum"):
            total += float(line.rsplit(" ", 1)[1])
        elif line.startswith(f"{_METRIC}_count"):
            count += float(line.rsplit(" ", 1)[1])
    return total, count


def _settled_histogram(url: str) -> tuple[float, float]:
    """The histogram once an earlier request's observation stops landing."""
    deadline = time.monotonic() + 10
    last = _read_histogram(url)
    while time.monotonic() < deadline:
        time.sleep(0.5)
        current = _read_histogram(url)
        if current == last:
            break
        last = current
    return last


class _XpuPDServerMixin:
    """Launches prefill, decode and the router on two XPUs; subclasses pick the
    backend and may add server args."""

    transfer_backend_name: str
    backend_module: str
    model_name = DEFAULT_SMALL_MODEL_NAME_FOR_TEST_QWEN
    min_xpu_device_count = 2
    # The XPU runners have no RDMA NIC; in CI the fixture would otherwise pass its
    # CUDA-runner default (mlx5_roce*), which Mooncake rejects at startup.
    use_rdma = False
    extra_xpu_prefill_args: tuple = ()
    extra_xpu_decode_args: tuple = ()

    @classmethod
    def setUpClass(cls):
        if _XPU_DEVICE_COUNT < cls.min_xpu_device_count:
            raise RuntimeError(
                _SKIP_REASON
                if not _XPU_AVAILABLE
                else f"PD disaggregation needs {cls.min_xpu_device_count} XPUs, "
                f"found {_XPU_DEVICE_COUNT}"
            )
        # Fail rather than skip, so a CI image missing a backend build from
        # docker/xpu.Dockerfile shows up red instead of silently green.
        importlib.import_module(cls.backend_module)
        super().setUpClass()
        cls.model = cls.model_name
        cls.transfer_backend = [
            "--disaggregation-transfer-backend",
            cls.transfer_backend_name,
        ]
        # intel_xpu is the documented XPU attention backend (page size 128). A small
        # prefill chunk splits the long-prompt test's KV into several transfers.
        xpu_args = ["--device", "xpu", "--attention-backend", "intel_xpu"]
        cls.extra_prefill_args = (
            xpu_args
            + ["--chunked-prefill-size", "256"]
            + list(cls.extra_xpu_prefill_args)
        )
        cls.extra_decode_args = xpu_args + list(cls.extra_xpu_decode_args)
        cls.launch_all()


class _DisaggregationXpuTestMixin(_XpuPDServerMixin):
    """Backend-agnostic completion checks; subclasses pick the backend."""

    def test_completion_returns_text(self):
        """A simple completion must succeed and return non-empty generated text."""
        response = requests.post(
            self.lb_url + "/generate",
            json={
                "text": "The capital of France is",
                "sampling_params": {"temperature": 0, "max_new_tokens": 16},
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertIn("text", data, f"Unexpected response shape: {data}")
        self.assertGreater(
            len(data["text"]),
            0,
            "Generated text should not be empty",
        )

    def test_completion_correct_output(self):
        """Disaggregated output must produce the expected token for a deterministic prompt."""
        response = requests.post(
            self.lb_url + "/generate",
            json={
                "text": "1 + 1 =",
                "sampling_params": {"temperature": 0, "max_new_tokens": 4},
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        generated = response.json()["text"]
        self.assertIn("2", generated, f"Expected '2' in output, got: {generated!r}")

    def test_long_prompt_multi_page_transfer(self):
        """A fact at the start of a long prompt must survive the KV transfer.

        The prompt spans several 128-token KV pages and prefill chunks, and the
        fact lands in the first page, so a dropped or misplaced page changes the
        greedy answer.
        """
        prompt = _prompt("7342", "Question: What is the secret code? Answer:")
        response = requests.post(
            self.lb_url + "/generate",
            json={
                "text": prompt,
                "sampling_params": {"temperature": 0, "max_new_tokens": 8},
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        generated = response.json()["text"]
        self.assertIn("7342", generated, f"Expected '7342', got: {generated!r}")


@_requires_two_xpus
class TestDisaggregationMooncakeBasic(
    _DisaggregationXpuTestMixin, PDDisaggregationServerBase
):
    """Smoke-test the Mooncake disaggregation backend with a small completion."""

    transfer_backend_name = "mooncake"
    backend_module = "mooncake.engine"
    extra_prefill_env = _MOONCAKE_XPU_ENV
    extra_decode_env = _MOONCAKE_XPU_ENV
    # TENT falls back to another route when it cannot map the peer's KV buffer
    # (for example without --cap-add SYS_PTRACE), and requests still succeed, so
    # check the prefill log for the card-to-card path.
    capture_per_side_logs = True

    def test_kv_copied_card_to_card(self):
        """Prefill must map decode's KV buffers through Level Zero IPC.

        Needs a Mooncake build with kvcache-ai/Mooncake#4379 (as in
        docker/xpu.Dockerfile); an older XPU build copies through the host and
        fails this test while the other Mooncake tests still pass.
        """
        response = requests.post(
            self.lb_url + "/generate",
            json={
                "text": "The capital of France is",
                "sampling_params": {"temperature": 0, "max_new_tokens": 4},
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        # The fixture's log reader threads run behind the response.
        deadline = time.monotonic() + 10
        while (
            "XpuTransport: mapped peer buffer"
            not in (log := self._prefill_stderr_buf.getvalue())
            and time.monotonic() < deadline
        ):
            time.sleep(0.5)
        self.assertIn("XpuTransport: mapped peer buffer", log)
        self.assertNotIn("using another route", log)


@_requires_two_xpus
class TestDisaggregationNixlBasic(
    _DisaggregationXpuTestMixin, PDDisaggregationServerBase
):
    """Smoke-test the NIXL disaggregation backend with a small completion."""

    transfer_backend_name = "nixl"
    backend_module = "nixl._api"


class _DecodeRadixCacheXpuTestMixin(_XpuPDServerMixin):
    """Incremental KV transfer: a decode prefix hit must shrink the transfer and
    keep the answer."""

    extra_xpu_prefill_args = ("--enable-metrics",)
    extra_xpu_decode_args = ("--disaggregation-decode-enable-radix-cache",)
    capture_per_side_logs = True
    # Whether decode must take the deferred destination publish path.
    expect_deferred_publish = False
    # Cold vs warm transfer ratio the warm request must stay under. With seven
    # pages cached a hit sends ~1 page; 0.5 leaves room for page rounding.
    max_warm_ratio = 0.5

    def _generate(self, text: str, max_new_tokens: int = 8) -> str:
        response = requests.post(
            self.lb_url + "/generate",
            json={
                "text": text,
                "sampling_params": {"temperature": 0, "max_new_tokens": max_new_tokens},
            },
            timeout=120,
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["text"]

    def _transfer_mb(self, text: str) -> tuple[str, float]:
        """Run one request; return its output and the KV MB prefill sent for it."""
        before_sum, before_count = _settled_histogram(self.prefill_url)
        output = self._generate(text)
        # Prefill observes the histogram after the transfer settles, which can
        # trail the response.
        deadline = time.monotonic() + 10
        while True:
            after_sum, after_count = _read_histogram(self.prefill_url)
            if after_count > before_count or time.monotonic() > deadline:
                break
            time.sleep(0.2)
        self.assertEqual(
            after_count - before_count, 1, "expected one KV transfer observation"
        )
        return output, after_sum - before_sum

    def test_deferred_publish_gate(self):
        """The plain and DeferredPublish classes send the same bytes, so only the
        decode's startup decision tells their publish paths apart."""
        log = self._decode_stdout_buf.getvalue() + self._decode_stderr_buf.getvalue()
        expected = "enabled" if self.expect_deferred_publish else "disabled"
        self.assertIn(f"Decode deferred destination publish: {expected}", log)

    def test_incremental_transfer_skips_cached_prefix(self):
        """Extending a cached prompt must send far less KV, and stay correct."""
        cold, cold_mb = self._transfer_mb(
            _prompt("7342", "Question: What is the secret code? Answer:")
        )
        self.assertIn("7342", cold)
        warm, warm_mb = self._transfer_mb(
            _prompt("7342", "Question: Repeat the secret code exactly. Answer:")
        )
        print(
            f"{self.transfer_backend_name}: cold={cold_mb:.3f}MB warm={warm_mb:.3f}MB"
        )
        self.assertGreater(cold_mb, 0)
        self.assertLess(
            warm_mb,
            cold_mb * self.max_warm_ratio,
            f"decode prefix hit did not shrink the transfer "
            f"(cold={cold_mb:.3f}MB, warm={warm_mb:.3f}MB)",
        )
        # The fact sits in the first cached page: a misplaced offset loses it.
        self.assertIn("7342", warm, f"wrong answer after partial transfer: {warm!r}")

    def test_full_prefix_hit_completes(self):
        """A repeat of a cached prompt (no KV pages to send) must still finish."""
        prompt = _prompt("5819", "Question: What is the secret code? Answer:")
        first = self._generate(prompt)
        self.assertIn("5819", first)
        for _ in range(3):
            self.assertIn("5819", self._generate(prompt))

    def test_distinct_prompts_are_not_mixed(self):
        """Prompts sharing the filler but not the fact must not reuse each other's KV."""
        for code in ("1111", "2468", "9035"):
            out = self._generate(
                _prompt(code, "Question: What is the secret code? Answer:")
            )
            self.assertIn(code, out, f"expected {code}, got {out!r}")


@_requires_two_xpus
class TestDecodeRadixCacheXpuMooncake(
    _DecodeRadixCacheXpuTestMixin, PDDisaggregationServerBase
):
    transfer_backend_name = "mooncake"
    backend_module = "mooncake.engine"
    extra_prefill_env = _MOONCAKE_XPU_ENV
    extra_decode_env = _MOONCAKE_XPU_ENV


@_requires_two_xpus
class TestDecodeRadixCacheXpuMooncakeDeferredPublish(
    _DecodeRadixCacheXpuTestMixin, PDDisaggregationServerBase
):
    """Mooncake with the deferred publish path, enabled on XPU by the WAR barrier."""

    transfer_backend_name = "mooncake"
    backend_module = "mooncake.engine"
    expect_deferred_publish = True
    extra_prefill_env = _MOONCAKE_XPU_ENV
    extra_decode_env = {**_MOONCAKE_XPU_ENV, **_DEFERRED_PUBLISH_ENV}


@_requires_two_xpus
class TestDecodeRadixCacheXpuNixl(
    _DecodeRadixCacheXpuTestMixin, PDDisaggregationServerBase
):
    transfer_backend_name = "nixl"
    backend_module = "nixl._api"


@_requires_two_xpus
class TestDecodeRadixCacheXpuNixlDeferredPublish(
    _DecodeRadixCacheXpuTestMixin, PDDisaggregationServerBase
):
    """The overlap-scheduler deferred publish path, enabled on XPU by the WAR barrier."""

    transfer_backend_name = "nixl"
    backend_module = "nixl._api"
    expect_deferred_publish = True
    extra_decode_env = _DEFERRED_PUBLISH_ENV


if __name__ == "__main__":
    unittest.main()
