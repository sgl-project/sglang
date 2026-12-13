"""HiCache restores of layer-major unified pages.

A page laid out layer by layer goes to the host whole, as a page envelope. A
model with sliding-window and full attention takes the paired path: both
sub-pools hold native MHA page envelopes, so their host pools share one
backing, and the test checks the server chose exactly the full and window
bands for it. The unified pool serves no model with full attention alone,
and the gate refuses HiCache on such pages beside recurrent state, with
latent rows and with a storage backend that does not pair the envelopes.

The case restores separately from L2 and from L3: a prefix is evicted from
the device and reloaded from the host, then a new process, with nothing on
the device or the host, reloads it from the file storage backend. Both
restores must bring back whole pages past the first, and the output must
match a server without HiCache on the same pages. The new process starts
with host memory alone and attaches its storage at runtime, which follows
the startup rule: mori is refused for these pages before any storage worker
starts, and file attaches.
"""

import os
import shutil
import tempfile
import time
import unittest

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=240, stage="extra-a", runner_config="2-gpu-large")

_PAGE = 64
_COMMON_ARGS = [
    "--trust-remote-code",
    "--enable-unified-memory",
    "--unified-memory-page-layout",
    "layer-major",
    "--attention-backend",
    "triton",
    "--page-size",
    str(_PAGE),
    "--enable-cache-report",
    "--max-running-requests",
    "1",
    "--context-length",
    "4096",
    # Distinct filler prefixes must evict the target from device memory.
    "--max-total-tokens",
    "8192",
]
_HOST_ONLY_ARGS = ["--enable-hierarchical-cache", "--hicache-ratio", "4"]
_HICACHE_ARGS = _HOST_ONLY_ARGS + [
    "--hicache-storage-backend",
    "file",
    "--hicache-storage-prefetch-policy",
    "wait_complete",
]
# Runtime storage attach is an admin endpoint.
_ADMIN = {"Authorization": "Bearer layer-major-admin"}
# Token ids every model's vocabulary holds: a 16-page target, a continuation
# that extends it, and distinct fillers.
_TARGET = [1] + [100 + (i * 37) % 900 for i in range(16 * _PAGE - 1)]
_CONTINUATION = _TARGET + [200 + i % 50 for i in range(37)]


def _filler(i):
    return [1] + [50 + (i * 131 + j * 17) % 1900 for j in range(1500)]


def _generate(base_url, input_ids, max_new_tokens=32):
    payload = {
        "input_ids": input_ids,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": max_new_tokens},
        "return_logprob": True,
        # Prompt logprobs from position zero would cap the reusable prefix.
        "logprob_start_len": -1,
    }
    resp = requests.post(f"{base_url}/generate", json=payload, timeout=600)
    assert resp.status_code == 200, resp.text
    meta = resp.json()["meta_info"]
    tokens = [t[1] for t in meta["output_token_logprobs"]]
    return tokens, [t[0] for t in meta["output_token_logprobs"]], meta


class TestLayerMajorHiCacheSWA(CustomTestCase):
    """Full and sliding-window MHA pages, whose host pools pair."""

    model = "yujiepan/gemma-4e-tiny-random"
    extra_args = ["--mem-fraction-static", "0.7"]

    @classmethod
    def setUpClass(cls):
        cls.hicache_url = "http://127.0.0.1:8167"
        cls.reference_url = "http://127.0.0.1:8168"
        cls.storage = tempfile.mkdtemp(prefix="lm_hicache_l3_")
        cls.addClassCleanup(shutil.rmtree, cls.storage, ignore_errors=True)
        cls.process_reference = popen_launch_server(
            cls.model,
            cls.reference_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=_COMMON_ARGS + cls.extra_args + ["--base-gpu-id", "1"],
        )
        cls.addClassCleanup(kill_process_tree, cls.process_reference.pid)

    def _launch_hicache(self, hicache_args=_HICACHE_ARGS):
        """A HiCache server over the class's storage directory, and its log."""
        log = tempfile.NamedTemporaryFile(mode="w+", suffix=".log", delete=False)
        self.addCleanup(os.unlink, log.name)
        process = popen_launch_server(
            self.model,
            self.hicache_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=_COMMON_ARGS + self.extra_args + hicache_args,
            env={"SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR": self.storage},
            return_stdout_stderr=(log, log),
        )
        return process, log

    def _attach(self, backend):
        """Attach storage ``backend`` at runtime: the status and the reply."""
        resp = requests.put(
            f"{self.hicache_url}/hicache/storage-backend",
            json={
                "hicache_storage_backend": backend,
                "hicache_storage_prefetch_policy": "wait_complete",
            },
            headers=_ADMIN,
            timeout=120,
        )
        return resp.status_code, resp.text

    def _attached_backend(self):
        resp = requests.get(
            f"{self.hicache_url}/hicache/storage-backend", headers=_ADMIN, timeout=30
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json().get("hicache_storage_backend")

    def _assert_restored(self, meta, tier):
        """Whole pages past the first came back from ``tier``."""
        restored = (meta.get("cached_tokens_details") or {}).get(tier) or 0
        self.assertGreaterEqual(restored, 2 * _PAGE, f"{tier} restore: {meta}")
        self.assertEqual(restored % _PAGE, 0, f"{tier} restore: {meta}")

    def _assert_matches(self, got, reference, label):
        tokens, lp, _ = got
        ref_tokens, ref_lp, _ = reference
        self.assertEqual(tokens, ref_tokens, label)
        self.assertEqual(len(lp), len(ref_lp), label)
        delta = max(abs(a - b) for a, b in zip(lp, ref_lp))
        self.assertAlmostEqual(delta, 0.0, places=5, msg=f"{label}: {delta}")

    def test_l2_and_cold_l3_restores_match_the_reference(self):
        process, log = self._launch_hicache()
        try:
            cold = _generate(self.hicache_url, _TARGET)
            self._assert_matches(cold, _generate(self.reference_url, _TARGET), "cold")
            for i in range(8):
                _generate(self.hicache_url, _filler(i), max_new_tokens=8)
            # A longer prompt, so both servers compute new rows past the prefix.
            warm = _generate(self.hicache_url, _CONTINUATION)
            reference = _generate(self.reference_url, _CONTINUATION)
            self._assert_restored(warm[2], "host")
            self._assert_matches(warm, reference, "after an L2 restore")
            # Write-through stores the pages in L3 behind the request.
            time.sleep(20)
        finally:
            kill_process_tree(process.pid, wait_timeout=60)
        log.seek(0)
        boot = log.read()
        self.assertRegex(
            boot,
            r"Unified HiCache: sub-pools full and window_\d+ share one host "
            "backing of page envelopes",
        )
        # Both paired ends are laid out layer by layer.
        self.assertRegex(boot, r"\bfull \(layer_major\)")
        self.assertRegex(boot, r"\bwindow_\d+ \(layer_major\)")

        process, _ = self._launch_hicache(
            _HOST_ONLY_ARGS + ["--admin-api-key", "layer-major-admin"]
        )
        try:
            status, reply = self._attach("mori")
            self.assertEqual(status, 400, reply)
            self.assertIn(
                "'mori' cannot keep these pages: only file is qualified for "
                "layer-major pages",
                reply,
            )
            self.assertIsNone(self._attached_backend())
            status, reply = self._attach("file")
            self.assertEqual(status, 200, reply)
            self.assertEqual(self._attached_backend(), "file")
            l3 = _generate(self.hicache_url, _CONTINUATION)
            self._assert_restored(l3[2], "storage")
            self._assert_matches(l3, reference, "after a cold L3 restore")
        finally:
            kill_process_tree(process.pid, wait_timeout=60)


if __name__ == "__main__":
    unittest.main()
