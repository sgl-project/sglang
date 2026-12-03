"""NPU tests for --prefill-only-disable-kv-cache on the Ascend backend (#1413).

Three test classes:

1. TestPrefillOnlyFlagOnVsOffNpu (real NPU, server-based):
   flag-on vs flag-off embedding runs, comparing accuracy (embedding vectors),
   startup log evidence (no-op pool placeholder line), free device memory
   (scheduler "avail mem" after pool allocation), and throughput
   (constant-pace window). Servers are spawned with
   `python -m sglang.launch_server` so the test runs from a source tree
   without an installed `sglang` console entrypoint.

2. TestPrefillOnlyPreconditionsReject (CPU-only, fast):
   unsupported configurations are rejected at startup by
   validate_prefill_only_disable_kv_cache_args: non-embedding use,
   chunked prefill != -1, radix cache enabled, --kv-cache-dtype quantized
   values, --attn-cp-size > 1.

3. TestPrefillOnlyDcpRejectedOnNpu (real NPU, fast negative):
   --attn-dcp-size > 1 with the flag must fail at startup with the Ascend
   backend's explicit error (the backend-level guard for attention DCP).

Backend-level MLA and modelslim-quantized-KV guards are code-checked startup
errors in AscendAttnBackend.__init__; exercising them requires the respective
MLA / modelslim-quantized model weights and is not covered here.
"""

import json
import os
import re
import tempfile
import threading
import time
import unittest
import urllib.request
from typing import Optional

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=1800, suite="full-test-1-npu-a3", nightly=True)

MODEL = os.environ.get(
    "SGLANG_PREFILL_ONLY_TEST_MODEL", "Qwen/Qwen3-Embedding-0.6B"
)
BASE_URL = "http://127.0.0.1:31117"
PORT = 31117

# Shared base flags; the flag-on run additionally enables the feature flag
# (which requires --disable-radix-cache, enforced by validation).
BASE_ARGS = [
    "--is-embedding",
    "--chunked-prefill-size=-1",
    "--max-prefill-tokens=32768",
    "--attention-backend",
    "ascend",
]
ON_ARGS = ["--prefill-only-disable-kv-cache", "--disable-radix-cache"]

PROMPTS = [
    "Ascend NPU inference serves embedding models for retrieval workloads.",
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "Semantic search indexes documents as dense vectors for fast lookup.",
]

# Anchors used on scheduler startup logs. "avail mem" is the same log field
# the upstream reference (#23675) quotes for free device memory.
RE_AVAIL_MEM = re.compile(r"avail mem=([0-9.]+)")
RE_NOOP_LOG = re.compile(
    r"KV Cache skipped \(no-op pool\)\. .*physical K/V size: ~([0-9.]+) KB"
)


def _spawn_server(args: list, extra_env: Optional[dict] = None):
    """Launch the server from the source tree; return (proc, log sinks)."""
    import subprocess
    import sys

    out_f = tempfile.TemporaryFile()
    err_f = tempfile.TemporaryFile()
    cmd = (
        [sys.executable, "-m", "sglang.launch_server"]
        + ["--model-path", MODEL]
        + ["--host", "127.0.0.1", "--port", str(PORT)]
        + args
    )
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    proc = subprocess.Popen(cmd, stdout=out_f, stderr=err_f, env=env)
    return proc, (out_f, err_f)


def _wait_healthy(proc, timeout_s: int = 420) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{PORT}/health", timeout=3
            ) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(3)
    return False


def _close_sinks(sinks) -> None:
    for f in sinks:
        try:
            f.close()
        except Exception:
            pass


def _read_server_log(sinks) -> str:
    """Read both log sink handles returned by _spawn_server()."""
    parts = []
    for f in sinks:
        try:
            f.seek(0)
            parts.append(f.read().decode(errors="replace"))
        except Exception:
            pass
    return "\n".join(parts)


def _launch(flag_on: bool, extra: Optional[list] = None):
    args = list(BASE_ARGS) + (ON_ARGS if flag_on else []) + (extra or [])
    return _spawn_server(args)


def _post_embedding(text: str):
    body = json.dumps(
        {"text": text, "sampling_params": {"max_new_tokens": 1}}
    ).encode()
    req = urllib.request.Request(
        BASE_URL + "/generate",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.loads(r.read())
    emb = data.get("embedding")
    if emb is None:
        emb = (data.get("meta_info") or {}).get("embedding")
    if emb is None:
        # Some versions return the embedding under data[0].embedding
        d = data.get("data") or []
        if d and isinstance(d[0], dict):
            emb = d[0].get("embedding")
    assert emb, f"no embedding in response keys: {list(data)}"
    return emb


def _collect_embeddings():
    return [_post_embedding(p) for p in PROMPTS]


def _throughput_window(rps: int = 45, window_s: int = 30) -> float:
    """CONSTANT-pace window; returns completed requests / window_s."""
    ok = [0]
    sent_lock = threading.Lock()

    def one():
        try:
            _post_embedding(PROMPTS[0])
            with sent_lock:
                ok[0] += 1
        except Exception:
            pass

    start = time.monotonic()
    threads = []
    sent = 0
    while time.monotonic() - start < window_s:
        target = start + sent / rps
        now = time.monotonic()
        if now < target:
            time.sleep(target - now)
        t = threading.Thread(target=one)
        t.start()
        threads.append(t)
        sent += 1
    for t in threads:
        t.join(timeout=180)
    return ok[0] / window_s


def _cosine(a, b):
    import math

    num = sum(x * y for x, y in zip(a, b))
    da = math.sqrt(sum(x * x for x in a))
    db = math.sqrt(sum(x * x for x in b))
    return num / (da * db) if da and db else 0.0


class TestPrefillOnlyFlagOnVsOffNpu(CustomTestCase):
    """Flag-on vs flag-off embedding runs: accuracy, log evidence, memory,
    throughput. Upstream reference metric port: sgl-project/sglang#23675."""

    def test_flag_on_vs_off(self):
        # ---- flag ON ----
        proc, sinks = _launch(flag_on=True)
        try:
            self.assertTrue(
                _wait_healthy(proc), "flag-on server must become healthy"
            )
            emb_on = _collect_embeddings()
            log_on = _read_server_log(sinks)
            m_on = RE_NOOP_LOG.search(log_on)
            self.assertIsNotNone(
                m_on,
                "flag-on startup log must report the no-op pool placeholder "
                "size ('KV Cache skipped (no-op pool) ... physical K/V size')",
            )
            placeholder_kb = float(m_on.group(1))
            avail_on = RE_AVAIL_MEM.findall(log_on)
            tput_on = _throughput_window()
        finally:
            kill_process_tree(proc.pid)
            _close_sinks(sinks)

        # ---- flag OFF (real KV pool) ----
        proc, sinks = _launch(flag_on=False)
        try:
            self.assertTrue(
                _wait_healthy(proc), "flag-off server must become healthy"
            )
            emb_off = _collect_embeddings()
            log_off = _read_server_log(sinks)
            avail_off = RE_AVAIL_MEM.findall(log_off)
            tput_off = _throughput_window()
        finally:
            kill_process_tree(proc.pid)
            _close_sinks(sinks)

        # 1) accuracy: flag-on embeddings match flag-off (same impl stack,
        # two different attention paths: raw-K/V TND vs paged pool).
        cos_values = []
        diff_values = []
        for i, (a, b) in enumerate(zip(emb_on, emb_off)):
            self.assertEqual(len(a), len(b), f"dim mismatch prompt {i}")
            cos = _cosine(a, b)
            max_diff = max(abs(x - y) for x, y in zip(a, b))
            self.assertGreater(cos, 0.999, f"cosine prompt {i}: {cos}")
            self.assertLess(max_diff, 1e-4, f"max diff prompt {i}: {max_diff}")
            cos_values.append(round(cos, 6))
            diff_values.append(max_diff)

        # 2) memory: free device memory after pool allocation must increase
        #    with the flag (no KV pool). Asserted, not skipped: a missing
        #    "avail mem=" line in the log must fail the test, not silently
        #    bypass the comparison.
        self.assertTrue(
            avail_on and avail_off,
            "startup logs must contain 'avail mem=' lines for both configs",
        )
        self.assertGreater(
            float(avail_on[-1]),
            float(avail_off[-1]),
            "flag-on free device memory must exceed flag-off",
        )

        # 3) throughput: flag-on must not be lower than flag-off.
        self.assertGreaterEqual(
            tput_on,
            tput_off * 0.95,
            f"throughput on={tput_on:.2f} off={tput_off:.2f} items/s",
        )

        print(
            f"[prefill-only-npu] placeholder={placeholder_kb:.1f}KB "
            f"avail_on={avail_on[-1] if avail_on else '?'}GB "
            f"avail_off={avail_off[-1] if avail_off else '?'}GB "
            f"tput on={tput_on:.2f} off={tput_off:.2f} items/s "
            f"cosine={cos_values} max_abs_diff={diff_values}"
        )


class TestPrefillOnlyPreconditionsReject(CustomTestCase):
    """Startup rejection of unsupported configurations (CPU-only, fast)."""

    def _expect_reject(self, is_embedding=True, **kwargs):
        """Construct ServerArgs, then run the flag validator explicitly:
        validation runs in the launch pipeline, not in the constructor."""
        from sglang.srt.arg_groups.kv_cache_hook import (
            validate_prefill_only_disable_kv_cache_args,
        )
        from sglang.srt.server_args import ServerArgs

        args = ServerArgs(
            model_path=MODEL, is_embedding=is_embedding, **kwargs
        )
        with self.assertRaises(Exception) as ctx:
            validate_prefill_only_disable_kv_cache_args(args)
        return str(ctx.exception)

    def test_requires_embedding(self):
        msg = self._expect_reject(
            is_embedding=False,
            prefill_only_disable_kv_cache=True,
            chunked_prefill_size=-1,
            disable_radix_cache=True,
        )
        self.assertIn("embedding", msg)

    def test_requires_chunked_prefill_minus_one(self):
        msg = self._expect_reject(
            prefill_only_disable_kv_cache=True,
            chunked_prefill_size=2048,
            disable_radix_cache=True,
        )
        self.assertIn("chunked-prefill-size", msg)

    def test_requires_disable_radix_cache(self):
        msg = self._expect_reject(
            prefill_only_disable_kv_cache=True,
            chunked_prefill_size=-1,
            disable_radix_cache=False,
        )
        self.assertIn("radix", msg)

    def test_rejects_attn_cp(self):
        msg = self._expect_reject(
            prefill_only_disable_kv_cache=True,
            chunked_prefill_size=-1,
            disable_radix_cache=True,
            attn_cp_size=2,
        )
        self.assertIn("attn-cp-size", msg)

    def test_rejects_quantized_kv_dtype(self):
        msg = self._expect_reject(
            prefill_only_disable_kv_cache=True,
            chunked_prefill_size=-1,
            disable_radix_cache=True,
            kv_cache_dtype="mxfp8",
        )
        self.assertIn("mxfp8", msg)


class TestPrefillOnlyDcpRejectedOnNpu(CustomTestCase):
    """--attn-dcp-size > 1 with the flag must fail loudly at startup
    (Ascend backend guard; the upstream validator does not cover DCP)."""

    def test_dcp_rejected_at_startup(self):
        proc, sinks = _spawn_server(
            list(BASE_ARGS) + ON_ARGS + ["--attn-dcp-size", "2"]
        )
        try:
            # The server must exit on its own with the guard's ValueError.
            deadline = time.time() + 300
            while time.time() < deadline:
                if proc.poll() is not None:
                    break
                time.sleep(2)
            self.assertNotEqual(
                proc.poll(),
                None,
                "server must fail fast on attn-dcp-size > 1",
            )
            log = _read_server_log(sinks)
            self.assertIn(
                "attn-dcp-size",
                log,
                "startup failure must mention the attention DCP "
                "incompatibility",
            )
        finally:
            kill_process_tree(proc.pid)
            _close_sinks(sinks)


if __name__ == "__main__":
    unittest.main()
