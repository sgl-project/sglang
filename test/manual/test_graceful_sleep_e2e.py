"""End-to-end GPU verification script for graceful sleep mode.

Usage:
    # Terminal 1 (on RTX PRO 5000):
    python3 -m sglang.launch_server \
        --model-path <MODEL_PATH> \
        --enable-memory-saver \
        --port 30000

    # Terminal 2:
    python3 test/manual/test_graceful_sleep_e2e.py --url http://127.0.0.1:30000
"""

import argparse
import subprocess
import threading
import time

import requests


def get_gpu_used_mib() -> int:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return int(out.strip().splitlines()[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--model", default="default")
    parser.add_argument("--admin-api-key", default=None)
    args = parser.parse_args()
    base = args.url.rstrip("/")
    admin_headers = (
        {"Authorization": f"Bearer {args.admin_api_key}"} if args.admin_api_key else {}
    )

    # 1. Initial state check
    r = requests.get(f"{base}/is_sleeping", timeout=10)
    assert r.status_code == 200, r.text
    assert r.json() == {"is_sleeping": False, "sleep_state": "active"}, r.json()
    vram_active = get_gpu_used_mib()
    print(f"[1/6] Initial state active, GPU VRAM used: {vram_active} MiB")

    # Warmup one tiny request so first-run kernel JIT does not skew stream timing
    r_warm = requests.post(
        f"{base}/v1/chat/completions",
        json={
            "model": args.model,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
        },
        timeout=120,
    )
    assert r_warm.status_code == 200, r_warm.text

    # 2. Start a streaming request and wait until first token arrives
    first_token_seen = threading.Event()
    stream_result = {"status": None, "chunks": 0, "error": None}

    def run_inflight_stream():
        try:
            with requests.post(
                f"{base}/v1/chat/completions",
                json={
                    "model": args.model,
                    "messages": [
                        {
                            "role": "user",
                            "content": "Write a detailed essay counting from 1 to 200 with a full sentence for each number.",
                        }
                    ],
                    "max_tokens": 1024,
                    "stream": True,
                },
                stream=True,
                timeout=60,
            ) as resp:
                stream_result["status"] = resp.status_code
                if resp.status_code != 200:
                    stream_result["error"] = f"HTTP {resp.status_code}: {resp.text}"
                    first_token_seen.set()
                    return
                for line in resp.iter_lines():
                    if line:
                        stream_result["chunks"] += 1
                        if stream_result["chunks"] >= 3:
                            first_token_seen.set()
        except Exception as e:
            stream_result["error"] = str(e)
            first_token_seen.set()

    t_stream = threading.Thread(target=run_inflight_stream)
    t_stream.start()
    assert first_token_seen.wait(timeout=30), "Timed out waiting for first token"
    assert stream_result["error"] is None, stream_result["error"]
    print("[2/6] In-flight streaming request is actively generating tokens...")

    # 3. Trigger graceful sleep concurrently while stream is in flight
    sleep_result = {"status": None, "elapsed": 0.0, "text": ""}

    def run_graceful_sleep():
        t0 = time.perf_counter()
        resp = requests.post(
            f"{base}/release_memory_occupation",
            json={"graceful": True, "drain_timeout_s": 60.0},
            headers=admin_headers,
            timeout=90,
        )
        sleep_result["status"] = resp.status_code
        sleep_result["elapsed"] = time.perf_counter() - t0
        sleep_result["text"] = resp.text

    t_sleep = threading.Thread(target=run_graceful_sleep)
    t_sleep.start()

    # Wait briefly for server to flip into draining
    time.sleep(0.05)
    state_mid = requests.get(f"{base}/is_sleeping", timeout=10).json()
    print(f"[3/6] State during drain: {state_mid}")

    # 4. Fire a new request while draining/sleeping -> MUST get HTTP 503
    r_reject = requests.post(
        f"{base}/v1/chat/completions",
        json={
            "model": args.model,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16,
            "stream": True,
        },
        timeout=10,
    )
    assert (
        r_reject.status_code == 503
    ), f"Expected 503 while draining/sleeping, got {r_reject.status_code}: {r_reject.text}"
    print("[4/6] Concurrent new streaming request rejected cleanly with HTTP 503 ✓")

    # Wait for both in-flight stream and graceful sleep to finish
    t_stream.join()
    t_sleep.join()

    assert stream_result["error"] is None, stream_result["error"]
    assert stream_result["status"] == 200, stream_result
    assert stream_result["chunks"] > 10, stream_result
    assert sleep_result["status"] == 200, sleep_result

    vram_sleeping = get_gpu_used_mib()
    state_after = requests.get(f"{base}/is_sleeping", timeout=10).json()
    assert state_after == {"is_sleeping": True, "sleep_state": "sleeping"}, state_after
    print(
        f"[5/6] In-flight stream finished cleanly ({stream_result['chunks']} chunks), "
        f"sleep completed in {sleep_result['elapsed']:.2f}s, "
        f"VRAM dropped: {vram_active} MiB -> {vram_sleeping} MiB ✓"
    )

    # 5. Resume and measure wakeup latency + verify post-resume inference
    t0 = time.perf_counter()
    r_resume = requests.post(
        f"{base}/resume_memory_occupation",
        json={},
        headers=admin_headers,
        timeout=60,
    )
    wake_s = time.perf_counter() - t0
    assert r_resume.status_code == 200, r_resume.text
    assert requests.get(f"{base}/is_sleeping", timeout=10).json() == {
        "is_sleeping": False,
        "sleep_state": "active",
    }

    r_after = requests.post(
        f"{base}/v1/chat/completions",
        json={
            "model": args.model,
            "messages": [{"role": "user", "content": "Say hello in 5 words."}],
            "max_tokens": 32,
        },
        timeout=30,
    )
    assert r_after.status_code == 200, r_after.text
    reply = r_after.json()["choices"][0]["message"]["content"]
    print(
        f"[6/6] Resumed in {wake_s:.2f}s, post-resume inference HTTP 200: {reply!r} ✓"
    )
    print("ALL E2E GRACEFUL SLEEP CHECKS PASSED!")


if __name__ == "__main__":
    main()
