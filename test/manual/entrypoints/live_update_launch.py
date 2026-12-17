"""End-to-end live update smoke test. Run on a CUDA host with a local Qwen3 checkpoint.

python test/manual/entrypoints/live_update_launch.py --model-path /path/to/Qwen3-0.6B --tp 2
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--daemon", action="store_true")
    parser.add_argument(
        "--kernel",
        action="store_true",
        help="Exercise the TRTLLM MHA Triton kernel on B200",
    )
    args = parser.parse_args()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    key = secrets.token_hex(16)
    package = Path(__file__).resolve().parents[3] / "python" / "sglang"

    def post(path, data, *, admin=True, timeout=360):
        headers = {"Content-Type": "application/json"}
        if admin:
            headers["Authorization"] = "Bearer " + key
        request = urllib.request.Request(url + path, json.dumps(data).encode(), headers)
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return json.load(resp)

    def update(phase, **payload):
        start = time.monotonic()
        try:
            reply = post("/live_update", dict(phase=phase, deadline_s=330, **payload))
        except urllib.error.HTTPError as e:
            print("HTTP", phase, e.code, e.read().decode()[:2000], flush=True)
            raise
        print(
            phase,
            reply["message"],
            reply.get("level"),
            str(reply.get("plan"))[:800],
            round(time.monotonic() - start, 3),
            flush=True,
        )
        assert reply["success"], reply
        return reply

    def tokens():
        data = post(
            "/generate",
            {
                "text": "The capital of France is",
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": 8,
                    "ignore_eos": True,
                },
            },
            admin=False,
        )
        print("tokens", data["output_ids"], flush=True)
        return data["output_ids"]

    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--host",
            "127.0.0.1",
            "--model-path",
            args.model_path,
            "--port",
            str(port),
            "--tp-size",
            str(args.tp),
            "--mem-fraction-static",
            "0.55",
            "--disable-flashinfer-autotune",
            "--cuda-graph-max-bs-decode",
            "4",
            "--enable-live-update",
            "--admin-api-key",
            key,
            *(
                ["--weight-cache-mode", "daemon", "--weight-cache-transport", "vmm_fd"]
                if args.daemon
                else []
            ),
        ],
        env={
            **os.environ,
            "PYTHONPATH": str(package.parent)
            + os.pathsep
            + os.environ.get("PYTHONPATH", ""),
        },
    )
    try:
        deadline = time.monotonic() + 450
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"launch_server exited with {server.returncode}")
            try:
                st = post("/live_update", {"phase": "status"}, timeout=5)
                if st["status"]["ready"]:
                    break
            except (urllib.error.URLError, TimeoutError):
                pass
            time.sleep(1)
        else:
            raise TimeoutError("Server did not report live-update readiness")
        base = st["tree_digest"]
        assert base and st["status"]["tree_digest"] == base
        try:
            post("/live_update", {"phase": "status"}, admin=False)
        except urllib.error.HTTPError as e:
            assert e.code in (401, 403)
        else:
            raise AssertionError("Missing admin credentials were accepted")

        baseline = tokens()
        sampler = "srt/layers/sampler.py"
        logits = "srt/layers/logits_processor.py"
        initial = (package / sampler).read_text()
        score = (package / logits).read_text()
        rt = initial.replace(
            "        logits = logits_output.next_token_logits\n",
            "        logits = logits_output.next_token_logits\n        logits[:, 16] = 10000.0\n",
            1,
        )
        start = score.index("    def _get_logits(")
        pos = score.rindex(
            "\n        return logits\n", start, score.index("\n    def ", start + 8)
        )
        fwd = score[:pos] + "\n        logits[:, 15] = 10000.0" + score[pos:]
        assert rt != initial and fwd != score
        assert (
            update("check", files={sampler: initial + "\n# spacing\n"})["level"]
            == "swap only"
        )
        for filename, contents, level, forced in [
            (sampler, rt, "Runtime", 16),
            (logits, fwd, "Model Forward", 15),
        ]:
            files = {filename: contents}
            check = update("check", files=files)
            assert check["level"] == level and not check["reload_weights"], check
            prep = update("prepare", base_digest=base, files=files)
            assert prep["tx_id"] and tokens() == baseline
            result = update("commit", base_digest=base, tx_id=prep["tx_id"])
            assert result["tree_digest"] != base
            assert tokens() == [forced] * 8
            reverted = update("rollback", base_digest=result["tree_digest"])
            assert reverted["tree_digest"] == base and tokens() == baseline
        if args.kernel:
            rel = "kernels/ops/attention/trtllm_mha_graph_metadata.py"
            kernel = (package / rel).read_text()
            tuned = kernel.replace(
                "    pid = tl.program_id(axis=0)\n",
                "    pid = tl.program_id(axis=0).to(tl.int32)\n",
                1,
            ).replace("    PAGE_BLOCK = 512\n", "    PAGE_BLOCK = 256\n", 1)
            assert tuned != kernel
            prep = update("prepare", base_digest=base, files={rel: tuned})
            assert prep["level"] == "Model Forward" and prep["plan"][
                "kernel_paths"
            ] == [rel]
            changed = update("commit", base_digest=base, tx_id=prep["tx_id"])
            assert rel in changed["status"]["loaded_kernels"]
            assert tokens() == baseline
            reverted = update("rollback", base_digest=changed["tree_digest"])
            assert reverted["tree_digest"] == base and tokens() == baseline
            assert (package / rel).read_text() == kernel
        fresh = {"srt/layers/_live_update_smoke.py": "def value():\n    return 1\n"}
        plan = update("check", files=fresh)
        assert plan["level"] == "warm restart" and not plan["reload_weights"]
        restart = update("restart", base_digest=base, files=fresh)
        assert restart["tree_digest"] != base
        assert tokens() == baseline
        assert update("check", files={sampler: rt})["level"] == "Runtime"
        if args.daemon:
            initial_state = update(
                "restart",
                base_digest=restart["tree_digest"],
                target_digest=base,
                force_reload_weights=True,
            )
            assert (
                initial_state["reload_weights"]
                and initial_state["plan"]["reload_weights"]
            )
            assert initial_state["tree_digest"] == base and tokens() == baseline
        assert (package / sampler).read_text() == initial and (
            package / logits
        ).read_text() == score
        assert not (package / next(iter(fresh))).exists()
        print(
            "PASS: launch, auth, check, prepare, commit, rollback, graph, restart, post-restart planning",
            flush=True,
        )
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    main()
