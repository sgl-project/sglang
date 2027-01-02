# SPDX-License-Identifier: Apache-2.0
"""Exercise the real HTTP frontend, spawned worker and action WebSockets on a compute node."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from importlib.util import find_spec
from pathlib import Path

requires_motubrain = unittest.skipUnless(
    find_spec("motubrain2"), "requires the optional Motubrain2 inference package"
)


def _json(url, payload=None, timeout=90):
    req = urllib.request.Request(
        url,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


@requires_motubrain
@unittest.skipUnless(
    os.getenv("MOTUBRAIN2_RUN_SERVE_E2E") == "1",
    "set MOTUBRAIN2_RUN_SERVE_E2E=1 on a compute node with SGLang Diffusion",
)
class TinyServingTest(unittest.TestCase):
    def test_profile_defaults_and_rtc_across_transports(self):
        import numpy as np
        from safetensors import safe_open
        from safetensors.torch import load

        from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (
            pack_msgpack,
            unpack_msgpack,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "motubrain2-serving"
            subprocess.run(
                [sys.executable, "-m", "motubrain2.tools.make_tiny_data", str(root)],
                check=True,
            )
            (root / "model").rename(root / "policy")
            profile = json.loads((root / "profile.json").read_text())
            profile["action"]["fields"][0]["width"] = 3
            (root / "profile.json").write_text(json.dumps(profile))
            (root / "policy" / "sampling.json").write_text(
                '{"solver":"euler","steps":2}'
            )
            (root / "model_index.json").write_text(
                '{"_class_name":"Motubrain2Pipeline"}'
            )
            config = {
                "wan": str(root / "wan"),
                "text_encoder": str(root / "text"),
                "rtc_enabled": True,
                "rtc_execute_prefix": 1,
                "rtc_delay": 2,
                "max_sessions": 2,
            }
            config_path = root / "serve.json"
            config_path.write_text(json.dumps(config))
            # Run the reference outside the server so its PyTorch attention
            # backend settings are independent of the SGLang worker.
            prediction = root / "reference.safetensors"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "motubrain2.inference",
                    "--model",
                    str(root / "policy"),
                    "--profile",
                    str(root / "profile.json"),
                    "--wan",
                    str(root / "wan"),
                    "--text-encoder",
                    str(root / "text"),
                    "--input",
                    str(root / "observation.json"),
                    "--output",
                    str(prediction),
                    "--bf16",
                    "--seed",
                    "13",
                ],
                check=True,
            )
            with safe_open(prediction, framework="pt", device="cpu") as tensors:
                expected_outputs = {
                    key: tensors.get_tensor(key) for key in tensors.keys()
                }
                reference = expected_outputs["decoded_action"].float().numpy()
            with contextlib.ExitStack() as sockets:
                ports = []
                for _ in range(3):
                    sock = sockets.enter_context(socket.socket())
                    sock.bind(("127.0.0.1", 0))
                    ports.append(sock.getsockname()[1])
                port, master_port, scheduler_port = ports
            env = dict(os.environ)
            env.pop("SGLANG_EXTERNAL_MODEL_PACKAGE", None)
            server = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "sglang.cli.main",
                    "serve",
                    str(root),
                    "--pipeline-class-name",
                    "Motubrain2Pipeline",
                    "--pipeline-config-path",
                    str(config_path),
                    "--warmup-mode",
                    "off",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--master-port",
                    str(master_port),
                    "--scheduler-port",
                    str(scheduler_port),
                    "--num-gpus",
                    "1",
                ],
                env=env,
                start_new_session=True,
            )
            try:
                base = f"http://127.0.0.1:{port}/v1/actions"
                # Cold imports of both spawned processes on a cluster-mounted
                # Python environment can take several minutes.
                deadline = time.monotonic() + 600
                while True:
                    if server.poll() is not None:
                        self.fail(
                            f"sglang serve exited with {server.returncode} during startup"
                        )
                    try:
                        metadata = _json(base + "/metadata", timeout=3)
                        break
                    except (urllib.error.URLError, TimeoutError):
                        if time.monotonic() >= deadline:
                            self.fail("timed out waiting for sglang serve")
                        time.sleep(1)
                self.assertEqual(metadata["model_impl"], "real")
                self.assertTrue(metadata["input"]["http_session_id_required"])
                self.assertFalse(metadata["capabilities"]["cuda_graph"])
                self.assertEqual(metadata["input"]["image_keys"], ["front"])
                self.assertEqual(metadata["output"]["action_horizon"], 4)
                self.assertEqual(metadata["output"]["action_dim"], 3)
                self.assertEqual(metadata["defaults"]["num_inference_steps"], 2)

                pixels = base64.b64encode(
                    (root / "observation.png").read_bytes()
                ).decode()
                observation = {
                    "prompt": "move the red block right",
                    "images": {"front": {"b64_json": pixels}},
                }

                def generate(
                    session, seed=None, *, native=False, reset=False, rtc=None
                ):
                    payload = {
                        "input": {
                            "observation": dict(
                                observation, session_id=session, reset=reset
                            )
                        },
                        "parameters": {} if seed is None else {"seed": seed},
                    }
                    if rtc is not None:
                        payload["input"]["observation"]["rtc"] = rtc
                    if native:
                        payload["parameters"]["return_native_outputs"] = True
                    result = _json(base + "/generations", payload)
                    if native:
                        response = result["extras"]["native_outputs"]
                        self.assertEqual(response["format"], "safetensors")
                        self.assertEqual(response["encoding"], "base64")
                        actual = load(base64.b64decode(response["data"], validate=True))
                        self.assertEqual(set(actual), set(expected_outputs))
                        for name, tensor in actual.items():
                            expected = expected_outputs[name]
                            self.assertEqual(tensor.dtype, expected.dtype)
                            np.testing.assert_allclose(
                                tensor.float(), expected.float(), atol=1e-6, rtol=0
                            )
                    else:
                        self.assertNotIn("native_outputs", result.get("extras", {}))
                    self.assertEqual(result["usage"]["denoise_steps"], 2)
                    action = result["data"][0]["action"]
                    self.assertEqual(action["shape"], [4, 3])
                    return np.asarray(action["values"])

                first = generate("left", 13, native=True)
                np.testing.assert_allclose(first, reference, atol=1e-6, rtol=0)
                other = generate("right", 29)
                self.assertFalse(np.allclose(first, other))
                np.testing.assert_allclose(
                    generate("left", 29)[:2], first[1:3], atol=1e-5
                )
                np.testing.assert_allclose(
                    generate("right", 13)[:2], other[1:3], atol=1e-5
                )
                implicit_first = generate("implicit")
                implicit_second = generate("implicit")
                np.testing.assert_array_equal(
                    generate("implicit", reset=True), implicit_first
                )
                anchored = {
                    "anchor": first[0].tolist(),
                    "future": first[1:].tolist(),
                    "delay": 2,
                }
                anchored_chunk = generate("right", 29, rtc=anchored)
                np.testing.assert_allclose(anchored_chunk[:2], first[1:3], atol=1e-5)
                zero_delay = {**anchored, "delay": 0}
                np.testing.assert_allclose(
                    generate("right", 13, rtc=zero_delay), first, atol=1e-5
                )
                invalid_requests = {
                    "missing RTC session": {"input": {"observation": observation}},
                    "wrong horizon": {"parameters": {"action_horizon": 32}},
                    "wrong width": {"parameters": {"action_dim": 14}},
                    "external action noise": {
                        "input": {
                            "observation": dict(
                                observation, session_id="left", noise=[[0.0]]
                            )
                        }
                    },
                    "unsupported CFG": {"parameters": {"guidance_scale": 3}},
                    "unsupported CUDA graph": {"runtime": {"cuda_graph": True}},
                    "masked camera": {
                        "input": {
                            "observation": dict(
                                observation,
                                session_id="left",
                                image_masks={"front": False},
                            )
                        }
                    },
                }
                for case, override in invalid_requests.items():
                    payload = {
                        "input": {"observation": dict(observation, session_id="left")},
                        **override,
                    }
                    with self.subTest(case=case):
                        with self.assertRaises(urllib.error.HTTPError) as error:
                            _json(base + "/generations", payload)
                        self.assertEqual(error.exception.code, 400)
                        error.exception.close()

                # The cache holds implicit (oldest) and right. A malformed new
                # episode must not evict implicit or advance its RNG.
                with self.assertRaises(urllib.error.HTTPError) as error:
                    _json(
                        base + "/generations",
                        {
                            "input": {
                                "observation": dict(
                                    observation,
                                    session_id="invalid",
                                    camera_extrinsic=[1.0],
                                )
                            }
                        },
                    )
                self.assertEqual(error.exception.code, 400)
                error.exception.close()
                np.testing.assert_array_equal(generate("implicit"), implicit_second)

                def release(session):
                    request = urllib.request.Request(
                        base + "/sessions/" + session, method="DELETE"
                    )
                    with urllib.request.urlopen(request, timeout=15) as response:
                        self.assertEqual(response.status, 204)

                # Releasing a named session must clear both its RNG and RTC prefix.
                release("implicit")
                release("implicit")
                np.testing.assert_array_equal(generate("implicit"), implicit_first)

                generate("left", 13)

                async def check_connections():
                    from websockets import connect

                    async def receive(ws):
                        reply = unpack_msgpack(await ws.recv())
                        self.assertNotIn("_motubrain2_connection_state", reply)
                        return reply

                    uri = f"ws://127.0.0.1:{port}/openpi/policy"
                    async with (
                        connect(uri) as left,
                        connect(f"ws://127.0.0.1:{port}/v1/actions/realtime") as right,
                    ):
                        for ws in (left, right):
                            self.assertEqual(
                                unpack_msgpack(await ws.recv())["model_impl"], "real"
                            )
                        await left.send(
                            pack_msgpack(dict(observation, seed=13, session_id="left"))
                        )
                        l1 = (await receive(left))["actions"]
                        await right.send(
                            pack_msgpack(dict(observation, seed=29, session_id="left"))
                        )
                        r1 = (await receive(right))["data"][0]["action"]["values"]
                        await asyncio.to_thread(release, "left")
                        await left.send(
                            pack_msgpack(dict(observation, seed=29, session_id="left"))
                        )
                        l2 = (await receive(left))["actions"]
                        np.testing.assert_allclose(l1, first, atol=1e-5)
                        np.testing.assert_allclose(r1, other, atol=1e-5)
                        np.testing.assert_allclose(l2[:2], l1[1:3], atol=1e-5)
                        await left.send(
                            pack_msgpack(dict(observation, seed=29, rtc=anchored))
                        )
                        explicit_ws = (await receive(left))["actions"]
                        np.testing.assert_array_equal(explicit_ws, anchored_chunk)
                        for reset, expected in (
                            (True, implicit_first),
                            (False, implicit_second),
                        ):
                            await left.send(
                                pack_msgpack(dict(observation, reset=reset))
                            )
                            actual = (await receive(left))["actions"]
                            np.testing.assert_allclose(
                                actual, expected, rtol=0, atol=1e-6
                            )

                    async with connect(uri) as reconnected:
                        await receive(reconnected)  # metadata
                        await reconnected.send(
                            pack_msgpack(dict(observation, session_id="left"))
                        )
                        fresh = (await receive(reconnected))["actions"]
                        np.testing.assert_allclose(
                            fresh, implicit_first, rtol=0, atol=1e-6
                        )

                asyncio.run(asyncio.wait_for(check_connections(), timeout=120))
            finally:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(server.pid, signal.SIGKILL)
                    server.wait()


if __name__ == "__main__":
    unittest.main()
