"""Exercise native Shutdown through the real Rust listener and launcher."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import grpc
import requests
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    find_available_port,
    is_rust_server_built,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=80, stage="extra-a", runner_config="1-gpu-small")


@unittest.skipUnless(is_rust_server_built(), "embedded Rust server extension not built")
@unittest.skipUnless(shutil.which("protoc"), "protoc not installed")
class TestNativeShutdown(CustomTestCase):
    def test_rpc_waits_for_open_generation_then_launcher_exits(self):
        proto_root = Path(__file__).resolve().parents[3] / "proto"
        with tempfile.TemporaryDirectory() as directory:
            descriptors = Path(directory) / "shutdown.pb"
            subprocess.run(
                [
                    "protoc",
                    "-I",
                    str(proto_root),
                    f"--descriptor_set_out={descriptors}",
                    str(proto_root / "sglang/api/v1/shutdown.proto"),
                ],
                check=True,
                timeout=30,
            )
            (definition,) = descriptor_pb2.FileDescriptorSet.FromString(
                descriptors.read_bytes()
            ).file
        pool = descriptor_pool.DescriptorPool()
        pool.Add(definition)
        request_type = message_factory.GetMessageClass(
            pool.FindMessageTypeByName("sglang.api.v1.ShutdownRequest")
        )
        response_type = message_factory.GetMessageClass(
            pool.FindMessageTypeByName("sglang.api.v1.ShutdownResponse")
        )
        port = find_available_port(30001)
        engine = popen_launch_server(
            DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--grpc-port",
                str(port),
                "--admin-api-key",
                "test-shutdown-admin",
                "--mem-fraction-static",
                "0.6",
            ],
            env={
                **os.environ,
                "SGLANG_RUST_SERVER": "1",
                "SGLANG_ENABLE_NATIVE_SHUTDOWN_RPC": "1",
            },
        )
        self.addCleanup(terminate_and_kill_process_tree, engine)
        with (
            requests.Session() as http,
            grpc.insecure_channel(f"127.0.0.1:{port}") as channel,
        ):
            http.trust_env = False
            info = http.get(f"{DEFAULT_URL_FOR_TEST}/server_info", timeout=10)
            info.raise_for_status()
            instance_id = info.json()["instance_id"]
            shutdown = channel.unary_unary(
                "/sglang.api.v1.SglangService/Shutdown",
                request_serializer=lambda msg: msg.SerializeToString(),
                response_deserializer=response_type.FromString,
            )
            with http.post(
                f"{DEFAULT_URL_FOR_TEST}/generate",
                json={
                    "text": "Continue this numbered list of scientific discoveries:",
                    "stream": True,
                    "sampling_params": {"max_new_tokens": 512, "ignore_eos": True},
                },
                stream=True,
                timeout=75,
            ) as generation:
                generation.raise_for_status()
                lines = generation.iter_lines()
                first = next(line for line in lines if line.startswith(b"data: "))
                self.assertNotEqual(first, b"data: [DONE]")
                first_frame = json.loads(first[6:])
                self.assertLess(first_frame["meta_info"]["completion_tokens"], 512)
                self.assertIsNone(engine.poll())
                reply = shutdown(
                    request_type(expected_instance_id=instance_id),
                    metadata=(("authorization", "Bearer test-shutdown-admin"),),
                    timeout=10,
                )
                self.assertTrue(reply.accepted)
                self.assertEqual(reply.instance_id, instance_id)
                frames = [first_frame]
                done = False
                for line in lines:
                    if line == b"data: [DONE]":
                        done = True
                        break
                    if line.startswith(b"data: "):
                        frames.append(json.loads(line[6:]))
                self.assertTrue(done)
                self.assertEqual(frames[-1]["meta_info"]["completion_tokens"], 512)
            self.assertEqual(engine.wait(timeout=60), 0)


if __name__ == "__main__":
    unittest.main()
