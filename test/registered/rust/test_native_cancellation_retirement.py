"""A native Abort round trip through the real Rust and Python scheduler codecs."""

import os
import shutil
import subprocess
import tempfile
import unittest
import uuid
from pathlib import Path

import grpc
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    find_available_port,
    is_in_ci,
    is_rust_server_built,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=80, stage="extra-a", runner_config="1-gpu-small")


def _native_messages():
    root = Path(__file__).resolve().parents[3] / "proto"
    with tempfile.TemporaryDirectory() as directory:
        descriptors = Path(directory) / "api-v1.pb"
        subprocess.run(
            [
                "protoc",
                "-I",
                str(root),
                "--include_imports",
                f"--descriptor_set_out={descriptors}",
                str(root / "sglang/api/v1/service.proto"),
            ],
            check=True,
            timeout=30,
        )
        pool = descriptor_pool.DescriptorPool()
        for file in descriptor_pb2.FileDescriptorSet.FromString(
            descriptors.read_bytes()
        ).file:
            pool.Add(file)
    return {
        name: message_factory.GetMessageClass(
            pool.FindMessageTypeByName(f"sglang.api.v1.{name}")
        )
        for name in (
            "GenerateRequest",
            "GenerateStreamItem",
            "AbortRequest",
            "AbortResponse",
        )
    }


@unittest.skipUnless(is_rust_server_built(), "embedded Rust server extension not built")
@unittest.skipUnless(is_in_ci() or shutil.which("protoc"), "protoc not installed")
class TestNativeCancellationRetirement(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.messages = _native_messages()
        cls.grpc_port = find_available_port(30001)
        cls.process = popen_launch_server(
            DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--grpc-port",
                str(cls.grpc_port),
                "--mem-fraction-static",
                "0.6",
            ],
            env={
                **os.environ,
                "SGLANG_RUST_SERVER": "1",
                "SGLANG_ENABLE_CANCEL_RETIREMENT_RECEIPTS": "1",
            },
        )
        cls.addClassCleanup(terminate_and_kill_process_tree, cls.process)

    def test_wait_for_retirement_crosses_the_scheduler_ipc(self):
        messages = self.messages
        with grpc.insecure_channel(f"127.0.0.1:{self.grpc_port}") as channel:
            service = "/sglang.api.v1.SglangService"
            generate = channel.unary_stream(
                f"{service}/Generate",
                request_serializer=lambda m: m.SerializeToString(),
                response_deserializer=messages["GenerateStreamItem"].FromString,
            )
            abort = channel.unary_unary(
                f"{service}/Abort",
                request_serializer=lambda m: m.SerializeToString(),
                response_deserializer=messages["AbortResponse"].FromString,
            )
            request = messages["GenerateRequest"](stream=True)
            attempt = uuid.uuid4().hex
            request.rid.one = f"retirement-roundtrip-{attempt}"
            request.text.one = "Continue this numbered list of scientific discoveries:"
            request.sampling_params.one.max_new_tokens = 2048
            request.sampling_params.one.ignore_eos = True
            stream = generate(request, timeout=90)
            self.addCleanup(stream.cancel)
            self.assertTrue(next(stream).HasField("frame"))
            cancel = messages["AbortRequest"](
                rid=request.rid.one,
                cancellation_id=f"retirement-roundtrip-operation-{attempt}",
                wait_for_retirement_ms=30_000,
            )
            # A real generation frame proves the request passed Intake. This
            # receipt must be decoded from the scheduler's Rust-to-Python IPC
            # round trip. Local non-admission cannot produce this result.
            response = abort(cancel, timeout=40)
            self.assertTrue(response.success)
            self.assertTrue(response.retirement_confirmed)
            terminal = [
                item
                for item in stream
                if item.HasField("error")
                or item.frame.meta_info.HasField("finish_reason")
            ]
            self.assertEqual(len(terminal), 1)
            self.assertTrue(terminal[0].HasField("error"))
            self.assertEqual(terminal[0].error.error.code, 499)
            cancel.wait_for_retirement_ms = 0
            self.assertTrue(abort(cancel, timeout=5).retirement_confirmed)


if __name__ == "__main__":
    unittest.main()
