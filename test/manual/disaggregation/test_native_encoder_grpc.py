"""CPU wire test. Requires the native _server extension, grpcio and grpcio-tools."""

import asyncio
import json
import tempfile
import unittest
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import grpc
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from grpc_tools import protoc

from sglang.srt.disaggregation.encoder.native_grpc import serve_encoder_grpc

PROTO = Path(__file__).resolve().parents[3] / "proto"


class TestNativeEncoderGrpc(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            descriptor = Path(tmp) / "api.pb"
            args = [
                "protoc",
                f"-I{PROTO}",
                f"-I{files('grpc_tools') / '_proto'}",
                f"--descriptor_set_out={descriptor}",
                "--include_imports",
                "sglang/api/v1/service.proto",
            ]
            if protoc.main(args):
                raise RuntimeError("could not compile api.v1 protocol")
            schema = descriptor_pb2.FileDescriptorSet.FromString(
                descriptor.read_bytes()
            )
        pool = descriptor_pool.DescriptorPool()
        for file in schema.file:
            pool.Add(file)
        method = pool.FindMethodByName("sglang.api.v1.EncoderService.Encode")
        cls.request = message_factory.GetMessageClass(method.input_type)
        cls.response = message_factory.GetMessageClass(method.output_type)

    async def asyncSetUp(self):
        self.calls = []
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.finished = asyncio.Event()
        self.code = 200

        async def encode(part):
            self.calls.append(part)
            self.entered.set()
            await self.release.wait()
            self.finished.set()
            return SimpleNamespace(
                status_code=self.code,
                body=json.dumps({"message": "bad media"}).encode(),
            )

        from sglang.srt.disaggregation.encoder import http_server

        self.enterContext(patch.object(http_server, "_dispatch_encode_part", encode))
        port = await self.enterAsyncContext(
            serve_encoder_grpc("127.0.0.1:0", http_server.handle_encode_request)
        )
        channel = await self.enterAsyncContext(
            grpc.aio.insecure_channel(f"127.0.0.1:{port}")
        )
        self.addCleanup(self.release.set)
        self.rpc = channel.unary_unary(
            "/sglang.api.v1.EncoderService/Encode",
            request_serializer=self.request.SerializeToString,
            response_deserializer=self.response.FromString,
        )

    async def test_selected_replica_and_transfer_completion(self):
        call = self.rpc(
            self.request(rid="r", image_data=["A", "B"], part_idx=1, num_parts=2),
            timeout=5,
        )
        await asyncio.wait_for(self.entered.wait(), 3)
        self.assertFalse(call.done())
        self.assertEqual(
            self.calls,
            [
                dict(
                    req_id="r_local_part_1",
                    modality="image",
                    mm_items=["A", "B"],
                    part_idx=1,
                    num_parts=2,
                )
            ],
        )
        self.release.set()
        await call

    async def test_explicit_image_matches_image_data(self):
        self.release.set()
        sources = ["A", "B", "A"]
        await self.rpc(self.request(rid="r", image_data=sources), timeout=3)
        await self.rpc(
            self.request(rid="r", media={"modality": "image", "sources": sources}),
            timeout=3,
        )
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.calls[0], self.calls[1])
        self.assertEqual(self.calls[1]["mm_items"], sources)

    async def test_mixed_modalities_keep_part_indexes_and_source_order(self):
        parts = [("image", ["A", "B", "A"]), ("video", ["V"]), ("audio", ["S2", "S1"])]
        self.release.set()
        await asyncio.gather(
            *(
                self.rpc(
                    self.request(
                        rid="mixed",
                        part_idx=index,
                        num_parts=len(parts),
                        media={"modality": modality, "sources": sources},
                    ),
                    timeout=3,
                )
                for index, (modality, sources) in reversed(list(enumerate(parts)))
            )
        )
        self.assertCountEqual(
            self.calls,
            [
                dict(
                    req_id=f"mixed_local_part_{index}",
                    modality=modality,
                    mm_items=sources,
                    part_idx=index,
                    num_parts=len(parts),
                )
                for index, (modality, sources) in enumerate(parts)
            ],
        )

    async def test_reject_before_dispatch(self):
        video = {"modality": "video", "sources": ["V"]}
        for request in (
            self.request(image_data=["A"]),
            self.request(rid="r"),
            self.request(rid="r", image_data=[""]),
            self.request(rid="r", image_data=["A"], num_parts=0),
            self.request(rid="r", image_data=["A"], part_idx=1),
            self.request(media=video),
            self.request(rid="r", media=video, image_data=["A"]),
            self.request(rid="r", media=video, num_parts=0),
            self.request(rid="r", media=video, part_idx=2, num_parts=2),
            self.request(rid="r", media={}),
            self.request(rid="r", media={"sources": ["V"]}),
            self.request(rid="r", media={"modality": "unknown", "sources": ["V"]}),
            self.request(rid="r", media={"modality": "audio"}),
            self.request(rid="r", media={"modality": "audio", "sources": [""]}),
        ):
            with self.subTest(request=request):
                with self.assertRaises(grpc.aio.AioRpcError) as error:
                    await self.rpc(request, timeout=3)
                self.assertEqual(
                    error.exception.code(), grpc.StatusCode.INVALID_ARGUMENT
                )
        self.assertEqual(self.calls, [])

    async def test_runtime_error_and_default_part(self):
        self.release.set()
        for code, expected in [
            (400, grpc.StatusCode.INVALID_ARGUMENT),
            (503, grpc.StatusCode.UNAVAILABLE),
        ]:
            self.code = code
            with self.assertRaises(grpc.aio.AioRpcError) as error:
                await self.rpc(
                    self.request(
                        rid="r", media={"modality": "video", "sources": ["V"]}
                    ),
                    timeout=3,
                )
            self.assertEqual(error.exception.code(), expected)
            self.assertEqual(error.exception.details(), "bad media")
        self.assertEqual(self.calls[0]["req_id"], "r_local_part_0")

    async def test_disconnect_keeps_submitted_collective(self):
        call = self.rpc(self.request(rid="r", image_data=["A"]), timeout=5)
        await asyncio.wait_for(self.entered.wait(), 3)
        call.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await call
        with self.assertRaises(grpc.aio.AioRpcError) as retry:
            await self.rpc(
                self.request(rid="r", media={"modality": "image", "sources": ["A"]}),
                timeout=3,
            )
        self.assertEqual(retry.exception.code(), grpc.StatusCode.ALREADY_EXISTS)
        self.release.set()
        await asyncio.wait_for(self.finished.wait(), 3)
        self.assertEqual(len(self.calls), 1)


if __name__ == "__main__":
    unittest.main()
