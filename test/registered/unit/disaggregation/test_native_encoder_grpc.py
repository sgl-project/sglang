"""CPU wire test. Requires the native _server extension, grpcio and grpcio-tools."""

import asyncio
import signal
import struct
import sys
import tempfile
import threading
import unittest
from contextlib import AsyncExitStack, suppress
from importlib.resources import files
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

import grpc
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from grpc_tools import protoc

from sglang.srt.disaggregation.encoder import http_server
from sglang.srt.disaggregation.encoder.native_grpc import (
    load_encoder_grpc_listener,
    serve_encoder_grpc,
)
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

PROTO = Path(__file__).resolve().parents[4] / "proto"


class TestNativeEncoderGrpc(unittest.IsolatedAsyncioTestCase, CustomTestCase):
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
        cls.listener_cls = load_encoder_grpc_listener()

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
            return http_server.EncodeResult(
                self.code, error="bad media" if self.code != 200 else None
            )

        self.enterContext(patch.object(http_server, "_dispatch_encode_part", encode))
        self.listener = await self.enterAsyncContext(AsyncExitStack())
        self.port = await self.listener.enter_async_context(
            serve_encoder_grpc(
                "127.0.0.1:0", http_server._encode_part, self.listener_cls
            )
        )
        channel = await self.enterAsyncContext(
            grpc.aio.insecure_channel(f"127.0.0.1:{self.port}")
        )
        self.addCleanup(self.release.set)
        self.rpc = self._rpc(channel)

    def _rpc(self, channel):
        return channel.unary_unary(
            "/sglang.api.v1.EncoderService/Encode",
            request_serializer=self.request.SerializeToString,
            response_deserializer=self.response.FromString,
        )

    def _image(self, sources=("A",), *, rid="r", **parts):
        return self.request(
            rid=rid, media={"modality": "image", "sources": sources}, **parts
        )

    async def test_selected_replica_and_transfer_completion(self):
        call = self.rpc(
            self._image(("A", "B"), part_idx=1, num_parts=2),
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
            self.request(rid="r"),
            self._image(("",)),
            self._image(("A", "")),
            self._image(num_parts=0),
            self._image(part_idx=1),
            self.request(media=video),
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
        call = self.rpc(self._image(), timeout=5)
        await asyncio.wait_for(self.entered.wait(), 3)
        call.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await call
        with self.assertRaises(grpc.aio.AioRpcError) as retry:
            await self.rpc(self._image(), timeout=3)
        self.assertEqual(retry.exception.code(), grpc.StatusCode.ALREADY_EXISTS)
        self.release.set()
        await asyncio.wait_for(self.finished.wait(), 3)
        self.assertEqual(len(self.calls), 1)

    @staticmethod
    async def _wait_for_port_to_close(port):
        async with asyncio.timeout(3):
            while True:
                try:
                    _, writer = await asyncio.open_connection("127.0.0.1", port)
                except ConnectionRefusedError:
                    return
                writer.close()
                with suppress(ConnectionResetError):
                    await writer.wait_closed()
                await asyncio.sleep(0.01)

    async def test_shutdown_preserves_the_accepted_rpc_reply(self):
        """An accepted part keeps its success reply while the listener drains."""
        call = self.rpc(self._image(), timeout=8)
        await asyncio.wait_for(self.entered.wait(), 3)
        closing = asyncio.create_task(self.listener.aclose())
        try:
            # The bound port must refuse TCP connections before the accepted
            # RPC finishes. A socket left in the backlog never does this.
            await self._wait_for_port_to_close(self.port)
            async with grpc.aio.insecure_channel(f"127.0.0.1:{self.port}") as channel:
                rpc = self._rpc(channel)
                with self.assertRaises(grpc.aio.AioRpcError) as rejected:
                    await rpc(self._image(rid="after-shutdown"), timeout=3)
                self.assertEqual(rejected.exception.code(), grpc.StatusCode.UNAVAILABLE)
            self.assertFalse(call.done())
        finally:
            self.release.set()
            await asyncio.wait_for(closing, 5)
        await call
        self.assertEqual([part["req_id"] for part in self.calls], ["r_local_part_0"])

    async def test_shutdown_finishes_after_abrupt_client_disconnect(self):
        loop = asyncio.get_running_loop()
        received = asyncio.Event()
        closed = loop.create_future()
        pending_completions = []

        def hold_parts(batch):
            pending_completions.extend(completion for _, completion in batch)
            if len(pending_completions) == 100:
                loop.call_soon_threadsafe(received.set)

        listener = self.listener_cls("127.0.0.1:0", hold_parts, 256, 200)
        port = listener.port

        def close_listener():
            try:
                listener.close()
            except Exception as error:
                loop.call_soon_threadsafe(closed.set_exception, error)
            else:
                loop.call_soon_threadsafe(closed.set_result, None)

        # The failure case is a native thread join that cannot be canceled.
        # Keep the regression bounded even when that join never returns.
        closer = threading.Thread(target=close_listener, daemon=True)
        client_code = dedent("""\
            import asyncio
            import sys

            import grpc

            async def run():
                async with grpc.aio.insecure_channel(sys.argv[1]) as channel:
                    rpc = channel.unary_unary("/sglang.api.v1.EncoderService/Encode")
                    await asyncio.gather(*(rpc(bytes.fromhex(arg), timeout=20)
                                           for arg in sys.argv[2:]))

            asyncio.run(run())
            """)
        client = None
        try:
            requests = [
                self._image(rid=f"r{i}").SerializeToString().hex() for i in range(100)
            ]
            client = await asyncio.create_subprocess_exec(
                sys.executable, "-c", client_code, f"127.0.0.1:{port}", *requests
            )
            await asyncio.wait_for(received.wait(), 5)
            closer.start()
            await self._wait_for_port_to_close(port)
            self.assertFalse(closed.done())
            self.assertIsNone(client.returncode)
            # Tear down the connection with all streams still open. A graceful
            # client close can send per-stream resets before closing its socket.
            client.kill()
            self.assertEqual(await asyncio.wait_for(client.wait(), 3), -signal.SIGKILL)
        finally:
            if client is not None and client.returncode is None:
                client.kill()
                await asyncio.wait_for(client.wait(), 3)
            if closer.ident is None:
                closer.start()
            await asyncio.wait_for(asyncio.shield(closed), 5)

    async def test_stream_limit_is_advertised_to_clients(self):
        with envs.SGLANG_ENCODER_GRPC_MAX_CONCURRENT_STREAMS.override(7):
            async with serve_encoder_grpc(
                "127.0.0.1:0", http_server._encode_part, self.listener_cls
            ) as port:
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                try:
                    async with asyncio.timeout(3):
                        # The connection preface consists of the magic string
                        # followed by the client's empty SETTINGS frame.
                        writer.write(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n")
                        writer.write(b"\0\0\0\x04\0\0\0\0\0")
                        await writer.drain()
                        header = await reader.readexactly(9)
                        self.assertEqual(header[3], 0x04)  # SETTINGS
                        length = int.from_bytes(header[:3], "big")
                        settings = dict(
                            struct.iter_unpack("!HI", await reader.readexactly(length))
                        )
                        self.assertEqual(settings[0x03], 7)  # MAX_CONCURRENT_STREAMS
                finally:
                    writer.close()
                    await writer.wait_closed()

    async def test_pending_python_submission_does_not_block_rust_reactor(self):
        """A blocked submission cannot delay validation on another connection."""
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = threading.Event()

        def submit(batch):
            loop.call_soon_threadsafe(entered.set)
            if release.wait(5):
                for _, completion in batch:
                    completion.finish(200, "")

        listener = self.listener_cls("127.0.0.1:0", submit, 256, 200)
        try:
            target = f"127.0.0.1:{listener.port}"
            async with (
                grpc.aio.insecure_channel(target) as first,
                grpc.aio.insecure_channel(target) as second,
            ):
                active = self._rpc(first)(self._image(), timeout=6)
                try:
                    await asyncio.wait_for(entered.wait(), 3)
                    with self.assertRaises(grpc.aio.AioRpcError) as invalid:
                        await self._rpc(second)(self.request(), timeout=3)
                    self.assertEqual(
                        invalid.exception.code(), grpc.StatusCode.INVALID_ARGUMENT
                    )
                finally:
                    release.set()
                await active
        finally:
            await asyncio.to_thread(listener.close)

    async def test_pending_budget_batches_waiting_parts(self):
        loop = asyncio.get_running_loop()
        first_received = asyncio.Event()
        release_first = threading.Event()
        batch_sizes = []

        def submit(batch):
            batch_sizes.append(len(batch))
            if len(batch_sizes) == 1:
                loop.call_soon_threadsafe(first_received.set)
                if not release_first.wait(8):
                    return
            for _, completion in batch:
                completion.finish(200, "")

        listener = self.listener_cls("127.0.0.1:0", submit, 66, 200)
        try:
            target = f"127.0.0.1:{listener.port}"
            async with (
                grpc.aio.insecure_channel(target) as channel,
                grpc.aio.insecure_channel(target) as second,
            ):
                rpc = self._rpc(channel)
                raw_rpc = second.unary_unary("/sglang.api.v1.EncoderService/Encode")
                # The first part costs two MiB with its metadata. Sixty-four
                # small parts fit behind it while Python submission is held.
                first = rpc(
                    self._image(("A" * (1024 * 1024),), rid="large"), timeout=10
                )
                burst = []
                try:
                    await asyncio.wait_for(first_received.wait(), 3)
                    burst = [
                        asyncio.ensure_future(rpc(self._image(rid=f"r{i}"), timeout=10))
                        for i in range(65)
                    ]
                    done, _ = await asyncio.wait(
                        burst, timeout=3, return_when=asyncio.FIRST_COMPLETED
                    )
                    self.assertEqual(len(done), 1)
                    with self.assertRaises(grpc.aio.AioRpcError) as overloaded:
                        next(iter(done)).result()
                    self.assertEqual(
                        overloaded.exception.code(), grpc.StatusCode.RESOURCE_EXHAUSTED
                    )
                    # An invalid protobuf can only get this status if the
                    # listener rejects its headers before decoding the body.
                    with self.assertRaises(grpc.aio.AioRpcError) as shed:
                        await raw_rpc(b"\xff", timeout=3)
                    self.assertEqual(
                        shed.exception.code(), grpc.StatusCode.RESOURCE_EXHAUSTED
                    )
                finally:
                    release_first.set()
                    results = await asyncio.gather(
                        first, *burst, return_exceptions=True
                    )

                self.assertIsInstance(results[0], self.response)
                self.assertEqual(
                    sum(isinstance(result, self.response) for result in results), 65
                )
                self.assertEqual(batch_sizes, [1, 64])
                await rpc(self._image(rid="after-burst"), timeout=3)
                with self.assertRaises(grpc.aio.AioRpcError) as malformed:
                    await raw_rpc(b"\xff", timeout=3)
                self.assertEqual(malformed.exception.code(), grpc.StatusCode.INTERNAL)
        finally:
            await asyncio.to_thread(listener.close)

    async def test_part_larger_than_the_entire_budget_is_invalid(self):
        submissions = []
        listener = self.listener_cls("127.0.0.1:0", submissions.extend, 1, 200)
        try:
            async with grpc.aio.insecure_channel(
                f"127.0.0.1:{listener.port}"
            ) as channel:
                with self.assertRaises(grpc.aio.AioRpcError) as oversized:
                    await self._rpc(channel)(
                        self._image(("A" * (1024 * 1024),)), timeout=3
                    )
                self.assertEqual(
                    oversized.exception.code(), grpc.StatusCode.INVALID_ARGUMENT
                )
                self.assertIn("1 MiB handoff budget", oversized.exception.details())
            self.assertEqual(submissions, [])
        finally:
            await asyncio.to_thread(listener.close)

    async def test_partial_handoff_budget_can_admit_a_smaller_part(self):
        loop = asyncio.get_running_loop()
        submitted = asyncio.Event()
        held = []

        def submit(batch):
            for part, completion in batch:
                if part.rid == "large":
                    held.append((part, completion))
                    loop.call_soon_threadsafe(submitted.set)
                else:
                    completion.finish(200, "")

        listener = self.listener_cls("127.0.0.1:0", submit, 4, 200)
        try:
            async with grpc.aio.insecure_channel(
                f"127.0.0.1:{listener.port}"
            ) as channel:
                rpc = self._rpc(channel)
                sources = ("A" * (2 * 1024 * 1024),)
                active = rpc(self._image(sources, rid="large"), timeout=8)
                await asyncio.wait_for(submitted.wait(), 3)

                # A large part uses three units. The last unit cannot fit
                # another large part, but can still admit a small one.
                with self.assertRaises(grpc.aio.AioRpcError) as exhausted:
                    await rpc(self._image(sources, rid="another-large"), timeout=3)
                self.assertEqual(
                    exhausted.exception.code(), grpc.StatusCode.RESOURCE_EXHAUSTED
                )
                raw_rpc = channel.unary_unary("/sglang.api.v1.EncoderService/Encode")
                with self.assertRaises(grpc.aio.AioRpcError) as malformed:
                    await raw_rpc(b"\xff", timeout=3)
                self.assertEqual(malformed.exception.code(), grpc.StatusCode.INTERNAL)
                await rpc(self._image(rid="small"), timeout=3)
                held.pop()[1].finish(200, "")
                await active
        finally:
            held.clear()
            await asyncio.to_thread(listener.close)


if __name__ == "__main__":
    unittest.main()
