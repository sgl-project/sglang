import copy
import re
import unittest
import weakref
from array import array
from pathlib import Path
from unittest.mock import patch

import msgspec
import numpy as np
import torch
from pydantic import TypeAdapter, ValidationError

from sglang.srt.entrypoints.openai.protocol import OPENAI_MAX_N
from sglang.srt.environ import envs
from sglang.srt.managers import io_struct
from sglang.srt.managers.io_struct import (
    EmbeddingReqInput,
    GenerateReqInput,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.kv_hints import (
    KvHintAction,
    KvHintsEnvelope,
    decode_kv_hints_envelope,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.multimodal.kimi_k3_image_processing import KimiK3DeferredPreprocessing
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
from sglang.srt.multimodal.transport.cuda_vmm import (
    CudaVmmPackedTensorTransportProxy,
    _CudaVmmPackedTensorLayout,
    _CudaVmmPackedTransportOwner,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.utils.msgpack_utils import _restore_torch_tensor, enc_hook, ext_hook
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
)

register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=8, suite="base-b-test-1-gpu-small-amd")
register_cpu_ci(est_time=6, suite="extra-test-cpu-intel")


class TestTokenizedReqInputMsgpack(unittest.TestCase):
    _RUST_IO_STRUCT = (
        Path(__file__).resolve().parents[4]
        / "rust/sglang-server/src/message/io_struct.rs"
    )

    @staticmethod
    def _rust_fields(body: str) -> tuple:
        # `wire_struct!` emits `rid` and `http_worker_ipc` (the `BaseReq`
        # header) before the declared fields.
        return (
            "rid",
            "http_worker_ipc",
            *re.findall(r"^\s*([a-z][a-z0-9_]*):", body, re.MULTILINE),
        )

    def _assert_lockstep(self, python_cls, rust_fields):
        """The Rust struct encodes positionally: its fields must be a prefix of
        the Python schema, and Python must default every field Rust omits."""
        python_fields = python_cls.__struct_fields__
        self.assertEqual(
            python_fields[: len(rust_fields)], rust_fields, python_cls.__name__
        )
        self.assertTrue(
            all(
                default is not msgspec.NODEFAULT
                for default in python_cls.__struct_defaults__[len(rust_fields) :]
            ),
            f"{python_cls.__name__}: Rust may omit only a defaulted suffix of "
            "the Python wire schema",
        )

    def test_rust_tokenized_generate_schema_stays_in_lockstep(self):
        """Compare the Rust wire declaration with the imported Python schema."""
        source = self._RUST_IO_STRUCT.read_text()
        start = source.index("pub(super) TokenizedGenerateReqInput<'a> {")
        end = source.index("\n    }\n}", start)
        self._assert_lockstep(
            TokenizedGenerateReqInput, self._rust_fields(source[start:end])
        )

    def test_rust_control_messages_stay_in_lockstep(self):
        """Every control message the Rust frontend sends (the
        `control_messages!` block) must decode into its Python namesake."""
        source = self._RUST_IO_STRUCT.read_text()
        start = source.index("control_messages! {")
        block = source[start : source.index("\n}\n", start)]
        messages = re.findall(
            # A field-less `Name {}` opens and closes on one line.
            r"^    ([A-Z][A-Za-z0-9]*) \{(\}|.*?^    \})",
            block,
            re.MULTILINE | re.DOTALL,
        )
        # Every declaration in the block must be parsed (a drifted layout
        # would otherwise escape the check), and the set is pinned so adding
        # a message means extending this test.
        declared = re.findall(r"^    ([A-Z][A-Za-z0-9]*)\b", block, re.MULTILINE)
        names = [name for name, _ in messages]
        self.assertEqual(names, declared)
        self.assertEqual(
            set(names),
            {
                "AbortReq",
                "GetInternalStateReq",
                "FlushCacheReqInput",
                "CheckWeightsReqInput",
                "FreezeGCReq",
                "SetInternalStateReq",
                "ProfileReq",
                "ExpertDistributionReq",
                "SlowDownReqInput",
                "ReleaseMemoryOccupationReqInput",
                "ResumeMemoryOccupationReqInput",
                "GetWeightsByNameReqInput",
                "InitWeightsUpdateGroupReqInput",
                "DestroyWeightsUpdateGroupReqInput",
                "InitWeightsSendGroupForRemoteInstanceReqInput",
                "SendWeightsToRemoteInstanceReqInput",
                "AddExternalCorpusReqInput",
                "RemoveExternalCorpusReqInput",
                "ListExternalCorporaReqInput",
                "OpenSessionReqInput",
                "CloseSessionReqInput",
                "GetHiCacheL3LayoutReq",
                "ConfigureLoggingReq",
                "DumperControlReqInput",
                "UpdateWeightFromDiskReqInput",
                "UpdateWeightsFromDistributedReqInput",
                "UpdateWeightsFromTensorReqInput",
                "UpdateWeightsFromIPCReqInput",
                "BeginWeightUpdateReqInput",
                "EndWeightUpdateReqInput",
                "PluginWeightUpdateReqInput",
                "PauseGenerationReqInput",
                "ContinueGenerationReqInput",
                "PdRoleSwitchReqInput",
                "UpdateWeightVersionReqInput",
                "ClearHiCacheReqInput",
                "DetachHiCacheStorageReqInput",
                "AttachHiCacheStorageReqInput",
                "HealthCheckReq",
            },
        )
        # Answered by a peer listener; never reaches the Python scheduler.
        rust_only = {"HealthCheckReq"}
        for name, body in messages:
            if name not in rust_only:
                self._assert_lockstep(getattr(io_struct, name), self._rust_fields(body))

    def _make_mm_inputs(self, device="cpu"):
        return MultimodalProcessorOutput(
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    offsets=[(0, 1)],
                    format=MultimodalInputFormat.NORMAL,
                    feature=torch.tensor(
                        [[1.0, 2.0]], dtype=torch.float32, device=device
                    ),
                    model_specific_data={
                        "image_grid_thw": torch.tensor(
                            [[1, 1, 2]], dtype=torch.int64, device=device
                        ),
                        "patch_counts": np.array([2], dtype=np.int32),
                        "names": ["image0"],
                        "count": np.int64(2),
                        "enabled": np.bool_(True),
                        "size": (336, 336),
                    },
                )
            ],
            input_ids=[1, 2],
            padded_input_ids=[10, 10],
            im_token_id=10,
            mrope_positions=torch.tensor([[0, 1]], dtype=torch.int64, device=device),
            token_type_ids=torch.tensor([0, 0], dtype=torch.int64, device=device),
        )

    def _round_trip(self, req):
        with patch.object(io_struct, "_USE_PICKLE_IPC", False):
            req.encode_ipc_fields()
            # The DP controller re-sends the decoded request before it is unwrapped.
            forwarded = msgpack_decode(msgpack_encode(req))
            decoded = msgpack_decode(msgpack_encode(forwarded))
            decoded.decode_ipc_fields()
        return decoded

    def _round_trip_generate(self, mm_inputs):
        return self._round_trip(
            TokenizedGenerateReqInput(
                input_text="",
                input_ids=array("q", [1, 2]),
                input_embeds=None,
                mm_inputs=mm_inputs,
                token_type_ids=[0, 0],
                sampling_params=SamplingParams(),
                return_logprob=False,
                logprob_start_len=0,
                top_logprobs_num=0,
                token_ids_logprob=None,
                stream=False,
            )
        )

    def _round_trip_mm_inputs(self, mm_inputs):
        return self._round_trip_generate(mm_inputs).mm_inputs

    def test_wire_for_split_encoder_roles(self):
        from sglang.srt.runtime_context import get_context

        for role in ("encoder_only", "language_only", "language_model_only"):
            with (
                self.subTest(role=role),
                get_context().override_server_args(**{role: True}),
            ):
                self.assertEqual(
                    io_struct.request_batch_wire() is io_struct.RequestBatchWire,
                    role != "language_model_only",
                )

        with get_context().override_server_args(model_path="instance://127.0.0.1:8000"):
            self.assertIs(io_struct.request_batch_wire(), io_struct.RequestBatchWire)

    def test_media_wire_handles_rng_unset_and_dynamic_dataclass_attrs(self):
        from dataclasses import dataclass

        from sglang.srt.utils.media_wire import MediaDecoder, encode_media

        class OptionalStruct(msgspec.Struct):
            required: int
            optional: int | msgspec.UnsetType = msgspec.UNSET

        @dataclass
        class RecordWithExtra:
            x: int

        record = RecordWithExtra(x=7)
        record._runtime_cache = "local-only"
        rng = torch.Generator().manual_seed(123)
        arr = np.arange(6, dtype=np.float32).reshape(2, 3)

        decoded = MediaDecoder((OptionalStruct, RecordWithExtra)).decode(
            encode_media((rng, OptionalStruct(required=3), record, arr))
        )
        restored_rng, restored_struct, restored_record, restored_arr = decoded
        self.assertTrue(torch.equal(restored_rng.get_state(), rng.get_state()))
        self.assertEqual(restored_struct, OptionalStruct(required=3))
        self.assertIs(restored_struct.optional, msgspec.UNSET)
        self.assertEqual(restored_record, RecordWithExtra(x=7))
        self.assertNotIn("_runtime_cache", vars(restored_record))
        np.testing.assert_array_equal(restored_arr, arr)

        with self.assertRaises(ValueError):
            MediaDecoder().decode(
                msgspec.msgpack.encode({"version": 1, "value": ["rng", "cuda", None]})
            )

    def test_multimodal_wire_overrides_generic_ipc_and_preserves_time_stats(self):
        from types import SimpleNamespace

        import zmq

        from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
        from sglang.srt.runtime_context import get_context

        ctx = zmq.Context()
        req = TokenizedEmbeddingReqInput(
            input_text="",
            input_ids=array("q", [1, 2]),
            mm_inputs=self._make_mm_inputs(),
            token_type_ids=[0, 0],
            sampling_params=SamplingParams(),
            time_stats=APIServerReqTimeStats(),
        )
        req.mm_inputs.mm_items[0].model_specific_data["grid"] = [(2, 3, 4)]
        try:
            with (
                ctx.socket(zmq.PAIR) as tx,
                ctx.socket(zmq.PAIR) as rx,
                get_context().override_server_args(
                    _model_config=SimpleNamespace(is_multimodal=True)
                ),
                patch.object(io_struct, "_USE_PICKLE_IPC", True),
                patch("pickle.dumps", side_effect=AssertionError),
                patch("pickle.loads", side_effect=AssertionError),
            ):
                tx.bind("inproc://mm-test")
                rx.connect("inproc://mm-test")
                req.encode_ipc_fields()
                io_struct.sock_send(tx, req)
                received = io_struct.sock_recv(rx)
                self.assertIsInstance(received.time_stats, io_struct.RequestTiming)
                self.assertEqual(received.time_stats.source, "api")
                codec = io_struct.request_batch_wire()
                raw_batch = codec.dumps([received])
                (relayed,) = codec.loads(np.frombuffer(raw_batch, dtype=np.uint8))
                relayed.decode_ipc_fields()
                self.assertIsInstance(relayed.time_stats, APIServerReqTimeStats)
                self.assertEqual(
                    relayed.mm_inputs.mm_items[0].model_specific_data["grid"],
                    [(2, 3, 4)],
                )
        finally:
            ctx.term()

    def test_prepared_batch_wire_skips_reencoding_and_preserves_immutability(self):
        from types import SimpleNamespace

        from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
        from sglang.srt.runtime_context import get_context

        req = TokenizedEmbeddingReqInput(
            input_text="",
            input_ids=array("q", [1, 2]),
            mm_inputs=self._make_mm_inputs(),
            token_type_ids=[0, 0],
            sampling_params=SamplingParams(),
            time_stats=APIServerReqTimeStats(),
        )
        req.mm_inputs.mm_items[0].model_specific_data["grid"] = [(2, 3, 4)]

        with (
            get_context().override_server_args(
                _model_config=SimpleNamespace(is_multimodal=True)
            ),
            patch.object(io_struct, "_USE_PICKLE_IPC", True),
        ):
            # Native / unpacked inputs use RequestBatchWire without mutating caller.
            native_raw = io_struct.request_batch_wire().dumps([req])
            self.assertIsInstance(req.time_stats, APIServerReqTimeStats)
            self.assertEqual(
                req.mm_inputs.mm_items[0].model_specific_data["grid"], [(2, 3, 4)]
            )
            (native_out,) = io_struct.request_batch_wire().loads(native_raw)
            native_out.decode_ipc_fields()
            self.assertIsInstance(native_out.time_stats, APIServerReqTimeStats)
            self.assertEqual(
                native_out.mm_inputs.mm_items[0].model_specific_data["grid"],
                [(2, 3, 4)],
            )

            # Already-encoded Python ingress uses PreparedRequestBatchWire with zero
            # redundant struct copies or media-field walks.
            req.encode_ipc_fields()
            wire = io_struct.request_batch_wire(prepared=True)
            self.assertIs(wire, io_struct.PreparedRequestBatchWire)
            with (
                patch.object(
                    io_struct, "encode_object_fields", side_effect=AssertionError
                ),
                patch.object(msgspec.structs, "replace", side_effect=AssertionError),
            ):
                prepared_raw = wire.dumps([req])
            (prepared_out,) = wire.loads(prepared_raw)
            prepared_out.decode_ipc_fields()
            self.assertIsInstance(prepared_out.time_stats, APIServerReqTimeStats)
            self.assertEqual(
                prepared_out.mm_inputs.mm_items[0].model_specific_data["grid"],
                [(2, 3, 4)],
            )

    def test_request_receiver_resolves_wire_codec_once_at_init(self):
        from types import SimpleNamespace

        from sglang.srt.managers.scheduler_components import request_frame as rf
        from sglang.srt.managers.scheduler_components import request_receiver as rr
        from sglang.srt.runtime_context import get_context

        with (
            get_context().override_server_args(
                _model_config=SimpleNamespace(is_multimodal=True)
            ),
            patch.object(
                rr, "uses_multimodal_ipc", wraps=rr.uses_multimodal_ipc
            ) as mock_uses,
            patch.object(rf, "request_batch_wire", side_effect=AssertionError),
        ):
            py_receiver = rr.SchedulerRequestReceiver(
                recv_from_tokenizer=None,
                recv_skipper=None,
                input_blocker=None,
                max_recv_per_poll=-1,
                get_last_batch=lambda: None,
                rust_server_mode=False,
            )
            rust_receiver = rr.SchedulerRequestReceiver(
                recv_from_tokenizer=None,
                recv_skipper=None,
                input_blocker=None,
                max_recv_per_poll=-1,
                get_last_batch=lambda: None,
                rust_server_mode=True,
            )
            self.assertEqual(mock_uses.call_count, 2)
            self.assertIs(py_receiver.batch_wire, io_struct.PreparedRequestBatchWire)
            self.assertIs(rust_receiver.batch_wire, io_struct.RequestBatchWire)

            # TP=1 poll must not re-query uses_multimodal_ipc or broadcast.
            tp1 = SimpleNamespace(attn_dp_enabled=False, tp_size=1, pp_rank=0)
            with patch.object(rr, "get_parallel", return_value=tp1):
                self.assertEqual(py_receiver._broadcast_reqs_across_ranks([]), [])
            self.assertEqual(mock_uses.call_count, 2)

            # TP=2 broadcast and SHM exchange reuse the pre-resolved codec.
            tp2 = SimpleNamespace(
                attn_dp_enabled=False,
                tp_size=2,
                pp_rank=0,
                tp_group=SimpleNamespace(rank=0, ranks=[0, 1], cpu_group=object()),
            )
            seen_codecs = []
            with (
                patch.object(rr, "get_parallel", return_value=tp2),
                patch.object(rr, "get_shm_exchange", return_value=None),
                patch.object(
                    rr,
                    "broadcast_req_frame",
                    side_effect=lambda reqs, header, *, groups, codec=None, exchange=None: (
                        seen_codecs.append((codec, exchange is not None))
                        or (reqs, header)
                    ),
                ),
            ):
                py_receiver._broadcast_reqs_across_ranks([])
                rust_receiver._broadcast_reqs_across_ranks([])
            self.assertEqual(
                seen_codecs,
                [
                    (io_struct.PreparedRequestBatchWire, False),
                    (io_struct.RequestBatchWire, False),
                ],
            )
            seen_codecs.clear()
            with (
                patch.object(rr, "get_parallel", return_value=tp2),
                patch.object(rr, "get_shm_exchange", return_value=object()),
                patch.object(
                    rr,
                    "broadcast_req_frame",
                    side_effect=lambda reqs, header, *, groups, codec=None, exchange=None: (
                        seen_codecs.append((codec, exchange is not None))
                        or (reqs, header)
                    ),
                ),
            ):
                py_receiver._broadcast_reqs_across_ranks([])
            self.assertEqual(seen_codecs, [(io_struct.PreparedRequestBatchWire, True)])
            self.assertEqual(mock_uses.call_count, 2)

    def test_generate_mm_inputs_round_trip_without_pickle_wrapper(self):
        decoded = self._round_trip_generate(self._make_mm_inputs())

        self.assertIsInstance(decoded.mm_inputs, MultimodalProcessorOutput)
        item = decoded.mm_inputs.mm_items[0]
        self.assertIsInstance(item, MultimodalDataItem)
        self.assertEqual(item.modality, Modality.IMAGE)
        self.assertEqual(item.offsets, [(0, 1)])
        self.assertTrue(
            torch.equal(item.feature, torch.tensor([[1.0, 2.0]], device="cpu"))
        )
        self.assertTrue(
            torch.equal(
                item.model_specific_data["image_grid_thw"],
                torch.tensor([[1, 1, 2]], dtype=torch.int64, device="cpu"),
            )
        )
        np.testing.assert_array_equal(
            item.model_specific_data["patch_counts"],
            np.array([2], dtype=np.int32),
        )
        self.assertEqual(item.model_specific_data["count"], np.int64(2))
        self.assertIsInstance(item.model_specific_data["enabled"], np.bool_)
        self.assertEqual(item.model_specific_data["size"], (336, 336))
        self.assertTrue(
            torch.equal(
                decoded.mm_inputs.mrope_positions,
                torch.tensor([[0, 1]], dtype=torch.int64, device="cpu"),
            )
        )
        self.assertTrue(
            torch.equal(decoded.mm_inputs.token_type_ids, torch.tensor([0, 0]))
        )

    def test_dynamic_model_specific_attribute_round_trip(self):
        mm_inputs = self._make_mm_inputs()
        mm_inputs.mm_items[0].audio_feature_lens = torch.tensor([2])

        decoded = self._round_trip_mm_inputs(mm_inputs)

        self.assertTrue(
            torch.equal(decoded.mm_items[0].audio_feature_lens, torch.tensor([2]))
        )
        self.assertIn("audio_feature_lens", decoded.mm_items[0].model_specific_data)

    def test_multimodal_hash_is_normalized_to_uint64(self):
        mm_inputs = self._make_mm_inputs()
        mm_inputs.mm_items[0].hash = (1 << 256) - 1
        constructed = MultimodalDataItem(modality=Modality.IMAGE, hash=(1 << 128) - 1)

        decoded = self._round_trip_mm_inputs(mm_inputs)

        self.assertEqual(decoded.mm_items[0].hash, (1 << 64) - 1)
        self.assertEqual(constructed.hash, (1 << 64) - 1)

    def test_multimodal_processor_output_supports_weakrefs(self):
        mm_inputs = self._make_mm_inputs()

        ref = weakref.ref(mm_inputs)

        self.assertIs(ref(), mm_inputs)

    def test_unknown_ext_payload_is_preserved_without_decoding(self):
        ext = msgspec.msgpack.Ext(99, b"not msgpack")

        decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(ext), ext_hook=ext_hook)

        self.assertEqual(decoded, ext)

    def test_malformed_known_buffer_ext_is_rejected(self):
        with self.assertRaisesRegex(msgspec.DecodeError, "missing metadata"):
            ext_hook(3, memoryview(b"bad"))

    def test_embedding_mm_inputs_round_trip_without_pickle_wrapper(self):
        decoded = self._round_trip(
            TokenizedEmbeddingReqInput(
                input_text="",
                input_ids=array("q", [1, 2]),
                mm_inputs=self._make_mm_inputs(),
                token_type_ids=[0, 0],
                sampling_params=SamplingParams(),
            )
        )

        self.assertIsInstance(decoded.mm_inputs, MultimodalProcessorOutput)
        self.assertTrue(
            torch.equal(
                decoded.mm_inputs.mm_items[0].feature,
                torch.tensor([[1.0, 2.0]], device="cpu"),
            )
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_generate_mm_inputs_round_trip_preserves_cuda_tensor_device(self):
        decoded = self._round_trip_generate(self._make_mm_inputs(device="cuda:0"))

        item = decoded.mm_inputs.mm_items[0]
        self.assertEqual(item.feature.device.type, "cuda")
        self.assertEqual(item.model_specific_data["image_grid_thw"].device.type, "cuda")
        self.assertEqual(decoded.mm_inputs.mrope_positions.device.type, "cuda")

    def test_packed_proxies_keep_one_owner(self):
        # Reconstructing one packed child copies and acknowledges the shared
        # chunk; a per-proxy owner copy would read it again after the release.
        owner = _CudaVmmPackedTransportOwner(
            fabric_handle=None,
            posix_socket_path="\0sgl_mm_vmm_test",
            allocation_size=1 << 21,
            data_offset=1024,
            data_nbytes=512,
            control_offset=768,
            consumer_count=2,
        )
        mm_inputs = MultimodalProcessorOutput(
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    feature=CudaVmmPackedTensorTransportProxy(
                        owner=owner,
                        layout=_CudaVmmPackedTensorLayout(
                            relative_offset=offset,
                            data_nbytes=8,
                            shape=torch.Size([2]),
                            dtype=torch.int32,
                        ),
                    ),
                )
                for offset in (0, 256)
            ]
        )

        first, second = self._round_trip_mm_inputs(mm_inputs).mm_items

        self.assertIs(type(first.feature), CudaVmmPackedTensorTransportProxy)
        self.assertIs(first.feature._packed_owner, second.feature._packed_owner)

    def test_object_fields_round_trip_like_pickle(self):
        mm_inputs = self._make_mm_inputs()
        item = mm_inputs.mm_items[0]
        item.feature = (torch.ones(2), torch.zeros(3))
        config = KimiK3DeferredPreprocessing(
            backend="gpu",
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.25, 0.25, 0.25],
            transparent_bg_config=None,
            resize_config={"num_tokens": 4},
        )
        item.model_specific_data.update(
            {"kimi_k3_deferred_preprocessing": config, "dtype": torch.bfloat16}
        )

        decoded_item = self._round_trip_mm_inputs(mm_inputs).mm_items[0]

        self.assertEqual(decoded_item.kimi_k3_deferred_preprocessing, config)
        self.assertIs(decoded_item.dtype, torch.bfloat16)
        self.assertIsInstance(decoded_item.feature, tuple)
        self.assertTrue(torch.equal(decoded_item.feature[1], torch.zeros(3)))

    def test_evs_model_specific_data_round_trip(self):
        mm_inputs = self._make_mm_inputs()
        item = mm_inputs.mm_items[0]
        item.modality = Modality.VIDEO
        item.model_specific_data.update(
            {
                "thw_grids": [(2, 3, 4)],
                "pre_chunked_input_ids": [1, 2, 3],
            }
        )
        decoded = self._round_trip_generate(mm_inputs)

        decoded_item = decoded.mm_inputs.mm_items[0]
        self.assertEqual(decoded_item.thw_grids, [(2, 3, 4)])
        self.assertEqual(decoded_item.pre_chunked_input_ids, [1, 2, 3])

    def test_torch_tensor_ext_wire_format(self):
        ext = enc_hook(torch.tensor([1, 2], dtype=torch.int16, device="cpu"))
        self.assertIsInstance(ext, msgspec.msgpack.Ext)
        self.assertEqual(ext.code, 2)
        self.assertEqual(
            bytes(ext.data).hex(),
            "0000000d939102a5696e743136a363707501000200",
        )

    def test_array_ext_wire_format_and_stats_fast_path(self):
        from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
        from sglang.srt.utils.msgpack_utils import _pack_buffer_ext

        arr = array("q", [1, 42, -7])
        fast_ext = enc_hook(arr)
        legacy_ext = _pack_buffer_ext(1, "q", memoryview(arr).cast("B"))
        self.assertEqual(fast_ext, legacy_ext)
        self.assertEqual(ext_hook(1, memoryview(fast_ext.data)), arr)

        with patch.object(io_struct, "uses_multimodal_ipc", return_value=True):
            stats = APIServerReqTimeStats(created_time=12.5, first_token_time=13.25)
            with patch.object(io_struct, "MediaEncoder", side_effect=AssertionError):
                timing = io_struct.encode_time_stats(stats)
            self.assertEqual(timing.source, "api")
            restored = io_struct.decode_time_stats(timing)
            self.assertIsInstance(restored, APIServerReqTimeStats)
            self.assertEqual(restored.encode_json(), stats.encode_json())

            state = stats.encode_json()
            state["trace_ctx"] = {
                "tracing_enable": True,
                "last_span_context": {"trace_id": 2**100, "span_id": 7},
            }
            with patch.object(stats, "encode_json", return_value=state):
                timing = io_struct.encode_time_stats(stats)
            decoder = msgspec.msgpack.Decoder(io_struct.RequestTiming)
            decoded = decoder.decode(msgspec.msgpack.encode(timing))
            with patch.object(APIServerReqTimeStats, "decode_json") as restore:
                io_struct.decode_time_stats(decoded)
            restore.assert_called_once_with(state)

            with self.assertRaises(msgspec.ValidationError):
                decoder.decode(msgspec.msgpack.encode(["unknown", None, {}]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_empty_cpu_tensor_restore_ignores_default_device(self):
        previous_device = torch.get_default_device()
        try:
            torch.set_default_device("cuda")
            tensor = _restore_torch_tensor((0,), "float32", b"", "cpu")
            self.assertEqual(tensor.device.type, "cpu")
        finally:
            torch.set_default_device(previous_device)


class TestGenerateReqInputNormalization(CustomTestCase):
    """Test the normalization of GenerateReqInput for batch processing and different input formats."""

    @classmethod
    def setUpClass(cls):
        cls.model = DEFAULT_SMALL_MODEL_NAME_FOR_TEST
        cls.base_url = DEFAULT_URL_FOR_TEST

    def setUp(self):
        # Common setup for all tests
        self.base_req = GenerateReqInput(
            text=["Hello", "World"],
            sampling_params=[{}, {}],
            rid=["id1", "id2"],
        )

    def test_sampling_params_are_owned_by_each_request(self):
        """Adjusting one request's token budget must preserve peers and caller defaults."""
        for n in (1, 2):
            shared = {"max_new_tokens": 20, "n": n}
            cases = (None,) if n == 1 else ()
            cases += (
                shared,
                [shared, shared],
                [shared.copy(), {"max_new_tokens": 30, "n": n}],
            )
            for params in cases:
                params = copy.deepcopy(params)
                with self.subTest(n=n, params=params):
                    original = copy.deepcopy(params)
                    req = GenerateReqInput(
                        text=["Hello", "World"], sampling_params=params
                    )
                    req.normalize_batch_and_arguments()
                    expected = [dict(item) for item in req.sampling_params]
                    for i in range(len(req.sampling_params)):
                        req[i].sampling_params["max_new_tokens"] = 5 + i
                        expected[i]["max_new_tokens"] = 5 + i
                        self.assertEqual(req.sampling_params, expected)
                        self.assertEqual(
                            req[i].sampling_params["max_new_tokens"], 5 + i
                        )
                        self.assertEqual(params, original)

    def test_single_request_preserves_caller_sampling_params(self):
        """Reusing defaults after a per-request adjustment must keep the original budget."""
        params = {"max_new_tokens": 20}
        req = GenerateReqInput(text="Hello", sampling_params=params)
        req.normalize_batch_and_arguments()
        req.sampling_params["max_new_tokens"] = 5

        next_req = GenerateReqInput(text="World", sampling_params=params)
        next_req.normalize_batch_and_arguments()
        self.assertEqual(next_req.sampling_params["max_new_tokens"], 20)

    def test_single_prompt_parallel_samples_preserve_caller_budget(self):
        """Fan-out from one prompt must not share mutable completion budgets."""
        for per_prompt in (False, True):
            with self.subTest(per_prompt=per_prompt):
                params = {"max_new_tokens": 20, "n": 2}
                req = GenerateReqInput(
                    text="Hello", sampling_params=[params] if per_prompt else params
                )
                req.normalize_batch_and_arguments()
                req[0].sampling_params["max_new_tokens"] = 5
                self.assertEqual(req[1].sampling_params["max_new_tokens"], 20)
                self.assertEqual(params, {"max_new_tokens": 20, "n": 2})

    def test_renormalization_refreshes_cached_sampling_params(self):
        """A cached subrequest must use the batch's current token budget after normalization."""
        req = GenerateReqInput(
            text=["Hello", "World"], sampling_params={"max_new_tokens": 20}
        )
        req.normalize_batch_and_arguments()
        req[0]
        req.normalize_batch_and_arguments()
        req[0].sampling_params["max_new_tokens"] = 5
        self.assertEqual(req.sampling_params[0]["max_new_tokens"], 5)
        self.assertEqual(req[1].sampling_params["max_new_tokens"], 20)

    def test_sampling_logprobs_mode_normalization(self):
        default_req = copy.deepcopy(self.base_req)
        default_req.normalize_batch_and_arguments()
        self.assertEqual(default_req.sampling_logprobs_mode, [None, None])

        req = copy.deepcopy(self.base_req)
        req.return_sampling_mask = [True, True]
        req.sampling_logprobs_mode = ["selected", "support"]

        req.normalize_batch_and_arguments()

        self.assertEqual(
            req.sampling_logprobs_mode,
            ["selected", "support"],
        )
        self.assertEqual(req[0].sampling_logprobs_mode, "selected")
        self.assertEqual(req[1].sampling_logprobs_mode, "support")

    def _normalize_image_pair(self, req, *, second_size=1):
        req.normalize_batch_and_arguments()
        self.assertEqual(len(req.image_data), 2)
        self.assertEqual(len(req.image_data[0]), 1)
        self.assertEqual(len(req.image_data[1]), second_size)

    def _assert_single_images(self, req, first, second):
        self._normalize_image_pair(req)
        self.assertEqual(req.image_data[0][0], first)
        self.assertEqual(req.image_data[1][0], second)
        self.assertEqual(req.modalities, ["image", "image"])

    def test_single_image_to_list_of_lists(self):
        """Test that a single image is converted to a list of single-image lists."""
        req = copy.deepcopy(self.base_req)
        req.image_data = "single_image.jpg"  # A single image (non-list)

        self._assert_single_images(req, "single_image.jpg", "single_image.jpg")

    def test_list_of_images_to_list_of_lists(self):
        """Test that a list of images is converted to a list of single-image lists."""
        req = copy.deepcopy(self.base_req)
        req.image_data = ["image1.jpg", "image2.jpg"]  # List of images

        self._assert_single_images(req, "image1.jpg", "image2.jpg")

    def test_list_of_lists_with_different_modalities(self):
        """Test handling of list of lists of images with different modalities."""
        req = copy.deepcopy(self.base_req)
        req.image_data = [
            ["image1.jpg"],  # Single image (image modality)
            ["image2.jpg", "image3.jpg"],  # Multiple images (multi-images modality)
        ]

        self._normalize_image_pair(req, second_size=2)

        # Check modalities
        self.assertEqual(req.modalities, ["image", "multi-images"])

    def test_list_of_lists_with_none_values(self):
        """Test handling of list of lists with None values."""
        req = copy.deepcopy(self.base_req)
        req.image_data = [
            [None],  # None value
            ["image.jpg"],  # Single image
        ]

        self._normalize_image_pair(req)

        # Check modalities
        self.assertEqual(req.modalities, [None, "image"])

    def test_oversized_n_rejected_before_fan_out(self):
        """An out-of-range n must be rejected before inputs are expanded n times."""
        with envs.SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ.override(4096):
            for n in (0, -1, 4097, True, "2", None, 2.0):
                for sampling_params in ({"n": n}, [{"n": n}, {"n": n}]):
                    with self.subTest(n=n, sampling_params=sampling_params):
                        text = (
                            "Hello" if isinstance(sampling_params, dict) else ["a", "b"]
                        )
                        req = GenerateReqInput(
                            text=text, sampling_params=sampling_params
                        )
                        with self.assertRaisesRegex(ValueError, "n must be an integer"):
                            req.normalize_batch_and_arguments()
                        self.assertIsNone(req.rid)

            # Native requests are not limited to OpenAI's n.
            req = GenerateReqInput(
                text="Hello", sampling_params={"n": OPENAI_MAX_N + 1}
            )
            req.normalize_batch_and_arguments()
            self.assertEqual(len(req.text), OPENAI_MAX_N + 1)

    def test_list_n_validated_for_every_element(self):
        """A later element equal to the first by value must still be validated."""
        for later in (True, 2.0):
            first = 1 if later is True else 2
            with self.subTest(later=later):
                req = GenerateReqInput(
                    text=["a", "b"], sampling_params=[{"n": first}, {"n": later}]
                )
                with self.assertRaisesRegex(ValueError, "n must be an integer"):
                    req.normalize_batch_and_arguments()

    def _assert_parallel_samples(
        self, req, expected_images, expected_modalities, expected_text
    ):
        req.normalize_batch_and_arguments()
        self.assertEqual(len(req.image_data), 6)
        self.assertEqual(req.image_data, expected_images)
        self.assertEqual(req.modalities, expected_modalities)
        self.assertEqual(req.text, expected_text)

    def test_expanding_parallel_sample_correlation(self):
        """Test that when expanding with parallel samples, prompts, images and modalities are properly correlated."""
        req = copy.deepcopy(self.base_req)
        req.text = ["Prompt 1", "Prompt 2"]
        req.image_data = [
            ["image1.jpg"],
            ["image2.jpg", "image3.jpg"],
        ]
        req.sampling_params = {"n": 3}  # All prompts get 3 samples

        # Define expected values before normalization
        expected_text = req.text * 3
        expected_images = req.image_data * 3
        expected_modalities = ["image", "multi-images"] * 3

        self._assert_parallel_samples(
            req, expected_images, expected_modalities, expected_text
        )

    def test_parallel_sampling_with_empty_media(self):
        """Empty media must yield one empty entry per sample, not a zero-size batch."""
        for prompt in (
            {"text": "hello"},
            {"input_ids": [1, 2]},
            {"input_embeds": [[0.1, 0.2]]},
        ):
            for n in (2, 3):
                with self.subTest(prompt=prompt, n=n):
                    req = GenerateReqInput(
                        **prompt,
                        image_data=[],
                        video_data=[],
                        audio_data=[],
                        mm_hashes=[],
                        mm_content_hashes=[],
                        sampling_params={"n": n},
                    )
                    req.normalize_batch_and_arguments()
                    for index in range(n):
                        sample = req[index]
                        self.assertEqual(sample.image_data, [])
                        self.assertEqual(sample.video_data, [])
                        self.assertEqual(sample.audio_data, [])
                        self.assertEqual(sample.mm_hashes, [])
                        self.assertEqual(sample.mm_content_hashes, [])

    def test_batched_empty_video_and_audio(self):
        """Absent video/audio lists must not raise IndexError when splitting a batch."""
        for n in (1, 2):
            with self.subTest(n=n):
                req = GenerateReqInput(
                    text=["first", "second"],
                    video_data=[],
                    audio_data=[],
                    sampling_params={"n": n},
                )
                req.normalize_batch_and_arguments()
                for index in range(2 * n):
                    self.assertIsNone(req[index].video_data)
                    self.assertIsNone(req[index].audio_data)

    def test_parallel_sampling_empty_hashes_still_require_empty_images(self):
        for hashes in ({"mm_hashes": []}, {"mm_content_hashes": []}):
            with self.subTest(hashes=hashes):
                req = GenerateReqInput(
                    text="hello",
                    image_data=["a.png", "b.png"],
                    sampling_params={"n": 2},
                    **hashes,
                )
                with self.assertRaisesRegex(ValueError, "0 entries for 2 images"):
                    req.normalize_batch_and_arguments()

    def test_specific_parallel_n_per_sample(self):
        """Test parallel expansion when different samples have different n values."""
        req = copy.deepcopy(self.base_req)
        req.text = ["Prompt 1", "Prompt 2"]
        req.image_data = [
            ["image1.jpg"],
            ["image2.jpg", "image3.jpg"],
        ]
        req.sampling_params = [
            {"n": 2},
            {"n": 2},
        ]  # First prompt gets 2 samples, second prompt gets 2 samples

        expected_images = req.image_data * 2
        expected_modalities = ["image", "multi-images"] * 2
        expected_text = req.text * 2

        req.normalize_batch_and_arguments()

        # Should be expanded to 4 items (2 original * 2 parallel)
        self.assertEqual(len(req.image_data), 4)

        # Check that the first 2 are copies for the first prompt
        self.assertEqual(req.image_data, expected_images)

        # Check modalities
        self.assertEqual(req.modalities, expected_modalities)

        # Check text expansion
        self.assertEqual(req.text, expected_text)

    def test_return_hidden_states_expands_with_parallel_sampling(self):
        req = GenerateReqInput(
            text=["Prompt 1", "Prompt 2"],
            sampling_params={"n": 2},
            return_hidden_states=[False, "last"],
        )

        req.normalize_batch_and_arguments()

        self.assertEqual(
            req.return_hidden_states,
            [False, "last", False, "last"],
        )
        self.assertEqual(
            [req[i].return_hidden_states for i in range(4)],
            [False, "last", False, "last"],
        )

    def test_return_hidden_states_batch_length_is_validated(self):
        req = GenerateReqInput(
            text=["Prompt 1", "Prompt 2"],
            return_hidden_states=["last"],
        )

        with self.assertRaisesRegex(
            ValueError,
            "return_hidden_states should be equal to the batch size",
        ):
            req.normalize_batch_and_arguments()

    def test_return_hidden_states_batch_modes_are_validated(self):
        req = GenerateReqInput(
            text=["Prompt 1", "Prompt 2"],
            return_hidden_states=[False, "invalid"],
        )

        with self.assertRaisesRegex(
            ValueError,
            "return_hidden_states must be a boolean or the string literal 'last'",
        ):
            req.normalize_batch_and_arguments()

    def test_mixed_none_and_images_with_parallel_samples(self):
        """Test that when some batch items have images and others None, parallel expansion works correctly."""
        req = copy.deepcopy(self.base_req)
        req.text = ["Prompt 1", "Prompt 2", "Prompt 3"]
        req.rid = ["id1", "id2", "id3"]
        req.image_data = [
            ["image1.jpg"],
            None,
            ["image3_1.jpg", "image3_2.jpg"],
        ]
        req.sampling_params = {"n": 2}  # All prompts get 2 samples

        expected_images = req.image_data * 2
        expected_modalities = ["image", None, "multi-images"] * 2
        expected_text = req.text * 2

        self._assert_parallel_samples(
            req, expected_images, expected_modalities, expected_text
        )

    def test_mixed_batch_image_data_normalized_per_item(self):
        """Each batch item's image_data must normalize independently of item 0."""
        img_obj = ImageData(url="https://example.com/c.jpg")
        cases = (
            (
                "leading_none_before_multi_image_list",
                [None, ["a.jpg", "b.jpg"]],
                [None, ["a.jpg", "b.jpg"]],
                [None, "multi-images"],
            ),
            (
                "leading_none_before_single_image",
                [None, "a.jpg"],
                [None, ["a.jpg"]],
                [None, "image"],
            ),
            (
                "single_image_before_multi_image_list",
                ["a.jpg", ["b.jpg", "c.jpg"]],
                [["a.jpg"], ["b.jpg", "c.jpg"]],
                ["image", "multi-images"],
            ),
            (
                "list_before_single_image_url",
                [["a.jpg"], "https://example.com/b.jpg"],
                [["a.jpg"], ["https://example.com/b.jpg"]],
                ["image", "image"],
            ),
            (
                "list_before_single_image_data_object",
                [["a.jpg"], img_obj],
                [["a.jpg"], [img_obj]],
                ["image", "image"],
            ),
            (
                "all_none_batch",
                [None, None],
                [None, None],
                [None, None],
            ),
            (
                "list_with_none_and_single_image",
                [[None, "a.jpg"], [None, None]],
                [[None, "a.jpg"], [None, None]],
                ["image", None],
            ),
        )
        for name, raw_images, expected_images, expected_modalities in cases:
            with self.subTest(name=name):
                req = GenerateReqInput(
                    text=["Prompt 1", "Prompt 2"],
                    image_data=list(raw_images),
                )
                req.normalize_batch_and_arguments()
                self.assertEqual(req.image_data, expected_images)
                self.assertEqual(req.modalities, expected_modalities)
                self.assertEqual(
                    [req[0].image_data, req[1].image_data], expected_images
                )
                self.assertEqual(
                    [req[0].modalities, req[1].modalities], expected_modalities
                )

    def test_leading_none_mixed_batch_preserves_mm_hashes_labels_and_parallel_n(self):
        """Leading text-only item must align mm_hashes, mm_routing_labels, and n > 1."""
        req = GenerateReqInput(
            text=["Text only", "Two images", "One image"],
            image_data=[None, ["a.jpg", "b.jpg"], "c.jpg"],
            mm_hashes=[None, ["h1", "h2"], "h3"],
            mm_content_hashes=[[], ["c1", "c2"], "c3"],
            mm_routing_labels=[None, ["lbl1", "lbl2"], ["lbl3"]],
            sampling_params={"n": 2},
        )
        req.normalize_batch_and_arguments()

        self.assertEqual(
            req.image_data,
            [None, ["a.jpg", "b.jpg"], ["c.jpg"]] * 2,
        )
        self.assertEqual(req.modalities, [None, "multi-images", "image"] * 2)
        self.assertEqual(req.mm_hashes, [None, ["h1", "h2"], ["h3"]] * 2)
        self.assertEqual(req.mm_content_hashes, [[], ["c1", "c2"], ["c3"]] * 2)
        self.assertEqual(req.mm_routing_labels, [None, ["lbl1", "lbl2"], ["lbl3"]] * 2)
        self.assertIsNone(req[0].image_data)
        self.assertIsNone(req[0].mm_hashes)
        self.assertEqual(req[0].mm_content_hashes, [])
        self.assertEqual(req[1].image_data, ["a.jpg", "b.jpg"])
        self.assertEqual(req[2].image_data, ["c.jpg"])
        self.assertEqual(req[4].mm_hashes, ["h1", "h2"])
        self.assertEqual(req[5].mm_routing_labels, ["lbl3"])

        # Re-normalizing a text-only batch stays idempotent without wrapping None.
        text_batch = GenerateReqInput(text=["Hello", "World"])
        text_batch.normalize_batch_and_arguments()
        text_batch.normalize_batch_and_arguments()
        self.assertEqual(text_batch.image_data, [None, None])
        self.assertEqual(text_batch.mm_hashes, [None, None])
        self.assertEqual(text_batch.mm_content_hashes, [None, None])
        self.assertEqual(text_batch.modalities, [None, None])

    def test_correlation_with_sampling_params(self):
        """Test that sampling parameters are correctly correlated with prompts during expansion."""
        req = copy.deepcopy(self.base_req)
        req.text = ["Prompt 1", "Prompt 2"]
        req.image_data = [
            ["image1.jpg"],
            ["image2.jpg"],
        ]
        req.sampling_params = [
            {"temperature": 0.7, "n": 2},
            {"temperature": 0.9, "n": 2},
        ]

        req.normalize_batch_and_arguments()

        # Check sampling params expansion
        self.assertEqual(len(req.sampling_params), 4)
        self.assertEqual(req.sampling_params[0]["temperature"], 0.7)
        self.assertEqual(req.sampling_params[1]["temperature"], 0.9)
        self.assertEqual(req.sampling_params[2]["temperature"], 0.7)
        self.assertEqual(req.sampling_params[3]["temperature"], 0.9)

        # Should be expanded to 4 items (2 original * 2 parallel)
        self.assertEqual(len(req.image_data), 4)

        # Check correlation with images
        self.assertEqual(req.image_data[0], ["image1.jpg"])
        self.assertEqual(req.image_data[1], ["image2.jpg"])
        self.assertEqual(req.image_data[2], ["image1.jpg"])
        self.assertEqual(req.image_data[3], ["image2.jpg"])

    def test_single_example_with_image(self):
        """Test handling of single example with image."""
        req = GenerateReqInput(
            text="Hello",
            image_data="single_image.jpg",
        )

        req.normalize_batch_and_arguments()

        # For single examples, image_data doesn't get processed into lists
        self.assertEqual(req.image_data, "single_image.jpg")
        self.assertIsNone(req.modalities)  # Modalities isn't set for single examples

    def test_single_to_batch_with_parallel_sampling(self):
        """Test single example converted to batch with parallel sampling."""
        req = GenerateReqInput(
            text="Hello",
            image_data="single_image.jpg",
            sampling_params={"n": 3},  # parallel_sample_num = 3
        )

        # Define expected values before normalization
        expected_text = ["Hello"] * 3

        req.normalize_batch_and_arguments()

        # Should be converted to batch with text=["Hello"]
        self.assertEqual(req.text, expected_text)

        # Image should be automatically wrapped to list of lists with length 1*3=3
        self.assertEqual(len(req.image_data), 3)
        self.assertEqual(req.image_data[0][0], "single_image.jpg")
        self.assertEqual(req.image_data[1][0], "single_image.jpg")
        self.assertEqual(req.image_data[2][0], "single_image.jpg")

        # Modalities should be set for all 3 examples
        self.assertEqual(req.modalities, ["image", "image", "image"])

    def test_parallel_sampling_keeps_every_media_item_of_a_single_request(self):
        """With n > 1, each sample of a multi-image/video/audio request gets all of its media."""
        for field_name in ("image_data", "video_data", "audio_data"):
            with self.subTest(field_name=field_name):
                req = GenerateReqInput(
                    text="Compare these",
                    sampling_params={"n": 2},
                    **{field_name: ["m1", "m2"]},
                )
                req.normalize_batch_and_arguments()
                self.assertEqual(getattr(req[0], field_name), ["m1", "m2"])

        req = GenerateReqInput(
            text="Compare these",
            image_data=["i1", "i2"],
            mm_hashes=["h1", "h2"],
            sampling_params={"n": 2},
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(req[0].image_data, ["i1", "i2"])
        self.assertEqual(req[0].mm_hashes, ["h1", "h2"])
        self.assertEqual(req[0].modalities, "multi-images")

    def test_parallel_sampling_keeps_media_already_nested_per_request(self):
        """With n > 1, media already given as one list per request must not gain another level."""
        for field_name in ("image_data", "video_data", "audio_data"):
            with self.subTest(field_name=field_name):
                req = GenerateReqInput(
                    text="Compare these",
                    sampling_params={"n": 2},
                    **{field_name: [["m1", "m2"]]},
                )
                req.normalize_batch_and_arguments()
                self.assertEqual(getattr(req[0], field_name), ["m1", "m2"])

        req = GenerateReqInput(
            text="Compare these",
            image_data=[["i1", "i2"]],
            mm_hashes=[["h1", "h2"]],
            sampling_params={"n": 2},
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(req[0].image_data, ["i1", "i2"])
        self.assertEqual(req[0].mm_hashes, ["h1", "h2"])

    def test_parallel_sampling_preserves_reasoning_controls(self):
        single = GenerateReqInput(
            text="Hello",
            rid="single",
            sampling_params={"n": 3},
            require_reasoning=True,
            max_thinking_tokens=128,
        )
        single.normalize_batch_and_arguments()

        self.assertEqual(single.rid, ["single_0", "single_1", "single_2"])
        self.assertEqual(
            [single[i].rid for i in range(3)],
            ["single_0", "single_1", "single_2"],
        )
        self.assertTrue(all(single[i].require_reasoning for i in range(3)))
        self.assertEqual(
            [single[i].max_thinking_tokens for i in range(3)],
            [128] * 3,
        )

        batch = GenerateReqInput(
            text=["Hello", "World"],
            rid="batch",
            sampling_params={"n": 2},
        )
        batch.normalize_batch_and_arguments()

        self.assertEqual(batch.rid, ["batch_0", "batch_1", "batch_2", "batch_3"])
        self.assertEqual(
            [batch[i].rid for i in range(4)],
            ["batch_0", "batch_1", "batch_2", "batch_3"],
        )

    def test_generate_rids_stay_unpadded(self):
        # Clients and the Rust server rebuild unpadded `<rid>_<i>` for generate.
        req = GenerateReqInput(text="x", rid="base", sampling_params={"n": 12})
        req.normalize_batch_and_arguments()
        self.assertEqual(req.rid[0], "base_0")
        self.assertEqual(req.rid[11], "base_11")

    def test_audio_data_handling(self):
        """Test handling of audio_data."""
        req = copy.deepcopy(self.base_req)
        req.audio_data = "audio.mp3"  # Single audio

        req.normalize_batch_and_arguments()

        # Should be converted to ["audio.mp3", "audio.mp3"]
        self.assertEqual(len(req.audio_data), 2)
        self.assertEqual(req.audio_data[0], "audio.mp3")
        self.assertEqual(req.audio_data[1], "audio.mp3")

        # Test with list
        req = copy.deepcopy(self.base_req)
        req.audio_data = ["audio1.mp3", "audio2.mp3"]

        req.normalize_batch_and_arguments()

        # Should remain the same
        self.assertEqual(len(req.audio_data), 2)
        self.assertEqual(req.audio_data[0], "audio1.mp3")
        self.assertEqual(req.audio_data[1], "audio2.mp3")

    def test_input_ids_normalization(self):
        """Test normalization of input_ids instead of text."""
        # Test single input_ids
        req = GenerateReqInput(input_ids=[1, 2, 3])
        req.normalize_batch_and_arguments()
        self.assertTrue(req.is_single)
        self.assertEqual(req.batch_size, 1)

        # Test batch input_ids
        req = GenerateReqInput(input_ids=[[1, 2, 3], [4, 5, 6]])
        req.normalize_batch_and_arguments()
        self.assertFalse(req.is_single)
        self.assertEqual(req.batch_size, 2)

        # Test with parallel sampling
        req = GenerateReqInput(
            input_ids=[[1, 2, 3], [4, 5, 6]], sampling_params={"n": 2}
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(len(req.input_ids), 4)  # 2 original * 2 parallel

    def test_input_embeds_normalization(self):
        """Test normalization of input_embeds."""
        # Test single input_embeds
        req = GenerateReqInput(input_embeds=[[0.1, 0.2], [0.3, 0.4]])
        req.normalize_batch_and_arguments()
        self.assertTrue(req.is_single)
        self.assertEqual(req.batch_size, 1)

        # Test batch input_embeds
        req = GenerateReqInput(input_embeds=[[[0.1, 0.2]], [[0.3, 0.4]]])
        req.normalize_batch_and_arguments()
        self.assertFalse(req.is_single)
        self.assertEqual(req.batch_size, 2)

    def test_input_embeds_with_parallel_sampling(self):
        """Test input_embeds normalization with parallel sampling (n > 1)."""
        # Test single input_embeds with parallel sampling
        req = GenerateReqInput(
            input_embeds=[[0.1, 0.2]],  # single embedding vector
            sampling_params={"n": 2},
        )
        req.normalize_batch_and_arguments()

        # Should be converted from single to batch and then expanded
        self.assertFalse(req.is_single)
        self.assertEqual(len(req.input_embeds), 2)
        # Both should be the same input_embeds
        self.assertEqual(req.input_embeds[0], [[0.1, 0.2]])
        self.assertEqual(req.input_embeds[1], [[0.1, 0.2]])

        # Test batch input_embeds with parallel sampling
        req = GenerateReqInput(
            input_embeds=[[[0.1, 0.2]], [[0.3, 0.4]]], sampling_params={"n": 3}
        )
        req.normalize_batch_and_arguments()

        # Should be expanded
        self.assertFalse(req.is_single)
        self.assertEqual(len(req.input_embeds), 6)

        # Check that the expansion is correct
        expected_embeds = [[[0.1, 0.2]], [[0.3, 0.4]]] * 3
        self.assertEqual(req.input_embeds, expected_embeds)

        # Test with different n values per sample (should raise error)
        req = GenerateReqInput(
            input_embeds=[[[0.1, 0.2]], [[0.3, 0.4]]],
            sampling_params=[{"n": 2}, {"n": 3}],
        )
        with self.assertRaises(ValueError):
            req.normalize_batch_and_arguments()

    def test_lora_path_normalization(self):
        """Test normalization of lora_path."""
        # Test single lora_path with batch input
        req = GenerateReqInput(text=["Hello", "World"], lora_path="path/to/lora")

        # Define expected lora_paths before normalization
        expected_lora_paths = ["path/to/lora", "path/to/lora"]

        req.normalize_batch_and_arguments()
        self.assertEqual(req.lora_path, expected_lora_paths)

        # Test list of lora_paths
        req = GenerateReqInput(text=["Hello", "World"], lora_path=["path1", "path2"])

        # Define expected lora_paths before normalization
        expected_lora_paths = ["path1", "path2"]

        req.normalize_batch_and_arguments()
        self.assertEqual(req.lora_path, expected_lora_paths)

        # Test with parallel sampling
        req = GenerateReqInput(
            text=["Hello", "World"],
            lora_path=["path1", "path2"],
            sampling_params={"n": 2},
        )

        # Define expected lora_paths before normalization
        expected_lora_paths = ["path1", "path2"] * 2

        req.normalize_batch_and_arguments()
        self.assertEqual(req.lora_path, expected_lora_paths)

    def test_extra_key_normalization(self):
        """Test normalization of extra_key."""
        # Per-request list
        req = GenerateReqInput(
            text=["Hello", "World"],
            extra_key=["tenant-A", "tenant-B"],
            sampling_params=[{}, {}],
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(req.extra_key, ["tenant-A", "tenant-B"])
        self.assertEqual(req[0].extra_key, "tenant-A")
        self.assertEqual(req[1].extra_key, "tenant-B")

        # Scalar broadcast
        req = GenerateReqInput(
            text=["Hello", "World"],
            extra_key="shared",
            sampling_params=[{}, {}],
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(req.extra_key, ["shared", "shared"])

        # None stays None
        req = GenerateReqInput(text=["Hello", "World"], sampling_params=[{}, {}])
        req.normalize_batch_and_arguments()
        self.assertIsNone(req.extra_key)
        self.assertIsNone(req[0].extra_key)

        # Parallel sampling expansion
        req = GenerateReqInput(
            text=["Hello", "World"],
            extra_key=["tenant-A", "tenant-B"],
            sampling_params={"n": 2},
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(req.extra_key, ["tenant-A", "tenant-B"] * 2)

        # Wrong-length list
        req = GenerateReqInput(
            text=["Hello", "World"],
            extra_key=["only-one"],
            sampling_params=[{}, {}],
        )
        with self.assertRaisesRegex(ValueError, "batch size"):
            req.normalize_batch_and_arguments()

        # Non-batched scalar unchanged
        req = GenerateReqInput(text="Hello", extra_key="solo")
        req.normalize_batch_and_arguments()
        self.assertEqual(req.extra_key, "solo")

    def test_cache_salt_normalization(self):
        req = GenerateReqInput(
            text=["Hello", "World"],
            cache_salt=["tenant-A", ""],
            sampling_params=[{}, {}],
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(req.cache_salt, ["tenant-A", None])
        self.assertEqual(req[0].cache_salt, "tenant-A")
        self.assertIsNone(req[1].cache_salt)

        req = GenerateReqInput(
            text=["Hello", "World"],
            cache_salt="shared",
            sampling_params={"n": 2},
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(req.cache_salt, ["shared", "shared"] * 2)

        req = GenerateReqInput(text="Hello", cache_salt="")
        req.normalize_batch_and_arguments()
        self.assertIsNone(req.cache_salt)

        req = GenerateReqInput(
            text=["Hello", "World"],
            cache_salt=["only-one"],
            sampling_params=[{}, {}],
        )
        with self.assertRaisesRegex(ValueError, "batch size"):
            req.normalize_batch_and_arguments()

    def test_cache_key_normalization_rejects_invalid_types(self):
        for field_name in ("extra_key", "cache_salt"):
            with self.subTest(field_name=field_name, mode="single"):
                req = GenerateReqInput(text="Hello", **{field_name: ["value"]})
                with self.assertRaisesRegex(ValueError, "single request"):
                    req.normalize_batch_and_arguments()

            with self.subTest(field_name=field_name, mode="batch"):
                req = GenerateReqInput(
                    text=["Hello", "World"],
                    sampling_params=[{}, {}],
                    **{field_name: ["value", 1]},
                )
                with self.assertRaisesRegex(ValueError, "should be a string"):
                    req.normalize_batch_and_arguments()

    def test_logprob_parameters_normalization(self):
        """Test normalization of logprob-related parameters."""
        # Test single example
        req = GenerateReqInput(
            text="Hello",
            return_logprob=True,
            logprob_start_len=10,
            top_logprobs_num=5,
            token_ids_logprob=[7, 8, 9],
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(req.return_logprob, True)
        self.assertEqual(req.logprob_start_len, 10)
        self.assertEqual(req.top_logprobs_num, 5)
        self.assertEqual(req.token_ids_logprob, [7, 8, 9])

        # Test batch with scalar values
        req = GenerateReqInput(
            text=["Hello", "World"],
            return_logprob=True,
            logprob_start_len=10,
            top_logprobs_num=5,
            token_ids_logprob=[7, 8, 9],
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(req.return_logprob, [True, True])
        self.assertEqual(req.logprob_start_len, [10, 10])
        self.assertEqual(req.top_logprobs_num, [5, 5])
        self.assertEqual(req.token_ids_logprob, [[7, 8, 9], [7, 8, 9]])

        # Test batch with list values
        req = GenerateReqInput(
            text=["Hello", "World"],
            return_logprob=[True, False],
            logprob_start_len=[10, 5],
            top_logprobs_num=[5, 3],
            token_ids_logprob=[[7, 8, 9], [4, 5, 6]],
            return_hidden_states=[False, True],
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(req.return_logprob, [True, False])
        self.assertEqual(req.logprob_start_len, [10, 5])
        self.assertEqual(req.top_logprobs_num, [5, 3])
        self.assertEqual(req.token_ids_logprob, [[7, 8, 9], [4, 5, 6]])
        self.assertEqual(req.return_hidden_states, [False, True])

    def test_custom_logit_processor_normalization(self):
        """Test normalization of custom_logit_processor."""
        # Test single processor
        req = GenerateReqInput(
            text=["Hello", "World"], custom_logit_processor="serialized_processor"
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(
            req.custom_logit_processor, ["serialized_processor", "serialized_processor"]
        )

        # Test list of processors
        req = GenerateReqInput(
            text=["Hello", "World"], custom_logit_processor=["processor1", "processor2"]
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(req.custom_logit_processor, ["processor1", "processor2"])

    def test_session_params_handling(self):
        """Test handling of session_params."""
        # Test with dict
        req = GenerateReqInput(
            text=["Hello", "World"], session_params={"id": "session1", "offset": 10}
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(req.session_params, {"id": "session1", "offset": 10})

        # Test with list of dicts
        req = GenerateReqInput(
            text=["Hello", "World"],
            session_params=[{"id": "session1"}, {"id": "session2"}],
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(req.session_params, [{"id": "session1"}, {"id": "session2"}])

    def test_session_id_handling(self):
        req = GenerateReqInput(
            text=["Hello", "World"],
            session_id="session1",
            sampling_params={"n": 2},
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(req.session_id, "session1")
        self.assertIsNone(req.session_params)
        self.assertEqual(req[2].session_id, "session1")

        with self.assertRaisesRegex(ValueError, "cannot both be set"):
            GenerateReqInput(
                text="Hello",
                session_id="explicit",
                session_params={"id": "legacy"},
            ).normalize_batch_and_arguments()

    def test_getitem_method(self):
        """Test the __getitem__ method."""
        req = GenerateReqInput(
            text=["Hello", "World"],
            image_data=[["img1.jpg"], ["img2.jpg"]],
            audio_data=["audio1.mp3", "audio2.mp3"],
            sampling_params=[{"temp": 0.7}, {"temp": 0.8}],
            rid=["id1", "id2"],
            return_logprob=[True, False],
            logprob_start_len=[10, 5],
            top_logprobs_num=[5, 3],
            token_ids_logprob=[[7, 8, 9], [4, 5, 6]],
            stream=True,
            log_metrics=True,
            modalities=["image", "image"],
            lora_path=["path1", "path2"],
            custom_logit_processor=["processor1", "processor2"],
            return_hidden_states=[True, "last"],
        )
        req.normalize_batch_and_arguments()

        # Get the first item
        item0 = req[0]
        self.assertEqual(item0.text, "Hello")
        self.assertEqual(item0.image_data, ["img1.jpg"])
        self.assertEqual(item0.audio_data, "audio1.mp3")
        self.assertEqual(item0.sampling_params, {"temp": 0.7})
        self.assertEqual(item0.rid, "id1")
        self.assertEqual(item0.return_logprob, True)
        self.assertEqual(item0.logprob_start_len, 10)
        self.assertEqual(item0.top_logprobs_num, 5)
        self.assertEqual(item0.token_ids_logprob, [7, 8, 9])
        self.assertEqual(item0.stream, True)
        self.assertEqual(item0.log_metrics, True)
        self.assertEqual(item0.modalities, "image")
        self.assertEqual(item0.lora_path, "path1")
        self.assertEqual(item0.custom_logit_processor, "processor1")
        self.assertEqual(item0.return_hidden_states, True)
        self.assertEqual(req[1].return_hidden_states, "last")

    def test_getitem_preserves_return_prompt_token_ids(self):
        """Batch subrequests must keep the prompt-token-id return flag."""
        req = GenerateReqInput(
            input_ids=[[1, 2, 3], [4, 5, 6]],
            sampling_params=[{}, {}],
            rid=["id1", "id2"],
            return_prompt_token_ids=True,
        )
        req.normalize_batch_and_arguments()

        self.assertTrue(req[0].return_prompt_token_ids)
        self.assertTrue(req[1].return_prompt_token_ids)

    def test_regenerate_rid(self):
        """Test the regenerate_rid method."""
        req = GenerateReqInput(text="Hello")
        req.normalize_batch_and_arguments()

        original_rid = req.rid
        new_rid = req.regenerate_rid()

        self.assertNotEqual(original_rid, new_rid)
        self.assertEqual(req.rid, new_rid)

    def test_error_cases(self):
        """Test various error cases."""
        # Test when neither text, input_ids, nor input_embeds is provided
        with self.assertRaises(ValueError):
            req = GenerateReqInput()
            req.normalize_batch_and_arguments()

        # Test when all of text, input_ids, and input_embeds are provided
        with self.assertRaises(ValueError):
            req = GenerateReqInput(
                text="Hello", input_ids=[1, 2, 3], input_embeds=[[0.1, 0.2]]
            )
            req.normalize_batch_and_arguments()

    def test_routed_dp_rank_propagates_to_batch_items(self):
        req = GenerateReqInput(
            text=["Hello", "World"],
            sampling_params=[{}, {}],
            rid=["id1", "id2"],
            routed_dp_rank=3,
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(req[0].routed_dp_rank, 3)
        self.assertEqual(req[1].routed_dp_rank, 3)


class TestGenerateReqInputBodyBinding(CustomTestCase):
    """TypeAdapter matches FastAPI binding; direct dataclass construction skips validation."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.adapter = TypeAdapter(GenerateReqInput)

    def _bind(self, input_embeds):
        return self.adapter.validate_python({"input_embeds": input_embeds})

    def test_input_embeds_preserves_shape_and_coerces_ints(self):
        """Normalization distinguishes single from batch by the bound float type."""
        single = self._bind([[0, 1], [2.5, 3]])
        self.assertEqual(single.input_embeds, [[0.0, 1.0], [2.5, 3.0]])
        self.assertIsInstance(single.input_embeds[0][0], float)

        batch = self._bind([[[0, 1]], [[2, 3.5]]])
        self.assertEqual(batch.input_embeds, [[[0.0, 1.0]], [[2.0, 3.5]]])
        self.assertIsInstance(batch.input_embeds[0][0][0], float)

    def test_input_embeds_rejects_malformed_shapes(self):
        for malformed in ([[0.5], [[1.5]]], [[[0.5]], [1.5]], [1.0, 2.0], "abc"):
            with self.subTest(malformed=malformed), self.assertRaises(ValidationError):
                self._bind(malformed)

    def test_input_embeds_null_binds(self):
        """Optional must wrap the discriminator so null bypasses tag selection."""
        self.assertIsNone(self._bind(None).input_embeds)

    def test_input_embeds_bad_value_collects_one_error(self):
        """A bad value must not collect errors from both union members."""
        for body in ([[0.5, 1.5], [2.5, "x"]], [[[0.5, 1.5]], [[2.5, "x"]]]):
            with self.subTest(body=body):
                with self.assertRaises(ValidationError) as caught:
                    self._bind(body)
                self.assertEqual(caught.exception.error_count(), 1)


class TestKvHintsTransport(CustomTestCase):
    """The kv_hints envelope must survive every hop from HTTP to the scheduler."""

    ENVELOPE = {
        "protocol_version": "0.1",
        "message_id": "msg-1",
        "actions": [
            {
                "action_id": "a-1",
                "action_type": "kv.example",
                "action_version": "1.0",
                # An action payload is opaque to the transport; a consumer that
                # implements the type validates it.
                "payload": {"endpoint": "tcp://10.0.0.2:7000", "hashes": [7]},
            }
        ],
    }

    def test_single_request_decodes_dict_into_typed_envelope(self):
        req = GenerateReqInput(text="Hello", kv_hints=copy.deepcopy(self.ENVELOPE))
        req.normalize_batch_and_arguments()

        self.assertIsInstance(req.kv_hints, KvHintsEnvelope)
        self.assertEqual(req.kv_hints.protocol_version, "0.1")
        (action,) = req.kv_hints.actions
        self.assertIsInstance(action, KvHintAction)
        self.assertEqual(action.action_type, "kv.example")
        self.assertEqual(
            action.payload, {"endpoint": "tcp://10.0.0.2:7000", "hashes": [7]}
        )

    def test_unknown_action_type_is_carried_not_rejected(self):
        """A consumer must be able to ignore a neighboring action it does not
        implement, so the transport cannot reject one."""
        envelope = copy.deepcopy(self.ENVELOPE)
        envelope["actions"].append(
            {
                "action_id": "a-2",
                "action_type": "some.future.action",
                "action_version": "9.9",
                "payload": {"anything": True},
            }
        )
        req = GenerateReqInput(text="Hello", kv_hints=envelope)
        req.normalize_batch_and_arguments()

        self.assertEqual(
            [action.action_type for action in req.kv_hints.actions],
            ["kv.example", "some.future.action"],
        )

    def test_malformed_envelope_is_rejected(self):
        for bad in (
            {"message_id": "msg-1"},  # missing protocol_version
            {"protocol_version": "0.1", "message_id": "msg-1", "actions": [{}]},
            {"protocol_version": 1, "message_id": "msg-1"},
            [{"protocol_version": "0.1", "message_id": "msg-1"}],
        ):
            with self.subTest(bad=bad):
                req = GenerateReqInput(text="Hello", kv_hints=bad)
                with self.assertRaises(ValueError):
                    req.normalize_batch_and_arguments()

    def test_single_envelope_broadcasts_to_every_batch_item(self):
        req = GenerateReqInput(
            text=["Hello", "World"], kv_hints=copy.deepcopy(self.ENVELOPE)
        )
        req.normalize_batch_and_arguments()

        self.assertEqual(
            [req[i].kv_hints.message_id for i in range(2)], ["msg-1", "msg-1"]
        )

    def test_per_item_envelopes_stay_with_their_item(self):
        second = copy.deepcopy(self.ENVELOPE)
        second["message_id"] = "msg-2"
        req = GenerateReqInput(
            text=["Hello", "World"],
            kv_hints=[copy.deepcopy(self.ENVELOPE), second],
        )
        req.normalize_batch_and_arguments()

        self.assertEqual(
            [req[i].kv_hints.message_id for i in range(2)], ["msg-1", "msg-2"]
        )

    def test_per_item_envelopes_may_be_none(self):
        """A router hints only the requests it has a decision for."""
        req = GenerateReqInput(
            text=["Hello", "World"], kv_hints=[None, copy.deepcopy(self.ENVELOPE)]
        )
        req.normalize_batch_and_arguments()

        self.assertIsNone(req[0].kv_hints)
        self.assertEqual(req[1].kv_hints.message_id, "msg-1")

    def test_partial_kv_hints_list_is_rejected(self):
        req = GenerateReqInput(
            text=["Hello", "World"], kv_hints=[copy.deepcopy(self.ENVELOPE)]
        )
        with self.assertRaisesRegex(ValueError, "equal to the batch size"):
            req.normalize_batch_and_arguments()

    def test_parallel_samples_each_carry_the_envelope(self):
        req = GenerateReqInput(
            text=["Hello", "World"],
            kv_hints=copy.deepcopy(self.ENVELOPE),
            sampling_params={"n": 2},
        )
        req.normalize_batch_and_arguments()

        self.assertEqual([req[i].kv_hints.message_id for i in range(4)], ["msg-1"] * 4)

    def test_envelope_survives_the_msgpack_ipc_hop(self):
        """The tokenizer-to-scheduler hop is msgpack, not pickle."""
        tokenized = TokenizedGenerateReqInput(
            input_text="",
            input_ids=array("q", [1, 2]),
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(),
            return_logprob=False,
            logprob_start_len=0,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            kv_hints=decode_kv_hints_envelope(copy.deepcopy(self.ENVELOPE)),
        )
        tokenized.encode_ipc_fields()
        decoded = msgpack_decode(msgpack_encode(tokenized))
        decoded.decode_ipc_fields()

        self.assertEqual(decoded.kv_hints, tokenized.kv_hints)


class TestEmbeddingReqInputGetItem(CustomTestCase):
    """Test EmbeddingReqInput.__getitem__."""

    def test_renormalization_refreshes_cached_sampling_params(self):
        """Cached embeddings must use the batch's current sampling settings."""
        cases = (
            (["Hello", "World"], False),
            ([["query 1", "doc 1"], ["query 2", "doc 2"]], True),
        )
        for text, is_cross_encoder in cases:
            with self.subTest(cross_encoder=is_cross_encoder):
                req = EmbeddingReqInput(
                    text=text,
                    is_cross_encoder_request=is_cross_encoder,
                    sampling_params={"temperature": 0.7},
                )
                req.normalize_batch_and_arguments()
                req[0]
                req.normalize_batch_and_arguments()
                req[0].sampling_params["temperature"] = 0.2
                self.assertEqual(req.sampling_params[0]["temperature"], 0.2)
                self.assertEqual(req[1].sampling_params["temperature"], 0.7)

    def test_embedding_sampling_params_preserve_generation_defaults(self):
        """Embedding normalization must not zero a caller's generation token budget."""
        for text in ("Hello", ["Hello", "World"]):
            shared = {"max_new_tokens": 20, "temperature": 0.7}
            cases = (None, shared)
            if isinstance(text, list):
                cases += ([shared, shared], [shared.copy(), shared.copy()])
            for params in cases:
                params = copy.deepcopy(params)
                with self.subTest(text=text, params=params):
                    original = copy.deepcopy(params)
                    req = EmbeddingReqInput(text=text, sampling_params=params)
                    req.normalize_batch_and_arguments()
                    self.assertEqual(params, original)
                    if req.is_single:
                        self.assertEqual(req.sampling_params["max_new_tokens"], 0)
                    else:
                        self.assertEqual(
                            [
                                req[i].sampling_params["max_new_tokens"]
                                for i in range(2)
                            ],
                            [0, 0],
                        )
                        req[0].sampling_params["temperature"] = 0.2
                        self.assertEqual(
                            req[1].sampling_params.get("temperature"),
                            None if params is None else 0.7,
                        )

    def test_priority_is_preserved(self):
        """Priority must survive the batch split, in both __getitem__ branches."""
        req = EmbeddingReqInput(text=["Hello", "World"], priority=7)
        req.normalize_batch_and_arguments()
        self.assertEqual([req[0].priority, req[1].priority], [7, 7])

        cross_encoder_req = EmbeddingReqInput(
            text=[["query 1", "doc 1"], ["query 2", "doc 2"]],
            is_cross_encoder_request=True,
            priority=3,
        )
        cross_encoder_req.normalize_batch_and_arguments()
        self.assertEqual(
            [cross_encoder_req[0].priority, cross_encoder_req[1].priority], [3, 3]
        )

    def test_lora_identity_survives_batch_split(self):
        """Each embedding subrequest must retain its adapter path and resolved ID."""
        cases = (
            (["Hello", "World"], False),
            (
                [["query 1", "document 1"], ["query 2", "document 2"]],
                True,
            ),
        )
        for text, is_cross_encoder_request in cases:
            with self.subTest(cross_encoder=is_cross_encoder_request):
                req = EmbeddingReqInput(
                    text=text,
                    is_cross_encoder_request=is_cross_encoder_request,
                    lora_path="adapter",
                    lora_id=["id-0", "id-1"],
                )
                req.normalize_batch_and_arguments()

                self.assertEqual(req.lora_path, ["adapter", "adapter"])
                self.assertEqual(
                    [(req[i].lora_path, req[i].lora_id) for i in range(2)],
                    [("adapter", "id-0"), ("adapter", "id-1")],
                )

    def test_lora_path_count_must_match_embedding_batch(self):
        """A partial adapter list must not silently route remaining items to base."""
        req = EmbeddingReqInput(
            text=["first", "second"], lora_path=["only-one-adapter"]
        )
        with self.assertRaisesRegex(ValueError, "must match batch size"):
            req.normalize_batch_and_arguments()

    def test_media_only_flat_list_is_one_request(self):
        """Without text, a flat media list is one request with all items, as in HF."""
        req = EmbeddingReqInput(image_data=["a.jpg", "b.jpg"])
        req.normalize_batch_and_arguments()
        self.assertTrue(req.is_single)
        self.assertEqual(req.image_data, ["a.jpg", "b.jpg"])

    def test_media_only_nested_list_is_a_batch(self):
        """A list of per-request media lists is the explicit batch form."""
        req = EmbeddingReqInput(image_data=[["a.jpg"], ["b.jpg", "c.jpg"]])
        req.normalize_batch_and_arguments()
        self.assertFalse(req.is_single)
        self.assertEqual(
            [req[0].image_data, req[1].image_data], [["a.jpg"], ["b.jpg", "c.jpg"]]
        )

    def test_media_list_pairs_with_text_batch(self):
        """A media list pairs by position; a scalar item broadcasts to every request."""
        req = EmbeddingReqInput(
            text=["t0", "t1"], image_data=["a.jpg", None], audio_data="s.wav"
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(
            [(req[i].image_data, req[i].audio_data) for i in range(2)],
            [("a.jpg", "s.wav"), (None, "s.wav")],
        )

    def test_media_list_length_must_match_batch(self):
        """A short media list must not be re-attached to the remaining requests."""
        req = EmbeddingReqInput(text=["t0", "t1", "t2"], image_data=["a.jpg"])
        with self.assertRaisesRegex(ValueError, "image_data has 1 entries"):
            req.normalize_batch_and_arguments()


class TestEmbeddingReqInputRid(CustomTestCase):
    def test_expanded_rids_are_zero_padded(self):
        # The scheduler aborts by rid prefix, so no sub-rid may prefix another.
        req = EmbeddingReqInput(text=["t"] * 12, rid="base")
        req.normalize_batch_and_arguments()
        self.assertEqual(req.rid[0], "base_00")
        self.assertEqual(req.rid[11], "base_11")
        for a in req.rid:
            for b in req.rid:
                if a != b:
                    self.assertFalse(b.startswith(a), f"{a!r} prefixes {b!r}")

    def test_invalid_base_rid_rejected(self):
        for bad, msg in (
            ("", "non-empty"),
            ("HEALTH_CHECK_1", "reserved prefix"),
        ):
            with self.subTest(rid=bad):
                req = EmbeddingReqInput(text=["a", "b"], rid=bad)
                with self.assertRaisesRegex(ValueError, msg):
                    req.normalize_batch_and_arguments()


if __name__ == "__main__":
    unittest.main()
