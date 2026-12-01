import asyncio
import json
import tempfile
import unittest
from array import array
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import torch
import zmq

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.model_config import ModelConfig, ModelImpl
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers import io_struct, mm_utils
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.common import _req_radix_key
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.processors.hash_executor import MultimodalHashExecutor
from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy
from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_TARGET_ARCH = "Glm5NextForConditionalGeneration"
_NEXTN_ARCH = "Glm5NextForConditionalGenerationNextN"
_DRAFT_ARCH = "LlamaForCausalLM"
_PROCESSOR_FINGERPRINT = "sha256:" + "4a" * 32


class MetadataOnlyModel:
    supports_pd_decode_metadata_only_mm_inputs = True


class SubclassOverrideModel(MetadataOnlyModel):
    pass


class PayloadModel:
    pass


class _FakeTransportProxy:
    pass


class _Processor(BaseMultimodalProcessor):
    def __init__(self, outputs):
        self.processor_fingerprint = _PROCESSOR_FINGERPRINT
        self.hash_executor = MultimodalHashExecutor()
        self._outputs = iter(outputs)

    async def process_mm_data_async(self, **kwargs):
        return next(self._outputs)


class TestPDDecodeMMFeatures(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(envs.SGLANG_MM_SKIP_COMPUTE_HASH.override(False))
        self.enterContext(
            patch.dict(
                ModelRegistry.models,
                {
                    _TARGET_ARCH: MetadataOnlyModel,
                    _NEXTN_ARCH: MetadataOnlyModel,
                    _DRAFT_ARCH: PayloadModel,
                    "MllamaForConditionalGeneration": PayloadModel,
                    "TransformersMultiModalForCausalLM": PayloadModel,
                },
            )
        )

    def _dispatch(
        self,
        output,
        *,
        mode="decode",
        architecture=_TARGET_ARCH,
        model_impl=ModelImpl.SGLANG,
        room=23,
        host="prefill",
        backend="mooncake",
        session_id=None,
        need_wait_for_mm_inputs=False,
        second_output=None,
        use_pickle=True,
        **config,
    ):
        manager = TokenizerManager.__new__(TokenizerManager)
        hf_config = SimpleNamespace(architectures=[architecture])
        manager.model_config = SimpleNamespace(
            hf_config=hf_config,
            hf_text_config=hf_config,
            model_impl=model_impl,
            quantization=None,
            is_multimodal=True,
            is_generation=True,
            context_len=128,
            token_id_vocab_size=128,
        )
        outputs = [output] if second_output is None else [output, second_output]
        manager.mm_processor = _Processor(outputs)
        self.addCleanup(manager.mm_processor.hash_executor.shutdown)
        manager.mm_needs_remote_encoder = False
        manager.preferred_sampling_params = None
        manager.sampling_params_class = SamplingParams
        manager.tokenizer = None
        manager.fake_bootstrap_room_counter = 0
        manager._validate_one_request = Mock()
        manager._validate_mm_limits = Mock()
        manager.rid_to_state = {
            rid: SimpleNamespace(time_stats=APIServerReqTimeStats(), abort_sent=False)
            for rid in ("video", "video-unpaired")
        }
        manager.encoder_dispatch_ready = {}
        manager.cuda_vmm_feature_transport = SimpleNamespace(
            prepare_for_dispatch_async=AsyncMock(return_value=[]),
        )
        manager.positional_embeds_transport = SimpleNamespace(
            prepare_for_dispatch=Mock(return_value=[]),
        )
        manager.tokenizer_ipc_name = None

        def make_request(rid, output, room):
            req = io_struct.GenerateReqInput(
                rid=rid,
                input_ids=output.input_ids,
                video_data=["video.mp4"],
                sampling_params={"max_new_tokens": 1},
                bootstrap_room=room,
                bootstrap_host=host,
                session_id=session_id,
                need_wait_for_mm_inputs=need_wait_for_mm_inputs,
            )
            req.normalize_batch_and_arguments()
            return req

        async def send():
            req = await manager._tokenize_one_request(
                make_request("video", output, room)
            )
            if second_output is not None:
                other = await manager._tokenize_one_request(
                    make_request("video-unpaired", second_output, None)
                )
                await manager._send_batch_request([req, other])
            else:
                await manager._send_one_request(req)

        with (
            get_context().override_server_args(
                disaggregation_mode=mode,
                disaggregation_transfer_backend=backend,
                **config,
            ) as manager.server_args,
            envs.SGLANG_MM_PRECOMPUTE_HASH.override(second_output is not None),
            patch.object(io_struct, "_USE_PICKLE_IPC", use_pickle),
            patch.object(mm_utils, "_get_is_default_transport", return_value=False),
            patch.object(
                mm_utils, "_wrap_shm_or_inline", side_effect=lambda tensor, **_: tensor
            ) as allocate_shm,
            zmq.Context() as ctx,
            ctx.socket(zmq.PUSH) as sender,
            ctx.socket(zmq.PULL) as receiver,
        ):
            manager.init_pd_decode_mm_feature_support()
            sender.bind("inproc://pd-decode-mm-test")
            receiver.connect("inproc://pd-decode-mm-test")
            sender.sndtimeo = 1000
            sender.linger = 0
            receiver.rcvtimeo = 1000
            manager.send_to_scheduler = sender
            asyncio.run(send())
            recv = io_struct.sock_recv(receiver)
            if second_output is None:
                recv.unwrap_pickle_fields()
            else:
                for item in recv.batch:
                    item.unwrap_pickle_fields()
        return recv, allocate_shm.call_count

    @staticmethod
    def _output(pixel=0):
        output = MultimodalProcessorOutput(
            input_ids=[1, 10, 10, 11, 2],
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.VIDEO,
                    feature=torch.zeros((8, 8)),
                    offsets=[(1, 2)],
                    model_specific_data={"video_grid_thw": torch.tensor([[2, 1, 1]])},
                ),
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    format=MultimodalInputFormat.PRECOMPUTED_EMBEDDING,
                    precomputed_embeddings=torch.ones((1, 16)),
                    offsets=[(3, 3)],
                    model_specific_data={"image_grid_thw": torch.tensor([[1, 1, 1]])},
                ),
            ],
            mrope_positions=torch.arange(5).repeat(3, 1),
            mrope_position_delta=torch.tensor([[-2]]),
            video_token_id=10,
            im_token_id=11,
        )
        output.mm_items[0].feature[0, 0] = pixel
        return output

    def _reference_mm(self, output):
        processor = _Processor(())
        self.addCleanup(processor.hash_executor.shutdown)
        processor.finalize_cache_identities(output)
        return MultimodalInputs.from_processor_output(output)

    @staticmethod
    def _make_req(input_ids, mm):
        req = Req(
            "video",
            "",
            input_ids,
            SamplingParams(),
            disagg_mode=DisaggregationMode.DECODE,
        )
        # GLM5 Next's pad_input_ids delegates to this shared padding path.
        req.origin_input_ids = mm_utils.pad_mm_tokens(req.origin_input_ids, mm)
        req.extend_image_inputs(mm)
        return req

    def test_decode_sends_metadata_and_preserves_cache_and_mrope(self):
        reference = self._output()
        reference_mm = self._reference_mm(reference)
        with get_context().override_server_args(), get_parallel().override(tp_rank=0):
            reference_req = self._make_req(
                array("q", reference.input_ids), reference_mm
            )
            cache = RadixCache.create_simulated()
            reference_key = _req_radix_key(
                cache, reference_req, reference_req.origin_input_ids
            )
            cache.insert(InsertParams(key=reference_key))

        for pixel in (0, 1):
            with self.subTest(pixel=pixel):
                recv, allocs = self._dispatch(self._output(pixel))
                self.assertEqual(allocs, 0)
                self.assertFalse(mm_utils.has_shm_features([recv]))
                for item in recv.mm_inputs.mm_items:
                    self.assertIsNotNone(item.identity)
                    self.assertIsNotNone(item.pad_value)
                    self.assertEqual(item.processor_fingerprint, _PROCESSOR_FINGERPRINT)
                    self.assertIsNone(item.feature)
                    self.assertIsNone(item.precomputed_embeddings)
                mm = MultimodalInputs.from_processor_output(recv.mm_inputs)
                expected_mm = self._reference_mm(self._output(pixel))
                for item, expected in zip(
                    mm.mm_items, expected_mm.mm_items, strict=True
                ):
                    self.assertTrue(item.is_valid())
                    for attr in (
                        "offsets",
                        "hash",
                        "pad_value",
                        "pad_values",
                        "identity",
                        "modality",
                        "format",
                    ):
                        self.assertEqual(getattr(item, attr), getattr(expected, attr))
                    self.assertEqual(
                        item.model_specific_data.keys(),
                        expected.model_specific_data.keys(),
                    )
                    for name, tensor in item.model_specific_data.items():
                        torch.testing.assert_close(
                            tensor, expected.model_specific_data[name]
                        )
                torch.testing.assert_close(
                    mm.mrope_positions, reference_mm.mrope_positions
                )
                torch.testing.assert_close(
                    mm.mrope_position_delta, reference_mm.mrope_position_delta
                )
                with (
                    get_context().override_server_args(),
                    get_parallel().override(tp_rank=0),
                ):
                    req = self._make_req(recv.input_ids, mm)
                    key = _req_radix_key(cache, req, req.origin_input_ids)
                    match = cache.match_prefix(MatchPrefixParams(key=key))
                    self.assertFalse(req.resumable_by_rebootstrap)
                    if pixel == 0:
                        self.assertEqual(req.cache_salt, reference_req.cache_salt)
                        self.assertEqual(
                            req.origin_input_ids, reference_req.origin_input_ids
                        )
                        self.assertEqual(match.device_prefix_len, len(recv.input_ids))
                    else:
                        self.assertNotEqual(req.cache_salt, reference_req.cache_salt)
                        self.assertEqual(match.device_prefix_len, 0)

                    seq_lens = torch.tensor([len(recv.input_ids) + 1])
                    forward = SimpleNamespace(seq_lens=seq_lens, seq_lens_cpu=seq_lens)
                    ForwardBatch._compute_mrope_positions_decode(
                        forward,
                        SimpleNamespace(device=torch.device("cpu")),
                        SimpleNamespace(multimodal_inputs=[mm]),
                    )
                    torch.testing.assert_close(
                        forward.mrope_positions, torch.full((3, 1), 3)
                    )

    def _assert_retained_payload(self, recv, pixel=0):
        expected = self._output(pixel)
        for item, reference in zip(
            recv.mm_inputs.mm_items, expected.mm_items, strict=True
        ):
            torch.testing.assert_close(item.feature, reference.feature)
            torch.testing.assert_close(
                item.precomputed_embeddings, reference.precomputed_embeddings
            )

    def test_batch_preserves_each_requests_identity_and_payload(self):
        for use_pickle in (True, False):
            with self.subTest(use_pickle=use_pickle):
                recv, _ = self._dispatch(
                    self._output(), second_output=self._output(1), use_pickle=use_pickle
                )
                self.assertEqual(
                    [req.rid for req in recv.batch], ["video", "video-unpaired"]
                )
                for pixel, req in enumerate(recv.batch):
                    reference = self._reference_mm(self._output(pixel))
                    self.assertEqual(
                        [item.identity for item in req.mm_inputs.mm_items],
                        [item.identity for item in reference.mm_items],
                    )
                stripped, retained = recv.batch
                for item in stripped.mm_inputs.mm_items:
                    self.assertIsNone(item.feature)
                    self.assertIsNone(item.precomputed_embeddings)
                self._assert_retained_payload(retained, pixel=1)

    def test_other_requests_keep_their_features(self):
        for options in (
            {"mode": "null"},
            {"mode": "prefill"},
            {"room": None},
            {"room": 0},
            {"host": None},
            {"host": FAKE_BOOTSTRAP_HOST},
            {"backend": "fake"},
            {"session_id": "sess-1"},
            {"need_wait_for_mm_inputs": True},
            {"architecture": "MllamaForConditionalGeneration"},
            {"model_impl": ModelImpl.TRANSFORMERS},
            {"enable_pd_role_switch": True},
            {"language_only": True, "encoder_transfer_backend": "zmq_to_scheduler"},
            {"speculative_algorithm": "STANDALONE"},
        ):
            with self.subTest(**options):
                recv, allocs = self._dispatch(self._output(), **options)
                self.assertEqual(allocs, 2)
                self._assert_retained_payload(recv)

    def test_same_name_model_replacement_keeps_payload(self):
        for replacement in (PayloadModel, SubclassOverrideModel):
            with self.subTest(replacement=replacement.__name__):
                with patch.dict(ModelRegistry.models, {_TARGET_ARCH: replacement}):
                    recv, allocs = self._dispatch(self._output())
                self.assertEqual(allocs, 2)
                self._assert_retained_payload(recv)

    @staticmethod
    def _cuda_ipc_proxy(tensor: torch.Tensor, generation: int = 7):
        raw = tensor.contiguous().view(torch.uint8).reshape(-1)
        return CudaIpcTensorTransportProxy(
            data=raw,
            info_data=tensor,
            pool_ipc_handle=(0, b"pool-handle"),
            pool_byte_offset=0,
            ready_byte_offset=64,
            ack_byte_offset=128,
            generation=generation,
            total_consumer_count=1,
            use_pool_handle_cache=True,
        )

    def test_cuda_ipc_proxy_items_stay_intact_while_cpu_siblings_are_stripped(self):
        expected_mm = self._reference_mm(self._output())

        for prehashed_cpu_fallback in (True, False):
            with self.subTest(prehashed_cpu_fallback=prehashed_cpu_fallback):
                output = self._output()
                leased_item, cpu_sibling = output.mm_items
                leased_item.bind_processor_fingerprint(_PROCESSOR_FINGERPRINT)
                leased_item.set_pad_value()
                if prehashed_cpu_fallback:
                    cpu_sibling.bind_processor_fingerprint(_PROCESSOR_FINGERPRINT)
                    cpu_sibling.set_pad_value()
                leased_item.feature = self._cuda_ipc_proxy(leased_item.feature)

                recv, allocs = self._dispatch(output)

                self.assertEqual(allocs, 0)
                recv_leased, recv_cpu = recv.mm_inputs.mm_items
                self.assertTrue(recv_leased.has_cuda_ipc_proxy())
                self.assertIsInstance(recv_leased.feature, CudaIpcTensorTransportProxy)
                self.assertEqual(recv_leased.feature.generation, 7)
                self.assertEqual(recv_leased.identity, expected_mm.mm_items[0].identity)
                self.assertIsNone(recv_cpu.feature)
                self.assertIsNone(recv_cpu.precomputed_embeddings)
                for attr in ("offsets", "hash", "pad_value", "pad_values", "identity"):
                    self.assertEqual(
                        getattr(recv_cpu, attr), getattr(expected_mm.mm_items[1], attr)
                    )
                torch.testing.assert_close(
                    recv_cpu.model_specific_data["image_grid_thw"],
                    expected_mm.mm_items[1].model_specific_data["image_grid_thw"],
                )
                # Shared item references are replaced rather than cleared in place.
                self.assertIsNotNone(cpu_sibling.precomputed_embeddings)

        # A CUDA IPC proxy stored in model_specific_data also keeps its item intact.
        output = self._output()
        output.mm_items[0].bind_processor_fingerprint(_PROCESSOR_FINGERPRINT)
        output.mm_items[0].set_pad_value()
        output.mm_items[0].model_specific_data["extra_ipc"] = self._cuda_ipc_proxy(
            torch.ones((2, 2))
        )
        recv, allocs = self._dispatch(output)
        self.assertEqual(allocs, 1)
        self.assertIsInstance(
            recv.mm_inputs.mm_items[0].model_specific_data["extra_ipc"],
            CudaIpcTensorTransportProxy,
        )
        torch.testing.assert_close(
            recv.mm_inputs.mm_items[0].feature, self._output().mm_items[0].feature
        )
        self.assertIsNone(recv.mm_inputs.mm_items[1].precomputed_embeddings)
        self.assertEqual(
            recv.mm_inputs.mm_items[1].identity, expected_mm.mm_items[1].identity
        )

    def test_all_cuda_ipc_items_return_output_unchanged(self):
        output = self._output()
        for item in output.mm_items:
            item.bind_processor_fingerprint(_PROCESSOR_FINGERPRINT)
            item.set_pad_value()
        output.mm_items[0].feature = self._cuda_ipc_proxy(output.mm_items[0].feature)
        output.mm_items[1].precomputed_embeddings = self._cuda_ipc_proxy(
            output.mm_items[1].precomputed_embeddings
        )

        prepared_outputs = []
        orig_prepare = TokenizerManager._prepare_mm_features_for_dispatch

        async def record_prepare(manager, obj, mm_inputs):
            prepared = await orig_prepare(manager, obj, mm_inputs)
            prepared_outputs.append(prepared)
            return prepared

        with patch.object(
            TokenizerManager, "_prepare_mm_features_for_dispatch", record_prepare
        ):
            recv, allocs = self._dispatch(output)
        self.assertEqual(len(prepared_outputs), 1)
        self.assertIs(prepared_outputs[0], output)
        self.assertEqual(allocs, 0)
        self.assertIsInstance(
            recv.mm_inputs.mm_items[0].feature, CudaIpcTensorTransportProxy
        )
        self.assertIsInstance(
            recv.mm_inputs.mm_items[1].precomputed_embeddings,
            CudaIpcTensorTransportProxy,
        )

    def test_non_tensor_transport_proxy_keeps_item_and_strips_cpu_sibling(self):
        expected_mm = self._reference_mm(self._output())
        output = self._output()
        output.mm_items[0].feature = _FakeTransportProxy()
        recv, allocs = self._dispatch(output)
        self.assertEqual(allocs, 0)
        self.assertIsInstance(recv.mm_inputs.mm_items[0].feature, _FakeTransportProxy)
        self.assertIsNone(recv.mm_inputs.mm_items[1].precomputed_embeddings)
        self.assertEqual(
            recv.mm_inputs.mm_items[1].identity, expected_mm.mm_items[1].identity
        )

    def test_production_glm5_next_classes_opt_in_directly(self):
        from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
        from sglang.srt.models.glm5_next_nextn import (
            Glm5NextForConditionalGenerationNextN,
        )

        for model_cls in (
            Glm5NextForConditionalGeneration,
            Glm5NextForConditionalGenerationNextN,
        ):
            with self.subTest(model_cls=model_cls.__name__):
                self.assertIs(
                    vars(model_cls).get("supports_pd_decode_metadata_only_mm_inputs"),
                    True,
                )

    def test_statically_disabled_decode_skips_draft_resolution(self):
        for options, env_override in (
            ({"backend": "fake"}, None),
            (
                {"language_only": True, "encoder_transfer_backend": "zmq_to_scheduler"},
                None,
            ),
            ({"enable_pd_role_switch": True}, None),
            ({}, envs.SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE.override("custom_mm_pkg")),
            ({}, envs.SGLANG_MM_BUFFER_SIZE_MB.override(64)),
        ):
            with self.subTest(**options, env_override=env_override is not None):
                with (
                    env_override if env_override is not None else patch.dict({}, {}),
                    patch.object(
                        ModelConfig, "from_server_args", side_effect=AssertionError
                    ) as factory,
                ):
                    recv, allocs = self._dispatch(
                        self._output(), speculative_algorithm="EAGLE", **options
                    )
                self.assertEqual(factory.call_count, 0)
                self.assertEqual(allocs, 2)
                self._assert_retained_payload(recv)

    def _local_draft_args(self):
        model_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        config = {
            "model_type": "llama",
            "architectures": [_TARGET_ARCH],
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_attention_heads": 4,
            "num_hidden_layers": 1,
            "kv_lora_rank": 16,
            "qk_nope_head_dim": 32,
            "qk_rope_head_dim": 16,
        }
        (model_dir / "config.json").write_text(json.dumps(config))
        (model_dir / "draft.json").write_text(
            json.dumps({**config, "architectures": [_DRAFT_ARCH]})
        )
        return {
            "model_path": str(model_dir),
            "speculative_draft_model_path": str(model_dir),
            "revision": "main",
            "speculative_draft_model_revision": "main",
        }

    def test_eagle_uses_nextn_class_for_bundled_draft(self):
        args = dict(self._local_draft_args(), speculative_algorithm="EAGLE")
        recv, allocs = self._dispatch(self._output(), **args)
        self.assertEqual(allocs, 0)
        self.assertIsNone(recv.mm_inputs.mm_items[0].feature)

        for replacement in (PayloadModel, SubclassOverrideModel):
            with self.subTest(replacement=replacement.__name__):
                with patch.dict(ModelRegistry.models, {_NEXTN_ARCH: replacement}):
                    recv, allocs = self._dispatch(self._output(), **args)
                self.assertEqual(allocs, 2)
                self._assert_retained_payload(recv)

    def test_eagle_passes_distinct_draft_path_and_revision(self):
        captured = {}

        def fake_from_server_args(server_args, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                hf_config=SimpleNamespace(architectures=[_NEXTN_ARCH]),
                hf_text_config=SimpleNamespace(architectures=[_NEXTN_ARCH]),
                model_impl=ModelImpl.SGLANG,
                quantization=None,
            )

        with patch.object(
            ModelConfig, "from_server_args", side_effect=fake_from_server_args
        ):
            recv, allocs = self._dispatch(
                self._output(),
                speculative_algorithm="EAGLE",
                model_path="/target-model",
                revision="target-rev",
                speculative_draft_model_path="/draft-model",
                speculative_draft_model_revision="draft-rev",
            )
        self.assertEqual(allocs, 0)
        self.assertIsNone(recv.mm_inputs.mm_items[0].feature)
        self.assertEqual(captured["model_path"], "/draft-model")
        self.assertEqual(captured["model_revision"], "draft-rev")
        self.assertIs(captured["is_draft_model"], True)

    def test_eagle_uses_decrypted_draft_config_at_same_path_and_revision(self):
        for algorithm in ("EAGLE", "EAGLE3"):
            with self.subTest(algorithm=algorithm):
                args = dict(
                    self._local_draft_args(),
                    speculative_algorithm=algorithm,
                    decrypted_draft_config_file="draft.json",
                )
                recv, allocs = self._dispatch(self._output(), **args)
                self.assertEqual(allocs, 2)
                self._assert_retained_payload(recv)

                with patch.dict(ModelRegistry.models, {_DRAFT_ARCH: MetadataOnlyModel}):
                    recv, allocs = self._dispatch(self._output(), **args)
                self.assertEqual(allocs, 0)
                self.assertIsNone(recv.mm_inputs.mm_items[0].feature)

    def test_unresolvable_draft_keeps_payload(self):
        with patch.object(ModelConfig, "from_server_args", side_effect=ValueError):
            recv, allocs = self._dispatch(self._output(), speculative_algorithm="EAGLE")
        self.assertEqual(allocs, 2)
        self._assert_retained_payload(recv)

    def test_only_items_with_identity_and_pad_value_are_stripped(self):
        set_pad_value = MultimodalDataItem.set_pad_value
        for missing_field in ("identity", "pad_value"):
            with self.subTest(missing_field=missing_field):
                output = self._output()
                incomplete = output.mm_items[0]

                def set_incomplete_pad_value(item):
                    set_pad_value(item)
                    if item is incomplete:
                        setattr(item, missing_field, None)

                with patch.object(
                    MultimodalDataItem, "set_pad_value", set_incomplete_pad_value
                ):
                    recv, allocs = self._dispatch(output)

                self.assertEqual(allocs, 1)
                video, image = recv.mm_inputs.mm_items
                self.assertIsNone(getattr(video, missing_field))
                torch.testing.assert_close(
                    video.feature, self._output().mm_items[0].feature
                )
                self.assertIsNotNone(image.identity)
                self.assertIsNotNone(image.pad_value)
                self.assertIsNone(image.precomputed_embeddings)


if __name__ == "__main__":
    unittest.main()
