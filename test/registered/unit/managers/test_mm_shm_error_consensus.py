import copy
import dataclasses
import gc
import glob
import pickle
import sys
import unittest
from array import array
from multiprocessing import shared_memory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.distributed
import torch.multiprocessing

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    BatchTokenizedEmbeddingReqInput,
    MMInputsProcessError,
    TokenizedEmbeddingReqInput,
)
from sglang.srt.managers.mm_utils import (  # noqa: E402
    ShmPointerMMData,
    _wrap_shm_or_inline,
    strip_mm_features_for_pp_relay,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.managers.scheduler import (  # noqa: E402
    Scheduler,
    _MultimodalInputProcessingError,
)
from sglang.srt.managers.scheduler_components.request_receiver import (  # noqa: E402
    SchedulerRequestReceiver,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.unlimited_ocr_v2 import (  # noqa: E402
    UnlimitedOCRV2ProcessorOutput,
)
from sglang.srt.runtime_context import get_context  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402

register_cpu_ci(est_time=86, suite="base-a-test-cpu")


class _Handle:
    def __init__(self):
        self.closed = False
        self.unlinked = False

    def close(self):
        self.closed = True

    def unlink(self):
        self.unlinked = True


def _failed_pointer() -> ShmPointerMMData:
    pointer = object.__new__(ShmPointerMMData)
    pointer.shm_name = "missing-vlm-feature"
    pointer.shape = torch.Size([1])
    pointer.dtype = torch.float32
    pointer.precomputed_hash = None
    pointer._shm_handle = None
    pointer.tensor = None
    pointer._materialization_error = "FileNotFoundError: missing feature"
    return pointer


def _successful_pointer() -> ShmPointerMMData:
    return pickle.loads(pickle.dumps(ShmPointerMMData(torch.ones(1))))


def _request(feature, rid: str = "vlm-request") -> TokenizedEmbeddingReqInput:
    return TokenizedEmbeddingReqInput(
        rid=rid,
        input_text="",
        input_ids=array("q", [1]),
        mm_inputs=MultimodalProcessorOutput(
            mm_items=[MultimodalDataItem(modality=Modality.IMAGE, feature=feature)]
        ),
        token_type_ids=None,
        sampling_params=SamplingParams(max_new_tokens=1),
    )


def _receiver(mm_input_validator=None) -> SchedulerRequestReceiver:
    return SchedulerRequestReceiver(
        recv_from_tokenizer=None,
        recv_skipper=None,
        input_blocker=None,
        mm_receiver=None,
        model_config=SimpleNamespace(is_multimodal=True),
        max_recv_per_poll=-1,
        request_retirer=None,
        get_last_batch=lambda: None,
        rust_server_mode=False,
        mm_input_validator=mm_input_validator,
    )


def _gemma4_receiver(*, unified=False):
    from sglang.srt.models.gemma4_mm import Gemma4ForConditionalGeneration
    from sglang.srt.models.gemma4_unified import Gemma4UnifiedForConditionalGeneration

    model_cls = (
        Gemma4UnifiedForConditionalGeneration
        if unified
        else Gemma4ForConditionalGeneration
    )
    hf_config = SimpleNamespace(
        vision_config=SimpleNamespace(
            patch_size=16, model_patch_size=48, pooling_kernel_size=2
        ),
        text_config=SimpleNamespace(hidden_size=4096),
    )
    return _receiver(model_cls.build_mm_input_validator(hf_config))


def _vision_request(width=768, rid="image", *, video=False):
    req = _request(torch.full((1, 4, width), 0.5), rid=rid)
    item = req.mm_inputs.mm_items[0]
    item.modality = Modality.VIDEO if video else Modality.IMAGE
    item.set(
        "video_position_ids" if video else "image_position_ids",
        torch.zeros((1, 4, 2), dtype=torch.int64),
    )
    return req


class TestGemma4InputFailureConsensus(CustomTestCase):
    def _finalize(self, requests):
        with patch(
            "sglang.srt.managers.scheduler_components.request_receiver.get_parallel",
            return_value=SimpleNamespace(attn_dp_enabled=False, tp_size=1),
        ):
            _gemma4_receiver()._finalize_shm_features(requests)

    def test_mixed_requests_reject_bad_pixels_before_vision(self):
        """#26751: grayscale/RGBA patch width must not kill a healthy encoder."""
        from sglang.srt.models.gemma4_vision import Gemma4VisionPatchEmbedder

        projection = Gemma4VisionPatchEmbedder(
            SimpleNamespace(
                patch_size=16,
                hidden_size=8,
                position_embedding_size=16,
            )
        )
        for width in (256, 1024):
            with self.subTest(width=width):
                bad = _vision_request(width, rid="bad")
                good = _vision_request(rid="good")
                with self.assertRaises(RuntimeError):
                    projection._patch_projection(bad.mm_inputs.mm_items[0].feature)
                self._finalize([BatchTokenizedEmbeddingReqInput(batch=[bad, good])])
                self.assertIsInstance(bad.mm_inputs, MMInputsProcessError)
                with self.assertRaises(_MultimodalInputProcessingError):
                    Scheduler._get_multimodal_inputs(
                        object.__new__(Scheduler), bad.mm_inputs
                    )
                pixels = good.mm_inputs.mm_items[0].feature
                torch.testing.assert_close(
                    projection._patch_projection(pixels),
                    torch.zeros(1, 4, 8),
                )

    def test_malformed_positions_and_video_are_request_local(self):
        for positions in (None, torch.zeros(1, 3, 2), torch.zeros(1, 4, 3)):
            for video in (False, True):
                with self.subTest(positions=positions, video=video):
                    bad = _vision_request(video=video)
                    key = "video_position_ids" if video else "image_position_ids"
                    bad.mm_inputs.mm_items[0].set(key, positions)
                    self._finalize([bad])
                    self.assertIsInstance(bad.mm_inputs, MMInputsProcessError)

    def test_positions_must_cover_every_image_in_the_batch(self):
        """Both encoders index positions per image; batch-1 positions crash them."""
        for positions in (torch.zeros(1, 4, 2), torch.zeros(4, 2)):
            for unified in (False, True):
                with self.subTest(positions=tuple(positions.shape), unified=unified):
                    width = 6912 if unified else 768
                    bad = _vision_request(width)
                    bad.mm_inputs.mm_items[0].feature = torch.zeros(2, 4, width)
                    bad.mm_inputs.mm_items[0].set("image_position_ids", positions)
                    with patch(
                        "sglang.srt.managers.scheduler_components.request_receiver.get_parallel",
                        return_value=SimpleNamespace(attn_dp_enabled=False, tp_size=1),
                    ):
                        _gemma4_receiver(unified=unified)._finalize_shm_features([bad])
                    self.assertIsInstance(bad.mm_inputs, MMInputsProcessError)

    def test_patch_count_must_fill_the_pooling_kernel(self):
        """The Gemma 4 pooler raises unless patches are a multiple of k**2."""
        from sglang.srt.models.gemma4_vision import Gemma4VisionPooler

        pooler = Gemma4VisionPooler(SimpleNamespace(hidden_size=8))
        for patches in (2, 6):
            with self.assertRaises((ValueError, ZeroDivisionError)):
                pooler._avg_pool_by_positions(
                    torch.zeros(1, patches, 8),
                    torch.zeros(1, patches, 2),
                    length=patches // 4,
                )
            for video in (False, True):
                with self.subTest(patches=patches, video=video):
                    bad = _vision_request(video=video)
                    key = "video_position_ids" if video else "image_position_ids"
                    bad.mm_inputs.mm_items[0].feature = torch.zeros(1, patches, 768)
                    bad.mm_inputs.mm_items[0].set(key, torch.zeros(1, patches, 2))
                    self._finalize([bad])
                    self.assertIsInstance(bad.mm_inputs, MMInputsProcessError)

    def test_precomputed_and_featureless_inputs_keep_their_paths(self):
        embedded = _vision_request(4096)
        embedded.mm_inputs.mm_items[0].set("image_position_ids", None)
        featureless = _request(None)
        self._finalize([embedded, featureless])
        self.assertIsInstance(embedded.mm_inputs, MultimodalProcessorOutput)
        self.assertIsInstance(featureless.mm_inputs, MultimodalProcessorOutput)

    def test_video_frames_and_nested_images_are_valid(self):
        video = _vision_request(video=True)
        video.mm_inputs.mm_items[0].feature = torch.zeros(1, 2, 4, 768)
        video.mm_inputs.mm_items[0].set("video_position_ids", torch.zeros(1, 2, 4, 2))
        image = _vision_request()
        item = image.mm_inputs.mm_items[0]
        item.feature = [torch.zeros(4, 768), torch.zeros(1, 4, 768)]
        item.set("image_position_ids", [torch.zeros(4, 2), torch.zeros(1, 4, 2)])
        self._finalize([video, image])
        self.assertIsInstance(video.mm_inputs, MultimodalProcessorOutput)
        self.assertIsInstance(image.mm_inputs, MultimodalProcessorOutput)

    def test_rejected_ipc_features_release_each_consumer_without_reconstruction(self):
        from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy
        from sglang.srt.multimodal.transport.cuda_vmm import CudaVmmTensorTransportProxy

        for proxy_type in (CudaIpcTensorTransportProxy, CudaVmmTensorTransportProxy):
            with self.subTest(transport=proxy_type.__name__):
                released = []
                proxy = object.__new__(proxy_type)
                proxy.total_consumer_count = 2
                if proxy_type is CudaVmmTensorTransportProxy:
                    proxy.shape = (1, 4, 256)
                else:
                    proxy.proxy_state = {"ipc_extra": {"recons_shape": (1, 4, 256)}}
                # The physical GPU acknowledgement is the dependency boundary.
                proxy.release_without_reconstruction = lambda count: released.append(
                    count
                )
                req = _vision_request()
                req.mm_inputs.mm_items[0].feature = proxy
                self._finalize([req])
                self.assertIsInstance(req.mm_inputs, MMInputsProcessError)
                self.assertEqual(released, [1])

    def test_unified_checks_merged_patch_width(self):
        """gemma4_unified merges patches: 3 * model_patch_size**2 = 6912."""
        for width, rejected in ((768, True), (6912, False)):
            for video in (False, True):
                with self.subTest(width=width, video=video):
                    req = _vision_request(width, video=video)
                    with patch(
                        "sglang.srt.managers.scheduler_components.request_receiver.get_parallel",
                        return_value=SimpleNamespace(attn_dp_enabled=False, tp_size=1),
                    ):
                        _gemma4_receiver(unified=True)._finalize_shm_features([req])
                    self.assertEqual(
                        isinstance(req.mm_inputs, MMInputsProcessError), rejected
                    )

    def test_validation_without_shm_skips_rank_collectives(self):
        """Every TP rank validates the same broadcast metadata on its own."""
        module = "sglang.srt.managers.scheduler_components.request_receiver"
        parallel = SimpleNamespace(
            attn_dp_enabled=False, tp_size=2, tp_group=SimpleNamespace(cpu_group=None)
        )
        bad, good = _vision_request(256, rid="bad"), _vision_request(rid="good")
        with (
            patch(f"{module}.get_parallel", return_value=parallel),
            patch(f"{module}.barrier") as barrier,
            patch(f"{module}.all_reduce") as all_reduce,
        ):
            _gemma4_receiver()._finalize_shm_features([bad, good])
        barrier.assert_not_called()
        all_reduce.assert_not_called()
        self.assertIsInstance(bad.mm_inputs, MMInputsProcessError)
        self.assertIsInstance(good.mm_inputs, MultimodalProcessorOutput)

    def test_pipeline_relay_preserves_rejection(self):
        bad, good = _vision_request(256), _vision_request()
        good.mm_inputs.mm_items[0].hash = 7
        self._finalize([bad, good])
        relayed = strip_mm_features_for_pp_relay([bad, good])
        self._finalize(relayed)
        self.assertIsInstance(relayed[0].mm_inputs, MMInputsProcessError)
        self.assertIsInstance(relayed[1].mm_inputs, MultimodalProcessorOutput)
        self.assertIsNone(relayed[1].mm_inputs.mm_items[0].feature)


class TestShmStorageOwnership(unittest.TestCase):
    def test_private_mappings_preserve_dtype_pixels_and_views(self):
        for dtype in [torch.uint8, torch.float32, torch.bfloat16]:
            with self.subTest(dtype=dtype):
                source = torch.arange(3 * 13 * 19).to(dtype).reshape(3, 13, 19)
                wire = pickle.dumps(ShmPointerMMData(source))
                first, second = pickle.loads(wire), pickle.loads(wire)
                left, right = first.materialize(), second.materialize()
                self.assertEqual(left.dtype, dtype)
                self.assertTrue(torch.equal(left, source))
                view = right[:, ::2, ::2]
                left.zero_()
                self.assertTrue(torch.equal(right, source))
                del left, right, first, second
                gc.collect()
                self.assertTrue(torch.equal(view, source[:, ::2, ::2]))


class TestInlineFallbackSize(CustomTestCase):
    def test_exhausted_shm_sends_each_view_at_its_logical_size(self):
        """Inline fallback must not pickle the whole batch storage per image."""
        batch = torch.arange(16 * 1024, dtype=torch.float32).reshape(16, 1024)
        compact = torch.ones(1024)
        with patch(
            "sglang.srt.managers.mm_utils.ShmPointerMMData",
            side_effect=OSError("No space left on device"),
        ):
            inline = [_wrap_shm_or_inline(row) for row in batch.unbind(0)]
            self.assertIs(_wrap_shm_or_inline(compact), compact)

        logical_nbytes = 1024 * batch.element_size()
        for row, sent in zip(batch.unbind(0), inline):
            self.assertTrue(torch.equal(sent, row))
            self.assertLess(len(pickle.dumps(sent)), 2 * logical_nbytes)


class TestShmPointerFailureCleanup(CustomTestCase):
    def test_shm_open_failure_is_deferred_until_materialization(self):
        pointer = object.__new__(ShmPointerMMData)
        state = {
            "shm_name": "missing",
            "shape": torch.Size([1]),
            "dtype": torch.float32,
            "precomputed_hash": None,
        }

        with patch(
            "sglang.srt.managers.mm_utils.shared_memory.SharedMemory",
            side_effect=FileNotFoundError("missing"),
        ):
            pointer.__setstate__(state)
            with self.assertRaisesRegex(RuntimeError, "FileNotFoundError"):
                pointer.materialize()

    @unittest.skipUnless(sys.platform == "linux", "requires Linux private mappings")
    def test_mapping_failure_still_releases_the_segment(self):
        pointer = _successful_pointer()
        name, handle = pointer.shm_name, pointer._shm_handle
        with (
            patch(
                "sglang.srt.managers.mm_utils.mmap.mmap",
                side_effect=OSError("map failed"),
            ),
            self.assertRaisesRegex(OSError, "map failed"),
        ):
            pointer.materialize()
        self.assertEqual(handle._fd, -1)
        with self.assertRaises(FileNotFoundError):
            shared_memory.SharedMemory(name=name)


class TestModelSpecificDataShmWrap(CustomTestCase):
    """The opt-in SHM wrap of ``model_specific_data`` (crop tiles).

    The switch is read in the tokenizer process only; the scheduler detects
    pointers by type, so a request wrapped here is always unwrapped there.
    """

    def setUp(self):
        from sglang.srt.managers import mm_utils

        self.mm_utils = mm_utils
        self._saved_default = mm_utils._is_default_tensor_transport
        self._pointers = []
        self.addCleanup(self._restore)
        mm_utils._is_default_tensor_transport = False
        self.enterContext(get_context().override_server_args(skip_tokenizer_init=False))

    def _gate(self, enabled):
        self.enterContext(envs.SGLANG_ENABLE_UOCR_SHM_WRAP_MODEL_DATA.override(enabled))

    def _restore(self):
        self.mm_utils._is_default_tensor_transport = self._saved_default
        for pointer in self._pointers:
            try:
                pointer.close_and_unlink()
            except Exception:
                pass

    def _track(self, item):
        """Release the segments a test wraps, so /dev/shm does not accumulate."""
        for _key, value in list(item.model_specific_data.items()):
            if isinstance(value, ShmPointerMMData):
                self._pointers.append(value)
        return item

    def _item(self, crop_pages=3):
        item = MultimodalDataItem(modality=Modality.IMAGE)
        item.set("feature", torch.zeros(1))
        item.set("images_crop", torch.zeros((crop_pages, 1, 3, 8, 8)))
        return item

    def _req(self, item):
        return TokenizedEmbeddingReqInput(
            rid="r",
            input_text="x",
            input_ids=array("q", [1]),
            mm_inputs=MultimodalProcessorOutput(mm_items=[item]),
            token_type_ids=None,
            sampling_params=MagicMock(),
        )

    def _wrap(self, item, output_cls=None):
        output_cls = output_cls or UnlimitedOCRV2ProcessorOutput
        obj = SimpleNamespace(mm_inputs=output_cls(mm_items=[item]))
        return self.mm_utils.wrap_shm_features(obj)

    def test_wraps_only_large_tensors_when_enabled(self):
        self._gate(True)
        item = self._item()
        item.set("tiny", torch.zeros(16))  # 64 bytes, below the threshold
        tiny = item.model_specific_data["tiny"]
        small = item.model_specific_data["images_crop"]  # 3*3*8*8*4 = 2304 bytes

        self._wrap(item)
        self._track(item)

        self.assertIsInstance(item.model_specific_data["images_crop"], torch.Tensor)
        self.assertIs(item.model_specific_data["tiny"], tiny)
        self.assertEqual(small.shape, item.model_specific_data["images_crop"].shape)

    def test_has_shm_features_sees_the_wrapped_crop(self):
        self._gate(True)
        item = self._item()
        item.set("big", torch.zeros((1024, 1024)))

        self._wrap(item)
        self._track(item)

        self.assertIsInstance(item.model_specific_data["big"], ShmPointerMMData)
        self.assertTrue(self.mm_utils.has_shm_features([self._req(item)]))

    def test_copy_shares_the_dict_so_wrap_must_not_mutate_in_place(self):
        self._gate(True)
        item = self._item()
        item.set("big", torch.zeros((1024, 1024)))
        clone = copy.copy(item)

        self._wrap(item)
        self._wrap(clone)
        self._track(item)
        self._track(clone)

        first = item.model_specific_data["big"]
        second = clone.model_specific_data["big"]
        self.assertIsInstance(first, ShmPointerMMData)
        self.assertIsInstance(second, ShmPointerMMData)
        self.assertNotEqual(
            first.shm_name, second.shm_name, "the two requests share a segment"
        )

    def test_discard_releases_the_crop_segment(self):
        self._gate(True)
        item = self._item()
        item.set("big", torch.zeros((1024, 1024)))
        self._wrap(item)
        pointer = item.model_specific_data["big"]
        handle = _Handle()
        pointer._shm_handle = handle

        self.mm_utils.discard_shm_features(self._req(item))

        self.assertTrue(handle.unlinked)

    def test_placeholder_crop_ships_as_a_shape_only_view(self):
        """A crop-free page publishes no segment and no bulk bytes."""
        self._gate(True)
        item = MultimodalDataItem(modality=Modality.IMAGE)
        item.set("feature", torch.zeros(1))
        item.set("images_crop", torch.zeros((1, 1, 3, 1024, 1024)))
        item.set("has_local_crops", [False])
        before = len(glob.glob("/dev/shm/sgl_shm_mm_*"))

        self._wrap(item)
        self._track(item)
        after = len(glob.glob("/dev/shm/sgl_shm_mm_*"))

        crop = item.model_specific_data["images_crop"]
        self.assertIsInstance(crop, torch.Tensor)
        self.assertNotIsInstance(crop, ShmPointerMMData)
        self.assertEqual(crop.numel(), 1 * 1 * 3 * 1024 * 1024, "shape must survive")
        self.assertLess(crop.untyped_storage().nbytes(), 1024, "must be a small view")
        self.assertEqual(after - before, 1, "only the feature segment is allocated")
        self.assertTrue(bool((crop == 0).all()))

    def test_real_crops_are_not_treated_as_placeholders(self):
        self._gate(True)
        item = MultimodalDataItem(modality=Modality.IMAGE)
        item.set("feature", torch.zeros(1))
        item.set("images_crop", torch.rand((1, 4, 3, 640, 640)))
        item.set("has_local_crops", [True])

        self._wrap(item)
        self._track(item)

        crop = item.model_specific_data["images_crop"]
        self.assertIsInstance(crop, ShmPointerMMData, "real tiles must use a segment")
        self.assertFalse(self.mm_utils._is_placeholder_crop(item))


class TestShmRequestFailureConsensus(CustomTestCase):
    def test_local_materialization_failure_becomes_request_error(self):
        req = _request(_failed_pointer())
        parallel = SimpleNamespace(attn_dp_enabled=False, tp_size=1)

        with (
            patch(
                "sglang.srt.managers.mm_utils._get_is_default_transport",
                return_value=False,
            ),
            patch(
                "sglang.srt.managers.mm_utils.get_serving",
                return_value=SimpleNamespace(skip_tokenizer_init=False),
            ),
            patch(
                "sglang.srt.managers.scheduler_components.request_receiver.get_parallel",
                return_value=parallel,
            ),
        ):
            _receiver()._finalize_shm_features([req])

        self.assertIsInstance(req.mm_inputs, MMInputsProcessError)
        with self.assertRaises(_MultimodalInputProcessingError):
            Scheduler._get_multimodal_inputs(object.__new__(Scheduler), req.mm_inputs)

    def test_peer_failure_rejects_the_local_request(self):
        req = _request(torch.zeros(1))
        parallel = SimpleNamespace(
            attn_dp_enabled=False,
            tp_size=2,
            tp_group=SimpleNamespace(cpu_group=object()),
        )

        def inject_peer_failure(mask, **kwargs):
            mask.fill_(1)

        with (
            patch(
                "sglang.srt.managers.scheduler_components.request_receiver.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.managers.scheduler_components.request_receiver.has_shm_features",
                return_value=True,
            ),
            patch(
                "sglang.srt.managers.scheduler_components.request_receiver.unwrap_shm_features"
            ),
            patch("sglang.srt.managers.scheduler_components.request_receiver.barrier"),
            patch(
                "sglang.srt.managers.scheduler_components.request_receiver.all_reduce",
                side_effect=inject_peer_failure,
            ) as all_reduce,
        ):
            _receiver()._finalize_shm_features([req])

        all_reduce.assert_called_once()
        self.assertIsInstance(req.mm_inputs, MMInputsProcessError)

    def test_batched_requests_only_reject_the_failed_item(self):
        failed_req = _request(torch.zeros(1), rid="failed")
        healthy_req = _request(torch.zeros(1), rid="healthy")
        batch = BatchTokenizedEmbeddingReqInput(batch=[failed_req, healthy_req])
        parallel = SimpleNamespace(attn_dp_enabled=False, tp_size=1)

        def materialize(req):
            if req.rid == "failed":
                raise RuntimeError("bad shared feature")

        with (
            patch(
                "sglang.srt.managers.scheduler_components.request_receiver.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.managers.scheduler_components.request_receiver.has_shm_features",
                return_value=True,
            ),
            patch(
                "sglang.srt.managers.scheduler_components.request_receiver.unwrap_shm_features",
                side_effect=materialize,
            ),
        ):
            _receiver()._finalize_shm_features([batch])

        self.assertIsInstance(failed_req.mm_inputs, MMInputsProcessError)
        self.assertIsInstance(healthy_req.mm_inputs, MultimodalProcessorOutput)


class TestCudaIpcPublicationConsensus(CustomTestCase):
    _MODULE = "sglang.srt.managers.scheduler_components.request_receiver"

    @staticmethod
    def _proxy():
        from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy

        proxy = object.__new__(CudaIpcTensorTransportProxy)
        proxy.total_consumer_count = 1
        proxy.released = 0

        def release(count=1):
            proxy.released += 1

        proxy.release_without_reconstruction = release
        return proxy

    def _finalize(self, requests, *, parallel, local_errors, peer_failures=None):
        """Finalize with a fake publication check and fake peer verdicts."""

        def inject_peer_failures(mask, **kwargs):
            for index, code in (peer_failures or {}).items():
                mask[index] = max(int(mask[index]), code)

        with (
            patch(f"{self._MODULE}.get_parallel", return_value=parallel),
            patch(
                f"{self._MODULE}.confirm_proxy_groups_published",
                return_value=local_errors,
            ) as confirm,
            patch(f"{self._MODULE}.torch.cuda.current_device", return_value=0),
            patch(
                f"{self._MODULE}.all_reduce", side_effect=inject_peer_failures
            ) as all_reduce,
        ):
            _receiver()._finalize_shm_features(requests)
        return confirm, all_reduce

    def test_unpublished_input_is_rejected_by_every_tp_and_cp_rank(self):
        """A CUDA IPC input that never arrives on any rank of the request's TP
        and CP groups must fail it on all of them, through mm_inputs so later
        PP stages abort it too, and one shared check must cover the batch."""
        tp_group, cp_group = object(), object()
        parallel = SimpleNamespace(
            attn_dp_enabled=True,
            attn_tp_size=2,
            attn_tp_group=SimpleNamespace(cpu_group=tp_group),
            attn_cp_size=2,
            attn_cp_group=SimpleNamespace(cpu_group=cp_group),
        )
        local_proxy, peer_proxy, healthy_proxy = (
            self._proxy(),
            self._proxy(),
            self._proxy(),
        )
        local = _request(local_proxy, rid="local-timeout")
        peer = _request(peer_proxy, rid="peer-timeout")
        healthy = _request(healthy_proxy, rid="healthy")

        confirm, all_reduce = self._finalize(
            [BatchTokenizedEmbeddingReqInput(batch=[local, peer, healthy])],
            parallel=parallel,
            local_errors=["timed out", None, None],
            peer_failures={1: 2},
        )

        confirm.assert_called_once_with(
            [[local_proxy], [peer_proxy], [healthy_proxy]], 0
        )
        self.assertEqual(
            [kwargs["group"] for _, kwargs in all_reduce.call_args_list],
            [tp_group, cp_group],
        )
        for req, proxy in ((local, local_proxy), (peer, peer_proxy)):
            self.assertIsInstance(req.mm_inputs, MMInputsProcessError)
            self.assertIn("not published", req.mm_inputs.message)
            self.assertEqual(proxy.released, 1)
        self.assertIsInstance(healthy.mm_inputs, MultimodalProcessorOutput)
        self.assertEqual(healthy_proxy.released, 0)

    def test_unpublished_positional_embed_override_fails_only_its_request(self):
        """Overrides ride CUDA IPC whatever the MM transport, on text models too;
        an unpublished one must fail its request, not the scheduler later, even
        when releasing it fails again the way its open did."""
        from sglang.srt.managers.embed_types import PositionalEmbeds

        proxy = self._proxy()

        def release_fails(count=1):
            proxy.released += 1
            raise RuntimeError("pool handle cannot be opened")

        proxy.release_without_reconstruction = release_fails
        req = _request(None, rid="override")
        req.mm_inputs = None
        req.positional_embed_overrides = PositionalEmbeds(embeds=proxy, positions=[0])
        receiver = dataclasses.replace(
            _receiver(), model_config=SimpleNamespace(is_multimodal=False)
        )
        with (
            patch(
                f"{self._MODULE}.get_parallel",
                return_value=SimpleNamespace(attn_dp_enabled=False, tp_size=1),
            ),
            patch(
                f"{self._MODULE}.confirm_proxy_groups_published",
                return_value=["timed out"],
            ),
            patch(f"{self._MODULE}.torch.cuda.current_device", return_value=0),
        ):
            receiver._finalize_shm_features([req])

        self.assertIsInstance(req.mm_inputs, MMInputsProcessError)
        self.assertIsNone(req.positional_embed_overrides)
        self.assertEqual(proxy.released, 1)
        with self.assertRaises(_MultimodalInputProcessingError):
            Scheduler._get_multimodal_inputs(object.__new__(Scheduler), req.mm_inputs)

    def test_cuda_vmm_proxies_skip_the_ready_word_check(self):
        """VMM proxies subclass the IPC proxy but have no pool ready word;
        a healthy VMM image must not be sent to the IPC publication check."""
        from sglang.srt.multimodal.transport.cuda_vmm import (
            CudaVmmTensorTransportProxy,
        )

        req = _request(object.__new__(CudaVmmTensorTransportProxy), rid="vmm")
        mm_inputs = req.mm_inputs
        with (
            patch(
                f"{self._MODULE}.get_parallel",
                return_value=SimpleNamespace(attn_dp_enabled=False, tp_size=1),
            ),
            patch(f"{self._MODULE}.confirm_proxy_groups_published") as confirm,
        ):
            _receiver()._finalize_shm_features([req])

        confirm.assert_not_called()
        self.assertIs(req.mm_inputs, mm_inputs)


class TestPipelineRelayDropsRawFeatures(unittest.TestCase):
    def test_relay_drops_hashed_pixels_and_keeps_the_first_stage_request(self):
        """Relayed PP requests must not carry raw pixels later stages never use;
        the first stage keeps its features and unhashed items stay hashable downstream."""
        pixels = torch.ones(3, 8, 8, dtype=torch.uint8)
        req = TokenizedEmbeddingReqInput(
            rid="vlm-request",
            input_text="",
            input_ids=array("q", [1]),
            mm_inputs=MultimodalProcessorOutput(
                mm_items=[
                    MultimodalDataItem(modality=Modality.IMAGE, feature=pixels, hash=7),
                    MultimodalDataItem(modality=Modality.IMAGE, feature=pixels),
                ]
            ),
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=1),
        )
        batched_req = _request(pixels, rid="batched")
        batched_req.mm_inputs.mm_items[0].hash = 9

        relayed_req, relayed_batch = strip_mm_features_for_pp_relay(
            [req, BatchTokenizedEmbeddingReqInput(batch=[batched_req])]
        )

        hashed, unhashed = relayed_req.mm_inputs.mm_items
        self.assertIsNone(hashed.feature)
        self.assertEqual(hashed.hash, 7)
        self.assertIs(unhashed.feature, pixels)
        self.assertIsNone(relayed_batch.batch[0].mm_inputs.mm_items[0].feature)
        self.assertIs(req.mm_inputs.mm_items[0].feature, pixels)
        self.assertIs(batched_req.mm_inputs.mm_items[0].feature, pixels)


if __name__ == "__main__":
    unittest.main()
