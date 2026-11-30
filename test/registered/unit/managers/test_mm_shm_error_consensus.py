import copy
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

register_cpu_ci(est_time=55, suite="base-a-test-cpu")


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


def _receiver() -> SchedulerRequestReceiver:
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
    )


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
