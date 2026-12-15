"""``RustMmProcessor.wrap_encoded``: the drain-time
wrapping contracts — tensors are zero-copy views over the Rust-owned buffers, and
pad values come from worker-precomputed hashes, since the scheduler loop must
never hash features. Synthetic buffers, so this needs no Rust extension."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import numpy as np

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.rust_server.multimodal import (  # noqa: E402
    RustMmAudioSpec,
    RustMmDeepseekV41Spec,
    RustMmModelDirSpec,
    RustMmNemotronSpec,
    RustMmProcessor,
    RustMmSpec,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

# The input ids each drained request carries.
INPUT_LEN = 7


class TestWrapEncoded(CustomTestCase):
    def setUp(self):
        # feature_dim == 3 * temporal_patch_size * patch_size**2 == 6.
        self.spec = RustMmSpec(
            family="qwen_vl",
            feature_shm=False,
            image_token_id=10,
            patch_size=1,
            merge_size=1,
            temporal_patch_size=2,
            min_pixels=1,
            max_pixels=1 << 30,
            image_mean=(0.0, 0.0, 0.0),
            image_std=(1.0, 1.0, 1.0),
            resample="aten_u8",
            vision_start_token_id=11,
            vision_end_token_id=12,
            video_token_id=13,
        )

    GRIDS = [(1, 2, 2), (1, 1, 1)]
    HASHES = [101, 202]
    OFFSETS = [(2, 5), (8, 8)]

    def transport(self, features):
        """Inline: each item's features ride their own shaped numpy array
        (views of one backing array here, so a write shows through both)."""
        return {
            "mm.feature.0": features[:24].reshape(4, 6),
            "mm.feature.1": features[24:].reshape(1, 6),
        }

    def meta(self):
        """The `mm.meta` sidecar as the Rust worker encodes it."""
        return np.frombuffer(
            msgspec.msgpack.encode(
                {
                    "items": [
                        {
                            "modality": "image",
                            "hash": item_hash,
                            "identity": [item_hash] * 32,
                            "offsets": [list(offset)],
                            "model_specific_data": {},
                            "auxiliary_tensor_names": ["image_grid_thw"],
                        }
                        for item_hash, offset in zip(self.HASHES, self.OFFSETS)
                    ],
                    "token_ids": None,
                    "mrope_delta": -3,
                }
            ),
            dtype=np.uint8,
        )

    def grids(self):
        """Each item's grid as the worker sends it: a [1, 3] int64 aux tensor."""
        return {
            f"mm.aux.{index}.0": np.array([grid], dtype=np.int64)
            for index, grid in enumerate(self.GRIDS)
        }

    def build(self):
        features = np.arange(30, dtype=np.float32)
        buffers = {  # the `mm.*` buffers of one `IngressRequest`
            "mm.mrope": np.arange(30, dtype=np.int64).reshape(3, 10),
            "mm.meta": self.meta(),
            **self.transport(features),
            **self.grids(),
        }
        output = RustMmProcessor.wrap_encoded(self.spec, buffers)
        return output, features

    def test_patch_budget_uses_drained_image_grids(self):
        output, _ = self.build()
        mm = MultimodalInputs.from_processor_output(output)
        self.assertEqual(mm.vit_patch_tokens(), 5)
        self.assertEqual(mm.vit_patch_tokens(8, 9), 1)

    def test_wraps_and_slices_native_buffers(self):
        output, features = self.build()
        self.assertEqual(
            [tuple(item.feature.shape) for item in output.mm_items], [(4, 6), (1, 6)]
        )
        self.assertEqual([item.hash for item in output.mm_items], [101, 202])
        self.assertEqual(
            [item.offsets for item in output.mm_items], [[(2, 5)], [(8, 8)]]
        )
        self.assertEqual(tuple(output.mrope_positions.shape), (3, 10))
        self.assertEqual(output.mrope_position_delta.item(), -3)
        self.assertEqual(
            (output.im_start_id, output.im_token_id, output.im_end_id), (11, 10, 12)
        )
        features[0] = 99
        self.assertEqual(output.mm_items[0].feature[0, 0].item(), 99)

    def test_video_item_matches_the_python_processor_fields(self):
        """A video item reaches the scheduler as Python's own Qwen3-VL item does:
        modality VIDEO, one offset per temporal patch, and `video_grid_thw` as a
        [1, 3] int64 tensor."""
        meta = msgspec.msgpack.decode(self.meta().tobytes())
        meta["items"][0] = {
            "modality": "video",
            "hash": 303,
            "identity": [7] * 32,
            "offsets": [[2, 3], [5, 6]],
            "model_specific_data": {},
            "auxiliary_tensor_names": ["video_grid_thw"],
        }
        buffers = {
            "mm.mrope": np.arange(30, dtype=np.int64).reshape(3, 10),
            "mm.meta": np.frombuffer(msgspec.msgpack.encode(meta), dtype=np.uint8),
            **self.transport(np.arange(30, dtype=np.float32)),
            **self.grids(),
            "mm.aux.0.0": np.array([[2, 1, 2]], dtype=np.int64),
        }
        video = RustMmProcessor.wrap_encoded(self.spec, buffers).mm_items[0]
        self.assertEqual(video.modality, Modality.VIDEO)
        self.assertEqual(video.offsets, [(2, 3), (5, 6)])
        self.assertEqual(list(video.model_specific_data), ["video_grid_thw"])
        grid = video.model_specific_data["video_grid_thw"]
        self.assertEqual((grid.tolist(), str(grid.dtype)), ([[2, 1, 2]], "torch.int64"))


class TestWrapEncodedAudio(CustomTestCase):
    def test_wraps_native_audio_projection_and_positions(self):
        import torch

        feature = np.zeros((1, 128, 2), dtype=np.float32)
        mask = np.array([[1, 0]], dtype=np.int64)
        buffers = {
            "mm.feature.0": feature,
            "mm.aux.0.0": mask,
            "mm.meta": np.frombuffer(
                msgspec.msgpack.encode(
                    {
                        "items": [
                            {
                                "modality": "audio",
                                "hash": 21,
                                "identity": [21] * 32,
                                "offsets": [[2, 3]],
                                "model_specific_data": {},
                                "auxiliary_tensor_names": ["feature_attention_mask"],
                            }
                        ],
                        "token_ids": None,
                        "mrope_delta": 0,
                    }
                ),
                dtype=np.uint8,
            ),
            "mm.mrope": np.tile(np.arange(6, dtype=np.int64), (3, 1)),
        }
        spec = RustMmAudioSpec(
            max_frames=480_000,
            max_bytes=1 << 20,
            audio_start_id=31,
            audio_token_id=32,
            audio_end_id=33,
        )
        output = RustMmProcessor.wrap_encoded(spec, buffers)
        (item,) = output.mm_items
        self.assertEqual(item.modality, Modality.AUDIO)
        self.assertEqual(item.offsets, [(2, 3)])
        self.assertEqual(tuple(item.feature.shape), (1, 128, 2))
        self.assertEqual(tuple(item.feature_attention_mask.shape), (1, 2))
        self.assertEqual(item.feature_attention_mask.dtype, torch.int64)
        mask[0, 0] = 0
        self.assertEqual(item.feature_attention_mask.tolist(), [[0, 0]])
        self.assertEqual(
            (output.audio_start_id, output.audio_token_id, output.audio_end_id),
            (31, 32, 33),
        )
        self.assertEqual(output.mrope_positions.tolist(), [list(range(6))] * 3)
        self.assertEqual(output.mrope_position_delta.item(), 0)


class TestWrapEncodedNemotron(CustomTestCase):
    """A family with bfloat16 features, 1-D positions and no grid: the drain
    views the uint16 bits as bfloat16 and adds the model kwargs
    ``nano_nemotron_vl.py`` sets, from the worker's per-item counts."""

    SPEC = RustMmModelDirSpec(
        family="nemotron_vl",
        feature_shm=False,
        model_path="m",
        revision=None,
        resample="pil",
        image_token_id=18,
        video_token_id=18,
        vision_start_token_id=19,
        vision_end_token_id=20,
        nemotron=RustMmNemotronSpec(
            max_model_len=16384,
            video_target_num_patches=0,
            video_maintain_aspect_ratio=True,
            video_pruning_rate=0.7,
            desired_fps=2,
            max_frames=128,
            token_side_pixels=32,
        ),
    )

    @staticmethod
    def meta(items):
        return np.frombuffer(
            msgspec.msgpack.encode(
                {"items": items, "token_ids": None, "mrope_delta": None}
            ),
            dtype=np.uint8,
        )

    @staticmethod
    def item(modality, offsets, counts):
        return {
            "modality": modality,
            "hash": 5,
            "identity": [5] * 32,
            "offsets": offsets,
            "model_specific_data": counts,
        }

    def test_images_are_dynamic_bfloat16_views(self):
        import torch

        bits = np.array([0x3F80, 0xBF80, 0x4000, 0x0000] * 3, dtype=np.uint16)
        buffers = {
            "input_ids": np.array([19, 18, 18, 20], dtype=np.int64),
            "mm.feature.0": bits.reshape(1, 3, 2, 2),
            "mm.meta": self.meta([self.item("image", [[1, 2]], {})]),
        }
        output = RustMmProcessor.wrap_encoded(self.SPEC, buffers)
        (image,) = output.mm_items
        self.assertEqual(image.feature.dtype, torch.bfloat16)
        self.assertEqual(tuple(image.feature.shape), (1, 3, 2, 2))
        self.assertEqual(image.feature.flatten()[:4].tolist(), [1.0, -1.0, 2.0, 0.0])
        bits[0] = 0x4040
        self.assertEqual(image.feature.flatten()[0].item(), 3.0, "a view, not a copy")
        self.assertEqual(
            image.model_specific_data, {"num_tokens": 2, "is_dynamic": True}
        )
        self.assertEqual(image.offsets, [(1, 2)])
        self.assertIsNone(output.mrope_positions)
        self.assertIsNone(output.mrope_position_delta)
        self.assertEqual(
            (output.im_token_id, output.im_start_id, output.im_end_id), (18, 19, 20)
        )
        self.assertEqual(output.video_token_id, 18)

    @classmethod
    def video(cls, offsets):
        return {
            **cls.item("video", offsets, {}),
            "auxiliary_tensor_names": ["frame_groups", "frames_per_video"],
        }

    def test_video_carries_frames_and_evs_kwargs(self):
        """One item holds the request's videos: ``thw_grids`` has each video's
        frame-group count and the unpruned grid of one 64x96 frame tile (2 x 3
        tokens); ``pre_chunked_input_ids`` the ids."""
        input_ids = np.array([7, 19, 18, 18, 20, 19, 18, 20], dtype=np.int64)
        buffers = {
            "input_ids": input_ids,
            "mm.feature.0": np.zeros((3, 3, 64, 96), dtype=np.uint16),
            "mm.aux.0.0": np.array([1, 1], dtype=np.int64),
            "mm.aux.0.1": np.array([2, 1], dtype=np.int64),
            "mm.meta": self.meta([self.video([[2, 3], [6, 6]])]),
        }
        (video,) = RustMmProcessor.wrap_encoded(self.SPEC, buffers).mm_items
        self.assertEqual(video.modality, Modality.VIDEO)
        self.assertEqual(video.offsets, [(2, 3), (6, 6)])
        self.assertEqual(
            video.model_specific_data,
            {
                "frames_per_video": [2, 1],
                "thw_grids": [(1, 2, 3), (1, 2, 3)],
                "pre_chunked_input_ids": [7, 19, 18, 18, 20, 19, 18, 20],
            },
        )

    def test_shm_stub_takes_the_buffer_dtype(self):
        """A bfloat16 feature parked in shm materializes as bfloat16, not float32."""
        from multiprocessing import shared_memory

        import torch

        bits = np.array([0x3F80, 0xBF80, 0x4000, 0x0000] * 3, dtype=np.uint16)
        segment = shared_memory.SharedMemory(create=True, size=bits.nbytes)
        segment.buf[:] = bits.tobytes()
        segment.close()
        buffer = FakeShmBuffer(segment.name, (1, 3, 2, 2))
        buffer.dtype = "uint16"
        buffers = {
            "input_ids": np.array([19, 18, 20], dtype=np.int64),
            "mm.feature.0": buffer,
            "mm.meta": self.meta([self.item("image", [[1, 1]], {})]),
        }
        (image,) = RustMmProcessor.wrap_encoded(self.SPEC, buffers).mm_items
        tensor = image.feature.materialize()
        self.assertEqual(
            (tensor.dtype, tuple(tensor.shape)), (torch.bfloat16, (1, 3, 2, 2))
        )
        self.assertEqual(tensor.flatten()[:4].tolist(), [1.0, -1.0, 2.0, 0.0])

    def test_video_without_evs_carries_only_frames(self):
        """With EVS off (pruning rate 0), Python sets no EVS key."""
        spec = msgspec.structs.replace(
            self.SPEC,
            nemotron=msgspec.structs.replace(
                self.SPEC.nemotron, video_pruning_rate=0.0
            ),
        )
        buffers = {
            "input_ids": np.array([19, 18, 20], dtype=np.int64),
            "mm.feature.0": np.zeros((2, 3, 64, 64), dtype=np.uint16),
            "mm.aux.0.0": np.array([1], dtype=np.int64),
            "mm.aux.0.1": np.array([2], dtype=np.int64),
            "mm.meta": self.meta([self.video([[1, 1]])]),
        }
        (video,) = RustMmProcessor.wrap_encoded(spec, buffers).mm_items
        self.assertEqual(video.model_specific_data, {"frames_per_video": [2]})


class TestWrapEncodedDeepseekV41(CustomTestCase):
    """An item reaches the scheduler as ``DeepseekV41ImageProcessor``'s does: the
    ViT grid as ``n_vit_h`` / ``n_vit_w``, which the model reads, and only the
    image token."""

    SPEC = RustMmDeepseekV41Spec(
        feature_shm=False,
        image_token_id=7,
        vision_patch_size=1,
        vision_downsample_ratio=1,
        vision_min_pixels=0,
        vision_max_n_token=1024,
        vision_max_wh_ratio=None,
    )

    def test_items_carry_the_vit_grid(self):
        counts = {"n_vit_h": 1, "n_vit_w": 2}
        buffers = {
            "input_ids": np.array([3, 7, 7, 7, 7, 9], dtype=np.int64),
            "mm.feature.0": np.zeros((2, 3, 1, 1), dtype=np.uint16),
            "mm.meta": TestWrapEncodedNemotron.meta(
                [TestWrapEncodedNemotron.item("image", [[1, 4]], counts)]
            ),
        }
        output = RustMmProcessor.wrap_encoded(self.SPEC, buffers)
        (image,) = output.mm_items
        self.assertEqual(image.model_specific_data, {"n_vit_h": 1, "n_vit_w": 2})
        self.assertEqual(
            (
                output.im_token_id,
                output.im_start_id,
                output.im_end_id,
                output.video_token_id,
            ),
            (7, None, None, None),
        )


class TestWrapEncodedModelDirFamilies(CustomTestCase):
    def test_items_reach_the_scheduler_as_the_python_processor_builds_them(self):
        """These families share one drain path: each item keeps its dtype, shape,
        spans and auxiliary tensors, with the spec's token ids and no mrope."""
        import torch

        def dir_spec(family, **token_ids):
            return RustMmModelDirSpec(
                family=family,
                feature_shm=False,
                model_path="m",
                revision=None,
                resample="pil",
                **token_ids,
            )

        item = TestWrapEncodedNemotron.item
        positions = np.array([[[0, 0], [1, 0], [-1, -1]]], dtype=np.int64)
        tile = np.zeros((1, 3, 336, 336), dtype=np.uint16)
        cases = (
            # MuseSpark1xOmniMultimodalProcessor: a float32 [3, H, W] image.
            (
                dir_spec(
                    "muse_spark",
                    image_token_id=200092,
                    video_token_id=200091,
                    vision_start_token_id=200080,
                    vision_end_token_id=200081,
                    audio_token_id=200038,
                    audio_start_id=201463,
                    audio_end_id=201464,
                ),
                [item("image", [[2, 3]], {})],
                {"mm.feature.0": np.arange(12, dtype=np.float32).reshape(3, 2, 2)},
                [(torch.float32, (3, 2, 2), [(2, 3)], {})],
                (200092, 200080, 200081, 200091, 200038, 201463, 201464),
            ),
            # Gemma4SGLangProcessor: gemma4_mm reads the int64 [1, N, 2] positions.
            (
                dir_spec("gemma4", image_token_id=258880, video_token_id=258884),
                [
                    {
                        **item("image", [[5, 6]], {}),
                        "auxiliary_tensor_names": ["image_position_ids"],
                    }
                ],
                {
                    "mm.feature.0": np.zeros((1, 3, 768), dtype=np.float32),
                    "mm.aux.0.0": positions,
                },
                [
                    (
                        torch.float32,
                        (1, 3, 768),
                        [(5, 6)],
                        {"image_position_ids": (torch.int64, positions.tolist())},
                    )
                ],
                (258880, None, None, 258884, None, None, None),
            ),
            # Mllama4ImageProcessor: one bfloat16 item per tile run.
            (
                dir_spec(
                    "llama4",
                    image_token_id=200092,
                    vision_start_token_id=200080,
                    vision_end_token_id=200081,
                ),
                [item("image", [[1, 144]], {}), item("image", [[146, 289]], {})],
                {"mm.feature.0": tile, "mm.feature.1": tile},
                [
                    (torch.bfloat16, (1, 3, 336, 336), [(1, 144)], {}),
                    (torch.bfloat16, (1, 3, 336, 336), [(146, 289)], {}),
                ],
                (200092, 200080, 200081, None, None, None, None),
            ),
        )
        for spec, items, buffers, expected_items, expected_ids in cases:
            with self.subTest(family=spec.family):
                buffers["mm.meta"] = TestWrapEncodedNemotron.meta(items)
                output = RustMmProcessor.wrap_encoded(spec, buffers)
                self.assertEqual(
                    [
                        (
                            wrapped.feature.dtype,
                            tuple(wrapped.feature.shape),
                            wrapped.offsets,
                            {
                                name: (tensor.dtype, tensor.tolist())
                                for name, tensor in wrapped.model_specific_data.items()
                            },
                        )
                        for wrapped in output.mm_items
                    ],
                    expected_items,
                )
                self.assertIsNone(output.mrope_positions)
                self.assertIsNone(output.mrope_position_delta)
                self.assertEqual(
                    (
                        output.im_token_id,
                        output.im_start_id,
                        output.im_end_id,
                        output.video_token_id,
                        output.audio_token_id,
                        output.audio_start_id,
                        output.audio_end_id,
                    ),
                    expected_ids,
                )


class FakeShmBuffer:
    """The Rust extension's ``ShmBuffer`` contract: it owns the unlink until
    ``release()`` hands it to the stubs, or ``discard()`` unlinks now."""

    def __init__(self, name, shape):
        self.name = name
        self.dtype = "float32"
        self.shape = shape
        self.released = False
        self.discarded = False

    def release(self):
        self.released = True

    def discard(self):
        from multiprocessing import shared_memory

        self.discarded = True
        try:
            handle = shared_memory.SharedMemory(name=self.name)
        except FileNotFoundError:
            return
        handle.close()
        handle.unlink()


def ring_words(payload: bytes) -> np.ndarray:
    """The payload as the Rust worker parks it: zero-padded i64 words."""
    words = np.zeros(-(-len(payload) // 8), dtype=np.int64)
    words.view(np.uint8)[: len(payload)] = np.frombuffer(payload, dtype=np.uint8)
    return words


def segment_exists(name) -> bool:
    from multiprocessing import shared_memory

    try:
        handle = shared_memory.SharedMemory(name=name)
    except FileNotFoundError:
        return False
    handle.close()
    return True


class TestWrapEncodedShm(TestWrapEncoded):
    """The shm entry shape (TP>1): features arrive as named POSIX segments, and
    each item becomes a ``ShmPointerMMData`` stub whose ``materialize()`` yields
    that item's slice — and unlinks, taking the cleanup duty exactly once."""

    def setUp(self):
        super().setUp()
        self._segments = []
        self._buffers = []

    def tearDown(self):
        # Defensive: unlink anything a failing test left behind.
        for shm in self._segments:
            try:
                shm.close()
                shm.unlink()
            except FileNotFoundError:
                pass

    def _park(self, features):
        from multiprocessing import shared_memory

        names, row = [], 0
        for t, h, w in self.GRIDS:
            n = t * h * w
            payload = features[row * 6 : (row + n) * 6].tobytes()
            shm = shared_memory.SharedMemory(create=True, size=len(payload))
            shm.buf[:] = payload
            self._segments.append(shm)
            names.append(shm.name)
            row += n
        return names

    def transport(self, features):
        """Shm: the worker placed each item's slice in its own segment; the
        buffer is the `ShmBuffer` stub naming it."""
        self._buffers = [
            FakeShmBuffer(name, (n, 6))
            for name, n in zip(
                self._park(features), [t * h * w for t, h, w in self.GRIDS]
            )
        ]
        return {f"mm.feature.{i}": b for i, b in enumerate(self._buffers)}

    def test_wraps_and_slices_native_buffers(self):
        import torch

        from sglang.srt.managers.mm_utils import ShmPointerMMData

        output, features = self.build()
        for item in output.mm_items:
            self.assertIsInstance(item.feature, ShmPointerMMData)
        # The wrapper never decides ownership: nothing released or discarded
        # here, and the segments are still there for the drain loop to settle.
        self.assertFalse(any(b.released or b.discarded for b in self._buffers))
        self.assertTrue(all(segment_exists(b.name) for b in self._buffers))
        # The stub is a zero-copy view over the segment until materialized.
        self.assertEqual(
            [tuple(item.feature.shape) for item in output.mm_items], [(4, 6), (1, 6)]
        )
        self.assertEqual(
            [item.feature.precomputed_hash for item in output.mm_items], self.HASHES
        )
        tensors = [item.feature.materialize() for item in output.mm_items]
        expected = torch.from_numpy(features).reshape(-1, 6)
        self.assertTrue(torch.equal(tensors[0], expected[:4]))
        self.assertTrue(torch.equal(tensors[1], expected[4:]))
        # materialize() unlinked: the names must be gone.
        from multiprocessing import shared_memory

        for item in output.mm_items:
            with self.assertRaises(FileNotFoundError):
                shared_memory.SharedMemory(name=item.feature.shm_name)

    def test_partial_wrap_failure_closes_stubs_and_decides_nothing(self):
        """Item 1 fails after item 0's stub exists: the stub is closed, and the
        wrapper neither releases nor discards; that is the drain loop's call."""
        features = np.arange(30, dtype=np.float32)
        buffers = {
            "mm.mrope": np.arange(30, dtype=np.int64).reshape(3, 10),
            "mm.meta": self.meta(),
            **self.transport(features),
            **self.grids(),
        }
        del buffers["mm.aux.1.0"]
        with self.assertRaises(KeyError):
            RustMmProcessor.wrap_encoded(self.spec, buffers)
        self.assertFalse(any(b.released or b.discarded for b in self._buffers))


class TestDrainShmOwnership(TestWrapEncodedShm):
    """``RustServer.drain`` must not leak a segment on any rejection path: a
    header that never decodes (the buffers are never looked at) and a request
    whose wrapping fails part-way both end with every segment unlinked and the
    client told. Admitted or rejected, each request counts as received for
    the load snapshot, as the listener counted it as pushed."""

    # Reuse the shm fixture only; the inherited cases already ran above.
    test_wraps_and_slices_native_buffers = None
    test_optional_pad_values_use_precomputed_hashes = None
    test_partial_wrap_failure_closes_stubs_and_decides_nothing = None

    def _server(self, header, buffers):
        from sglang.srt.rust_server.server import RustServer

        errors = []
        fake = SimpleNamespace(
            recv_requests=lambda limit: [
                SimpleNamespace(header=header, buffers=list(buffers.items()))
            ],
            push_error=lambda rid, msg: errors.append((rid, msg)),
        )
        server = RustServer(server=fake, http_port=0, mm_spec=self.spec)
        server._mm_cache_namespace = "sha256:" + "12" * 32
        return server, errors

    @staticmethod
    def _header(rid):
        """A minimal generate header, as the Rust api_server encodes it."""
        from sglang.srt.managers.io_struct import (
            TokenizedGenerateReqInput,
            msgpack_encode,
        )
        from sglang.srt.sampling.sampling_params import SamplingParams

        return msgpack_encode(
            TokenizedGenerateReqInput(
                rid=rid,
                input_text="t",
                input_ids=None,  # rides the `input_ids` buffer, as from Rust
                input_embeds=None,
                mm_inputs=None,
                token_type_ids=None,
                sampling_params=SamplingParams(),
                return_logprob=False,
                logprob_start_len=0,
                top_logprobs_num=0,
                token_ids_logprob=None,
                stream=False,
            )
        )

    def _request_buffers(self):
        features = np.arange(30, dtype=np.float32)
        return {
            "input_ids": np.arange(INPUT_LEN, dtype=np.int64),
            "mm.mrope": np.arange(30, dtype=np.int64).reshape(3, 10),
            "mm.meta": self.meta(),
            **self.transport(features),
            **self.grids(),
        }

    def assert_received_one(self, server):
        self.assertEqual((server.received.reqs, server.received.tokens), (1, INPUT_LEN))

    def test_malformed_header_discards_segments(self):
        server, errors = self._server(b"\xc1", self._request_buffers())
        self.assertEqual(server.drain(8), [])
        self.assert_received_one(server)
        self.assertFalse(any(segment_exists(b.name) for b in self._buffers))
        self.assertFalse(any(b.released for b in self._buffers))

    def test_wrap_failure_rejects_request_and_discards_segments(self):
        buffers = self._request_buffers()
        del buffers["mm.aux.1.0"]
        server, errors = self._server(self._header("r1"), buffers)
        self.assertEqual(server.drain(8), [], "rejected, not handed to the scheduler")
        self.assertEqual([rid for rid, _ in errors], ["r1"])
        self.assert_received_one(server)
        self.assertFalse(any(segment_exists(b.name) for b in self._buffers))
        self.assertFalse(any(b.released for b in self._buffers))

    def test_admitted_request_keeps_segments_for_receivers(self):
        from sglang.srt.managers.mm_utils import ShmPointerMMData

        header = self._header("r2")
        server, errors = self._server(header, self._request_buffers())
        drained = server.drain(8)
        self.assertEqual(errors, [], msg=str(errors))
        (obj,) = drained
        self.assert_received_one(server)
        self.assertTrue(all(b.released for b in self._buffers))
        # Still there until a receiver materializes: nothing unlinked early.
        self.assertTrue(all(segment_exists(b.name) for b in self._buffers))
        for item in obj.mm_inputs.mm_items:
            self.assertIsInstance(item.feature, ShmPointerMMData)
            item.feature.materialize()
        self.assertFalse(any(segment_exists(b.name) for b in self._buffers))

    def test_drain_admits_python_fallback_items_bound_by_their_processor(self):
        """A Python processor binds its own cache fingerprint to each item; the
        drain must admit such an item, not reject it as another processor's."""
        import torch

        from sglang.srt.rust_server.multimodal import PythonMmFallback

        item = MultimodalDataItem(modality=Modality.IMAGE, feature=torch.zeros(2, 3))
        item.set_pad_value()
        item.bind_processor_fingerprint("sha256:" + "ab" * 32)
        payload = PythonMmFallback.wrap(MultimodalProcessorOutput(mm_items=[item]))
        buffers = {
            "input_ids": np.arange(4, dtype=np.int64),
            "mm.feature.0": ring_words(payload),
            "mm.meta": np.frombuffer(msgspec.msgpack.encode({}), dtype=np.uint8),
        }
        server, errors = self._server(self._header("fallback"), buffers)
        server.mm_spec = None
        drained = server.drain(8)
        self.assertEqual(errors, [])
        (obj,) = drained
        self.assertEqual(obj.mm_inputs.mm_items[0].identity, item.identity)

    def test_python_fallback_hashes_items_as_the_python_frontend_does(self):
        """An item the Python processor leaves unhashed must get the identity
        the Python frontend gives it (bind the processor namespace, then hash),
        so caches keyed by identity agree across the two servers."""
        import torch

        from sglang.srt.multimodal.processors.base_processor import (
            BaseMultimodalProcessor,
        )
        from sglang.srt.rust_server.multimodal import PythonMmFallback

        def unhashed_item():
            return MultimodalDataItem(modality=Modality.IMAGE, feature=torch.ones(2, 3))

        class StubProcessor(BaseMultimodalProcessor):
            prefer_tokenized_input = True

            def __init__(self):
                self.processor_fingerprint = "sha256:" + "ab" * 32

            async def process_mm_data_async(self, **kwargs):
                return MultimodalProcessorOutput(mm_items=[unhashed_item()])

        processor = StubProcessor()
        with (
            patch(
                "sglang.srt.managers.multimodal_processor.get_mm_processor",
                return_value=processor,
            ),
            patch("sglang.srt.hf_transformers.common.get_tokenizer_from_processor"),
        ):
            fallback = PythonMmFallback(
                server_args=None,
                model_config=SimpleNamespace(hf_config=None),
                processor=None,
                max_req_input_len=16,
            )
        try:
            _, payload = fallback([1, 2], [b"image"], [], [])
        finally:
            fallback._loop.call_soon_threadsafe(fallback._loop.stop)

        expected = unhashed_item()
        expected.bind_processor_fingerprint(processor.processor_fingerprint)
        expected.set_pad_value()
        output = PythonMmFallback.unwrap({"mm.feature.0": ring_words(payload)})
        self.assertFalse(output.causal_media_prefix)
        (item,) = output.mm_items
        self.assertEqual(item.identity, expected.identity)

    def test_python_fallback_payload_rebuilds_tensors_in_the_ring_buffer(self):
        """The fallback's payload must rebuild every tensor exactly, each a view
        of the ring buffer, so the drain neither copies nor torch-unpickles it."""
        import torch

        from sglang.srt.rust_server.multimodal import PythonMmFallback

        tensors = {
            "feature": torch.randn(5, 6).t(),
            "bf16": torch.randn(3, 2).to(torch.bfloat16),
            "grid": torch.tensor([[1, 4, 6]]),
            "scalar": torch.tensor(7),
            "empty": torch.zeros(0, 3),
        }
        words = ring_words(PythonMmFallback.wrap({**tensors, "array": np.arange(5)}))
        out = PythonMmFallback.unwrap({"mm.feature.0": words})
        ring = range(words.ctypes.data, words.ctypes.data + words.nbytes)
        for name, tensor in tensors.items():
            self.assertEqual(out[name].dtype, tensor.dtype, name)
            self.assertTrue(torch.equal(out[name], tensor), name)
            if tensor.numel():
                self.assertIn(out[name].data_ptr(), ring, name)
        np.testing.assert_array_equal(out["array"], np.arange(5))
        self.assertIn(out["array"].ctypes.data, ring)

    def test_python_fallback_round_trips_unlimited_ocr_v2_output(self):
        import torch

        from sglang.srt.multimodal.processors.unlimited_ocr_v2 import (
            UnlimitedOCRV2ProcessorOutput,
        )
        from sglang.srt.rust_server.multimodal import PythonMmFallback

        item = MultimodalDataItem(modality=Modality.IMAGE, feature=torch.ones(2, 3))
        words = ring_words(
            PythonMmFallback.wrap(UnlimitedOCRV2ProcessorOutput(mm_items=[item]))
        )
        out = PythonMmFallback.unwrap({"mm.feature.0": words})
        self.assertIsInstance(out, MultimodalProcessorOutput)
        self.assertTrue(out.shm_model_specific_data)
        self.assertTrue(torch.equal(out.mm_items[0].feature, item.feature))

    def test_external_wrapper_never_touches_ownership(self):
        """An external package's `_wrap_mm_result` builds stubs from the
        segment names and knows nothing about release/discard. Its segments
        must still be there for the TP receivers after `drain` returns, and
        must be unlinked when its wrapping fails."""
        from sglang.srt.managers.mm_utils import ShmPointerMMData
        from sglang.srt.rust_server.server import RustServer

        class PackageServer(RustServer):
            fail = False

            def _wrap_mm_result(self, buffers):
                if self.fail:
                    raise RuntimeError("package wrapper failed")
                stubs = []
                for i in range(2):
                    b = buffers[f"mm.feature.{i}"]
                    stub = ShmPointerMMData.__new__(ShmPointerMMData)
                    stub.__setstate__(
                        {"shm_name": b.name, "shape": b.shape, "dtype": None}
                    )
                    stubs.append(stub)
                meta = msgspec.msgpack.decode(memoryview(buffers["mm.meta"]))
                return MultimodalProcessorOutput(
                    mm_items=[
                        MultimodalDataItem(
                            modality=Modality.IMAGE,
                            feature=stub,
                            identity=bytes(item["identity"]),
                        )
                        for stub, item in zip(stubs, meta["items"])
                    ]
                )

        for fail in (False, True):
            with self.subTest(fail=fail):
                server, errors = self._server(
                    self._header("pkg"), self._request_buffers()
                )
                server.__class__ = PackageServer
                server.fail = fail
                drained = server.drain(8)
                if fail:
                    self.assertEqual(drained, [])
                    self.assertEqual([rid for rid, _ in errors], ["pkg"])
                    self.assertTrue(all(b.discarded for b in self._buffers))
                    self.assertFalse(any(segment_exists(b.name) for b in self._buffers))
                else:
                    self.assertEqual(len(drained), 1)
                    self.assertTrue(all(b.released for b in self._buffers))
                    self.assertTrue(all(segment_exists(b.name) for b in self._buffers))
                    for item in drained[0].mm_inputs.mm_items:
                        self.assertEqual(
                            item.processor_fingerprint, server._mm_cache_namespace
                        )
                        item.feature.close_and_unlink()
                self._segments, self._buffers = [], []
                self.setUp()


if __name__ == "__main__":
    unittest.main()
