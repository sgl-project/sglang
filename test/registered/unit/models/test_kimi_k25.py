"""CPU coverage for Kimi-K2.5/K2.7 encoder-DP wiring."""

import asyncio
import base64
import contextlib
import functools
import io
import math
import pickle
import tempfile
import threading
import time
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from sglang.srt.configs.kimi_k3 import KimiK3Config, KimiK31Config
from sglang.srt.disaggregation.encoder.preprocessor import EncoderPreprocessor
from sglang.srt.disaggregation.encoder.receiver import (
    EmbeddingData,
    _aggregate_embedding_part,
)
from sglang.srt.disaggregation.encoder.server import _build_mm_aux_data
from sglang.srt.managers.mm_utils import pad_mm_tokens
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.models.kimi_k3 import (
    KimiK3ForConditionalGeneration,
    KimiK31ForConditionalGeneration,
)
from sglang.srt.models.kimi_k25 import (
    mm_projection_auto,
)
from sglang.srt.models.kimi_vl_moonvit import tpool_patch_merger
from sglang.srt.multimodal.cache import (
    MultimodalPreprocessCache,
    resolve_multimodal_item_hash,
    snapshot_media,
)
from sglang.srt.multimodal.encoder_preprocessing import LOCAL_PREPROCESSED_KEY
from sglang.srt.multimodal.kimi_k3_image_processing import (
    DEFERRED_PREPROCESSING_KEY,
    DEFERRED_PREPROCESSING_VERSION,
    FLOAT_PREPROCESSING_VERSION,
    KimiK3DeferredPreprocessing,
    prepare_kimi_k3_encoder_inputs,
    to_chw_uint8,
)
from sglang.srt.multimodal.media_artifacts.kimi_k3 import (
    KimiK3ImagePreprocessArtifact,
    KimiK3PreprocessConfig,
    KimiK3ResizeConfig,
)
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.mm_utils import (
    get_dp_encoder_lb_assignment,
    run_dp_sharded_mrope_vision_model,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    MultimodalSpecialTokens,
)
from sglang.srt.multimodal.processors.hash_executor import MultimodalHashExecutor
from sglang.srt.multimodal.processors.kimi_common import (
    kimi_image_identity,
    unwrap_kimi_images,
)
from sglang.srt.multimodal.processors.kimi_k3 import (
    KimiK3GPUProcessorWrapper,
    KimiK3ImageProcessor,
    _expand_k3_image_prompt_text,
    _expand_k3_image_prompt_token_ids,
    _plan_k3_video,
)
from sglang.srt.multimodal.processors.kimi_k25 import (
    KimiGPUProcessorWrapper,
    KimiK2_5VLImageProcessor,
    _expand_image_token_ids,
    _get_image_dimensions,
    _grid_thw_from_resize_config,
    navit_resize_config,
)
from sglang.srt.multimodal.transport.feature_transport import (
    MultimodalFeatureTransport,
)
from sglang.srt.runtime_context import get_context, get_parallel, publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.serialization import safe_pickle_loads
from sglang.srt.utils.video_decoder import VideoDecoderWrapper
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _MoonViT3dTower:
    device = torch.device("cpu")
    merge_kernel_size = (2, 2)

    def __init__(self):
        self.config = SimpleNamespace(hidden_size=2)
        self.patch_embed = SimpleNamespace(
            proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.float32))
        )
        self.grid_thws = None

    def __call__(self, pixel_values, grid_thws):
        self.grid_thws = grid_thws
        # MoonViT3d returns a list of [tokens, merge_area, hidden] tensors.
        return [pixel_values.reshape(-1, 4, pixel_values.shape[-1])]


class _Projector:
    def __call__(self, image_embeds):
        return image_embeds


def _image_item(feature, grid_thw):
    return MultimodalDataItem(
        modality=Modality.IMAGE,
        offsets=[(0, 1)],
        feature=feature,
        model_specific_data={"image_grid_thw": torch.tensor(grid_thw)},
    )


def test_kimi_expands_one_placeholder_per_image_from_existing_ids():
    # 7 is the placeholder; the two images claim 3 and 2 tokens.
    input_ids = [1, 7, 2, 7, 3]

    expanded = _expand_image_token_ids(
        input_ids, image_token_id=7, image_token_counts=[3, 2]
    )

    assert expanded.tolist() == [[1, 7, 7, 7, 2, 7, 7, 3]]


def test_kimi_expansion_matches_the_base_retokenize_avoidance_rebuild():
    # preserve_processor_input_ids skips the base rebuild, which is only safe
    # while both produce the same sequence. Reference is the original loop.
    def reference(original_ids, counts, placeholder):
        rebuilt, next_image = [], 0
        for token_id in original_ids:
            if token_id == placeholder:
                rebuilt.extend([placeholder] * counts[next_image])
                next_image += 1
            else:
                rebuilt.append(token_id)
        return rebuilt

    rng = np.random.default_rng(0)
    for n_images in (1, 3, 8):
        # Placeholder 7 is below the random range, so only the inserted
        # positions count as placeholders.
        ids = rng.integers(100, 5000, 400).tolist()
        for slot in range(n_images):
            ids.insert(slot * 37 + 5, 7)
        counts = rng.integers(1, 400, n_images).tolist()
        expected = reference(ids, counts, 7)

        assert BaseMultimodalProcessor._expand_input_ids(ids, counts, 7) == expected
        wrapper = _expand_image_token_ids(
            ids, image_token_id=7, image_token_counts=counts
        )
        assert wrapper.flatten().tolist() == expected


def test_kimi_cpu_fallback_keeps_the_request_tokens():
    # preserve_processor_input_ids disables the base rebuild on every path.
    hf_processor = Mock()
    hf_processor.media_processor.media_tokens_calculator = Mock(return_value=3)
    hf_processor.return_value = {"input_ids": torch.tensor([[99, 99, 99]])}

    wrapper = KimiGPUProcessorWrapper.__new__(KimiGPUProcessorWrapper)
    wrapper._hf_processor = hf_processor
    wrapper._image_token = "<|media_pad|>"
    wrapper._image_token_id = 7

    out = wrapper._cpu_call(
        "a<|media_pad|>b", ["img"], original_input_ids=[1, 7, 2], medias=None
    )

    # Not the [99, 99, 99] the HF processor returned.
    assert out["input_ids"].flatten().tolist() == [1, 7, 7, 7, 2]


def test_kimi_cpu_device_runs_the_checkpoint_processor_on_a_gpu_host():
    """A retry with device="cpu" takes the checkpoint processor, with GPU-decoded pixels as PIL."""
    hf_processor = Mock()
    hf_processor.media_processor.media_tokens_calculator = Mock(return_value=3)
    hf_processor.return_value = {"input_ids": torch.tensor([[99, 99, 99]])}
    wrapper = KimiGPUProcessorWrapper.__new__(KimiGPUProcessorWrapper)
    wrapper._hf_processor = hf_processor
    wrapper._image_token = "<|media_pad|>"
    wrapper._image_token_id = 7
    image = torch.arange(3 * 4 * 2, dtype=torch.uint8).reshape(3, 4, 2)

    with (
        patch("sglang.srt.multimodal.processors.kimi_k25.is_cuda", return_value=True),
        patch.object(wrapper, "_gpu_call", side_effect=AssertionError("GPU path")),
    ):
        out = wrapper(
            text=["a<|media_pad|>b"],
            images=[image],
            sglang_original_input_ids=[1, 7, 2],
            device="cpu",
        )

    (media,) = hf_processor.call_args.kwargs["medias"]
    assert isinstance(media["image"], Image.Image)
    assert np.array_equal(np.array(media["image"]), image.permute(1, 2, 0).numpy())
    assert out["input_ids"].flatten().tolist() == [1, 7, 7, 7, 2]


def test_kimi_single_frame_pool_matches_the_temporal_mean():
    torch.manual_seed(0)
    x = torch.randn(1 * 4 * 4, 8)
    grid_thws = torch.tensor([[1, 4, 4]])

    (merged,) = tpool_patch_merger(x, grid_thws)

    # t == 1 skips the mean; it must stay bit-identical to averaging one frame.
    reference = (
        x.view(1, 2, 2, 2, 2, 8).permute(0, 1, 3, 2, 4, 5).contiguous().mean(dim=0)
    )
    assert torch.equal(merged, reference.view(4, 4, 8))


def test_kimi_multi_frame_pool_still_averages_across_frames():
    torch.manual_seed(0)
    x = torch.randn(3 * 4 * 4, 8)
    grid_thws = torch.tensor([[3, 4, 4]])

    (merged,) = tpool_patch_merger(x, grid_thws)

    reference = (
        x.view(3, 2, 2, 2, 2, 8).permute(0, 1, 3, 2, 4, 5).contiguous().mean(dim=0)
    )
    assert merged.shape == (4, 4, 8)
    torch.testing.assert_close(merged, reference.view(4, 4, 8))


class _IdentityProjector(nn.Module):
    """Stands in for K2VLMultiModalProjector, which is never None in production."""

    def __init__(self):
        super().__init__()
        self.seen = None

    def forward(self, x):
        self.seen = x
        return x


def test_kimi_projection_returns_one_flattened_feature_tensor():
    torch.manual_seed(0)
    per_image = [torch.randn(4, 2, 8), torch.randn(6, 2, 8)]

    packed = mm_projection_auto(_IdentityProjector(), per_image)

    assert packed.shape == (20, 8)
    torch.testing.assert_close(packed, torch.cat(per_image, dim=0).reshape(-1, 8))


def test_dp_helper_supports_moonvit3d_packed_embeddings_on_tp1():
    tower = _MoonViT3dTower()
    pixel_values = torch.randn(4, 2)

    # The IPC consumer count asks for the *configured* TP size (matching
    # MmItemMemoryPool.try_to_recycle), so the double publishes one too.
    with (
        get_context().override_server_args(tp_size=1),
        get_parallel().override(tp_size=1, tp_rank=0, attn_tp_size=1, attn_tp_rank=0),
    ):
        output = run_dp_sharded_mrope_vision_model(
            tower, pixel_values, [[1, 2, 2]], rope_type="rope_2d_packed"
        )

    assert torch.equal(output, pixel_values.reshape(1, 4, 2))
    assert torch.equal(tower.grid_thws, torch.tensor([[1, 2, 2]]))


def test_dp_helper_broadcasts_a_single_image_from_its_owner_rank():
    broadcast_src = []

    class _GatherGroup:
        def all_gather(self, tensor, dim):
            raise AssertionError("a single image must not reach the all-gather")

        def broadcast(self, tensor, src):
            broadcast_src.append(src)
            return tensor

    tower = _MoonViT3dTower()
    pixel_values = torch.randn(4, 2)
    parallel = SimpleNamespace(
        attn_tp_size=2,
        attn_tp_rank=0,
        attn_tp_group=_GatherGroup(),
    )

    with patch("sglang.srt.multimodal.mm_utils.get_parallel", return_value=parallel):
        output = run_dp_sharded_mrope_vision_model(
            tower,
            pixel_values,
            [[1, 2, 2]],
            rope_type="rope_2d_packed",
        )

    assert torch.equal(output, pixel_values.reshape(1, 4, 2))
    assert broadcast_src == [0]


class _Tokenizer:
    def encode(self, text, allowed_special=None):
        tokens = {
            "<|media_begin|>image 1536x1024<|media_content|>": [10, 11],
            "<|media_begin|>image 1024x1536<|media_content|>": [12, 13],
            "<|media_begin|>image 84x28<|media_content|>": [10, 11],
            "<|media_begin|>image 28x56<|media_content|>": [12, 13],
            "<|media_end|>": [14],
            "<|media_content|>": [15],
        }
        return tokens.get(text, [])


class _HFProcessor:
    def __init__(self):
        self.tokenizer = _Tokenizer()
        self.image_processor = SimpleNamespace()
        self.media_processor = SimpleNamespace(
            media_proc_cfg={
                "patch_size": 14,
                "merge_kernel_size": 2,
                "in_patch_limit": 16384,
                "patch_limit_on_one_side": 256,
                "fixed_output_tokens": None,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "transparent_bg_config": None,
            }
        )


class _AnySizeTokenizer:
    def encode(self, text, allowed_special=None):
        if text.startswith("<|media_begin|>image "):
            return [10, 11]
        if text == "<|media_end|>":
            return [14]
        if text == "<|media_content|>":
            return [15]
        return []

    def decode(self, token_ids, **kwargs):
        return "".join("<|media_pad|>" if token == 42 else " " for token in token_ids)


def _k3_preprocess_config(
    *, patch_size=14, in_patch_limit=16384
) -> KimiK3PreprocessConfig:
    return KimiK3PreprocessConfig(
        patch_size=patch_size,
        merge_kernel_size=2,
        in_patch_limit=in_patch_limit,
        patch_limit_on_one_side=512,
        fixed_output_tokens=None,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
        transparent_bg_config=None,
    )


class _CheckpointProcessor(_HFProcessor):
    """The checkpoint processor's CPU entry points, recording its image step."""

    def __init__(self):
        super().__init__()
        self.medias = []
        self.preprocess_threads = []
        self.media_processor.media_tokens_calculator = lambda media: 8
        self.media_processor.preprocess = self._preprocess

    def _preprocess(self, medias, return_tensors):
        self.medias.append(medias)
        self.preprocess_threads.append(threading.get_ident())
        return {
            "pixel_values": torch.ones(8, 588),
            "grid_thws": torch.tensor([[1, 2, 4]]),
        }

    def __call__(self, text, medias, **kwargs):
        # As in the checkpoint: the image step, plus the prompt's tokens.
        out = self.media_processor.preprocess(medias, return_tensors="pt")
        return {"input_ids": torch.tensor([[0]]), **out}


def _k3_wrapper():
    hf = _CheckpointProcessor()
    wrapper = KimiK3GPUProcessorWrapper(
        hf,
        image_token="<|media_pad|>",
        image_token_id=99,
        config=_k3_preprocess_config(),
    )
    return wrapper, hf


def test_kimi_k3_gpu_oom_redoes_the_images_on_the_checkpoint_processor():
    """A GPU OOM in K3's own preprocessing (the preprocess-cache path, and
    images in video requests) failed the request; it must redo the batch on
    the checkpoint CPU processor, from host copies of the decoded pixels."""
    wrapper, hf = _k3_wrapper()
    decoded = torch.randint(0, 256, (3, 56, 28), dtype=torch.uint8)
    with (
        patch("sglang.srt.multimodal.processors.kimi_k3.is_cuda", return_value=True),
        patch.object(
            wrapper,
            "_gpu_preprocess",
            side_effect=torch.cuda.OutOfMemoryError("CUDA out of memory"),
        ),
    ):
        features, sizes, _, grids = wrapper.prepare_image_features([decoded])

    ((media,),) = hf.medias
    assert isinstance(media["image"], Image.Image)
    assert np.array_equal(np.asarray(media["image"]), decoded.permute(1, 2, 0).numpy())
    assert sizes == [(28, 56)] and grids == [(1, 2, 4)]
    assert features[0].shape == (8, 588)


def test_kimi_k3_cpu_device_runs_the_checkpoint_processor_on_a_gpu_host():
    """A retry with device="cpu" takes the checkpoint processor, not the GPU path."""
    wrapper, hf = _k3_wrapper()
    with (
        patch("sglang.srt.multimodal.processors.kimi_k3.is_cuda", return_value=True),
        patch.object(wrapper, "_gpu_call", side_effect=AssertionError("GPU path")),
    ):
        out = wrapper(
            text=["a<|media_pad|>b"],
            images=[torch.zeros(3, 56, 28, dtype=torch.uint8)],
            sglang_original_input_ids=[1, 99, 2],
            device="cpu",
        )

    assert len(hf.medias) == 1
    assert out["image_grid_thw"].tolist() == [[1, 2, 4]]


def _kimi_server_args(**overrides):
    defaults = dict(
        model_path="dummy",
        mm_feature_transport="cpu",
        mm_process_config={},
        mm_io_worker_num=1,
        # One worker: preprocessing runs inline on the tokenizer event loop.
        mm_processor_worker_num=1,
        tokenizer_worker_num=1,
    )
    return ServerArgs(**{**defaults, **overrides})


_KIMI_HF_CONFIG = SimpleNamespace(
    media_placeholder_token_id=42,
    to_dict=lambda: {
        "model_type": "kimi_k3",
        "architectures": ["KimiK3ForConditionalGeneration"],
    },
)


class _GpuPreprocessing(Exception):
    pass


@pytest.mark.parametrize(
    "processor_cls, module",
    [(KimiK2_5VLImageProcessor, "kimi_k25"), (KimiK3ImageProcessor, "kimi_k3")],
)
def test_kimi_pil_backend_keeps_gpu_preprocessing(processor_cls, module):
    """Kimi's GPU preprocessing matches the checkpoint processor bit for bit, so
    --image-processor-backend pil must not move it to the slower CPU path."""
    hf = _CheckpointProcessor()
    hf.tokenizer = _AnySizeTokenizer()
    server_args = _kimi_server_args(image_processor_backend="pil")
    publish(server_args, role="tokenizer")
    try:
        processor = processor_cls(
            hf_config=_KIMI_HF_CONFIG,
            server_args=server_args,
            _processor=hf,
            transport_mode=None,
        )
        try:
            with (
                patch(
                    f"sglang.srt.multimodal.processors.{module}.is_cuda",
                    return_value=True,
                ),
                patch(
                    f"sglang.srt.multimodal.processors.{module}._gpu_preprocess_images",
                    side_effect=_GpuPreprocessing,
                ),
                pytest.raises(_GpuPreprocessing),
            ):
                processor.process_mm_data(
                    "a<|media_pad|>b",
                    images=[Image.new("RGB", (28, 56))],
                    sglang_original_input_ids=[1, 42, 2],
                )
        finally:
            processor.shutdown()
    finally:
        reset_context()

    assert hf.medias == []


def test_kimi_k3_cpu_redo_after_a_gpu_oom_runs_off_the_event_loop():
    """With one processor worker, K3 preprocesses on the tokenizer event loop;
    the seconds-long CPU redo after a GPU OOM there stalled every other stream."""
    hf = _CheckpointProcessor()
    hf.tokenizer = _AnySizeTokenizer()
    server_args = _kimi_server_args(mm_preprocess_cache_size_mb=1)
    publish(server_args, role="tokenizer")
    try:
        processor = KimiK3ImageProcessor(
            hf_config=_KIMI_HF_CONFIG,
            server_args=server_args,
            _processor=hf,
            transport_mode=None,
        )
        encoded = io.BytesIO()
        Image.new("RGB", (56, 28)).save(encoded, format="PNG")
        image_data = ImageData(
            url="data:image/png;base64," + base64.b64encode(encoded.getvalue()).decode()
        )
        request = SimpleNamespace(video_data=None, mm_content_hashes=None)
        try:
            with (
                patch(
                    "sglang.srt.multimodal.processors.kimi_k3.is_cuda",
                    return_value=True,
                ),
                patch(
                    "sglang.srt.multimodal.processors.kimi_k3._gpu_preprocess_images",
                    side_effect=torch.cuda.OutOfMemoryError("CUDA out of memory"),
                ),
                # Eager preprocessing, as for transports other than "cpu".
                patch.object(
                    processor, "_should_defer_gpu_preprocessing", return_value=False
                ),
            ):
                output = asyncio.run(
                    processor.process_mm_data_async([image_data], [1, 42, 2], request)
                )
        finally:
            processor.shutdown()
    finally:
        reset_context()

    assert processor.mm_processor_executor is None
    assert len(output.mm_items) == 1
    (redo_thread,) = hf.preprocess_threads
    assert redo_thread != threading.get_ident()


def _png_image_data(width, height, color=(0, 0, 0)):
    encoded = io.BytesIO()
    Image.new("RGB", (width, height), color).save(encoded, format="PNG")
    return ImageData(
        url="data:image/png;base64," + base64.b64encode(encoded.getvalue()).decode()
    )


@contextmanager
def _k3_processor(hf, **server_overrides):
    server_args = _kimi_server_args(**server_overrides)
    publish(server_args, role="tokenizer")
    try:
        processor = KimiK3ImageProcessor(
            hf_config=_KIMI_HF_CONFIG,
            server_args=server_args,
            _processor=hf,
            transport_mode=None,
        )
        try:
            yield processor
        finally:
            processor.shutdown()
    finally:
        reset_context()


_K3_GPU_OOM = patch(
    "sglang.srt.multimodal.processors.kimi_k3._gpu_preprocess_images",
    side_effect=torch.cuda.OutOfMemoryError("CUDA out of memory"),
)
_K3_ON_CUDA = patch(
    "sglang.srt.multimodal.processors.kimi_k3.is_cuda", return_value=True
)


def test_kimi_k3_cpu_redos_after_gpu_ooms_run_one_at_a_time_off_the_io_pool():
    """With one processor worker, concurrent GPU OOMs redid their batches on CPU
    in the IO pool at the same time, past the one-worker limit."""
    hf = _CheckpointProcessor()
    hf.tokenizer = _AnySizeTokenizer()
    redo = hf.media_processor.preprocess
    spans = []

    def slow_redo(medias, return_tensors):
        start = time.monotonic()
        time.sleep(0.2)
        spans.append((threading.current_thread().name, start, time.monotonic()))
        return redo(medias, return_tensors)

    hf.media_processor.preprocess = slow_redo
    request = SimpleNamespace(video_data=None, mm_content_hashes=None)

    async def two_requests(processor):
        return await asyncio.gather(
            *(
                processor.process_mm_data_async(
                    [_png_image_data(56, 28, color)], [1, 42, 2], request
                )
                for color in [(1, 1, 1), (2, 2, 2)]
            )
        )

    with (
        _k3_processor(
            hf, mm_io_worker_num=4, mm_preprocess_cache_size_mb=1
        ) as processor,
        _K3_ON_CUDA,
        _K3_GPU_OOM,
        patch.object(processor, "_should_defer_gpu_preprocessing", return_value=False),
    ):
        outputs = asyncio.run(two_requests(processor))

    assert processor.mm_processor_executor is None
    assert [len(output.mm_items) for output in outputs] == [1, 1]
    (first, second) = sorted(spans, key=lambda span: span[1])
    assert first[2] <= second[1], "CPU redos overlapped"
    assert not any(name.startswith("sglang-mm-io") for name, _, _ in spans)


def test_kimi_k3_gpu_oom_redoes_only_the_eager_images_of_a_batch():
    """After a GPU OOM on the eager images of a cache-miss batch, the CPU redo
    staged and hashed the batch's deferred images a second time."""
    hf = _CheckpointProcessor()
    hf.tokenizer = _AnySizeTokenizer()
    request = SimpleNamespace(video_data=None, mm_content_hashes=None)

    def defer_small(images):
        return _get_image_dimensions(unwrap_kimi_images(images)[0])[0] < 50

    with (
        _k3_processor(hf, mm_preprocess_cache_size_mb=1) as processor,
        _K3_ON_CUDA,
        _K3_GPU_OOM,
        patch.object(
            processor, "_should_defer_gpu_preprocessing", side_effect=defer_small
        ),
        patch(
            "sglang.srt.multimodal.processors.kimi_k3.to_chw_uint8",
            wraps=to_chw_uint8,
        ) as stage,
    ):
        output = asyncio.run(
            processor.process_mm_data_async(
                [_png_image_data(28, 56), _png_image_data(56, 28)],
                [1, 42, 2, 42, 3],
                request,
            )
        )

    assert stage.call_count == 1
    assert len(hf.medias) == 1 and len(hf.medias[0]) == 1
    deferred, eager = output.mm_items
    assert DEFERRED_PREPROCESSING_KEY in deferred.model_specific_data
    assert DEFERRED_PREPROCESSING_KEY not in eager.model_specific_data


def test_kimi_k3_inline_cache_miss_casts_one_image_at_a_time():
    """With one processor worker, an inline cache miss cast every resized image
    before building any artifact, so the GPU held all the cast copies at once.
    Where it fits one at a time, that redid every eager image on the CPU."""
    hf = _CheckpointProcessor()
    hf.tokenizer = _AnySizeTokenizer()
    hf.media_processor.preprocess = lambda medias, return_tensors: {
        "pixel_values": torch.ones(8 * len(medias), 588),
        "grid_thws": torch.tensor([[1, 2, 4]] * len(medias)),
    }
    request = SimpleNamespace(video_data=None, mm_content_hashes=None)
    attempts, on_gpu, cast_on_gpu = [], set(), []
    hash_feature = resolve_multimodal_item_hash

    with (
        _k3_processor(hf, mm_preprocess_cache_size_mb=1) as processor,
        patch.object(processor, "_should_defer_gpu_preprocessing", return_value=False),
    ):
        prepare = processor._processor.prepare_image_features

        def prepare_on_gpu(images, *, allow_gpu=True, retry_on_cpu=True):
            attempts.append(allow_gpu)
            features, *rest = prepare(images, allow_gpu=False)
            if allow_gpu:
                on_gpu.update(id(feature) for feature in features)
            return features, *rest

        def cast(value):
            if id(value) in on_gpu:
                if cast_on_gpu:
                    raise torch.OutOfMemoryError("CUDA out of memory")
                cast_on_gpu.append(value)
            return value.to(torch.bfloat16) if value.dtype == torch.float32 else value

        def hash_then_move_to_host(*, feature, namespace):
            cast_on_gpu.clear()
            return hash_feature(feature=feature, namespace=namespace)

        with (
            patch.object(
                processor._processor,
                "prepare_image_features",
                side_effect=prepare_on_gpu,
            ),
            patch.object(processor, "_cast_pixel_values", side_effect=cast),
            patch(
                "sglang.srt.multimodal.processors.kimi_k3.resolve_multimodal_item_hash",
                side_effect=hash_then_move_to_host,
            ),
        ):
            output = asyncio.run(
                processor.process_mm_data_async(
                    [_png_image_data(56, 28, (1, 1, 1)), _png_image_data(56, 28)],
                    [1, 42, 2, 42, 3],
                    request,
                )
            )

    assert processor.mm_processor_executor is None
    assert attempts == [True]
    assert [item.feature.dtype for item in output.mm_items] == [torch.bfloat16] * 2


def test_kimi_k3_expands_image_placeholders_with_original_dimensions():
    actual = _expand_k3_image_prompt_token_ids(
        [1, 99, 2, 99, 3],
        99,
        [3, 2],
        [(1536, 1024), (1024, 1536)],
        _Tokenizer(),
    )

    assert actual.tolist() == [[1, 10, 11, 99, 99, 99, 14, 2, 12, 13, 99, 99, 14, 3]]


def test_kimi_k3_cpu_prompt_uses_the_same_media_contract():
    actual = _expand_k3_image_prompt_text(
        "before<|media_pad|>between<|media_pad|>after",
        "<|media_pad|>",
        [3, 2],
        [(1536, 1024), (1024, 1536)],
    )

    assert actual == (
        "before<|media_begin|>image 1536x1024<|media_content|>"
        "<|media_pad|><|media_pad|><|media_pad|><|media_end|>between"
        "<|media_begin|>image 1024x1536<|media_content|>"
        "<|media_pad|><|media_pad|><|media_end|>after"
    )


@pytest.mark.parametrize(
    ("config_cls", "model_cls"),
    [
        (KimiK3Config, KimiK3ForConditionalGeneration),
        (KimiK31Config, KimiK31ForConditionalGeneration),
    ],
)
def test_kimi_k3_epd_rebuild_uses_the_same_media_contract(config_cls, model_cls):
    processor = object.__new__(KimiK3ImageProcessor)
    processor.processor_fingerprint = "sha256:" + "ef" * 32
    processor.hf_config = SimpleNamespace(
        vision_config=SimpleNamespace(merge_kernel_size=(2, 2))
    )
    processor.mm_tokens = SimpleNamespace(image_token_id=99)
    processor._tokenizer = _Tokenizer()
    embeddings = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    parts = (embeddings[:3], embeddings[3:])
    sizes = [(84, 28), (28, 56)]
    encoder = object.__new__(EncoderPreprocessor)
    encoder.model_type = config_cls.model_type
    encoder.model_config = SimpleNamespace(hf_config=processor.hf_config)
    encoder.image_processor = _HFProcessor().media_processor
    encoder.vision_config = {}
    encoder.encoder_media_processor_config = model_cls.encoder_media_processor_config
    encoder._model_preprocessor = functools.partial(
        model_cls.preprocess_mm_for_encoder, SimpleNamespace()
    )
    # owner-side image processing stays deferred; no vision weights or GPU needed
    encoder.use_image_processor_gpu = True
    media = {"type": "image", "image": [Image.new("RGB", size) for size in sizes]}
    with (
        patch(
            "sglang.srt.multimodal.kimi_k3_image_processing.is_cuda", return_value=True
        ),
        ThreadPoolExecutor(max_workers=1) as encoder.io_executor,
        ThreadPoolExecutor(max_workers=1) as encoder.preproc_executor,
    ):
        prepared, counts = asyncio.run(
            encoder.process_batch_mm_items([{"mm_items": [media]}], Modality.IMAGE)
        )
    assert counts == [2]
    assert prepared.token_counts == [3, 2]
    part = EmbeddingData(
        req_id="kimi-image-sizes",
        num_parts=1,
        part_idx=0,
        modality=Modality.IMAGE,
        grid_dim=prepared.grid_thw,
        embedding=embeddings,
        **_build_mm_aux_data(prepared.mm_inputs, encoder.model_type),
    )
    header = safe_pickle_loads(pickle.dumps(part.copy_without_embedding()))
    header.embedding = part.embedding
    aggregate = _aggregate_embedding_part(None, header, encoder.model_type)

    output = processor.get_validated_mm_data(
        [1, 99, 2, 99, 3],
        aggregate.get_embedding(is_concat=True),
        **aggregate.get_mm_extra_meta(),
    )

    assert output.input_ids == [
        1,
        10,
        11,
        99,
        99,
        99,
        14,
        2,
        12,
        13,
        99,
        99,
        14,
        3,
    ]
    assert [item.offsets for item in output.mm_items] == [[(3, 5)], [(10, 11)]]
    torch.testing.assert_close(output.mm_items[0].precomputed_embeddings, parts[0])
    torch.testing.assert_close(output.mm_items[1].precomputed_embeddings, parts[1])


def test_kimi_k3_epd_appended_image_keeps_the_kv_prefix():
    """A prefill fed by an EPD encoder must reuse the turns before an appended image.

    The rebuilt prompt carries each embedding's identity in its padding, so the
    request needs no namespace naming its whole media list.
    """
    processor = object.__new__(KimiK3ImageProcessor)
    processor.processor_fingerprint = "sha256:" + "ef" * 32
    processor.hf_config = SimpleNamespace(
        vision_config=SimpleNamespace(merge_kernel_size=(2, 2))
    )
    processor.mm_tokens = SimpleNamespace(image_token_id=99)
    processor._tokenizer = _Tokenizer()
    embeddings = torch.arange(64, dtype=torch.float32).reshape(16, 4)
    grids, sizes = [[1, 4, 8], [1, 4, 8]], [[1536, 1024], [1024, 1536]]

    def prefill_request(prompt, num_images, rows):
        output = processor.get_validated_mm_data(
            prompt,
            {Modality.IMAGE: rows},
            img_grid_thw=torch.tensor(grids[:num_images]),
            original_image_sizes=sizes[:num_images],
        )
        mm_inputs = MultimodalInputs.from_processor_output(output)
        req = Req(
            "epd",
            None,
            pad_mm_tokens(array("q", output.input_ids), mm_inputs),
            SamplingParams(),
            cache_salt="tenant",
        )
        req.extend_image_inputs(mm_inputs)
        return req

    first = prefill_request([1, 99, 2], 1, embeddings[:8])
    appended = prefill_request([1, 99, 2, 99, 3], 2, embeddings)
    replaced = prefill_request([1, 99, 2], 1, embeddings[8:])

    assert first.cache_salt == appended.cache_salt == replaced.cache_salt == "tenant"
    assert appended.origin_input_ids[: len(first.origin_input_ids)] == (
        first.origin_input_ids
    )
    image_start = first.multimodal_inputs.mm_items[0].offsets[0][0]
    assert (
        replaced.origin_input_ids[:image_start] == first.origin_input_ids[:image_start]
    )
    assert replaced.origin_input_ids[image_start] != first.origin_input_ids[image_start]


def _cached_k3_artifact(content_digest, artifact_key, value=1):
    return KimiK3ImagePreprocessArtifact(
        content_digest=content_digest,
        artifact_key=artifact_key,
        feature_hash=123,
        original_size=(1536, 1024),
        resize_config=KimiK3ResizeConfig(
            num_tokens=3,
            new_width=6,
            new_height=2,
            pad_width=0,
            pad_height=0,
        ),
        grid_thw=(1, 2, 6),
        feature=torch.full((12, 2), value, dtype=torch.float32),
    )


def test_kimi_k3_cached_artifact_is_composed_per_prompt():
    processor = object.__new__(KimiK3ImageProcessor)
    processor.mm_tokens = SimpleNamespace(image_token_id=99)
    processor._tokenizer = _Tokenizer()
    processor._feature_transport = MultimodalFeatureTransport(
        "cpu", base_gpu_id=0, skip_mm_pool=True
    )
    artifact = _cached_k3_artifact("sha256:" + "ab" * 32, "sha256:" + "cd" * 32)

    first = processor.compose_request([1, 99, 2], [artifact])
    second = processor.compose_request([3, 4, 99, 5], [artifact])

    assert first.input_ids != second.input_ids
    assert first.mm_items[0].offsets == [(3, 5)]
    assert second.mm_items[0].offsets == [(4, 6)]
    identity = kimi_image_identity(artifact.artifact_key, artifact.grid_thw)
    assert first.mm_items[0].identity == second.mm_items[0].identity == identity
    assert first.mm_items[0].hash == second.mm_items[0].hash
    assert first.mm_items[0].pad_values == second.mm_items[0].pad_values
    torch.testing.assert_close(first.mm_items[0].feature, second.mm_items[0].feature)


@pytest.mark.parametrize("cls", [KimiK2_5VLImageProcessor, KimiK3ImageProcessor])
def test_kimi_rocm_cpu_retry_does_not_reuse_float_identity(cls):
    processor = object.__new__(cls)
    key = "sha256:" + "cd" * 32
    grid = (1, 2, 6)
    item = _image_item(torch.ones(12, 2), [grid])
    with (
        patch("sglang.srt.multimodal.processors.kimi_common.is_hip", return_value=True),
        patch.object(processor, "kimi_content_config_digest", return_value=key),
    ):
        processor.assign_kimi_image_identities([item], [object()])
    assert item.identity == kimi_image_identity(key, grid, checkpoint_retry=True)
    assert item.identity != kimi_image_identity(key, grid)


def test_kimi_k3_rocm_cpu_retry_is_transient():
    hf = _CheckpointProcessor()
    hf.tokenizer = _AnySizeTokenizer()
    with (
        _k3_processor(hf, mm_preprocess_cache_size_mb=1) as processor,
        patch("sglang.srt.multimodal.processors.kimi_k3.is_hip", return_value=True),
        patch.object(processor, "_should_defer_gpu_preprocessing", return_value=False),
        patch.object(
            processor._processor,
            "_gpu_preprocess",
            side_effect=torch.cuda.OutOfMemoryError("CUDA out of memory"),
        ) as resize,
    ):
        image = _png_image_data(56, 28)
        for _ in range(2):
            (artifact,) = asyncio.run(processor.prepare_media_artifacts([image]))
            assert artifact.cache_value() is None
            output = processor.compose_request([1, 42, 2], [artifact])
            assert output.mm_items[0].identity == kimi_image_identity(
                artifact.artifact_key, artifact.grid_thw, checkpoint_retry=True
            )
        assert resize.call_count == 2


def test_kimi_k3_normal_cache_path_connects_real_producer_to_model_consumer():
    hf_processor = _HFProcessor()
    hf_processor.tokenizer = _AnySizeTokenizer()
    hf_config = SimpleNamespace(
        media_placeholder_token_id=42,
        to_dict=lambda: {
            "model_type": "kimi_k3",
            "architectures": ["KimiK3ForConditionalGeneration"],
        },
    )
    server_args = ServerArgs(
        model_path="dummy",
        mm_feature_transport="cpu",
        mm_process_config={},
        mm_io_worker_num=1,
        mm_processor_worker_num=0,
        tokenizer_worker_num=1,
        mm_preprocess_cache_size_mb=1,
    )
    publish(server_args, role="tokenizer")
    try:
        processor = KimiK3ImageProcessor(
            hf_config=hf_config,
            server_args=server_args,
            _processor=hf_processor,
            transport_mode=None,
        )
        image = Image.new("RGB", (28, 28), color=(1, 2, 3))
        encoded_image = io.BytesIO()
        image.save(encoded_image, format="PNG")
        image_data = ImageData(
            url="data:image/png;base64,"
            + base64.b64encode(encoded_image.getvalue()).decode()
        )
        request = SimpleNamespace(video_data=None, mm_content_hashes=None)

        class _Tower(nn.Module):
            device = torch.device("cpu")
            patch_size = 14

            def __init__(self):
                super().__init__()
                self.patch_embed = SimpleNamespace(
                    proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.float32))
                )

            def forward(self, pixel_values, _grid_thws):
                return pixel_values

        model = KimiK3ForConditionalGeneration.__new__(KimiK3ForConditionalGeneration)
        nn.Module.__init__(model)
        model.use_data_parallel = False
        model.vision_tower = _Tower()
        model.mm_projector = _Projector()

        try:
            with (
                patch(
                    "sglang.srt.multimodal.processors.kimi_k3.is_cuda",
                    return_value=True,
                ),
                patch.object(
                    processor,
                    "_run_preprocess_and_build_artifact_batch",
                    wraps=processor._run_preprocess_and_build_artifact_batch,
                ) as prepare_artifacts,
            ):
                cold = asyncio.run(
                    processor.process_mm_data_async([image_data], [1, 42, 2], request)
                )
                hot = asyncio.run(
                    processor.process_mm_data_async([image_data], [3, 42, 4], request)
                )
            cold_items = pickle.loads(pickle.dumps(cold.mm_items))
            hot_items = pickle.loads(pickle.dumps(hot.mm_items))

            with (
                get_parallel().override(tp_size=1),
                patch(
                    "sglang.srt.multimodal.processors.kimi_k25._gpu_preprocess_images",
                    return_value=(
                        torch.ones((4, 3), dtype=torch.float32),
                        torch.tensor([[1, 2, 2]], dtype=torch.int64),
                    ),
                ),
            ):
                cold_features = model.get_image_feature(cold_items)
                hot_features = model.get_image_feature(hot_items)
        finally:
            processor.shutdown()

        assert prepare_artifacts.call_count == 1
        assert cold.mm_items[0].hash == hot.mm_items[0].hash
        assert cold.mm_items[0].offsets == hot.mm_items[0].offsets == [(3, 3)]
        assert (
            cold_items[0].model_specific_data[DEFERRED_PREPROCESSING_KEY].backend
            == "gpu"
        )
        torch.testing.assert_close(cold_features, hot_features)
    finally:
        reset_context()


def test_kimi_k3_model_accepts_mixed_cached_eager_and_deferred_artifacts():
    class _Tower(nn.Module):
        device = torch.device("cpu")
        patch_size = 2

        def __init__(self):
            super().__init__()
            self.patch_embed = SimpleNamespace(
                proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.float32))
            )

        def forward(self, pixel_values, _grid_thws):
            return pixel_values

    model = KimiK3ForConditionalGeneration.__new__(KimiK3ForConditionalGeneration)
    nn.Module.__init__(model)
    model.use_data_parallel = False
    model.vision_tower = _Tower()
    model.mm_projector = _Projector()
    eager = _image_item(torch.ones((1, 3)), [[1, 1, 1]])
    deferred = _image_item(torch.zeros((3, 2, 2), dtype=torch.uint8), [[1, 1, 1]])
    deferred.model_specific_data[DEFERRED_PREPROCESSING_KEY] = (
        KimiK3DeferredPreprocessing(
            backend="gpu",
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.5, 0.5, 0.5],
            transparent_bg_config=None,
            resize_config={
                "num_tokens": 1,
                "new_width": 2,
                "new_height": 2,
                "pad_width": 0,
                "pad_height": 0,
            },
        )
    )

    with (
        get_parallel().override(tp_size=1),
        patch("sglang.srt.models.kimi_k3.is_cuda", return_value=True),
        patch(
            "sglang.srt.multimodal.processors.kimi_k25._gpu_preprocess_images",
            return_value=(torch.full((1, 3), 2.0), torch.tensor([[1, 1, 1]])),
        ),
    ):
        output = model.get_image_feature([eager, deferred])

    torch.testing.assert_close(output, torch.tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]))


class _K3CpuImageProcessor:
    """The checkpoint processor's contract: one constant patch row per patch."""

    media_proc_cfg = _HFProcessor().media_processor.media_proc_cfg

    def preprocess(self, medias, return_tensors):
        cfg = self.media_proc_cfg
        grids, pixel_values = [], []
        for media in medias:
            image = media["image"]
            resize_config = navit_resize_config(
                *image.size,
                cfg["patch_size"],
                cfg["merge_kernel_size"],
                cfg["in_patch_limit"],
                cfg["patch_limit_on_one_side"],
            )
            grid = _grid_thw_from_resize_config(resize_config, cfg["patch_size"])
            grids.append(grid)
            value = float(image.getpixel((0, 0))[0])
            pixel_values.append(torch.full((math.prod(grid), 4), value))
        return {
            "pixel_values": torch.cat(pixel_values),
            "grid_thws": torch.tensor(grids, dtype=torch.int64),
        }


def test_kimi_k3_rank_uses_ready_and_raw_images_after_a_partial_cache_hit():
    """After a partial cache hit, one rank can own raw and preprocessed images."""

    class _Tower(nn.Module):
        device = torch.device("cpu")
        patch_size = 14

        def __init__(self):
            super().__init__()
            self.patch_embed = SimpleNamespace(
                proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.float32))
            )

        def forward(self, pixel_values, _grid_thws):
            return pixel_values

    processor = _K3CpuImageProcessor()
    # 16, 12, 8 and 4 patches.
    sizes = ((56, 56), (84, 28), (56, 28), (28, 28))
    images = [
        Image.new("RGB", size, (10 * (index + 1), 0, 0))
        for index, size in enumerate(sizes)
    ]
    output = prepare_kimi_k3_encoder_inputs(images, processor)
    output.materialize_for_rank(1, 2)
    # Image 0 hits the cache; the other three are re-balanced across two ranks.
    missing = [1, 2, 3]
    shuffled, counts, _ = get_dp_encoder_lb_assignment(
        [output.item_sizes[index] for index in missing], 2
    )
    owned = [missing[index] for index in shuffled[counts[0] :]]
    items = [output.mm_items[index] for index in owned]
    assert {LOCAL_PREPROCESSED_KEY in item.model_specific_data for item in items} == {
        True,
        False,
    }

    model = KimiK3ForConditionalGeneration.__new__(KimiK3ForConditionalGeneration)
    nn.Module.__init__(model)
    model.use_data_parallel = False
    model.vision_tower = _Tower()
    model.mm_projector = _Projector()
    model._encoder_image_processor = processor
    with get_parallel().override(tp_size=1):
        features = model.get_image_feature(items)

    expected = processor.preprocess(
        [{"type": "image", "image": images[index]} for index in owned],
        return_tensors="pt",
    )["pixel_values"]
    torch.testing.assert_close(features, expected)


@pytest.mark.parametrize("keep_on_device", [False, True])
@pytest.mark.parametrize("failing_step", ["cast", "hash"])
def test_kimi_k3_artifact_gpu_oom_reuses_resized_pixels(failing_step, keep_on_device):
    """A cache-miss artifact casts and hashes one image on the GPU. When either
    allocation fails, that image finishes on the CPU instead of failing the request."""
    processor = object.__new__(KimiK3ImageProcessor)
    processor._feature_transport = SimpleNamespace(
        keep_mm_features_on_device=keep_on_device
    )
    host = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    expected = host.to(torch.bfloat16)
    feature = Mock(device=torch.device("cuda"))
    feature.cpu.return_value = host
    cast_on_gpu = Mock(device=torch.device("cuda"))
    cast_on_gpu.cpu.return_value = expected
    key = "sha256:" + "01" * 32

    def cast(value):
        if value.device.type != "cuda":
            return value.to(torch.bfloat16)
        if failing_step == "cast":
            raise torch.OutOfMemoryError("GPU cast")
        return cast_on_gpu

    def hash_feature(*, feature, namespace):
        if feature.device.type == "cuda":
            raise torch.OutOfMemoryError("GPU hash scratch")
        return resolve_multimodal_item_hash(feature=feature, namespace=namespace)

    with (
        patch.object(processor, "_cast_pixel_values", side_effect=cast),
        patch(
            "sglang.srt.multimodal.processors.kimi_k3.resolve_multimodal_item_hash",
            side_effect=hash_feature,
        ),
    ):
        artifact = processor._make_artifact(
            content_digest="sha256:" + "ab" * 32,
            artifact_key=key,
            original_size=(2, 2),
            grid_thw=(1, 1, 1),
            feature=feature,
            resize_config=dict(
                num_tokens=1, new_width=2, new_height=2, pad_width=0, pad_height=0
            ),
        )
    (feature if failing_step == "cast" else cast_on_gpu).cpu.assert_called_once_with()
    if failing_step == "hash" and keep_on_device:
        assert artifact.feature is cast_on_gpu
    else:
        assert torch.equal(artifact.feature, expected)
        assert artifact.feature.dtype == torch.bfloat16
    assert artifact.feature_hash == resolve_multimodal_item_hash(
        feature=expected, namespace=key
    )


def test_kimi_k3_artifact_and_data_item_share_hash_resolution():
    processor = object.__new__(KimiK3ImageProcessor)
    processor.mm_tokens = SimpleNamespace(image_token_id=99)
    processor._tokenizer = _Tokenizer()
    processor._feature_transport = MultimodalFeatureTransport(
        "cpu", base_gpu_id=0, skip_mm_pool=True
    )
    feature = torch.zeros((4, 3), dtype=torch.float32)
    digest = "sha256:" + "ab" * 32

    artifact = processor._make_artifact(
        content_digest=digest,
        artifact_key="sha256:" + "01" * 32,
        original_size=(2, 2),
        resize_config={
            "num_tokens": 1,
            "new_width": 2,
            "new_height": 2,
            "pad_width": 0,
            "pad_height": 0,
        },
        grid_thw=(1, 1, 1),
        feature=feature,
    )
    direct_item = MultimodalDataItem(modality=Modality.IMAGE, feature=feature)
    direct_item.set_pad_value()
    composed_item = processor.compose_request([1, 99, 2], [artifact]).mm_items[0]

    expected_hash = resolve_multimodal_item_hash(
        feature=direct_item.feature,
        namespace=artifact.artifact_key,
    )
    assert artifact.feature_hash == expected_hash
    expected_item = MultimodalDataItem(modality=Modality.IMAGE)
    expected_item.set_identity(
        kimi_image_identity(artifact.artifact_key, artifact.grid_thw)
    )
    assert composed_item.identity == expected_item.identity
    assert composed_item.hash == expected_item.hash
    assert composed_item.pad_values == expected_item.pad_values

    # A freshly preprocessed image and the same image served from the
    # preprocess cache must resolve to the same identity.
    image = torch.arange(3 * 2 * 4, dtype=torch.uint8).reshape(3, 2, 4)
    resize_config = {
        "num_tokens": 2,
        "new_width": 4,
        "new_height": 2,
        "pad_width": 0,
        "pad_height": 2,
    }
    deferred = functools.partial(
        KimiK3DeferredPreprocessing,
        backend="gpu",
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
        transparent_bg_config=None,
    )
    processor._processor = SimpleNamespace(
        preprocess_config=_k3_preprocess_config(patch_size=2),
        prepare_deferred=Mock(
            return_value=(torch.tensor([[1, 99, 99, 2]]), [resize_config], deferred)
        ),
    )
    processor.processor_fingerprint = "sha256:" + "ef" * 32
    fresh_item = processor._build_deferred_output(
        SimpleNamespace(input_text="prompt", images=[image], input_ids=[1, 99, 2])
    ).mm_items[0]

    cached_artifact = processor._make_artifact(
        content_digest=snapshot_media(image).content_digest,
        artifact_key=processor._artifact_key(
            snapshot_media(image).content_digest, image
        ),
        original_size=(4, 2),
        resize_config=resize_config,
        grid_thw=tuple(fresh_item.image_grid_thw.flatten().tolist()),
        feature=fresh_item.feature,
        deferred=deferred(resize_config=resize_config),
    )
    cached_item = processor.compose_request([1, 99, 2], [cached_artifact]).mm_items[0]
    assert fresh_item.identity is not None
    assert cached_item.identity == fresh_item.identity
    assert cached_item.hash == fresh_item.hash
    assert cached_item.pad_values == fresh_item.pad_values


def test_kimi_k3_untrusted_path_change_is_a_cache_miss():
    processor = object.__new__(KimiK3ImageProcessor)
    processor._feature_transport = SimpleNamespace(shares_cached_features=False)
    processor.processor_fingerprint = "processor"
    processor.trust_mm_content_hashes = False
    processor.mm_preprocess_cache = MultimodalPreprocessCache(1024 * 1024)
    processor.mm_processor_executor = None
    processor.io_executor = ThreadPoolExecutor(max_workers=2)

    async def prepare(entries):
        return [
            _cached_k3_artifact(
                entry.content_digest,
                entry.artifact_key,
                entry.media.getpixel((0, 0))[0],
            )
            for entry in entries
        ]

    processor._run_preprocess_and_build_artifact_batch = prepare
    try:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mutable.png"
            Image.new("RGB", (2, 2), color=(1, 0, 0)).save(path)
            first = asyncio.run(processor.prepare_media_artifacts([str(path)]))[0]
            Image.new("RGB", (2, 2), color=(2, 0, 0)).save(path)
            second = asyncio.run(processor.prepare_media_artifacts([str(path)]))[0]
    finally:
        processor.io_executor.shutdown()

    assert first.content_digest != second.content_digest
    assert first.artifact_key != second.artifact_key
    assert first.feature[0, 0].item() == 1
    assert second.feature[0, 0].item() == 2


def test_kimi_k3_partial_hits_deduplicate_misses_and_preserve_order():
    processor = object.__new__(KimiK3ImageProcessor)
    processor._feature_transport = SimpleNamespace(shares_cached_features=False)
    processor.processor_fingerprint = "processor"
    processor.trust_mm_content_hashes = False
    processor.mm_preprocess_cache = MultimodalPreprocessCache(1024 * 1024)
    processor.mm_processor_executor = None
    processor.io_executor = ThreadPoolExecutor(max_workers=4)
    cached_image = Image.new("RGB", (2, 2), color=(1, 0, 0))
    missed_image = Image.new("RGB", (2, 2), color=(2, 0, 0))
    cached_digest = snapshot_media(cached_image).content_digest
    missed_digest = snapshot_media(missed_image).content_digest
    cached_key = processor._artifact_key(cached_digest, cached_image)
    cached = _cached_k3_artifact(cached_digest, cached_key, value=1)
    processor.mm_preprocess_cache.put(cached_key, cached)
    batches = []

    async def prepare(entries):
        batches.append(entries)
        return [
            replace(
                _cached_k3_artifact(
                    entry.content_digest,
                    entry.artifact_key,
                    entry.media.getpixel((0, 0))[0],
                ),
                feature_hash=456,
            )
            for entry in entries
        ]

    processor._run_preprocess_and_build_artifact_batch = prepare
    try:
        artifacts = asyncio.run(
            processor.prepare_media_artifacts(
                [cached_image, missed_image, missed_image, cached_image],
            )
        )
    finally:
        processor.io_executor.shutdown()

    assert len(batches) == 1
    assert len(batches[0]) == 1
    assert batches[0][0].content_digest == missed_digest
    assert batches[0][0].artifact_key == processor._artifact_key(
        missed_digest, missed_image
    )
    assert [artifact.content_digest for artifact in artifacts] == [
        cached_digest,
        missed_digest,
        missed_digest,
        cached_digest,
    ]
    assert artifacts[0] is artifacts[3]
    assert artifacts[1] is artifacts[2]


def test_kimi_k3_cancelled_artifact_owner_does_not_fail_joiner():
    processor = object.__new__(KimiK3ImageProcessor)
    processor._feature_transport = SimpleNamespace(shares_cached_features=False)
    processor.processor_fingerprint = "processor"
    processor.trust_mm_content_hashes = False
    processor.mm_preprocess_cache = MultimodalPreprocessCache(1024 * 1024)
    processor.mm_processor_executor = None
    processor.io_executor = ThreadPoolExecutor(max_workers=2)
    processor._preprocess_metrics_callback = None
    image = Image.new("RGB", (2, 2), color=(1, 2, 3))
    started = asyncio.Event()
    release = asyncio.Event()

    async def prepare(entries):
        started.set()
        await release.wait()
        return [
            _cached_k3_artifact(
                entry.content_digest,
                entry.artifact_key,
                entry.media.getpixel((0, 0))[0],
            )
            for entry in entries
        ]

    processor._run_preprocess_and_build_artifact_batch = prepare

    async def run():
        owner = asyncio.create_task(processor.prepare_media_artifacts([image]))
        await started.wait()
        joiner = asyncio.create_task(processor.prepare_media_artifacts([image]))
        await asyncio.sleep(0)
        owner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await owner

        release.set()
        artifacts = await joiner
        assert len(artifacts) == 1
        assert artifacts[0].feature[0, 0].item() == 1

    try:
        asyncio.run(run())
    finally:
        processor.io_executor.shutdown()


def test_kimi_k3_cpu_transport_defers_gpu_preprocessing():
    processor = object.__new__(KimiK3ImageProcessor)
    processor.mm_tokens = SimpleNamespace(image_token_id=99)
    processor._feature_transport = MultimodalFeatureTransport(
        "cpu", base_gpu_id=0, skip_mm_pool=True
    )
    processor._processor = SimpleNamespace(
        preprocess_config=_k3_preprocess_config(patch_size=2),
        prepare_deferred=Mock(
            return_value=(
                torch.tensor([[1, 99, 99, 2, 99, 3]]),
                [
                    {
                        "num_tokens": 2,
                        "new_width": 4,
                        "new_height": 2,
                        "pad_width": 0,
                        "pad_height": 2,
                    },
                    {
                        "num_tokens": 1,
                        "new_width": 2,
                        "new_height": 2,
                        "pad_width": 2,
                        "pad_height": 2,
                    },
                ],
                functools.partial(
                    KimiK3DeferredPreprocessing,
                    backend="gpu",
                    image_mean=[0.5, 0.5, 0.5],
                    image_std=[0.5, 0.5, 0.5],
                    transparent_bg_config=None,
                ),
            )
        ),
    )
    images = [
        torch.arange(3 * 2 * 4, dtype=torch.uint8).reshape(3, 2, 4),
        torch.arange(3 * 2 * 2, dtype=torch.uint8).reshape(3, 2, 2),
    ]
    base_output = SimpleNamespace(
        input_text="prompt", images=images, input_ids=[1, 99, 2, 99, 3]
    )

    processor.processor_fingerprint = "sha256:" + "ef" * 32

    output = processor._build_deferred_output(base_output)

    assert output.input_ids == [1, 99, 99, 2, 99, 3]
    assert [item.offsets for item in output.mm_items] == [[(1, 2)], [(4, 4)]]
    first, second = output.mm_items
    assert len(first.identity) == len(second.identity) == 32
    assert set(first.pad_values).isdisjoint(second.pad_values)
    assert [item.feature.dtype for item in output.mm_items] == [
        torch.uint8,
        torch.uint8,
    ]
    assert [item.feature.shape for item in output.mm_items] == [
        torch.Size([3, 2, 4]),
        torch.Size([3, 2, 2]),
    ]
    assert [item.image_grid_thw.tolist() for item in output.mm_items] == [
        [[1, 2, 2]],
        [[1, 2, 2]],
    ]
    assert all(item.hash is not None for item in output.mm_items)
    assert all(item.pad_value is not None for item in output.mm_items)
    deferred = [
        item.model_specific_data[DEFERRED_PREPROCESSING_KEY] for item in output.mm_items
    ]
    # The staged features are CHW uint8, so the config has to route them to the
    # GPU arm of `materialize_item_features`.
    assert [config.backend for config in deferred] == ["gpu", "gpu"]
    assert [config.resize_config["new_width"] for config in deferred] == [4, 2]


@pytest.mark.parametrize(
    "cuda, hip, version",
    [
        (True, False, DEFERRED_PREPROCESSING_VERSION),
        (False, True, FLOAT_PREPROCESSING_VERSION),
        (False, False, None),
    ],
)
def test_kimi_k3_encoder_gpu_preprocessing_follows_the_platform(cuda, hip, version):
    """CUDA defers exact items, ROCm float items; other owners keep the CPU processor."""
    image = Image.fromarray(np.zeros((28, 56, 3), dtype=np.uint8))
    image_processor = _HFProcessor().media_processor
    with (
        patch(
            "sglang.srt.multimodal.kimi_k3_image_processing.is_cuda", return_value=cuda
        ),
        patch(
            "sglang.srt.multimodal.kimi_k3_image_processing.is_hip", return_value=hip
        ),
    ):
        output = prepare_kimi_k3_encoder_inputs(
            [image], image_processor, use_gpu_preprocessing=True
        )
    (item,) = output.mm_items
    config = item.model_specific_data[DEFERRED_PREPROCESSING_KEY]
    if version is None:
        assert config.backend == "cpu"
        assert item.feature is image
        assert output.materialize_local_items is not None
        return
    assert config.backend == "gpu"
    assert config.version == version
    assert torch.equal(item.feature, torch.zeros((3, 28, 56), dtype=torch.uint8))
    assert output.materialize_local_items is None


def test_kimi_k3_deferred_images_run_the_float_path_off_cuda():
    """A ROCm owner preprocesses deferred images on its device without mm.resize_rgb."""

    class _Tower(nn.Module):
        device = torch.device("cpu")
        patch_size = 14

        def __init__(self):
            super().__init__()
            self.patch_embed = SimpleNamespace(
                proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.float32))
            )

        def forward(self, pixel_values, _grid_thws):
            return pixel_values

    colors = [(0, 128, 255), (51, 102, 204)]
    images = [Image.new("RGB", (56, 28), colors[0]), Image.new("LA", (28, 28))]
    images[1].putdata([(colors[1][0], 255)] * (28 * 28))
    image_processor = _HFProcessor().media_processor
    with (
        patch(
            "sglang.srt.multimodal.kimi_k3_image_processing.is_cuda", return_value=False
        ),
        patch(
            "sglang.srt.multimodal.kimi_k3_image_processing.is_hip", return_value=True
        ),
    ):
        output = prepare_kimi_k3_encoder_inputs(
            images, image_processor, use_gpu_preprocessing=True
        )

    model = KimiK3ForConditionalGeneration.__new__(KimiK3ForConditionalGeneration)
    nn.Module.__init__(model)
    model.use_data_parallel = False
    model.vision_tower = _Tower()
    model.mm_projector = _Projector()
    with (
        patch("sglang.srt.models.kimi_k3.is_cuda", return_value=False),
        get_parallel().override(tp_size=1),
    ):
        features = model.get_image_feature(output.mm_items)

    # The opaque LA image is gray in every channel.
    rgb = [colors[0], (colors[1][0],) * 3]
    levels = [c for c, n in zip(rgb, output.item_sizes) for _ in range(n)]
    expected = torch.tensor(levels, dtype=torch.float32) / 255 / 0.5 - 1
    expected = expected[:, :, None, None].expand(-1, -1, 14, 14)
    torch.testing.assert_close(features.reshape(-1, 3, 14, 14), expected)


@contextlib.contextmanager
def _kimi_platform(cuda, hip):
    with contextlib.ExitStack() as stack:
        for module in ("kimi_k25", "kimi_k3"):
            target = f"sglang.srt.multimodal.processors.{module}"
            stack.enter_context(patch(f"{target}.is_cuda", return_value=cuda))
            stack.enter_context(patch(f"{target}.is_hip", return_value=hip))
        yield


def _kimi_k25_wrapper(device=None):
    hf_processor = _HFProcessor()
    cfg = hf_processor.media_processor.media_proc_cfg
    return KimiGPUProcessorWrapper(
        hf_processor,
        image_token="<|media_pad|>",
        image_token_id=7,
        patch_size=cfg["patch_size"],
        merge_kernel_size=cfg["merge_kernel_size"],
        in_patch_limit=cfg["in_patch_limit"],
        patch_limit_on_one_side=cfg["patch_limit_on_one_side"],
        fixed_output_tokens=None,
        image_mean=cfg["image_mean"],
        image_std=cfg["image_std"],
        device=device,
    )


def _kimi_k3_wrapper(device=None):
    return KimiK3GPUProcessorWrapper(
        _HFProcessor(),
        image_token="<|media_pad|>",
        image_token_id=7,
        config=_k3_preprocess_config(),
        device=device,
    )


@pytest.mark.parametrize("make_wrapper", [_kimi_k25_wrapper, _kimi_k3_wrapper])
def test_kimi_float_preprocessing_has_its_own_fingerprint(make_wrapper):
    """Exact (CUDA) and float (ROCm) patches never share an artifact identity."""
    wrapper = make_wrapper()
    payloads = []
    for cuda, hip in ((True, False), (False, True)):
        with _kimi_platform(cuda, hip):
            payloads.append(wrapper.preprocess_fingerprint_payload())
    assert payloads[0] != payloads[1]


def test_kimi_cuda_fingerprints_keep_their_payload():
    with _kimi_platform(cuda=True, hip=False):
        k25 = _kimi_k25_wrapper().preprocess_fingerprint_payload()
        k3 = _kimi_k3_wrapper().preprocess_fingerprint_payload()
    assert "image_preprocessing" not in k25 and k25["cuda_available"] is True
    assert k3 == _k3_preprocess_config()


def test_kimi_float_path_runs_on_the_engine_device():
    """The float path allocates on the wrapper's device, not the thread's current one."""
    image = Image.fromarray(np.full((28, 56, 3), 128, dtype=np.uint8))
    cpu = torch.device("cpu")
    k25, k3 = _kimi_k25_wrapper(cpu), _kimi_k3_wrapper(cpu)
    with _kimi_platform(cuda=False, hip=True):
        out = k25._gpu_call("a<|media_pad|>b", [image], original_input_ids=[1, 7, 2])
        k3_pixels, _ = k3._gpu_preprocess(
            [image],
            [navit_resize_config(56, 28, 14, 2, 16384, 512, None)],
        )
    assert out["pixel_values"].device == k3_pixels.device == cpu
    torch.testing.assert_close(out["pixel_values"], k3_pixels)


def test_kimi_k3_deferred_identity_changes_with_preprocessing_version():
    """A shared embedding cache must not serve embeddings an older resize produced."""
    rgba = np.random.default_rng(0).integers(0, 256, (28, 56, 4), dtype=np.uint8)
    image_processor = _HFProcessor().media_processor
    with patch(
        "sglang.srt.multimodal.kimi_k3_image_processing.is_cuda", return_value=True
    ):
        current, older = (
            prepare_kimi_k3_encoder_inputs(
                [Image.fromarray(rgba, "RGBA")],
                image_processor,
                use_gpu_preprocessing=True,
            ).mm_items[0]
            for _ in range(2)
        )
    config = older.model_specific_data[DEFERRED_PREPROCESSING_KEY]
    older.model_specific_data[DEFERRED_PREPROCESSING_KEY] = replace(
        config, version=config.version - 1
    )
    assert torch.equal(current.feature, older.feature)
    assert current.cache_key != older.cache_key


class _Video(VideoDecoderWrapper):
    avg_fps = frame_shape = None  # shadow the decoder-backed properties

    def __init__(self, *, num_frames, fps, height, width):
        self.avg_fps = fps
        self.frame_shape = (height, width)
        self._num_frames = num_frames

    def __len__(self):
        return self._num_frames

    def get_frames_at(self, indices):
        return np.zeros((len(indices), *self.frame_shape, 3), dtype=np.uint8)


# Video keys of the Kimi-K3 checkpoint's preprocessor_config.json media_proc_cfg.
_K3_VIDEO_CFG = {
    "in_patch_limit_each_frame": 16384,
    "in_patch_limit_video": 655360,
    "sample_fps": 8.0,
    "max_num_frames_each_video": None,
    "temporal_merge_kernel_size": 4,
    "timestamp_mode": "hh:mm:ss.fff",
}


# Clips whose token counts were measured with Moonshot's hosted K3 estimator.
@pytest.mark.parametrize(
    ("width", "height", "num_frames", "fps", "frames", "chunk_tokens"),
    [
        (448, 448, 120, 30.0, 32, 256),  # sample_fps, not the source rate
        # Over in_patch_limit_video: full-size frames, fewer of them.
        (1920, 1088, 1800, 30.0, 60, 2691),
    ],
)
def test_kimi_k3_video_plan_matches_hosted_api(
    width, height, num_frames, fps, frames, chunk_tokens
):
    indices, resize_config = _plan_k3_video(
        num_frames,
        fps,
        width,
        height,
        _K3_VIDEO_CFG,
        _k3_preprocess_config(in_patch_limit=65536),
    )

    assert len(indices) == frames
    assert (indices[0], indices[-1]) == (0, num_frames - 1)
    assert resize_config["num_tokens"] == chunk_tokens


def test_kimi_k3_video_request_serves_chunks_and_images_in_prompt_order():
    processor = object.__new__(KimiK3ImageProcessor)
    processor.server_args = SimpleNamespace(base_gpu_id=0)
    processor.mm_tokens = MultimodalSpecialTokens(
        image_token="<|media_pad|>", image_token_id=99
    )
    processor.video_slot_token_id = 77
    processor.media_proc_cfg = _K3_VIDEO_CFG
    processor._feature_transport = MultimodalFeatureTransport(
        "cpu", base_gpu_id=0, skip_mm_pool=True
    )
    processor._tokenizer = SimpleNamespace(
        encode=lambda text, allowed_special=None: [5]
    )
    processor._processor = SimpleNamespace(
        preprocess_config=_k3_preprocess_config(),
        prepare_image_features=lambda images, **_: (
            [torch.zeros(4, 3, 14, 14)],
            [(28, 28)],
            [{"num_tokens": 1}],
            [(1, 2, 2)],
        ),
    )
    processor.mm_processor_executor = None
    processor.io_executor = ThreadPoolExecutor(1)
    processor.hash_executor = MultimodalHashExecutor(max_workers=1)
    processor.fast_load_mm_data = AsyncMock(
        return_value=SimpleNamespace(
            images=[Image.new("RGB", (28, 28))],
            videos=[_Video(num_frames=10, fps=10.0, height=28, width=56)],
        )
    )

    try:
        output = asyncio.run(
            processor.process_mm_data_async(
                image_data=["image"],
                input_text=[1, 77, 99],
                request_obj=SimpleNamespace(
                    video_data=["video"], mm_content_hashes=None
                ),
            )
        )
    finally:
        processor.io_executor.shutdown()
        processor.hash_executor.shutdown()

    # 8 of 10 frames at 8 fps: two 4-frame chunks of 2 tokens, then the image.
    assert output.input_ids == [1, 5, 5, 99, 99, 5, 99, 99, 5, 5, 99, 5]
    assert [item.offsets for item in output.mm_items] == [
        [(3, 4)],
        [(6, 7)],
        [(10, 10)],
    ]
    assert [
        item.model_specific_data["image_grid_thw"].tolist() for item in output.mm_items
    ] == [[[4, 2, 4]], [[4, 2, 4]], [[1, 2, 2]]]
    assert [item.feature.shape[0] for item in output.mm_items] == [32, 32, 4]
    assert all(item.pad_value is not None for item in output.mm_items)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
