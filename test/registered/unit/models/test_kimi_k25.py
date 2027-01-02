"""CPU coverage for Kimi-K2.5/K2.7 encoder-DP wiring."""

import asyncio
import base64
import contextlib
import io
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image

from sglang.srt.models.kimi_vl_moonvit import tpool_patch_merger
from sglang.srt.multimodal.kimi_k3_image_processing import (
    DEFERRED_PREPROCESSING_KEY,
    DEFERRED_PREPROCESSING_VERSION,
    FLOAT_PREPROCESSING_VERSION,
    prepare_kimi_k3_encoder_inputs,
    to_chw_uint8,
)
from sglang.srt.multimodal.media_artifacts.kimi_k3 import (
    KimiK3PreprocessConfig,
)
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.mm_utils import (
    run_dp_sharded_mrope_vision_model,
)
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
)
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
    navit_resize_config,
)
from sglang.srt.runtime_context import get_context, get_parallel, publish, reset_context
from sglang.srt.server_args import ServerArgs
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
            "<|media_begin|>image 28x56<|media_content|>": [12, 13],
            "<|media_end|>": [14],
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


def _k3_preprocess_config(*, in_patch_limit=16384) -> KimiK3PreprocessConfig:
    return KimiK3PreprocessConfig(
        patch_size=14,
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
            skip_mm_pool=True,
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
def _k3_processor(hf, *, skip_mm_pool: bool = True, **server_overrides):
    server_args = _kimi_server_args(**server_overrides)
    publish(server_args, role="tokenizer")
    try:
        processor = KimiK3ImageProcessor(
            hf_config=_KIMI_HF_CONFIG,
            server_args=server_args,
            _processor=hf,
            transport_mode=None,
            skip_mm_pool=skip_mm_pool,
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

    class _FakeCudaTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda:0")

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
                out = (
                    value.to(torch.bfloat16) if value.dtype == torch.float32 else value
                )
                return out.as_subclass(_FakeCudaTensor)
            return value.to(torch.bfloat16) if value.dtype == torch.float32 else value

        def offload_to_host(value):
            cast_on_gpu.clear()
            return value.as_subclass(torch.Tensor)

        with (
            patch.object(
                processor._processor,
                "prepare_image_features",
                side_effect=prepare_on_gpu,
            ),
            patch.object(processor, "_cast_pixel_values", side_effect=cast),
            patch(
                "sglang.srt.multimodal.processors.kimi_k3.copy_to_host",
                side_effect=offload_to_host,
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


# Video keys of the Kimi-K3 checkpoint's preprocessor_config.json media_proc_cfg.
_K3_VIDEO_CFG = {
    "in_patch_limit_each_frame": 16384,
    "in_patch_limit_video": 655360,
    "sample_fps": 8.0,
    "max_num_frames_each_video": None,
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
