# SPDX-License-Identifier: Apache-2.0

import sys
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from diffusers.models.modeling_outputs import AutoencoderKLOutput
from PIL import Image

from sglang.multimodal_gen.configs.models.encoders import BaseEncoderOutput
from sglang.multimodal_gen.runtime.cache.conditioning import (
    _DIGEST_CHUNK_BYTES,
    ConditioningCache,
    DeferredCudaInput,
    cached_condition_image,
    cached_conditioning,
    cached_encoder_call,
    cached_vae_encode,
    invalidate_conditioning_caches,
    prefer_conditioning_cache,
    use_gpu_conditioning_hash,
)
from sglang.multimodal_gen.runtime.models.encoders.base import (
    EncoderTensorParallelMixin,
)


def test_decoded_reference_is_content_keyed_and_isolated(tmp_path):
    from sglang.multimodal_gen.runtime.utils.vision import load_image

    image = Image.new("RGB", (16, 16), "red")
    path = tmp_path / "upload.png"
    image.save(path)
    again = tmp_path / "second-upload.png"
    again.write_bytes(path.read_bytes())
    cache = ConditioningCache(16 * 16 * 4)
    with cache.scope():
        first = cached_condition_image(str(path), load_image)
        first.putpixel((0, 0), (0, 1, 2))
        second = cached_condition_image(str(again), load_image)
        assert second.tobytes() == image.tobytes()
        assert cache.stats()["hits"] == 1
        second.paste("black", (0, 0, 16, 16))
        assert (
            cached_condition_image(str(path), load_image).tobytes() == image.tobytes()
        )

        replacement = Image.new("RGB", image.size, "blue")
        replacement.save(path)
        assert (
            cached_condition_image(str(path), load_image).tobytes()
            == replacement.tobytes()
        )
        assert cache.stats()["evictions"] == 1
        assert (
            cached_condition_image(str(again), load_image).tobytes() == image.tobytes()
        )
        assert cache.stats()["bytes"] <= cache.max_bytes


def test_decoded_reference_preserves_metadata_and_cache_scope(tmp_path):
    from PIL.PngImagePlugin import PngInfo

    from sglang.multimodal_gen.runtime.utils.vision import load_image

    image = Image.new("RGB", (4, 8), "blue")
    path = tmp_path / "upload.png"
    info = PngInfo()
    info.add_text("description", "edit reference")
    image.save(path, pnginfo=info)
    cache = ConditioningCache(4096)
    with cache.scope():
        loaded = cached_condition_image(str(path), load_image)
        assert loaded.info == load_image(str(path)).info
        assert not cache.stats()["entries"]

    image.save(path)
    with cache.scope(cross_request=False):
        assert (
            cached_condition_image(str(path), load_image).tobytes() == image.tobytes()
        )
    assert not cache.stats()["entries"]


def test_decoded_reference_forwards_other_sources_and_refreshes(tmp_path):
    from sglang.multimodal_gen.runtime.utils.vision import load_image

    image = Image.new("RGB", (5, 6), "green")
    png = tmp_path / "source.png"
    image.save(png)
    raw = png.read_bytes()
    cache = ConditioningCache(1024)
    with cache.scope():
        for source in (raw, image):
            assert (
                cached_condition_image(source, load_image).tobytes() == image.tobytes()
            )
        assert cache.stats()["entries"] == 0
        png.write_bytes(b"corrupt")
        with pytest.raises(OSError):
            cached_condition_image(str(png), load_image)
        image.save(png, format="JPEG")
        assert (
            cached_condition_image(str(png), load_image).tobytes()
            == load_image(str(png)).tobytes()
        )
        assert cache.stats()["entries"] == 0
    png.write_bytes(raw)
    with cache.scope(refresh=True):
        assert cached_condition_image(str(png), load_image).tobytes() == image.tobytes()
    assert cache.stats()["entries"] == 0


class Encoder(EncoderTensorParallelMixin, torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.calls = 0

    def forward(self, x, attention_mask=None, **kwargs):
        self.calls += 1
        result = x * self.weight
        if attention_mask is not None:
            result = result * attention_mask
        return BaseEncoderOutput(last_hidden_state=result, hidden_states=(result,))


@torch.no_grad()
def test_deferred_cuda_backend_and_policy_bypass(monkeypatch):
    model = Encoder().eval()
    cache = ConditioningCache(4096)
    monkeypatch.setattr(torch.version, "cuda", "13.4")
    monkeypatch.setattr(torch.version, "hip", None)
    assert not DeferredCudaInput.enabled(model)
    with cache.scope():
        assert not DeferredCudaInput.enabled(model)
        with use_gpu_conditioning_hash():
            assert DeferredCudaInput.enabled(model)
            assert not DeferredCudaInput.enabled(model.train())
            model.eval()
            with torch.enable_grad():
                assert not DeferredCudaInput.enabled(model)
            # ROCm uses the CUDA device type too; even a present CUDA tag cannot opt it in.
            monkeypatch.setattr(torch.version, "hip", "7.0")
            assert not DeferredCudaInput.enabled(model)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA CUDA digest and transfer",
)
@torch.no_grad()
def test_deferred_cuda_exact_cache_identity():
    cache = ConditioningCache(4096)
    model = Encoder().eval()
    device = torch.device("cuda", torch.cuda.current_device())
    host = torch.ones((1 << 20) + 5)
    native = host.to(device, torch.bfloat16)
    pending = DeferredCudaInput(host, device, torch.bfloat16)
    calls = []

    def compute():
        calls.append(1)
        return torch.ones(1, device=device)

    def lookup(value):
        return cache.run(model, "forward", (), {"pixels": value}, compute)

    with cache.scope(), use_gpu_conditioning_hash():
        lookup(native)
        lookup(pending)
        cache.clear()
        lookup(pending)
        lookup(native)
        assert len(calls) == 2
        host.view(torch.int32)[-1] ^= 1  # Still the same consumed BF16.
        lookup(pending)
        assert len(calls) == 2
        host.view(torch.int32)[-1] ^= 1 << 16
        lookup(pending)
        lookup(DeferredCudaInput(host.view(1, -1), device, torch.bfloat16))
        lookup(DeferredCudaInput(host, device, torch.float32))
        lookup([pending])
        lookup((pending,))
        assert len(calls) == 7


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA-type device")
@pytest.mark.parametrize("bypass", ["hip", "strided", "disabled"])
def test_h3_encode_ids_bypass_passes_eager_tensors(monkeypatch, bypass):
    from sglang.multimodal_gen.runtime.models.encoders.minimax_h3_qwen3vl import (
        MiniMaxH3Qwen3VLEncoder,
    )

    class Stub(torch.nn.Module):
        device = torch.device("cuda", torch.cuda.current_device())
        hidden_dim = 3
        conditioning_projection = None

        def forward(self, **kwargs):
            assert all(type(v) is torch.Tensor for v in kwargs.values())
            assert kwargs["video_grid_thw"].device.type == "cpu"
            assert kwargs["input_ids"].device == self.device
            pixels = kwargs["pixel_values_videos"]
            assert pixels.dtype == torch.bfloat16 and pixels.device == self.device
            return SimpleNamespace(last_hidden_state=pixels[None])

    pixels = torch.arange(12, dtype=torch.float32).reshape(2, 6)[:, ::2]
    if bypass != "strided":
        pixels = pixels.contiguous()
    if bypass == "hip":
        monkeypatch.setattr(torch.version, "hip", "7.0")
    with ConditioningCache(4096).scope(enabled=bypass != "disabled"):
        with use_gpu_conditioning_hash():
            output = MiniMaxH3Qwen3VLEncoder.encode_ids(
                Stub().eval(),
                torch.arange(2),
                pixel_values_videos=pixels,
                video_grid_thw=torch.ones(1, 3, dtype=torch.long),
                position_ids=torch.arange(2),
            )
    assert torch.equal(output.cpu(), pixels.bfloat16())


class VAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.use_tiling = False

    @cached_vae_encode
    def encode(self, x):
        self.calls += 1
        return AutoencoderKLOutput(latent_dist=DiagonalGaussianDistribution(x.clone()))


class VisionLanguageEncoder(Encoder):
    def __init__(self):
        super().__init__()
        self.vision_calls = 0

    @cached_conditioning
    def image_features(self, pixels):
        self.vision_calls += 1
        return pixels * 2

    def forward(self, text, pixels):
        self.calls += 1
        return self.image_features(pixels) + text


@pytest.mark.parametrize(
    "device,gpu_hash",
    [
        ("cpu", False),
        pytest.param(
            "cuda",
            True,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA hashing"
            ),
        ),
    ],
)
@torch.no_grad()
def test_changed_instruction_reuses_vision_but_not_joint_embedding(device, gpu_hash):
    cache = ConditioningCache(4096)
    model = VisionLanguageEncoder().eval().to(device)
    pixels = torch.ones(4, device=device)
    with cache.scope(), use_gpu_conditioning_hash(enabled=gpu_hash):
        first = model(torch.ones(4, device=device), pixels)
        changed = model(torch.full((4,), 2.0, device=device), pixels)
        assert not torch.equal(first, changed)
        assert model.calls == 2 and model.vision_calls == 1
        torch.testing.assert_close(
            model(torch.full((4,), 2.0, device=device), pixels.clone()),
            changed,
            rtol=0,
            atol=0,
        )
        assert model.calls == 2
        model(torch.ones(4, device=device), pixels + 1)
        assert model.vision_calls == 2


@torch.no_grad()
def test_content_masks_model_identity_and_copy_isolation():
    cache = ConditioningCache(1024 * 1024)
    model = Encoder().eval()
    x = torch.arange(1024, dtype=torch.float32).reshape(1, 4, 16, 16)
    with cache.scope():
        original = model(x)
        expected = original.last_hidden_state.clone()
        original.last_hidden_state.zero_()
        hit = model(x.clone())
        assert hit.hidden_states[0] is hit.last_hidden_state
        torch.testing.assert_close(hit.last_hidden_state, expected, rtol=0, atol=0)
        hit.hidden_states[0].zero_()
        torch.testing.assert_close(model(x).last_hidden_state, expected, rtol=0, atol=0)
        changed_alpha = x.clone()
        changed_alpha[:, 3, 0, 0] += 1
        model(changed_alpha)
        model(x, attention_mask=torch.zeros_like(x))
        other_model = Encoder().eval()
        other_model(x)
    assert model.calls == 3
    assert other_model.calls == 1
    assert cache.hits == 2


@torch.no_grad()
def test_h3_reference_rows_are_cached_per_image_not_per_tile():
    """A reference re-sent in a later request must skip the whole tiled VAE
    encode, even when it has more tiles than the cache holds entries."""
    from PIL import Image

    from sglang.multimodal_gen.configs.models.vaes.minimax_h3_video import (
        MiniMaxH3VideoVAEArchConfig,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.keyframe_encoding import (
        minimax_h3_encode_keyframe_cond_rows,
    )

    class TiledVAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))
            self.parallel_tiling = False
            self.calls = 0

        def encode_images(self, image, use_fp16_latent):
            self.calls += 1
            for _ in range(200):  # more tiles than the cache's 128 entries
                self.encode(torch.zeros(1))
            return [torch.full((24, 1, 4, 4), float(image.getpixel((0, 0))[0]))]

        @cached_vae_encode
        def encode(self, x):
            return x

    arch = MiniMaxH3VideoVAEArchConfig(latents_mean=[0.0] * 24, latents_std=[1.0] * 24)
    vae = TiledVAE().eval()
    red, blue = Image.new("RGB", (64, 64), "red"), Image.new("RGB", (64, 64), "blue")
    cache = ConditioningCache(1024 * 1024)
    with cache.scope():
        first = minimax_h3_encode_keyframe_cond_rows(vae, red, arch)
    with cache.scope():
        again = minimax_h3_encode_keyframe_cond_rows(vae, red.copy(), arch)
        minimax_h3_encode_keyframe_cond_rows(vae, blue, arch)
    assert vae.calls == 2
    torch.testing.assert_close(again, first, rtol=0, atol=0)


@torch.no_grad()
def test_lru_budget_and_oversized_outputs():
    cache = ConditioningCache(32)
    model = Encoder().eval()
    with cache.scope():
        for value in (1, 2, 1, 3, 2):
            model(torch.full((4,), float(value)))
        before = cache.bytes
        model(torch.ones(100))
    assert model.calls == 5  # one LRU hit, then an oversized miss
    assert cache.hits == 1
    assert cache.evictions == 2
    assert cache.bytes == before == 32
    assert cache.bypasses == 1


@torch.no_grad()
def test_partial_edit_of_request_with_more_than_128_entries_reuses_the_rest():
    """Editing a few of a request's 148 small entries (tiled VAE references) must
    recompute only those; a 128-entry LRU evicted all of them between requests."""
    cache = ConditioningCache(1 << 20)
    model = Encoder().eval()
    tiles = [torch.full((4,), float(value)) for value in range(148)]
    edited = list(tiles)
    for index in (3, 70, 140):  # a local edit touches a few tiles
        edited[index] = tiles[index] + 1000
    with cache.scope():
        for x in tiles:
            model(x)
        for x in edited:
            model(x)
    assert (model.calls, cache.hits, cache.evictions) == (151, 145, 0)


@torch.no_grad()
def test_group_tier_keeps_a_stage_with_more_than_128_private_entries():
    """A grouped stage must reuse every private snapshot within the entry limit;
    a fixed 128-entry group tier dropped the rest of a large tiled reference."""
    cache = ConditioningCache(0)  # cross-request tier off, so only group hits count
    model = Encoder().eval()
    tiles = [torch.full((4,), float(value)) for value in range(148)]
    with cache.scope(), cache.group_scope():
        for _ in range(2):
            for x in tiles:
                model(x)
    assert (model.calls, cache.group_hits) == (148, 148)


@torch.no_grad()
def test_entry_limit_evicts_lru_and_keeps_preferred_entries():
    model = Encoder().eval()

    def encode(value, *, preferred=False):
        with prefer_conditioning_cache() if preferred else nullcontext():
            model(torch.full((4,), float(value)))

    lru = ConditioningCache(1 << 20, max_entries=2)
    with lru.scope():
        encode(1)
        encode(2)
        encode(1)  # hit: 2 becomes least recent
        encode(3)  # evicts 2, not 1
        encode(1)
        assert lru.hits == 2
        encode(2)
        assert lru.hits == 2

    protected = ConditioningCache(1 << 20, max_entries=2)
    with protected.scope():
        encode(10, preferred=True)
        encode(11)
        encode(12)  # a normal store evicts 11, never the older preferred 10
        encode(10, preferred=True)
        encode(12)
        assert protected.hits == 2

    full = ConditioningCache(1 << 20, max_entries=1)
    with full.scope():
        encode(20, preferred=True)
        encode(21)  # only a preferred entry could make room: bypass
        assert full.stats()["entries"] == 1 and full.bypasses == 1
        encode(22, preferred=True)  # a preferred store may evict it
        assert full.stats()["entries"] == 1 and full.evictions == 1


@torch.no_grad()
def test_device_hot_promotion_shares_budget_and_eviction_with_host_entries():
    cache = ConditioningCache(32)
    model = Encoder().eval()
    namespace = Encoder().eval()

    def encode(value):
        return cached_encoder_call(
            model,
            (value,),
            {},
            lambda: model(torch.full((4,), value)),
            namespace=namespace,
            share_in_group=True,
        )

    with cache.scope():
        encode(1.0)
        encode(2.0)
        assert cache.bytes == 32 and cache.stats()["device_bytes"] == 0
        with prefer_conditioning_cache():
            promoted = encode(1.0)
            promoted.last_hidden_state.zero_()
            assert cache.bytes == 32 and cache.stats()["device_bytes"] == 16
            encode(3.0)
        assert cache.bytes == cache.stats()["device_bytes"] == 32
        encode(4.0)  # a cold positive must not evict either preferred negative
        assert cache.bytes == cache.stats()["device_bytes"] == 32
        with prefer_conditioning_cache():
            torch.testing.assert_close(encode(1.0).last_hidden_state, torch.ones(4))
            encode(5.0)  # replaces the least-recent negative within the same budget
        assert cache.evictions == 2
        assert cache.bytes == cache.stats()["device_bytes"] == 32
        cache.clear()
        assert cache.bytes == cache.stats()["device_bytes"] == 0


@torch.no_grad()
def test_warmup_executes_nested_encoders_and_seeds_serving_cache():
    cache = ConditioningCache(4096)
    model = VisionLanguageEncoder().eval()
    text, pixels = torch.ones(4), torch.ones(4)
    with cache.scope():
        expected = model(text, pixels)
        with cache.scope(refresh=True):
            model(text, pixels)
            model(text, pixels)
        assert model.calls == model.vision_calls == 3
        torch.testing.assert_close(model(text, pixels), expected, rtol=0, atol=0)
        assert model.calls == model.vision_calls == 3
        model(text + 1, pixels)
        assert model.calls == 4 and model.vision_calls == 3


@torch.no_grad()
def test_first_served_store_recycles_warmup_only_entries():
    cache = ConditioningCache(4096)
    model = Encoder().eval()
    synthetic, reused, negative = torch.ones(4), torch.full((4,), 2.0), torch.zeros(4)
    with cache.scope(refresh=True):
        model(synthetic)
        model(reused)
        with prefer_conditioning_cache():
            model(negative)
    with cache.scope():
        model(reused)
        assert cache.evictions == 0
        model(torch.full((4,), 3.0))
        # only the warmup entry no served request touched is recycled
        assert cache.evictions == 1 and cache.stats()["entries"] == 3
        model(reused)
        with prefer_conditioning_cache():
            model(negative)
        assert model.calls == 4
        model(synthetic)
        assert model.calls == 5


@pytest.mark.parametrize("bypass", ["disabled", "inactive", "training", "grad", "ar"])
def test_bypass(bypass):
    cache = ConditioningCache(0 if bypass == "disabled" else 1024)
    model = Encoder().eval()
    if bypass == "training":
        model.train()
    kwargs = {"use_cache": True} if bypass == "ar" else {}
    with (
        torch.set_grad_enabled(bypass == "grad"),
        cache.scope(enabled=bypass != "inactive"),
    ):
        model(torch.ones(4), **kwargs)
        model(torch.ones(4), **kwargs)
    assert model.calls == 2
    assert cache.hits == 0


@pytest.mark.parametrize("gpu_hash", [False, True])
@torch.no_grad()
def test_posterior_cache_preserves_rng_and_sampling(gpu_hash):
    cache = ConditioningCache(1024 * 1024)
    vae = VAE().eval()
    x = torch.linspace(-1, 1, 64).reshape(1, 4, 4, 4)
    with cache.scope(), use_gpu_conditioning_hash(enabled=gpu_hash):
        posterior = vae.encode(x).latent_dist
        cold = posterior.sample(generator=torch.Generator().manual_seed(42))
        posterior.mean.add_(100)  # downstream normalization must not poison storage
        generator = torch.Generator().manual_seed(42)
        state = generator.get_state().clone()
        hit = vae.encode(x).latent_dist
        assert torch.equal(generator.get_state(), state)
        warm = hit.sample(generator=generator)
        torch.testing.assert_close(cold, warm, rtol=0, atol=0)
        assert not torch.equal(
            warm, hit.sample(generator=torch.Generator().manual_seed(43))
        )
        vae.use_tiling = True
        vae.encode(x)
    assert vae.calls == 2


@torch.no_grad()
def test_weight_invalidation_and_precision():
    cache = ConditioningCache(1024)
    model = Encoder().eval()
    x = torch.ones(4)
    with cache.scope():
        model(x)
        model(x)
        invalidate_conditioning_caches()
        model.weight.fill_(2)
        assert torch.equal(model(x).last_hidden_state, x * 2)
        model.to(torch.float64)
        model(x)
    assert model.calls == 3
    assert cache.hits == 1


@torch.no_grad()
def test_scoped_invalidation_preserves_independent_encoders_and_shared_weights():
    cache = ConditioningCache(1024)
    independent = Encoder().eval()
    nested = Encoder().eval()
    alias = Encoder().eval()
    alias.weight = nested.weight
    transformer = torch.nn.ModuleList([nested])
    x = torch.ones(4)
    with cache.scope():
        for model in (independent, nested, alias):
            model(x)
        invalidate_conditioning_caches([transformer])
        nested.weight.fill_(2)
        assert torch.equal(independent(x).last_hidden_state, x)
        assert torch.equal(nested(x).last_hidden_state, x * 2)
        assert torch.equal(alias(x).last_hidden_state, x * 2)
    assert (independent.calls, nested.calls, alias.calls) == (1, 2, 2)
    assert cache.bytes <= cache.max_bytes


@torch.no_grad()
def test_negative_conditioning_survives_positive_capacity_pressure():
    model = Encoder().eval()
    # only one entry fits, reproducing two LTX embeddings in the host budget
    cache = ConditioningCache(24)
    positive, negative = torch.ones(4), torch.zeros(4)
    with cache.scope(refresh=True):
        model(positive)
        with prefer_conditioning_cache():
            model(negative)
    with cache.scope():
        model(positive + 1)
        with prefer_conditioning_cache():
            actual = model(negative)
        assert model.calls == 3
        assert cache.hits == 1
        assert cache.bytes == 16
        assert cache.evictions == 1
        torch.testing.assert_close(actual.last_hidden_state, negative)
        # preferred entries still replace each other and remain bounded
        with prefer_conditioning_cache():
            model(negative - 1)
        assert cache.bytes == 16
        assert cache.evictions == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA transfers")
@torch.no_grad()
def test_cuda_snapshot_waits_for_producing_stream_before_restore():
    cache = ConditioningCache(32 * 1024 * 1024)
    model = Encoder().eval()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        value = torch.arange(1024 * 1024, device="cuda").reshape(1024, 1024)
        output = BaseEncoderOutput(
            last_hidden_state=value,
            hidden_states=(value, value.T, value[::2, ::2]),
        )
        cache.run(model, "forward", (), {}, lambda: output)
        value.zero_()
    restored = cache.run(model, "forward", (), {}, lambda: pytest.fail("cache miss"))
    expected = torch.arange(1024 * 1024).reshape(1024, 1024)
    assert restored.last_hidden_state is restored.hidden_states[0]
    for actual, reference in zip(
        restored.hidden_states, (expected, expected.T, expected[::2, ::2]), strict=True
    ):
        torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)


@torch.no_grad()
def test_chunked_input_digest_covers_every_byte():
    # inputs larger than one digest chunk hash chunk by chunk on threads
    cache = ConditioningCache(256 * 1024 * 1024)
    vae = VAE().eval()
    # three float32 chunks and a partial one
    x = torch.rand(1, 2, 3 * _DIGEST_CHUNK_BYTES // 8 + 1)
    with cache.scope():
        vae.encode(x)
        vae.encode(x.clone())
        for index in (0, _DIGEST_CHUNK_BYTES // 4, x.numel() - 1):
            changed = x.clone()
            changed.view(-1)[index] += 1
            vae.encode(changed)
        vae.encode(x[..., :-1])
    assert vae.calls == 5
    assert cache.hits == 1

    model = Encoder().eval()
    pixels = np.random.default_rng(0).integers(0, 256, (513, 1024, 4), dtype=np.uint8)
    changed = pixels.copy()
    changed[-1, -1, -1] ^= 1
    calls = []
    with cache.scope():
        for array in (pixels, pixels.copy(), changed):
            cache.run(
                model,
                "image",
                (Image.fromarray(array),),
                {},
                lambda: calls.append(1) or torch.ones(1),
            )
    assert len(calls) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA transfers")
@pytest.mark.parametrize("gpu_hash", [False, True])
@torch.no_grad()
def test_cuda_video_condition_key_covers_every_byte(gpu_hash):
    cache = ConditioningCache(256 * 1024 * 1024)
    vae = VAE().eval()
    # image followed by zero frames, large enough for the sparse block digest
    video = torch.zeros(1, 3, 9, 512, 512, device="cuda")
    video[:, :, 0] = torch.rand(1, 3, 512, 512, device="cuda")
    negative_zero = video.clone()
    negative_zero[0, 1, 5, 7, 7] = -0.0
    last_byte = video.clone()
    last_byte.view(-1)[-1] = 1
    shifted = torch.roll(video, shifts=1, dims=2)
    with cache.scope(), use_gpu_conditioning_hash(enabled=gpu_hash):
        expected = vae.encode(video).latent_dist.mean
        hit = vae.encode(video.clone()).latent_dist.mean
        for changed in (negative_zero, last_byte, shifted):
            vae.encode(changed)
    torch.testing.assert_close(hit, expected, rtol=0, atol=0)
    assert vae.calls == 4
    assert cache.hits == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA transfers")
@torch.no_grad()
def test_cuda_cache_hit_does_not_wait_for_unrelated_gpu_work():
    cache = ConditioningCache(4096)
    model = Encoder().eval()
    value = torch.arange(64, device="cuda")
    cache.run(model, "forward", (), {}, lambda: value)
    torch.cuda.synchronize()
    # a negative-prompt hit must not synchronize the preceding positive encode
    torch.cuda._sleep(250_000_000)
    pending = torch.cuda.Event()
    pending.record()
    restored = cache.run(model, "forward", (), {}, lambda: pytest.fail("cache miss"))
    assert not pending.query()
    torch.testing.assert_close(restored, value, rtol=0, atol=0)


@torch.no_grad()
def test_compiled_consumed_conditioning_bypasses_context_lookup():
    model = torch.nn.Linear(2, 2).eval()
    cache = ConditioningCache(1024)

    @torch.compile(backend="eager", fullgraph=True)
    def encode(x):
        return cached_encoder_call(
            model,
            (x,),
            {},
            lambda: model(x),
            namespace=model,
            share_in_group=True,
        )

    with cache.scope(), prefer_conditioning_cache():
        x = torch.ones(1, 2)
        torch.testing.assert_close(encode(x), model(x), rtol=0, atol=0)
    assert cache.stats()["entries"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
@pytest.mark.parametrize("consumed", [False, True])
@torch.no_grad()
def test_cuda_graph_capture_bypasses_conditioning_cache(consumed):
    cache = ConditioningCache(1024)
    model = Encoder().cuda().eval()
    x = torch.ones(4, device="cuda")

    def encode():
        return (
            cached_encoder_call(
                model,
                (x,),
                {},
                lambda: model(x),
                namespace=model,
                share_in_group=True,
            )
            if consumed
            else model(x)
        )

    with cache.scope(), prefer_conditioning_cache():
        encode()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = encode()
        x.fill_(3)
        graph.replay()
        torch.testing.assert_close(output.last_hidden_state, x, rtol=0, atol=0)
    assert model.calls == 2
    assert cache.hits == 0


def _rank_eviction(rank, init_method, disabled_rank, grouped=False):
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=init_method,
        timeout=timedelta(seconds=30),
    )
    try:
        cache = ConditioningCache(0 if disabled_rank and rank == 0 else 1024)
        model = Encoder().eval()
        group = SimpleNamespace(world_size=2, cpu_group=dist.group.WORLD)
        x = torch.ones(4)

        def compute():
            # The same ordering requirement as a TP encoder forward.
            flag = torch.ones(1)
            dist.all_reduce(flag)
            return model.forward(x)

        with torch.no_grad(), cache.group_scope() if grouped else nullcontext():
            for attempt in range(3):
                if attempt == 1 and rank == 0:
                    cache.clear()
                if attempt == 2 and rank == 0 and grouped and not disabled_rank:
                    # One rank restores a host entry while its peer reuses a device entry.
                    cache._group_entries.get().clear()
                cache.run(model, "forward", (x,), {}, compute, group)
        assert model.calls == (3 if disabled_rank and not grouped else 2)
        assert cache.hits == (0 if disabled_rank and not grouped else 1)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("disabled_rank", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
def test_rank_local_eviction_forces_collective_miss(tmp_path, disabled_rank, grouped):
    mp.spawn(
        _rank_eviction,
        args=(f"file://{tmp_path / 'rendezvous'}", disabled_rank, grouped),
        nprocs=2,
        join=True,
    )


def _rank_local_vae(rank, init_method):
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=init_method,
        timeout=timedelta(seconds=30),
    )
    try:
        from sglang.multimodal_gen.runtime.cache import conditioning

        # The CPU process group exercises independent rank-local cache state;
        # no SGLang model-parallel group is needed by this collective-free VAE.
        conditioning.model_parallel_is_initialized = lambda: True
        conditioning.get_world_size = dist.get_world_size
        cache = ConditioningCache(4096)
        model = VAE().eval()
        x = torch.ones(1, 4, 2, 2)
        with torch.no_grad(), cache.scope():
            model.encode(x)
            model.encode(x)
            assert model.calls == 2  # Unknown distributed VAEs still bypass.
            model.conditioning_encode_is_rank_local = True
            first = model.encode(x).latent_dist
            hit = model.encode(x).latent_dist
            assert model.calls == 3
            for seed in (42, 1234):
                torch.testing.assert_close(
                    first.sample(generator=torch.Generator().manual_seed(seed)),
                    hit.sample(generator=torch.Generator().manual_seed(seed)),
                    rtol=0,
                    atol=0,
                )
            if rank == 0:
                cache.clear()
            model.encode(x)
            assert model.calls == (4 if rank == 0 else 3)
            changed = model.encode(x + 1).latent_dist
            assert model.calls == (5 if rank == 0 else 4)
            assert not torch.equal(changed.mean, first.mean)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_rank_local_vae_cache_preserves_sampling_and_independent_eviction(tmp_path):
    mp.spawn(
        _rank_local_vae,
        args=(f"file://{tmp_path / 'vae-rendezvous'}",),
        nprocs=2,
        join=True,
    )


@torch.no_grad()
def test_stage_conditioning_owns_output_but_preserves_vision_cache():
    model = VisionLanguageEncoder().eval()
    namespace = Encoder()
    cache = ConditioningCache(4096)
    pixels = torch.ones(4)
    hooks = []
    model.register_forward_hook(lambda *args: hooks.append(1))

    def stage(text):
        return cached_encoder_call(
            model,
            (text, pixels),
            {},
            lambda: model(text, pixels)[:1],
            namespace=namespace,
        )

    with cache.scope():
        first = stage(torch.ones(4))
        # one vision entry and one consumed output, without a full encoder copy
        assert cache.bytes == 20
        assert cache.stats()["entries"] == 2
        first.zero_()
        assert stage(torch.ones(4)).item() == 3
        assert model.calls == model.vision_calls == len(hooks) == 1
        assert stage(torch.full((4,), 2.0)).item() == 4
        assert model.calls == len(hooks) == 2
        assert model.vision_calls == 1
        with cache.scope(refresh=True):
            stage(torch.ones(4))
        assert model.calls == len(hooks) == 3
        assert model.vision_calls == 2

        def fail():
            raise RuntimeError("encoding failed")

        with pytest.raises(RuntimeError, match="encoding failed"):
            cached_encoder_call(model, ("failure",), {}, fail, namespace=namespace)
        # the temporary stage owner must not bypass later encoder caching
        model(torch.ones(4), pixels)
        model(torch.ones(4), pixels)
        assert model.calls == 4


@pytest.mark.parametrize("capacity", [0, 1, 4096])
@torch.no_grad()
def test_group_cache_preserves_mutable_outputs_and_posterior_rng(capacity):
    cache = ConditioningCache(capacity)
    encoder = Encoder().eval()
    vae = VAE().eval()
    x = torch.ones(1, 4, 2, 2)
    with cache.scope(), cache.group_scope():
        first = encoder(x)
        first.last_hidden_state.zero_()
        second = encoder(x)
        assert encoder.calls == 1
        assert second.hidden_states[0] is second.last_hidden_state
        torch.testing.assert_close(second.last_hidden_state, x, rtol=0, atol=0)
        second.last_hidden_state.zero_()
        torch.testing.assert_close(encoder(x).last_hidden_state, x, rtol=0, atol=0)
        for seed in (13, 27):
            generator = torch.Generator().manual_seed(seed)
            control = torch.Generator().manual_seed(seed)
            posterior = vae.encode(x).latent_dist
            expected = DiagonalGaussianDistribution(x).sample(control)
            torch.testing.assert_close(
                posterior.sample(generator), expected, rtol=0, atol=0
            )
            assert torch.equal(generator.get_state(), control.get_state())
            posterior.mean.zero_()
        assert vae.calls == 1
    assert cache._group_entries.get() is None


@torch.no_grad()
def test_group_hit_preserves_negative_host_entry_under_capacity_pressure():
    model = Encoder().eval()
    cache = ConditioningCache(24)
    negative = torch.zeros(4)
    with cache.scope(), cache.group_scope():
        model(negative)
        with prefer_conditioning_cache():
            model(negative)
        model(torch.ones(4))
    with cache.scope():
        actual = model(negative)
    assert model.calls == 2
    assert cache.hits == 2
    assert cache.group_hits == 1
    assert cache.evictions == 0
    torch.testing.assert_close(actual.last_hidden_state, negative, rtol=0, atol=0)


@torch.no_grad()
def test_group_only_scope_ignores_host_entries_and_nested_encoder_caches():
    model = VisionLanguageEncoder().eval()
    cache = ConditioningCache(4096)
    namespace = Encoder()
    x = torch.ones(4)

    def stage():
        return cached_encoder_call(
            model,
            (x, x),
            {},
            lambda: model(x, x),
            namespace=namespace,
            share_in_group=True,
        )

    with cache.scope():
        expected = stage()
        entries = cache.stats()["entries"]
        with cache.scope(cross_request=False):
            for _ in range(2):
                with cache.group_scope():
                    torch.testing.assert_close(stage(), expected, rtol=0, atol=0)
                    stage()
                    assert cache.stats()["entries"] == entries
            assert model.calls == model.vision_calls == 3
            stage()
            stage()
            assert model.calls == model.vision_calls == 5
        stage()
        assert model.calls == 5
    assert cache.group_hits == 2


@torch.no_grad()
def test_warmup_refreshes_existing_group_then_reuses_fresh_results():
    cache = ConditioningCache(4096)
    encoder = Encoder().eval()
    x = torch.ones(4)
    with cache.scope(), cache.group_scope():
        encoder(x)
        with cache.scope(refresh=True):
            encoder(x)
            encoder(x)
        assert encoder.calls == 2
        assert cache.group_hits == 1


@torch.no_grad()
def test_group_cache_invalidates_and_releases_after_failure():
    cache = ConditioningCache(0)
    model = Encoder().eval()
    x = torch.ones(4)
    with pytest.raises(RuntimeError, match="stop"), cache.scope(), cache.group_scope():
        model(x)
        model(x)
        invalidate_conditioning_caches([model])
        model.weight.fill_(2)
        torch.testing.assert_close(model(x).last_hidden_state, x * 2)
        assert model.calls == 2
        raise RuntimeError("stop")
    assert cache._group_entries.get() is None
    with cache.scope(), cache.group_scope():
        model(x)
    assert model.calls == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_group_cache_waits_for_producing_cuda_stream():
    cache = ConditioningCache(0)
    model = Encoder().cuda().eval()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with cache.scope(), cache.group_scope():
        with torch.cuda.stream(stream):
            torch.cuda._sleep(10_000_000)
            x = torch.ones(1024, device="cuda")
            cache.run(model, "stream", (), {}, lambda: model.forward(x))
        output = cache.run(model, "stream", (), {}, lambda: pytest.fail("cache miss"))
        torch.testing.assert_close(
            output.last_hidden_state, torch.ones_like(output.last_hidden_state)
        )
    assert model.calls == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA hashing")
@torch.no_grad()
def test_gpu_conditioning_hash_scope_restores_after_exception():
    cache = ConditioningCache(4096)
    vae = VAE().eval()
    x = torch.arange(64, device="cuda", dtype=torch.float32).reshape(1, 4, 4, 4)
    with cache.scope():
        expected = vae.encode(x).latent_dist.mean
        with pytest.raises(RuntimeError, match="leave dense branch"):
            with use_gpu_conditioning_hash():
                actual = vae.encode(x).latent_dist.mean
                with use_gpu_conditioning_hash():
                    with use_gpu_conditioning_hash(enabled=False):
                        changed = vae.encode(x + 1).latent_dist.mean
                nested = vae.encode(x + 1).latent_dist.mean
                assert vae.calls == 3
                raise RuntimeError("leave dense branch")
        with use_gpu_conditioning_hash(enabled=False):
            disabled = vae.encode(x + 1).latent_dist.mean
        restored = vae.encode(x).latent_dist.mean
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(restored, expected, rtol=0, atol=0)
    torch.testing.assert_close(nested, changed, rtol=0, atol=0)
    torch.testing.assert_close(disabled, changed, rtol=0, atol=0)
    assert vae.calls == 4
    assert cache.hits == 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
