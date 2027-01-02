"""Pixtral vision tower on several images at once.

The tower packs every image's patches into one sequence. Each image must attend
only over its own patches, on every CUDA vision attention backend, so encoding
images together gives the same features as encoding them one at a time.
"""

import itertools

import pytest
import torch
from transformers import PixtralVisionConfig

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-large")

if not torch.cuda.is_available():
    pytest.skip("requires CUDA", allow_module_level=True)

from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.models import pixtral  # noqa: E402
from sglang.srt.runtime_context import reset_context  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402
from sglang.test.parallel_groups import publish  # noqa: E402

PATCH = 4
# Different shapes, so a leak across images cannot cancel out.
IMAGE_SIZES = [(24, 40), (36, 20), (16, 16)]

BACKENDS = [
    "triton_attn",
    pytest.param(
        "flashinfer_cudnn",
        marks=pytest.mark.skipif(
            torch.version.cuda is None, reason="cuDNN requires CUDA"
        ),
    ),
    pytest.param(
        "fa3",
        marks=pytest.mark.skipif(
            torch.cuda.get_device_capability()[0] != 9, reason="FA3 requires sm_90"
        ),
    ),
    "sdpa",
]


def _publish_backend(request, backend):
    reset_context()
    request.addfinalizer(reset_context)
    publish(
        ServerArgs(
            model_path="dummy",
            device="cuda",
            tp_size=1,
            mm_attention_backend=backend,
        ),
        role="test",
    )


def _randomize(model):
    model = model.to(torch.bfloat16).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(std=0.2)
    return model


@pytest.fixture
def tower(request):
    _publish_backend(request, request.param)
    head_dim = 128 if request.param == "flashinfer_cudnn" else 16
    config = PixtralVisionConfig(
        hidden_size=4 * head_dim,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        head_dim=head_dim,
        patch_size=PATCH,
        image_size=64,
    )
    torch.manual_seed(0)
    with torch.device("cuda"):
        model = pixtral.PixtralHFVisionModel(config, quant_config=None)
    return _randomize(model)


def _native_args(head_dim=16):
    return pixtral.VisionEncoderArgs(
        hidden_size=4 * head_dim,
        num_channels=3,
        image_size=64,
        patch_size=PATCH,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        rope_theta=10000.0,
        image_token_id=10,
    )


@pytest.fixture
def native_tower(request):
    """The mistral-native VisionTransformer that Mistral Large 4 uses."""
    _publish_backend(request, request.param)
    torch.manual_seed(0)
    head_dim = 128 if request.param == "flashinfer_cudnn" else 16
    with torch.device("cuda"):
        model = pixtral.VisionTransformer(_native_args(head_dim))
    return _randomize(model)


def _spy_attention(tower, monkeypatch):
    attn_kwargs = []
    for layer in tower.transformer.layers:

        def spy(*args, _forward=layer.attention.forward, **kwargs):
            attn_kwargs.append(kwargs)
            return _forward(*args, **kwargs)

        monkeypatch.setattr(layer.attention, "forward", spy)
    return attn_kwargs


def _assert_varlen_per_image(attn_kwargs, num_layers, counts):
    # Every attention layer must take the varlen path with one segment per image.
    cu_seqlens = [0, *itertools.accumulate(counts)]
    assert len(attn_kwargs) == num_layers
    for kwargs in attn_kwargs:
        assert kwargs.get("attention_mask") is None
        assert kwargs["cu_seqlens"].tolist() == cu_seqlens
        assert kwargs["forward_metadata"].cu_seqlens.tolist() == cu_seqlens


def _images():
    torch.manual_seed(1)
    return [torch.randn(3, h, w, device="cuda") for h, w in IMAGE_SIZES]


def _batch(images):
    height = max(img.shape[1] for img in images)
    width = max(img.shape[2] for img in images)
    batch = torch.zeros(len(images), 3, height, width, device="cuda")
    for i, img in enumerate(images):
        batch[i, :, : img.shape[1], : img.shape[2]] = img
    return batch


@pytest.mark.parametrize("tower", BACKENDS, indirect=True)
def test_images_encoded_together_match_one_at_a_time(tower, monkeypatch):
    images = _images()
    attn_kwargs = _spy_attention(tower, monkeypatch)

    with torch.inference_mode():
        together = tower(_batch(images), image_sizes=IMAGE_SIZES)[0]
        together_attn_kwargs = list(attn_kwargs)
        alone = [
            tower(img[None], image_sizes=[size])[0]
            for img, size in zip(images, IMAGE_SIZES)
        ]

    counts = [(h // PATCH) * (w // PATCH) for h, w in IMAGE_SIZES]
    _assert_varlen_per_image(
        together_attn_kwargs, len(tower.transformer.layers), counts
    )
    assert together.shape[0] == sum(counts)
    for got, want in zip(together.split(counts), alone):
        torch.testing.assert_close(got, want, atol=1e-2, rtol=1e-2)


# Mixed sizes encode one conv per image; equal sizes go through one batched conv.
@pytest.mark.parametrize(
    "sizes", [IMAGE_SIZES, [(16, 16), (16, 16)]], ids=["mixed", "same_shape"]
)
@pytest.mark.parametrize("native_tower", BACKENDS, indirect=True)
def test_native_tower_images_encoded_together_match_one_at_a_time(
    native_tower, sizes, monkeypatch
):
    torch.manual_seed(1)
    images = [torch.randn(1, 3, h, w, device="cuda") for h, w in sizes]
    attn_kwargs = _spy_attention(native_tower, monkeypatch)

    with torch.inference_mode():
        together = native_tower(images)[0]
        together_attn_kwargs = list(attn_kwargs)
        alone = [native_tower([img])[0] for img in images]

    counts = [(h // PATCH) * (w // PATCH) for h, w in sizes]
    _assert_varlen_per_image(
        together_attn_kwargs, len(native_tower.transformer.layers), counts
    )
    assert together.shape[0] == sum(counts)
    for got, want in zip(together.split(counts), alone):
        torch.testing.assert_close(got, want, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("native_tower", ["sdpa"], indirect=True)
def test_native_tower_rejects_an_image_past_its_rope_table(native_tower):
    """A patch grid wider or taller than image_size // patch_size has no RoPE rows;
    it must fail loudly instead of reading the next row's or another table's values."""
    with torch.inference_mode(), pytest.raises(ValueError, match="RoPE table"):
        native_tower([torch.randn(1, 3, 32, 72, device="cuda")])


@pytest.mark.skipif(torch.version.cuda is None, reason="Fused RoPE requires CUDA")
def test_fallback_rope_matches_the_fused_kernel():
    """Without the in-place kernel (fp32 model, ROCm, torch.compile), RoPE runs from
    complex frequencies prepared once per forward and must match the fused result."""
    torch.manual_seed(0)
    tokens, heads, head_dim = 12, 4, 16
    table = torch.randn(64, head_dim, device="cuda")
    ids = torch.randint(0, 64, (tokens,), device="cuda")
    q = torch.randn(tokens, heads, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    fused = pixtral._prepare_pixtral_rope(table, ids, dtype=torch.bfloat16)
    fallback = pixtral._prepare_pixtral_rope(table, ids, dtype=torch.float32)
    assert not fused[0].is_complex() and fallback[0].is_complex()
    want = pixtral._apply_pixtral_rotary_emb(q.clone(), k.clone(), fused, q.shape)
    got = pixtral._apply_pixtral_rotary_emb(q.float(), k.float(), fallback, q.shape)
    for g, w in zip(got, want):
        torch.testing.assert_close(g, w.float(), atol=3e-2, rtol=3e-2)


def test_native_tower_prepares_rope_once_under_rl_on_policy(request, monkeypatch):
    """RL on-policy mode rotates with fp32 complex frequencies (training parity) that are
    built once per forward and reach every block uncast, not per-block copies."""
    reset_context()
    request.addfinalizer(reset_context)
    with (
        envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(
            envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
        ),
        envs.SGLANG_VLM_CACHE_SIZE_MB.override(envs.SGLANG_VLM_CACHE_SIZE_MB.get()),
    ):
        publish(
            ServerArgs(
                model_path="dummy",
                device="cuda",
                tp_size=1,
                mm_attention_backend="sdpa",
                rl_on_policy_target="fsdp",
            ),
            role="test",
        )
    torch.manual_seed(0)
    with torch.device("cuda"):
        tower = _randomize(pixtral.VisionTransformer(_native_args()))
    seen = []

    def spy(q, k, freqs_cis):
        seen.append(freqs_cis)
        return rotate(q, k, freqs_cis=freqs_cis)

    rotate = pixtral.apply_rotary_emb_vit
    monkeypatch.setattr(pixtral, "apply_rotary_emb_vit", spy)
    with torch.inference_mode():
        tower([torch.randn(1, 3, 16, 16, device="cuda")])
    assert len(seen) == len(tower.transformer.layers)
    assert all(f is seen[0] for f in seen) and seen[0].dtype == torch.complex64


def test_native_tower_keeps_sdpa_for_an_fp32_model(request, monkeypatch):
    """FA4, FA3 and aiter reject fp32 inputs and the Triton kernel's fp32 dots run in
    TF32, so an fp32 model's native tower keeps a Triton default (A100) only when TF32
    matmuls are allowed, and picks SDPA otherwise."""
    _publish_backend(request, None)
    # The first table pins a CUDA platform; the ROCm cases below set their own.
    monkeypatch.setattr(pixtral, "_is_hip", False)
    prev_dtype = torch.get_default_dtype()
    prev_precision = torch.get_float32_matmul_precision()
    for default, dtype, precision, want_sdpa in (
        ("fa4", torch.float32, "high", True),
        ("aiter_attn", torch.float32, "high", True),
        ("fa4", torch.bfloat16, "highest", False),
        ("triton_attn", torch.float32, "high", False),
        ("triton_attn", torch.float32, "highest", True),
    ):
        monkeypatch.setattr(pixtral, "default_mm_attention_backend", lambda: default)
        torch.set_default_dtype(dtype)
        torch.set_float32_matmul_precision(precision)
        try:
            assert (pixtral._native_qkv_backend() == "sdpa") == want_sdpa
            if want_sdpa:
                with torch.device("cuda"):
                    block = pixtral.TransformerBlock(_native_args())
                assert block.attention.qkv_backend_name == "sdpa"
        finally:
            torch.set_default_dtype(prev_dtype)
            torch.set_float32_matmul_precision(prev_precision)
    # gfx90a (MI250) runs Triton's fp32 dots in fp32, so its Triton default stays.
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    try:
        monkeypatch.setattr(
            pixtral, "default_mm_attention_backend", lambda: "triton_attn"
        )
        monkeypatch.setattr(pixtral, "_is_hip", True)
        for capability, want_sdpa in (((9, 0), False), ((9, 4), True)):
            monkeypatch.setattr(pixtral, "get_device_capability", lambda: capability)
            assert (pixtral._native_qkv_backend() == "sdpa") == want_sdpa
    finally:
        torch.set_default_dtype(prev_dtype)
        torch.set_float32_matmul_precision(prev_precision)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
