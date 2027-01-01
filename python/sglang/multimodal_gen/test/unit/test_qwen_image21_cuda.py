# SPDX-License-Identifier: Apache-2.0
"""Request-scoped prefix KV and graph replay regression tests; no checkpoint needed."""

import json
import weakref
from copy import deepcopy

import pytest
import torch
from diffusers.models.normalization import RMSNorm as ReferenceRMSNorm
from safetensors.torch import save_file

from sglang.kernels.ops.diffusion import BitExactFusionGate
from sglang.multimodal_gen.configs.models.dits.qwenimage21 import (
    QwenImage21ArchConfig,
    QwenImage21DitConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.qwen_image21 import (
    QwenImage21PipelineConfig,
)
from sglang.multimodal_gen.configs.sample.qwenimage21 import QwenImage21SamplingParams
from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
    DiffusionBreakableCudaGraphRunner,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    maybe_init_distributed_environment_and_model_parallel,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits import qwen_image21 as model_module
from sglang.multimodal_gen.runtime.models.dits.qwen_image21 import (
    QwenImage21Transformer2DModel,
    build_layout,
)
from sglang.multimodal_gen.runtime.models.encoders.text_encoder_graphs import (
    TextEncoderGraphs,
)
from sglang.multimodal_gen.runtime.pipelines.qwen_image21 import QwenImage21Pipeline
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    DenoisingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.qwen_image21 import (
    QwenImage21DenoisingStage,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import (
    ServerArgs,
    set_global_server_args,
)
from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
    ensure_distributed_env_defaults,
)
from sglang.srt.model_executor.prefill_only import prefill_only

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform.is_cuda()),
    reason="requires NVIDIA CUDA fusions",
)


@pytest.fixture(scope="module")
def model():
    config = QwenImage21DitConfig(
        arch_config=QwenImage21ArchConfig(
            in_channels=4,
            out_channels=4,
            num_layers=3,
            num_attention_heads=4,
            attention_head_dim=32,
            context_in_dim=16,
            mlp_ratio=2,
            axes_dims_rope=(8, 12, 12),
        )
    )
    args = ServerArgs(
        model_path="Qwen/Qwen-Image-2.1",
        num_gpus=1,
        pipeline_config=QwenImage21PipelineConfig(dit_config=config),
        attention_backend="torch_sdpa",
    )
    set_global_server_args(args)
    if not model_parallel_is_initialized():
        ensure_distributed_env_defaults()
        maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=1)
    torch.manual_seed(42)
    model = QwenImage21Transformer2DModel(config, {}).cuda().eval()
    # Parallel linear layers allocate empty weights for checkpoint loading.
    for name, param in model.named_parameters():
        torch.nn.init.normal_(param, std=0.02)
        if name.endswith(("norm_q.weight", "norm_k.weight")):
            torch.nn.init.ones_(param)
    return model


@pytest.fixture
def bf16_model(model):
    # parallel modules own process groups and cannot be deep-copied
    config = QwenImage21DitConfig(arch_config=model.config)
    result = QwenImage21Transformer2DModel(config, {}).cuda().bfloat16().eval()
    result.load_state_dict(model.state_dict())
    return result


def inputs(seed, edit):
    torch.manual_seed(seed)
    slots = [False] * 3 + ([True, False, False] if edit else [])
    shapes = ([(1, 2, 4)] if edit else []) + [(1, 4, 4)]
    return dict(
        hidden_states=torch.randn(1, 16, 4, device="cuda"),
        encoder_hidden_states=torch.randn(1, len(slots), 16, device="cuda"),
        condition_latents=torch.randn(1, 8, 4, device="cuda") if edit else None,
        layouts=[build_layout(slots, shapes, (8, 12, 12), "cuda")],
        prefix_caches=[[{} for _ in range(3)]],
        timestep=torch.tensor([700.0], device="cuda"),
    )


def batched_inputs(samples):
    max_length = max(sample["encoder_hidden_states"].shape[1] for sample in samples)
    return dict(
        hidden_states=torch.cat([sample["hidden_states"] for sample in samples]),
        encoder_hidden_states=torch.cat(
            [
                torch.nn.functional.pad(
                    sample["encoder_hidden_states"],
                    (0, 0, 0, max_length - sample["encoder_hidden_states"].shape[1]),
                )
                for sample in samples
            ]
        ),
        condition_latents=(
            torch.cat([sample["condition_latents"] for sample in samples])
            if samples[0]["condition_latents"] is not None
            else None
        ),
        layouts=[sample["layouts"][0] for sample in samples],
        prefix_caches=[sample["prefix_caches"][0] for sample in samples],
        timestep=torch.cat([sample["timestep"] for sample in samples]),
    )


@pytest.mark.parametrize("edit", [False, True])
@torch.no_grad()
def test_batched_targets_preserve_ragged_prefixes_and_cache_ownership(model, edit):
    samples = [inputs(seed, edit) for seed in (5, 9)]
    slots = [False] * 5 + ([True, False, False] if edit else [])
    samples[1]["encoder_hidden_states"] = torch.randn(1, len(slots), 16, device="cuda")
    samples[1]["layouts"] = [
        build_layout(
            slots, ([(1, 2, 4)] if edit else []) + [(1, 4, 4)], (8, 12, 12), "cuda"
        )
    ]
    batch = batched_inputs(deepcopy(samples))
    for timestep in (700, 300, 10):
        for sample in samples:
            sample["timestep"].fill_(timestep)
        batch["timestep"].fill_(timestep)
        with set_forward_context(None, None):
            expected = torch.cat([model(**sample) for sample in samples])
        calls = []
        handles = [
            block.register_forward_pre_hook(
                lambda module, args: calls.append(args[0].shape)
            )
            for block in model.transformer_blocks
        ]
        try:
            with set_forward_context(None, None):
                actual = model(**batch)
        finally:
            for handle in handles:
                handle.remove()
        assert calls == [torch.Size([2, 16, model.hidden_size])] * len(
            model.transformer_blocks
        )
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
        for sample, caches in zip(samples, batch["prefix_caches"], strict=True):
            for cache, reference in zip(
                caches, sample["prefix_caches"][0], strict=True
            ):
                torch.testing.assert_close(
                    cache["key"], reference["key"], atol=0, rtol=0
                )
                torch.testing.assert_close(
                    cache["value"], reference["value"], atol=0, rtol=0
                )
        assert (
            batch["prefix_caches"][0][0]["key"].data_ptr()
            != batch["prefix_caches"][1][0]["key"].data_ptr()
        )


def test_bf16_qk_norm_matches_reference(model):
    norm = deepcopy(model.transformer_blocks[0].attn.norm_q).bfloat16()
    reference = ReferenceRMSNorm(32, eps=1e-6).cuda().bfloat16()
    weight = torch.linspace(0.3, 1.7, 32, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(2, 8, 4, 32, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(weight)
        reference.weight.copy_(weight)
        torch.testing.assert_close(norm(x), reference(x), atol=0, rtol=0)


def _save_lora_and_add_delta(reference, path, adapter_format):
    """Save a rank-2 LoRA in a published checkpoint layout and add its delta to reference."""
    scale, metadata = 1.0, None
    if adapter_format == "diffusers_metadata_alpha":
        # diffusers keeps alpha only in this JSON blob; alpha 4 over rank 2 doubles B @ A.
        scale = 2.0
        packed = {"transformer.r": 2, "transformer.lora_alpha": 4}
        metadata = {"lora_adapter_metadata": json.dumps(packed)}
    fused = adapter_format == "comfyui_fused_gate_up"
    prefix = "diffusion_model." if fused else "transformer."
    weights = {}
    for name in ("transformer_blocks.0.attn.to_q", "transformer_blocks.0.img_mlp.out"):
        layer = reference.get_submodule(name)
        a = torch.randn(2, layer.weight.shape[1], device="cuda") * 0.2
        b = torch.randn(layer.weight.shape[0], 2, device="cuda") * 0.2
        weights[f"{prefix}{name}.lora_A.weight"] = a.cpu()
        weights[f"{prefix}{name}.lora_B.weight"] = b.cpu()
        layer.weight.add_(scale * (b @ a))
    if fused:
        # ComfyUI's native checkpoint fuses the SwiGLU inputs row-wise as [gate; up].
        mlp = reference.transformer_blocks[1].img_mlp
        a = torch.randn(2, mlp.gate_layer.weight.shape[1], device="cuda") * 0.2
        b = torch.randn(2 * mlp.gate_layer.weight.shape[0], 2, device="cuda") * 0.2
        weights[f"{prefix}transformer_blocks.1.img_mlp.gate_up.lora_A.weight"] = a.cpu()
        weights[f"{prefix}transformer_blocks.1.img_mlp.gate_up.lora_B.weight"] = b.cpu()
        gate, up = b.chunk(2, dim=0)
        mlp.gate_layer.weight.add_(gate @ a)
        mlp.proj.weight.add_(up @ a)
    save_file(weights, str(path), metadata=metadata)


@pytest.mark.parametrize(
    "adapter_format",
    ["diffusers", "diffusers_metadata_alpha", "comfyui_fused_gate_up"],
)
@pytest.mark.parametrize("merge_mode", ["dynamic", "merge"])
@torch.no_grad()
def test_published_lora_layouts_match_weight_delta_and_restore_base(
    model, tmp_path, monkeypatch, merge_mode, adapter_format
):
    """Fused gate_up rows and metadata-only alpha must reach the layers, not be dropped."""
    # Reuse loaded native components, then exercise the real adapter loader.
    monkeypatch.setattr(ComposedPipelineBase, "__init__", lambda self: None)
    pipeline = object.__new__(QwenImage21Pipeline)
    config = QwenImage21DitConfig(arch_config=model.config)
    pipeline.server_args = ServerArgs(
        model_path="Qwen/Qwen-Image-2.1",
        num_gpus=1,
        pipeline_config=QwenImage21PipelineConfig(dit_config=config),
        attention_backend="torch_sdpa",
    )
    set_global_server_args(pipeline.server_args)
    actual_model = QwenImage21Transformer2DModel(config, {}).cuda().eval()
    reference = QwenImage21Transformer2DModel(config, {}).cuda().eval()
    for loaded in (actual_model, reference):
        loaded.load_state_dict(model.state_dict())
    pipeline.modules = {"transformer": actual_model}
    pipeline.__init__()
    adapter = tmp_path / "adapter.safetensors"
    _save_lora_and_add_delta(reference, adapter, adapter_format)
    kwargs = dict(inputs(5, False), prefix_caches=None)
    with set_forward_context(None, None):
        baseline = actual_model(**kwargs)
        expected = reference(**kwargs)
        pipeline.set_lora(
            "test", str(adapter), target="transformer", merge_mode=merge_mode
        )
        assert pipeline.is_lora_effective("transformer")
        actual = actual_model(**kwargs)
        assert not torch.equal(actual, baseline)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        pipeline.unmerge_lora_weights("transformer")
        torch.testing.assert_close(actual_model(**kwargs), baseline, atol=0, rtol=0)


@pytest.mark.parametrize("edit", [False, True])
def test_cached_prefix_matches_full_recomputation(model, edit):
    kwargs = inputs(5, edit)
    with torch.no_grad(), set_forward_context(None, None):
        model(**kwargs)
        prefix_length = kwargs["layouts"][0]["prefix_rope"].shape[0]
        for cache in kwargs["prefix_caches"][0]:
            for tensor in cache.values():
                assert tensor.shape[1] == prefix_length
                assert (
                    tensor.untyped_storage().nbytes()
                    == tensor.numel() * tensor.element_size()
                )
        keys = [layer["key"].clone() for layer in kwargs["prefix_caches"][0]]
        kwargs["timestep"].fill_(300.0)
        actual = model(**kwargs)
        expected = model(**dict(kwargs, prefix_caches=None))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for key, cache in zip(keys, kwargs["prefix_caches"][0], strict=True):
        torch.testing.assert_close(key, cache["key"], atol=0, rtol=0)


@pytest.mark.parametrize("edit", [False, True])
@pytest.mark.parametrize("sample_count", [1, 2])
def test_graph_replay_uses_new_request_prefix(model, edit, sample_count):
    first = batched_inputs([inputs(5 + i, edit) for i in range(sample_count)])
    second = batched_inputs([inputs(9 + i, edit) for i in range(sample_count)])
    for kwargs in (first, second):
        kwargs["encoder_hidden_states_mask"] = torch.ones(
            kwargs["encoder_hidden_states"].shape[:2], device="cuda", dtype=torch.bool
        )
    stage = object.__new__(QwenImage21DenoisingStage)
    runner = DiffusionBreakableCudaGraphRunner(model, torch.device("cuda"))
    try:
        with (
            torch.no_grad(),
            set_forward_context(
                None,
                None,
                Req(sampling_params=QwenImage21SamplingParams(), is_warmup=True),
            ),
        ):
            model(**first)
            stage._bcg_run(runner, first, model)
        # warmup captures every text bucket for a single cached prefix
        captured = len(stage._bcg_text_buckets()) if sample_count == 1 else 1
        assert len(runner.entries) == captured
        with (
            torch.no_grad(),
            set_forward_context(
                None,
                None,
                Req(sampling_params=QwenImage21SamplingParams()),
            ),
        ):
            model(**second)
            expected = model(**second)
            actual = stage._bcg_run(runner, second, model)
        assert len(runner.entries) == captured
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    finally:
        runner.reset()


@pytest.mark.parametrize("edit", [False, True])
@torch.no_grad()
def test_bf16_fusions_match_eager_prefill_and_cached_steps(
    bf16_model, edit, monkeypatch
):
    actual_model = bf16_model
    kwargs = inputs(5, edit)
    for key in (
        "hidden_states",
        "encoder_hidden_states",
        "condition_latents",
        "timestep",
    ):
        if kwargs[key] is not None:
            kwargs[key] = kwargs[key].bfloat16()
    reference_kwargs = deepcopy(kwargs)
    expected = []
    disabled = BitExactFusionGate("reference")
    disabled.disable()
    with monkeypatch.context() as reference, set_forward_context(None, None):
        reference.setattr(model_module, "_SILU_MUL_FUSION", disabled)
        reference.setattr(
            model_module,
            "residual_gate_add",
            lambda residual, update, gate: residual + gate * update,
        )
        for timestep in (700, 300, 10):
            reference_kwargs["timestep"].fill_(timestep)
            expected.append(actual_model(**reference_kwargs))

    gate = BitExactFusionGate("test SiLU-mul")
    monkeypatch.setattr(model_module, "_SILU_MUL_FUSION", gate)
    with set_forward_context(None, None):
        for timestep, output in zip((700, 300, 10), expected, strict=True):
            kwargs["timestep"].fill_(timestep)
            torch.testing.assert_close(actual_model(**kwargs), output, atol=0, rtol=0)
    assert gate.verified and not gate.disabled
    for actual, reference in zip(
        kwargs["prefix_caches"][0], reference_kwargs["prefix_caches"][0], strict=True
    ):
        for key in ("key", "value"):
            torch.testing.assert_close(actual[key], reference[key], atol=0, rtol=0)

    runner = DiffusionBreakableCudaGraphRunner(actual_model, torch.device("cuda"))
    try:
        with set_forward_context(None, None):
            assert runner.capture(**kwargs)
            kwargs["hidden_states"].add_(0.1)
            expected = actual_model(**kwargs)
            torch.testing.assert_close(runner(**kwargs), expected, atol=0, rtol=0)
    finally:
        runner.reset()


@torch.no_grad()
def test_silu_fusion_mismatch_restores_eager(bf16_model, monkeypatch):
    mlp = bf16_model.transformer_blocks[0].img_mlp
    x = torch.randn(1, 16, 128, device="cuda", dtype=torch.bfloat16)
    gate = BitExactFusionGate("test mismatch")
    monkeypatch.setattr(model_module, "_SILU_MUL_FUSION", gate)
    monkeypatch.setattr(
        model_module, "fused_silu_mul_bitexact", lambda a, b: torch.zeros_like(a)
    )
    with set_forward_context(None, None):
        expected = mlp.out(
            torch.nn.functional.silu(mlp.gate_layer(x)[0]) * mlp.proj(x)[0]
        )[0]
        torch.testing.assert_close(mlp(x), expected, atol=0, rtol=0)
        assert gate.disabled and not gate.verified
        torch.testing.assert_close(mlp(x), expected, atol=0, rtol=0)


@pytest.fixture
def bf16_model_hd128(model):
    # head_dim 128 is what the CUDA Q/K norm + RoPE + KV packing kernel addresses;
    # the shared fixture's head_dim 32 never reaches it.
    config = QwenImage21DitConfig(
        arch_config=QwenImage21ArchConfig(
            in_channels=4,
            out_channels=4,
            num_layers=2,
            num_attention_heads=2,
            attention_head_dim=128,
            context_in_dim=16,
            mlp_ratio=2,
            axes_dims_rope=(16, 56, 56),
        )
    )
    torch.manual_seed(7)
    result = QwenImage21Transformer2DModel(config, {}).cuda().bfloat16().eval()
    for name, param in result.named_parameters():
        torch.nn.init.normal_(param, std=0.02)
        if name.endswith(("norm_q.weight", "norm_k.weight")):
            torch.nn.init.normal_(param, mean=1.0, std=0.1)
    result.post_load_weights()
    return result


def inputs_hd128(seed, edit):
    torch.manual_seed(seed)
    slots = [False] * 3 + ([True, False, False] if edit else [])
    shapes = ([(1, 2, 4)] if edit else []) + [(1, 4, 4)]
    kwargs = dict(
        hidden_states=torch.randn(1, 16, 4, device="cuda"),
        encoder_hidden_states=torch.randn(1, len(slots), 16, device="cuda"),
        condition_latents=torch.randn(1, 8, 4, device="cuda") if edit else None,
        layouts=[build_layout(slots, shapes, (16, 56, 56), "cuda")],
        prefix_caches=[[{} for _ in range(2)]],
        timestep=torch.tensor([700.0], device="cuda"),
    )
    for key in (
        "hidden_states",
        "encoder_hidden_states",
        "condition_latents",
        "timestep",
    ):
        if kwargs[key] is not None:
            kwargs[key] = kwargs[key].bfloat16()
    return kwargs


@pytest.mark.parametrize("edit", [False, True])
@torch.no_grad()
def test_cuda_qk_rope_pack_matches_eager_prefill_and_cached_steps(
    bf16_model_hd128, edit, monkeypatch
):
    # The CUDA Q/K norm + RoPE + KV packing path must reproduce the Triton/eager
    # chain bit for bit on the prefill step, on cached steps and under BCG replay.
    actual_model = bf16_model_hd128
    kwargs = inputs_hd128(11, edit)
    reference_kwargs = deepcopy(kwargs)
    expected = []
    disabled = BitExactFusionGate("reference")
    disabled.disable()
    with monkeypatch.context() as reference, set_forward_context(None, None):
        reference.setattr(model_module, "_QK_ROPE_CUDA_FUSION", disabled)
        reference.setattr(model_module, "_KV_PACK_CUDA_FUSION", disabled)
        reference.setattr(model_module, "_KV_PROJECT_INTO_FUSION", disabled)
        reference.setattr(model_module, "_QKV_PACK_FUSION", disabled)
        for timestep in (700, 300, 10):
            reference_kwargs["timestep"].fill_(timestep)
            expected.append(actual_model(**reference_kwargs))

    qk_gate = BitExactFusionGate("test CUDA Q/K norm + RoPE")
    kv_gate = BitExactFusionGate("test CUDA KV packing")
    project_gate = BitExactFusionGate("test K/V projection into buffers")
    qkv_gate = BitExactFusionGate("test packed Q/K/V projection")
    monkeypatch.setattr(model_module, "_QK_ROPE_CUDA_FUSION", qk_gate)
    monkeypatch.setattr(model_module, "_KV_PACK_CUDA_FUSION", kv_gate)
    monkeypatch.setattr(model_module, "_KV_PROJECT_INTO_FUSION", project_gate)
    monkeypatch.setattr(model_module, "_QKV_PACK_FUSION", qkv_gate)
    with set_forward_context(None, None):
        for timestep, output in zip((700, 300, 10), expected, strict=True):
            kwargs["timestep"].fill_(timestep)
            torch.testing.assert_close(actual_model(**kwargs), output, atol=0, rtol=0)
    # The CUDA kernels are exact by construction and must have engaged.
    for gate in (qk_gate, kv_gate):
        assert gate.verified and not gate.disabled, gate.name
    # The packed and the direct-write projections are GEMM re-plumbings whose
    # first-sight compare depends on cuBLAS picking the same kernel for both
    # shapes; where it does not, the gate declines and the next tier takes over
    # (the outputs above are bit-exact either way). When the packed projection
    # verified, it supersedes the per-layer direct write, which never attempts.
    assert qkv_gate.verified or qkv_gate.disabled
    if qkv_gate.verified:
        assert not project_gate.verified and not project_gate.disabled
    else:
        assert project_gate.verified or project_gate.disabled
    for actual, reference in zip(
        kwargs["prefix_caches"][0], reference_kwargs["prefix_caches"][0], strict=True
    ):
        for key in ("key", "value"):
            torch.testing.assert_close(actual[key], reference[key], atol=0, rtol=0)
            # an image prefix lives in the packed buffer it is attended from;
            # a text prefix is a compact copy that pins nothing else
            storage = actual[key].untyped_storage()
            if edit and qkv_gate.verified:
                assert storage.data_ptr() == actual["qkv"].untyped_storage().data_ptr()
            else:
                assert (
                    storage.nbytes() == actual[key].numel() * actual[key].element_size()
                )

    runner = DiffusionBreakableCudaGraphRunner(actual_model, torch.device("cuda"))
    try:
        with set_forward_context(None, None):
            assert runner.capture(**kwargs)
            kwargs["hidden_states"].add_(0.1)
            expected = actual_model(**kwargs)
            torch.testing.assert_close(runner(**kwargs), expected, atol=0, rtol=0)
    finally:
        runner.reset()


def prompt_inputs_hd128(seed, text_tokens):
    kwargs = inputs_hd128(seed, False)
    kwargs["encoder_hidden_states"] = torch.randn(
        1, text_tokens, 16, device="cuda", dtype=torch.bfloat16
    )
    kwargs["layouts"] = [
        build_layout([False] * text_tokens, [(1, 4, 4)], (16, 56, 56), "cuda")
    ]
    return kwargs


@pytest.mark.parametrize("edit", [False, True])
@torch.no_grad()
def test_cached_steps_copy_the_prefix_only_for_text(
    bf16_model_hd128, edit, monkeypatch
):
    # Cached steps of an image prefix project into the buffer kept by the prefill and
    # write only the target rows; a text prefix is still copied into a fresh buffer.
    for name in ("_QK_ROPE_CUDA_FUSION", "_KV_PACK_CUDA_FUSION", "_QKV_PACK_FUSION"):
        monkeypatch.setattr(model_module, name, BitExactFusionGate(f"test {name}"))
    packs = []
    original = model_module.qknorm_complex_rope_pack_

    def record(q, k_out, v_out, *args):
        packs.append((args[3].shape[1], k_out.untyped_storage().data_ptr()))
        return original(q, k_out, v_out, *args)

    monkeypatch.setattr(model_module, "qknorm_complex_rope_pack_", record)
    kwargs = inputs_hd128(13, edit)
    with set_forward_context(None, None):
        for timestep in (700, 300, 10):
            kwargs["timestep"].fill_(timestep)
            bf16_model_hd128(**kwargs)
    if not model_module._QKV_PACK_FUSION.verified:
        pytest.skip("cuBLAS picked a different kernel for the packed projection")
    caches = kwargs["prefix_caches"][0]
    prefill, cached = packs[: len(caches)], packs[len(caches) :]
    prefix_rows = caches[0]["key"].shape[1]
    assert [rows for rows, _ in prefill] == [prefix_rows] * len(caches)
    if edit:
        kept = [cache["qkv"].untyped_storage().data_ptr() for cache in caches]
        assert cached == [(0, ptr) for ptr in kept] * 2
    else:
        assert all("qkv" not in cache for cache in caches)
        assert [rows for rows, _ in cached] == [prefix_rows] * 2 * len(caches)


@pytest.mark.parametrize("kv_pack", ["cuda", "triton", "eager"])
@torch.inference_mode()
def test_padded_prefix_replays_one_graph_across_prompt_lengths(
    bf16_model_hd128, monkeypatch, kv_pack
):
    # each K/V packing path must skip the pad rows so the replay matches the
    # unpadded eager forward bit for bit
    disabled = BitExactFusionGate("reference")
    disabled.disable()
    if kv_pack != "cuda":
        monkeypatch.setattr(model_module, "_KV_PACK_CUDA_FUSION", disabled)
    if kv_pack == "eager":
        monkeypatch.setattr(model_module, "_KV_ROPE_FUSION", disabled)
    monkeypatch.setattr(
        DenoisingStage, "_bcg_text_buckets", staticmethod(lambda: (8, 16))
    )
    model = bf16_model_hd128
    stage = object.__new__(QwenImage21DenoisingStage)
    runner = DiffusionBreakableCudaGraphRunner(model, torch.device("cuda"))
    replays = []
    replay = runner.replay
    monkeypatch.setattr(
        runner,
        "replay",
        lambda entry, kwargs: replays.append(entry) or replay(entry, kwargs),
    )
    try:
        warmup = prompt_inputs_hd128(3, 4)
        with set_forward_context(
            None,
            None,
            Req(sampling_params=QwenImage21SamplingParams(), is_warmup=True),
        ):
            model(**warmup)
            stage._bcg_run(runner, warmup, model)
        assert len(runner.entries) == 2
        replays.clear()
        # Reuse the same 16-row graph for text and image-conditioned prefixes.
        lengths = (2, 7, 8, 13, None, 16, 2)
        for seed, text_tokens in enumerate(lengths, start=20):
            kwargs = (
                inputs_hd128(seed, True)
                if text_tokens is None
                else prompt_inputs_hd128(seed, text_tokens)
            )
            with set_forward_context(
                None,
                None,
                Req(
                    sampling_params=QwenImage21SamplingParams(),
                    extra={
                        "qwen21_positive": {"prefix_caches": kwargs["prefix_caches"]}
                    },
                ),
            ):
                model(**kwargs)
                for timestep in (300.0, 100.0):
                    kwargs["timestep"].fill_(timestep)
                    expected = model(**kwargs)
                    padded = stage._bcg_pad_prompt_kwargs(kwargs, current_model=model)
                    torch.testing.assert_close(
                        model(**padded), expected, atol=0, rtol=0
                    )
                    actual = stage._bcg_run(runner, kwargs, model)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            first, second = replays[-2:]
            assert first is second
            assert first.static_kwargs["prefix_pad"].device.type == "cpu"
            owner, version, _ = first.readonly[id(first.static_kwargs["prefix_kv"])]
            assert owner() is padded["prefix_kv"]
            assert version == padded["prefix_kv"]._version
            packed = weakref.ref(padded["prefix_kv"])
            del kwargs, padded
            assert packed() is None  # captured graphs must not retain request storage
        assert len(replays) == 2 * len(lengths)
        assert len(runner.entries) == 2
    finally:
        runner.reset()


@torch.no_grad()
def test_cuda_kv_pack_mismatch_restores_reference(bf16_model_hd128, monkeypatch):
    # A kernel that disagrees with the reference must disable itself and leave
    # the model output on the Triton/eager chain.
    kwargs = inputs_hd128(12, False)
    reference_kwargs = deepcopy(kwargs)
    disabled = BitExactFusionGate("reference")
    disabled.disable()
    with monkeypatch.context() as reference, set_forward_context(None, None):
        reference.setattr(model_module, "_QK_ROPE_CUDA_FUSION", disabled)
        reference.setattr(model_module, "_KV_PACK_CUDA_FUSION", disabled)
        reference.setattr(model_module, "_QKV_PACK_FUSION", disabled)
        expected = bf16_model_hd128(**reference_kwargs)

    kv_gate = BitExactFusionGate("test mismatched KV packing")
    monkeypatch.setattr(model_module, "_KV_PACK_CUDA_FUSION", kv_gate)
    monkeypatch.setattr(model_module, "_QK_ROPE_CUDA_FUSION", disabled)

    def corrupt(q, k_out, v_out, *args):
        v_out.zero_()

    monkeypatch.setattr(model_module, "qknorm_complex_rope_pack_", corrupt)
    with set_forward_context(None, None):
        torch.testing.assert_close(bf16_model_hd128(**kwargs), expected, atol=0, rtol=0)
    assert kv_gate.disabled and not kv_gate.verified


@torch.no_grad()
def test_packed_qkv_weights_share_storage_and_survive_in_place_updates(
    bf16_model_hd128,
):
    # pack_qkv_weights must keep parameter names/values and alias the packed buffer,
    # so a merge-mode LoRA delta written into to_q.weight is what the packed GEMM sees.
    attn = bf16_model_hd128.transformer_blocks[0].attn
    packed = attn.packed_qkv_weight()
    assert packed is not None
    rows = attn.to_q.weight.shape[0]
    assert torch.equal(packed[:rows], attn.to_q.weight)
    assert torch.equal(packed[rows : 2 * rows], attn.to_k.weight)
    assert torch.equal(packed[2 * rows :], attn.to_v.weight)
    keys = set(bf16_model_hd128.state_dict().keys())
    assert "transformer_blocks.0.attn.to_q.weight" in keys
    assert not any("qkv_weight" in key for key in keys)
    before = packed[:rows].clone()
    attn.to_q.weight.add_(1.0)
    assert torch.equal(attn.packed_qkv_weight()[:rows], before + 1.0)
    attn.to_q.weight.sub_(1.0)
    # An offload round trip must not pin the shared CUDA storage: nothing on the
    # module keeps a device tensor once the parameters moved, and the shared
    # views come back with the weights.
    attn.to("cpu")
    assert attn.packed_qkv_weight() is None
    assert not any(
        isinstance(value, torch.Tensor) and value.is_cuda
        for value in vars(attn).values()
    )
    attn.to("cuda")
    packed = attn.packed_qkv_weight()
    assert packed is not None
    assert torch.equal(packed[:rows], attn.to_q.weight)
    assert torch.equal(packed[2 * rows :], attn.to_v.weight)


@pytest.mark.usefixtures("srt_runtime")
@torch.no_grad()
def test_text_encoder_graphs_replay_bit_exact_and_follow_weights():
    # A toy text-only forward: the second request of a length captures, later ones
    # replay with the eager bits, and moved weights drop the stale graph.
    torch.manual_seed(0)
    encoder = torch.nn.Sequential(
        torch.nn.Embedding(64, 32), torch.nn.Linear(32, 32), torch.nn.GELU()
    ).cuda()

    def run(inputs):
        ids = inputs["input_ids"]
        positions = torch.arange(ids.shape[1], device=ids.device)
        with prefill_only([ids.shape[1]], positions) as batch:
            assert batch.seq_lens_cpu.device.type == "cpu"
            assert batch.seq_lens.device == batch.extend_seq_lens.device == ids.device
            return encoder(ids) * inputs["attention_mask"][..., None]

    def request(length, seed):
        generator = torch.Generator(device="cuda").manual_seed(seed)
        ids = torch.randint(0, 64, (1, length), device="cuda", generator=generator)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    graphs = TextEncoderGraphs()
    for step in range(4):
        inputs = request(7, step)
        assert torch.equal(graphs(encoder, inputs, run).clone(), run(inputs))
        assert list(graphs.graphs) == ([] if step == 0 else [7])
    # an image request stays eager
    image_inputs = {**request(7, 9), "pixel_values": torch.zeros(4, 8, device="cuda")}
    assert torch.equal(graphs(encoder, image_inputs, run), run(image_inputs))
    # replaced weights invalidate the captured addresses
    encoder[1].weight = torch.nn.Parameter(encoder[1].weight.clone() + 1)
    inputs = request(7, 10)
    assert torch.equal(graphs(encoder, inputs, run), run(inputs))
    assert not graphs.graphs


@pytest.fixture
def bf16_model_h4096(model):
    # Production hidden_size=4096 exercises the fused gated residual + LayerNorm path.
    config = QwenImage21DitConfig(
        arch_config=QwenImage21ArchConfig(
            in_channels=4,
            out_channels=4,
            num_layers=2,
            num_attention_heads=32,
            attention_head_dim=128,
            context_in_dim=16,
            mlp_ratio=1,
            axes_dims_rope=(16, 56, 56),
        )
    )
    torch.manual_seed(17)
    result = QwenImage21Transformer2DModel(config, {}).cuda().bfloat16().eval()
    for name, param in result.named_parameters():
        torch.nn.init.normal_(param, std=0.02)
        if name.endswith(("norm_q.weight", "norm_k.weight")):
            torch.nn.init.normal_(param, mean=1.0, std=0.1)
    result.post_load_weights()
    return result


@torch.no_grad()
def test_hidden4096_gated_resnorm_matches_eager_hooks_and_bcg(
    bf16_model_h4096, monkeypatch
):
    actual_model = bf16_model_h4096
    single = inputs_hd128(21, False)
    batched = batched_inputs([inputs_hd128(22, False), inputs_hd128(23, False)])
    ref_single = deepcopy(single)
    ref_batched = deepcopy(batched)

    disabled = BitExactFusionGate("reference")
    disabled.disable()
    expected_single = []
    with monkeypatch.context() as ref, set_forward_context(None, None):
        ref.setattr(model_module, "_GATED_RESNORM_FUSION", disabled)
        ref.setattr(model_module, "_GATED_RESNORM_OUTPUT_FUSION", disabled)
        for timestep in (700, 300):
            ref_single["timestep"].fill_(timestep)
            expected_single.append(actual_model(**ref_single))
        expected_batched = actual_model(**ref_batched)

    resnorm_gate = BitExactFusionGate("test Qwen21 gated resnorm")
    out_gate = BitExactFusionGate("test Qwen21 output gated resnorm")
    monkeypatch.setattr(model_module, "_GATED_RESNORM_FUSION", resnorm_gate)
    monkeypatch.setattr(model_module, "_GATED_RESNORM_OUTPUT_FUSION", out_gate)

    with set_forward_context(None, None):
        for timestep, expected in zip((700, 300), expected_single, strict=True):
            single["timestep"].fill_(timestep)
            torch.testing.assert_close(actual_model(**single), expected, atol=0, rtol=0)
        torch.testing.assert_close(
            actual_model(**batched), expected_batched, atol=0, rtol=0
        )

    assert resnorm_gate.verified and not resnorm_gate.disabled
    assert out_gate.verified and not out_gate.disabled

    # Attaching a forward_pre_hook must disable block-boundary deferral so hooks
    # always receive a Tensor with .shape while preserving bit-exact output.
    seen_shapes = []
    handle = actual_model.transformer_blocks[1].register_forward_pre_hook(
        lambda module, args: seen_shapes.append(args[0].shape)
    )
    try:
        with set_forward_context(None, None):
            hooked_out = actual_model(**single)
    finally:
        handle.remove()
    assert seen_shapes == [torch.Size([1, 16, 4096])]
    torch.testing.assert_close(hooked_out, expected_single[-1], atol=0, rtol=0)

    # BCG capture and replay must remain bit-exact with fused gated resnorm active.
    runner = DiffusionBreakableCudaGraphRunner(actual_model, torch.device("cuda"))
    try:
        with set_forward_context(None, None):
            assert runner.capture(**single)
            single["hidden_states"].add_(0.1)
            expected_replay = actual_model(**single)
            torch.testing.assert_close(
                runner(**single), expected_replay, atol=0, rtol=0
            )
    finally:
        runner.reset()


@torch.no_grad()
def test_hidden4096_gated_resnorm_mismatch_restores_eager(
    bf16_model_h4096, monkeypatch
):
    kwargs = inputs_hd128(25, False)
    ref_kwargs = deepcopy(kwargs)
    disabled = BitExactFusionGate("reference")
    disabled.disable()
    with monkeypatch.context() as ref, set_forward_context(None, None):
        ref.setattr(model_module, "_GATED_RESNORM_FUSION", disabled)
        ref.setattr(model_module, "_GATED_RESNORM_OUTPUT_FUSION", disabled)
        expected = bf16_model_h4096(**ref_kwargs)

    bad_gate = BitExactFusionGate("test mismatched gated resnorm")
    monkeypatch.setattr(model_module, "_GATED_RESNORM_FUSION", bad_gate)
    monkeypatch.setattr(
        model_module,
        "qwen21_gated_resnorm_raw",
        lambda r, u, g, s, eps: (torch.zeros_like(r), torch.zeros_like(r)),
    )
    with set_forward_context(None, None):
        torch.testing.assert_close(bf16_model_h4096(**kwargs), expected, atol=0, rtol=0)
    assert bad_gate.disabled and not bad_gate.verified


@torch.inference_mode()
def test_sm120_quack_swiglu_and_linear_fp64_parity_and_exact_fallback():
    from types import SimpleNamespace

    from sglang.multimodal_gen.test.quality_tier_admission import (
        assert_error_no_worse_than_reference,
    )

    if not model_module._is_sm120_quack_supported(0):
        pytest.skip("SM120 188-SM GPU with QuACK required")

    lossless_batch = SimpleNamespace(
        sampling_params=SimpleNamespace(quality="lossless")
    )
    exact_batch = SimpleNamespace(sampling_params=SimpleNamespace(quality="exact"))

    # 1. SwiGLU FP64 oracle parity + quality="exact" fallback
    for m in (1024, 4096):
        x = torch.randn(1, m, 4096, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(24576, 4096, device="cuda", dtype=torch.bfloat16) / 64.0
        with set_forward_context(
            None, None, forward_batch=exact_batch, quality="exact"
        ):
            assert model_module._try_sm120_quack_swiglu(x, w) is None
        with set_forward_context(
            None, None, forward_batch=lossless_batch, quality="lossless"
        ):
            out = model_module._try_sm120_quack_swiglu(x, w)
        assert out is not None
        g_b, u_b = torch.nn.functional.linear(x, w).chunk(2, dim=-1)
        baseline = torch.nn.functional.silu(g_b) * u_b
        g_r, u_r = torch.nn.functional.linear(x.double(), w.double()).chunk(2, dim=-1)
        reference_fp64 = torch.nn.functional.silu(g_r) * u_r
        assert_error_no_worse_than_reference(
            reference_fp64=reference_fp64, baseline=baseline, candidate=out
        )

    # 2. Packed QKV out= direct slice write preserves prefix rows and passes FP64 gate
    prefix, seq = 64, 1024
    x = torch.randn(seq, 4096, device="cuda", dtype=torch.bfloat16)
    w_qkv = torch.randn(12288, 4096, device="cuda", dtype=torch.bfloat16) / 64.0
    buf = torch.randn(1, prefix + seq, 12288, device="cuda", dtype=torch.bfloat16)
    prefix_orig = buf[:, :prefix].clone()
    with set_forward_context(
        None, None, forward_batch=lossless_batch, quality="lossless"
    ):
        written = model_module._try_sm120_quack_linear(x, w_qkv, out=buf[0, prefix:])
    assert written is not None
    assert torch.equal(buf[:, :prefix], prefix_orig)
    assert_error_no_worse_than_reference(
        reference_fp64=torch.nn.functional.linear(x.double(), w_qkv.double()),
        baseline=torch.nn.functional.linear(x, w_qkv),
        candidate=buf[0, prefix:],
    )

    # 3. Cold CUDA graph capture protection -> warm eager -> graph replay
    model_module._SM120_QUACK_WARMED.discard(("swiglu", 0, 256, 24576, 4096))
    x_g = torch.randn(1, 256, 4096, device="cuda", dtype=torch.bfloat16)
    w_g = torch.randn(24576, 4096, device="cuda", dtype=torch.bfloat16) / 64.0
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with (
        torch.cuda.stream(stream),
        set_forward_context(
            None, None, forward_batch=lossless_batch, quality="lossless"
        ),
    ):
        torch.nn.functional.linear(x_g, w_g)
        stream.synchronize()
        cold = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cold, stream=stream):
            cold_out = model_module._try_sm120_quack_swiglu(x_g, w_g)
            _ = torch.nn.functional.linear(x_g, w_g)
        assert cold_out is None
        warm_out = model_module._try_sm120_quack_swiglu(x_g, w_g)
        assert warm_out is not None
        hot = torch.cuda.CUDAGraph()
        with torch.cuda.graph(hot, stream=stream):
            hot_out = model_module._try_sm120_quack_swiglu(x_g, w_g)
        x_g.mul_(0.5)
        hot.replay()
        stream.synchronize()
        g_ref, u_ref = torch.nn.functional.linear(x_g.float(), w_g.float()).chunk(
            2, dim=-1
        )
        torch.testing.assert_close(
            hot_out.float(),
            torch.nn.functional.silu(g_ref) * u_ref,
            rtol=0.02,
            atol=0.03,
        )
