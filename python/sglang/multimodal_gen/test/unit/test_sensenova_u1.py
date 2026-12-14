# SPDX-License-Identifier: Apache-2.0
import asyncio
import copy
import json
import math
import threading
import time
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from sglang.kernels.ops.diffusion.rope import rope_rotate_half_bitexact
from sglang.multimodal_gen.configs.pipeline_configs.sensenova_u1 import (
    SenseNovaU1PipelineConfig,
)
from sglang.multimodal_gen.configs.sample.sensenova_u1 import (
    SenseNovaU1SamplingParams,
)
from sglang.multimodal_gen.configs.sensenova_u1 import (
    SENSENOVA_U1_REQUEST_EXTRA_KEY,
)
from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.registry import (
    _get_config_info,
    get_model_info,
    get_non_diffusers_pipeline_name,
    is_registered_diffusion_model_path,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.utils import (
    process_generation_batch,
)
from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
from sglang.multimodal_gen.runtime.managers.scheduler import Scheduler
from sglang.multimodal_gen.runtime.models.sensenova_u1.loader import (
    assign_layer_devices,
    module_weight_bytes,
    place_model,
    shard_decoder_for_tensor_parallel,
)
from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify import (
    modeling_fm_modules,
    modeling_qwen3,
)
from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.configuration_neo_chat import (
    NEOChatConfig,
    NEOLLMConfig,
)
from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.configuration_neo_vit import (
    NEOVisionConfig,
)
from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.generation_graph import (
    generation_graph,
)
from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.modeling_neo_chat import (
    NEOChatModel,
    _copy_right_aligned_prefix_bnsd,
    _randn_with_seed,
    prepare_flash_kv_cache,
)
from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3MLP,
    _flash_or_sdpa,
    _sdpa_attn_func,
    apply_rotary_pos_emb,
    create_block_causal_mask,
    position_ids_from_indexes,
    rotate_half,
)
from sglang.multimodal_gen.runtime.pipelines_core.executors.pipeline_executor import (
    PipelineExecutor,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.input_validation import (
    InputValidationStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.sensenova_u1 import (
    SenseNovaU1GenerationStage,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.perf_logger import MemorySnapshot


class _FakeSenseNovaModel:
    def __init__(self):
        self.call_kwargs = None

    def t2i_generate(self, tokenizer, prompt, **kwargs):
        self.graph = generation_graph.get()
        self.call_kwargs = {"tokenizer": tokenizer, "prompt": prompt, **kwargs}
        sample = torch.tensor(
            [
                [
                    [[-1.0, 0.0], [0.5, 1.0]],
                    [[-1.0, 0.0], [0.5, 1.0]],
                    [[-1.0, 0.0], [0.5, 1.0]],
                ]
            ]
        )
        return sample.repeat(kwargs["batch_size"], 1, 1, 1)


class _FakeTokenizer:
    pad_token_id = None
    eos_token_id = 2

    def __call__(self, text, return_tensors):
        del return_tensors
        token_count = len(text.split()) + 1
        return {"input_ids": torch.arange(1, token_count + 1).unsqueeze(0)}


class _RecordingTraceContext:
    tracing_enable = True

    def __init__(self):
        self.finish_count = 0
        self.started_slices = []
        self.finished_slices = []

    def trace_req_finish(self):
        self.finish_count += 1

    def trace_slice_start(self, name, level=0):
        self.started_slices.append((name, level))

    def trace_slice_end(self, name, level=0, **kwargs):
        self.finished_slices.append((name, level))


class _SequentialTestExecutor(PipelineExecutor):
    def __init__(self, server_args, *, fail=False, fail_request_ids=None):
        super().__init__(server_args)
        self.fail = fail
        self.fail_request_ids = set(fail_request_ids or [])
        self.executed_requests = []

    def execute_group(self, stages, batches, server_args):
        for batch in batches:
            batch.metrics.record_stage("InputValidationStage", 0.125)
            batch.metrics.record_memory_snapshot(
                "after_validation",
                MemorySnapshot(
                    allocated_mb=100.0,
                    reserved_mb=200.0,
                    peak_allocated_mb=300.0,
                    peak_reserved_mb=400.0,
                ),
            )
        return batches

    def execute(self, stages, batch, server_args):
        self.executed_requests.append(batch)
        if self.fail or batch.request_id in self.fail_request_ids:
            raise RuntimeError(f"generation failed for {batch.request_id}")
        return OutputBatch(
            output_file_paths=[batch.output_file_name],
            metrics=batch.metrics,
        )


class _SequentialTestPipeline:
    def __init__(self, server_args, *, fail=False, fail_request_ids=None):
        self.input_stage = InputValidationStage()
        self.executor = _SequentialTestExecutor(
            server_args,
            fail=fail,
            fail_request_ids=fail_request_ids,
        )

    def forward_batch_sequentially(self, batches, server_args):
        return self.executor.execute_group_sequentially(
            [self.input_stage, object()], batches, server_args
        )


class _WorkerBackedSchedulerClient:
    def __init__(self, worker):
        self.worker = worker

    async def forward(self, batches):
        return next(self.worker.execute_forward_sequentially(batches))


def _force_generator_fallback(monkeypatch, device_type):
    original_generator = torch.Generator

    def unsupported_device_generator(device="cpu"):
        if torch.device(device).type == device_type:
            raise RuntimeError(f"Generator is unsupported on {device_type}")
        return original_generator(device)

    monkeypatch.setattr(torch, "Generator", unsupported_device_generator)


def test_sensenova_u1_randn_fallback_preserves_cpu_rng(monkeypatch):
    _force_generator_fallback(monkeypatch, "cpu")
    rng_state = torch.get_rng_state().clone()

    first = _randn_with_seed((2, 3), device="cpu", dtype=torch.float32, seed=17)
    second = _randn_with_seed((2, 3), device="cpu", dtype=torch.float32, seed=17)

    assert torch.equal(first, second)
    assert torch.equal(torch.get_rng_state(), rng_state)


def test_sensenova_u1_randn_supports_per_sample_seeds():
    actual = _randn_with_seed(
        (2, 3, 4), device=torch.device("cpu"), dtype=torch.float32, seed=[7, 19]
    )
    expected = torch.cat(
        [
            _randn_with_seed(
                (1, 3, 4),
                device=torch.device("cpu"),
                dtype=torch.float32,
                seed=seed,
            )
            for seed in (7, 19)
        ]
    )

    assert torch.equal(actual, expected)


def test_sensenova_u1_builds_padded_batched_text_inputs():
    model = SimpleNamespace(device=torch.device("cpu"))

    input_ids, indexes, attention_mask, valid_mask, prefix_lengths = (
        NEOChatModel._build_t2i_text_inputs(
            model, _FakeTokenizer(), ["short", "a much longer prompt"]
        )
    )

    assert input_ids.shape == (2, 5)
    assert indexes.shape == (2, 3, 5)
    assert prefix_lengths.tolist() == [2, 5]
    assert valid_mask.tolist() == [
        [True, True, False, False, False],
        [True, True, True, True, True],
    ]
    mask = attention_mask["full_attention"]
    assert mask.shape == (2, 1, 5, 5)
    assert torch.isneginf(mask[0, :, :, 2:]).all()
    assert torch.isfinite(mask[0, :, :, :2]).any()


def test_sensenova_u1_position_indexes_support_batched_inputs():
    indexes = torch.tensor(
        [
            [[0, 1], [0, 0], [0, 0]],
            [[4, 4], [0, 1], [0, 0]],
        ]
    )

    assert torch.equal(position_ids_from_indexes(indexes, 0), indexes[:, 0])
    assert torch.equal(
        position_ids_from_indexes(indexes[0], 1), indexes[0, 1].unsqueeze(0)
    )


def test_sensenova_u1_singleton_text_matches_valid_batched_tokens():
    model = SimpleNamespace(device=torch.device("cpu"))
    tokenizer = _FakeTokenizer()
    batched = NEOChatModel._build_t2i_text_inputs(
        model, tokenizer, ["short", "a much longer prompt"]
    )
    for i, prompt in enumerate(["short", "a much longer prompt"]):
        single = NEOChatModel._build_t2i_text_inputs(model, tokenizer, prompt)
        length = single[0].shape[1]
        assert torch.equal(batched[0][i, :length], single[0][0])
        assert torch.equal(batched[1][i, :, :length], single[1])
        assert torch.equal(
            batched[2]["full_attention"][i, :, :length, :length],
            single[2]["full_attention"][0],
        )


def test_sensenova_u1_block_causal_mask_rejects_padded_keys():
    indexes = torch.tensor([[0, 1, 2], [0, 1, 2]])
    valid = torch.tensor([[True, True, False], [True, True, True]])

    mask = create_block_causal_mask(indexes, valid)

    assert mask.shape == (2, 1, 3, 3)
    assert torch.isneginf(mask[0, :, :, 2]).all()
    assert mask[1, 0, 2, 2] == 0


def test_sensenova_u1_builds_per_sample_image_indexes():
    indexes = NEOChatModel._build_t2i_image_indexes(
        SimpleNamespace(),
        token_h=2,
        token_w=2,
        text_len=torch.tensor([2, 5]),
        device=torch.device("cpu"),
    )

    assert indexes.shape == (2, 3, 4)
    assert indexes[:, 0].tolist() == [[2, 2, 2, 2], [5, 5, 5, 5]]
    assert indexes[:, 1].tolist() == [[0, 0, 1, 1], [0, 0, 1, 1]]
    assert indexes[:, 2].tolist() == [[0, 1, 0, 1], [0, 1, 0, 1]]


def test_sensenova_u1_compacts_variable_length_kv_before_attention():
    generator = torch.Generator().manual_seed(29)
    q = torch.randn(2, 3, 4, 8, generator=generator)
    k = torch.randn(2, 8, 2, 8, generator=generator)
    v = torch.randn(2, 8, 2, 8, generator=generator)
    actual = _flash_or_sdpa(
        q,
        k,
        v,
        actual_seq_lengths_kv=[5, 8],
    )

    expected_short = _sdpa_attn_func(
        q[:1],
        torch.cat((k[:1, :2], k[:1, 5:]), dim=1),
        torch.cat((v[:1, :2], v[:1, 5:]), dim=1),
    )
    expected_long = _sdpa_attn_func(q[1:], k[1:], v[1:])
    torch.testing.assert_close(actual, torch.cat((expected_short, expected_long)))


def test_sensenova_u1_sdpa_masks_padded_prefix_keys():
    q = torch.tensor([[[[1.0, 0.0]]]])
    k = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]], [[1.0, 1.0]]]])
    v = torch.tensor([[[[2.0, 0.0]], [[0.0, 4.0]], [[100.0, 100.0]]]])
    key_mask = torch.tensor([[[[True, True, False]]]])

    actual = _sdpa_attn_func(q, k, v, attention_mask=key_mask)
    expected = _sdpa_attn_func(q, k[:, :2], v[:, :2])

    torch.testing.assert_close(actual, expected)


def test_sensenova_u1_right_aligns_bnsd_prefix_for_npu_fia():
    source = torch.tensor(
        [
            [[[1], [2], [99], [99], [99]]],
            [[[3], [4], [5], [6], [7]]],
        ]
    )
    destination = torch.zeros(2, 1, 8, 1, dtype=source.dtype)

    _copy_right_aligned_prefix_bnsd(destination, source, [2, 5])

    assert destination[:, 0, :5, 0].tolist() == [
        [0, 0, 0, 1, 2],
        [3, 4, 5, 6, 7],
    ]
    assert destination[:, :, 5:].eq(0).all()


@torch.no_grad()
def test_sensenova_u1_fused_dense_mlp_matches_original(monkeypatch):
    config = SimpleNamespace(
        hidden_size=16,
        intermediate_size=24,
        hidden_act="silu",
    )
    with torch.random.fork_rng():
        torch.manual_seed(37)
        mlp = Qwen3MLP(config).eval()
        hidden_states = torch.randn(2, 5, config.hidden_size)
        expected = mlp(hidden_states)

    monkeypatch.setattr(mlp, "_use_npu_fused_mlp", lambda _x: True)
    monkeypatch.setattr(
        modeling_qwen3,
        "npu_activation_ops",
        SimpleNamespace(
            swiglu=lambda x, dim=-1: (
                F.silu(x.chunk(2, dim=dim)[0]) * x.chunk(2, dim=dim)[1]
            )
        ),
        raising=False,
    )
    actual = mlp(hidden_states)

    torch.testing.assert_close(actual, expected)
    assert set(mlp.state_dict()) == {
        "gate_proj.weight",
        "up_proj.weight",
        "down_proj.weight",
    }
    assert (
        mlp.gate_proj.weight.untyped_storage().data_ptr()
        == mlp.up_proj.weight.untyped_storage().data_ptr()
    )


def test_sensenova_u1_batched_gqa_matches_unpadded_singletons():
    generator = torch.Generator().manual_seed(17)
    q = torch.randn(2, 3, 4, 8, generator=generator)
    k = torch.randn(2, 8, 2, 8, generator=generator)
    v = torch.randn(2, 8, 2, 8, generator=generator)
    valid = torch.ones(2, 8, dtype=torch.bool)
    valid[0, 2:5] = False
    attention_mask = valid[:, None, None, :].expand(-1, -1, q.shape[1], -1)

    actual = _sdpa_attn_func(q, k, v, attention_mask=attention_mask)

    for i in range(2):
        expected = _sdpa_attn_func(
            q[i : i + 1], k[i : i + 1, valid[i]], v[i : i + 1, valid[i]]
        )
        torch.testing.assert_close(actual[i : i + 1], expected)


@torch.no_grad()
def test_sensenova_u1_prefix_and_denoise_attention_match_singletons():
    config = NEOLLMConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
    )
    config._attn_implementation = "eager"
    with torch.random.fork_rng():
        torch.manual_seed(23)
        attention = Qwen3Attention(config, layer_idx=0).eval()
    generator = torch.Generator().manual_seed(31)
    text = torch.randn(2, 5, 64, generator=generator)
    image = torch.randn(2, 3, 64, generator=generator)
    helper = SimpleNamespace(device=torch.device("cpu"))

    def run(prefix, lengths, image_states):
        batch_size, width, _ = prefix.shape
        positions = torch.arange(width).expand(batch_size, -1)
        indexes = torch.stack(
            [positions, torch.zeros_like(positions), torch.zeros_like(positions)], dim=1
        )
        valid = positions < torch.tensor(lengths)[:, None]
        cache = DynamicCache(config=config)
        attention.forward_und(
            prefix, indexes, create_block_causal_mask(positions, valid), cache
        )
        prefix_keys = cache.layers[0].keys.clone()
        prepare_flash_kv_cache(
            cache,
            current_len=3,
            batch_size=batch_size,
            prefix_lengths=torch.tensor(lengths),
        )
        image_indexes = NEOChatModel._build_t2i_image_indexes(
            helper, 1, 3, torch.tensor(lengths), torch.device("cpu")
        )
        outputs = []
        for _ in range(2):
            image_states, _ = attention.forward_gen(
                image_states,
                image_indexes,
                None,
                cache,
                update_cache=False,
            )
            outputs.append(image_states)
        torch.testing.assert_close(cache.layers[0].keys, prefix_keys)
        return prefix_keys, outputs

    keys, batched = run(text, [2, 5], image)
    for i, length in enumerate([2, 5]):
        single_keys, single = run(text[i : i + 1, :length], [length], image[i : i + 1])
        torch.testing.assert_close(keys[i : i + 1, :, :length], single_keys)
        for step in range(2):
            torch.testing.assert_close(
                batched[step][i : i + 1], single[step], atol=1e-5, rtol=1e-4
            )


def test_sensenova_u1_randn_fallback_preserves_device_rng(monkeypatch):
    device_type = current_platform.device_type
    if not device_type or device_type == "cpu":
        pytest.skip("No accelerator is available")

    device = torch.device(device_type, 0)
    device_module = torch.get_device_module(device)
    if not device_module.is_available():
        pytest.skip(f"{device_type} is not available")

    _force_generator_fallback(monkeypatch, device_type)
    cpu_rng_state = torch.get_rng_state().clone()
    device_rng_state = device_module.get_rng_state(device).clone()

    first = _randn_with_seed((2, 3), device=device, dtype=torch.float32, seed=17)
    second = _randn_with_seed((2, 3), device=device, dtype=torch.float32, seed=17)

    assert torch.equal(first, second)
    assert torch.equal(torch.get_rng_state(), cpu_rng_state)
    assert torch.equal(device_module.get_rng_state(device), device_rng_state)


def test_sensenova_u1_registry_resolves_local_and_hf_paths(tmp_path):
    _get_config_info.cache_clear()
    get_model_info.cache_clear()

    local_path = tmp_path / "checkpoint-revision-abc123"
    local_path.mkdir()
    (local_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["NEOChatModel"],
                "model_type": "neo_chat",
            }
        )
    )

    assert is_registered_diffusion_model_path(str(local_path))
    assert get_non_diffusers_pipeline_name(str(local_path)) == "SenseNovaU1Pipeline"

    local_model_info = get_model_info(str(local_path))
    assert local_model_info is not None
    assert local_model_info.pipeline_config_cls is SenseNovaU1PipelineConfig
    assert local_model_info.sampling_param_cls is SenseNovaU1SamplingParams

    model_info = get_model_info("sensenova/SenseNova-U1.5-8B-MoT")
    assert model_info is not None
    assert model_info.pipeline_config_cls is SenseNovaU1PipelineConfig
    assert model_info.sampling_param_cls is SenseNovaU1SamplingParams

    modelscope_id = "SenseNova/SenseNova-U1.5-8B-MoT"
    assert is_registered_diffusion_model_path(modelscope_id)
    assert get_non_diffusers_pipeline_name(modelscope_id) == "SenseNovaU1Pipeline"
    assert get_model_info(modelscope_id) is not None
    get_model_info.cache_clear()


def test_sensenova_u1_registry_requires_exact_hub_id(monkeypatch):
    monkeypatch.setattr(
        "sglang.multimodal_gen.registry.maybe_download_model_index",
        lambda _, *, revision=None: {},
    )
    _get_config_info.cache_clear()
    get_model_info.cache_clear()

    unrelated_repo = "acme/SenseNova-U1.5-8B-MoT"
    assert not is_registered_diffusion_model_path(unrelated_repo)
    assert get_non_diffusers_pipeline_name(unrelated_repo) is None
    assert _get_config_info(unrelated_repo) is None

    _get_config_info.cache_clear()
    get_model_info.cache_clear()


def test_sensenova_u1_registry_does_not_route_lora_only_repositories(tmp_path):
    lora_repo = "sensenova/SenseNova-U1.5-8B-MoT-LoRA"
    lora_path = tmp_path / "SenseNova-U1.5-8B-MoT-LoRA"
    lora_path.mkdir()
    (lora_path / "adapter_config.json").write_text("{}")

    assert get_non_diffusers_pipeline_name(lora_repo) is None
    assert get_non_diffusers_pipeline_name(str(lora_path)) is None
    assert not is_registered_diffusion_model_path(lora_repo)
    assert not is_registered_diffusion_model_path(str(lora_path))


@pytest.mark.parametrize("backend", ["auto", "sglang", "diffusers"])
def test_sensenova_u1_known_adapter_only_repo_rejected_before_backend_resolution(
    monkeypatch, backend
):
    def fail_model_index_download(_, *, revision=None):
        raise AssertionError("adapter-only repo should not download model_index")

    def fail_diffusers_resolution(**_kwargs):
        raise AssertionError("adapter-only repo should not resolve diffusers info")

    monkeypatch.setattr(
        "sglang.multimodal_gen.registry.maybe_download_model_index",
        fail_model_index_download,
    )
    monkeypatch.setattr(
        "sglang.multimodal_gen.registry._get_diffusers_model_info",
        fail_diffusers_resolution,
    )
    get_model_info.cache_clear()

    loras_repo = "sensenova/SenseNova-U1.5-8B-MoT-LoRAs"

    assert get_non_diffusers_pipeline_name(loras_repo) is None
    assert get_model_info(loras_repo, backend=backend) is None
    get_model_info.cache_clear()


def test_sensenova_u1_sampling_params_keep_private_defaults_internal():
    params = SenseNovaU1SamplingParams(prompt="hello", width=2304, height=4096)

    assert params.guidance_scale == 4.0
    assert params.num_inference_steps == 50
    assert params.num_outputs_per_prompt == 1
    assert params.cfg_norm == "none"
    assert params.timestep_shift == 3.0

    extra = params.build_request_extra()[SENSENOVA_U1_REQUEST_EXTRA_KEY]
    assert extra == {
        "cfg_norm": "none",
        "timestep_shift": 3.0,
        "enable_timestep_shift": True,
        "cfg_interval": (0.0, 1.0),
        "t_eps": 0.02,
        "think_mode": False,
    }


def test_sensenova_u1_rejects_unaligned_resolution():
    with pytest.raises(ValueError, match="divisible by 32"):
        SenseNovaU1SamplingParams(width=2160, height=3840)


def test_sensenova_u1_accepts_openai_image_api_num_frames():
    params = SenseNovaU1SamplingParams(
        prompt="hello",
        width=2048,
        height=2048,
        num_frames=1,
    )

    assert params.num_frames == 1
    assert params.data_type == DataType.IMAGE


def _make_sensenova_u1_scheduler_request(
    request_id: str, prompt: str, seed: int | list[int], **sampling_overrides
) -> Req:
    sampling = SenseNovaU1SamplingParams(
        prompt=prompt,
        seed=seed,
        **sampling_overrides,
    )
    return Req(
        request_id=request_id,
        prompt=prompt,
        seed=seed,
        sampling_params=sampling,
        extra=sampling.build_request_extra(),
    )


def test_sensenova_u1_batch_cost_tracks_resolution_steps_and_cfg():
    config = SenseNovaU1PipelineConfig()
    batch = SimpleNamespace(
        width=1024,
        height=1024,
        num_inference_steps=5,
        guidance_scale=4.0,
        num_outputs_per_prompt=1,
    )

    assert config.estimate_request_cost(batch) == 32 * 32 * 5 * 2


def test_sensenova_u1_multi_output_request_is_not_dynamically_batched():
    scheduler = object.__new__(Scheduler)
    scheduler.server_args = SimpleNamespace(
        pipeline_config=SenseNovaU1PipelineConfig(), batching_mode="dynamic"
    )
    sampling = SenseNovaU1SamplingParams(
        prompt="a mountain lake", num_outputs_per_prompt=2
    )
    request = Req(sampling_params=sampling)

    assert not scheduler._can_dynamic_batch(request, request)
    assert (
        scheduler._get_dynamic_batch_reject_reason(request, request)
        == "sequential_multi_output"
    )


def test_sensenova_u1_think_mode_request_is_dispatched_without_batching():
    scheduler = object.__new__(Scheduler)
    scheduler.server_args = SimpleNamespace(
        pipeline_config=SenseNovaU1PipelineConfig(), batching_mode="opt-in"
    )
    scheduler._batch_admission = SimpleNamespace(enabled=True)
    scheduler._batch_metrics_enabled = False
    request = _make_sensenova_u1_scheduler_request(
        "request-0", "a mountain lake", 7, think_mode=True, allow_dynamic_batching=True
    )
    scheduler.waiting_queue = deque([(b"identity", request, time.monotonic())])

    assert not scheduler._can_dynamic_batch(request, request)
    assert (
        scheduler._get_dynamic_batch_reject_reason(request, request)
        == "pipeline_request_unsupported"
    )
    items = scheduler.get_next_batch_to_run()
    assert items is not None
    assert items[0][0] == b"identity"
    assert items[0][1] is request
    assert not scheduler.waiting_queue


@pytest.mark.parametrize(
    "sampling_overrides",
    [
        {"guidance_scale": 1.0},
        {"num_inference_steps": 25},
        {"cfg_norm": "global"},
        {"timestep_shift": 2.0},
        {"t_eps": 0.01},
    ],
)
def test_sensenova_u1_scheduler_rejects_heterogeneous_generation_options(
    sampling_overrides,
):
    scheduler = object.__new__(Scheduler)
    scheduler.server_args = SimpleNamespace(
        pipeline_config=SenseNovaU1PipelineConfig(), batching_mode="dynamic"
    )
    base = _make_sensenova_u1_scheduler_request("request-0", "first", 7)
    candidate = _make_sensenova_u1_scheduler_request(
        "request-1", "second", 19, **sampling_overrides
    )

    assert not scheduler._can_dynamic_batch(base, candidate)


def test_sensenova_u1_scheduler_normalizes_single_output_seed_lists():
    scheduler = object.__new__(Scheduler)
    scheduler.server_args = SimpleNamespace(
        pipeline_config=SenseNovaU1PipelineConfig(), batching_mode="dynamic"
    )
    requests = [
        _make_sensenova_u1_scheduler_request("request-0", "first", [7]),
        _make_sensenova_u1_scheduler_request("request-1", "second", 19),
    ]

    merged = scheduler._try_merge_generation_reqs(requests)

    assert merged.extra["dynamic_batch_seeds"] == [7, 19]


def test_sensenova_u1_scheduler_merge_and_split_preserve_request_order():
    scheduler = object.__new__(Scheduler)
    scheduler.server_args = SimpleNamespace(
        pipeline_config=SenseNovaU1PipelineConfig(), batching_mode="dynamic"
    )
    requests = [
        _make_sensenova_u1_scheduler_request(
            "request-0",
            "short",
            7,
            output_path="/tmp/first",
            output_file_name="first.png",
        ),
        _make_sensenova_u1_scheduler_request(
            "request-1",
            "a longer prompt",
            19,
            output_path="/tmp/second",
            output_file_name="second.png",
        ),
    ]
    merged = scheduler._try_merge_generation_reqs(requests)
    assert merged.prompt == ["short", "a longer prompt"]
    assert merged.extra["dynamic_batch_seeds"] == [7, 19]
    expected_paths = [request.output_file_path() for request in requests]
    assert merged.extra["dynamic_batch_output_paths"] == expected_paths
    assert requests[0].prompt == "short"
    outputs = scheduler._split_batched_output(
        OutputBatch(
            output=[torch.tensor([7]), torch.tensor([19])],
            output_file_paths=expected_paths,
        ),
        requests,
    )
    assert [output.output[0].item() for output in outputs] == [7, 19]
    assert [output.output_file_paths for output in outputs] == [
        [path] for path in expected_paths
    ]
    assert (
        scheduler._split_batched_output(
            OutputBatch(output=[torch.tensor([7])]), requests
        )
        is None
    )
    requests[1].sampling_params.width = 1024
    del requests[1]._dynamic_batch_sig
    assert scheduler._try_merge_generation_reqs(requests) is None


def test_sensenova_u1_rejects_multi_gpu_without_tensor_parallelism():
    config = SenseNovaU1PipelineConfig()

    with pytest.raises(ValueError, match="tensor parallelism only"):
        config.validate_server_args(
            SimpleNamespace(
                num_gpus=2,
                tp_size=None,
                enable_torch_compile=False,
                lora_path=None,
                attention_backend=None,
                component_attention_backends={},
            )
        )


def test_sensenova_u1_clears_auto_tuned_runtime_defaults():
    config = SenseNovaU1PipelineConfig()
    args = SimpleNamespace(
        num_gpus=1,
        tp_size=None,
        enable_torch_compile=False,
        lora_path=None,
        component_residency={"transformer": "layerwise-offload"},
        cpu_offload_components=["transformer"],
        dit_cpu_offload=True,
        text_encoder_cpu_offload=True,
        image_encoder_cpu_offload=True,
        vae_cpu_offload=True,
        dit_layerwise_offload=True,
        layerwise_offload_components=["transformer"],
        quantization=None,
        quantization_ignored_layers=None,
        transformer_weights_path=None,
        component_paths={"model": "/tmp/component"},
        component_weights_paths={"model": "/tmp/model.safetensors"},
        component_quantizations={},
        component_quantization_ignored_layers={},
        component_precisions={},
        attention_backend="aiter",
        component_attention_backends={"text_encoder": "torch_sdpa"},
        attention_backend_config={"foo": "bar"},
        is_arg_explicitly_set=lambda _name: False,
    )

    config.validate_server_args(args)

    assert args.component_residency is None
    assert args.cpu_offload_components is None
    assert args.dit_cpu_offload is False
    assert args.text_encoder_cpu_offload is False
    assert args.image_encoder_cpu_offload is False
    assert args.vae_cpu_offload is False
    assert args.dit_layerwise_offload is False
    assert args.layerwise_offload_components is None
    assert args.component_paths == {}
    assert args.component_weights_paths == {}
    assert args.attention_backend is None
    assert args.component_attention_backends == {}
    assert args.attention_backend_config is None


def test_sensenova_u1_allows_explicit_resident_component_residency():
    config = SenseNovaU1PipelineConfig()
    args = SimpleNamespace(
        num_gpus=1,
        tp_size=None,
        enable_torch_compile=False,
        lora_path=None,
        component_residency={"transformer": "resident"},
        cpu_offload_components=None,
        dit_cpu_offload=False,
        text_encoder_cpu_offload=False,
        image_encoder_cpu_offload=False,
        vae_cpu_offload=False,
        dit_layerwise_offload=False,
        layerwise_offload_components=None,
        quantization=None,
        quantization_ignored_layers=None,
        transformer_weights_path=None,
        component_paths={},
        component_weights_paths={},
        component_quantizations={},
        component_quantization_ignored_layers={},
        component_precisions={},
        attention_backend=None,
        component_attention_backends={},
        attention_backend_config={},
        is_arg_explicitly_set=lambda name: name == "component_residency",
    )

    config.validate_server_args(args)

    assert args.component_residency == {"transformer": "resident"}


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ({"enable_torch_compile": True}, "torch.compile"),
        ({"lora_path": "sensenova/SenseNova-U1.5-8B-MoT-LoRAs"}, "LoRA adapters"),
        (
            {"component_residency": {"transformer": "component-offload"}},
            "component residency offload",
        ),
        ({"cpu_offload_components": ["transformer"]}, "CPU offload"),
        ({"dit_cpu_offload": True}, "DiT CPU offload"),
        ({"text_encoder_cpu_offload": True}, "text encoder CPU offload"),
        ({"image_encoder_cpu_offload": True}, "image encoder CPU offload"),
        ({"vae_cpu_offload": True}, "VAE CPU offload"),
        ({"dit_layerwise_offload": True}, "DiT layerwise offload"),
        ({"layerwise_offload_components": ["transformer"]}, "layerwise offload"),
        ({"quantization": "fp8"}, "quantization"),
        ({"quantization_ignored_layers": ["foo"]}, "quantization ignored layers"),
        (
            {"transformer_weights_path": "/tmp/transformer.safetensors"},
            "pre-quantized transformer weights",
        ),
        ({"component_paths": {"model": "/tmp/component"}}, "component path overrides"),
        (
            {"component_weights_paths": {"model": "/tmp/model.safetensors"}},
            "component weight path overrides",
        ),
        ({"component_quantizations": {"transformer": "fp8"}}, "component quantization"),
        (
            {"component_quantization_ignored_layers": {"transformer": ["foo"]}},
            "component quantization ignored layers",
        ),
        ({"component_precisions": {"transformer": "fp16"}}, "component precision"),
        ({"attention_backend": "fa"}, "custom attention backends"),
        (
            {"component_attention_backends": {"text_encoder": "torch_sdpa"}},
            "component attention backends",
        ),
        ({"attention_backend_config": {"foo": "bar"}}, "attention backend config"),
    ],
)
def test_sensenova_u1_rejects_unsupported_runtime_modes(override, expected):
    config = SenseNovaU1PipelineConfig()
    args = {
        "num_gpus": 1,
        "tp_size": None,
        "enable_torch_compile": False,
        "lora_path": None,
        "component_residency": None,
        "cpu_offload_components": None,
        "dit_cpu_offload": None,
        "text_encoder_cpu_offload": None,
        "image_encoder_cpu_offload": None,
        "vae_cpu_offload": False,
        "dit_layerwise_offload": None,
        "layerwise_offload_components": None,
        "quantization": None,
        "quantization_ignored_layers": None,
        "transformer_weights_path": None,
        "component_paths": {},
        "component_weights_paths": {},
        "component_quantizations": {},
        "component_quantization_ignored_layers": {},
        "component_precisions": {},
        "attention_backend": None,
        "component_attention_backends": {},
        "attention_backend_config": {},
    }
    args.update(override)

    with pytest.raises(ValueError, match=expected):
        config.validate_server_args(SimpleNamespace(**args))


def test_sensenova_u1_rejects_direct_server_args_quantization():
    config = SenseNovaU1PipelineConfig()

    with pytest.raises(ValueError, match="quantization"):
        ServerArgs(
            model_path="sensenova/SenseNova-U1.5-8B-MoT",
            pipeline_config=config,
            quantization="fp8",
        )


def test_sensenova_u1_rejects_file_valued_component_paths(tmp_path):
    config = SenseNovaU1PipelineConfig()

    with pytest.raises(ValueError, match="component weight path overrides"):
        ServerArgs(
            model_path="sensenova/SenseNova-U1.5-8B-MoT",
            pipeline_config=config,
            component_paths={"model": str(tmp_path / "model.safetensors")},
        )


def test_sensenova_u1_vision_config_round_trips_sequence_fields(tmp_path):
    config = NEOVisionConfig(llm_hidden_size=2048, downsample_ratio=0.5)
    config.save_pretrained(tmp_path)

    loaded = NEOVisionConfig.from_pretrained(tmp_path)

    assert loaded.llm_hidden_size == (2048,)
    assert loaded.downsample_ratio == (0.5,)


def test_sensenova_u1_vision_config_normalizes_nested_singletons():
    config = NEOVisionConfig(llm_hidden_size=[[2048]], downsample_ratio=[[0.5]])

    assert config.llm_hidden_size == (2048,)
    assert config.downsample_ratio == (0.5,)


def test_sensenova_u1_rejects_video_frame_count():
    with pytest.raises(ValueError, match="num_frames=1"):
        SenseNovaU1SamplingParams(width=2048, height=2048, num_frames=2)


def test_sensenova_u1_cli_args_expose_only_sglang_compatible_fields():
    args = SimpleNamespace(
        prompt="hello",
        width=2304,
        height=4096,
        guidance_scale=4.5,
        num_inference_steps=30,
        num_outputs_per_prompt=2,
        profile=True,
        profile_all_stages=True,
        num_profiled_timesteps=3,
        perf_dump_path="/tmp/sensenova-perf.json",
        cfg_norm="global",
        timestep_shift=9.0,
        think_mode=True,
    )

    cli_args = SenseNovaU1SamplingParams.get_cli_args(args)

    assert cli_args["prompt"] == "hello"
    assert cli_args["width"] == 2304
    assert cli_args["height"] == 4096
    assert cli_args["guidance_scale"] == 4.5
    assert cli_args["num_inference_steps"] == 30
    assert cli_args["num_outputs_per_prompt"] == 2
    assert "cfg_norm" not in cli_args
    assert "timestep_shift" not in cli_args
    assert "think_mode" not in cli_args
    request = Req(sampling_params=SenseNovaU1SamplingParams(**cli_args))
    assert request.profile
    assert request.profile_all_stages
    assert request.num_profiled_timesteps == 3
    assert request.perf_dump_path == "/tmp/sensenova-perf.json"


def test_sensenova_u1_generation_stage_uses_sglang_params_and_single_model_batch():
    sampling = SenseNovaU1SamplingParams(
        prompt="a mountain lake",
        width=2304,
        height=4096,
        guidance_scale=4.5,
        num_inference_steps=30,
        seed=123,
    )
    batch = SimpleNamespace(
        prompt=sampling.prompt,
        width=sampling.width,
        height=sampling.height,
        guidance_scale=sampling.guidance_scale,
        num_inference_steps=sampling.num_inference_steps,
        seed=sampling.seed,
        num_outputs_per_prompt=sampling.num_outputs_per_prompt,
        extra=sampling.build_request_extra(),
        metrics=None,
    )
    model = _FakeSenseNovaModel()
    stage = SenseNovaU1GenerationStage(model=model, tokenizer="tok")

    output = stage.forward(batch, server_args=SimpleNamespace())

    assert len(output.output) == 1
    assert torch.allclose(
        output.output[0],
        torch.tensor(
            [
                [[0.0, 0.5], [0.75, 1.0]],
                [[0.0, 0.5], [0.75, 1.0]],
                [[0.0, 0.5], [0.75, 1.0]],
            ]
        ),
    )
    assert model.call_kwargs["tokenizer"] == "tok"
    assert model.call_kwargs["prompt"] == "a mountain lake"
    assert model.call_kwargs["image_size"] == (2304, 4096)
    assert model.call_kwargs["cfg_scale"] == 4.5
    assert model.call_kwargs["num_steps"] == 30
    assert model.call_kwargs["batch_size"] == 1
    assert model.call_kwargs["seed"] == 123


def test_sensenova_u1_generation_stage_passes_dynamic_batch_inputs():
    sampling = SenseNovaU1SamplingParams(
        prompt="first prompt",
        width=1024,
        height=1024,
        guidance_scale=4.0,
        num_inference_steps=5,
        seed=7,
    )
    batch = SimpleNamespace(
        prompt=["first prompt", "a longer second prompt"],
        width=sampling.width,
        height=sampling.height,
        guidance_scale=sampling.guidance_scale,
        num_inference_steps=sampling.num_inference_steps,
        seed=sampling.seed,
        num_outputs_per_prompt=1,
        extra={
            **sampling.build_request_extra(),
            "dynamic_batch_seeds": [7, 19],
        },
        metrics=None,
    )
    model = _FakeSenseNovaModel()
    stage = SenseNovaU1GenerationStage(model=model, tokenizer="tok")

    output = stage.forward(batch, server_args=SimpleNamespace())

    assert len(output.output) == 2
    assert model.call_kwargs["prompt"] == [
        "first prompt",
        "a longer second prompt",
    ]
    assert model.call_kwargs["batch_size"] == 2
    assert model.call_kwargs["seed"] == [7, 19]


def test_sensenova_u1_graph_pair_warmup_and_merged_seeds(monkeypatch):
    """Warmup expands one seed, but serving must keep the scheduler's lane order."""
    monkeypatch.delenv("SGLANG_CACHE_DIT_ENABLED", raising=False)
    args = SimpleNamespace(enable_breakable_cuda_graph=True, warmup_mode="server")
    runner = object()
    model = _FakeSenseNovaModel()
    model.language_model = SimpleNamespace(
        model=SimpleNamespace(generation_graph_for_request=lambda warmup: runner)
    )
    stage = SenseNovaU1GenerationStage(model=model, tokenizer="tok")
    batch = _make_sensenova_u1_scheduler_request("pair", "short", 7)
    batch.prompt = ["short", "a longer prompt"]
    batch.generator_device = "cpu"
    batch.is_warmup = True
    InputValidationStage()._generate_seeds(batch, args)
    stage.forward(batch, args)
    assert model.call_kwargs["seed"] == [7, 8]
    assert model.graph == (runner, True)

    batch.is_warmup = False
    with pytest.raises(ValueError, match="one seed per prompt"):
        stage.forward(batch, args)
    batch.extra["dynamic_batch_seeds"] = [19, 7]
    stage.forward(batch, args)
    assert model.call_kwargs["seed"] == [19, 7]
    assert model.graph == (runner, False)
    assert generation_graph.get() is None

    batch.prompt.append("third")
    batch.extra["dynamic_batch_seeds"].append(23)
    stage.forward(batch, args)
    assert model.graph is None


def test_sensenova_u1_generation_stage_rejects_batched_think_mode():
    sampling = SenseNovaU1SamplingParams(
        prompt="first prompt",
        width=1024,
        height=1024,
        think_mode=True,
    )
    batch = SimpleNamespace(
        prompt=["first prompt", "second prompt"],
        width=sampling.width,
        height=sampling.height,
        guidance_scale=sampling.guidance_scale,
        num_inference_steps=sampling.num_inference_steps,
        seed=sampling.seed,
        num_outputs_per_prompt=1,
        extra={
            **sampling.build_request_extra(),
            "dynamic_batch_seeds": [7, 19],
        },
        metrics=None,
    )

    with pytest.raises(ValueError, match="think_mode"):
        SenseNovaU1GenerationStage(
            model=_FakeSenseNovaModel(), tokenizer="tok"
        ).forward(batch, server_args=SimpleNamespace())


def test_sensenova_u1_multi_output_request_expands_before_generation_stage():
    sampling = SenseNovaU1SamplingParams(
        prompt="a mountain lake",
        width=2304,
        height=4096,
        num_outputs_per_prompt=2,
    )
    batch = Req(
        request_id="req-0",
        prompt=sampling.prompt,
        width=sampling.width,
        height=sampling.height,
        guidance_scale=sampling.guidance_scale,
        num_inference_steps=sampling.num_inference_steps,
        seed=42,
        sampling_params=sampling,
        extra=sampling.build_request_extra(),
        output_file_name="sample.png",
    )
    server_args = SimpleNamespace(pipeline_config=SenseNovaU1PipelineConfig())
    input_stage = InputValidationStage()
    stage = SenseNovaU1GenerationStage(model=_FakeSenseNovaModel(), tokenizer="tok")
    batch.metrics.record_stage("InputValidationStage", 0.125)
    batch.metrics.record_memory_snapshot(
        "after_validation",
        MemorySnapshot(
            allocated_mb=100.0,
            reserved_mb=200.0,
            peak_allocated_mb=300.0,
            peak_reserved_mb=400.0,
        ),
    )

    expanded = list(input_stage.iter_sequential_requests(batch, server_args))

    assert [req.num_outputs_per_prompt for req in expanded] == [1, 1]
    assert [req.seed for req in expanded] == [42, 43]
    assert [req.request_id for req in expanded] == ["req-0:0", "req-0:1"]
    assert [req.output_file_name for req in expanded] == [
        "sample_0.png",
        "sample_1.png",
    ]
    assert [req.metrics.request_id for req in expanded] == ["req-0:0", "req-0:1"]
    assert all(req.trace_ctx is batch.trace_ctx for req in expanded)
    assert all(req.metrics is not batch.metrics for req in expanded)
    assert expanded[0].metrics is not expanded[1].metrics
    assert all(
        req.metrics.stages == {"InputValidationStage": 125.0} for req in expanded
    )
    assert all(
        req.metrics.memory_snapshots["after_validation"].peak_reserved_mb == 400.0
        for req in expanded
    )
    assert (
        expanded[0].metrics.memory_snapshots["after_validation"]
        is not expanded[1].metrics.memory_snapshots["after_validation"]
    )

    expanded[0].metrics.record_stage("child-only", 0.5)
    expanded[0].metrics.memory_snapshots["after_validation"].peak_reserved_mb = 999.0
    assert "child-only" not in expanded[1].metrics.stages
    assert "child-only" not in batch.metrics.stages
    assert (
        expanded[1].metrics.memory_snapshots["after_validation"].peak_reserved_mb
        == 400.0
    )
    assert batch.metrics.memory_snapshots["after_validation"].peak_reserved_mb == 400.0

    for req in expanded:
        output = stage.forward(req, server_args=SimpleNamespace())
        assert len(output.output) == 1


def test_sensenova_u1_multi_output_rejects_short_seed_list():
    sampling = SenseNovaU1SamplingParams(
        prompt="a mountain lake",
        width=2304,
        height=4096,
        num_outputs_per_prompt=2,
        seed=[7],
    )
    batch = Req(
        request_id="req-0",
        prompt=sampling.prompt,
        width=sampling.width,
        height=sampling.height,
        guidance_scale=sampling.guidance_scale,
        num_inference_steps=sampling.num_inference_steps,
        seed=sampling.seed,
        sampling_params=sampling,
        extra=sampling.build_request_extra(),
        output_file_name="sample.png",
    )
    server_args = SimpleNamespace(pipeline_config=SenseNovaU1PipelineConfig())

    with pytest.raises(ValueError, match="seed list length"):
        list(InputValidationStage().iter_sequential_requests(batch, server_args))


def _make_sensenova_u1_sequential_entrypoint(*, fail=False, fail_request_ids=None):
    sampling = SenseNovaU1SamplingParams(
        prompt="a mountain lake",
        width=2304,
        height=4096,
        num_outputs_per_prompt=2,
        save_output=False,
        suppress_logs=True,
    )
    trace_ctx = _RecordingTraceContext()
    batch = Req(
        request_id="req-0",
        prompt=sampling.prompt,
        width=sampling.width,
        height=sampling.height,
        seed=42,
        sampling_params=sampling,
        extra=sampling.build_request_extra(),
        output_file_name="sample.png",
        trace_ctx=trace_ctx,
    )
    server_args = SimpleNamespace(
        pipeline_config=SenseNovaU1PipelineConfig(),
        disable_conditioning_cache=False,
        conditioning_cache_max_size_mb=512,
        use_fsdp_inference=False,
    )
    pipeline = _SequentialTestPipeline(
        server_args, fail=fail, fail_request_ids=fail_request_ids
    )
    worker = GPUWorker.__new__(GPUWorker)
    worker.pipeline = pipeline
    worker.server_args = server_args
    worker.is_output_rank = True
    worker._runtime_peak_reserved_mb = 0.0
    worker._release_warmup_pool_before_serving = False
    worker._realtime_sessions = SimpleNamespace(attach=lambda _req: None)
    return batch, trace_ctx, pipeline.executor, _WorkerBackedSchedulerClient(worker)


def _force_cpu_entrypoint(monkeypatch):
    monkeypatch.setattr(current_platform, "is_cpu", lambda: True)
    monkeypatch.setattr(current_platform, "is_mps", lambda: False)
    monkeypatch.setattr(current_platform, "is_npu", lambda: False)
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.entrypoints.openai.utils.get_global_server_args",
        lambda: SimpleNamespace(batching_max_size=1),
    )


def test_sensenova_u1_multi_output_entrypoint_success(monkeypatch):
    _force_cpu_entrypoint(monkeypatch)
    batch, trace_ctx, executor, scheduler_client = (
        _make_sensenova_u1_sequential_entrypoint()
    )

    paths, result = asyncio.run(process_generation_batch(scheduler_client, batch))

    assert paths == ["sample_0.png", "sample_1.png"]
    assert result.error is None
    assert [req.request_id for req in executor.executed_requests] == [
        "req-0:0",
        "req-0:1",
    ]
    assert [req.seed for req in executor.executed_requests] == [42, 43]
    assert result.metrics_list is not None
    assert [metrics.request_id for metrics in result.metrics_list] == [
        "req-0:0",
        "req-0:1",
    ]
    assert all(
        "InputValidationStage" in metrics.stages
        and "PipelineExecutor.sequential_wait" in metrics.stages
        and metrics.memory_snapshots["after_validation"].peak_reserved_mb == 400.0
        for metrics in result.metrics_list
    )
    assert all(req.trace_ctx is trace_ctx for req in executor.executed_requests)
    assert trace_ctx.started_slices == [("gpu_forward", 2)]
    assert trace_ctx.finished_slices == [("gpu_forward", 2)]
    assert trace_ctx.finish_count == 1


def test_sensenova_u1_multi_output_entrypoint_failure(monkeypatch):
    _force_cpu_entrypoint(monkeypatch)
    batch, trace_ctx, executor, scheduler_client = (
        _make_sensenova_u1_sequential_entrypoint(fail=True)
    )

    with pytest.raises(RuntimeError, match="generation failed for req-0:0"):
        asyncio.run(process_generation_batch(scheduler_client, batch))

    assert [req.request_id for req in executor.executed_requests] == [
        "req-0:0",
        "req-0:1",
    ]
    assert all(
        "InputValidationStage" in req.metrics.stages
        and "PipelineExecutor.sequential_wait" in req.metrics.stages
        and req.metrics.memory_snapshots["after_validation"].peak_reserved_mb == 400.0
        for req in executor.executed_requests
    )
    assert all(req.trace_ctx is trace_ctx for req in executor.executed_requests)
    assert trace_ctx.started_slices == [("gpu_forward", 2)]
    assert trace_ctx.finished_slices == [("gpu_forward", 2)]
    assert trace_ctx.finish_count == 1


@pytest.mark.parametrize("failed_request_id", ["req-0:0", "req-0:1"])
def test_sensenova_u1_multi_output_entrypoint_mixed_failure_fails_parent(
    monkeypatch, failed_request_id
):
    _force_cpu_entrypoint(monkeypatch)
    batch, trace_ctx, executor, scheduler_client = (
        _make_sensenova_u1_sequential_entrypoint(fail_request_ids={failed_request_id})
    )

    with pytest.raises(
        RuntimeError, match=f"generation failed for {failed_request_id}"
    ):
        asyncio.run(process_generation_batch(scheduler_client, batch))

    assert [req.request_id for req in executor.executed_requests] == [
        "req-0:0",
        "req-0:1",
    ]
    assert all(req.trace_ctx is trace_ctx for req in executor.executed_requests)
    assert trace_ctx.started_slices == [("gpu_forward", 2)]
    assert trace_ctx.finished_slices == [("gpu_forward", 2)]
    assert trace_ctx.finish_count == 1


def test_sensenova_u1_timestep_frequencies_are_built_once():
    """The host-built frequencies are uploaded once per device, not on each
    denoising step (a pageable upload blocks the host)."""
    modeling_fm_modules._timestep_freqs.cache_clear()
    t = torch.tensor([0.25, 0.75])
    half = 128
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    )
    args = t[:, None].float() * freqs[None]
    expected = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    embed = modeling_fm_modules.TimestepEmbedder.timestep_embedding
    with patch.object(modeling_fm_modules.torch, "exp", wraps=torch.exp) as exp:
        for _ in range(3):
            torch.testing.assert_close(embed(t, 2 * half), expected, atol=0, rtol=0)
    assert exp.call_count == 1


def test_sensenova_u1_layer_split_balances_bytes_with_primary_weights():
    devices = [torch.device("meta", 0), torch.device("meta", 1)]
    assignment = assign_layer_devices(
        layer_weight_bytes=[8] * 42, primary_weight_bytes=24, devices=devices
    )

    # The primary device also holds the 24 non-layer bytes, so it takes fewer layers.
    assert assignment == [devices[0]] * 19 + [devices[1]] * 23


def _tiny_neo_chat_model(
    intermediate_size: int, num_key_value_heads: int, dtype: torch.dtype
) -> NEOChatModel:
    llm_config = dict(
        architectures=["Qwen3ForCausalLM"],
        vocab_size=64,
        hidden_size=32,
        intermediate_size=intermediate_size,
        num_hidden_layers=6,
        num_attention_heads=2,
        num_key_value_heads=num_key_value_heads,
        head_dim=16,
        max_position_embeddings=64,
        max_position_embeddings_hw=64,
    )
    config = NEOChatConfig(
        llm_config=llm_config,
        vision_config=dict(hidden_size=16, llm_hidden_size=32),
        template="neo1_0",
        downsample_ratio=0.5,
        fm_head_dim=16,
        fm_head_layers=2,
        fm_head_mlp_ratio=1,
        use_pixel_head=True,
        add_noise_scale_embedding=True,
        concat_time_token_num=0,
        time_schedule="standard",
        time_shift_type="exponential",
        base_shift=0.5,
        max_shift=1.15,
        base_image_seq_len=64,
        max_image_seq_len=4096,
        noise_scale=1.0,
        noise_scale_mode="resolution",
        noise_scale_base_image_seq_len=64,
        noise_scale_max_value=16.0,
    )
    config.llm_config._attn_implementation = "eager"
    return NEOChatModel(config).to(dtype).eval()


def test_sensenova_u1_tensor_parallel_shard_does_not_layer_split(monkeypatch):
    """Each tensor-parallel rank owns one device, so an oversized shard must fail, not spill onto a peer's device."""
    model = _tiny_neo_chat_model(
        intermediate_size=64, num_key_value_heads=2, dtype=torch.float32
    )
    monkeypatch.setattr(
        current_platform,
        "get_device_total_memory",
        lambda device_id: module_weight_bytes(model) - 1,
    )
    with pytest.raises(ValueError, match="raise --tp-size"):
        place_model(model=model, device=torch.device("cpu"), allow_layer_split=False)


def test_sensenova_u1_weights_that_fit_one_device_are_not_split(monkeypatch):
    """Weights above the layer-split share but within device memory (A100-40GB) load on one device."""
    model = _tiny_neo_chat_model(
        intermediate_size=64, num_key_value_heads=2, dtype=torch.float32
    )
    monkeypatch.setattr(
        current_platform,
        "get_device_total_memory",
        lambda device_id: module_weight_bytes(model),
    )
    placed = place_model(
        model=model, device=torch.device("cpu"), allow_layer_split=True
    )
    assert {parameter.device for parameter in placed.parameters()} == {
        torch.device("cpu")
    }


@pytest.mark.skipif(
    not torch.accelerator.is_available() or torch.accelerator.device_count() < 2,
    reason="needs two accelerator devices",
)
@torch.inference_mode()
def test_sensenova_u1_split_decoder_matches_single_device(monkeypatch):
    """A decoder split over two devices must give the single-device outputs and KV cache."""
    model = _tiny_neo_chat_model(
        intermediate_size=2048, num_key_value_heads=1, dtype=torch.bfloat16
    )
    device = torch.device(torch.accelerator.current_accelerator().type, 0)
    reference = copy.deepcopy(model).to(device)
    # A device smaller than the weights; 75% of it holds 60% of the weights.
    monkeypatch.setattr(
        current_platform,
        "get_device_total_memory",
        lambda device_id: 0.8 * module_weight_bytes(model),
    )
    split = place_model(model=model, device=device, allow_layer_split=True)
    layer_devices = [
        next(layer.parameters()).device for layer in split.language_model.model.layers
    ]
    # Wide FFN layers put the split mid-stack: layers on both devices, then back for the norm.
    assert layer_devices[0] == device and layer_devices[-1] != device

    tokens = torch.tensor([[1, 2, 3]], device=device)
    image = torch.randn(1, 4, 32, device=device, dtype=torch.bfloat16)
    indexes = torch.tensor([[[3, 3, 3, 3], [0, 0, 1, 1], [0, 1, 0, 1]]], device=device)
    outputs = []
    for candidate in (reference, split):
        prefix = candidate.language_model(input_ids=tokens, use_cache=True)
        denoise = candidate.language_model.model(
            inputs_embeds=image,
            indexes=indexes,
            past_key_values=prefix.past_key_values,
            attention_mask={"full_attention": None},
            use_cache=True,
            update_cache=False,
            image_gen_indicators=torch.ones(1, 4, dtype=torch.bool, device=device),
        )
        keys = [layer.keys.to(device) for layer in prefix.past_key_values.layers]
        outputs.append((prefix.logits, denoise.last_hidden_state, keys))
    # The split forward ends on its last device, so the primary can start the other CFG branch.
    assert outputs[1][1].device == layer_devices[-1]
    outputs[1] = (outputs[1][0], outputs[1][1].to(device), outputs[1][2])
    torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0)


@torch.inference_mode()
def test_sensenova_u1_tensor_parallel_decoder_matches_unsharded(monkeypatch):
    """Two decoder shards summing their row-parallel outputs must reproduce the full decoder."""
    world_size = 2
    model = _tiny_neo_chat_model(
        intermediate_size=64, num_key_value_heads=2, dtype=torch.float32
    )
    shards = [copy.deepcopy(model) for _ in range(world_size)]
    barrier = threading.Barrier(world_size)
    partials: dict[int, torch.Tensor] = {}

    def all_reduce_across_threads(tensor: torch.Tensor) -> torch.Tensor:
        rank = threading.current_thread().rank
        partials[rank] = tensor
        barrier.wait()
        total = sum(partials[r] for r in range(world_size))
        barrier.wait()
        return total

    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.models.sensenova_u1.loader."
        "tensor_model_parallel_all_reduce",
        all_reduce_across_threads,
    )
    for rank, shard in enumerate(shards):
        shard_decoder_for_tensor_parallel(model=shard, rank=rank, world_size=world_size)
    layer = shards[0].language_model.model.layers[0]
    assert layer.self_attn.q_proj_mot_gen.weight.shape == (16, 32)
    assert layer.self_attn.o_proj_mot_gen.weight.shape == (32, 16)
    # The NPU fused MLP splits its packed gate/up weight at intermediate_size.
    assert layer.mlp.intermediate_size == layer.mlp_mot_gen.intermediate_size == 32

    tokens = torch.tensor([[1, 2, 3]])
    image = torch.randn(1, 4, 32)
    indexes = torch.tensor([[[3, 3, 3, 3], [0, 0, 1, 1], [0, 1, 0, 1]]])

    def run(candidate: NEOChatModel) -> tuple[torch.Tensor, torch.Tensor]:
        prefix = candidate.language_model(input_ids=tokens, use_cache=True)
        denoise = candidate.language_model.model(
            inputs_embeds=image,
            indexes=indexes,
            past_key_values=prefix.past_key_values,
            attention_mask={"full_attention": None},
            use_cache=True,
            update_cache=False,
            image_gen_indicators=torch.ones(1, 4, dtype=torch.bool),
        )
        return prefix.logits, denoise.last_hidden_state

    outputs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def run_rank(rank: int) -> None:
        threading.current_thread().rank = rank
        with torch.inference_mode():
            outputs[rank] = run(shards[rank])

    threads = [
        threading.Thread(target=run_rank, args=(rank,)) for rank in range(world_size)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    expected = run(model)
    for rank in range(world_size):
        torch.testing.assert_close(outputs[rank], expected, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="needs an accelerator")
@torch.inference_mode()
def test_sensenova_u1_rope_uses_bitexact_kernel_on_accelerators():
    """SenseNova's t/h/w rotate-half RoPE takes the fused kernel on CUDA and XPU, bit-exact vs eager."""
    device = torch.device(torch.accelerator.current_accelerator().type, 0)
    calls = []
    kernel = rope_rotate_half_bitexact.fused_rope_rotate_half_bitexact

    def counted(*args):
        calls.append(args[0].shape[-1])
        return kernel(*args)

    with patch.object(
        rope_rotate_half_bitexact, "fused_rope_rotate_half_bitexact", counted
    ):
        for head_dim in (64, 32):
            q = torch.randn(1, 32, 256, head_dim, device=device, dtype=torch.bfloat16)
            k = torch.randn(1, 8, 256, head_dim, device=device, dtype=torch.bfloat16)
            cos = torch.randn(1, 256, head_dim, device=device, dtype=torch.bfloat16)
            sin = torch.randn_like(cos)
            output = apply_rotary_pos_emb(q, k, cos, sin)
            c, s = cos.unsqueeze(1), sin.unsqueeze(1)
            expected = (q * c + rotate_half(q) * s, k * c + rotate_half(k) * s)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert calls == [64, 64, 32, 32]


@pytest.mark.skipif(
    not torch.xpu.is_available(),
    reason="needs an XPU device",
)
@torch.inference_mode()
def test_sensenova_u1_xpu_unmasked_attention_uses_flash():
    """Unmasked XPU attention takes sgl-kernel flash attention; set_attn_backend('sdpa') still forces SDPA."""
    q = torch.randn(1, 512, 32, 128, device="xpu", dtype=torch.bfloat16)
    k = torch.randn(1, 600, 8, 128, device="xpu", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    expected = _sdpa_attn_func(q, k, v)
    flash = modeling_qwen3.xpu_flash_attn
    with patch.object(
        flash, "flash_attn_varlen_func", wraps=flash.flash_attn_varlen_func
    ) as calls:
        # Measured worst case over 5 seeds at this and the 2048x2048 shape: 3.9e-3.
        torch.testing.assert_close(_flash_or_sdpa(q, k, v), expected, rtol=0, atol=1e-2)
        previous = modeling_qwen3.set_attn_backend("sdpa")
        try:
            torch.testing.assert_close(
                _flash_or_sdpa(q, k, v), expected, rtol=0, atol=0
            )
        finally:
            modeling_qwen3.set_attn_backend(previous)
    assert calls.call_count == 1
