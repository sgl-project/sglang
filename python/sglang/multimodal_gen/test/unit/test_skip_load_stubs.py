# SPDX-License-Identifier: Apache-2.0
"""Unit tests for startup zero-byte loader stubs (--skip-dit-load and --vae-load-mode)."""

from __future__ import annotations

import json
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from sglang.multimodal_gen.configs.models.dits.base import DiTConfig
from sglang.multimodal_gen.configs.models.dits.cosmos3video import Cosmos3VideoConfig
from sglang.multimodal_gen.configs.models.vaes.base import VAEConfig
from sglang.multimodal_gen.configs.pipeline_configs.ernie_image import (
    ErnieImagePipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.flux import (
    Flux2PipelineConfig,
    FluxPipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.glm_image import (
    GlmImagePipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.qwen_image import (
    QwenImageEditPipelineConfig,
    QwenImagePipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.qwen_image21 import (
    QwenImage21PipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.wan import WanT2V480PConfig
from sglang.multimodal_gen.configs.pipeline_configs.zimage import ZImagePipelineConfig
from sglang.multimodal_gen.configs.post_training.rl_rollout import PRIMARY_STREAM
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType, get_module_role
from sglang.multimodal_gen.runtime.entrypoints.post_training.rollout_api import (
    _engine_error,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.component_loader import (
    ComponentCheckpointUnsupportedError,
    ComponentLoader,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_loader import (
    Magi2TurboVAELoader,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.transformer_loader import (
    TransformerLoader,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.vae_loader import VAELoader
from sglang.multimodal_gen.runtime.loader.skipped_component import (
    SKIP_DIT_LOAD_UNSUPPORTED_REQUEST_ERROR,
    SKIP_VAE_LOAD_ENCODING_UNSUPPORTED_ERROR,
    SKIP_VAE_LOAD_UNSUPPORTED_REQUEST_ERROR,
    SkipLoadUnsupportedRequestError,
    SkippedDiTStub,
    SkippedVAEStub,
)
from sglang.multimodal_gen.runtime.managers.gpu_worker import (
    GPUWorker,
    _skip_load_or_decode_error,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from sglang.multimodal_gen.runtime.pipelines.minimax_h3_pipeline import (
    MiniMaxH3Pipeline,
)
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.executors.sync_executor import (
    SyncExecutor,
)
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import LoRAPipeline
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import DenoisingStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.cosmos3 import (
    Cosmos3LatentPreparationStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.denoising import (
    MiniMaxH3DenoisingStage,
)
from sglang.multimodal_gen.runtime.post_training.gpu_worker_post_training_mixin import (
    GPUWorkerPostTrainingMixin,
)
from sglang.multimodal_gen.runtime.post_training.weights_updater import (
    get_updatable_modules,
)
from sglang.multimodal_gen.runtime.server_args.server_args import (
    Backend,
    ServerArgs,
    VAELoadMode,
)


def _make_server_args(**overrides) -> ServerArgs:
    args = object.__new__(ServerArgs)
    defaults = {
        "skip_dit_load": False,
        "vae_load_mode": VAELoadMode.FULL.value,
        "backend": Backend.SGLANG,
        "pipeline_config": types.SimpleNamespace(light_decoder_path=None),
        "lora_path": None,
        "lora_paths": None,
        "allow_request_lora_paths": False,
        "lora_target_modules": None,
        "disagg_mode": False,
        "disagg_role": RoleType.MONOLITHIC,
        "stage_deployment": None,
        "warmup_mode": None,
        "warmup_num_frames": None,
        "warmup_resolutions": None,
        "enable_torch_compile": False,
        "enable_breakable_cuda_graph": False,
        "bcg_extra_warmup_sampling_params": None,
        "comfyui_mode": False,
    }
    for key, value in (defaults | overrides).items():
        setattr(args, key, value)
    return args


def test_server_args_skip_load_validation():
    args = _make_server_args(skip_dit_load=True, vae_load_mode=VAELoadMode.NONE.value)
    args._adjust_warmup()
    assert args.warmup_mode == "off"

    for bad_kwargs in (
        {"vae_load_mode": "bogus"},
        {"skip_dit_load": True, "lora_path": "/tmp/lora"},
        {"skip_dit_load": True, "allow_request_lora_paths": True},
        {"skip_dit_load": True, "backend": Backend.DIFFUSERS},
        {"skip_dit_load": True, "comfyui_mode": True},
        {"skip_dit_load": True, "disagg_mode": True},
        {"skip_dit_load": True, "warmup_mode": "server"},
        {"skip_dit_load": True, "warmup_resolutions": ["512x512"]},
        {"skip_dit_load": True, "enable_breakable_cuda_graph": True},
        {"vae_load_mode": VAELoadMode.NONE.value, "disagg_role": RoleType.ENCODER},
        {
            "vae_load_mode": VAELoadMode.NONE.value,
            "bcg_extra_warmup_sampling_params": {"width": 64},
        },
    ):
        with pytest.raises(ValueError):
            _make_server_args(**bad_kwargs)._adjust_warmup()

    with pytest.raises(ValueError, match="--light-decoder-path"):
        _make_server_args(
            vae_load_mode=VAELoadMode.NONE.value,
            pipeline_config=types.SimpleNamespace(light_decoder_path="/tmp/light"),
        )._validate_light_decoder()

    # Pipeline configs whose cond kwargs read a DiT-owned module (e.g. rotary_emb)
    # fail closed under --skip-dit-load, while still allowing --vae-load-mode none.
    for cfg_cls in (
        ErnieImagePipelineConfig,
        FluxPipelineConfig,
        Flux2PipelineConfig,
        GlmImagePipelineConfig,
        QwenImagePipelineConfig,
        QwenImageEditPipelineConfig,
        ZImagePipelineConfig,
    ):
        cfg = cfg_cls()
        with pytest.raises(ValueError, match="DiT-owned module"):
            _make_server_args(skip_dit_load=True, pipeline_config=cfg)._adjust_warmup()
        vae_only = _make_server_args(
            vae_load_mode=VAELoadMode.NONE.value, pipeline_config=cfg
        )
        vae_only._adjust_warmup()
        assert vae_only.warmup_mode == "off"

    for cfg_cls in (WanT2V480PConfig, QwenImage21PipelineConfig):
        ok_args = _make_server_args(skip_dit_load=True, pipeline_config=cfg_cls())
        ok_args._adjust_warmup()
        assert ok_args.warmup_mode == "off"


def test_transformer_and_vae_loaders_return_zero_byte_stubs(tmp_path: Path):
    class _ToyDiT(nn.Module):
        def forward(self, hidden_states, encoder_hidden_states, guidance=None):
            return hidden_states

    dit_dir = tmp_path / "transformer"
    dit_dir.mkdir()
    (dit_dir / "config.json").write_text(
        json.dumps({"_class_name": "ToyDiT", "num_layers": 12, "in_channels": 16})
    )
    dit_config = DiTConfig()
    dit_args = types.SimpleNamespace(
        skip_dit_load=True,
        model_paths={},
        pipeline_config=types.SimpleNamespace(
            dit_config=dit_config, transformer_class_override=None
        ),
    )

    loader = TransformerLoader()
    with patch(
        "sglang.multimodal_gen.runtime.loader.component_loaders.transformer_loader."
        "ModelRegistry.resolve_model_cls",
        return_value=(_ToyDiT, "ToyDiT"),
    ):
        dit_stub, dit_mem = loader.load(
            str(dit_dir), dit_args, "transformer", "diffusers"
        )

    assert isinstance(dit_stub, SkippedDiTStub) and dit_mem == 0.0
    assert list(dit_stub.parameters()) == []
    assert dit_stub.config is dit_config.arch_config
    assert dit_stub.config.in_channels == 16
    assert dit_args.model_paths["transformer"] == str(dit_dir)

    # Unregistered _class_name fails closed instead of returning an unsignatured stub.
    with (
        patch(
            "sglang.multimodal_gen.runtime.loader.component_loaders.transformer_loader."
            "ModelRegistry.resolve_model_cls",
            side_effect=ValueError("unregistered"),
        ),
        pytest.raises(ValueError, match="unregistered"),
    ):
        loader.load(str(dit_dir), dit_args, "transformer", "diffusers")

    stage = object.__new__(DenoisingStage)
    stage._extra_func_kwarg_names_cache = {}
    filtered = stage.prepare_extra_func_kwargs(
        dit_stub.forward,
        {"encoder_hidden_states": torch.zeros(1), "guidance": 1.0, "extra": 0},
    )
    assert set(filtered) == {"encoder_hidden_states", "guidance"}
    with pytest.raises(SkipLoadUnsupportedRequestError, match="--skip-dit-load"):
        dit_stub(torch.zeros(1), torch.zeros(1))

    vae_dir = tmp_path / "vae"
    vae_dir.mkdir()
    (vae_dir / "config.json").write_text(
        json.dumps({"_class_name": "AutoencoderKL", "scaling_factor": 0.18215})
    )
    vae_config = VAEConfig()
    vae_args = types.SimpleNamespace(
        vae_load_mode=VAELoadMode.NONE.value,
        model_paths={},
        component_precisions={},
        pipeline_config=types.SimpleNamespace(
            vae_config=vae_config, vae_precision="fp32"
        ),
    )
    vae_stub, vae_mem = VAELoader().load(str(vae_dir), vae_args, "vae", "diffusers")
    assert isinstance(vae_stub, SkippedVAEStub) and vae_mem == 0.0
    assert list(vae_stub.parameters()) == [] and vae_stub.dtype == torch.float32
    assert vae_config.arch_config.scaling_factor == pytest.approx(0.18215)
    with pytest.raises(SkipLoadUnsupportedRequestError, match="cannot encode"):
        vae_stub.tiled_encode(torch.zeros(1))
    with pytest.raises(SkipLoadUnsupportedRequestError, match="--vae-load-mode none"):
        vae_stub.decode(torch.zeros(1))


def test_admission_http_400_and_stage_guards():
    class _StubStage(PipelineStage):
        skip_decode_supported = True

        def __init__(self, role: RoleType):
            self._role = role
            self.server_args = None

        @property
        def role_affinity(self) -> RoleType:
            return self._role

        def forward(self, batch, server_args):
            return batch

    vae_stub = SkippedVAEStub("vae")
    with pytest.raises(SkipLoadUnsupportedRequestError, match="cannot encode"):
        with _StubStage(RoleType.ENCODER).use_declared_component(
            component_name="vae", module=vae_stub
        ):
            pass
    with pytest.raises(SkipLoadUnsupportedRequestError, match="only supports rollout"):
        with _StubStage(RoleType.DECODER).use_declared_component(
            component_name="vae", module=vae_stub
        ):
            pass

    stages = [_StubStage(RoleType.DECODER)]
    valid_zero_step = Req(
        sampling_params=SamplingParams(
            prompt="ok",
            rollout=True,
            rollout_stop_step_index=-1,
            rollout_return_dit_trajectory=True,
            rollout_return_generated_output=False,
        )
    )
    non_zero_step = Req(
        sampling_params=SamplingParams(
            prompt="bad",
            rollout=True,
            rollout_stop_step_index=0,
            rollout_return_generated_output=False,
        )
    )
    serving_req = Req(sampling_params=SamplingParams(prompt="serve", rollout=False))
    req_with_lora = Req(sampling_params=valid_zero_step.sampling_params)
    req_with_lora.sampling_params = SamplingParams(
        prompt="ok",
        rollout=True,
        rollout_stop_step_index=-1,
        rollout_return_dit_trajectory=True,
        rollout_return_generated_output=False,
    )
    req_with_lora.sampling_params.lora = (types.SimpleNamespace(name="a"),)

    srv_dit = _make_server_args(skip_dit_load=True)
    assert _skip_load_or_decode_error(stages, [valid_zero_step], srv_dit) is None
    for bad_req in (non_zero_step, serving_req, req_with_lora):
        assert (
            _skip_load_or_decode_error(stages, [bad_req], srv_dit)
            == SKIP_DIT_LOAD_UNSUPPORTED_REQUEST_ERROR
        )

    srv_vae = _make_server_args(vae_load_mode=VAELoadMode.NONE.value)
    assert _skip_load_or_decode_error(stages, [non_zero_step], srv_vae) is None
    assert (
        _skip_load_or_decode_error(stages, [serving_req], srv_vae)
        == SKIP_VAE_LOAD_UNSUPPORTED_REQUEST_ERROR
    )

    class _DummyLoRAPipeline(LoRAPipeline):
        def create_pipeline_stages(self, server_args):
            del server_args

    lora_pipe = object.__new__(_DummyLoRAPipeline)
    lora_pipe.modules = {"transformer_2": SkippedDiTStub("transformer_2")}
    lora_pipe.apply_request_lora(None)
    with pytest.raises(SkipLoadUnsupportedRequestError, match="--skip-dit-load"):
        lora_pipe.apply_request_lora((types.SimpleNamespace(name="a"),))

    for msg in (
        SKIP_DIT_LOAD_UNSUPPORTED_REQUEST_ERROR,
        SKIP_VAE_LOAD_UNSUPPORTED_REQUEST_ERROR,
        f"Error executing request req-1: {SKIP_VAE_LOAD_ENCODING_UNSUPPORTED_ERROR}",
    ):
        assert _engine_error(msg).status_code == 400
    assert _engine_error("unexpected internal boom").status_code == 500


def test_weights_updater_and_rpc_guards_reject_skipped_dit():
    pipeline = types.SimpleNamespace(
        modules={
            "transformer": SkippedDiTStub("transformer"),
            "text_encoder": nn.Linear(4, 4),
        }
    )
    assert list(get_updatable_modules(pipeline)) == ["text_encoder"]

    worker = object.__new__(GPUWorkerPostTrainingMixin)
    worker.server_args = _make_server_args(skip_dit_load=True)
    worker.pipeline = pipeline
    worker._weights_update_groups = {}
    for ok, msg in (
        worker.init_weights_update_group(types.SimpleNamespace(group_name="g")),
        worker.update_weights_from_disk("/tmp/model"),
        worker.update_weights_from_tensor(types.SimpleNamespace()),
        worker.update_weights_from_distributed(types.SimpleNamespace(group_name="g")),
        worker.update_weights_from_tensor_checker(types.SimpleNamespace()),
    ):
        assert not ok and "--skip-dit-load" in msg
    assert "--skip-dit-load" in worker.get_weights_checksum()["error"]

    gpu_worker = object.__new__(GPUWorker)
    gpu_worker.server_args = worker.server_args
    gpu_worker.pipeline = pipeline
    for out in (
        gpu_worker.set_lora("adapter", "/tmp/lora"),
        gpu_worker.merge_lora_weights(),
        gpu_worker.unmerge_lora_weights(),
    ):
        assert out.error is not None and "--skip-dit-load" in out.error


def test_zero_step_denoising_stage_stub_matches_real_dit_bitwise():
    """Zero-step rollout through DenoisingStage + SyncExecutor with SkippedDiTStub
    and a real PipelineConfig matches a real DiT bit-for-bit on initial latents,
    schedule, and denoising_env."""

    class _ToyDiT(nn.Module):
        def forward(
            self,
            hidden_states,
            encoder_hidden_states,
            encoder_hidden_states_image=None,
        ):
            raise AssertionError("zero-step rollout must not execute DiT forward")

    def _run(transformer):
        cfg = WanT2V480PConfig(dit_precision="fp32", should_use_guidance=False)
        srv = types.SimpleNamespace(
            pipeline_config=cfg,
            disable_conditioning_cache=True,
            conditioning_cache_max_size_mb=0,
            enable_layerwise_nvtx_marker=False,
            use_fsdp_inference=False,
            stage_deployment=None,
            comfyui_mode=False,
            disable_autocast=True,
            enable_cfg_parallel=False,
            enable_torch_compile=False,
            enable_breakable_cuda_graph=False,
            dit_layerwise_offload=False,
            disagg_role=RoleType.MONOLITHIC,
            dit_precision="fp32",
            attention_backend=None,
            component_precisions={},
            model_loaded={"transformer": True},
            should_cpu_offload_component=lambda _n: False,
            get_attention_backend=lambda: None,
        )
        with (
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.base."
                "get_global_server_args",
                return_value=srv,
            ),
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.denoising."
                "get_sp_world_size",
                return_value=1,
            ),
        ):
            stage = DenoisingStage(transformer=transformer, scheduler=None)
            stage.server_args = srv
            stage._preprocess_sp_latents = lambda b, s: None
            batch = Req(
                sampling_params=SamplingParams(
                    prompt="oracle",
                    num_inference_steps=4,
                    rollout=True,
                    rollout_sde_type="sde",
                    rollout_return_dit_trajectory=True,
                    rollout_return_denoising_env=True,
                    rollout_return_generated_output=False,
                    rollout_stop_step_index=-1,
                    guidance_scale=1.0,
                )
            )
            batch.generator = torch.Generator().manual_seed(0)
            batch.scheduler = FlowMatchEulerDiscreteScheduler(shift=3.0)
            batch.scheduler.set_timesteps(4)
            batch.timesteps = batch.scheduler.timesteps.clone()
            batch.latents = torch.arange(64, dtype=torch.float32).reshape(1, 4, 4, 4)
            batch.prompt_embeds = [torch.ones(1, 3, 4)]
            batch.image_embeds = []

            noop = lambda *a, **kw: None  # noqa: E731
            executor = SyncExecutor(srv)
            executor.component_residency_manager = types.SimpleNamespace(
                state=types.SimpleNamespace(stage_name=None),
                begin_request=noop,
                before_stage=noop,
                begin_stage=noop,
                end_stage=noop,
                finish_request=noop,
            )
            return executor.execute([stage], batch, srv)

    real_out = _run(_ToyDiT())
    stub_out = _run(SkippedDiTStub("transformer", model_cls=_ToyDiT))
    assert isinstance(real_out, OutputBatch) and isinstance(stub_out, OutputBatch)
    assert real_out.generated_output_skipped and stub_out.generated_output_skipped
    rt = real_out.rollout_trajectory_data.streams[PRIMARY_STREAM].dit_trajectory
    st = stub_out.rollout_trajectory_data.streams[PRIMARY_STREAM].dit_trajectory
    assert torch.equal(rt.latents, st.latents)
    assert torch.equal(rt.uncut_timesteps, st.uncut_timesteps)
    assert torch.equal(rt.uncut_sigmas, st.uncut_sigmas)
    assert torch.equal(
        real_out.rollout_trajectory_data.denoising_env.pos_cond_kwargs[
            "encoder_hidden_states"
        ],
        stub_out.rollout_trajectory_data.denoising_env.pos_cond_kwargs[
            "encoder_hidden_states"
        ],
    )


def test_cosmos3_latent_preparation_sizes_noise_from_stub_config():
    dit_config = Cosmos3VideoConfig()
    stage = Cosmos3LatentPreparationStage(
        vae=SkippedVAEStub("vae"),
        transformer=SkippedDiTStub("transformer", config=dit_config.arch_config),
    )
    batch = Req(
        sampling_params=SamplingParams(num_frames=5, height=32, width=32, seed=0)
    )
    stage.forward(batch, types.SimpleNamespace())
    assert batch.latents.shape[:2] == (1, dit_config.arch_config.latent_channel)


def test_minimax_h3_pipeline_and_custom_loaders_skip_load_guards():
    # MiniMaxH3Pipeline.initialize_pipeline skips DWD/PDD binding on stub, while
    # MiniMaxH3DenoisingStage._begin_dit_use fails loudly.
    h3_pipe = object.__new__(MiniMaxH3Pipeline)
    h3_pipe.model_path = "/tmp/fake-h3"
    h3_pipe.modules = {"transformer": SkippedDiTStub("transformer")}
    h3_pipe.release_metadata = types.SimpleNamespace(
        video_output="dwd", pdd_fused_heads="pdd_heads.safetensors"
    )
    h3_pipe.initialize_pipeline(_make_server_args(skip_dit_load=True))

    h3_stage = MiniMaxH3DenoisingStage.__new__(MiniMaxH3DenoisingStage)
    h3_stage.transformer = SkippedDiTStub("transformer")
    h3_stage.transformer_2 = None
    h3_stage._component_residency_manager = None
    with pytest.raises(SkipLoadUnsupportedRequestError, match="--skip-dit-load"):
        h3_stage._begin_dit_use(False, None)

    # roles.get_module_role covers turbo_vae and custom loaders fail closed unless they opt in.
    assert get_module_role("turbo_vae") == RoleType.DECODER
    vae_none_args = types.SimpleNamespace(
        skip_dit_load=False, vae_load_mode=VAELoadMode.NONE.value
    )
    with pytest.raises(
        ComponentCheckpointUnsupportedError,
        match="Magi2TurboVAELoader does not support --vae-load-mode none for component 'turbo_vae'",
    ):
        Magi2TurboVAELoader().load("/unused", vae_none_args, "turbo_vae", "diffusers")

    class _CustomOptInLoader(ComponentLoader):
        def load_skipped_stub(self, component_model_path, server_args, component_name):
            return SkippedVAEStub(component_name=component_name), 0.0

        def load_customized(self, component_model_path, server_args, component_name):
            raise AssertionError("load_customized must not run when skipped")

    stub, mem = _CustomOptInLoader().load(
        "/unused", vae_none_args, "turbo_vae", "diffusers"
    )
    assert isinstance(stub, SkippedVAEStub) and mem == 0.0

    # ComposedPipelineBase fails closed before load_modules for custom overrides
    # without skip-load support (e.g. Hunyuan3D), and also validates loaded modules.
    class _DummyPipeline(ComposedPipelineBase):
        def create_pipeline_stages(self, server_args):
            del server_args

    class _CustomLoadPipeline(_DummyPipeline):
        def load_modules(self, server_args, loaded_modules=None):
            raise AssertionError("custom load_modules must not open checkpoints")

    custom_pipe = object.__new__(_CustomLoadPipeline)
    custom_pipe.server_args = types.SimpleNamespace(
        skip_dit_load=False, vae_load_mode=VAELoadMode.FULL.value
    )
    custom_pipe._validate_skip_load_before_load()
    for bad_srv, match in (
        (
            types.SimpleNamespace(
                skip_dit_load=True, vae_load_mode=VAELoadMode.FULL.value
            ),
            "--skip-dit-load is not supported by _CustomLoadPipeline",
        ),
        (
            types.SimpleNamespace(
                skip_dit_load=False, vae_load_mode=VAELoadMode.NONE.value
            ),
            "--vae-load-mode none is not supported by _CustomLoadPipeline",
        ),
    ):
        custom_pipe.server_args = bad_srv
        with pytest.raises(ComponentCheckpointUnsupportedError, match=match):
            custom_pipe._validate_skip_load_before_load()

    class _OptInCustomLoadPipeline(_CustomLoadPipeline):
        supports_skip_load = True

    opt_in_pipe = object.__new__(_OptInCustomLoadPipeline)
    opt_in_pipe.server_args = types.SimpleNamespace(
        skip_dit_load=True, vae_load_mode=VAELoadMode.NONE.value
    )
    opt_in_pipe._validate_skip_load_before_load()
    opt_in_pipe.server_args = types.SimpleNamespace(
        skip_dit_load=True,
        vae_load_mode=VAELoadMode.FULL.value,
        pipeline_config=Flux2PipelineConfig(),
    )
    with pytest.raises(ComponentCheckpointUnsupportedError, match="DiT-owned module"):
        opt_in_pipe._validate_skip_load_before_load()

    pipe = object.__new__(_DummyPipeline)
    pipe._extra_config_module_map = {}
    for skip_dit, vae_mode, modules, should_raise in (
        (True, VAELoadMode.FULL.value, {"transformer": nn.Linear(2, 2)}, True),
        (
            True,
            VAELoadMode.FULL.value,
            {"transformer": SkippedDiTStub("transformer")},
            False,
        ),
        (False, VAELoadMode.NONE.value, {"turbo_vae": nn.Linear(2, 2)}, True),
        (False, VAELoadMode.NONE.value, {"vae": SkippedVAEStub("vae")}, False),
    ):
        pipe.server_args = types.SimpleNamespace(
            skip_dit_load=skip_dit, vae_load_mode=vae_mode
        )
        pipe.modules = modules
        if should_raise:
            with pytest.raises(ComponentCheckpointUnsupportedError):
                pipe._validate_skip_load_modules()
        else:
            pipe._validate_skip_load_modules()
