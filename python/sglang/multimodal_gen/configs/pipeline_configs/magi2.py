# SPDX-License-Identifier: Apache-2.0
import json
import os
from dataclasses import dataclass, field

from sglang.multimodal_gen.configs.models.dits.magi2 import (
    Magi2BaseConfig,
    Magi2PreviewConfig,
    Magi2RefinerConfig,
)
from sglang.multimodal_gen.configs.models.encoders.magi2 import Magi2TextEncoderConfig
from sglang.multimodal_gen.configs.models.vaes.magi2 import (
    Magi2AudioVAEConfig,
    Magi2TurboVAEConfig,
    Magi2VideoVAEConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.model_deployment_config import (
    ModelDeploymentConfig,
)
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.components import (
    LAYERWISE_OFFLOAD_TEXT_ENCODER_GROUP,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


@dataclass
class Magi2PipelineConfig(PipelineConfig):
    """MAGI-2-preview: joint audio-video generation from one MoE checkpoint.

    A 40-layer MoE preview DiT and a 30-layer dense refiner DiT share the root
    checkpoint; the refiner is only reachable at 1080p.
    """

    task_type: ModelTaskType = ModelTaskType.TI2V

    # ref_image_type is "original", so the generic TI2V resize/centre-crop must not run.
    skip_input_image_preprocess: bool = True

    # No model_index.json, so nothing loads through sglang's diffusers loaders.
    native_only_components: tuple[str, ...] = (
        "text_encoder",
        "tokenizer",
        "transformer",
        "transformer_2",
        "vae",
        "turbo_vae",
        "audio_vae",
    )

    dit_config: Magi2PreviewConfig = field(default_factory=Magi2PreviewConfig)
    refiner_dit_config: Magi2RefinerConfig = field(default_factory=Magi2RefinerConfig)
    dit_precision: str = "bf16"

    vae_config: Magi2VideoVAEConfig = field(default_factory=Magi2VideoVAEConfig)
    vae_precision: str = "fp32"
    turbo_vae_config: Magi2TurboVAEConfig = field(default_factory=Magi2TurboVAEConfig)
    audio_vae_config: Magi2AudioVAEConfig = field(default_factory=Magi2AudioVAEConfig)
    audio_vae_precision: str = "fp32"

    text_encoder_configs: tuple[Magi2TextEncoderConfig, ...] = field(
        default_factory=lambda: (Magi2TextEncoderConfig(),)
    )
    text_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("bf16",))
    text_encoder_extra_args: list[dict] = field(default_factory=lambda: [{}])

    should_use_guidance: bool = True
    flow_shift: float | None = 7.0
    refiner_flow_shift: float = 5.0

    enable_refiner: bool = True

    # Index into the ZeroSNR discretization used to renoise the upsampled preview.
    refiner_renoise_index: int = 220

    use_turbo_vae: bool = True

    output_audio_sample_rate: int | None = 44100
    output_audio_channels: int | None = 2

    # Defaults to world size and must divide moe_num_heads (12), so 8 ranks need an
    # explicit ep_size of 4: two expert-parallel groups, each holding all 12 heads.
    ep_size: int | None = None

    def get_model_deployment_config(self) -> ModelDeploymentConfig:
        return ModelDeploymentConfig(
            supports_cfg_parallel=False,
            auto_enable_cfg_parallel=False,
            keep_resident_components=("vae", "turbo_vae", "audio_vae"),
        )

    def supports_disaggregation(self) -> bool:
        return False

    @staticmethod
    def _stream_text_encoder_by_default(server_args) -> None:
        """Resident, the 27B encoder would hold ~48 GB on every rank for one call per request."""
        if server_args.explicit_residency_mode("text_encoder") is not None:
            return
        components = list(server_args.layerwise_offload_components or ())
        if LAYERWISE_OFFLOAD_TEXT_ENCODER_GROUP not in components:
            server_args.layerwise_offload_components = [
                *components,
                LAYERWISE_OFFLOAD_TEXT_ENCODER_GROUP,
            ]

    def _warn_about_allocator(self) -> None:
        """Warn at startup when the allocator will fail the 1080p decode."""
        if not self.enable_refiner:
            return
        conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
        if "expandable_segments:True" in conf:
            return
        logger.warning(
            "[magi2] PYTORCH_CUDA_ALLOC_CONF does not enable expandable_segments "
            "(currently %r). The two-stage 1080p tier requests a single ~9 GiB "
            "block during decode while both DiTs are resident, which typically "
            "fails on fragmentation after several minutes of denoising. Set "
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True before launching, "
            "or run the preview-only tier.",
            conf or "unset",
        )

    def check_stage_invariants(self) -> None:
        """The stages hard-code fps, audio alignment and RoPE constants that only
        hold for these strides and rates. A checkpoint with other strides would
        decode at the wrong speed, geometry or audio alignment without an error."""
        from sglang.multimodal_gen.configs.sample.magi2 import (
            MAGI2_PREVIEW_FPS,
            MAGI2_REFINER_FPS,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.packed_sequence import (
            AUDIO_TIME_COMPRESSION,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.preparation import (
            AUDIO_LATENT_FPS,
        )

        preview = self.dit_config.arch_config
        refiner = self.refiner_dit_config.arch_config
        preview_t, preview_h, preview_w = preview.vae_stride
        refiner_t, refiner_h, refiner_w = refiner.vae_stride
        vae = self.vae_config.arch_config
        audio = self.audio_vae_config.arch_config
        checks = {
            "DiT spatial vae_stride equals the VAE's spatial compression": {
                preview_h,
                preview_w,
                refiner_h,
                refiner_w,
            }
            == {vae.scale_factor_spatial},
            "refiner temporal vae_stride equals the VAE's temporal compression": (
                refiner_t == vae.scale_factor_temporal
            ),
            "MAGI2_PREVIEW_FPS * preview stride_t == MAGI2_REFINER_FPS * refiner stride_t": (
                MAGI2_PREVIEW_FPS * preview_t == MAGI2_REFINER_FPS * refiner_t
            ),
            "AUDIO_TIME_COMPRESSION is audio latents per preview latent frame": (
                AUDIO_TIME_COMPRESSION * MAGI2_REFINER_FPS
                == AUDIO_LATENT_FPS * preview_t
            ),
            "AUDIO_LATENT_FPS equals the audio VAE's latent_fps": (
                audio.latent_fps == AUDIO_LATENT_FPS
            ),
            "output_audio_sample_rate equals the audio VAE's output_sample_rate": (
                self.output_audio_sample_rate in (None, audio.output_sample_rate)
            ),
            "rotary_dim is the 6 * rope_bands span the Fourier RoPE produces": (
                preview.rotary_dim == 6 * preview.rope_bands
                and refiner.rotary_dim == 6 * refiner.rope_bands
            ),
        }
        failed = [name for name, held in checks.items() if not held]
        if failed:
            raise ValueError(
                "MAGI-2 stage constants disagree with the model configs: "
                + "; ".join(failed)
            )

    def validate_server_args(self, server_args) -> None:
        super().validate_server_args(server_args)
        self._warn_about_allocator()
        self._stream_text_encoder_by_default(server_args)
        self.check_stage_invariants()

        if server_args.enable_cfg_parallel:
            raise ValueError(
                "MAGI-2's denoise loop runs both CFG branches itself; "
                "--enable-cfg-parallel would double-apply the guidance"
            )

        if server_args.attention_backend not in (None, "fa"):
            raise ValueError(
                "MAGI-2's preview DiT needs FlashAttention for its per-head sink "
                f"logits; --attention-backend {server_args.attention_backend!r} "
                "would drop them. Use --attention-backend fa or leave it unset."
            )

        if server_args.dp_size > 1:
            raise ValueError(
                "MAGI-2 builds its expert-parallel groups and head checks over the "
                f"global world, which spans data-parallel replicas; --dp-size "
                f"({server_args.dp_size}) must be 1"
            )

        if server_args.tp_size > 1:
            raise ValueError(
                f"MAGI-2 has no tensor-parallel layers; --tp-size "
                f"({server_args.tp_size}) would leave those ranks duplicating "
                "work instead of sharding the sequence (measured 1.7x slower at "
                "tp=2, 4.9x at tp=4). Put the whole degree in --ulysses-degree."
            )

        if server_args.ring_degree > 1:
            raise ValueError(
                "MAGI-2 shards its packed sequence over the full SP group but "
                "exchanges attention heads over the Ulysses group only; "
                f"--ring-degree ({server_args.ring_degree}) must be 1. Put the "
                "whole degree in --ulysses-degree."
            )
        if server_args.sp_degree > 1 and (
            server_args.ulysses_degree != server_args.sp_degree
        ):
            raise ValueError(
                "MAGI-2 shards its packed sequence over the full SP group but "
                "exchanges attention heads over the Ulysses group only; "
                f"--ulysses-degree ({server_args.ulysses_degree}) must equal "
                f"--sp-degree ({server_args.sp_degree}) (got --kv-gather-degree "
                f"{server_args.kv_gather_degree})."
            )

        num_gpus = server_args.num_gpus
        ep_size = self.ep_size or num_gpus
        if num_gpus % ep_size:
            raise ValueError(
                f"num_gpus ({num_gpus}) must be divisible by ep_size ({ep_size})"
            )

        moe_heads = self.dit_config.arch_config.moe_num_heads
        if moe_heads % ep_size:
            raise ValueError(
                f"MAGI-2 splits {moe_heads} MoE heads across expert-parallel "
                f"ranks; ep_size ({ep_size}) must divide {moe_heads}"
            )

        # Ulysses axes only. The MoE head axis is checked against ep_size above,
        # which is what shards it; ep_size may be smaller than num_gpus.
        preview = self.dit_config.arch_config
        axes = {"preview attention heads": preview.num_attention_heads}
        if self.enable_refiner:
            refiner = self.refiner_dit_config.arch_config
            axes["refiner attention heads"] = refiner.num_attention_heads
            axes["refiner KV heads"] = refiner.num_query_groups

        for name, count in sorted(axes.items(), key=lambda item: item[1]):
            if count % num_gpus:
                raise ValueError(
                    f"MAGI-2 shards {name} ({count}) across ranks; num_gpus "
                    f"({num_gpus}) must divide it. Valid counts are "
                    f"{[n for n in range(1, max(axes.values()) + 1) if all(c % n == 0 for c in axes.values())]}"
                )


@dataclass
class Magi2BasePipelineConfig(PipelineConfig):
    """MAGI-2 Base with optional media conditioning and a video-only refiner."""

    task_type: ModelTaskType = ModelTaskType.TI2V
    skip_input_image_preprocess: bool = True
    vae_precision: str = "fp32"
    native_only_components: tuple[str, ...] = (
        "text_encoder",
        "tokenizer",
        "transformer",
        "transformer_2",
        "vae",
        "turbo_vae",
        "audio_vae",
    )
    dit_config: Magi2BaseConfig = field(default_factory=Magi2BaseConfig)
    refiner_dit_config: Magi2RefinerConfig = field(default_factory=Magi2RefinerConfig)
    refiner_flow_shift: float = Magi2PipelineConfig.refiner_flow_shift
    refiner_renoise_index: int = Magi2PipelineConfig.refiner_renoise_index
    npu_shard_text: bool = True
    dit_precision: str = "bf16"
    vae_config: Magi2VideoVAEConfig = field(default_factory=Magi2VideoVAEConfig)
    audio_vae_precision: str = "fp32"
    text_encoder_configs: tuple[Magi2TextEncoderConfig, ...] = field(
        default_factory=lambda: (Magi2TextEncoderConfig(),)
    )
    text_encoder_precisions: tuple[str, ...] = ("bf16",)
    text_encoder_extra_args: list[dict] = field(default_factory=lambda: [{}])
    output_audio_sample_rate: int = 44100
    output_audio_channels: int = 2
    should_use_guidance: bool = False
    flow_shift: float = 7.0
    audio_shift: float = 3.0
    ep_size: int | None = None
    ssa2_config: tuple[float, int] | None = field(default=None, init=False)

    @staticmethod
    def add_pipeline_cli_args(parser):
        parser.add_argument(
            "--target",
            type=json.loads,
            help="MAGI-2 Base output as JSON, e.g. "
            '{"resolution":"540p","aspect_ratio":"16:9","fps":12.5,"duration_seconds":10}.',
        )
        parser.add_argument(
            "--reference-groups",
            type=str,
            help="Ordered JSON list of MAGI-2 image, video and audio reference groups.",
        )

    def get_model_deployment_config(self) -> ModelDeploymentConfig:
        from sglang.multimodal_gen.runtime.platforms import current_platform

        return ModelDeploymentConfig(
            supports_cfg_parallel=False,
            auto_enable_cfg_parallel=False,
            keep_resident_components=()
            if current_platform.is_npu()
            else ("turbo_vae", "audio_vae"),
        )

    def supports_disaggregation(self) -> bool:
        return False

    def ulysses_exchange_over_cuda_ipc(self, server_args) -> bool:
        from sglang.multimodal_gen import envs
        from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a_multi import (
            _AUTO_PLAIN_MIN_BYTES,
        )
        from sglang.multimodal_gen.runtime.platforms import current_platform

        if not current_platform.is_cuda():
            return False
        enabled = envs.SGLANG_DIFFUSION_IPC_A2A_MULTI
        if enabled is not None:
            return enabled
        if server_args.ulysses_degree not in _AUTO_PLAIN_MIN_BYTES:
            return False
        # Query via NVML so the launcher parent does not initialize a CUDA context.
        cap = current_platform.get_device_capability()
        return cap is not None and cap.major == 10

    def validate_server_args(self, server_args) -> None:
        super().validate_server_args(server_args)
        from sglang.multimodal_gen.runtime.platforms import current_platform

        if current_platform.is_npu():
            for component in ("text_encoder", "vae", "turbo_vae", "audio_vae"):
                if server_args.explicit_residency_mode(component) is None:
                    server_args.component_residency = {
                        **(server_args.component_residency or {}),
                        component: "component-offload",
                    }
        else:
            Magi2PipelineConfig._stream_text_encoder_by_default(server_args)
        cfg = server_args.attention_backend_config or {}
        self.ssa2_config = None
        if not isinstance(cfg.get("ssa2", False), bool):
            raise ValueError("MAGI-2 ssa2 must be a boolean")
        if cfg.get("ssa2"):
            if server_args.enable_torch_compile:
                raise ValueError("MAGI-2 SSA2 does not support --enable-torch-compile.")
            if (
                not current_platform.is_cuda()
                or server_args.attention_backend not in (None, "fa")
                or (server_args.component_attention_backends or {}).get("transformer")
                not in (None, "fa")
            ):
                raise ValueError("MAGI-2 SSA2 requires CUDA FlashAttention")
            sparsity = cfg.get("sparsity", 0.8)
            dense_steps = cfg.get("dense_steps", 2)
            if type(sparsity) not in (float, int) or not 0 < sparsity < 1:
                raise ValueError("SSA2 sparsity must be in (0, 1)")
            if type(dense_steps) is not int or dense_steps < 0:
                raise ValueError("SSA2 dense_steps must be a non-negative integer")
            self.ssa2_config = (float(sparsity), dense_steps)

        allowed_backends = (
            (None, "fa", "ascend_sparse_attn")
            if current_platform.is_npu()
            else (None, "fa", "aiter", "sol_attn")
        )
        if server_args.attention_backend not in allowed_backends or (
            server_args.attention_backend == "sol_attn" and current_platform.is_rocm()
        ):
            raise ValueError(
                "MAGI-2 requires FlashAttention (CUDA), opt-in sol_attn (CUDA), AITer (ROCm) or ascend_sparse_attn (Ascend) with sink support"
            )
        if server_args.enable_cfg_parallel or server_args.dp_size != 1:
            raise ValueError("MAGI-2 requires DP=1 and no CFG parallelism")
        size = server_args.num_gpus
        tp_size = server_args.tp_size
        ring_size = server_args.ring_degree or 1
        nnodes = server_args.nnodes
        if server_args.component_paths.get("transformer_2") and (
            current_platform.is_npu() or tp_size != 1 or ring_size != 1
        ):
            raise ValueError("MAGI-2 Preview Refiner requires a GPU, TP=1 and Ring=1")
        if nnodes < 1 or size % nnodes:
            raise ValueError(
                f"MAGI-2 num_gpus ({size}) must be divisible by nnodes ({nnodes})"
            )
        if ring_size < 1 or size % ring_size:
            raise ValueError(
                f"MAGI-2 ring_degree ({ring_size}) must divide num_gpus ({size})"
            )
        if ring_size > 1 and current_platform.is_npu():
            raise ValueError(
                "MAGI-2 ring_degree > 1 is not supported on Ascend NPU; "
                f"got ring_degree={ring_size}"
            )
        if tp_size > 1 and (
            ring_size != 1
            or not current_platform.is_cuda()
            or server_args.attention_backend not in (None, "fa")
            or (server_args.component_attention_backends or {}).get("transformer")
            not in (None, "fa")
            or tp_size * server_args.ulysses_degree != size
        ):
            raise ValueError(
                "MAGI-2 TP requires Ring=1, CUDA FA and TP x Ulysses = num_gpus"
            )
        expected_ep = size // ring_size
        expected_ulysses = expected_ep // tp_size
        ulysses_size = server_args.ulysses_degree
        if ulysses_size is not None and ulysses_size != expected_ulysses:
            raise ValueError(
                "MAGI-2 requires tp_size * ulysses_degree * ring_degree == num_gpus "
                f"(got tp_size={tp_size}, ulysses_degree={ulysses_size}, "
                f"ring_degree={ring_size}, num_gpus={size})"
            )
        local_gpus = size // nnodes
        if local_gpus % expected_ep:
            raise ValueError(
                "MAGI-2 keeps EP and Qwen TP intra-node: local_gpus "
                f"({local_gpus} = {size} / {nnodes}) must be divisible by "
                f"EP=tp_size*ulysses_degree ({expected_ep}, "
                f"tp_size={tp_size}, ulysses_degree={expected_ulysses}, "
                f"ring_degree={ring_size})"
            )
        arch = self.dit_config.arch_config
        if self.ep_size not in (None, expected_ep) or any(
            n % expected_ep for n in (arch.num_query_groups, arch.moe_num_heads)
        ):
            raise ValueError(
                "MAGI-2 requires EP=TP x Ulysses dividing KV and MoE heads "
                f"(got tp={tp_size}, ulysses={expected_ulysses}, ep={self.ep_size}, "
                f"kv_heads={arch.num_query_groups}, moe_heads={arch.moe_num_heads}); "
                "for >8 GPUs combine --ulysses-degree (<=8) with --ring-degree"
            )


def register():
    from sglang.multimodal_gen.configs.sample.magi2 import (
        Magi2BaseSamplingParams,
        Magi2SamplingParams,
    )
    from sglang.multimodal_gen.registry import register_configs

    register_configs(
        sampling_param_cls=Magi2SamplingParams,
        pipeline_config_cls=Magi2PipelineConfig,
        hf_model_paths=["sand-ai/MAGI-2-preview"],
        model_detectors=[
            lambda model_id: (
                "magi-2-preview" in model_id.lower()
                or "magi2-preview" in model_id.lower()
            )
        ],
    )

    from sglang.multimodal_gen.runtime.loader.checkpoints.magi2_base import (
        MAGI2_BASE_HF_REPOS,
    )

    register_configs(
        sampling_param_cls=Magi2BaseSamplingParams,
        pipeline_config_cls=Magi2BasePipelineConfig,
        hf_model_paths=list(MAGI2_BASE_HF_REPOS),
        model_detectors=[lambda name: name.lower() == "magi2basepipeline"],
    )
