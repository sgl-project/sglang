# SPDX-License-Identifier: Apache-2.0
"""A stage without CFG shards a long enough sequence over the CFG ranks as one Ulysses group."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.ltx_2 import LTX2PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.ltx_2_5 import LTX25PipelineConfig
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.distributed import group_coordinator
from sglang.multimodal_gen.runtime.distributed import parallel_state as ps
from sglang.multimodal_gen.runtime.layers.attention.layer import USPAttention
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.pipelines_core.executors.parallel_executor import (
    ParallelExecutor,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import (
    StageParallelismType,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2 import (
    denoising_av,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.denoising_av import (
    CFG_SP_MIN_TOKENS_PER_RANK,
    LTX2RefinementStage,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.platforms.cpu import CpuPlatform
from sglang.multimodal_gen.runtime.server_args import (
    ServerArgs,
    set_global_server_args,
)
from sglang.multimodal_gen.test.unit.conftest import mock_cuda_platform


def _ltx2_stage_server_args(
    *,
    enable_cfg_parallel: bool = True,
    enable_breakable_cuda_graph: bool = False,
    kv_gather_degree: int = 1,
    ulysses_degree: int = 1,
    tp_size: int = 1,
    sp_degree: int = 1,
    hsdp_shard_dim: int = 1,
    num_heads: int = 32,
):
    return SimpleNamespace(
        enable_cfg_parallel=enable_cfg_parallel,
        enable_breakable_cuda_graph=enable_breakable_cuda_graph,
        kv_gather_degree=kv_gather_degree,
        ulysses_degree=ulysses_degree,
        tp_size=tp_size,
        sp_degree=sp_degree,
        hsdp_shard_dim=hsdp_shard_dim,
        pipeline_class_name=None,
        pipeline_config=LTX2PipelineConfig(),
        _dit_num_attention_heads=lambda: num_heads,
        should_use_fsdp_for_component=lambda _: False,
    )


class _Sdpa:
    def forward(self, q, k, v, _ctx):
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2)


def _ulysses_attention() -> USPAttention:
    attn = USPAttention.__new__(USPAttention)
    attn.attn_impl = _Sdpa()
    attn.backend = AttentionBackendEnum.TORCH_SDPA
    attn.skip_sequence_parallel = False
    attn.enable_packed_qkv_input_a2a = False
    attn.sp_attention_mode = "ulysses"
    attn.sp_attention_mode_is_auto = False
    return attn


def _check_folded_topology(rank, rendezvous):
    with patch.object(group_coordinator, "current_platform", CpuPlatform()):
        ps.init_distributed_environment(
            world_size=2,
            rank=rank,
            distributed_init_method=rendezvous,
            local_rank=rank,
            backend="gloo",
            timeout=60,
        )
        ps.initialize_model_parallel(
            classifier_free_guidance_degree=2,
            sequence_parallel_degree=1,
            backend="gloo",
        )
    try:
        folded = ps.get_cfg_sequence_parallel_group()
        cfg = ps.get_cfg_group()
        # a view over the CFG communicators: no new process group per rank
        assert folded.device_group is cfg.device_group
        assert folded.ulysses_group is cfg.device_group
        assert (folded.ranks, folded.rank_in_group) == (cfg.ranks, cfg.rank_in_group)
        assert (folded.ulysses_world_size, folded.ulysses_rank) == (2, rank)
        assert folded.ring_world_size == 1
        assert ps.get_sp_world_size() == 1

        stage = object.__new__(LTX2RefinementStage)
        stage.transformer = None
        stage.pipeline = None
        stage._fsdp_shard_width_cache = None
        stage.server_args = _ltx2_stage_server_args(enable_cfg_parallel=True)
        stage.vae = None
        min_tokens = 2 * CFG_SP_MIN_TOKENS_PER_RANK
        short, long = (
            Req(sampling_params=SamplingParams(), latents=torch.empty(1, n, 1))
            for n in (min_tokens - 2, min_tokens)
        )
        server_args = SimpleNamespace(
            enable_cfg_parallel=True, enable_layerwise_nvtx_marker=False
        )
        with (
            patch.object(denoising_av.current_platform, "is_hopper", return_value=True),
            patch.object(
                ParallelExecutor,
                "_component_residency_request",
                lambda *args: nullcontext(),
            ),
            patch.object(
                ParallelExecutor,
                "_run_stage_with_executor_hooks",
                lambda self, stage, index, batch, args, run_stage, nvtx: run_stage(
                    stage, batch
                ),
            ),
        ):
            executor = ParallelExecutor.__new__(ParallelExecutor)
            seen_short, seen_long = (
                executor._execute_stages(
                    [stage],
                    batch,
                    server_args,
                    lambda *_: (ps.get_sp_world_size(), ps.get_sp_parallel_rank()),
                )
                for batch in (short, long)
            )
        # a short stage 2 runs on the main rank alone; the other keeps its batch
        if rank == 0:
            assert seen_short == (1, 0)
        else:
            assert seen_short is short
        # a long one runs on every CFG rank inside the folded scope
        assert seen_long == (2, rank)
        assert ps.get_sp_world_size() == 1

        torch.manual_seed(0)
        config = LTX2PipelineConfig()
        tokens_per_frame = 6
        video = torch.randn(1, 16 * tokens_per_frame, 8)
        audio = torch.randn(1, 7, 8)
        q, k, v = (torch.randn(1, 8, 4, 16) for _ in range(3))
        expected = _Sdpa().forward(q, k, v, None)
        local = slice(4 * rank, 4 * rank + 4)
        attn = _ulysses_attention()
        with (
            ps.use_sequence_parallel_group(folded),
            set_forward_context(current_timestep=0, attn_metadata=None),
        ):
            batch = Req(
                height=config.vae_scale_factor * config.patch_size * 2,
                width=config.vae_scale_factor * config.patch_size * 3,
            )
            video_shard, _ = config.shard_latents_for_sp(batch, video)
            audio_shard, _ = config.shard_audio_latents_for_sp(batch, audio)
            assert video_shard.shape[1] == 8 * tokens_per_frame
            assert batch.sp_video_start_frame == 8 * rank
            assert audio_shard.shape[1] == 4 and batch.sp_audio_has_padding
            video_gathered = config.gather_latents_for_sp(video_shard, batch)
            audio_gathered = config.gather_audio_latents_for_sp(audio_shard, batch)

            out = attn.forward(q[:, local], k[:, local], v[:, local])
            # LTX-2 keeps audio whole under SP: every key appears once per rank,
            # so the gathered duplicates leave each softmax unchanged
            replicated = attn.forward(q, k, v)
        torch.testing.assert_close(video_gathered, video, rtol=0, atol=0)
        torch.testing.assert_close(audio_gathered, audio, rtol=0, atol=0)
        torch.testing.assert_close(out, expected[:, local])
        torch.testing.assert_close(replicated, expected)
        assert ps.get_sp_world_size() == 1
    finally:
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()
    assert ps.get_cfg_sequence_parallel_group() is None


@pytest.mark.parametrize(
    "platform,graph,tokens_per_rank,warmup,shard",
    [
        ("hopper", False, 2303, False, False),
        ("hopper", False, 2304, False, True),
        ("hopper", False, 768, True, True),
        ("blackwell", False, 2304, False, False),
        ("blackwell", True, 2303, False, False),
        ("blackwell", True, 2304, False, True),
        ("blackwell", True, 768, True, True),
        ("other", True, 2304, False, False),
    ],
)
def test_auto_cfg_sp_is_limited_to_measured_execution_mode(
    platform, graph, tokens_per_rank, warmup, shard
):
    stage = object.__new__(LTX2RefinementStage)
    stage.transformer = None
    stage.pipeline = None
    stage._fsdp_shard_width_cache = None
    stage.server_args = _ltx2_stage_server_args(
        enable_cfg_parallel=True, enable_breakable_cuda_graph=graph
    )
    stage.vae = None
    batch = Req(
        sampling_params=SamplingParams(),
        latents=torch.empty(1, 2 * tokens_per_rank, 1),
        is_warmup=warmup,
    )
    with (
        patch.object(
            denoising_av.current_platform,
            "is_hopper",
            return_value=platform == "hopper",
        ),
        patch.object(
            denoising_av.current_platform,
            "is_blackwell",
            return_value=platform == "blackwell",
        ),
        patch.object(
            denoising_av,
            "get_cfg_sequence_parallel_group",
            return_value=SimpleNamespace(
                world_size=2, ulysses_world_size=2, ring_world_size=1
            ),
        ),
    ):
        result = stage.parallelism_type_for(batch)
    expected = (
        StageParallelismType.SEQUENCE_PARALLEL_OVER_CFG_RANKS
        if shard
        else StageParallelismType.MAIN_RANK_ONLY
    )
    assert result is expected


def _build_ltx2_refinement_stage(
    *,
    config: LTX2PipelineConfig | None = None,
    num_heads: int | None = None,
    transformer=None,
    **server_args_kwargs,
) -> tuple[LTX2RefinementStage, ServerArgs]:
    if config is None:
        config = LTX2PipelineConfig()
    if num_heads is not None:
        config.dit_config.arch_config.num_attention_heads = num_heads
    with (
        mock_cuda_platform(),
        patch.object(PipelineConfig, "from_kwargs", side_effect=lambda _: config),
        patch.object(ServerArgs, "_model_default_uses_cfg", return_value=True),
    ):
        server_args = ServerArgs.from_kwargs(model_path="/fake", **server_args_kwargs)
    set_global_server_args(server_args)
    stage = LTX2RefinementStage(
        transformer=transformer, scheduler=None, distilled_sigmas=[1.0, 0.0], vae=None
    )
    return stage, server_args


@pytest.mark.parametrize(
    ("num_heads", "kv_gather_degree", "expected"),
    [
        (30, 1, StageParallelismType.MAIN_RANK_ONLY),
        (32, 1, StageParallelismType.SEQUENCE_PARALLEL_OVER_CFG_RANKS),
        (30, 2, StageParallelismType.SEQUENCE_PARALLEL_OVER_CFG_RANKS),
    ],
)
def test_cfg_sp_head_divisibility_gate(num_heads, kv_gather_degree, expected):
    """Folding onto Ulysses must skip when local heads do not divide ulysses_world_size."""
    extra = (
        {"kv_gather_degree": kv_gather_degree}
        if kv_gather_degree > 1
        else {"ulysses_degree": 2}
    )
    stage, _ = _build_ltx2_refinement_stage(
        num_heads=num_heads,
        num_gpus=4,
        cfg_parallel_degree=2,
        sp_degree=2,
        use_fsdp_inference=False,
        **extra,
    )
    batch = Req(
        sampling_params=SamplingParams(),
        latents=torch.empty(1, 4 * CFG_SP_MIN_TOKENS_PER_RANK, 1),
    )
    with (
        patch.object(denoising_av.current_platform, "is_hopper", return_value=True),
        patch.object(
            denoising_av,
            "get_cfg_sequence_parallel_group",
            return_value=SimpleNamespace(
                world_size=4, ulysses_world_size=4, ring_world_size=1
            ),
        ),
    ):
        assert stage.parallelism_type_for(batch) is expected


@pytest.mark.parametrize(
    ("variant", "video_frames", "audio_tokens", "expected"),
    [
        # LTX-2 and LTX-2.5 keep audio replicated, so 126 audio tokens do not
        # introduce a mask when 16 video frames divide evenly across 4 ranks.
        ("ltx_2", 16, 126, StageParallelismType.SEQUENCE_PARALLEL_OVER_CFG_RANKS),
        ("ltx_2_5", 16, 126, StageParallelismType.SEQUENCE_PARALLEL_OVER_CFG_RANKS),
        ("ltx_2", 18, 126, StageParallelismType.MAIN_RANK_ONLY),
        # LTX-2.3 two-stage shards audio latents under SP: 121 frames @ 24 fps
        # gives 16 video frames and 126 audio tokens, so folding ring=2 -> ring=4
        # would pad audio to 128 and pass an explicit mask.
        ("ltx_2_3", 16, 126, StageParallelismType.MAIN_RANK_ONLY),
        ("ltx_2_3", 18, 128, StageParallelismType.MAIN_RANK_ONLY),
        ("ltx_2_3", 16, 128, StageParallelismType.SEQUENCE_PARALLEL_OVER_CFG_RANKS),
    ],
)
def test_cfg_sp_ring_fold_skips_when_padding_mask_would_be_introduced(
    variant, video_frames, audio_tokens, expected
):
    """Folding onto ring > 1 skips only when sharded video or audio would pad."""
    if variant == "ltx_2_5":
        config = LTX25PipelineConfig()
    else:
        config = LTX2PipelineConfig()
        config.vae_config.arch_config.ltx_variant = variant
    stage, server_args = _build_ltx2_refinement_stage(
        config=config,
        pipeline_class_name="LTX2TwoStagePipeline",
        num_gpus=4,
        cfg_parallel_degree=2,
        sp_degree=2,
        ulysses_degree=1,
        ring_degree=2,
        use_fsdp_inference=False,
    )
    config = server_args.pipeline_config
    # 24 x 32 latent spatial grid = 768 tokens/frame -> 16 frames = 12,288 > 4 * 2304.
    height = config.vae_scale_factor * config.patch_size * 24
    width = config.vae_scale_factor * config.patch_size * 32
    tokens_per_frame = 24 * 32
    batch = Req(
        sampling_params=SamplingParams(),
        height=height,
        width=width,
        latents=torch.empty(1, video_frames * tokens_per_frame, 1),
        audio_latents=torch.empty(1, audio_tokens, 1),
    )
    with (
        patch.object(denoising_av.current_platform, "is_hopper", return_value=True),
        patch.object(
            denoising_av,
            "get_cfg_sequence_parallel_group",
            return_value=SimpleNamespace(
                world_size=4, ulysses_world_size=1, ring_world_size=4
            ),
        ),
    ):
        assert stage.parallelism_type_for(batch) is expected


def test_ltx2_refinement_keeps_fsdp_shard_group_in_lockstep_for_dp_cfg_fallback():
    """Short refinement keeps FSDP shard groups in lockstep whenever shards cross CFG."""
    stage_dp_cfg, dp_cfg_fsdp = _build_ltx2_refinement_stage(
        num_gpus=4,
        dp_size=2,
        cfg_parallel_degree=2,
        use_fsdp_inference=True,
    )
    assert dp_cfg_fsdp.dit_cpu_offload is False
    assert dp_cfg_fsdp.hsdp_shard_dim == 2

    short_batch = Req(
        sampling_params=SamplingParams(),
        latents=torch.empty(1, 2 * CFG_SP_MIN_TOKENS_PER_RANK - 2, 1),
    )
    with (
        patch.object(denoising_av.current_platform, "is_hopper", return_value=True),
        patch.object(
            denoising_av,
            "get_cfg_sequence_parallel_group",
            return_value=SimpleNamespace(
                world_size=2, ulysses_world_size=2, ring_world_size=1
            ),
        ),
    ):
        assert (
            stage_dp_cfg.parallelism_type_for(short_batch)
            is StageParallelismType.REPLICATED
        )

    # CFG=2, SP=3 with HSDP replicate=3 / shard=2 places middle shard [2, 3]
    # across the CFG boundary even though shard_dim (2) < sp_degree (3).
    stage_nondiv_hsdp, _ = _build_ltx2_refinement_stage(
        num_gpus=6,
        cfg_parallel_degree=2,
        sp_degree=3,
        ulysses_degree=1,
        ring_degree=3,
        hsdp_replicate_dim=3,
        hsdp_shard_dim=2,
        use_fsdp_inference=True,
    )
    assert stage_nondiv_hsdp.parallelism_type is StageParallelismType.REPLICATED

    # When hsdp_shard_dim divides sp_degree (e.g. CFG=2, SP=2, HSDP rep=2/shard=2),
    # CFG rank 0's shard group never waits on CFG rank 1, so MAIN_RANK_ONLY remains valid.
    stage_hsdp, _ = _build_ltx2_refinement_stage(
        num_gpus=4,
        cfg_parallel_degree=2,
        sp_degree=2,
        hsdp_replicate_dim=2,
        hsdp_shard_dim=2,
        use_fsdp_inference=True,
    )
    assert stage_hsdp.parallelism_type is StageParallelismType.MAIN_RANK_ONLY


def test_ltx2_refinement_caches_fsdp_shard_width_for_active_transformer():
    """Repeated parallelism_type calls reuse cached FSDP shard width per transformer."""

    class _CountingTransformer(torch.nn.Module):
        def __init__(self, shard_width: int):
            super().__init__()
            self.shard_width = shard_width
            self.param_walks = 0
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def parameters(self, recurse: bool = True):
            self.param_walks += 1
            mesh = SimpleNamespace(size=lambda dim: self.shard_width)
            yield SimpleNamespace(device_mesh=mesh)

    transformer = _CountingTransformer(shard_width=2)
    stage, _ = _build_ltx2_refinement_stage(
        transformer=transformer,
        num_gpus=6,
        cfg_parallel_degree=2,
        sp_degree=3,
        ulysses_degree=1,
        ring_degree=3,
        hsdp_replicate_dim=3,
        hsdp_shard_dim=2,
        use_fsdp_inference=False,
    )
    with (
        patch.object(denoising_av, "is_fsdp_managed_module", return_value=True),
        patch.object(denoising_av, "model_parallel_is_initialized", return_value=True),
        patch.object(denoising_av, "get_sp_world_size", return_value=3),
        patch.object(denoising_av, "get_decode_parallel_world_size", return_value=1),
        patch.object(denoising_av, "DTensor", SimpleNamespace),
    ):
        assert stage.parallelism_type is StageParallelismType.REPLICATED
        assert stage.parallelism_type is StageParallelismType.REPLICATED
        assert transformer.param_walks == 1

        # Replacing the active transformer invalidates the cache.
        replacement = _CountingTransformer(shard_width=3)
        stage.transformer = replacement
        assert stage.parallelism_type is StageParallelismType.MAIN_RANK_ONLY
        assert replacement.param_walks == 1


@pytest.mark.skipif(
    torch.version.hip is not None,
    reason="ROCm builds query GPU 0 while importing sglang, which fails with the "
    "GPUs hidden for these CPU workers",
)
def test_stage_without_cfg_shards_over_cfg_ranks(tmp_path, monkeypatch):
    # gloo ranks on CPU: hide the GPUs so no communicator binds rank 1 to a
    # device a 1-GPU runner lacks, and keep the CUDA-IPC all-to-all off
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
    monkeypatch.setenv("SGLANG_DIFFUSION_IPC_A2A", "0")
    rendezvous = (tmp_path / "rendezvous").as_uri()
    mp.spawn(_check_folded_topology, args=(rendezvous,), nprocs=2)


def _check_generalized_cfg_sp_and_fsdp_mesh(rank, rendezvous):
    with patch.object(group_coordinator, "current_platform", CpuPlatform()):
        ps.init_distributed_environment(
            world_size=4,
            rank=rank,
            distributed_init_method=rendezvous,
            local_rank=rank,
            backend="gloo",
            timeout=60,
        )
        # Case 1: cfg=2, sp=2 (ulysses=2, ring=1) -> folds into 4-rank Ulysses SP.
        ps.initialize_model_parallel(
            classifier_free_guidance_degree=2,
            sequence_parallel_degree=2,
            ulysses_degree=2,
            ring_degree=1,
            backend="gloo",
        )
    try:
        folded = ps.get_cfg_sequence_parallel_group()
        assert folded is not None
        assert folded.ranks == [0, 1, 2, 3]
        assert folded.world_size == 4
        assert (folded.ulysses_world_size, folded.ulysses_rank) == (4, rank)
        assert folded.ring_world_size == 1
        assert folded.device_group is ps.get_world_group().device_group

        torch.manual_seed(7)
        q, k, v = (torch.randn(1, 16, 8, 16) for _ in range(3))
        expected = _Sdpa().forward(q, k, v, None)
        local = slice(4 * rank, 4 * rank + 4)
        attn = _ulysses_attention()
        with (
            ps.use_sequence_parallel_group(folded),
            set_forward_context(current_timestep=0, attn_metadata=None),
        ):
            out = attn.forward(q[:, local], k[:, local], v[:, local])
        torch.testing.assert_close(out, expected[:, local])
        assert ps.get_sp_world_size() == 2

        # 2D HSDP inside sp-cfg (replicate=2 over CFG, shard=2 over SP).
        hsdp_mesh = ps.get_fsdp_device_mesh(2, 2, device_type="cpu")
        assert hsdp_mesh.mesh.tolist() == [[0, 1], [2, 3]]
    finally:
        ps.destroy_model_parallel()

    # Case 2: tp=2, sp=2 -> orthogonal FSDP mesh must isolate TP ranks [0,2] & [1,3].
    with patch.object(group_coordinator, "current_platform", CpuPlatform()):
        ps.initialize_model_parallel(
            tensor_parallel_degree=2,
            sequence_parallel_degree=2,
            ulysses_degree=2,
            ring_degree=1,
            backend="gloo",
        )
    try:
        fsdp_mesh = ps.get_fsdp_device_mesh(1, 2, device_type="cpu")
        expected_fsdp_ranks = [0, 2] if rank % 2 == 0 else [1, 3]
        assert fsdp_mesh.mesh.tolist() == expected_fsdp_ranks
        assert ps.get_cfg_sequence_parallel_group() is None
    finally:
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()


@pytest.mark.skipif(
    torch.version.hip is not None,
    reason="ROCm builds query GPU 0 while importing sglang, which fails with the "
    "GPUs hidden for these CPU workers",
)
def test_cfg_sp_folding_generalizes_to_sp_gt_1_and_orthogonal_fsdp(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
    monkeypatch.setenv("SGLANG_DIFFUSION_IPC_A2A", "0")
    rendezvous = (tmp_path / "rendezvous_4").as_uri()
    mp.spawn(_check_generalized_cfg_sp_and_fsdp_mesh, args=(rendezvous,), nprocs=4)
