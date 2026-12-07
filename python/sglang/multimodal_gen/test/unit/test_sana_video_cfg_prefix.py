from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.multimodal_gen.runtime.distributed.cfg_policy import CFGPolicy
from sglang.multimodal_gen.runtime.models.dits import sana_video


def test_pair_handoff_exists_only_within_the_native_step(monkeypatch):
    from sglang.multimodal_gen.runtime.distributed.cfg_policy import CFGBranch
    from sglang.multimodal_gen.runtime.pipelines import sana_video as pipeline

    policy = CFGPolicy([CFGBranch("cond", True, {}), CFGBranch("uncond", False, {})])
    local = SimpleNamespace(is_cuda=True, shape=(1, 16, 21, 60, 104))
    ctx = SimpleNamespace(
        cfg_policy=policy, latents=local, target_dtype=torch.bfloat16, extra={}
    )
    model = object.__new__(sana_video.SanaVideoTransformer3DModel)
    torch.nn.Module.__init__(model)
    model.eval()
    step = SimpleNamespace(current_model=model)
    batch = SimpleNamespace(
        sampling_params=SimpleNamespace(quality="lossless"),
        enable_teacache=False,
        enable_spectrum=False,
    )
    args = SimpleNamespace(
        num_gpus=1,
        enable_breakable_cuda_graph=False,
        enable_torch_compile=False,
        use_fsdp_inference=False,
        residency_mode=lambda component: pipeline.RESIDENT,
        quantization=None,
        component_quantizations={},
    )
    lora = SimpleNamespace(is_lora_set=lambda: False)
    state = SimpleNamespace(pipeline=lambda: lora, _cache_dit_enabled=False)
    stage = object.__new__(pipeline.SanaVideoDenoisingStage)
    stage.pipeline = state.pipeline
    stage._cache_dit_enabled = False
    stage.set_profile_stage_name("SanaVideoDenoisingStage")
    assert stage._profile_stage_name == "DenoisingStage"
    stage.set_profile_stage_name("denoising_stage")
    assert stage._profile_stage_name == "denoising_stage"
    handoffs = []

    def native_step(self, ctx, step, batch, args):
        first, second = ctx.cfg_policy.branches
        memo = first.kwargs.get("first_block_cfg_prefix")
        assert memo is second.kwargs.get("first_block_cfg_prefix")
        handoffs.append(memo)
        if memo is not None:
            memo.append(torch.tensor(1))
        if len(handoffs) == 2:
            raise RuntimeError("cancel request")

    monkeypatch.setattr(pipeline.DenoisingStage, "_run_denoising_step", native_step)
    with torch.inference_mode():
        stage._run_denoising_step(ctx, step, batch, args)
        assert (
            ctx.cfg_policy is policy
            and "first_block_cfg_prefix" not in policy.branches[0].kwargs
        )
        with pytest.raises(RuntimeError, match="cancel request"):
            stage._run_denoising_step(ctx, step, batch, args)
        assert ctx.cfg_policy is policy and handoffs[0] is not handoffs[1]
        assert not handoffs[0] and not handoffs[1]
        args.num_gpus = 2
        stage._run_denoising_step(ctx, step, batch, args)
        args.num_gpus = 1
        args.enable_breakable_cuda_graph = True
        stage._run_denoising_step(ctx, step, batch, args)
        args.enable_breakable_cuda_graph = False
        lora.is_lora_set = lambda: True
        stage._run_denoising_step(ctx, step, batch, args)
        assert handoffs[2:] == [None, None, None]


@torch.no_grad()
def test_first_block_reuses_only_its_text_independent_part(
    single_process_model_parallel,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    block = sana_video.SanaVideoTransformerBlock(
        24, 2, 12, 2, 12, 24, 2, 1e-5, False
    ).to(device)
    gen = torch.Generator(device=device).manual_seed(19)
    for p in block.parameters():
        p.copy_(torch.randn(p.shape, generator=gen, device=device) * 0.15)
    hidden = torch.randn(1, 9, 24, generator=gen, device=device)
    cond, uncond = torch.randn(2, 1, 5, 24, generator=gen, device=device).unbind()
    timestep = torch.randn(1, 1, 144, generator=gen, device=device)
    mask = torch.arange(5, device=device)[None] < 4
    neg_mask = torch.arange(5, device=device)[None] < 2
    cos = torch.randn(1, 9, 1, 12, generator=gen, device=device, dtype=torch.float64)
    sin = torch.randn(1, 9, 1, 12, generator=gen, device=device, dtype=torch.float64)
    args = timestep, 1, 3, 3, (cos, sin)
    expected = block(hidden, cond, mask, *args), block(hidden, uncond, neg_mask, *args)
    with patch.object(block.attn1, "forward", wraps=block.attn1.forward) as attn:
        handoff = []
        actual = (
            block(hidden, cond, mask, *args, cfg_prefix=handoff),
            block(hidden, uncond, neg_mask, *args, cfg_prefix=handoff),
        )
        assert attn.call_count == 1
        assert not handoff
    assert not torch.equal(*expected)
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)
