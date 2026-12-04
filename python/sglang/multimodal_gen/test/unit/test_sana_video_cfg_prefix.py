from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.distributed.cfg_policy import CFGPolicy
from sglang.multimodal_gen.runtime.models.dits import sana_video


def test_prefix_matches_only_the_same_request_step_and_inputs(monkeypatch):
    model = SimpleNamespace(training=False, layerwise_offload_managers=[])
    latent = SimpleNamespace(is_cuda=True, shape=(1, 4, 3, 4, 4), dtype=torch.bfloat16)
    timestep = torch.tensor([750])
    batch = SimpleNamespace(
        do_classifier_free_guidance=True,
        cfg_gate_step=None,
        enable_teacache=False,
        enable_spectrum=False,
        is_cfg_negative=False,
        extra={},
    )
    ctx = SimpleNamespace(forward_batch=batch, quality="lossless", current_timestep=7)
    args = SimpleNamespace(
        num_gpus=1,
        enable_breakable_cuda_graph=False,
        enable_torch_compile=False,
        use_fsdp_inference=False,
        dit_cpu_offload=False,
        lora_path=None,
        quantization=None,
        component_quantizations={},
        cache_dit_config=None,
        pipeline_config=SimpleNamespace(cfg_policy=CFGPolicy()),
    )
    monkeypatch.setattr(sana_video, "get_forward_context_or_none", lambda: ctx)
    monkeypatch.setattr(sana_video, "get_global_server_args", lambda: args)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.delenv("SGLANG_CACHE_DIT_ENABLED", raising=False)
    step_prefix = sana_video.SanaVideoTransformer3DModel._serial_cfg_prefix
    with torch.inference_mode():
        original = step_prefix(model, latent, timestep)
        batch.is_cfg_negative = True
        assert step_prefix(model, latent, timestep) is original
        assert step_prefix(model, latent, timestep) is None
        for mismatch in ("latent", "timestep", "step", "request"):
            batch.is_cfg_negative = False
            assert step_prefix(model, latent, timestep) is not None
            batch.is_cfg_negative = True
            ctx.current_timestep += int(mismatch == "step")
            ctx.forward_batch = (
                SimpleNamespace(**(vars(batch) | {"extra": {}}))
                if mismatch == "request"
                else batch
            )
            other_latent = (
                SimpleNamespace(**vars(latent)) if mismatch == "latent" else latent
            )
            other_time = timestep.clone() if mismatch == "timestep" else timestep
            assert step_prefix(model, other_latent, other_time) is None
            ctx.forward_batch = batch
        batch.is_cfg_negative = False
        args.enable_breakable_cuda_graph = True
        assert step_prefix(model, latent, timestep) is None
        args.enable_breakable_cuda_graph = False
        args.num_gpus = 2
        assert step_prefix(model, latent, timestep) is None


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
        actual = block(hidden, cond, mask, *args, cfg_prefix=handoff), block(
            hidden, uncond, neg_mask, *args, cfg_prefix=handoff
        )
        assert attn.call_count == 1
        assert not handoff
    assert not torch.equal(*expected)
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)
