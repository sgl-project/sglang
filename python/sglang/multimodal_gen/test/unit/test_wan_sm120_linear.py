"""The RTX 5090 Wan fixed-tile option keys off the resolved pipeline config."""

from types import SimpleNamespace

from sglang.multimodal_gen.configs.pipeline_configs.wan import (
    Wan2_2_I2V_A14B_Config,
    Wan2_2_T2V_A14B_Config,
    WanT2V480PConfig,
)
from sglang.multimodal_gen.runtime.layers.wan_sm120_linear import _supported_service


def _args(pipeline_config, **overrides):
    values = dict(
        pipeline_config=pipeline_config,
        model_id=None,
        num_gpus=1,
        lora_path=None,
        lora_paths=None,
        allow_request_lora_paths=False,
        enable_torch_compile=False,
        enable_breakable_cuda_graph=False,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_resolved_a14b_pipeline_does_not_need_model_id():
    config = Wan2_2_T2V_A14B_Config()
    assert _supported_service(_args(config))
    assert not _supported_service(_args(config, num_gpus=2))
    assert not _supported_service(_args(config, lora_path="adapter"))
    assert not _supported_service(_args(config, lora_paths=["a=adapter"]))
    assert not _supported_service(_args(config, allow_request_lora_paths=True))
    assert not _supported_service(_args(config, enable_torch_compile=True))
    assert not _supported_service(_args(config, enable_breakable_cuda_graph=True))


def test_other_wan_pipelines_are_rejected():
    for config in (WanT2V480PConfig(), Wan2_2_I2V_A14B_Config()):
        assert not _supported_service(
            _args(config, model_id="Wan-AI/Wan2.2-T2V-A14B-Diffusers")
        )
