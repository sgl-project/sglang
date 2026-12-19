# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 online FP8 backend selection without model loading."""

from types import SimpleNamespace

from sglang.multimodal_gen.configs.pipeline_configs import minimax_h3 as module


def _resolve(
    monkeypatch,
    quantization,
    *,
    blackwell,
    sm120=False,
    num_gpus=1,
    include_num_gpus=True,
):
    monkeypatch.setattr(module.current_platform, "is_blackwell", lambda: blackwell)
    monkeypatch.setattr(module.current_platform, "is_sm120", lambda: sm120)
    config = module.MiniMaxH3PipelineConfig()
    # The test targets quantization routing only; no attention backend is needed.
    monkeypatch.setattr(config, "resolve_transformer_attention_backend", lambda _: None)
    args = SimpleNamespace(
        performance_mode="speed",
        attention_backend=None,
        component_attention_backends={},
        attention_backend_config=None,
        ring_degree=1,
        enable_torch_compile=False,
        enable_breakable_cuda_graph=False,
        quantization=quantization,
        **({"num_gpus": num_gpus} if include_num_gpus else {}),
    )
    config.validate_server_args(args)
    return args.quantization


def test_base_h3_fp8_selects_mxfp8_on_blackwell(monkeypatch) -> None:
    assert _resolve(monkeypatch, "fp8", blackwell=True) == "mxfp8"
    assert _resolve(monkeypatch, "FP8", blackwell=True) == "mxfp8"


def test_base_h3_fp8_selects_mxfp8_on_sm120(monkeypatch) -> None:
    assert _resolve(monkeypatch, "fp8", blackwell=False, sm120=True) == "mxfp8"


def test_base_h3_other_precision_values_are_unchanged(monkeypatch) -> None:
    for blackwell, sm120 in ((True, False), (False, False), (False, True)):
        assert _resolve(monkeypatch, None, blackwell=blackwell, sm120=sm120) is None
        assert _resolve(monkeypatch, "bf16", blackwell=blackwell, sm120=sm120) is None
        assert _resolve(monkeypatch, "none", blackwell=blackwell, sm120=sm120) is None
        assert (
            _resolve(monkeypatch, "nvfp4", blackwell=blackwell, sm120=sm120) == "nvfp4"
        )


def test_base_h3_fp8_does_not_select_mxfp8_before_blackwell(monkeypatch) -> None:
    assert _resolve(monkeypatch, "fp8", blackwell=False) == "fp8"


def test_base_h3_keeps_per_channel_fp8_on_multi_gpu(monkeypatch) -> None:
    """Multi-rank H3 uses a different backend than the measured TP1 optimum."""
    assert _resolve(monkeypatch, "fp8", blackwell=True, num_gpus=2) == "fp8"
    assert (
        _resolve(monkeypatch, "fp8", blackwell=False, sm120=True, num_gpus=2) == "fp8"
    )


def test_base_h3_optional_gpu_count_defaults_to_single_gpu(monkeypatch) -> None:
    assert (
        _resolve(monkeypatch, "fp8", blackwell=True, include_num_gpus=False) == "mxfp8"
    )
