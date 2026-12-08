"""Observer registration must establish full-logit fallback before graph capture."""

import sys
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

import sglang.srt.layers.logits_processor as logits_processor
import sglang.srt.model_executor.model_runner as model_runner
import sglang.srt.model_executor.model_runner_components.sharded_greedy as sharded_configuration
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.sampler import Sampler
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.sampling.sampling_pipeline import SamplingPipeline
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def startup_env():
    with ExitStack() as stack:
        for flag in (
            envs.SGLANG_SANITIZE_NAN_LOGITS,
            envs.SGLANG_ENABLE_NAN_LOGITS_CHECK,
            envs.SGLANG_ENABLE_ASYNC_ASSERT,
            envs.SGLANG_TRACE_LOGITS_E2E,
            envs.SGLANG_TRACE_LOGITS_E2E_SYNC,
        ):
            stack.enter_context(flag.override(False))
        stack.enter_context(envs.SGLANG_ENABLE_SHARDED_GREEDY_DECODE.override(True))
        yield


def _runner(monkeypatch, capable=True):
    class Model(torch.nn.Module):
        supports_deferred_decode_logits = capable

    model = Model()
    processor = LogitsProcessor.__new__(LogitsProcessor)
    torch.nn.Module.__init__(processor)
    processor.defer_decode_gather_available = True
    processor.defer_decode_gather = False
    model.logits_processor = processor
    sampler = Sampler.__new__(Sampler)
    torch.nn.Module.__init__(sampler)
    runner = ModelRunner.__new__(ModelRunner)
    runner.init_sharded_greedy_configuration()
    runner.model = model
    runner.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["GptOssForCausalLM"])
    )
    runner.sampling_pipeline = SamplingPipeline(sampler=sampler, watermark=None)
    runner._sampling_observer = runner._forward_observer = None
    runner.is_generation = True
    runner.spec_algorithm = SimpleNamespace(is_none=lambda: True)
    parallel = SimpleNamespace(tp_size=2, tp_rank=0, pp_size=1)
    monkeypatch.setattr(logits_processor, "get_parallel", lambda: parallel)
    monkeypatch.setattr(logits_processor, "is_hip", lambda: False)
    monkeypatch.setattr(model_runner, "get_parallel", lambda: parallel)
    monkeypatch.setattr(sharded_configuration, "get_parallel", lambda: parallel)
    monkeypatch.setattr(
        model_runner,
        "get_exec",
        lambda: SimpleNamespace(dllm=SimpleNamespace(dllm_algorithm=None)),
    )
    monkeypatch.setattr(Sampler, "supports_torch_greedy_argmax", lambda _: True)
    return runner, processor


def test_flag_off_startup_skips_model_scan_but_keeps_tp_agreement(monkeypatch):
    """Disabled startup needs neither model traversal nor a rank, but joins TP."""
    runner, processor = _runner(monkeypatch)
    runner.model.modules = Mock(side_effect=AssertionError("disabled model scan"))
    rank_lookup = Mock(side_effect=AssertionError("disabled rank lookup"))
    monkeypatch.setattr(model_runner, "get_parallel", rank_lookup)
    monkeypatch.setattr(sharded_configuration, "get_parallel", rank_lookup)
    group = object()
    monkeypatch.setattr(logits_processor, "is_hip", lambda: True)
    monkeypatch.setattr(
        logits_processor,
        "get_parallel",
        lambda: SimpleNamespace(tp_size=2, tp_group=SimpleNamespace(cpu_group=group)),
    )
    with (
        envs.SGLANG_ENABLE_SHARDED_GREEDY_DECODE.override(False),
        patch.object(torch.distributed, "all_reduce") as agreement,
    ):
        runner.freeze_sharded_greedy_configuration()
    assert not processor.defer_decode_gather
    assert not runner.sampling_pipeline.sharded_greedy_allowed
    rank_lookup.assert_not_called()
    agreement.assert_called_once()
    assert agreement.call_args.args[0].item() == 0
    assert agreement.call_args.kwargs["group"] is group
    assert agreement.call_args.kwargs["op"] == torch.distributed.ReduceOp.MIN


@pytest.mark.parametrize("kind", ["forward_observer", "sampling_observer"])
def test_installed_observer_wins_before_freeze(monkeypatch, kind):
    runner, processor = _runner(monkeypatch)
    observer = Mock(is_active=Mock(return_value=False))
    setattr(runner, kind, observer)
    runner.freeze_sharded_greedy_configuration()
    assert getattr(runner, kind) is observer
    observer.is_active.assert_not_called()
    assert not processor.defer_decode_gather
    assert not runner.sampling_pipeline.sharded_greedy_allowed
    # Later activation/registration stays safe in the frozen full-logit path.
    observer.is_active.return_value = True
    replacement = Mock()
    setattr(runner, kind, replacement)
    assert getattr(runner, kind) is replacement


@pytest.mark.parametrize("kind", ["forward_observer", "sampling_observer"])
def test_active_deferral_refuses_late_observer_registration(monkeypatch, kind):
    runner, processor = _runner(monkeypatch)
    runner.freeze_sharded_greedy_configuration()
    assert processor.defer_decode_gather
    with pytest.raises(ValueError, match="SGLANG_ENABLE_SHARDED_GREEDY_DECODE"):
        setattr(runner, kind, Mock())
    assert getattr(runner, kind) is None


def test_noncapable_model_preserves_forward_observer_registration(monkeypatch):
    runner, processor = _runner(monkeypatch, capable=False)
    runner.freeze_sharded_greedy_configuration()
    observer = Mock()
    runner.forward_observer = observer
    assert runner.forward_observer is observer
    assert not processor.defer_decode_gather


@pytest.mark.parametrize(
    "veto",
    [
        "custom_sampler",
        "greedy_contract",
        "watermark",
        "uocr_graph",
        "uocr_model",
        "SGLANG_SANITIZE_NAN_LOGITS",
        "SGLANG_ENABLE_NAN_LOGITS_CHECK",
        "SGLANG_ENABLE_ASYNC_ASSERT",
        "SGLANG_TRACE_LOGITS_E2E",
        "SGLANG_TRACE_LOGITS_E2E_SYNC",
    ],
)
def test_startup_veto_disables_actual_processor_and_pipeline(monkeypatch, veto):
    runner, processor = _runner(monkeypatch)
    if veto == "custom_sampler":

        class CustomSampler(Sampler):
            pass

        sampler = CustomSampler.__new__(CustomSampler)
        torch.nn.Module.__init__(sampler)
        runner.sampling_pipeline = SamplingPipeline(sampler=sampler, watermark=None)
    elif veto == "greedy_contract":
        monkeypatch.setattr(Sampler, "supports_torch_greedy_argmax", lambda _: False)
    elif veto == "watermark":
        runner.sampling_pipeline = SamplingPipeline(
            sampler=runner.sampling_pipeline.sampler, watermark=Mock()
        )
    elif veto == "uocr_graph":
        runner.uocr_greedy_graph = Mock()
    elif veto == "uocr_model":
        runner.model_config.hf_config = SimpleNamespace(
            architectures=["UnlimitedOCRV2ForCausalLM"],
            sparse_attention_config={"training_stage": "dash"},
        )
    else:
        with getattr(envs, veto).override(True):
            runner.freeze_sharded_greedy_configuration()
        assert not processor.defer_decode_gather
        assert not runner.sampling_pipeline.sharded_greedy_allowed
        return
    runner.freeze_sharded_greedy_configuration()
    assert not processor.defer_decode_gather
    assert not runner.sampling_pipeline.sharded_greedy_allowed


@pytest.mark.parametrize("missing_pipeline", [False, True])
def test_flag_off_freezes_safely_without_replacing_pipeline(
    monkeypatch, missing_pipeline
):
    runner, processor = _runner(monkeypatch)
    pipeline = runner.sampling_pipeline
    if missing_pipeline:
        runner.sampling_pipeline = None
    with envs.SGLANG_ENABLE_SHARDED_GREEDY_DECODE.override(False):
        runner.freeze_sharded_greedy_configuration()
    assert not processor.defer_decode_gather
    if missing_pipeline:
        assert runner.sampling_pipeline is None
    else:
        assert runner.sampling_pipeline is pipeline


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
