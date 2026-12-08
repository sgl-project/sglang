"""Startup vetoes must preserve full-vocabulary output before any observer."""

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
from sglang.srt.model_executor.forward_mode import ForwardMode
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


def _runner(monkeypatch, *, capable=True):
    class Model(torch.nn.Module):
        supports_deferred_decode_logits = capable

    model = Model()
    processor = LogitsProcessor.__new__(LogitsProcessor)
    torch.nn.Module.__init__(processor)
    processor.defer_decode_gather_available = True
    processor.defer_decode_gather = False
    processor.defer_verify_gather = False
    processor.vocab_size = 8
    processor.beam_trie_output_head = processor.final_logit_softcapping = None
    processor.verify_lm_head = processor.logit_scale = None
    processor.do_tensor_parallel_all_gather = True
    processor.do_tensor_parallel_all_gather_dp_attn = False
    processor.use_attn_tp_group = processor.use_tp_lm_head_all_to_all = False
    processor._gather_dp_attn_hidden_states = lambda hidden, meta: (hidden, hidden)
    processor._compute_lm_head = lambda *a, **kw: torch.arange(4).float().view(1, 4)
    processor._logits_gatherer = lambda local: torch.cat(
        (local, torch.arange(4, 8).float().view(1, 4)), dim=-1
    )
    # Substitute CPU/device eligibility while retaining startup and output policy.
    processor._can_defer_decode_gather = lambda *a: processor.defer_decode_gather
    processor._can_use_tp_lm_head_all_to_all = lambda *a: False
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
    runner, _ = _runner(monkeypatch)
    runner.model = object()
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
    assert not runner.sampling_pipeline.sharded_greedy_allowed
    agreement.assert_called_once()
    assert agreement.call_args.args[0].item() == 0
    assert agreement.call_args.kwargs["group"] is group
    assert agreement.call_args.kwargs["op"] == torch.distributed.ReduceOp.MIN


@pytest.mark.parametrize("kind", ["forward_observer", "sampling_observer"])
def test_active_deferral_refuses_late_observer_registration(monkeypatch, kind):
    runner, processor = _runner(monkeypatch)
    runner.freeze_sharded_greedy_configuration()
    assert processor.defer_decode_gather
    with pytest.raises(ValueError, match="SGLANG_ENABLE_SHARDED_GREEDY_DECODE"):
        setattr(runner, kind, Mock())
    assert getattr(runner, kind) is None


@pytest.mark.parametrize(
    "veto",
    [
        "forward_observer",
        "sampling_observer",
        "model_capability",
        "capable_child_in_wrapper",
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
def test_startup_veto_preserves_full_vocabulary_before_consumers(monkeypatch, veto):
    """A startup veto must prevent exposing four local columns as eight logits."""
    runner, processor = _runner(monkeypatch, capable=veto != "model_capability")
    observer = None
    if veto in ("forward_observer", "sampling_observer"):
        observer = Mock(is_active=Mock(return_value=False))
        setattr(runner, veto, observer)
    elif veto == "capable_child_in_wrapper":

        class Wrapper(torch.nn.Module):
            pass

        wrapper = Wrapper()
        wrapper.child = runner.model
        runner.model = wrapper
    elif veto == "custom_sampler":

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
    with ExitStack() as stack:
        if veto.startswith("SGLANG_"):
            stack.enter_context(getattr(envs, veto).override(True))
        runner.freeze_sharded_greedy_configuration()
    metadata = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        next_token_logits_buffer=None,
        decode_deferred_gather=False,
    )
    actual = processor._get_logits(torch.ones(1, 4), None, metadata)
    torch.testing.assert_close(actual, torch.arange(8).float().view(1, 8))
    assert not metadata.decode_deferred_gather
    if observer is not None:
        observer.is_active.return_value = True
        setattr(runner, veto, Mock())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
