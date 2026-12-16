"""Unit tests for opt-in BF16 GraphSharedOutput logits buffer and lazy FP32 promotion."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from sglang.kernels.ops.sampling import softmax as sampling_softmax
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import (
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.layers.logprob_processor import compute_spec_logprobs
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.graph_shared_output import (
    GraphSharedOutput,
    _resolve_logits_dtype,
)
from sglang.srt.sampling.sampling_pipeline import SamplingPipeline
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _make_runner(
    *,
    dtype=torch.bfloat16,
    device="cuda:0",
    softcap=None,
    lm_head_fp32=False,
    lm_head_fp32_out=False,
    enable_fp32_lm_head=False,
):
    return SimpleNamespace(
        dtype=dtype,
        device=device,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                final_logit_softcapping=softcap,
                enable_lm_head_fp32=lm_head_fp32,
                enable_lm_head_output_fp32=lm_head_fp32_out,
            )
        ),
        server_args=SimpleNamespace(enable_fp32_lm_head=enable_fp32_lm_head),
        max_shared_logits_buffer_rows=lambda: 8,
    )


def _mock_runtime(
    *, tp_size=1, attn_dp_size=1, rl_target=None, rejection_sampling=False
):
    parallel = SimpleNamespace(tp_size=tp_size, attn_dp_size=attn_dp_size)
    exec_ctx = SimpleNamespace(
        deterministic=SimpleNamespace(rl_on_policy_target=rl_target),
        graph=SimpleNamespace(
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(backend=Backend.FULL, bs=[1, 8])
            )
        ),
    )
    spec_ctx = SimpleNamespace(speculative_use_rejection_sampling=rejection_sampling)
    return parallel, exec_ctx, spec_ctx


def test_resolve_logits_dtype_guards():
    parallel, exec_ctx, spec_ctx = _mock_runtime()
    with (
        patch(
            "sglang.srt.model_executor.graph_shared_output.get_parallel",
            return_value=parallel,
        ),
        patch(
            "sglang.srt.model_executor.graph_shared_output.get_exec",
            return_value=exec_ctx,
        ),
        patch(
            "sglang.srt.model_executor.graph_shared_output.get_spec",
            return_value=spec_ctx,
        ),
        patch(
            "sglang.srt.model_executor.graph_shared_output.is_cuda",
            return_value=True,
        ),
    ):
        runner = _make_runner()
        # Disabled by default -> FP32.
        with envs.SGLANG_OPT_BF16_GRAPH_LOGITS_BUFFER.override(False):
            assert _resolve_logits_dtype(runner, torch.device("cuda:0")) == torch.float

        with envs.SGLANG_OPT_BF16_GRAPH_LOGITS_BUFFER.override(True):
            assert (
                _resolve_logits_dtype(runner, torch.device("cuda:0")) == torch.bfloat16
            )
            # Non-CUDA, non-BF16, softcap, fp32-lm-head, or fp32-output stay FP32.
            assert _resolve_logits_dtype(runner, torch.device("cpu")) == torch.float
            assert (
                _resolve_logits_dtype(
                    _make_runner(dtype=torch.float16), torch.device("cuda:0")
                )
                == torch.float
            )
            assert (
                _resolve_logits_dtype(
                    _make_runner(softcap=30.0), torch.device("cuda:0")
                )
                == torch.float
            )
            assert (
                _resolve_logits_dtype(
                    _make_runner(lm_head_fp32=True), torch.device("cuda:0")
                )
                == torch.float
            )
            assert (
                _resolve_logits_dtype(
                    _make_runner(lm_head_fp32_out=True), torch.device("cuda:0")
                )
                == torch.float
            )
            assert (
                _resolve_logits_dtype(
                    _make_runner(enable_fp32_lm_head=True), torch.device("cuda:0")
                )
                == torch.float
            )

    # ROCm/HIP (device.type == "cuda" but is_cuda() == False) stays FP32.
    with (
        envs.SGLANG_OPT_BF16_GRAPH_LOGITS_BUFFER.override(True),
        patch(
            "sglang.srt.model_executor.graph_shared_output.get_parallel",
            return_value=parallel,
        ),
        patch(
            "sglang.srt.model_executor.graph_shared_output.get_exec",
            return_value=exec_ctx,
        ),
        patch(
            "sglang.srt.model_executor.graph_shared_output.get_spec",
            return_value=spec_ctx,
        ),
        patch(
            "sglang.srt.model_executor.graph_shared_output.is_cuda",
            return_value=False,
        ),
    ):
        assert (
            _resolve_logits_dtype(_make_runner(), torch.device("cuda:0")) == torch.float
        )

    # Multi-GPU TP, DP-attn, RL on-policy target, and rejection sampling stay FP32.
    for kw in (
        {"tp_size": 2},
        {"attn_dp_size": 2},
        {"rl_target": "fsdp"},
        {"rejection_sampling": True},
    ):
        par, exc, spc = _mock_runtime(**kw)
        with (
            envs.SGLANG_OPT_BF16_GRAPH_LOGITS_BUFFER.override(True),
            patch(
                "sglang.srt.model_executor.graph_shared_output.get_parallel",
                return_value=par,
            ),
            patch(
                "sglang.srt.model_executor.graph_shared_output.get_exec",
                return_value=exc,
            ),
            patch(
                "sglang.srt.model_executor.graph_shared_output.get_spec",
                return_value=spc,
            ),
            patch(
                "sglang.srt.model_executor.graph_shared_output.is_cuda",
                return_value=True,
            ),
        ):
            assert (
                _resolve_logits_dtype(_make_runner(), torch.device("cuda:0"))
                == torch.float
            )


def test_graph_shared_output_allocates_requested_dtype():
    shared = GraphSharedOutput(
        device=torch.device("cpu"), max_rows=8, dtype=torch.bfloat16
    )
    buf = shared.get_logits_buffer(32, rows=4)
    assert buf.dtype == torch.bfloat16
    assert tuple(buf.shape) == (4, 32)


def test_borrow_logits_buffer_guards_quantized_weights_and_copy_fallback():
    proc = LogitsProcessor.__new__(LogitsProcessor)
    proc.use_fp32_lm_head = False
    proc.use_fp32_lm_head_output = False
    proc.vocab_size = 16

    hidden = torch.zeros((2, 8), dtype=torch.bfloat16)
    backing = torch.zeros((2, 16), dtype=torch.bfloat16)

    bf16_head = nn.Linear(8, 16, bias=False, dtype=torch.bfloat16)
    borrowed = proc._borrow_logits_buffer_storage(hidden, bf16_head, backing)
    assert borrowed is not None
    assert borrowed.dtype == torch.bfloat16
    assert borrowed.data_ptr() == backing.data_ptr()

    quant_head = SimpleNamespace(weight=torch.zeros((16, 8), dtype=torch.uint8))
    assert proc._borrow_logits_buffer_storage(hidden, quant_head, backing) is None

    # _copy_logits_to_buffer ignores a BF16 buffer when FP32 output is requested,
    # including when logits IS the BF16 logits_buffer tensor itself.
    meta = SimpleNamespace(next_token_logits_buffer=backing)
    logits = torch.randn((2, 16), dtype=torch.bfloat16)
    fp32 = proc._copy_logits_to_buffer(logits, meta, use_buffer=True)
    assert fp32.dtype == torch.float32
    torch.testing.assert_close(fp32, logits.float(), rtol=0, atol=0)

    backing.copy_(logits)
    fp32_same = proc._copy_logits_to_buffer(backing, meta, use_buffer=True)
    assert fp32_same.dtype == torch.float32
    torch.testing.assert_close(fp32_same, logits.float(), rtol=0, atol=0)


def test_compute_lm_head_drops_bf16_out_when_fp32_output_enabled():
    proc = LogitsProcessor.__new__(LogitsProcessor)
    proc.use_fp32_lm_head = False
    proc.use_fp32_lm_head_output = True
    proc.rl_on_policy_target = None

    hidden = torch.randn((2, 8), dtype=torch.bfloat16)
    head = nn.Linear(8, 16, bias=False, dtype=torch.bfloat16)
    bf16_out = torch.empty((2, 16), dtype=torch.bfloat16)

    seen_out = []

    def fake_mm(a, b, *, out_dtype=None, out=None):
        seen_out.append(out)
        return torch.matmul(a.float(), b.float())

    with (
        patch(
            "sglang.srt.layers.logits_processor._lm_head_uses_mm_out_dtype",
            return_value=True,
        ),
        patch(
            "sglang.srt.layers.quantization.unquant.sm12x_fp32_lm_head_applies",
            return_value=False,
        ),
        patch(
            "sglang.srt.layers.logits_processor._gfx1250_lmhead_applies",
            return_value=False,
        ),
        patch("torch.mm", side_effect=fake_mm),
    ):
        res = proc._compute_lm_head(hidden, head, out=bf16_out)
    assert seen_out == [None]
    assert res.dtype == torch.float32


def test_sampling_softmax_returns_fp32_for_bf16_without_temperature():
    logits = torch.randn((4, 64), dtype=torch.bfloat16)
    probs = sampling_softmax(logits, temperatures=None)
    assert probs.dtype == torch.float32
    torch.testing.assert_close(
        probs, torch.softmax(logits.float(), dim=-1), rtol=1e-6, atol=1e-6
    )


def test_compute_spec_logprobs_promotes_bf16_to_fp32():
    bf16_logits = torch.randn((6, 32), dtype=torch.bfloat16)
    accept_tokens = torch.randint(0, 32, (6,), dtype=torch.int64)
    batch = SimpleNamespace(
        seq_lens=[10, 12],
        sampling_info=SimpleNamespace(
            facts=SimpleNamespace(all_greedy=True),
            temperatures=torch.ones((2, 1), dtype=torch.float32),
        ),
        top_logprobs_nums=[0, 0],
        token_ids_logprobs=None,
    )
    out_bf16 = LogitsProcessorOutput(next_token_logits=bf16_logits)
    out_fp32 = LogitsProcessorOutput(next_token_logits=bf16_logits.float())
    compute_spec_logprobs(batch, out_bf16, bf16_logits, accept_tokens, width=3)
    compute_spec_logprobs(batch, out_fp32, bf16_logits.float(), accept_tokens, width=3)
    assert out_bf16.next_token_logprobs.dtype == torch.float32
    torch.testing.assert_close(
        out_bf16.next_token_logprobs, out_fp32.next_token_logprobs, rtol=0, atol=0
    )


def test_sampling_pipeline_lazy_fp32_promotion():
    seen_dtypes = []

    def fake_sampler(logits_output, *_args, **_kwargs):
        seen_dtypes.append(logits_output.next_token_logits.dtype)
        return logits_output.next_token_logits.argmax(dim=-1)

    pipeline = SamplingPipeline(sampler=fake_sampler, watermark=None)

    def make_batch(all_greedy: bool, edits_logits: bool = False):
        facts = SimpleNamespace(
            all_greedy=all_greedy,
            edits_logits=edits_logits,
            penalties=False,
            logit_bias=False,
            grammar=False,
            custom_logit_processor=False,
        )
        return SimpleNamespace(
            sampling_info=SimpleNamespace(
                facts=facts,
                penalties=None,
                sampling_mask_batch_indices=None,
                logit_bias=None,
                grammars=None,
                custom_logit_processor=None,
                vocab_size=16,
                device=torch.device("cpu"),
            ),
            return_logprob=False,
            top_logprobs_nums=None,
            token_ids_logprobs=None,
            forward_mode=ForwardMode.DECODE,
            positions=torch.zeros(2, dtype=torch.int64),
            seq_lens=torch.ones(2, dtype=torch.int64),
        )

    # Pure greedy stays BF16.
    greedy_out = LogitsProcessorOutput(
        next_token_logits=torch.randn((2, 16), dtype=torch.bfloat16)
    )
    pipeline.sample(
        greedy_out, make_batch(all_greedy=True), observer=None, graph_token_ids=None
    )
    assert seen_dtypes[-1] == torch.bfloat16

    # Non-greedy promotes lazily to FP32.
    sampled_out = LogitsProcessorOutput(
        next_token_logits=torch.randn((2, 16), dtype=torch.bfloat16)
    )
    pipeline.sample(
        sampled_out, make_batch(all_greedy=False), observer=None, graph_token_ids=None
    )
    assert seen_dtypes[-1] == torch.float32


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
