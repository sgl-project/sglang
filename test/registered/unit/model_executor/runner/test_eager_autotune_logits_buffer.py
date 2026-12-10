"""Eager flashinfer autotune must not allocate the FP32 LM-head logits buffer.

The autotune dummy forward runs with ``run_lm_head=False``, so
``LogitsProcessor`` early-returns before touching ``next_token_logits_buffer``.
Allocating it eagerly reserves ``(max_bs * width, vocab_size)`` FP32 HBM
(~297 MiB at bs=512, 594 MiB at bs=1024, up to 2.37 GiB with 4-token MTP).
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.model_executor.runner import base_runner
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _ConcreteEagerRunner(EagerRunner):
    """EagerRunner without __init__; object.__new__ rejects abstract classes."""


def _model_runner(*, speculative: bool):
    return SimpleNamespace(
        device="cpu",
        model_config=SimpleNamespace(
            hidden_size=16,
            vocab_size=152064,
            dtype=torch.float32,
            is_encoder_decoder=False,
            hf_config=SimpleNamespace(max_source_positions=0),
        ),
        attn_backend=SimpleNamespace(get_cuda_graph_seq_len_fill_value=lambda: 1),
        ngram_embedding_manager=SimpleNamespace(enabled=False),
        spec_algorithm=SimpleNamespace(
            is_speculative=lambda: speculative,
        ),
        decode_num_tokens_per_req=lambda: 4,
        get_pp_proxy_topk_size=lambda: 0,
        get_pp_proxy_residual_num_blocks=lambda: 0,
    )


def _eager_runner(*, speculative: bool, max_bs: int = 512):
    runner = object.__new__(_ConcreteEagerRunner)
    runner.model_runner = _model_runner(speculative=speculative)
    runner._eager_max_bs = max_bs
    return runner


@pytest.mark.parametrize("speculative,num_tokens", [(False, 1), (True, 4)])
def test_autotune_buffers_never_allocates_logits_buffer(speculative, num_tokens):
    runner = _eager_runner(speculative=speculative)
    sentinel = object()
    with (
        patch.object(base_runner, "require_mlp_tp_gather", return_value=False),
        patch.object(
            base_runner, "_allocate_decode_buffers", return_value=sentinel
        ) as alloc,
    ):
        buffers, batch_size = runner._autotune_buffers()

    assert buffers is sentinel
    assert batch_size == runner._eager_max_bs
    kwargs = alloc.call_args.kwargs
    assert kwargs["max_bs"] == 512
    assert kwargs["max_num_token"] == 512 * num_tokens
    # The regression: this was left at the allocator default (True).
    assert kwargs["allocate_logits_buffer"] is False


def test_logits_buffer_remains_opt_in_for_other_callers():
    # The eager autotune is the opt-out; PP-DeepGEMM warmup still allocates.
    assert (
        base_runner._allocate_decode_buffers.__kwdefaults__["allocate_logits_buffer"]
        is True
    )
    assert (
        base_runner.BaseRunner._alloc_dummy_decode_buffers.__kwdefaults__[
            "allocate_logits_buffer"
        ]
        is True
    )
