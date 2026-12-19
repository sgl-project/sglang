"""Eager flashinfer autotune must skip unused FP32 logits buffers and align decode bs.

EagerRunner.warmup() runs first on both eager and default CUDA-graph servers.
The autotune dummy forward runs with ``run_lm_head=False`` (so
``next_token_logits_buffer`` is never touched), releases its scratch buffers
before ``maybe_flashinfer_autotune_extend()``, and clamps ``autotune_bs`` to the
captured decode ``max_bs`` when decode CUDA graphs are enabled.
"""

import gc
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.model_executor.cuda_graph_config import Backend, Phase
from sglang.srt.model_executor.runner import base_runner, eager_runner
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _ConcreteEagerRunner(EagerRunner):
    """EagerRunner without __init__; object.__new__ rejects abstract classes."""


def _model_runner(
    *,
    speculative: bool,
    decode_tokens_per_req: int = 4,
    is_generation: bool = True,
    is_draft_worker: bool = False,
):
    return SimpleNamespace(
        device="cpu",
        is_generation=is_generation,
        is_draft_worker=is_draft_worker,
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
        decode_num_tokens_per_req=lambda: decode_tokens_per_req if speculative else 1,
        get_pp_proxy_topk_size=lambda: 0,
        get_pp_proxy_residual_num_blocks=lambda: 0,
    )


def _eager_runner(
    *,
    speculative: bool,
    max_bs: int = 512,
    is_generation: bool = True,
    is_draft_worker: bool = False,
):
    runner = object.__new__(_ConcreteEagerRunner)
    runner.model_runner = _model_runner(
        speculative=speculative,
        is_generation=is_generation,
        is_draft_worker=is_draft_worker,
    )
    runner._eager_max_bs = max_bs
    return runner


@pytest.mark.parametrize("speculative,num_tokens", [(False, 1), (True, 4)])
def test_eager_mode_keeps_eager_max_bs_and_skips_logits_buffer(speculative, num_tokens):
    runner = _eager_runner(speculative=speculative, max_bs=512)
    sentinel = object()
    fake_exec = SimpleNamespace(graph=SimpleNamespace(cuda_graph_config=object()))
    fake_disagg = SimpleNamespace(disaggregation_mode="null")
    with (
        patch.object(eager_runner, "get_exec", return_value=fake_exec),
        patch.object(eager_runner, "get_disagg", return_value=fake_disagg),
        patch.object(
            eager_runner,
            "check_cuda_graph_backend",
            side_effect=lambda phase, backend: (
                phase == Phase.DECODE and backend == Backend.DISABLED
            ),
        ),
        patch.object(base_runner, "require_mlp_tp_gather", return_value=False),
        patch.object(
            base_runner, "_allocate_decode_buffers", return_value=sentinel
        ) as alloc,
    ):
        buffers, batch_size = runner._autotune_buffers()

    assert buffers is sentinel
    assert batch_size == 512
    kwargs = alloc.call_args.kwargs
    assert kwargs["max_bs"] == 512
    assert kwargs["max_num_token"] == 512 * num_tokens
    assert kwargs["allocate_logits_buffer"] is False


@pytest.mark.parametrize("speculative,num_tokens", [(False, 1), (True, 4)])
def test_cuda_graph_mode_clamps_autotune_bs_to_decode_max_bs(speculative, num_tokens):
    runner = _eager_runner(speculative=speculative, max_bs=2048)
    sentinel = object()
    fake_exec = SimpleNamespace(graph=SimpleNamespace(cuda_graph_config=object()))
    fake_disagg = SimpleNamespace(disaggregation_mode="null")
    with (
        patch.object(eager_runner, "get_exec", return_value=fake_exec),
        patch.object(eager_runner, "get_disagg", return_value=fake_disagg),
        patch.object(eager_runner, "check_cuda_graph_backend", return_value=False),
        patch.object(runner, "_widest_decode_rows", return_value=256 * num_tokens),
        patch.object(base_runner, "require_mlp_tp_gather", return_value=False),
        patch.object(
            base_runner, "_allocate_decode_buffers", return_value=sentinel
        ) as alloc,
    ):
        buffers, batch_size = runner._autotune_buffers()

    assert buffers is sentinel
    assert batch_size == 256
    kwargs = alloc.call_args.kwargs
    assert kwargs["max_bs"] == 256
    assert kwargs["max_num_token"] == 256 * num_tokens
    assert kwargs["allocate_logits_buffer"] is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"speculative": False, "is_draft_worker": True},
        {"speculative": False, "is_generation": False},
        {"speculative": True, "disagg_mode": "prefill"},
    ],
)
def test_non_decode_cg_workers_keep_eager_max_bs(kwargs):
    disagg_mode = kwargs.pop("disagg_mode", "null")
    runner = _eager_runner(max_bs=2048, **kwargs)
    sentinel = object()
    fake_exec = SimpleNamespace(graph=SimpleNamespace(cuda_graph_config=object()))
    fake_disagg = SimpleNamespace(disaggregation_mode=disagg_mode)
    with (
        patch.object(eager_runner, "get_exec", return_value=fake_exec),
        patch.object(eager_runner, "get_disagg", return_value=fake_disagg),
        patch.object(eager_runner, "check_cuda_graph_backend", return_value=False),
        patch.object(runner, "_widest_decode_rows", return_value=128) as widest,
        patch.object(base_runner, "require_mlp_tp_gather", return_value=False),
        patch.object(
            base_runner, "_allocate_decode_buffers", return_value=sentinel
        ) as alloc,
    ):
        buffers, batch_size = runner._autotune_buffers()

    assert buffers is sentinel
    assert batch_size == 2048
    widest.assert_not_called()
    assert alloc.call_args.kwargs["allocate_logits_buffer"] is False


def test_warmup_releases_autotune_buffers_before_extend_autotune():
    class _TrackedBuffer:
        pass

    runner = _eager_runner(speculative=False, max_bs=2048)
    runner.model_runner.device = "cuda"
    runner.model_runner.model = SimpleNamespace()
    runner.model_runner.model_config = SimpleNamespace()

    buf_ref = None
    observed = {}

    def _make_buffers():
        nonlocal buf_ref
        buf = _TrackedBuffer()
        buf_ref = weakref.ref(buf)
        return buf, 256

    def _fake_extend(_self, *, decode_num_tokens):
        gc.collect()
        observed["alive_during_extend"] = buf_ref() is not None
        observed["decode_num_tokens"] = decode_num_tokens

    with (
        patch.object(base_runner, "attach_flashinfer_managed_autotune_cache"),
        patch.object(runner, "_pre_initialize_flashinfer_allreduce_workspace"),
        patch.object(runner, "_pre_initialize_fi_a2a_workspace"),
        patch.object(runner, "_pre_initialize_dcp_push_combine"),
        patch.object(runner, "_pre_initialize_pcie_ipc_workspace"),
        patch.object(runner, "_prepare_capture_state"),
        patch.object(base_runner, "prepare_megakernel"),
        patch.object(runner, "_finalize_symm_workspaces"),
        patch.object(base_runner, "hybrid_gdn_config", return_value=None),
        patch.object(base_runner, "should_run_flashinfer_autotune", return_value=True),
        patch.object(runner, "_autotune_buffers", side_effect=_make_buffers),
        patch.object(
            runner, "_flashinfer_autotune", new=lambda *, buffers, batch_size: None
        ),
        patch.object(runner, "_decode_autotune_num_tokens", side_effect=lambda bs: bs),
        patch.object(
            base_runner, "maybe_flashinfer_autotune_extend", side_effect=_fake_extend
        ),
        patch.object(
            base_runner.envs.SGLANG_PP_PARALLEL_DEEPGEMM_WARMUP,
            "get",
            return_value=False,
        ),
    ):
        runner._warmup()

    assert observed["alive_during_extend"] is False
    assert observed["decode_num_tokens"] == 256


def test_logits_buffer_remains_opt_in_for_other_callers():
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
