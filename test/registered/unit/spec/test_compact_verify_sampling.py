"""Unit tests for compact top-k verify sampling guards and fallback behavior.

Covers the four safety gates required for enabling
``SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING`` by default:
1. 16-byte vocabulary row alignment for FlashInfer ``top_k`` (and ``torch.topk`` fallback).
2. Lossless acceptance thresholds (``threshold_single == 1.0`` and ``threshold_acc == 1.0``).
3. Deterministic inference opt-out (``enable_deterministic_inference``).
4. Lazy ``flashinfer.top_k`` import so non-FlashInfer platforms never fail on import.
"""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang._lazy_import import LazyImport
from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel, publish, reset_context
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import eagle_utils, uno_utils
from sglang.srt.speculative.dflash_utils import build_speculative_verify_target_probs
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


@pytest.fixture
def runtime_context():
    """Publish a configurable ServerArgs snapshot and restore on teardown."""

    def _publish(**kwargs):
        reset_context()
        publish(ServerArgs(model_path="dummy", **kwargs), role="test")

    _publish()
    yield _publish
    reset_context()


def _sampling_info(
    *,
    seeded: bool = False,
    need_min_p: bool = False,
    need_top_p: bool = True,
):
    return SimpleNamespace(
        facts=SamplingFacts(
            all_greedy=False,
            need_top_k=True,
            need_top_p=need_top_p,
            need_min_p=need_min_p,
            seeded=seeded,
        )
    )


def _mock_batch(top_ks, *, idle: bool = False):
    return SimpleNamespace(
        forward_mode=ForwardMode.IDLE if idle else ForwardMode.TARGET_VERIFY,
        reqs=[
            SimpleNamespace(sampling_params=SimpleNamespace(top_k=k)) for k in top_ks
        ],
    )


def test_compact_verify_env_defaults_on_and_supports_opt_out():
    assert envs.SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING.default is True
    batch = _mock_batch([20, 40])
    with patch.object(eagle_utils, "_is_cuda", True):
        with envs.SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING.override(True):
            assert eagle_utils.compact_verify_max_top_k(batch) == 40
        with envs.SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING.override(False):
            assert eagle_utils.compact_verify_max_top_k(batch) is None


def test_compact_verify_max_top_k_filtering():
    batch_valid = _mock_batch([4, 20])
    with (
        envs.SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING.override(True),
        patch.object(eagle_utils, "_is_cuda", False),
    ):
        assert eagle_utils.compact_verify_max_top_k(batch_valid) is None

    with (
        envs.SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING.override(True),
        patch.object(eagle_utils, "_is_cuda", True),
    ):
        assert eagle_utils.compact_verify_max_top_k(None) is None
        assert (
            eagle_utils.compact_verify_max_top_k(_mock_batch([20], idle=True)) is None
        )
        assert eagle_utils.compact_verify_max_top_k(_mock_batch([])) is None
        assert eagle_utils.compact_verify_max_top_k(_mock_batch([1, 20])) is None
        assert eagle_utils.compact_verify_max_top_k(_mock_batch([TOP_K_ALL])) is None
        assert eagle_utils.compact_verify_max_top_k(_mock_batch([129])) is None
        assert eagle_utils.compact_verify_max_top_k(_mock_batch([2, 128])) == 128


@pytest.mark.parametrize(
    "vocab_size,dtype,expected",
    [
        (248320, torch.float32, True),
        (248320, torch.bfloat16, True),
        (151936, torch.float32, True),
        (512, torch.bfloat16, True),
        (100003, torch.float32, False),
        (100003, torch.bfloat16, False),
        (257, torch.float32, False),
        (32004, torch.bfloat16, False),
        (16, torch.float32, False),  # aligned, but vocab_size < max_top_k (20)
    ],
)
def test_guard_16byte_vocab_alignment_and_width(
    runtime_context, vocab_size, dtype, expected
):
    logits = torch.empty((4, vocab_size), dtype=dtype)
    with (
        patch.object(eagle_utils, "_is_cuda", True),
        patch.object(uno_utils, "has_flashinfer_top_k", return_value=True),
    ):
        allowed = eagle_utils._can_use_sparse_uno_tree_target_sampling(
            20, _sampling_info(), next_token_logits=logits
        )
    assert allowed is expected


@pytest.mark.parametrize(
    "threshold_single,threshold_acc,expected",
    [
        (1.0, 1.0, True),
        (0.8, 1.0, False),
        (1.0, 0.8, False),
        (0.5, 0.5, False),
        (0.0, 0.0, False),
    ],
)
def test_guard_lossy_acceptance_thresholds(
    runtime_context, threshold_single, threshold_acc, expected
):
    runtime_context(
        speculative_accept_threshold_single=threshold_single,
        speculative_accept_threshold_acc=threshold_acc,
    )
    logits = torch.empty((4, 512), dtype=torch.float32)
    with (
        patch.object(eagle_utils, "_is_cuda", True),
        patch.object(uno_utils, "has_flashinfer_top_k", return_value=True),
    ):
        allowed = eagle_utils._can_use_sparse_uno_tree_target_sampling(
            20, _sampling_info(), next_token_logits=logits
        )
    assert allowed is expected


@pytest.mark.parametrize("deterministic", [False, True])
def test_guard_deterministic_inference(runtime_context, deterministic):
    runtime_context(enable_deterministic_inference=deterministic)
    logits = torch.empty((4, 512), dtype=torch.float32)
    with (
        patch.object(eagle_utils, "_is_cuda", True),
        patch.object(uno_utils, "has_flashinfer_top_k", return_value=True),
    ):
        allowed = eagle_utils._can_use_sparse_uno_tree_target_sampling(
            20, _sampling_info(), next_token_logits=logits
        )
    assert allowed is (not deterministic)


def test_guard_lazy_flashinfer_import_and_missing_fallback(runtime_context):
    # Importing uno_utils must succeed even when flashinfer is completely absent.
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.modules['flashinfer'] = None; "
                "from sglang.srt.speculative import uno_utils; "
                "assert not uno_utils.has_flashinfer_top_k(); "
                "print('OK')"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "OK"

    # Missing attribute on an older/broken FlashInfer package must degrade cleanly.
    logits = torch.empty((4, 512), dtype=torch.float32)
    broken_lazy = LazyImport("sglang.srt.environ", "_definitely_missing_top_k")
    with (
        patch.object(eagle_utils, "_is_cuda", True),
        patch.object(uno_utils, "_flashinfer_top_k", broken_lazy),
    ):
        assert uno_utils.has_flashinfer_top_k() is False
        assert (
            eagle_utils._can_use_sparse_uno_tree_target_sampling(
                20, _sampling_info(), next_token_logits=logits
            )
            is False
        )


def test_eagle_sample_falls_back_to_dense_when_guards_trip(runtime_context):
    """When any safety guard trips, eagle_sample routes to the dense verifier."""
    bs, width, vocab = 1, 3, 257  # unaligned vocab -> guard 1 trips
    logits = torch.randn((bs * width, vocab), dtype=torch.float32)
    info = SimpleNamespace(
        facts=SamplingFacts(all_greedy=False, need_top_k=True, need_top_p=False),
        temperatures=torch.ones((bs, 1)),
        top_ks=torch.tensor([20], dtype=torch.int32),
        top_ps=torch.ones((bs,)),
        min_ps=None,
        sampling_seeds=None,
        penalties=None,
        logit_bias=None,
    )
    verify_input = SimpleNamespace(
        draft_token_num=width,
        max_tree_depth=width,
        tree_topk=1,
        draft_token=torch.zeros(bs * width, dtype=torch.int64),
        retrieve_index=torch.arange(bs * width).view(bs, width),
        retrieve_next_token=torch.tensor([[1, 2, -1]]),
        retrieve_next_sibling=torch.full((bs, width), -1),
        draft_probs=None,
    )
    batch = SimpleNamespace(
        device="cpu",
        seq_lens=torch.tensor([4]),
        sampling_info=info,
        forward_mode=ForwardMode.TARGET_VERIFY,
    )
    logits_output = SimpleNamespace(
        next_token_logits=logits, next_token_logits_vocab_shard=None
    )

    class _DenseReached(Exception):
        pass

    def _dense_sentinel(**_):
        raise _DenseReached

    def _sparse_forbidden(**_):
        raise AssertionError("compact branch must not run when guard trips")

    with (
        patch.object(eagle_utils, "_is_cpu", False),
        patch.object(eagle_utils, "_is_cuda", True),
        patch.object(uno_utils, "has_flashinfer_top_k", return_value=True),
        patch.object(
            uno_utils, "sample_uno_tree_target_tokens", side_effect=_sparse_forbidden
        ),
        patch.object(
            eagle_utils,
            "tree_speculative_sampling_target_only",
            side_effect=_dense_sentinel,
        ),
        patch.object(
            eagle_utils,
            "top_k_renorm_prob",
            side_effect=lambda p, _: p,
        ),
        get_parallel().override(tp_group=SimpleNamespace(world_size=1)),
        pytest.raises(_DenseReached),
    ):
        eagle_utils.eagle_sample(
            verify_input,
            batch,
            logits_output,
            logits,
            info,
            watermark=False,
            uno_target_max_top_k=20,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("vocab_size", [100003, 257])
def test_cuda_unaligned_vocab_falls_back_to_torch_topk(
    runtime_context, dtype, vocab_size
):
    """Direct uno_utils calls with unaligned vocab rows safely use torch.topk."""
    bs, width, k = 2, 4, 20
    g = torch.Generator(device="cuda").manual_seed(vocab_size)
    logits = torch.randn((bs * width, vocab_size), device="cuda", generator=g).to(dtype)
    temperatures = torch.full((bs, 1), 0.7, device="cuda")
    top_ks = torch.tensor([10, 20], dtype=torch.int32, device="cuda")

    with patch.object(
        uno_utils,
        "_flashinfer_top_k",
        side_effect=AssertionError("FlashInfer top_k must not run on unaligned rows"),
    ):
        support_ids, support_probs = uno_utils._build_sparse_target_support_tensors(
            next_token_logits=logits,
            temperatures=temperatures,
            top_ks=top_ks,
            top_ps=None,
            batch_size=bs,
            forward_width=width,
            max_top_k=k,
        )

    assert support_ids.shape == (bs, width, k)
    assert support_probs.shape == (bs, width, k)
    torch.testing.assert_close(
        support_probs.sum(dim=-1),
        torch.ones((bs, width), device="cuda", dtype=torch.float32),
        rtol=1e-4,
        atol=1e-5,
    )
    # Row 0 has top_k=10, so slots [10:] must carry zero probability.
    assert torch.all(support_probs[0, :, 10:] == 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("need_top_p", [False, True])
def test_cuda_compact_support_matches_dense_verify_probs(runtime_context, need_top_p):
    """Compact support probabilities match dense verify probabilities on aligned vocab."""
    bs, width, vocab_size, k = 2, 4, 32000, 20
    g = torch.Generator(device="cuda").manual_seed(123)
    logits = torch.randn((bs * width, vocab_size), device="cuda", generator=g)
    info = SimpleNamespace(
        temperatures=torch.tensor([[0.6], [1.1]], device="cuda"),
        top_ks=torch.tensor([8, 20], dtype=torch.int32, device="cuda"),
        top_ps=torch.tensor([0.9, 0.95], device="cuda"),
        facts=SamplingFacts(all_greedy=False, need_top_k=True, need_top_p=need_top_p),
        sampling_seeds=None,
    )

    support_ids, support_probs = uno_utils._build_sparse_target_support_tensors(
        next_token_logits=logits,
        temperatures=info.temperatures,
        top_ks=info.top_ks,
        top_ps=info.top_ps if need_top_p else None,
        batch_size=bs,
        forward_width=width,
        max_top_k=k,
    )
    dense_probs = build_speculative_verify_target_probs(
        next_token_logits=logits,
        sampling_info=info,
        draft_token_num=width,
        bs=bs,
        max_top_k=k,
        uniform_top_k_value=None,
        use_sparse_topk=True,
    )

    compact_dense = torch.zeros_like(dense_probs)
    compact_dense.scatter_(2, support_ids, support_probs)
    torch.testing.assert_close(compact_dense, dense_probs, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
