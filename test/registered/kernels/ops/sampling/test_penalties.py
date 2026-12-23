import functools
import random
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.jit.utils.compile.parallel import parallel_compile
from sglang.kernels.ops.sampling.penalties import (
    _jit_penalties_module,
    apply_penalties,
)
from sglang.srt.sampling import penalties
from sglang.srt.sampling.penalties import PenaltyStatePool
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.sampling_test_utils import build_penalty_rows

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")

VOCAB_SIZE = 5000
DTYPES = [torch.float32, torch.bfloat16, torch.float16]


@pytest.fixture(scope="module", autouse=True)
def _build_all():
    parallel_compile(
        functools.partial(_jit_penalties_module, dtype) for dtype in DTYPES
    )


def _assert_bitwise(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # Bit patterns, so -0.0 and +0.0 count as different.
    bits = {
        torch.float32: torch.int32,
        torch.bfloat16: torch.int16,
        torch.float16: torch.int16,
    }
    actual, expected = actual.cpu(), expected.cpu()
    assert actual.dtype == expected.dtype
    assert torch.equal(
        actual.view(bits[actual.dtype]), expected.view(bits[expected.dtype])
    )


def _req(output_ids, **sampling_params):
    return SimpleNamespace(
        penalty_index=None,
        output_ids=list(output_ids),
        sampling_params=SamplingParams(**sampling_params),
        eos_token_ids=None,
        tokenizer=SimpleNamespace(eos_token_id=None, additional_stop_token_ids=None),
    )


def _mixed_requests(vocab_size: int):
    """Every penalty kind, a request with none, out-of-vocab stop ids, and mixed params."""
    hi = vocab_size - 1
    mid = vocab_size // 2
    return [
        _req([7 % vocab_size, 7 % vocab_size, mid], frequency_penalty=0.7),
        _req([], temperature=0.5),
        _req(
            [hi, 11 % vocab_size] + list(range(100 % vocab_size, vocab_size, 50)),
            presence_penalty=0.4,
            repetition_penalty=1.3,
        ),
        _req(
            [3 % vocab_size, 3 % vocab_size],
            min_new_tokens=4,
            stop_token_ids=[11 % vocab_size, mid, vocab_size + 5],
            repetition_penalty=0.8,
        ),
        _req(
            [mid, 5 % vocab_size, 5 % vocab_size, 5 % vocab_size],
            frequency_penalty=0.3,
            presence_penalty=0.2,
            repetition_penalty=1.1,
            min_new_tokens=6,
            stop_token_ids=[5 % vocab_size, mid, hi],
        ),
        _req([1 % vocab_size], min_new_tokens=3, stop_token_ids=[0, hi]),
        _req([], temperature=0.8),
    ]


def _run_both(reqs, logits, vocab_size, monkeypatch):
    pool = PenaltyStatePool(vocab_size, "cuda")
    pool.alloc(reqs)
    pool.reset_history(reqs)
    step = build_penalty_rows(reqs, pool)

    expected = logits.clone()
    with monkeypatch.context() as patch:
        patch.setattr(penalties, "_has_penalty_kernel", False)
        step.for_another_launch().apply(expected)

    actual = logits.clone()
    step.for_another_launch().apply(actual)
    return actual, expected


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("vocab_size", [1, 5000, 5003])
def test_mixed_batch_matches_torch_bitwise(dtype, vocab_size, monkeypatch) -> None:
    reqs = _mixed_requests(vocab_size)
    gen = torch.Generator().manual_seed(vocab_size)
    logits = (torch.randn(len(reqs), vocab_size, generator=gen) * 4).to(dtype).cuda()
    actual, expected = _run_both(reqs, logits, vocab_size, monkeypatch)
    _assert_bitwise(actual, expected)
    # Unpenalized rows must remain bitwise untouched.
    for idx in (1, 6):
        _assert_bitwise(actual[idx], logits[idx])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "case_name,kwargs",
    [
        ("frequency_only", {"frequency_penalty": 0.6}),
        ("presence_only", {"presence_penalty": 0.35}),
        ("repetition_only", {"repetition_penalty": 1.25}),
        ("repetition_lt_1", {"repetition_penalty": 0.75}),
        ("min_new_tokens_only", {"min_new_tokens": 5, "stop_token_ids": [0, 7, 4999]}),
        (
            "min_new_tokens_reached",
            {"min_new_tokens": 2, "stop_token_ids": [0, 7, 4999]},
        ),
        ("min_new_tokens_empty_stops", {"min_new_tokens": 5}),
        (
            "all_four",
            {
                "frequency_penalty": -0.25,
                "presence_penalty": 0.5,
                "repetition_penalty": 1.4,
                "min_new_tokens": 5,
                "stop_token_ids": [0, 7, 2500, 4999],
            },
        ),
    ],
)
def test_individual_and_combined_penalties_special_values(
    dtype, case_name, kwargs, monkeypatch
) -> None:
    """Cover every penalty combination plus -0.0, +0.0, +-inf, NaN payloads, subnormals."""
    reqs = [_req([7, 7, 13, 2500], **kwargs), _req([], temperature=1.0)]
    gen = torch.Generator().manual_seed(17)
    logits = (torch.randn(2, VOCAB_SIZE, generator=gen) * 4).to(dtype).cuda()

    # Inject edge bit patterns into both seen and unseen columns.
    if dtype == torch.float32:
        special = torch.tensor(
            [
                0x80000000,  # -0.0
                0x00000000,  # +0.0
                0x7F800000,  # +inf
                0xFF800000,  # -inf
                0x7FC00000,  # canonical qNaN
                0x7FC12345,  # non-canonical qNaN
                0xFFC00001,  # negative non-canonical qNaN
                0x00000001,  # smallest positive subnormal
                0x80000001,  # smallest negative subnormal
            ],
            dtype=torch.uint32,
            device="cuda",
        ).view(torch.float32)
    elif dtype == torch.bfloat16:
        special = torch.tensor(
            [0x8000, 0x0000, 0x7F80, 0xFF80, 0x7FC0, 0x7FFF, 0xFFC1, 0x0001, 0x8001],
            dtype=torch.uint16,
            device="cuda",
        ).view(torch.bfloat16)
    else:
        special = torch.tensor(
            [0x8000, 0x0000, 0x7C00, 0xFC00, 0x7E00, 0x7FFF, 0xFE01, 0x0001, 0x8001],
            dtype=torch.uint16,
            device="cuda",
        ).view(torch.float16)

    for offset in (0, 7, 2500, VOCAB_SIZE - len(special)):
        logits[0, offset : offset + len(special)] = special

    actual, expected = _run_both(reqs, logits, VOCAB_SIZE, monkeypatch)
    _assert_bitwise(actual, expected)
    _assert_bitwise(actual[1], logits[1])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("padding", [64, 3])
@pytest.mark.parametrize("bs_one", [False, True])
def test_strided_logits_and_padding_untouched(
    dtype, padding, bs_one, monkeypatch
) -> None:
    reqs = (
        [
            _req(
                [7, 7, 2100],
                frequency_penalty=0.5,
                presence_penalty=0.2,
                repetition_penalty=1.3,
                min_new_tokens=5,
                stop_token_ids=[11, 4999],
            )
        ]
        if bs_one
        else _mixed_requests(VOCAB_SIZE)
    )
    gen = torch.Generator().manual_seed(9)
    raw = (torch.randn(len(reqs), VOCAB_SIZE, generator=gen) * 4).to(dtype).cuda()

    padded = torch.full(
        (len(reqs), VOCAB_SIZE + padding), 3.5, dtype=dtype, device="cuda"
    )
    logits = padded[:, :VOCAB_SIZE]
    logits.copy_(raw)

    pool = PenaltyStatePool(VOCAB_SIZE, "cuda")
    pool.alloc(reqs)
    pool.reset_history(reqs)
    step = build_penalty_rows(reqs, pool)

    expected = raw.clone()
    with monkeypatch.context() as patch:
        patch.setattr(penalties, "_has_penalty_kernel", False)
        step.for_another_launch().apply(expected)

    step.for_another_launch().apply(logits)
    _assert_bitwise(logits, expected)
    assert torch.equal(
        padded[:, VOCAB_SIZE:],
        torch.full((len(reqs), padding), 3.5, dtype=dtype, device="cuda"),
    )


def test_many_stop_tokens_exceeding_block_threads(monkeypatch) -> None:
    """More than kPenaltiesThreads (128) stop tokens across multiple vocab chunks."""
    stop_ids = list(range(0, VOCAB_SIZE, 19))  # 264 stop tokens
    reqs = [
        _req(
            [19, 38],
            frequency_penalty=0.2,
            repetition_penalty=1.15,
            min_new_tokens=4,
            stop_token_ids=stop_ids,
        ),
        _req([19, 38, 57, 76], min_new_tokens=4, stop_token_ids=stop_ids),
    ]
    gen = torch.Generator().manual_seed(23)
    logits = (torch.randn(2, VOCAB_SIZE, generator=gen) * 4).cuda()
    actual, expected = _run_both(reqs, logits, VOCAB_SIZE, monkeypatch)
    _assert_bitwise(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_large_batch_multistep_decode_chain(dtype, monkeypatch) -> None:
    rng = random.Random(42)
    base = _mixed_requests(VOCAB_SIZE)
    reqs = [
        SimpleNamespace(
            **{
                **vars(req),
                "penalty_index": None,
                "output_ids": [rng.randrange(VOCAB_SIZE) for _ in range(i % 12)],
            }
        )
        for i, req in enumerate(base * 20)
    ]
    pool_kernel = PenaltyStatePool(VOCAB_SIZE, "cuda")
    pool_torch = PenaltyStatePool(VOCAB_SIZE, "cuda")
    reqs_k = [
        SimpleNamespace(**{**vars(r), "output_ids": list(r.output_ids)}) for r in reqs
    ]
    reqs_t = [
        SimpleNamespace(**{**vars(r), "output_ids": list(r.output_ids)}) for r in reqs
    ]
    pool_kernel.alloc(reqs_k)
    pool_kernel.reset_history(reqs_k)
    pool_torch.alloc(reqs_t)
    pool_torch.reset_history(reqs_t)

    gen = torch.Generator().manual_seed(101)
    for _ in range(4):
        raw = (torch.randn(len(reqs), VOCAB_SIZE, generator=gen) * 4).to(dtype).cuda()
        actual = raw.clone()
        expected = raw.clone()

        step_k = build_penalty_rows(reqs_k, pool_kernel)
        step_t = build_penalty_rows(reqs_t, pool_torch)
        step_k.apply(actual)
        with monkeypatch.context() as patch:
            patch.setattr(penalties, "_has_penalty_kernel", False)
            step_t.apply(expected)
        _assert_bitwise(actual, expected)

        tokens = torch.tensor(
            [rng.randrange(VOCAB_SIZE) for _ in reqs], dtype=torch.int64, device="cuda"
        )
        step_k.commit(tokens)
        step_t.commit(tokens)


def test_freed_pool_and_cached_tables_semantics() -> None:
    reqs = [
        _req([4, 4], frequency_penalty=1.0, repetition_penalty=1.5),
        _req([5], presence_penalty=0.5),
    ]
    pool = PenaltyStatePool(VOCAB_SIZE, "cuda")
    pool.alloc(reqs)
    pool.reset_history(reqs)

    cached_step = build_penalty_rows(reqs, pool)
    cached_step.logit_penalties()
    fresh_step = build_penalty_rows(reqs, pool)

    for r in reqs:
        pool.free(r)

    raw = torch.randn(2, VOCAB_SIZE, device="cuda")
    logits_fresh = raw.clone()
    fresh_step.apply(logits_fresh)
    _assert_bitwise(logits_fresh, raw)

    # A step whose tables were materialized before free still applies them.
    logits_cached = raw.clone()
    cached_step.apply(logits_cached)
    assert not torch.equal(logits_cached, raw)


def test_cuda_graph_capture_and_replay(monkeypatch) -> None:
    reqs = _mixed_requests(VOCAB_SIZE)
    pool = PenaltyStatePool(VOCAB_SIZE, "cuda")
    pool.alloc(reqs)
    pool.reset_history(reqs)
    tables = pool.live_tables()
    step = build_penalty_rows(reqs, pool)
    params = step._params(tables)

    logits = torch.randn(len(reqs), VOCAB_SIZE, dtype=torch.float32, device="cuda")
    # Warm up JIT compilation before graph capture.
    apply_penalties(
        logits.clone(),
        step.rows,
        step.penalty_indices,
        tables.counts,
        tables.lens,
        *params,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        apply_penalties(
            logits,
            step.rows,
            step.penalty_indices,
            tables.counts,
            tables.lens,
            *params,
        )

    for seed in (1, 2):
        gen = torch.Generator().manual_seed(seed)
        raw = (torch.randn(len(reqs), VOCAB_SIZE, generator=gen) * 3).cuda()
        expected = raw.clone()
        with monkeypatch.context() as patch:
            patch.setattr(penalties, "_has_penalty_kernel", False)
            step.for_another_launch().apply(expected)

        logits.copy_(raw)
        graph.replay()
        torch.cuda.synchronize()
        _assert_bitwise(logits, expected)


def test_direct_validation_and_empty_noop() -> None:
    logits = torch.randn(2, 64, device="cuda")
    counts = torch.zeros(2, 64, dtype=torch.int32, device="cuda")
    lens = torch.zeros(2, dtype=torch.int32, device="cuda")
    empty_idx = torch.empty(0, dtype=torch.int64, device="cuda")
    orig = logits.clone()
    apply_penalties(
        logits, empty_idx, empty_idx, counts, lens, None, None, None, None, None
    )
    _assert_bitwise(logits, orig)

    idx = torch.tensor([0], dtype=torch.int64, device="cuda")
    with pytest.raises(RuntimeError, match="dtype"):
        apply_penalties(
            torch.zeros(2, 64, dtype=torch.int32, device="cuda"),
            idx,
            idx,
            counts,
            lens,
            None,
            None,
            None,
            None,
            None,
        )
    with pytest.raises(RuntimeError):
        apply_penalties(
            torch.randn(2, 64),
            torch.tensor([0], dtype=torch.int64),
            torch.tensor([0], dtype=torch.int64),
            torch.zeros(2, 64, dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
            None,
            None,
            None,
            None,
            None,
        )
    with pytest.raises(RuntimeError, match="min_new_tokens"):
        apply_penalties(
            logits,
            idx,
            idx,
            counts,
            lens,
            None,
            None,
            None,
            torch.ones(2, dtype=torch.int32, device="cuda"),
            None,
        )


def test_apply_fallback_on_non_unit_stride_and_fp64(monkeypatch) -> None:
    reqs = [
        _req([4, 4], frequency_penalty=0.5, repetition_penalty=1.3),
        _req([5], presence_penalty=0.25),
    ]
    pool = PenaltyStatePool(VOCAB_SIZE, "cuda")
    pool.alloc(reqs)
    pool.reset_history(reqs)
    step = build_penalty_rows(reqs, pool)

    # Non-unit inner stride (transposed view) must fall back cleanly to torch.
    base = torch.randn(VOCAB_SIZE, len(reqs), dtype=torch.float32, device="cuda")
    actual = base.t()
    expected = base.clone().t()
    step.for_another_launch().apply(actual)
    with monkeypatch.context() as patch:
        patch.setattr(penalties, "_has_penalty_kernel", False)
        step.for_another_launch().apply(expected)
    _assert_bitwise(actual.contiguous(), expected.contiguous())

    # Unsupported dtype (float64) falls back cleanly without failing JIT dispatch.
    raw64 = torch.randn(len(reqs), VOCAB_SIZE, dtype=torch.float64, device="cuda")
    actual64 = raw64.clone()
    expected64 = raw64.clone()
    step.for_another_launch().apply(actual64)
    with monkeypatch.context() as patch:
        patch.setattr(penalties, "_has_penalty_kernel", False)
        step.for_another_launch().apply(expected64)
    assert torch.equal(actual64, expected64)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
