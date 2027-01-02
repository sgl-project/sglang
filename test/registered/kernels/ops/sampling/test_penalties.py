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
    can_apply_penalties,
)
from sglang.kernels.selector import get_kernel
from sglang.srt.sampling import penalties
from sglang.srt.sampling.penalties import PenaltyStatePool
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.sampling_test_utils import build_penalty_rows

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")

VOCAB_SIZE = 5000
DTYPES = [torch.float32, torch.bfloat16, torch.float16]
_BIT_DTYPE = {
    torch.float32: torch.int32,
    torch.bfloat16: torch.int16,
    torch.float16: torch.int16,
}
# -0.0, +0.0, +inf, -inf, canonical/non-canonical/negative qNaN, +/- min subnormal.
_SPECIAL_BITS = {
    torch.float32: (
        torch.uint32,
        [
            0x80000000,
            0x00000000,
            0x7F800000,
            0xFF800000,
            0x7FC00000,
            0x7FC12345,
            0xFFC00001,
            0x00000001,
            0x80000001,
        ],
    ),
    torch.bfloat16: (
        torch.uint16,
        [0x8000, 0x0000, 0x7F80, 0xFF80, 0x7FC0, 0x7FFF, 0xFFC1, 0x0001, 0x8001],
    ),
    torch.float16: (
        torch.uint16,
        [0x8000, 0x0000, 0x7C00, 0xFC00, 0x7E00, 0x7FFF, 0xFE01, 0x0001, 0x8001],
    ),
}


@pytest.fixture(scope="module", autouse=True)
def _build_all():
    parallel_compile(
        functools.partial(_jit_penalties_module, dtype) for dtype in DTYPES
    )


def _assert_bitwise(actual: torch.Tensor, expected: torch.Tensor) -> None:
    actual, expected = actual.cpu(), expected.cpu()
    assert actual.dtype == expected.dtype
    bit_dtype = _BIT_DTYPE[actual.dtype]
    assert torch.equal(actual.view(bit_dtype), expected.view(bit_dtype))


def _req(output_ids, **sampling_params):
    return SimpleNamespace(
        penalty_index=None,
        output_ids=list(output_ids),
        sampling_params=SamplingParams(**sampling_params),
        eos_token_ids=None,
        tokenizer=SimpleNamespace(eos_token_id=None, additional_stop_token_ids=None),
    )


def _mixed_requests(vocab_size: int):
    hi, mid = vocab_size - 1, vocab_size // 2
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


def _setup_step(reqs, vocab_size: int = VOCAB_SIZE):
    pool = PenaltyStatePool(vocab_size, "cuda")
    pool.alloc(reqs)
    pool.reset_history(reqs)
    return pool, build_penalty_rows(reqs, pool)


def _apply_torch(step, logits: torch.Tensor, monkeypatch) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(penalties, "_has_penalty_kernel", False)
        step.for_another_launch().apply(logits)


def _run_both(reqs, logits, vocab_size, monkeypatch):
    _, step = _setup_step(reqs, vocab_size)
    expected, actual = logits.clone(), logits.clone()
    _apply_torch(step, expected, monkeypatch)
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
    reqs = [_req([7, 7, 13, 2500], **kwargs), _req([], temperature=1.0)]
    logits = (
        (torch.randn(2, VOCAB_SIZE, generator=torch.Generator().manual_seed(17)) * 4)
        .to(dtype)
        .cuda()
    )
    uint_dtype, patterns = _SPECIAL_BITS[dtype]
    special = torch.tensor(patterns, dtype=uint_dtype, device="cuda").view(dtype)
    for offset in (0, 7, 2500, VOCAB_SIZE - len(special)):
        logits[0, offset : offset + len(special)] = special
        logits[1, offset : offset + len(special)] = special

    actual, expected = _run_both(reqs, logits, VOCAB_SIZE, monkeypatch)
    # Penalized row matches torch bitwise; unpenalized row preserves input bits
    # (including -0.0 and non-canonical NaN payloads that torch's +0.0 alters).
    _assert_bitwise(actual[0], expected[0])
    _assert_bitwise(actual[1], logits[1])


@pytest.mark.parametrize("dtype", DTYPES)
def test_apply_dispatches_to_jit_without_torch_fallback(dtype, monkeypatch) -> None:
    # B=112, V=5000 so Torch's two fp32 penalty tables alone exceed 4 MiB.
    reqs = [r for _ in range(16) for r in _mixed_requests(VOCAB_SIZE)]
    logits = (
        (
            torch.randn(
                len(reqs), VOCAB_SIZE, generator=torch.Generator().manual_seed(31)
            )
            * 4
        )
        .to(dtype)
        .cuda()
    )
    _, step = _setup_step(reqs)
    expected = logits.clone()
    _apply_torch(step, expected, monkeypatch)

    def _fail_if_fallback(*args, **kwargs):
        pytest.fail("Unexpected Torch fallback in PenaltyRows.apply")

    monkeypatch.setattr(
        penalties.PenaltyRows, "_build_logit_penalties", _fail_if_fallback
    )
    actual = logits.clone()
    torch.cuda.synchronize()
    base_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    step.for_another_launch().apply(actual)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - base_mem == 0

    for idx in range(len(reqs)):
        _assert_bitwise(
            actual[idx], logits[idx] if idx % 7 in (1, 6) else expected[idx]
        )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("lead,tail", [(0, 64), (0, 3), (1, 3)])
@pytest.mark.parametrize("bs_one", [False, True])
def test_strided_logits_and_padding_untouched(
    dtype, lead, tail, bs_one, monkeypatch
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
    raw = (
        (
            torch.randn(
                len(reqs), VOCAB_SIZE, generator=torch.Generator().manual_seed(9)
            )
            * 4
        )
        .to(dtype)
        .cuda()
    )
    padded = torch.full(
        (len(reqs), lead + VOCAB_SIZE + tail), 3.5, dtype=dtype, device="cuda"
    )
    logits = padded[:, lead : lead + VOCAB_SIZE]
    if lead > 0:
        assert logits.data_ptr() % 16 != 0
    logits.copy_(raw)

    _, step = _setup_step(reqs)
    expected = raw.clone()
    _apply_torch(step, expected, monkeypatch)
    step.for_another_launch().apply(logits)
    _assert_bitwise(logits, expected)
    if lead > 0:
        assert torch.equal(
            padded[:, :lead],
            torch.full((len(reqs), lead), 3.5, dtype=dtype, device="cuda"),
        )
    assert torch.equal(
        padded[:, lead + VOCAB_SIZE :],
        torch.full((len(reqs), tail), 3.5, dtype=dtype, device="cuda"),
    )


def test_many_stop_tokens_exceeding_block_threads(monkeypatch) -> None:
    stop_ids = list(range(0, VOCAB_SIZE, 19))  # 264 > kPenaltiesThreads (128)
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
    logits = (
        torch.randn(2, VOCAB_SIZE, generator=torch.Generator().manual_seed(23)) * 4
    ).cuda()
    actual, expected = _run_both(reqs, logits, VOCAB_SIZE, monkeypatch)
    _assert_bitwise(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_large_batch_multistep_decode_chain(dtype, monkeypatch) -> None:
    rng = random.Random(42)
    base = _mixed_requests(VOCAB_SIZE) * 20
    histories = [
        [rng.randrange(VOCAB_SIZE) for _ in range(i % 12)] for i in range(len(base))
    ]

    def _clone_batch():
        return [
            SimpleNamespace(**{**vars(r), "penalty_index": None, "output_ids": list(h)})
            for r, h in zip(base, histories)
        ]

    reqs_k, reqs_t = _clone_batch(), _clone_batch()
    pool_k, _ = _setup_step(reqs_k)
    pool_t, _ = _setup_step(reqs_t)

    gen = torch.Generator().manual_seed(101)
    for _ in range(4):
        raw = (torch.randn(len(base), VOCAB_SIZE, generator=gen) * 4).to(dtype).cuda()
        actual, expected = raw.clone(), raw.clone()
        step_k = build_penalty_rows(reqs_k, pool_k)
        step_t = build_penalty_rows(reqs_t, pool_t)
        step_k.apply(actual)
        _apply_torch(step_t, expected, monkeypatch)
        _assert_bitwise(actual, expected)

        tokens = torch.tensor(
            [rng.randrange(VOCAB_SIZE) for _ in base], dtype=torch.int64, device="cuda"
        )
        step_k.commit(tokens)
        step_t.commit(tokens)


def test_freed_pool_and_cached_tables_semantics() -> None:
    reqs = [
        _req([4, 4], frequency_penalty=1.0, repetition_penalty=1.5),
        _req([5], presence_penalty=0.5),
    ]
    pool, cached_step = _setup_step(reqs)
    cached_step.logit_penalties()
    fresh_step = build_penalty_rows(reqs, pool)
    for r in reqs:
        pool.free(r)

    raw = torch.randn(2, VOCAB_SIZE, device="cuda")
    logits_fresh, logits_cached = raw.clone(), raw.clone()
    fresh_step.apply(logits_fresh)
    cached_step.apply(logits_cached)
    _assert_bitwise(logits_fresh, raw)
    assert not torch.equal(logits_cached, raw)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_graph_capture_and_replay(dtype, monkeypatch) -> None:
    reqs = _mixed_requests(VOCAB_SIZE)
    _, step = _setup_step(reqs)
    logits = torch.randn(len(reqs), VOCAB_SIZE, dtype=dtype, device="cuda")

    # Warmup flushes pool.live_tables() and compiles the kernel before capture.
    step.apply(logits.clone())
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step.apply(logits)

    for seed in (1, 2):
        raw = (
            (
                torch.randn(
                    len(reqs),
                    VOCAB_SIZE,
                    generator=torch.Generator().manual_seed(seed),
                )
                * 3
            )
            .to(dtype)
            .cuda()
        )
        expected = raw.clone()
        _apply_torch(step, expected, monkeypatch)
        logits.copy_(raw)
        graph.replay()
        torch.cuda.synchronize()
        _assert_bitwise(logits, expected)


def test_empty_noop_selector_and_fallback_paths(monkeypatch) -> None:
    logits = torch.randn(2, 64, device="cuda")
    counts = torch.zeros(2, 64, dtype=torch.int32, device="cuda")
    lens = torch.zeros(2, dtype=torch.int32, device="cuda")
    empty = torch.empty(0, dtype=torch.int64, device="cuda")
    idx = torch.tensor([0], dtype=torch.int64, device="cuda")
    none5 = (None, None, None, None, None)

    orig = logits.clone()
    apply_penalties(logits, empty, empty, counts, lens, *none5)
    _assert_bitwise(logits, orig)

    # vocab_size == 0 and k == 0 stop_token_ids no-ops.
    apply_penalties(
        torch.empty((2, 0), dtype=torch.float32, device="cuda"),
        idx,
        idx,
        torch.empty((2, 0), dtype=torch.int32, device="cuda"),
        lens,
        *none5,
    )
    empty_stops = torch.empty((2, 0), dtype=torch.int64, device="cuda")
    apply_penalties(logits, idx, idx, counts, lens, None, None, None, lens, empty_stops)
    _assert_bitwise(logits, orig)

    with pytest.raises(RuntimeError, match="empty logits or history table"):
        apply_penalties(
            torch.empty((0, 64), dtype=torch.float32, device="cuda"),
            idx,
            idx,
            counts,
            lens,
            *none5,
        )
    with pytest.raises(RuntimeError, match="min_new_tokens"):
        apply_penalties(logits, idx, idx, counts, lens, None, None, None, lens, None)
    with pytest.raises(RuntimeError, match="dtype"):
        apply_penalties(logits.to(torch.int32), idx, idx, counts, lens, *none5)

    # Reject broadcast / overlapping views; single-row views remain eligible.
    row = torch.randn(1, 64, device="cuda")
    assert can_apply_penalties(row)
    assert not can_apply_penalties(row.expand(2, 64))
    assert not can_apply_penalties(
        torch.as_strided(torch.randn(128, device="cuda"), (2, 64), (1, 1))
    )

    # Registry resolution via sglang.kernels.selector.get_kernel.
    kernel = get_kernel("sampling.apply_penalties")
    assert kernel is apply_penalties
    counts_sel = counts.clone()
    counts_sel[0, 3] = 2
    freq = torch.tensor([0.5, 0.0], dtype=torch.float32, device="cuda")
    out_sel, out_ref = logits.clone(), logits.clone()
    kernel(out_sel, idx, idx, counts_sel, lens, freq, None, None, None, None)
    apply_penalties(out_ref, idx, idx, counts_sel, lens, freq, None, None, None, None)
    _assert_bitwise(out_sel, out_ref)

    # Non-unit inner stride and fp64 logits must fall back cleanly to torch.
    reqs = [
        _req([4, 4], frequency_penalty=0.5, repetition_penalty=1.3),
        _req([5], presence_penalty=0.25),
    ]
    _, step = _setup_step(reqs)
    base = torch.randn(VOCAB_SIZE, len(reqs), dtype=torch.float32, device="cuda")
    actual_t, expected_t = base.t(), base.clone().t()
    step.for_another_launch().apply(actual_t)
    _apply_torch(step, expected_t, monkeypatch)
    _assert_bitwise(actual_t.contiguous(), expected_t.contiguous())

    raw64 = torch.randn(len(reqs), VOCAB_SIZE, dtype=torch.float64, device="cuda")
    actual64, expected64 = raw64.clone(), raw64.clone()
    step.for_another_launch().apply(actual64)
    _apply_torch(step, expected64, monkeypatch)
    assert torch.equal(actual64, expected64)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
