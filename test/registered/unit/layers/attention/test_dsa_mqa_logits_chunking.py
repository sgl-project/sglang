"""Contract tests for the MQA-logits chunk decision shared by the DSA and DSV4
indexers, and for which aiter kernel scores a ROCm prefill.

On ROCm the `[num_q x num_k]` fp32 logits tensor goes to aiter's
`fp8_mqa_logits`, which only compiles below 2 GiB, so the budget that decides
chunking is a correctness bound there and not only an out-of-memory guard.

`Indexer` decides that with a budget; `IndexerKPool` splits the query rows
around its aiter call. Both are stubbed down to CPU-sized inputs.
"""

import contextlib
import logging
import sys
import types
from unittest import mock

import pytest

torch = pytest.importorskip("torch")

from sglang.kernels.ops.quantization import fp8_kernel  # noqa: E402
from sglang.srt.layers.attention import mqa_logits_utils  # noqa: E402
from sglang.srt.layers.attention.dsa import (  # noqa: E402
    dsa_indexer_hip,
    dsa_indexer_kpool,
)
from sglang.srt.layers.attention.mqa_logits_utils import (  # noqa: E402
    MQA_LOGITS_MAX_BYTES_ROCM,
    mqa_logits_row_bytes,
)
from sglang.srt.utils import print_info_once  # noqa: E402
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402
from sglang.test.test_utils import published_topology  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

CEILING = MQA_LOGITS_MAX_BYTES_ROCM
# More than any single logits tensor here needs, so it never decides a case.
HUGE_MEM_BUDGET = 64 * 2**30
FLYDSL_VARIANTS = ("variant_a", "variant_b", "variant_c")
# What a FlyDSL launch is asked for when aiter is left to pick the variant itself.
AITER_PICKS = None


def _inputs(num_heads=16, head_dim=32):
    """The smallest queries aiter's gfx942 FlyDSL kernel tiles;
    fp32 stands in for the fp8 dtypes of Q and K."""
    return dsa_indexer_hip.FlyDSLLogitsInputs(
        num_heads=num_heads,
        head_dim=head_dim,
        q_dtype=torch.float32,
        kv_dtype=torch.float32,
    )


INPUTS = _inputs()


def _kernel_stub(name, calls, failing=()):
    """An aiter `fp8_mqa_logits` stand-in returning each row's index plus its `starts`,
    so a misordered reassembly or an unsliced per-row argument shows up in the logits;
    it records (kernel, rows, clean_logits, variant); a variant in `failing` raises."""

    def _kernel(
        q_fp8, k_fp8, k_scale, weights, starts, ends, *, clean_logits, variant=None
    ):
        rows = q_fp8.shape[0]
        assert weights.shape[0] == rows
        assert starts.shape[0] == rows
        assert ends.shape[0] == rows
        calls.append((name, rows, clean_logits, variant))
        if variant in failing:
            raise RuntimeError(f"no kernel for variant {variant}")
        row_value = q_fp8[:, 0, 0].float() + starts
        return row_value.unsqueeze(1).expand(-1, k_fp8.shape[0]).contiguous()

    _kernel.__name__ = name
    return _kernel


@contextlib.contextmanager
def _rocm(arch, *, flydsl=True, variants=FLYDSL_VARIANTS, failing=()):
    """ROCm on `arch`, aiter's two `fp8_mqa_logits` kernels stubbed; yields their calls.
    FlyDSL is importable if `flydsl`, registers `variants`, raises for `failing`."""
    calls = []
    triton_module = types.ModuleType("aiter.ops.triton.fp8_mqa_logits")
    triton_module.fp8_mqa_logits = _kernel_stub("fp8_mqa_logits", calls)
    flydsl_module = types.ModuleType("aiter.ops.flydsl")
    variants_module = types.ModuleType("aiter.ops.flydsl.fp8_mqa_logits_kernels")
    variants_module.KERNEL_VARIANTS = variants
    if flydsl:
        flydsl_module.flydsl_fp8_mqa_logits = _kernel_stub(
            "flydsl_fp8_mqa_logits", calls, failing
        )
    stub_modules = {
        name: types.ModuleType(name)
        for name in ("aiter", "aiter.ops", "aiter.ops.triton")
    }
    stub_modules["aiter.ops.triton.fp8_mqa_logits"] = triton_module
    stub_modules["aiter.ops.flydsl"] = flydsl_module
    stub_modules["aiter.ops.flydsl.fp8_mqa_logits_kernels"] = variants_module
    # what the process caches: the kernel pick, the build, the once-only log
    cached = (
        dsa_indexer_hip._prefill_mqa_logits_fn,
        dsa_indexer_hip._build_flydsl_prefill_logits,
        print_info_once,
    )
    with (
        mock.patch.dict(sys.modules, stub_modules),
        mock.patch.object(dsa_indexer_kpool, "is_hip", lambda: True),
        mock.patch.object(dsa_indexer_hip, "_is_gfx942", arch == "gfx942"),
        mock.patch.object(dsa_indexer_hip, "_is_gfx95", arch == "gfx950"),
    ):
        for fn in cached:
            fn.cache_clear()
        try:
            yield calls
        finally:
            for fn in cached:
                fn.cache_clear()


def _warmup(inputs=INPUTS):
    """What an indexer does at load."""
    return dsa_indexer_hip.warmup_flydsl_prefill_logits(
        inputs=inputs, clean_logits=True, device=torch.device("cpu")
    )


def _kpool_mqa_logits(num_q, num_k, cap_bytes, *, flydsl_inputs=None, **changed):
    """Run `IndexerKPool._fp8_mqa_logits` under `_rocm` on tensors as `INPUTS`,
    except for what `changed` replaces, with `cap_bytes` as aiter's logits ceiling."""
    q_fp8 = torch.arange(num_q, dtype=INPUTS.q_dtype).view(num_q, 1, 1)
    tensors = dict(
        q_fp8=q_fp8.expand(-1, INPUTS.num_heads, INPUTS.head_dim),
        k_fp8=torch.zeros(num_k, INPUTS.head_dim, dtype=INPUTS.kv_dtype),
        k_scale=torch.ones(num_k),
        weights=torch.ones(num_q, INPUTS.num_heads),
        starts=torch.arange(num_q, dtype=torch.int32) * 10,
        ends=torch.full((num_q,), num_k, dtype=torch.int32),
    )
    tensors.update(changed)
    with mock.patch.object(dsa_indexer_kpool, "MQA_LOGITS_MAX_BYTES_ROCM", cap_bytes):
        return dsa_indexer_kpool.IndexerKPool._fp8_mqa_logits(
            **tensors, clean_logits=True, flydsl_inputs=flydsl_inputs
        )


def _row_index_plus_starts(num_q, num_k):
    rows = torch.arange(num_q, dtype=torch.float32)
    return (rows + rows * 10).unsqueeze(1).expand(-1, num_k)


def test_kpool_splits_the_query_rows_to_stay_under_the_aiter_cap():
    """Above 2 GiB of logits the aiter kernel abort()s the process instead of
    raising, so the k-pool wrapper must never hand it a larger tensor. aiter
    pads each row to 256 columns, so the cap counts padded rows."""
    num_q, num_k = 8, 4
    row_bytes = mqa_logits_row_bytes(num_k)
    with _rocm("gfx1250") as calls:
        logits = _kpool_mqa_logits(num_q, num_k, 3 * row_bytes + 1)

    assert calls == [("fp8_mqa_logits", rows, True, None) for rows in (3, 3, 2)]
    assert torch.equal(logits, _row_index_plus_starts(num_q, num_k))


def test_gfx942_kpool_scores_with_the_flydsl_kernel_built_at_load():
    """gfx942 builds every variant of aiter's FlyDSL kernel once per process at load,
    then scores the k-pool prefill rows with it, whole or split under the cap."""
    num_q, num_k = 8, 4
    with _rocm("gfx942") as calls:
        assert _warmup() and _warmup()  # the second layer of a model
        # an equal build, with the keywords in the order another call site writes them
        assert dsa_indexer_hip.warmup_flydsl_prefill_logits(
            device=torch.device("cpu"), clean_logits=True, inputs=_inputs()
        )
        assert [(kernel, clean, v) for kernel, _, clean, v in calls] == [
            ("flydsl_fp8_mqa_logits", True, v) for v in (*FLYDSL_VARIANTS, AITER_PICKS)
        ]
        calls.clear()
        logits = _kpool_mqa_logits(
            num_q, num_k, 3 * mqa_logits_row_bytes(num_k) + 1, flydsl_inputs=INPUTS
        )
        _kpool_mqa_logits(num_q, num_k, CEILING, flydsl_inputs=INPUTS)

    assert calls == [
        ("flydsl_fp8_mqa_logits", rows, True, None) for rows in (3, 3, 2, num_q)
    ]
    assert torch.equal(logits, _row_index_plus_starts(num_q, num_k))


@pytest.mark.parametrize(
    "changed",
    [
        dict(q_fp8=torch.zeros(8, 32, 32)),  # another head count
        dict(q_fp8=torch.zeros(8, 16, 64)),  # another head dim
        dict(q_fp8=torch.zeros(8, 16, 32, dtype=torch.float64)),
        dict(k_fp8=torch.zeros(4, 32, dtype=torch.float64)),
        dict(weights=torch.ones(8, 16, dtype=torch.float64)),
        dict(weights=torch.ones(8, 32)[:, ::2]),  # not contiguous
        dict(starts=torch.zeros(8, dtype=torch.int64)),
        dict(ends=torch.full((8,), 4, dtype=torch.int64)),
    ],
    ids=["heads", "head_dim", "q_dtype", "k_dtype", "weights_dtype", "weights_strided"]
    + ["starts_dtype", "ends_dtype"],
)
def test_gfx942_kpool_keeps_triton_for_inputs_other_than_built(changed, caplog):
    """FlyDSL only launches what was built at load and can be read by raw pointer:
    any other input stays on Triton, with one log line for the process."""
    with (
        _rocm("gfx942") as calls,
        caplog.at_level(logging.INFO, logger=print_info_once.__module__),
    ):
        assert _warmup()
        calls.clear()
        for _ in range(2):
            _kpool_mqa_logits(8, 4, CEILING, flydsl_inputs=INPUTS, **changed)

    assert calls == [("fp8_mqa_logits", 8, True, None)] * 2
    once = [r for r in caplog.records if r.name == print_info_once.__module__]
    assert [r.levelno for r in once] == [logging.INFO]


@pytest.mark.parametrize(
    "inputs", [_inputs(num_heads=8), _inputs(head_dim=48)], ids=["heads", "head_dim"]
)
def test_gfx942_does_not_build_flydsl_for_shapes_it_cannot_tile(inputs, caplog):
    """aiter's gfx942 kernel tiles 16 heads and 32 dims per MFMA:
    other shapes must stay on Triton without a launch."""
    with (
        _rocm("gfx942") as calls,
        caplog.at_level(logging.INFO, logger=dsa_indexer_hip.logger.name),
    ):
        assert not _warmup(inputs)

    assert calls == []
    assert [r.levelno for r in caplog.records] == [logging.INFO]


def test_gfx942_stays_on_triton_when_a_flydsl_variant_does_not_build(caplog):
    """A variant that does not build could be the one aiter picks for a later prefill:
    the build ends there with one warning that names it, and gfx942 stays on Triton."""
    with (
        _rocm("gfx942", failing=FLYDSL_VARIANTS[1:2]) as calls,
        caplog.at_level(logging.WARNING, logger=dsa_indexer_hip.logger.name),
    ):
        assert not _warmup()

    assert [v for _, _, _, v in calls] == list(FLYDSL_VARIANTS[:2])
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert FLYDSL_VARIANTS[1] in record.getMessage()


def test_other_rocm_archs_do_not_build_flydsl_for_the_kpool_call():
    """gfx950 picks FlyDSL for its dense prefill logits only:
    the load-time build and the k-pool call's kernel are gfx942's."""
    with _rocm("gfx950") as calls:
        assert (
            dsa_indexer_hip._prefill_mqa_logits_fn().__name__ == "flydsl_fp8_mqa_logits"
        )
        assert not _warmup()

    assert calls == []


@pytest.mark.parametrize(
    "aiter,launches",
    [
        (dict(flydsl=False), 0),
        # aiter could not tell the arch: it registers no variant and picks none
        (dict(variants=(), failing=(AITER_PICKS,)), 1),
        # FLYDSL_FP8_MQA_LOGITS_VARIANT names a variant aiter does not have
        (dict(failing=(AITER_PICKS,)), len(FLYDSL_VARIANTS) + 1),
    ],
    ids=["not_importable", "no_variant_registered", "forced_variant_unknown"],
)
def test_gfx942_without_a_working_flydsl_kernel_stays_on_triton(
    aiter, launches, caplog
):
    """A FlyDSL kernel that is missing, or that aiter cannot launch by its own choice,
    leaves gfx942 on Triton with one warning for the process, not one per layer."""
    with (
        _rocm("gfx942", **aiter) as calls,
        caplog.at_level(logging.WARNING, logger=dsa_indexer_hip.logger.name),
    ):
        assert not _warmup() and not _warmup()

    assert len(calls) == launches
    assert [r.levelno for r in caplog.records] == [logging.WARNING]


def _kpool_indexer():
    """A small IndexerKPool through its own constructor."""
    config = types.SimpleNamespace(
        index_kpool=4, index_kpool_always_select_tail=True, index_kpool_compress=True
    )
    with published_topology():
        return dsa_indexer_kpool.IndexerKPool(
            hidden_size=64,
            index_n_heads=INPUTS.num_heads,
            index_head_dim=INPUTS.head_dim,
            rope_head_dim=0,
            index_topk=16,
            q_lora_rank=32,
            max_position_embeddings=64,
            rope_theta=10000.0,
            layer_id=0,
            scale_fmt="ue8m0",
            skip_rope=True,
            config=config,
        )


def _ragged_prefill_logits(indexer):
    """What `indexer`'s ragged prefill scores for two rows over four keys,
    in the dtypes of a gfx942 k-pool call."""
    with mock.patch.object(
        indexer, "_topk_from_kpool_logits", lambda logits, **_: logits
    ):
        return indexer._kpool_topk_by_row_chunks(
            q_fp8=torch.zeros(2, 16, 32, dtype=torch.float8_e4m3fnuz),
            weights=torch.ones(2, 16),
            kv_fp8=(torch.zeros(4, 32, dtype=torch.float8_e4m3fn), torch.ones(4)),
            logits_starts=torch.tensor([0, 7], dtype=torch.int32),
            logits_ends=torch.full((2,), 4, dtype=torch.int32),
            pool_lens=torch.full((2,), 4),
            seq_lens=None,
            page_table=None,
            page_table_row_index=None,
            topk_offsets=None,
            topk_row_starts=None,
            row_chunks=(slice(0, 2),),
            out_rows=None,
        )


@pytest.mark.parametrize(
    "gfx942,built,kernel",
    [
        (True, True, "flydsl_fp8_mqa_logits"),
        (True, False, "fp8_mqa_logits"),
        (False, None, "fp8_mqa_logits"),
    ],
    ids=["built", "build_refused", "off_gfx942"],
)
def test_kpool_indexer_scores_with_flydsl_only_after_building_it(gfx942, built, kernel):
    """On gfx942 only, the k-pool indexer builds FlyDSL for what its scoring call gets;
    its ragged prefill scores with FlyDSL only when that build succeeded."""
    warmup = mock.Mock(return_value=built)
    with (
        mock.patch.object(dsa_indexer_kpool, "is_gfx942_supported", lambda: gfx942),
        mock.patch.object(fp8_kernel, "fp8_dtype", torch.float8_e4m3fnuz),
        mock.patch.object(dsa_indexer_hip, "warmup_flydsl_prefill_logits", warmup),
    ):
        indexer = _kpool_indexer()
    with _rocm("gfx942" if gfx942 else "gfx1250") as calls:
        logits = _ragged_prefill_logits(indexer)

    inputs = dsa_indexer_hip.FlyDSLLogitsInputs(
        num_heads=16,
        head_dim=32,
        q_dtype=torch.float8_e4m3fnuz,
        kv_dtype=torch.float8_e4m3fn,
    )
    builds = [mock.call(inputs=inputs, clean_logits=True)] if gfx942 else []
    assert warmup.call_args_list == builds
    assert indexer._flydsl_logits_inputs == (inputs if built else None)
    assert calls == [(kernel, 2, True, None)]
    assert logits.tolist() == [[0.0] * 4, [7.0] * 4]


def _budget(*, deterministic, free_bytes):
    """`mqa_logits_budget_bytes` on a stubbed 192 GiB device at
    mem_fraction_static 0.9, with `free_bytes` reported free; also whether
    free memory was queried."""
    total = 192 * 2**30
    props = types.SimpleNamespace(total_memory=total)
    device_module = types.SimpleNamespace(get_device_properties=lambda index: props)
    schedule = types.SimpleNamespace(mem_fraction_static=0.9)
    exec_config = types.SimpleNamespace(
        deterministic=types.SimpleNamespace(
            enable_deterministic_inference=deterministic
        )
    )
    mem_get_info = mock.Mock(return_value=(free_bytes, total))
    with (
        mock.patch.object(mqa_logits_utils, "get_device_module", lambda: device_module),
        mock.patch.object(mqa_logits_utils, "get_schedule", lambda: schedule),
        mock.patch.object(mqa_logits_utils, "get_exec", lambda: exec_config),
        mock.patch.object(mqa_logits_utils, "is_xpu", lambda: False),
        mock.patch.object(mqa_logits_utils, "is_hip", lambda: False),
        mock.patch.object(torch.cuda, "mem_get_info", mem_get_info),
    ):
        budget = mqa_logits_utils.mqa_logits_budget_bytes(
            device_index=0, allow_sync=True
        )
    return budget, mem_get_info.called


def test_free_memory_caps_the_budget():
    roomy, _ = _budget(deterministic=False, free_bytes=64 * 2**30)
    tight, queried = _budget(deterministic=False, free_bytes=2**20)
    assert queried
    assert tight < roomy


def test_deterministic_inference_budget_ignores_free_memory():
    """Free memory changes from run to run; a budget that followed it would
    change how the indexers split the logits into row chunks, and the logits
    kernel does not give a row the same result for every chunk size."""
    results = {
        _budget(deterministic=True, free_bytes=free)
        for free in (2**20, 2**30, 64 * 2**30)
    }
    assert len(results) == 1
    ((budget, queried),) = results
    assert not queried
    assert budget == _budget(deterministic=False, free_bytes=64 * 2**30)[0]


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
