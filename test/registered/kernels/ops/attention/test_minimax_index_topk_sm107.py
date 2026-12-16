"""The SM107 FlashInfer index top-k must select the blocks the Triton indexer selects."""

import contextlib
import importlib.machinery
import sys
import types

import pytest
import torch

from sglang.kernels.ops.attention.minimax_sparse.common.utils import get_cu_seqblocks
from sglang.kernels.ops.attention.minimax_sparse.prefill import (
    flash_with_topk_idx as indexer,
)
from sglang.kernels.ops.attention.minimax_sparse.prefill import (
    index_topk_sm107 as fi_indexer,
)
from sglang.test.ci.ci_register import register_cpu_ci

# No CI runner has an SM107 GPU, so the GPU cases only run on such a machine.
register_cpu_ci(est_time=30, suite="base-a-test-cpu")

BLOCK = 128
TOPK = 16
MAX_KV_LEN = 131072

requires_sm107 = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and fi_indexer.index_topk_available(torch.device("cuda", 0))
    ),
    reason="needs an SM107 GPU and a FlashInfer with msa_blockscore_topk_indexer",
)


def _paged_batch(q_lens, prefix_lens, device, fragmented=True):
    """A batch over a paged index-K pool whose pages are not contiguous per request."""
    torch.manual_seed(0)
    seq_lens = [q + p for q, p in zip(q_lens, prefix_lens)]
    num_blocks = [(s + BLOCK - 1) // BLOCK for s in seq_lens]
    num_pages = sum(num_blocks) + 9
    pages = torch.randperm(num_pages - 1) + 1 if fragmented else torch.arange(num_pages)
    req_to_token = torch.zeros(len(q_lens), MAX_KV_LEN, dtype=torch.int32)
    start = 0
    for r, n in enumerate(num_blocks):
        slots = pages[start : start + n, None] * BLOCK + torch.arange(BLOCK)[None, :]
        req_to_token[r, : n * BLOCK] = slots.reshape(-1).to(torch.int32)
        start += n
    cu = [0]
    for q in q_lens:
        cu.append(cu[-1] + q)
    return dict(
        q_lens=q_lens,
        seq_lens_cpu=seq_lens,
        req_to_token=req_to_token.to(device),
        slot_ids=torch.arange(len(q_lens), dtype=torch.int32, device=device),
        cu_seqlens=torch.tensor(cu, dtype=torch.int32, device=device),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        prefix_lens=torch.tensor(prefix_lens, dtype=torch.int32, device=device),
        num_slots=num_pages * BLOCK,
    )


def _index_q(num_tokens):
    """Index Q as the model passes it: a strided column slice of the fused QKV output."""
    fused = torch.randn(num_tokens, 1536, device="cuda", dtype=torch.bfloat16)
    return fused[:, 1024:1152].reshape(num_tokens, 1, 128)


def _plan(b):
    return fi_indexer.build_index_topk_plan(
        req_to_token=b["req_to_token"],
        slot_ids=b["slot_ids"],
        cu_seqlens=b["cu_seqlens"],
        seq_lens=b["seq_lens"],
        prefix_lens=b["prefix_lens"],
        q_lens_cpu=b["q_lens"],
        seq_lens_cpu=b["seq_lens_cpu"],
    )


def _topk(b, idx_q, idx_k, plan):
    max_q, max_k = max(b["q_lens"]), max(b["seq_lens_cpu"])
    cu_b, max_b, all_b, *_ = get_cu_seqblocks(
        b["cu_seqlens"], max_q, 1, BLOCK, b["q_lens"]
    )
    _, topk = indexer.flash_prefill_with_topk_index(
        idx_q, idx_k, None, None, b["req_to_token"], b["slot_ids"], b["cu_seqlens"],
        b["seq_lens"], b["prefix_lens"], max_q, max_k, 1, BLOCK, TOPK, 0, 1,
        score_type="max", disable_index_value=True, cu_seqblocks_q=cu_b,
        max_seqblock_q=max_b, all_seqblock_q=all_b, page_size=BLOCK,
        index_topk_plan=plan,
    )  # fmt: skip
    return topk


def test_plan_is_one_call_when_the_score_plane_fits():
    b = _paged_batch([300, 1000], [5000, 77], "cpu")
    plan = _plan(b)
    assert len(plan.calls) == 1
    assert plan.calls[0].kv_base.tolist() == [0, 42]
    # 42 + 9 key blocks, each resolved to the page req_to_token maps it to.
    expected = torch.cat(
        [b["req_to_token"][0, : 42 * BLOCK : BLOCK], b["req_to_token"][1, : 9 * BLOCK : BLOCK]]
    )  # fmt: skip
    assert torch.equal(plan.pages, expected.long() // BLOCK)


def test_plan_splits_an_oversized_batch_per_request(monkeypatch):
    monkeypatch.setattr(fi_indexer, "_SCORE_PLANE_FLOATS", 64 * 1024)
    b = _paged_batch([1000, 600], [8000, 300], "cpu")
    plan = _plan(b)
    assert len(plan.calls) > 2
    rows = [(c.q_start, c.q_end) for c in plan.calls]
    assert rows[0][0] == 0 and rows[-1][1] == 1600
    assert all(a[1] == b_[0] for a, b_ in zip(rows, rows[1:]))
    for c in plan.calls:
        blocks = c.block_end - c.block_start
        assert (c.q_end - c.q_start) * ((blocks + 7) & ~7) <= 64 * 1024
        assert blocks == (int(c.seq_lens[0]) + BLOCK - 1) // BLOCK
        assert int(c.seq_lens[0]) - int(c.prefix_lens[0]) == c.q_end - c.q_start


@pytest.mark.parametrize(
    "q_lens,prefix_lens,plane",
    [
        ([1], [5000], None),  # one query row
        ([1, 1, 1], [5000, 300, 70000], None),  # decode rows as one-token extends
        ([4096, 1], [0, 9000], None),  # a decode row mixed into a prefill chunk
        ([4000] * 12, [9000] * 12, 64 * 1024),  # more calls than the limit
    ],
)
def test_plan_declines_what_flashinfer_does_not_serve_faster(
    monkeypatch, q_lens, prefix_lens, plane
):
    if plane is not None:
        monkeypatch.setattr(fi_indexer, "_SCORE_PLANE_FLOATS", plane)
    assert _plan(_paged_batch(q_lens, prefix_lens, "cpu")) is None


def test_plan_declines_under_deterministic_inference(monkeypatch):
    """Routing follows the batch, so a request's selection could change with it."""
    b = _paged_batch([300, 1000], [5000, 77], "cpu")
    assert _plan(b) is not None
    monkeypatch.setattr(fi_indexer, "batch_invariant_prefill", lambda: True)
    assert _plan(b) is None


def test_split_plan_metadata_is_one_buffer():
    """The split path sends all of its call metadata in a single copy."""
    b = _paged_batch([1000, 600], [8000, 300], "cpu")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fi_indexer, "_SCORE_PLANE_FLOATS", 64 * 1024)
        plan = _plan(b)
    bases = {
        t.untyped_storage().data_ptr()
        for c in plan.calls
        for t in (c.cu_seqlens, c.kv_base, c.seq_lens, c.prefix_lens)
    }
    assert len(plan.calls) > 2 and len(bases) == 1
    for c in plan.calls:
        assert c.cu_seqlens.tolist() == [0, c.q_end - c.q_start]
        assert c.kv_base.tolist() == [0]


@requires_sm107
@pytest.mark.parametrize(
    "q_lens,prefix_lens",
    [
        ([64], [0]),  # fewer blocks than top-k: -1 tail
        ([570], [0]),
        ([1500], [128 * 40 + 7]),  # prefix off the block boundary
        ([4096], [70000]),
        ([300, 2000, 77], [20000, 0, 9001]),  # uneven batch
        ([2, 5], [0, 3000]),
        # A full 16384-token chunk: FlashInfer has kernels specialized for these.
        ([16384], [0]),
        ([16384], [65536]),
        ([8192, 8192], [65536, 65536]),
    ],
)
@pytest.mark.parametrize("split", [False, True])
def test_flashinfer_indexer_matches_triton_selection(
    monkeypatch, q_lens, prefix_lens, split
):
    """Same ids and layout as the two-pass Triton kernels, one call or split."""
    from flashinfer.msa_ops import msa_blockscore_indexer_stats

    if split:
        monkeypatch.setattr(fi_indexer, "_SCORE_PLANE_FLOATS", 8 * 1024)
        monkeypatch.setattr(fi_indexer, "_MAX_CALLS", 1 << 20)
    b = _paged_batch(q_lens, prefix_lens, "cuda")
    idx_k = torch.randn(b["num_slots"], 1, 128, device="cuda", dtype=torch.bfloat16)
    idx_q = _index_q(sum(q_lens))
    plan = _plan(b)
    assert plan is not None
    if split and sum(q_lens) > 570:
        assert len(plan.calls) > 1
    triton_topk = _topk(b, idx_q, idx_k, None)
    dispatches = msa_blockscore_indexer_stats()["dispatches"]
    flashinfer_topk = _topk(b, idx_q, idx_k, plan)
    # A declined call falls back to Triton and would pass the comparison below.
    assert msa_blockscore_indexer_stats()["dispatches"] == dispatches + len(plan.calls)
    assert flashinfer_topk.shape == triton_topk.shape
    assert flashinfer_topk.dtype == triton_topk.dtype
    # Scores closer than fp32 rounding can rank differently in the two kernels;
    # measured at about one row in 1e5 on random data.
    differing_rows = (flashinfer_topk != triton_topk).any(dim=-1).sum().item()
    assert differing_rows <= sum(q_lens) // 2000


@requires_sm107
def test_kill_switch_keeps_the_triton_indexer(monkeypatch):
    from flashinfer.msa_ops import msa_blockscore_indexer_stats

    b = _paged_batch([570], [4000], "cuda")
    idx_k = torch.randn(b["num_slots"], 1, 128, device="cuda", dtype=torch.bfloat16)
    idx_q = _index_q(570)
    plan = _plan(b)
    reference = _topk(b, idx_q, idx_k, None)
    monkeypatch.setenv("FLASHINFER_SPECIALIZED_KERNEL_DISABLE", "1")
    before = msa_blockscore_indexer_stats()["dispatches"]
    assert torch.equal(_topk(b, idx_q, idx_k, plan), reference)
    assert msa_blockscore_indexer_stats()["dispatches"] == before


@requires_sm107
def test_a_failed_flashinfer_launch_keeps_the_triton_indexer(monkeypatch):
    """FlashInfer reports a launch it could not submit as a RuntimeError."""
    b = _paged_batch([570], [4000], "cuda")
    idx_k = torch.randn(b["num_slots"], 1, 128, device="cuda", dtype=torch.bfloat16)
    idx_q = _index_q(570)
    plan = _plan(b)
    reference = _topk(b, idx_q, idx_k, None)

    def failed_launch(*args, **kwargs):
        raise RuntimeError("score kernel: launch failed")

    monkeypatch.setattr(fi_indexer, "flashinfer_index_topk", failed_launch)
    assert torch.equal(_topk(b, idx_q, idx_k, plan), reference)


@requires_sm107
def test_warmup_launches_the_score_and_select_kernels():
    """At most 16 key blocks only reach FlashInfer's fill kernel."""
    from flashinfer.msa_ops import msa_blockscore_indexer_stats

    assert fi_indexer._WARMUP_BLOCKS > TOPK and fi_indexer._WARMUP_ROWS >= 2
    before = msa_blockscore_indexer_stats()["dispatches"]
    fi_indexer.warmup_index_topk(torch.device("cuda", 0))
    assert msa_blockscore_indexer_stats()["dispatches"] == before + 1


def _fake_module(name, package=False, **attrs):
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=package)
    if package:
        module.__path__ = []
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _probe_raises(device):
    raise RuntimeError("probe failed")


# FlashInfer is optional (AMD installs do not have it) and the indexer only exists
# from 0.7.8, so every one of these must turn the path off without raising.
_UNUSABLE_FLASHINFER = {
    "not_installed": {"flashinfer": None},
    "no_msa_ops": {"flashinfer": _fake_module("flashinfer", package=True)},
    "msa_ops_without_the_indexer": {
        "flashinfer": _fake_module("flashinfer", package=True),
        "flashinfer.msa_ops": _fake_module("flashinfer.msa_ops", package=True),
    },
    "indexer_module_without_the_probe": {
        "flashinfer": _fake_module("flashinfer", package=True),
        "flashinfer.msa_ops": _fake_module("flashinfer.msa_ops", package=True),
        "flashinfer.msa_ops.blockscore_indexer": _fake_module(
            "flashinfer.msa_ops.blockscore_indexer"
        ),
    },
    "probe_raises": {
        "flashinfer": _fake_module("flashinfer", package=True),
        "flashinfer.msa_ops": _fake_module(
            "flashinfer.msa_ops",
            package=True,
            is_msa_blockscore_indexer_supported=_probe_raises,
        ),
        "flashinfer.msa_ops.blockscore_indexer": _fake_module(
            "flashinfer.msa_ops.blockscore_indexer"
        ),
    },
}


@pytest.fixture(params=sorted(_UNUSABLE_FLASHINFER))
def unusable_flashinfer(request, monkeypatch):
    for name in [m for m in sys.modules if m.split(".")[0] == "flashinfer"]:
        monkeypatch.delitem(sys.modules, name)
    for name, module in _UNUSABLE_FLASHINFER[request.param].items():
        monkeypatch.setitem(sys.modules, name, module)
    fi_indexer._device_supported.cache_clear()
    yield request.param
    fi_indexer._device_supported.cache_clear()


def test_probe_is_off_without_a_usable_flashinfer(unusable_flashinfer):
    assert fi_indexer.index_topk_available(torch.device("cuda", 0)) is False


def _backend_cls():
    try:
        from sglang.srt.layers.attention.minimax_sparse.bf16_backend import (
            MiniMaxBF16SparseAttnBackend,
        )
    except Exception as err:  # the kernel-only test environment has no server stack
        pytest.skip(f"MiniMax sparse backend not importable here: {err!r}")
    return MiniMaxBF16SparseAttnBackend


def _routable_backend():
    return types.SimpleNamespace(
        req_to_token=types.SimpleNamespace(device=torch.device("cuda", 0)),
        score_type="max",
        block_size_k=128,
        page_size=128,
        topk_blocks=16,
        init_blocks=0,
        local_blocks=1,
        fp8_attn_gemm=False,
        hisparse_coordinator=None,
    )


def test_backend_keeps_the_triton_indexer_without_a_usable_flashinfer(
    unusable_flashinfer,
):
    backend_cls = _backend_cls()
    runner = types.SimpleNamespace(forward_stream=None)
    assert backend_cls._init_flashinfer_index_topk(_routable_backend(), runner) is False


class _FakeDeviceModule:
    """Records the stream a warm-up runs on, without a GPU."""

    def __init__(self):
        self.active = "current"

    def current_stream(self):
        return self.active

    @contextlib.contextmanager
    def stream(self, stream):
        previous, self.active = self.active, stream
        try:
            yield
        finally:
            self.active = previous


@pytest.fixture
def routable(monkeypatch):
    """A backend whose FlashInfer probe passes; returns (init, warm-up streams)."""
    backend_cls = _backend_cls()  # skips where the server stack is missing
    from sglang.kernels.ops.attention.minimax_sparse.common import utils
    from sglang.srt.layers.attention.minimax_sparse import bf16_backend

    device_module = _FakeDeviceModule()
    streams = []
    schedule = types.SimpleNamespace(runs_ahead_of_forwards=True)
    monkeypatch.setattr(fi_indexer, "index_topk_available", lambda device: True)
    monkeypatch.setattr(
        fi_indexer,
        "warmup_index_topk",
        lambda device: streams.append(device_module.active),
    )
    monkeypatch.setattr(utils, "batch_invariant_prefill", lambda: False)
    monkeypatch.setattr(bf16_backend, "get_schedule", lambda: schedule)
    monkeypatch.setattr(torch, "get_device_module", lambda device: device_module)
    runner = types.SimpleNamespace(forward_stream="forward")

    def init():
        return backend_cls._init_flashinfer_index_topk(_routable_backend(), runner)

    return init, streams, schedule


def test_backend_warms_up_on_the_stream_that_serves_forwards(routable):
    """FlashInfer keeps its unguarded workspace for the first stream that calls it."""
    init, streams, schedule = routable
    assert init() is True
    schedule.runs_ahead_of_forwards = False
    assert init() is True
    assert streams == ["forward", "current"]


def test_backend_keeps_the_triton_indexer_under_deterministic_inference(
    routable, monkeypatch
):
    from sglang.kernels.ops.attention.minimax_sparse.common import utils

    init, streams, _ = routable
    monkeypatch.setattr(utils, "batch_invariant_prefill", lambda: True)
    assert init() is False
    assert streams == []


def test_backend_turns_the_route_off_when_the_warmup_fails(routable, monkeypatch):
    """A build or launch failure at start-up must not reach a forward."""
    init, _, _ = routable
    attempts = []

    def failed_warmup(device):
        attempts.append(device)
        raise RuntimeError("score kernel: launch failed")

    monkeypatch.setattr(fi_indexer, "warmup_index_topk", failed_warmup)
    assert init() is False
    assert len(attempts) == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
