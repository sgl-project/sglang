"""Inkling2's EP all-reduce of the AITER MoE path into FP32, on CPU against stand-ins for the custom all-reduce and
AITER's fused all-reduce and short-convolution op. Where the custom all-reduce takes bf16 rows into FP32 itself
(custom_all_reduce's out_dtype) and group.all_reduce of the FP32 rows reaches it, the FP32 sums skip the cast; where
it does not, or declines the rows, or the group prefers another backend, the rows are cast and all-reduced as before.
Decode batches of 33-64 rows leave the all-reduce to the routed epilogue where the fused op applies, which runs it with
the short convolution in one launch: eagerly through the copy-in buffer, in a capture on the path the communicator
chose, and not in the warm-up before a capture or on operands the op does not take. Each check of the routes and of
the op's operands declines on its own. The layer loads the fused op's module at load where
the op applies, with a call that has no rows on the weights' device."""

import math
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.environ import envs
from sglang.srt.layers import flashinfer_comm_fusion
from sglang.srt.models.inkling_common import inkling2_moe_aiter as moe_aiter
from sglang.srt.models.inkling_common import inkling2_sconv
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

DIM, WORLD = 4608, 8
POOL = SimpleNamespace(data_ptr=0x7F0000, max_size=64 << 20)
SUMS = torch.full((1, DIM), 7.0)  # what the custom all-reduce into FP32 returns


class _CustomAllreduce:
    """AITER's custom all-reduce with custom_all_reduce(..., out_dtype=): records its calls, returns SUMS or, where
    ``declines``, None; should_custom_ar admits FP32 inputs of more than ``min_bytes`` and up to ``max_bytes``, as
    AITER's size window (AITER_CUSTOM_AR_MIN_SIZE, AITER_CUSTOM_AR_MAX_SIZE). A ``disabled`` one raises in
    should_custom_ar, as AITER's does where it turned itself off before sizing its buffers (a group across nodes)."""

    def __init__(
        self,
        declines=False,
        world_size=WORLD,
        max_bytes=8 << 20,
        disabled=False,
        min_bytes=0,
    ):
        self.calls = []
        self.declines = declines
        self.world_size = world_size
        self.max_bytes = max_bytes
        self.min_bytes = min_bytes
        self.disabled = disabled
        self._IS_CAPTURING = False
        self.registered = False
        self._ptr = 0x5000
        self._pool = {"input": POOL}

    def custom_all_reduce(
        self, input, use_new=True, open_fp8_quant=False, *, out_dtype=None
    ):
        self.calls.append((input, out_dtype))
        return None if self.declines else SUMS

    def should_custom_ar(self, inp, prefill_support=False):
        if self.disabled:
            raise AttributeError(
                "'CustomAllreduce' object has no attribute '_car_max_size'"
            )
        assert inp.dtype == torch.float32 and inp.device.type == "meta"
        return self.min_bytes < inp.numel() * 4 <= self.max_bytes

    def _capture_registered(self, inp):
        return self.registered


class _OldCustomAllreduce(_CustomAllreduce):
    """A custom all-reduce whose custom_all_reduce has no out_dtype (AITER before it, or SGLang's own)."""

    def custom_all_reduce(self, input):
        raise AssertionError("called without out_dtype support")


class _Mscclpp:
    def __init__(self, takes):
        self.takes = takes

    def should_mscclpp_allreduce(self, inp):
        return self.takes


class _Group:
    """The communicators group.all_reduce chooses among, with GroupCoordinator's own code for that choice; all_reduce
    records its input."""

    _resolve_outplace_all_reduce_method = (
        GroupCoordinator._resolve_outplace_all_reduce_method
    )
    _can_use_flashinfer_allreduce = GroupCoordinator._can_use_flashinfer_allreduce

    def __init__(self, ca, mscclpp=None, fi_hint=None):
        self.ca_comm = ca
        self.pymscclpp_comm = None if mscclpp is None else _Mscclpp(takes=mscclpp)
        self.pcie_ipc_comm = self.qr_comm = self.torch_symm_mem_comm = None
        self.tlx_ar_comm = None
        self._fi_workspace_hint = fi_hint
        self.world_size, self.device_group, self.cpu_group = WORLD, None, None
        self.all_reduced = []

    def all_reduce(self, t):
        self.all_reduced.append(t)
        return t


class _Fused:
    """AITER's launch_fused_allreduce_short_conv: records its arguments."""

    def __init__(self):
        self.calls = []
        self.out = object()

    def __call__(
        self, _fa, inp, attention, weight, conv_state, indices, has_state, scale, **kw
    ):
        self.calls.append(dict(fa=_fa, inp=inp, attention=attention, weight=weight, conv_state=conv_state,
                               indices=indices, has_state=has_state, scale=scale, **kw))  # fmt: skip
        return self.out


@pytest.fixture
def env(monkeypatch):
    def make(ca=None, fused=True, **group_kw):
        group = _Group(ca, **group_kw)
        launcher = _Fused() if fused else None
        monkeypatch.setattr(
            moe_aiter, "get_parallel", lambda: SimpleNamespace(moe_ep_group=group)
        )
        monkeypatch.setattr(moe_aiter, "_fused_ar_short_conv", lambda: launcher)
        return group, launcher

    return make


def _rows(n, dim=DIM, dtype=torch.bfloat16):
    return torch.randn(n, dim).to(dtype)


def _experts(ep_size=WORLD):
    return SimpleNamespace(ep_size=ep_size)


# name, custom all-reduce, rows, combine -> route: "fp32 custom" (the custom all-reduce into FP32), "cast"
# (group.all_reduce of the FP32 cast), "bf16 group" (group.all_reduce of the bf16 rows); and whether
# custom_all_reduce(..., out_dtype=torch.float32) was asked first
REDUCE_CASES = [
    ("into FP32", _CustomAllreduce(), _rows(8), True, "fp32 custom", True),
    (
        "into FP32 declined",
        _CustomAllreduce(declines=True),
        _rows(8),
        True,
        "cast",
        True,
    ),
    ("no custom all-reduce", None, _rows(8), True, "cast", False),
    ("above the FP32 sizes", _CustomAllreduce(), _rows(513), True, "bf16 group", False),
    (
        "routed, below the fused rows",
        _CustomAllreduce(),
        _rows(32),
        False,
        "fp32 custom",
        True,
    ),
    (
        "routed, FP32 sums above the size window",
        _CustomAllreduce(max_bytes=48 * DIM * 4 - 16),
        _rows(48),
        False,
        "cast",
        False,
    ),
]


@pytest.mark.parametrize(
    "name, ca, rows, combine, route, asked",
    REDUCE_CASES,
    ids=[c[0] for c in REDUCE_CASES],
)
def test_reduce_route(env, name, ca, rows, combine, route, asked):
    if ca is not None:
        ca.calls.clear()
    group, _ = env(ca)
    out = moe_aiter._reduce(_experts(), rows, rows.shape[0], combine, torch.bfloat16)
    calls = [] if ca is None else ca.calls
    assert len(calls) == int(asked)
    if asked:
        assert calls[0][0] is rows and calls[0][1] is torch.float32
    if route == "fp32 custom":
        assert group.all_reduced == []
        reduced = SUMS
    elif route == "cast":
        (sent,) = group.all_reduced
        assert sent.dtype == torch.float32 and torch.equal(sent, rows.float())
        reduced = sent
    else:
        (sent,) = group.all_reduced
        assert sent is rows
        reduced = sent
    if not combine:
        assert type(out) is moe_aiter.RoutedOutput and out.rows is reduced
    else:
        assert out.dtype == torch.bfloat16 and torch.equal(
            out, reduced.to(torch.bfloat16)
        )


# name -> what differs from bf16 rows that _fp32_comm takes, and whether it still takes them; each declining case
# fails one check. "fi": FlashInfer's own check takes the rows; it runs only where the group has a FlashInfer workspace.
FP32_COMM_CASES = [
    ("takes the rows", {}, True),
    ("mscclpp present, declines the rows", dict(group_kw={"mscclpp": False}), True),
    ("FlashInfer present, declines the rows", dict(group_kw={"fi_hint": "moe"}), True),
    ("FP32 rows", dict(rows=_rows(8, dtype=torch.float32)), False),
    ("under torch.compile", dict(compiling=True), False),
    ("no custom all-reduce", dict(ca=None), False),
    ("custom all-reduce without out_dtype", dict(ca=_OldCustomAllreduce()), False),
    ("custom all-reduce disabled", dict(ca=_CustomAllreduce(disabled=True)), False),
    ("group prefers mscclpp", dict(group_kw={"mscclpp": True}), False),
    ("group prefers FlashInfer", dict(group_kw={"fi_hint": "moe"}, fi=True), False),
    ("FP32 sums above the size window", dict(ca=_CustomAllreduce(max_bytes=8 * DIM * 4 - 16)), False),
]  # fmt: skip


@pytest.mark.parametrize(
    "name, change, takes", FP32_COMM_CASES, ids=[c[0] for c in FP32_COMM_CASES]
)
def test_fp32_comm_checks(env, monkeypatch, name, change, takes):
    case = dict(
        ca=_CustomAllreduce(), group_kw={}, rows=_rows(8), compiling=False, fi=False
    )
    case.update(change)
    group, _ = env(case["ca"], **case["group_kw"])
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: case["compiling"])

    def can_use_flashinfer(inp, **kw):
        # FlashInfer decides on the FP32 rows that the cast path reduces, as its check reads dtype and shape
        assert inp.dtype == torch.float32 and inp.device.type == "meta"
        assert inp.shape == case["rows"].shape
        return case["fi"]

    monkeypatch.setattr(
        flashinfer_comm_fusion, "can_use_flashinfer_allreduce", can_use_flashinfer
    )
    assert moe_aiter._fp32_comm(group, case["rows"]) is (case["ca"] if takes else None)


def test_fp32_comm_checks_compile_before_the_cached_call(env, monkeypatch):
    # Dynamo traces a functools.cache call with a warning; under torch.compile the route returns before it
    group, _ = env(_CustomAllreduce())
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(
        moe_aiter,
        "_sums_into_fp32",
        lambda ca_type: pytest.fail("called under torch.compile"),
    )
    assert moe_aiter._fp32_comm(group, _rows(8)) is None


# name -> what differs from 48 bf16 rows that _fused_comm takes (None: nothing); each case fails one check
FUSED_COMM_CASES = [
    ("takes the rows", None),
    ("no fused op", dict(fused=False)),
    ("no FP32 sums (_fp32_comm declines)", dict(ca=_OldCustomAllreduce())),
    ("fp16 rows (the op takes bf16)", dict(rows=_rows(48, dtype=torch.float16))),
    ("rows not 2-D", dict(rows=_rows(48).view(1, 48, DIM))),
    ("rows not contiguous", dict(rows=torch.zeros(DIM, 48, dtype=torch.bfloat16).t())),
    ("width not in packs of 4", dict(rows=_rows(48, DIM + 2))),
    ("6 ranks", dict(ca=_CustomAllreduce(world_size=6))),
    ("packs not equal per rank", dict(rows=_rows(33, 12))),
    ("packs 4 off a multiple of the ranks", dict(rows=_rows(33, 16))),
]  # fmt: skip


@pytest.mark.parametrize(
    "name, change", FUSED_COMM_CASES, ids=[c[0] for c in FUSED_COMM_CASES]
)
def test_fused_comm_checks(env, name, change):
    case = dict(ca=_CustomAllreduce(), fused=True, rows=_rows(48))
    case.update(change or {})
    group, _ = env(case["ca"], fused=case["fused"])
    want = case["ca"] if change is None else None
    assert moe_aiter._fused_comm(group, case["rows"]) is want


# name, rows, fused op present, combine -> deferred to the epilogue
DEFER_CASES = [
    ("33 rows", 33, True, False, True),
    ("48 rows", 48, True, False, True),
    ("64 rows", 64, True, False, True),
    ("32 rows", 32, True, False, False),
    ("65 rows", 65, True, False, False),
    ("combined", 48, True, True, False),
    ("fused op declines", 48, False, False, False),
]


@pytest.mark.parametrize(
    "name, rows, fused, combine, deferred",
    DEFER_CASES,
    ids=[c[0] for c in DEFER_CASES],
)
def test_reduce_defers_to_epilogue(env, name, rows, fused, combine, deferred):
    ca = _CustomAllreduce()
    group, _ = env(ca, fused=fused)
    x = _rows(rows)
    out = moe_aiter._reduce(_experts(), x, rows, combine, torch.bfloat16)
    if deferred:
        assert type(out) is moe_aiter.PendingRows and out.rows is x
        assert out.src2dst is None and out.top_k == 0 and out.pending_reduce
        assert group.all_reduced == [] and ca.calls == []
    else:
        assert type(out) is not moe_aiter.PendingRows
        assert not getattr(out, "pending_reduce", False)


# flag, rows, combine -> the route: the opt-in BF16 combine (SGLANG_OPT_USE_INKLING2_BF16_EP_COMBINE) takes combined
# output only, so rows for the routed epilogue keep this module's routes with the flag on too
FLAG_CASES = [
    ("on, combined", True, 48, True, "bf16 combine"),
    ("on, routed", True, 48, False, "deferred"),
    ("on, routed, below the fused rows", True, 32, False, "fp32 custom"),
    ("off, combined", False, 48, True, "fp32 custom"),
]


@pytest.mark.parametrize(
    "name, flag, rows, combine, route", FLAG_CASES, ids=[c[0] for c in FLAG_CASES]
)
def test_bf16_combine_flag_and_routes(
    env, monkeypatch, name, flag, rows, combine, route
):
    ca = _CustomAllreduce()
    group, _ = env(ca)
    monkeypatch.setattr(moe_aiter, "is_gfx95_supported", lambda: True)
    x = _rows(rows)
    with envs.SGLANG_OPT_USE_INKLING2_BF16_EP_COMBINE.override(flag):
        out = moe_aiter._reduce(_experts(), x, rows, combine, torch.bfloat16)
    assert group.all_reduced == []
    if route == "deferred":
        assert type(out) is moe_aiter.PendingRows and ca.calls == []
    else:
        asked = None if route == "bf16 combine" else torch.float32
        assert len(ca.calls) == 1 and ca.calls[0][0] is x and ca.calls[0][1] is asked


def test_reduce_without_ep_leaves_rows():
    x = _rows(48)
    out = moe_aiter._reduce(_experts(ep_size=1), x, 48, False, torch.bfloat16)
    assert type(out) is moe_aiter.RoutedOutput and out.rows is x


def test_reduce_pending_is_the_fp32_all_reduce(env):
    ca = _CustomAllreduce()
    group, _ = env(ca)
    x = _rows(48)
    out = moe_aiter.reduce_pending(moe_aiter.PendingRows(x, None, 0))
    assert type(out) is moe_aiter.RoutedOutput and out.rows is SUMS and out.top_k == 0
    assert ca.calls == [(x, torch.float32)] and group.all_reduced == []


def _operands(rows=48, dim=DIM, io=torch.bfloat16, partial=True, track=True):
    def aligned(*shape, dtype):
        return torch.zeros(*shape, dtype=dtype)

    return dict(
        weight=aligned(dim, 4, dtype=torch.float32),
        cache=aligned(16, 3, dim, dtype=torch.bfloat16),
        metadata={
            "safe_idx": torch.arange(rows, dtype=torch.int64),
            "cache_mask": torch.ones(rows, dtype=torch.bool),
        },
        attention=aligned(rows, dim, dtype=io),
        partial=aligned(rows, dim, dtype=io) if partial else None,
        track_mask=torch.zeros(rows, dtype=torch.bool) if track else None,
        track_indices=torch.zeros(rows, dtype=torch.int64) if track else None,
    )


def _bf16(*shape):
    return torch.zeros(*shape, dtype=torch.bfloat16)


def _misaligned(*shape, dtype):
    # 8 B off a 16 B boundary: a check at 8 B would take it, the op's own at 16 B does not
    pad = 8 // dtype.itemsize
    t = torch.zeros(math.prod(shape) + pad, dtype=dtype)[pad:].view(shape)
    assert t.data_ptr() % 16 == 8
    return t


def _set(name, fn):
    return lambda ops: {**ops, name: fn(ops)}


def _set_meta(name, value):
    return lambda ops: {**ops, "metadata": {**ops["metadata"], name: value}}


def _block_cases(name):
    # attention's checks, which the op also makes on partial: [rows, dim] of attention's dtype, contiguous, 16 B aligned
    return [
        (f"{name} not 2-D", _set(name, lambda o: _bf16(48, DIM, 1))),
        (f"{name} for fewer rows", _set(name, lambda o: _bf16(47, DIM))),
        (f"{name} of another width", _set(name, lambda o: _bf16(48, DIM - 4))),
        (f"{name} not 16 B aligned", _set(name, lambda o: _misaligned(48, DIM, dtype=torch.bfloat16))),
        (f"{name} not contiguous", _set(name, lambda o: _bf16(DIM, 48).t())),
    ]  # fmt: skip


# name -> change to valid operands (without partial) that the fused op would reject; each case fails one check on its
# own. The two uint8 mask cases test the caller's rule, stricter than the op's: the op also takes uint8 masks; the
# caller takes bool only
DECLINE_CASES = [
    ("fp16 attention", _set("attention", lambda o: o["attention"].half())),
    *_block_cases("attention"),
    ("partial of another dtype", _set("partial", lambda o: torch.zeros(48, DIM))),
    *_block_cases("partial"),
    ("taps not 2-D", _set("weight", lambda o: torch.zeros(DIM, 4, 1))),
    ("taps not 4 wide", _set("weight", lambda o: torch.zeros(DIM, 3))),
    ("taps for another width", _set("weight", lambda o: torch.zeros(DIM - 4, 4))),
    ("fp16 taps", _set("weight", lambda o: o["weight"].half())),
    ("taps not contiguous", _set("weight", lambda o: torch.zeros(4, DIM).t())),
    ("taps not 16 B aligned", _set("weight", lambda o: _misaligned(DIM, 4, dtype=torch.float32))),
    ("fp16 cache", _set("cache", lambda o: o["cache"].half())),
    ("cache not 3-D", _set("cache", lambda o: _bf16(16, 3, DIM, 1))),
    ("cache window not 3", _set("cache", lambda o: _bf16(16, 2, DIM))),
    ("cache of another width", _set("cache", lambda o: _bf16(16, 3, DIM - 4))),
    ("cache column stride not 1", _set("cache", lambda o: torch.empty_strided((16, 3, DIM), (6 * DIM, 2 * DIM, 2), dtype=torch.bfloat16))),
    ("cache slot stride not a multiple of 4", _set("cache", lambda o: torch.empty_strided((16, 3, DIM), (3 * DIM + 2, DIM, 1), dtype=torch.bfloat16))),
    ("cache row stride not a multiple of 4", _set("cache", lambda o: torch.empty_strided((16, 3, DIM), (3 * DIM + 8, DIM + 2, 1), dtype=torch.bfloat16))),
    ("cache not 16 B aligned", _set("cache", lambda o: _misaligned(16, 3, DIM, dtype=torch.bfloat16))),
    ("int32 slots", _set_meta("safe_idx", torch.zeros(48, dtype=torch.int32))),
    ("slots for fewer rows", _set_meta("safe_idx", torch.zeros(47, dtype=torch.int64))),
    ("slots not contiguous", _set_meta("safe_idx", torch.zeros(96, dtype=torch.int64)[::2])),
    ("uint8 state flags", _set_meta("cache_mask", torch.ones(48, dtype=torch.uint8))),
    ("track mask without indices", _set("track_indices", lambda o: None)),
    ("uint8 track mask", _set("track_mask", lambda o: torch.zeros(48, dtype=torch.uint8))),
    ("int32 track indices", _set("track_indices", lambda o: o["track_indices"].int())),
    ("track indices without mask", _set("track_mask", lambda o: None)),
    ("state flags for fewer rows", _set_meta("cache_mask", torch.ones(47, dtype=torch.bool))),
    ("state flags not contiguous", _set_meta("cache_mask", torch.ones(96, dtype=torch.bool)[::2])),
    ("track mask for fewer rows", _set("track_mask", lambda o: torch.zeros(47, dtype=torch.bool))),
    ("track mask not contiguous", _set("track_mask", lambda o: torch.zeros(96, dtype=torch.bool)[::2])),
    ("track indices for fewer rows", _set("track_indices", lambda o: torch.zeros(47, dtype=torch.int64))),
    ("track indices not contiguous", _set("track_indices", lambda o: torch.zeros(96, dtype=torch.int64)[::2])),
]  # fmt: skip


@pytest.mark.parametrize(
    "name, change", DECLINE_CASES, ids=[c[0] for c in DECLINE_CASES]
)
def test_fused_declines_operands(env, name, change):
    _, launcher = env(_CustomAllreduce())
    rows = moe_aiter.PendingRows(_rows(48), None, 0)
    ops = _operands(partial=False)
    assert moe_aiter._fused_operands(rows.rows, **ops)
    assert moe_aiter.sconv_all_reduce(rows, **change(ops)) is None
    assert launcher.calls == []


# name, capturing, stream capturing, registered capture -> (reg_ptr, reg_bytes) or None
LAUNCH_CASES = [
    ("eager", False, False, False, (POOL.data_ptr, POOL.max_size)),
    ("capture, registered", True, True, True, (0, 0)),
    ("capture, copy-in", True, True, False, (POOL.data_ptr, POOL.max_size)),
    ("warm-up before a capture", True, False, True, None),
]


@pytest.mark.parametrize(
    "name, capturing, stream, registered, reg",
    LAUNCH_CASES,
    ids=[c[0] for c in LAUNCH_CASES],
)
@pytest.mark.parametrize("partial, track", [(True, True), (False, False)])
def test_fused_launch(
    env, monkeypatch, name, capturing, stream, registered, reg, partial, track
):
    ca = _CustomAllreduce()
    ca._IS_CAPTURING, ca.registered = capturing, registered
    _, launcher = env(ca)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: stream)
    rows = moe_aiter.PendingRows(_rows(48), None, 0)
    ops = _operands(partial=partial, track=track)
    out = moe_aiter.sconv_all_reduce(rows, **ops)
    if reg is None:
        assert out is None and launcher.calls == []
        return
    assert out is launcher.out
    (call,) = launcher.calls
    assert (call["reg_ptr"], call["reg_bytes"]) == reg
    assert call["fa"] == ca._ptr and call["inp"] is rows.rows
    assert call["attention"] is ops["attention"] and call["partial"] is ops["partial"]
    assert call["weight"] is ops["weight"] and call["conv_state"] is ops["cache"]
    assert call["indices"] is ops["metadata"]["safe_idx"]
    assert call["has_state"] is ops["metadata"]["cache_mask"]
    assert (
        call["track_mask"] is ops["track_mask"]
        and call["track_indices"] is ops["track_indices"]
    )
    # routed_sconv_epilogue's scale: taps plus the residual input
    assert call["scale"] == 5**-0.5
    assert ca.calls == []


def test_fused_needs_its_communicator(env):
    _, launcher = env(_OldCustomAllreduce())
    assert (
        moe_aiter.sconv_all_reduce(
            moe_aiter.PendingRows(_rows(48), None, 0), **_operands()
        )
        is None
    )
    assert launcher.calls == []


# name, EP size, custom all-reduce, fused op present -> whether the layer loads the fused op's module. The size
# window cases bound the FP32 bytes of 33 to 64 rows from above (AITER_CUSTOM_AR_MAX_SIZE) and from below
# (AITER_CUSTOM_AR_MIN_SIZE: AITER takes more than the minimum)
LOAD_CASES = [
    ("the op applies", WORLD, _CustomAllreduce(), True, True),
    ("EP 2", 2, _CustomAllreduce(world_size=2), True, True),
    ("EP 4", 4, _CustomAllreduce(world_size=4), True, True),
    ("EP 1", 1, _CustomAllreduce(), True, False),
    ("no fused op", WORLD, _CustomAllreduce(), False, False),
    ("no out_dtype", WORLD, _OldCustomAllreduce(), True, False),
    ("size window below 33 rows", WORLD, _CustomAllreduce(max_bytes=33 * DIM * 4 - 16), True, False),
    ("size window up to 33 rows", WORLD, _CustomAllreduce(max_bytes=33 * DIM * 4), True, True),
    ("size window from 64 rows", WORLD, _CustomAllreduce(min_bytes=63 * DIM * 4), True, True),
    ("size window above 64 rows", WORLD, _CustomAllreduce(min_bytes=64 * DIM * 4), True, False),
    ("size window inside 33-64 rows", WORLD, _CustomAllreduce(min_bytes=33 * DIM * 4, max_bytes=63 * DIM * 4), True, True),
]  # fmt: skip


@pytest.mark.parametrize("wdev", ["meta", "cpu"])
@pytest.mark.parametrize(
    "name, ep_size, ca, fused, loads", LOAD_CASES, ids=[c[0] for c in LOAD_CASES]
)
def test_load_fused_op(env, name, ep_size, ca, fused, loads, wdev):
    _, launcher = env(ca, fused=fused)
    # The weights on the meta or the CPU device: operands built on another device fail (the probe rows are on meta)
    experts = SimpleNamespace(
        ep_size=ep_size,
        w2_weight=torch.empty(2, DIM, 8, dtype=torch.uint8, device=wdev),
    )
    moe_aiter._load_fused_op(experts)
    if not loads:
        assert launcher is None or launcher.calls == []
        return
    (call,) = launcher.calls
    for operand in ("inp", "attention", "weight", "conv_state", "indices", "has_state"):
        assert call[operand].device == experts.w2_weight.device, operand
    assert call["fa"] == ca._ptr and call["scale"] == 1.0
    assert call["inp"].shape == (0, DIM) and call["inp"].dtype == torch.bfloat16
    assert call["attention"].shape == (0, DIM) and call["weight"].shape == (DIM, 4)
    assert call["conv_state"].shape == (1, 3, DIM)
    assert call["indices"].shape == (0,) and call["indices"].dtype == torch.int64
    assert call["has_state"].shape == (0,) and call["has_state"].dtype == torch.bool
    assert "reg_ptr" not in call and "partial" not in call
    assert ca.calls == []


@pytest.mark.parametrize("rows", range(33, 65))
def test_load_fused_op_window_of_one_row_count(env, rows):
    ca = _CustomAllreduce(min_bytes=(rows - 1) * DIM * 4, max_bytes=rows * DIM * 4)
    _, launcher = env(ca)
    experts = SimpleNamespace(
        ep_size=WORLD,
        w2_weight=torch.empty(2, DIM, 8, dtype=torch.uint8, device="meta"),
    )
    moe_aiter._load_fused_op(experts)
    assert len(launcher.calls) == 1


def test_prepare_loads_the_fused_op_before_its_first_write(monkeypatch):
    for name in ("_weight_view", "_quant_dtype", "_front_state", "_stk_state", "_scale_view", "_expert_mask",
                 "_flydsl_decode"):  # fmt: skip
        monkeypatch.setattr(moe_aiter, name, lambda *args: {})
    written = (torch.ones(1, dtype=torch.uint8), torch.ones(1, dtype=torch.uint8))
    monkeypatch.setattr(
        moe_aiter, "_converted", lambda experts, tensors: {"w13": written}
    )
    loaded = []
    monkeypatch.setattr(
        moe_aiter, "_load_fused_op", lambda e: loaded.append((e, int(e.w13_weight[0])))
    )
    experts = SimpleNamespace(
        **{name: torch.nn.Parameter(torch.zeros(1, dtype=torch.uint8), requires_grad=False)
           for name in ("w13_weight", "w2_weight", "w13_scale", "w2_scale", "w13_amax", "w2_amax",
                        "w13_outer_scale_denominator", "w2_outer_scale_denominator")}
    )  # fmt: skip
    moe_aiter.prepare(experts)
    assert loaded == [(experts, 0)] and int(experts.w13_weight[0]) == 1


class _Conv:
    """The parts of inkling2_sconv.ShortConvolution that routed_decode_epilogue reads."""

    is_dynamic = False

    def __init__(self, ops):
        self.ops = ops

    def _conv_state(self, forward_batch):
        return SimpleNamespace(
            precomputed=self.ops["metadata"],
            track_cache_indices=self.ops["track_indices"],
        )

    def _weight_2d(self):
        return self.ops["weight"]

    def _sconv_cache(self):
        return self.ops["cache"]

    def _intermediate_window(self):
        return "window"

    def verify_scratch_rows(self, forward_batch):
        return "window rows"


def _batch(verify, track_mask):
    mode = SimpleNamespace(is_target_verify=lambda: verify)
    return SimpleNamespace(forward_mode=mode, mamba_track_mask=track_mask)


# name, routed rows pending, verify, fused op result -> what the epilogue returns
EPILOGUE_CASES = [
    ("decode, fused", True, False, "fused", "fused"),
    ("decode, fused declined", True, False, None, "apart, reduced"),
    ("verify", True, True, "fused", "apart, reduced"),
    ("reduced rows", False, False, "fused", "apart"),
]


@pytest.mark.parametrize(
    "name, pending, verify, fused, result",
    EPILOGUE_CASES,
    ids=[c[0] for c in EPILOGUE_CASES],
)
def test_routed_decode_epilogue(monkeypatch, name, pending, verify, fused, result):
    ops = _operands()
    rows = _rows(48)
    routed = (moe_aiter.PendingRows if pending else moe_aiter.RoutedOutput)(
        rows, None, 0
    )
    reduced = moe_aiter.RoutedOutput(rows.float(), None, 0)
    fused_calls, apart_calls = [], []

    def sconv_all_reduce(
        r, weight, cache, metadata, attention, partial, track_mask, track_indices
    ):
        fused_calls.append(
            (r, weight, cache, metadata, attention, partial, track_mask, track_indices)
        )
        return fused

    def epilogue(
        down, src2dst, top_k, weight, cache, metadata, attention, partial, **kw
    ):
        apart_calls.append(dict(down=down, top_k=top_k, partial=partial, **kw))
        return "apart"

    monkeypatch.setattr(moe_aiter, "sconv_all_reduce", sconv_all_reduce)
    monkeypatch.setattr(moe_aiter, "reduce_pending", lambda r: reduced)
    monkeypatch.setattr(inkling2_sconv, "routed_sconv_epilogue", epilogue)
    out = inkling2_sconv.ShortConvolution.routed_decode_epilogue(
        _Conv(ops),
        routed,
        ops["attention"],
        ops["partial"],
        _batch(verify, ops["track_mask"]),
    )
    if result == "fused":
        assert out == "fused" and apart_calls == []
        (
            (r, weight, cache, metadata, attention, partial, track_mask, track_indices),
        ) = fused_calls
        assert r is routed and weight is ops["weight"] and cache is ops["cache"]
        assert (
            metadata is ops["metadata"]
            and attention is ops["attention"]
            and partial is ops["partial"]
        )
        assert track_mask is ops["track_mask"] and track_indices is ops["track_indices"]
        return
    assert out == "apart"
    (call,) = apart_calls
    assert call["down"] is (reduced.rows if result == "apart, reduced" else rows)
    assert call["round_bf16"] == (result == "apart, reduced")
    assert len(fused_calls) == (1 if pending and not verify else 0)
    if verify:
        assert call["track_mask"] is None and call["window"] == "window"
    else:
        assert call["track_mask"] is ops["track_mask"] and call["window"] is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
