"""Tagged-pair mailboxes: how monokernel CTAs hand values to each other.

Each 32-bit value that one CTA gives another is an aligned 8-byte pair ``(tag << 32) | payload``. One 64-bit store
writes the pair. The tag is unique per launch (:func:`launch_tag`), so a pair is its own ready flag: the consumer
re-loads it until the tag matches. No flag, fence or clearing. A stale pair from an earlier launch never matches.

Memory rules on gfx950 (coarse-grained VRAM):

* Stores and polls are agent scope (``sc1``): ``tl.atomic_store(sem="relaxed", scope="gpu")`` lowers to
  ``global_store_dwordx2 ... sc1``, and the poll's asm loads with ``sc1``.
* The 64-bit store and load are single-copy atomic, so a pair never mixes an old payload with a new tag.
* :func:`pre_poll` lets one wave spin on one hint pair per producer before a wide poll (the livelock throttle).
* Fail-stop: a poll traps (``s_trap 2``) after ``MAX_RETRIES`` retries (at least about 8 s by default).

Across ranks (attn_tail): ``Peers``, ``load_peers``, ``put_peer``, ``store_words_peer``,
``raise_flag_peers`` and the system-scope (``sc0 sc1``) polls of peer regions.

``tl.inline_asm_elementwise`` needs one shape for all of its operands, so :func:`poll_many` polls each run of up to
four consecutive tensors of one shape in one asm (one round trip), and tensors of different shapes in separate round
trips.
"""

from __future__ import annotations


import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from sgl_amd_mono.muse_spark.muse_tlx import DEFAULT_RETRIES

from . import schedule
from ._tlx import aggregate, asm_in_layout, asm_multi, asm_void, barrier, lanes, utlx, where_in_layout
from .glayouts import as_linear, blocked, elems, pin
from .plan import LAYER_SLOTS as _SLOTS

LAYER_SLOTS = tl.constexpr(_SLOTS)  # the device copy of plan.LAYER_SLOTS


@triton.jit
def launch_tag(step_ptr, layer):
    """This launch's tag: ``step * LAYER_SLOTS + layer + 1`` (wraps at 2**32)."""
    return tl.load(step_ptr) * LAYER_SLOTS + layer + 1


@triton.jit
def put(scratch, offsets, payload, tag, mask=None):
    """Publish ``payload`` (32-bit values) at pair ``offsets`` of ``scratch`` (agent scope)."""
    _put(scratch + offsets, payload, tag, mask, "gpu")


@triton.jit
def _put(ptrs, payload, tag, mask, SCOPE: tl.constexpr):
    bits = payload.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    pair = (tag.to(tl.int64) << 32) | bits
    if utlx():
        # uTLX does not legalize tt.atomic_store: the same relaxed, scoped 64-bit store as _put_pinned's asm, a pair an
        # instance.
        if mask is None:
            pred = tl.full(ptrs.shape, 1, tl.int32)
        else:
            pred = mask.to(tl.int32)
        tl.inline_asm_elementwise(_put_asm(1, SCOPE, False), _put_constraints(1), [ptrs, pair, pred], dtype=tl.int64,
                                  is_pure=False, pack=1)
    else:
        tl.atomic_store(ptrs, pair, mask=mask, sem="relaxed", scope=SCOPE)


# --- Puts in a pinned layout ----------------------------------------------------------------------------------------
# The Coalesce pass re-lays out every tt.atomic_store to its own blocked layout. It honours a pinned
# (tlx.require_layout) layout on a tt.store value only, not on an atomic store, so a put of a value that a reduction
# left in a replicated layout would cost an LDS layout conversion with two CTA barriers per operand. put_pinned stores
# in place instead: the duplicates of each value are masked off by lane and warp id (the layout's broadcast bits),
# then each remaining element is one global_store_dwordx2 with the scope bits of tl.atomic_store(sem="relaxed")
# ("gpu": sc1, "sys": sc0 sc1).

_STORE_BITS = {"gpu": "sc1", "sys": "sc0 sc1"}


@triton.constexpr_function
def _broadcast_mask(bases):
    """The bits of a lane or warp id whose basis maps to no element (copies of the same values)."""
    return sum(1 << i for i, b in enumerate(bases) if all(int(x) == 0 for x in b))


@triton.constexpr_function
def _elems_per_thread(layout):
    return 1 << len(layout.reg_bases)


@triton.constexpr_function
def _contiguous_run(layout):
    """Whether a 1-D layout's registers hold consecutive elements (register bases 1, 2, 4, ..): a thread's ``P`` pairs
    are then one run of ``8 P`` bytes, stored from one address with immediate offsets."""
    return len(layout.shape) == 1 and [list(b) for b in layout.reg_bases] == [[1 << i] for i in range(len(
        layout.reg_bases))]


@triton.constexpr_function
def _put_asm(P, SCOPE, RUN):
    """Store ``P`` pairs per thread under the thread's predicate. Operands (pack = P): outputs $0.. (=&s i64; $0 holds
    the saved EXEC); inputs ptrs $P.. (with ``RUN`` all equal to the run's first address: $P + offset 8 k), pairs
    $2P.., predicate $3P.. (all equal; $3P is used)."""
    P = int(P)
    lines = [f"v_cmp_ne_u32 vcc, 0, ${3 * P}", "s_and_saveexec_b64 $0, vcc", "s_cbranch_execz 1f"]
    if RUN:
        lines += [f"global_store_dwordx2 ${P}, ${2 * P + k}, off" + (f" offset:{8 * k}" if k else "") +
                  f" {_STORE_BITS[SCOPE]}" for k in range(P)]
    else:
        lines += [f"global_store_dwordx2 ${P + k}, ${2 * P + k}, off {_STORE_BITS[SCOPE]}" for k in range(P)]
    lines += ["1:", "s_or_b64 exec, exec, $0"]
    return "\n".join(lines)


@triton.constexpr_function
def _put_constraints(P):
    P = int(P)
    return ",".join(["=&s"] * P + ["v"] * (3 * P)) + ",~{vcc},~{scc}"


@triton.jit
def _put_pinned(ptrs, payload, tag, mask, SCOPE: tl.constexpr, LAYOUT: tl.constexpr):
    """:func:`_put` of ``ptrs`` / ``payload`` in layout ``LAYOUT`` (a ``_tlx.linear_layout`` or a Gluon layout
    ``glayouts.G``), stored in that layout: one EXEC mask that keeps the first copy of each value (and ``mask``),
    then the thread's stores."""
    LIN: tl.constexpr = as_linear(LAYOUT, ptrs.shape)
    P: tl.constexpr = _elems_per_thread(LIN)
    RUN: tl.constexpr = _contiguous_run(LIN)
    LANE_DUP: tl.constexpr = _broadcast_mask(LIN.lane_bases)
    WARP_DUP: tl.constexpr = _broadcast_mask(LIN.warp_bases)
    bits = payload.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    pair = pin((tag.to(tl.int64) << 32) | bits, LAYOUT)
    tid = tlx.thread_id(0)
    owner = (((tid % 64) & LANE_DUP) | ((tid // 64) & WARP_DUP)) == 0
    if mask is None:
        # One per-thread value: the asm's P predicate operands are one register.
        pred = owner.to(tl.int32)
    else:
        tl.static_assert(not RUN, "a masked put stores element by element")
        pred = pin((owner & mask).to(tl.int32), LAYOUT)
    if RUN:
        # Every register of a thread's run carries the run's first address.
        ptrs = ptrs - tl.arange(0, ptrs.shape[0]) % P
    asm_in_layout(_put_asm(P, SCOPE, RUN), _put_constraints(P), [pin(ptrs, LAYOUT), pair, pred], dtype=tl.int64,
                  is_pure=False, pack=P)


# Load modifiers of a poll by scope: agent scope bypasses the vL1D; system scope also bypasses the L2.
_POLL_CACHE = {"agent": "sc1", "system": "sc0 sc1"}


@triton.constexpr_function
def _poll_operands(G, P):
    """Operand names of the poll asm of ``G`` index tensors (one shape and layout) with ``P`` pairs per thread each,
    as ``tl.inline_asm_elementwise(pack=P)`` numbers them (every output and input contributes ``P`` operands):

    outputs: the pairs of tensor ``k`` (``$kP ..``, =&v i64), then tmp (=&v i64), then acc and the saved EXEC (=&s
    i64: two outputs when P == 1, else two of one output's P registers), then retries (=&s i32); inputs: the
    pointers of tensor ``k``, the tag (v i64) and the spin flag (v i32).
    """
    G, P = int(G), int(P)
    i = 0
    pairs = [[f"${i + k * P + j}" for j in range(P)] for k in range(G)]
    i += G * P
    tmp = f"${i}"
    i += P
    acc, save = f"${i}", f"${i + 1}"
    i += 2 if P == 1 else P
    retries = f"${i}"
    i += P
    ptrs = [[f"${i + k * P + j}" for j in range(P)] for k in range(G)]
    i += G * P
    return dict(pairs=sum(pairs, []), ptrs=sum(ptrs, []), tmp=tmp, acc=acc, save=save, retries=retries,
                tag=f"${i}", spin=f"${i + P}")


@triton.constexpr_function
def _poll_asm(G, P, SCOPE, MAX_RETRIES):
    """The poll asm of one thread holding ``P`` pairs of each of ``G`` tensors.

    All loads issue before one ``vmcnt`` wait. While any lane's tag differs, the wave loads again only the pairs
    whose tag differs. The wave traps after ``MAX_RETRIES`` retries. A wave whose ``spin`` flag is zero skips the
    loop. Branch on SCC, not VCCZ: the hardware does not interlock a VALU write of VCC with s_cbranch_vccz.
    """
    o = _poll_operands(G, P)
    cache = _POLL_CACHE[SCOPE]
    pairs, ptrs, tmp, acc, retries, save, tag, spin = (o[k] for k in ("pairs", "ptrs", "tmp", "acc", "retries",
                                                                      "save", "tag", "spin"))
    lines = [
        f"v_cmp_ne_u32 vcc, 0, {spin}",
        "s_cmp_eq_u64 vcc, 0",
        "s_cbranch_scc1 2f",
        f"s_mov_b32 {retries}, 0",
    ]
    lines += [f"global_load_dwordx2 {p}, {a}, off {cache}" for p, a in zip(pairs, ptrs)]
    lines += ["1:", "s_waitcnt vmcnt(0)", f"s_mov_b64 {acc}, 0"]
    for p in pairs:
        lines += [
            f"v_lshrrev_b64 {tmp}, 32, {p}",
            f"v_cmp_ne_u64 vcc, {tag}, {tmp}",
            f"s_or_b64 {acc}, {acc}, vcc",
        ]
    lines += [f"s_cmp_eq_u64 {acc}, 0", "s_cbranch_scc1 2f"]
    lines += [
        f"s_add_u32 {retries}, {retries}, 1",
        f"s_cmp_gt_u32 {retries}, {MAX_RETRIES}",
        "s_cbranch_scc1 3f",
        "s_sleep 1",
        f"s_mov_b64 {save}, exec",
    ]
    for p, a in zip(pairs, ptrs):
        lines += [
            f"v_lshrrev_b64 {tmp}, 32, {p}",
            f"v_cmp_ne_u64 vcc, {tag}, {tmp}",
            f"s_and_b64 exec, {save}, vcc",
            f"global_load_dwordx2 {p}, {a}, off {cache}",
            f"s_mov_b64 exec, {save}",
        ]
    lines += ["s_branch 1b", "3:", "s_trap 2", "2:"]
    return "\n".join(lines)


@triton.constexpr_function
def _poll_constraints(G, P):
    G, P = int(G), int(P)
    if P == 1:
        outs = ["=&v"] * G + ["=&v", "=&s", "=&s", "=&s"]
        ins = ["v"] * G + ["v", "v"]
    else:
        outs = ["=&v"] * (G * P) + ["=&v"] * P + ["=&s"] * P + ["=&s"] * P
        ins = ["v"] * (G * P) + ["v"] * P + ["v"] * P
    return ",".join(outs + ins) + ",~{vcc},~{scc}"


@triton.constexpr_function
def _poll_dtypes(G, P):
    return (tl.int64, ) * int(G) + ((tl.int64, tl.int64, tl.int64, tl.int32) if int(P) == 1 else
                                    (tl.int64, tl.int64, tl.int32))


@triton.constexpr_function
def _pairs_per_thread(numel, num_warps):
    return max(1, numel // (64 * num_warps))


@triton.jit
def _poll_group(ptrs, tag, spin, SCOPE: tl.constexpr, MAX_RETRIES: tl.constexpr, PACK: tl.constexpr = None):
    """Spin until every pair at the pointer tensors ``ptrs`` (a tuple of 1 to 4 tensors of one shape, in one layout)
    carries ``tag``, in one round trip; return the tuple of their pairs. Each thread must hold ``numel / (64 *
    num_warps)`` distinct pairs of each tensor (the asm packs that many), unless ``PACK`` gives the registers a thread
    holds of each tensor (``_tlx.regs_per_thread`` of its layout: a layout that replicates elements across threads
    holds more): an asm instance packs ``P`` registers and ``tl.inline_asm_elementwise`` emits one instance, so one
    sequential round trip, per ``P`` registers. Waves whose ``spin`` is zero skip the loop."""
    tl.static_assert(SCOPE == "agent" or SCOPE == "system", "scope: agent or system")
    G: tl.constexpr = len(ptrs)
    P: tl.constexpr = _pairs_per_thread(ptrs[0].numel, tlx.num_warps()) if PACK is None else PACK
    # Compare with the zero-extended tag: a sign-extended tag never matches once the tag wraps past bit 31.
    tag64 = tag.to(tl.int64) & 0xFFFFFFFF
    args = ptrs + (tag64 + tl.zeros(ptrs[0].shape, tl.int64), spin + tl.zeros(ptrs[0].shape, tl.int32))
    out = asm_multi(_poll_asm(G, P, SCOPE, MAX_RETRIES), _poll_constraints(G, P), args, dtype=_poll_dtypes(G, P), is_pure=False,
                    pack=P)
    pairs = ()
    for k in tl.static_range(G):
        pairs += (out[k], )
    return pairs


@triton.jit
def _poll_group_pinned(ptrs, tag, spin, SCOPE: tl.constexpr, MAX_RETRIES: tl.constexpr, LAYOUT: tl.constexpr):
    """:func:`_poll_group` with every operand pinned to ``LAYOUT`` (a Gluon ``G`` or a linear layout) and the asm
    packing the layout's registers per thread: a poll of index tensors in a replicated layout (every wave polls its
    own copy), which the numel rule would mis-pack. Returns the tuple of pairs, pinned."""
    tl.static_assert(SCOPE == "agent" or SCOPE == "system", "scope: agent or system")
    G: tl.constexpr = len(ptrs)
    shape: tl.constexpr = ptrs[0].shape
    P: tl.constexpr = elems(LAYOUT, shape)
    tag64 = tag.to(tl.int64) & 0xFFFFFFFF
    args = ()
    for k in tl.static_range(G):
        args += (pin(ptrs[k], LAYOUT), )
    args += (pin(tag64 + tl.zeros(shape, tl.int64), LAYOUT), pin(spin + tl.zeros(shape, tl.int32), LAYOUT))
    out = asm_multi(_poll_asm(G, P, SCOPE, MAX_RETRIES), _poll_constraints(G, P), args, dtype=_poll_dtypes(G, P), is_pure=False,
                    pack=P)
    pairs = ()
    for k in tl.static_range(G):
        pairs += (pin(out[k], LAYOUT), )
    return pairs


@triton.jit
def _poll_n(ptrs, tag, spin, SCOPE: tl.constexpr, MAX_RETRIES: tl.constexpr, LAYOUT: tl.constexpr = None):
    """:func:`_poll_group` of one pointer tensor (:func:`_poll_group_pinned` if ``LAYOUT``); returns its pairs."""
    if LAYOUT is None:
        return _poll_group((ptrs, ), tag, spin, SCOPE, MAX_RETRIES)[0]
    else:
        return _poll_group_pinned((ptrs, ), tag, spin, SCOPE, MAX_RETRIES, LAYOUT)[0]


@triton.constexpr_function
def _joins(group_len, a, b):
    """Whether a tensor of shape ``b`` joins the round trip of a group of ``group_len`` tensors of shape ``a``."""
    return group_len < 4 and [int(x) for x in a] == [int(x) for x in b]


@triton.jit
def _poll_many(ptrs, tag, spin, SCOPE: tl.constexpr, MAX_RETRIES: tl.constexpr, PACKS: tl.constexpr = None):
    """The pairs of every pointer tensor of ``ptrs`` (a tuple). Each run of up to four consecutive tensors of one
    shape (pinned to one layout) is one asm, one round trip. ``tl.inline_asm_elementwise`` needs one shape for all of
    its operands, so tensors of different shapes poll in separate round trips, in order. ``PACKS`` (optional): each
    tensor's registers per thread, see :func:`_poll_group`."""
    pairs = ()
    group = (ptrs[0], )
    for k in tl.static_range(1, len(ptrs)):
        if _joins(len(group), group[0].shape, ptrs[k].shape):
            group += (ptrs[k], )
        else:
            pairs += _poll_group(group, tag, spin, SCOPE, MAX_RETRIES, _pack_of(PACKS, k - len(group)))
            group = (ptrs[k], )
    pairs += _poll_group(group, tag, spin, SCOPE, MAX_RETRIES, _pack_of(PACKS, len(ptrs) - len(group)))
    return pairs


@triton.constexpr_function
def _pack_of(packs, k):
    return None if packs is None else packs[k]


@triton.jit
def _payload(pairs):
    return (pairs & 0xFFFFFFFF).to(tl.int32)


@triton.jit
def poll(scratch, offsets, tag, MAX_RETRIES: tl.constexpr = DEFAULT_RETRIES):
    """Spin until every pair at ``offsets`` carries ``tag``. Return the ``int32`` payloads in ``offsets``'s layout."""
    return _payload(_poll_n(scratch + offsets, tag, 1, "agent", MAX_RETRIES))


@triton.jit
def poll_waves(scratch, offsets, tag, spin, MAX_RETRIES: tl.constexpr = DEFAULT_RETRIES):
    """:func:`poll` by the waves whose ``spin`` (one value per thread, in ``lane_layout``) is non-zero. The other
    waves skip the loop, and their payloads are undefined."""
    return _payload(_poll_n(scratch + offsets, tag, spin, "agent", MAX_RETRIES))


@triton.jit
def poll_many(scratch, offsets, tag, MAX_RETRIES: tl.constexpr = DEFAULT_RETRIES):
    """:func:`poll` of a tuple of index tensors: one round trip per run of up to four tensors of one shape (pin
    them to one layout), see :func:`_poll_many`. Returns the tuple of their payloads."""
    ptrs = ()
    for k in tl.static_range(len(offsets)):
        ptrs += (scratch + offsets[k], )
    pairs = _poll_many(ptrs, tag, 1, "agent", MAX_RETRIES)
    payloads = ()
    for k in tl.static_range(len(offsets)):
        payloads += (_payload(pairs[k]), )
    return payloads


@triton.jit
def pre_poll(scratch, hints, tag, MAX_RETRIES: tl.constexpr = DEFAULT_RETRIES):
    """Wave 0 spins on ``hints`` (one pair per producer, in ``lane_layout``), then the CTA waits at a barrier. A
    throttle only: :func:`poll` still checks every payload pair afterwards. Every thread must call it."""
    _pre_poll(scratch + hints, tag, "agent", MAX_RETRIES)


@triton.jit
def _pre_poll(ptrs, tag, SCOPE: tl.constexpr, MAX_RETRIES: tl.constexpr):
    spin = (lanes() < 64).to(tl.int32)
    _poll_n(ptrs, tag, spin, SCOPE, MAX_RETRIES)
    barrier()


@triton.constexpr_function
def _peer_layout(world, num_warps):
    return blocked([world], [64], [num_warps], [0])


@aggregate
class Peers:
    """A rank's view of the other ranks of a plan of ``world`` > 1.

    The mailbox buffer sits on a symmetric heap, so a region has the same offset on every rank. ``deltas`` holds, for
    every rank, its heap base minus this rank's (read once a launch), so a put to another rank needs no load.
    ``parity`` (0 or 1) selects this launch's copy of every peer region: it must alternate from launch to launch.
    """

    deltas: tl.tensor
    rank: tl.constexpr
    parity: tl.tensor

    @triton.constexpr_function
    def __init__(self, deltas, rank, parity):
        self.deltas = deltas
        self.rank = tl.constexpr(rank)
        self.parity = parity

    @triton.jit
    def _delta(self, peer):
        W: tl.constexpr = self.deltas.shape[0]
        i = pin(tl.arange(0, W), _peer_layout(W, tlx.num_warps()))
        return tl.sum(tl.where(i == peer, self.deltas, 0), axis=0)

    @triton.jit
    def translate(self, ptrs, peer):
        """``ptrs`` (on this rank's heap) as seen on rank ``peer``'s heap."""
        return (ptrs.to(tl.int64) + self._delta(peer)).to(ptrs.dtype)

    @triton.jit
    def translate_lanes(self, ptrs, peers):
        """``ptrs`` (on this rank's heap), each as seen on the rank in ``peers`` (a tensor like ``ptrs``; values past
        the group map to the last rank)."""
        W: tl.constexpr = self.deltas.shape[0]
        delta = tl.zeros(ptrs.shape, tl.int64)
        for p in tl.static_range(W):
            delta = where_in_layout(tl.minimum(peers, W - 1) == p, self._delta(p), delta)
        return (ptrs.to(tl.int64) + delta).to(ptrs.dtype)


@triton.jit
def load_peers(bases, rank: tl.constexpr, parity, WORLD: tl.constexpr):
    """:class:`Peers` from the ``int64 [WORLD]`` heap bases of the group."""
    # Every thread holds all WORLD bases, loaded as scalars. The buffer-op conversion would turn a tensor load of the
    # bases into per-lane buffer loads, the translated pointers would then live in VGPRs, and every buffer store to a
    # peer would need a readfirstlane loop over the lanes' bases. The scalar loads keep the deltas, and the translated
    # bases, in SGPRs.
    i = pin(tl.arange(0, WORLD), _peer_layout(WORLD, tlx.num_warps()))
    b = tl.zeros([WORLD], tl.int64)
    for k in tl.static_range(WORLD):
        b = where_in_layout(i == k, tl.load(bases + k), b)
    return Peers(b - tl.load(bases + rank), rank, parity)


@triton.constexpr_function
def _scope(plan, region):
    return "system" if plan.plan.is_peer(region) else "agent"


@triton.constexpr_function
def _scopes(plan, regions):
    """A poll of several tensors that includes a peer region is system scope for every tensor."""
    return "system" if any(plan.plan.is_peer(region) for region in regions) else "agent"


@triton.constexpr_function
def _put_scope(plan, region):
    return "sys" if plan.plan.is_peer(region) else "gpu"


# ``plan`` below is a ``PlanKey`` (see plan.py).
@aggregate
class Mailbox:
    """A launch's mailbox buffer, tag and plan, and its view of the other ranks.

    A caller addresses a region by name, with pair indices relative to the region's row 0. :meth:`row` gives the
    view of another row, so a stage written for one row serves any row through that view.
    """

    scratch: tl.tensor
    tag: tl.tensor
    plan: tl.constexpr
    peers: Peers | tl.constexpr
    max_retries: tl.constexpr

    @triton.constexpr_function
    def __init__(self, scratch, tag, plan, peers, max_retries):
        self.scratch = scratch
        self.tag = tag
        self.plan = tl.constexpr(plan)
        self.max_retries = tl.constexpr(max_retries)
        self.peers = tl.constexpr(None) if peers is None else peers

    @triton.jit
    def row_offset(self, row):
        """Pair offset of row ``row``'s copy of every region. Rows past the launch's rows map to its last row, which
        a poll may read. A put must mask them."""
        return tl.minimum(row, schedule.rows(self.plan) - 1) * schedule.row_pairs(self.plan)

    @triton.jit
    def row(self, row):
        """This mailbox as seen by row ``row``: every region index addresses that row's copy of the region."""
        return Mailbox(self.scratch + row * schedule.row_pairs(self.plan), self.tag, self.plan, self.peers, self.max_retries)

    @triton.jit
    def _base(self, region: tl.constexpr):
        """Pair offset of ``region`` in this launch: its copy by parity for a peer region."""
        if schedule.is_peer(self.plan, region):
            return schedule.region(self.plan, region) + self.peers.parity * schedule.peer_copy(self.plan, region)
        else:
            return schedule.region(self.plan, region)

    @triton.jit
    def put(self, region: tl.constexpr, index, payload, mask=None):
        """Publish ``payload`` at ``index`` of this rank's copy of ``region``."""
        _put(self.scratch + self._base(region) + index, payload, self.tag, mask, _put_scope(self.plan, region))

    @triton.jit
    def put_pinned(self, region: tl.constexpr, index, payload, LAYOUT: tl.constexpr, mask=None):
        """:meth:`put` of ``index`` / ``payload`` that are in layout ``LAYOUT``, stored in that layout (see
        ``_put_pinned``): a put of a value in the layout a reduction left it in."""
        _put_pinned(self.scratch + self._base(region) + index, payload, self.tag, mask, _put_scope(self.plan, region),
                    LAYOUT)

    @triton.jit
    def put_peer(self, region: tl.constexpr, peer, index, payload, mask=None):
        """Publish ``payload`` at ``index`` of rank ``peer``'s copy of peer region ``region`` (a system-scope store;
        ``peer`` may be this rank)."""
        tl.static_assert(schedule.is_peer(self.plan, region), "put_peer needs a peer region")
        ptrs = self.peers.translate(self.scratch + self._base(region) + index, peer)
        _put(ptrs, payload, self.tag, mask, "sys")

    @triton.jit
    def put_peer_pinned(self, region: tl.constexpr, peer, index, payload, LAYOUT: tl.constexpr, mask=None):
        """:meth:`put_peer` stored in layout ``LAYOUT`` (see :meth:`put_pinned`)."""
        tl.static_assert(schedule.is_peer(self.plan, region), "put_peer needs a peer region")
        ptrs = self.peers.translate(self.scratch + self._base(region) + index, peer)
        _put_pinned(ptrs, payload, self.tag, mask, "sys", LAYOUT)

    @triton.jit
    def _words(self, region: tl.constexpr):
        """``int32`` base pointer of ``region``'s 32-bit words (a region of ``n`` pairs holds ``2 n`` words)."""
        return (self.scratch + self._base(region)).to(tl.pointer_type(tl.int32), bitcast=True)

    @triton.jit
    def store_words(self, region: tl.constexpr, index, values, mask=None):
        """Store 32-bit ``values`` at word ``index`` of ``region`` without tags, as write-through vector buffer stores
        (``sc0 sc1``), for a producer that publishes many values and one flag (:meth:`raise_flag`)."""
        tl.static_assert(not schedule.is_peer(self.plan, region), "store_words is local: use store_words_peer")
        tlx.buffer_store(values.to(tl.int32, bitcast=True), self._words(region), index, mask=mask, cache=".wt")

    @triton.jit
    def raise_flag(self, region: tl.constexpr, index):
        """Publish the CTA's earlier :meth:`store_words` with the flag pair ``index`` of ``region``: every wave waits
        for its stores to land (on gfx9 ``vmcnt`` counts stores), the CTA meets at a barrier, then one thread puts
        the pair."""
        asm_void("s_waitcnt vmcnt(0)")
        barrier()
        i = lanes()
        _put(self.scratch + self._base(region) + index + i * 0, tl.full(i.shape, 1, tl.int32), self.tag, i == 0,
             "gpu")

    @triton.jit
    def store_words_peer(self, region: tl.constexpr, peer, index, values):
        """:meth:`store_words` into rank ``peer``'s copy of peer region ``region`` (``peer`` may be this rank),
        published with :meth:`raise_flag_peers`. The write-through stores cross the links to the peer's memory;
        ``vmcnt`` counts them until they land there."""
        tl.static_assert(schedule.is_peer(self.plan, region), "store_words_peer needs a peer region")
        base = self.peers.translate(self._words(region), peer)
        tlx.buffer_store(values.to(tl.int32, bitcast=True), base, index, cache=".wt")

    @triton.jit
    def raise_flag_peers(self, region: tl.constexpr, index):
        """Publish the CTA's earlier :meth:`store_words_peer` with the flag pair ``index`` of every rank's copy of
        peer region ``region``: every wave waits for its stores to land, the CTA meets at a barrier, then thread
        ``p`` puts rank ``p``'s flag at system scope."""
        tl.static_assert(schedule.is_peer(self.plan, region), "raise_flag_peers needs a peer region")
        asm_void("s_waitcnt vmcnt(0)")
        barrier()
        W: tl.constexpr = schedule.world(self.plan)
        i = lanes()
        ptrs = self.peers.translate_lanes(self.scratch + self._base(region) + index + i * 0, i)
        _put(ptrs, tl.full(i.shape, 1, tl.int32), self.tag, i < W, "sys")

    @triton.jit
    def load_words(self, region: tl.constexpr, index):
        """Load the 32-bit words at ``index`` of ``region`` (int32) that a producer published with
        :meth:`raise_flag`, past the caches (``sc0 sc1``). Call it after the CTA polled the flags and met at a
        barrier."""
        return tlx.buffer_load(self._words(region), index, cache=".cv")

    @triton.jit
    def load_words_masked(self, region: tl.constexpr, index, mask):
        """:meth:`load_words` of the words where ``mask`` holds (0 elsewhere, no load)."""
        return tlx.buffer_load(self._words(region), index, mask=mask, other=0, cache=".cv")

    @triton.jit
    def poll(self, region: tl.constexpr, index):
        """A poll of a peer region is system scope (``sc0 sc1``)."""
        return _payload(_poll_n(self.scratch + self._base(region) + index, self.tag, 1, _scope(self.plan, region), self.max_retries))

    @triton.jit
    def poll_pinned(self, region: tl.constexpr, index, LAYOUT: tl.constexpr):
        """:meth:`poll` of ``index`` in layout ``LAYOUT`` (see ``_poll_n``): a poll of a replicated index tensor,
        every thread polling the pairs its registers hold."""
        return _payload(_poll_n(self.scratch + self._base(region) + index, self.tag, 1, _scope(self.plan, region),
                                self.max_retries, LAYOUT))

    @triton.jit
    def poll_waves(self, region: tl.constexpr, index, spin):
        return _payload(_poll_n(self.scratch + self._base(region) + index, self.tag, spin,
                                _scope(self.plan, region), self.max_retries))

    @triton.jit
    def poll_many(self, regions: tl.constexpr, indices, PACKS: tl.constexpr = None):
        """Poll ``indices[k]`` (pairs from region ``regions[k]``'s row 0) for every ``k``, in the round trips of
        :func:`_poll_many` (``PACKS``: each tensor's registers per thread, if its layout replicates). Returns the
        tuple of payloads. A poll that includes a peer region is system scope for every tensor (``_scopes``)."""
        return self.poll_many_waves(regions, indices, 1, PACKS)

    @triton.jit
    def poll_scoped(self, region: tl.constexpr, index, SCOPE: tl.constexpr, LAYOUT: tl.constexpr = None):
        """:meth:`poll` (pinned to ``LAYOUT`` if given) at scope ``SCOPE``: one tensor of a group of polls whose
        regions mix peer and local ones (system scope for all, ``_scopes``) but whose index tensors have different
        layouts."""
        return _payload(_poll_n(self.scratch + self._base(region) + index, self.tag, 1, SCOPE, self.max_retries, LAYOUT))

    @triton.jit
    def poll_group(self, regions: tl.constexpr, indices, LAYOUT: tl.constexpr):
        """:meth:`poll_many` of index tensors of one shape and layout ``LAYOUT``, in one round trip (system scope if
        any region is a peer region). Returns the tuple of payloads."""
        ptrs = ()
        for k in tl.static_range(len(regions)):
            ptrs += (self.scratch + self._base(regions[k]) + indices[k], )
        pairs = _poll_group_pinned(ptrs, self.tag, 1, _scopes(self.plan, regions), self.max_retries, LAYOUT)
        payloads = ()
        for k in tl.static_range(len(regions)):
            payloads += (_payload(pairs[k]), )
        return payloads

    @triton.jit
    def poll_many_pinned(self, regions: tl.constexpr, indices, LAYOUT: tl.constexpr):
        """:meth:`poll_many` of index tensors in layout ``LAYOUT`` (see :meth:`poll_pinned`)."""
        SCOPE: tl.constexpr = _scopes(self.plan, regions)
        payloads = ()
        for k in tl.static_range(len(regions)):
            payloads += (_payload(
                _poll_n(self.scratch + self._base(regions[k]) + indices[k], self.tag, 1, SCOPE, self.max_retries, LAYOUT)), )
        return payloads

    @triton.jit
    def poll_many_waves(self, regions: tl.constexpr, indices, spin, PACKS: tl.constexpr = None):
        ptrs = ()
        for k in tl.static_range(len(regions)):
            ptrs += (self.scratch + self._base(regions[k]) + indices[k], )
        pairs = _poll_many(ptrs, self.tag, spin, _scopes(self.plan, regions), self.max_retries, PACKS)
        payloads = ()
        for k in tl.static_range(len(regions)):
            payloads += (_payload(pairs[k]), )
        return payloads

    @triton.jit
    def pairs(self, region: tl.constexpr, index):
        """Mailbox pair offsets of pairs ``index`` of ``region``, for :meth:`poll_pairs`."""
        return index + self._base(region)

    @triton.jit
    def poll_pairs(self, offsets):
        """Poll a tuple of tensors of :meth:`pairs` offsets."""
        return poll_many(self.scratch, offsets, self.tag, self.max_retries)

    @triton.jit
    def pre_poll(self, region: tl.constexpr, hints):
        """:func:`pre_poll` of ``region``'s ``hints``: system scope for a peer region."""
        _pre_poll(self.scratch + self._base(region) + hints, self.tag, _scope(self.plan, region), self.max_retries)

    @triton.jit
    def pre_poll_spread(self, region: tl.constexpr, N: tl.constexpr):
        """:meth:`pre_poll` on up to 64 of a region's first ``N`` pairs, spread evenly."""
        i = lanes()
        self.pre_poll(region, tl.minimum(i * N // 64, N - 1))
