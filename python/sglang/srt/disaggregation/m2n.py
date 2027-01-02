"""In-place resharding of weights between two parallel layouts, in GPU memory, by the ranks that hold them.

One layer's tensors as every rank holds them under layout A become what every rank must hold under layout B (e.g.
expert-parallel: a rank has some experts whole; tensor-parallel: a rank has a slice of every expert). This is the
M-to-N layout redistribution of NCCL M2N (https://arxiv.org/abs/2610.07516) for the case that collective leaves out:
the source ranks and the destination ranks are the same processes and there is no room for a second copy.

  - Room. A layer is written into a free slot, never over its own source, and the slot it leaves is the next layer's
    free slot (the spare slot of Moebius, https://arxiv.org/abs/2606.26607). So a move that stops between two layers
    is undone by moving the finished layers back; nothing has to be fetched from anywhere.
  - Where bytes are. Engines tile-shuffle and pad quantized weights after loading, differently for each layout, so
    "rank r holds rows a..b" says nothing about addresses. `probe` and `decode` find where every loaded byte ends up
    by running the engine's own post-load step once on a pattern; no kernel's layout is written down here.
  - Going together. Every rank runs `shift` at the same time. A rank that cannot do its part of a layer still takes
    its turns in that layer's exchange, so that no peer waits for it, and after every layer all ranks say whether
    they managed: a layer counts as moved on every rank or on none.
  - The link. `swap` is torch.distributed's batched send/receive on the process group it is given.
    TODO: one pair of ranks at a time over the group's backend; write peers' memory directly (IPC handles or
    RDMA) if this step turns out to be what a switch waits for.

Not here: source and destination ranks that are different processes (a layer leaving for another engine); and a rank
that dies or a link that breaks during a move (the peers wait on the group, as they would in any collective).
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

Dims = List[
    List[Tuple[int, int]]
]  # per dimension: the intervals of the global index a rank holds, in its local order
Box = Tuple[Tuple[int, int], ...]  # one interval of the global index per dimension
DIGITS = 4  # probe: units 0..3 carry the four bytes of a byte's index, unit 4 the tensor's tag, the rest random bytes


@dataclass
class Part:
    """One global tensor as the ranks hold it under one layout. Dimension 0 counts units (experts; 1 for a tensor
    that has none): the post-load step may rearrange bytes inside a unit, never across units."""

    dims: List[Dims]  # per rank
    esize: int  # bytes of an element
    # on this rank, in a layer's memory:
    off: int = 0  # first byte of unit 0
    stride: int = 0  # bytes a unit takes
    where: Optional[torch.Tensor] = (
        None  # byte of a unit as loaded -> byte of the unit as served (None: the same)
    )
    pad_at: Optional[torch.Tensor] = (
        None  # bytes of a served unit that no loaded byte goes to,
    )
    pad_val: Optional[torch.Tensor] = None  # and what the post-load step puts there
    plans: Dict = field(
        default_factory=dict, repr=False, compare=False
    )  # _split's results with this part as destination


def shard(n: int, parts: int, rank: int, halves: int = 1) -> List[Tuple[int, int]]:
    """What `rank` of `parts` holds of a dimension of n made of `halves` equal runs, each run shared out evenly
    (halves=2: the rows of a merged gate/up projection)."""
    run = n // halves
    piece = run // parts
    if piece * parts * halves != n:
        raise ValueError(
            f"a dimension of {n} is not {halves} runs of {parts} equal pieces"
        )
    return [
        (h * run + rank * piece, h * run + (rank + 1) * piece) for h in range(halves)
    ]


def size(dims: Dims) -> List[int]:
    return [sum(b - a for a, b in held) for held in dims]


# ------------------------------------------------------------------------------------------------ who sends what
def _inter(a: Box, b: Box) -> Optional[Box]:
    out = tuple((max(x[0], y[0]), min(x[1], y[1])) for x, y in zip(a, b))
    return out if all(lo < hi for lo, hi in out) else None


def _minus(a: Box, b: Box) -> List[Box]:
    """a without b, as boxes."""
    if _inter(a, b) is None:
        return [a]
    out, rest = [], list(a)
    for k, ((lo, hi), (blo, bhi)) in enumerate(zip(a, b)):
        if lo < blo:
            out.append(tuple(rest[:k] + [(lo, blo)] + rest[k + 1 :]))
        if bhi < hi:
            out.append(tuple(rest[:k] + [(bhi, hi)] + rest[k + 1 :]))
        rest[k] = (max(lo, blo), min(hi, bhi))
    return out


def _split(src: Part, dst: Part, d: int) -> Tuple[List[List[Box]], List[Box]]:
    """What every source rank sends rank d of one tensor, and what no source has. Each element rank d needs has
    one sender: rank d itself if it holds the element under the old layout, else the lowest rank that does (a tensor
    every rank holds whole, or a shared expert of which every expert-parallel rank keeps a copy, stays where it is)."""
    kept = dst.plans.get((id(src), d))
    if kept is not None and kept[0] is src:
        return kept[1], kept[2]
    m = len(src.dims)
    need: List[Box] = list(itertools.product(*dst.dims[d]))
    sent: List[List[Box]] = [[] for _ in range(m)]
    for r in [d % m] + [r for r in range(m) if r != d % m]:
        have = list(itertools.product(*src.dims[r]))
        sent[r] = [
            x for a in need for b in have for x in [_inter(a, b)] if x is not None
        ]
        for b in have:
            need = [piece for a in need for piece in _minus(a, b)]
    dst.plans[(id(src), d)] = (src, sent, need)
    return sent, need


def plan(src: Part, dst: Part, s: int, d: int) -> List[Box]:
    """What rank s sends rank d of one tensor: boxes of the global index, in an order both ranks derive alike."""
    return _split(src, dst, d)[0][s]


def _volume(box: Box) -> int:
    out = 1
    for lo, hi in box:
        out *= hi - lo
    return out


def nbytes(src: Dict[str, Part], dst: Dict[str, Part], s: int, d: int) -> int:
    return sum(
        dst[name].esize * _volume(box)
        for name in dst
        for box in plan(src[name], dst[name], s, d)
    )


def check(src: Dict[str, Part], dst: Dict[str, Part]) -> None:
    """The two layouts hold the same tensors, and the source ranks hold between them everything a destination rank
    needs. (That the parts are described right is not checked here: a checksum of the result is.)"""
    if set(src) != set(dst):
        raise ValueError(
            f"the layouts hold different tensors: {sorted(set(src) ^ set(dst))}"
        )
    for name in dst:
        a, b = src[name], dst[name]
        if a.esize != b.esize or len(a.dims[0]) != len(b.dims[0]):
            raise ValueError(
                f"{name}: the layouts disagree on its element size or its dimensions"
            )
        for d in range(len(b.dims)):
            missing = _split(a, b, d)[1]
            if missing:
                raise ValueError(
                    f"{name}: no source rank holds {missing[:2]} that rank {d} needs under the new layout"
                )


# ------------------------------------------------------------------------------------------ one pair of ranks, one layer
def _at(held: List[Tuple[int, int]], g: int) -> int:
    """Where global index g is in a rank's local order."""
    pos = 0
    for a, b in held:
        if a <= g < b:
            return pos + g - a
        pos += b - a
    raise ValueError(f"{g} is not held")


def _cols(box: Box, dims: Dims, part: Part, device) -> torch.Tensor:
    """The bytes of a served unit that hold the box's elements, row-major over the box (so the same order at the
    source and at the destination)."""
    idx = torch.zeros(1, dtype=torch.long, device=device)
    for (lo, hi), held, n in zip(box[1:], dims[1:], size(dims)[1:]):
        start = _at(held, lo)
        idx = (
            idx[:, None] * n + torch.arange(start, start + hi - lo, device=device)
        ).reshape(-1)
    if part.esize > 1:
        idx = (
            idx[:, None] * part.esize + torch.arange(part.esize, device=device)
        ).reshape(-1)
    return idx if part.where is None else part.where[idx].long()


def _units(part: Part, mem: torch.Tensor, rank: int) -> torch.Tensor:
    n = size(part.dims[rank])[0]
    return mem[part.off : part.off + n * part.stride].view(n, part.stride)


def pack(
    src: Dict[str, Part], dst: Dict[str, Part], me: int, peer: int, mem: torch.Tensor
) -> torch.Tensor:
    """What `peer` needs of this rank's layer, gathered into one buffer."""
    out = torch.empty(nbytes(src, dst, me, peer), dtype=torch.uint8, device=mem.device)
    at = 0
    for name in sorted(dst):
        part, units = src[name], _units(src[name], mem, me)
        for box in plan(part, dst[name], me, peer):
            cols = _cols(box, part.dims[me], part, mem.device)
            first, n = _at(part.dims[me][0], box[0][0]), box[0][1] - box[0][0]
            out[at : at + n * cols.numel()] = (
                units[first : first + n].index_select(1, cols).reshape(-1)
            )
            at += n * cols.numel()
    return out


def unpack(
    src: Dict[str, Part],
    dst: Dict[str, Part],
    peer: int,
    me: int,
    mem: torch.Tensor,
    got: torch.Tensor,
) -> None:
    """What `peer` packed for this rank, put where the new layout serves it from."""
    at = 0
    for name in sorted(dst):
        part, units = dst[name], _units(dst[name], mem, me)
        for box in plan(src[name], part, peer, me):
            cols = _cols(box, part.dims[me], part, mem.device)
            first, n = _at(part.dims[me][0], box[0][0]), box[0][1] - box[0][0]
            units[first : first + n].index_copy_(
                1, cols, got[at : at + n * cols.numel()].view(n, -1)
            )
            at += n * cols.numel()


def swap(
    group, ranks: List[int], host_group=None, host_only: bool = False
) -> Callable[[int, torch.Tensor, int], torch.Tensor]:
    """-> swap(peer, out, n_in): send `out` to a rank of the group and receive n_in bytes from it, both at once, so
    that neither side waits for the other to start. `ranks`: the group's ranks as torch.distributed numbers them.
    host_group: the same ranks over host memory (gloo). If the device group's backend cannot exchange point to
    point at all, the first exchange raises on every rank alike, before anything is sent, and every rank goes on
    over host memory (slower: the bytes leave the GPU and come back). host_only: over host memory from the start.
    swap(..., into=buffer) receives into that buffer instead of a new one."""
    import torch.distributed as dist

    link = {"host": host_only, "proven": False}

    def exchange(g, peer: int, out: torch.Tensor, got: torch.Tensor) -> None:
        ops = []
        if out.numel():
            ops.append(dist.P2POp(dist.isend, out, ranks[peer], g))
        if got.numel():
            ops.append(dist.P2POp(dist.irecv, got, ranks[peer], g))
        if ops:
            for req in dist.batch_isend_irecv(ops):
                req.wait()
            if out.is_cuda:
                # wait() only queues the wait on the GPU. Left at that, the CPU runs layers ahead and the buffers of
                # every exchange it has issued stay held until the GPU gets there: up to 1.75 times a rank's weights.
                torch.cuda.synchronize(out.device)

    def run(
        peer: int, out: torch.Tensor, n_in: int, into: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if not link["host"]:
            got = (
                torch.empty(n_in, dtype=torch.uint8, device=out.device)
                if into is None
                else into
            )
            try:
                exchange(group, peer, out, got)
                if not link["proven"]:
                    link["proven"] = True
                    logger.info("m2n: the ranks exchange over the device group")
                return got
            except Exception:
                if link["proven"] or host_group is None:
                    raise  # it worked before: this is a broken link, not a backend without the operation
                logger.exception(
                    "m2n: the device group cannot exchange point to point; going on over host memory"
                )
                link["host"] = True
        got = torch.empty(n_in, dtype=torch.uint8, device="cpu")
        exchange(host_group, peer, out.cpu(), got)
        return got.to(out.device) if into is None else into.copy_(got)

    return run


def move(
    src: Dict[str, Part],
    dst: Dict[str, Part],
    me: int,
    n: int,
    src_mem: torch.Tensor,
    dst_mem: torch.Tensor,
    swap,
) -> bool:
    """One layer, on this rank; every rank of the group runs it at the same time. In round k rank i deals with rank
    (k - i) mod n: over n rounds every pair meets once, and a rank meets itself once (what it keeps).
    -> whether this rank did its part. One that could not (out of memory while gathering or for what it takes, say)
    still sends bytes of the size its peers expect and takes what they send, with no memory of its own: a peer left
    waiting would hang the whole group."""
    ok = True
    for k in range(n):
        peer = (k - me) % n
        n_in = nbytes(src, dst, peer, me)
        out = got = None
        if ok:
            try:
                out = pack(src, dst, me, peer, src_mem)
            except Exception:
                logger.exception(
                    "m2n: rank %d could not gather layer bytes for rank %d", me, peer
                )
                ok = False
        if out is not None:
            try:
                got = out if peer == me else swap(peer, out, n_in)
            except torch.OutOfMemoryError:
                logger.exception(
                    "m2n: rank %d has no memory to take the layer bytes of rank %d",
                    me,
                    peer,
                )
                ok = False
            except Exception:
                logger.exception(
                    "m2n: rank %d could not exchange layer bytes with rank %d", me, peer
                )
                ok = False
                continue  # the exchange broke on the way: another try would send what the peer no longer expects
        if got is None:
            if peer != me:
                # What it sends is not used (no rank counts the layer as moved); what it takes lands in the free slot.
                try:
                    swap(
                        peer,
                        src_mem[: nbytes(src, dst, me, peer)],
                        n_in,
                        into=dst_mem[:n_in],
                    )
                except Exception:
                    logger.exception(
                        "m2n: rank %d could not exchange layer bytes with rank %d",
                        me,
                        peer,
                    )
            continue
        try:
            unpack(src, dst, peer, me, dst_mem, got)
        except Exception:
            logger.exception(
                "m2n: rank %d could not place the layer bytes of rank %d", me, peer
            )
            ok = False
    if ok:
        for part in dst.values():
            if part.pad_at is not None and part.pad_at.numel():
                units = _units(part, dst_mem, me)
                units.index_copy_(
                    1, part.pad_at, part.pad_val.unsqueeze(0).expand(units.shape[0], -1)
                )
    return ok


def shift(
    layers: Iterable[int],
    up: bool,
    src: Sequence[Dict[str, Part]],
    dst: Sequence[Dict[str, Part]],
    me: int,
    n: int,
    slots: List[torch.Tensor],
    swap,
    done: List[int],
    agree: Callable[[bool], bool] = lambda ok: ok,
    stop_after: Optional[int] = None,
) -> None:
    """Layers one after another, each from its slot under the old layout into the free slot next to it (src, dst:
    each layer's parts under the two layouts; layers need not be alike). One layout keeps layer i in slot i, the
    other in slot i + 1; `up` moves from the first to the second and must take the layers from the last down (the
    spare slot is the last), the other way from the first up.
    agree(ok) -> whether every rank says ok (all ranks call it at the same point). A layer every rank moved is
    appended to `done`; at the first layer some rank did not move, every rank raises, with the same `done`. To undo:
    shift(reversed(done), not up, dst, src, ...).
    stop_after: stop once that many layers are done (tests of the undo)."""
    for i in layers:
        if stop_after is not None and len(done) >= stop_after:
            return
        mine = move(src[i], dst[i], me, n, slots[i + (not up)], slots[i + up], swap)
        if not agree(mine):
            raise RuntimeError(
                f"layer {i} was not moved: {'this rank' if not mine else 'another rank'} could not do its part"
            )
        done.append(i)


# ------------------------------------------------------------------------------- where the post-load step puts bytes
def _salt(units: int, device) -> torch.Tensor:
    return (torch.arange(units - DIGITS - 1, device=device) % 251 + 1).to(torch.uint8)[
        :, None
    ]


def probe(named: List[Tuple[str, torch.Tensor, int]], seed: int = 0) -> Dict[str, dict]:
    """Fill tensors as allocated, before the engine's post-load step, with a pattern that tells afterwards where each
    byte went. named: (name, tensor, its units). A tensor of at least DIGITS + 2 units gets, unit by unit, the bytes
    of each byte's index, its tag, and random bytes; any other tensor random bytes only, and then the step must leave
    it as it is."""
    kept: Dict[str, dict] = {}
    gen = torch.Generator().manual_seed(seed)

    def random(count: int, device) -> torch.Tensor:
        # drawn on the CPU whatever device the caller's context makes the default: the generator is a CPU one
        return torch.randint(
            0, 256, (count,), generator=gen, dtype=torch.uint8, device="cpu"
        ).to(device)

    for tag, (name, t, units) in enumerate(named, start=1):
        raw = t.view(torch.uint8).view(units, -1)
        m = raw.shape[1]
        if units >= DIGITS + 2 and tag < 255 and m < 2**31:
            at = torch.arange(m, device=raw.device)
            for k in range(DIGITS):
                raw[k] = ((at >> (8 * k)) & 255).to(torch.uint8)
            raw[DIGITS] = tag
            rnd = random(m, raw.device)
            raw[DIGITS + 1 :] = rnd ^ _salt(
                units, raw.device
            )  # each unit its own bytes: units that changed places show
            kept[name] = {
                "tag": tag,
                "units": units,
                "m": m,
                "rnd": rnd,
                "esize": t.element_size(),
            }
        else:
            rnd = random(units * m, raw.device)
            raw.view(-1).copy_(rnd)
            kept[name] = {
                "tag": None,
                "units": units,
                "m": m,
                "rnd": rnd,
                "esize": t.element_size(),
            }
    return kept


def decode(
    kept: Dict[str, dict], served: List[Tuple[str, torch.Tensor]]
) -> Dict[str, dict]:
    """After the post-load step, from what `probe` wrote: for every probed tensor the served tensor its bytes are
    in ("served"), the bytes a unit takes there ("stride"), where each loaded byte of a unit went ("where"), and the
    served bytes that hold no loaded byte with their value ("pad_at", "pad_val"). Raises unless the step only moved
    bytes inside units and filled the rest with constants: anything else cannot be resharded in place."""
    out: Dict[str, dict] = {}
    for sname, s in served:
        b = s.view(torch.uint8).reshape(-1)
        found = None
        for name, k in kept.items():
            if name in out or b.numel() % k["units"]:
                continue
            if k["tag"] is None:
                if b.numel() == k["rnd"].numel() and torch.equal(b, k["rnd"]):
                    found = {
                        "stride": b.numel() // k["units"],
                        "where": None,
                        "pad_at": None,
                        "pad_val": None,
                    }
            else:
                blocks = b.view(k["units"], -1)
                idx = sum(blocks[d].long() << (8 * d) for d in range(DIGITS))
                ours = (blocks[DIGITS] == k["tag"]) & (idx < k["m"])
                at = ours.nonzero().squeeze(1)
                order = torch.argsort(idx[at])
                if at.numel() != k["m"] or not torch.equal(
                    idx[at][order], torch.arange(k["m"], device=b.device)
                ):
                    continue  # not this tensor's bytes, each once
                where, rest = at[order], (~ours).nonzero().squeeze(1)
                salt = _salt(k["units"], b.device)
                for u in range(
                    0, salt.shape[0], 16
                ):  # a few units at a time: a unit is tens of MB
                    rows = blocks[DIGITS + 1 + u : DIGITS + 1 + u + 16]
                    if not bool((rows[:, where] == k["rnd"] ^ salt[u : u + 16]).all()):
                        raise ValueError(
                            f"{name}: the post-load step does not treat every unit alike"
                        )
                    if not bool((rows[:, rest] == blocks[0, rest]).all()):
                        raise ValueError(
                            f"{name}: {sname} holds bytes that are neither loaded bytes nor constants"
                        )
                if not bool((blocks[: DIGITS + 1, rest] == blocks[0, rest]).all()):
                    raise ValueError(
                        f"{name}: {sname} holds bytes that are neither loaded bytes nor constants"
                    )
                found = {
                    "stride": blocks.shape[1],
                    "where": where.to(torch.int32),
                    "pad_at": rest,
                    "pad_val": blocks[0, rest].clone(),
                }
            if found is not None:
                out[name] = dict(found, served=sname)
                break
        if found is None:
            raise ValueError(
                f"{sname}: not a rearrangement of the bytes of one loaded tensor"
            )
    if set(kept) - set(out):
        raise ValueError(
            f"loaded tensors with no served bytes: {sorted(set(kept) - set(out))}"
        )
    return out
