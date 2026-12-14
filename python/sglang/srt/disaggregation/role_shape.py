"""Dual-shape PD role switch: one engine keeps both roles' MoE shape and swaps them at a role switch.

On with SGLANG_PD_ROLE_SWITCH_DUAL_SHAPE=1; without it nothing in this file runs. With it and without two different
shapes in SGLANG_PD_ROLE_SWITCH_SHAPES, both roles run one shape: the switch is role_switch.py's, and what this adds is that
a decode engine keeps a prefix tree and its linker to the shared pool for when it is a prefill engine (see ``enabled``).

A *face* is everything of one role's shape that is read at construction: the MoE parallel widths, ranks and groups,
the all-to-all backend, and each decoder layer's MoE module. Both faces are built once, before the event loop starts
(``install``). Only one shape's bytes are resident. A rank's MoE memory is one slot per layer and one spare: the
decode face's tensors of layer i are views of slot i, the prefill face's of slot i + 1, at addresses that never
change (what a captured graph recorded stays true). At a switch the other shape's bytes come from one of two places:
    m2n   the ranks of the engine reshard what they hold among themselves, in GPU memory (m2n.py): layer by layer
          into the free slot. No copy of the weights exists anywhere else.
    pool  the other shape's bytes are in a weight pool (a mori UMBP service that holds nothing else) and overwrite
          the face's slots.

A switch is driven by the tokenizer process over every DP rank (``drive``), in phases, so that all ranks go or none:
    prepare  every rank: idle, both faces installed, the other shape's checksum (and with a pool its bytes) is known
    stage    every rank: bring the other shape's bytes into its slots, check the checksum. The role is not touched.
    commit   (all staged) every rank: tear the old role's queues and transfer down, activate the other face, build the
             new role's. As in role_switch.py, a failure here leaves the instance unhealthy.
    abort    (a stage failed) every rank that began: bring the old shape's bytes back, check them. Same role as before.

Environment:
    SGLANG_PD_ROLE_SWITCH_SHAPES   JSON, the launch arguments in which the two roles differ, e.g.
        {"prefill": {"ep_size": 8, "moe_a2a_backend": "megamoe", "moe_dense_tp_size": 1},
         "decode":  {"ep_size": 1, "moe_a2a_backend": "none",    "moe_dense_tp_size": null}}
    SGLANG_PD_ROLE_SWITCH_WEIGHTS  where the other shape's bytes come from:
        "m2n:<directory>"  resharded in place; the directory (one every engine sees) keeps each shape's checksum per
            rank, written by an engine launched in that shape
        "umbp:<standalone server address>"  the weight pool
    SGLANG_PD_ROLE_SWITCH_M2N_LINK=host  with "m2n:": the ranks exchange over host memory from the start (m2n.swap
        falls back to it by itself when the device group cannot exchange point to point)
    SGLANG_PD_ROLE_SWITCH_WEIGHTS_UNCHECKED=1  no checksum comparison (no engine was ever launched in the other
        shape, so nobody wrote its checksum)
    SGLANG_PD_ROLE_SWITCH_WEIGHTS_VERSION  goes into the pool keys; a new content needs a new version (UMBP never
        overwrites a key)
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

ROLES = ("prefill", "decode")
UPPER, LOWER = (
    "prefill",
    "decode",
)  # the face whose layer i is in slot i + 1, and the face whose layer i is in slot i
LEAVES = ("ep_size", "moe_a2a_backend", "moe_dense_tp_size")
ALIGN = 4096
SAME = "already in target role"
_STATE: Dict[str, Any] = {}


def enabled() -> bool:
    """Whether an engine that changes role keeps what it needs for the other role. Always: a decode engine builds
    its prefix tree and the linker to the shared pool, and speculative decoding is not a reason to refuse the
    switch. With two shapes (``dual``) also the rest of this file."""
    return envs.SGLANG_PD_ROLE_SWITCH_DUAL_SHAPE.get()


def dual() -> bool:
    """Whether the two roles have different MoE shapes: SGLANG_PD_ROLE_SWITCH_SHAPES is given and its two entries
    differ. Otherwise both roles run one shape, nothing has to be resharded, and the switch is role_switch.py's."""
    if not enabled() or not envs.SGLANG_PD_ROLE_SWITCH_SHAPES.get():
        return False
    both = shapes()
    return both["prefill"] != both["decode"]


def shapes(raw: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    raw = raw if raw is not None else envs.SGLANG_PD_ROLE_SWITCH_SHAPES.get()
    if not raw:
        raise ValueError(
            "SGLANG_PD_ROLE_SWITCH_DUAL_SHAPE=1 needs SGLANG_PD_ROLE_SWITCH_SHAPES"
        )
    out = json.loads(raw)
    for role in ROLES:
        if set(out.get(role) or ()) != set(LEAVES):
            raise ValueError(
                f"SGLANG_PD_ROLE_SWITCH_SHAPES[{role!r}] must give exactly {LEAVES}"
            )
    return out


def moe_widths(
    tp_size: int, moe_dp_size: int, tp_rank: int, ep_size: int
) -> Dict[str, int]:
    """One shape's MoE widths and this rank's place in them: runtime_context.derive_parallel_widths / derive_spawn_ranks."""
    per_dp = tp_size // moe_dp_size
    moe_tp = per_dp // ep_size
    if ep_size < 1 or moe_tp < 1 or ep_size * moe_tp != per_dp:
        raise ValueError(
            f"ep_size {ep_size} does not divide the {per_dp} ranks of a MoE DP group"
        )
    return {
        "moe_ep_size": ep_size,
        "moe_tp_size": moe_tp,
        "moe_ep_rank": tp_rank % per_dp // moe_tp,
        "moe_tp_rank": tp_rank % moe_tp,
    }


def layout(sizes: List[int], align: int = ALIGN) -> Tuple[List[int], int]:
    """Offsets of tensors of these byte sizes laid one after another, each aligned; and the bytes they span."""
    offsets, at = [], 0
    for n in sizes:
        offsets.append(at)
        at += -(-n // align) * align
    return offsets, at


def merge_steps(results) -> Dict[str, float]:
    """The ranks work side by side, so a step took as long as its slowest rank."""
    out: Dict[str, float] = {}
    for r in results or ():
        for k, v in (r.steps or {}).items():
            out[k] = max(out.get(k, 0.0), v)
    return out


# ------------------------------------------------------------------------- where the other shape's bytes come from
class SumFiles:
    """In-place resharding (m2n.py). Nothing holds a copy of the weights; what is kept is each shape's checksum per
    rank, as an engine launched in that shape computed it, one small file each in a directory every engine sees."""

    in_place = True

    def __init__(self, directory: str):
        self.directory = directory

    def _path(self, key: str) -> str:
        return os.path.join(self.directory, key.replace("/", "_"))

    def register(self, ptr: int, nbytes: int) -> None:
        pass

    def has(self, keys: List[str]) -> bool:
        return all(os.path.exists(self._path(k)) for k in keys)

    def read_sum(self, key: str, buf) -> str:
        with open(self._path(key)) as f:
            return f.read().strip()

    def write_sum(self, key: str, digest: str, buf) -> None:
        os.makedirs(self.directory, exist_ok=True)
        tmp = f"{self._path(key)}.{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(digest)
        os.replace(
            tmp, self._path(key)
        )  # every engine launched in this shape writes the same text


class UmbpStore:
    """A standalone mori UMBP service that holds weights and nothing else, so that nothing there is ever evicted:
    its capacity is set above both shapes' bytes and KV never enters it. Objects are whole layers of one rank (about
    1.6 GB on V4 Pro): far below UMBP's limits, and a put that takes longer than its fixed 30 s pending time would have
    its pages taken back. The server copies host -> GPU itself into the regions this process
    registered (hipIpc), so there is no hop through this process's host memory."""

    in_place = False

    def __init__(self, address: str):
        from mori.umbp import UMBPClient, UMBPConfig, UMBPStandaloneProcessConfig

        cfg, standalone = UMBPConfig(), UMBPStandaloneProcessConfig()
        standalone.address = address
        cfg.standalone_process = standalone
        self.client = UMBPClient(cfg)

    def register(self, ptr: int, nbytes: int) -> None:
        if not self.client.register_memory(ptr, nbytes):
            raise RuntimeError(f"UMBP refused to register 0x{ptr:x} + {nbytes}")

    def has(self, keys: List[str]) -> bool:
        return all(self.client.batch_exists(keys))

    def put(self, items: List[Tuple[str, int, int]]) -> None:
        # one object a call: a put's pages are taken back 30 s after they were handed out, copied or not
        for key, ptr, size in items:
            if not self.client.put_from_ptr(key, ptr, size):
                raise RuntimeError(f"UMBP put failed for {key} ({size} bytes)")

    def get(self, items: List[Tuple[str, int, int]]) -> None:
        keys, ptrs, sizes = (list(x) for x in zip(*items))
        done = self.client.batch_get_into_ptr(keys, ptrs, sizes)
        if not all(done):
            # the destination may hold part of an object now: the caller must not serve from it
            raise RuntimeError(
                f"UMBP get failed for {[k for k, ok in zip(keys, done) if not ok][:3]}"
            )

    def read_sum(self, key: str, buf) -> str:
        self.get([(key, int(buf.data_ptr()), 64)])
        return bytes(buf.cpu().tolist()).decode().strip()

    def write_sum(self, key: str, digest: str, buf) -> None:
        import torch

        buf.copy_(
            torch.frombuffer(bytearray(digest.encode().ljust(64)), dtype=torch.uint8)
        )
        self.put([(key, int(buf.data_ptr()), 64)])


def make_store(spec: Optional[str] = None):
    spec = spec if spec is not None else envs.SGLANG_PD_ROLE_SWITCH_WEIGHTS.get()
    kind, _, rest = spec.partition(":")
    if kind == "umbp" and rest:
        return UmbpStore(rest)
    if kind == "m2n" and rest:
        return SumFiles(rest)
    raise ValueError(
        "SGLANG_PD_ROLE_SWITCH_WEIGHTS is 'm2n:<directory>' or 'umbp:<address>'"
    )


# ------------------------------------------------------------------------------------------------------------ faces
@dataclass
class Face:
    role: str
    leaves: Dict[str, Any]
    stamp: Dict[str, Any]  # what get_parallel() reads under this face
    a2a: Any
    mlps: List[Tuple[Any, Any]] = field(
        default_factory=list
    )  # (decoder layer, its MoE module of this face)
    nbytes: List[int] = field(
        default_factory=list
    )  # per layer: the bytes of this face in a slot
    # Which tensor is where in each layer's bytes, hashed. It is part of the keys: an engine that would read another
    # engine's bytes or checksum with another layout (another sglang, another quantization path) does not find
    # them, and refuses.
    layout: Any = field(default_factory=hashlib.sha256)
    spans: List[List[Tuple[int, int]]] = field(
        default_factory=list
    )  # per layer: (offset, bytes) of its tensors in a slot
    parts: List[Dict[str, Any]] = field(
        default_factory=list
    )  # m2n, per layer: name of a loaded tensor -> m2n.Part
    # per model role (target, draft): the ModelExecutionConfig its layers are built and run with under this face
    entries: Any = None
    # (an object outside the MoE that keeps the all-to-all backend it was built under, its backend under this face)
    kept: List[Tuple[Any, Any]] = field(default_factory=list)

    @property
    def tag(self) -> str:
        return f"{self.role}-{self.layout.hexdigest()[:12]}"


@dataclass
class State:
    faces: Dict[str, Face]
    active: str
    store: Any
    slots: List[
        Any
    ]  # uint8 GPU tensors, one per layer and one spare: the faces' MoE tensors are views of them
    tp_rank: int
    version: str
    sumbuf: Any = None
    dirty: bool = False  # a stage began: the slots may hold the other shape's bytes, or part of them
    # m2n: this rank's place among the n ranks that hold the MoE between them, how they reach each other, and the
    # layers a stage has moved so far (what an abort moves back)
    me: int = 0
    n: int = 1
    swap: Any = None
    cpu_group: Any = None
    moved: List[int] = field(default_factory=list)

    @property
    def checked(self) -> bool:
        """Whether checksums are computed and compared (not with SGLANG_PD_ROLE_SWITCH_WEIGHTS_UNCHECKED=1)."""
        return not envs.SGLANG_PD_ROLE_SWITCH_WEIGHTS_UNCHECKED.get()

    def slot(self, role: str, layer: int):
        return self.slots[layer + (role == UPPER)]

    def items(self, role: str) -> List[Tuple[str, int, int]]:
        return [
            (
                f"w/{self.version}/{self.faces[role].tag}/r{self.tp_rank}/L{i}",
                int(self.slot(role, i).data_ptr()),
                n,
            )
            for i, n in enumerate(self.faces[role].nbytes)
        ]

    def sum_key(self, role: str) -> str:
        return f"w/{self.version}/{self.faces[role].tag}/r{self.tp_rank}/sum"

    def checksum(self, role: str, tick=lambda: None) -> str:
        """Of the bytes resident now, read as that face's: its tensors' bytes, not the gaps between them."""
        if not self.checked:
            return "unchecked"
        from sglang.srt.model_executor.weight_checker import _hash_tensor

        h = hashlib.sha256()
        for i in range(len(self.slots) - 1):
            slot = self.slot(role, i)
            for at, n in self.faces[role].spans[i]:
                h.update(_hash_tensor(slot[at : at + n]).encode())
            tick()
        return h.hexdigest()

    def expected(self, role: str) -> str:
        if not self.checked:
            return "unchecked"
        return self.store.read_sum(self.sum_key(role), self.sumbuf)

    def bake(self, role: str) -> None:
        """Make the resident bytes known as that face's, unless they are: with a pool the bytes go in, and in any case
        the checksum, last, so that a face whose checksum is there is whole."""
        if self.store.in_place and not self.checked:
            return
        if self.store.has([self.sum_key(role)]):
            # Two engines launched in one shape must hold the same bytes, or a switch between them could never be
            # checked. Found now, not after 100 GB have been moved.
            if self.checked and self.checksum(role) != self.expected(role):
                raise RuntimeError(
                    f"role shape: this rank's {role} bytes differ from those of the engine that made the shape known "
                    f"(key {self.sum_key(role)}): another checkpoint under the same SGLANG_PD_ROLE_SWITCH_WEIGHTS_VERSION, or bytes the loader leaves unset"
                )
            return
        if not self.store.in_place:
            self.store.put(self.items(role))
        self.store.write_sum(self.sum_key(role), self.checksum(role), self.sumbuf)

    def agree(self, ok: bool) -> bool:
        """m2n: whether every rank of the engine can start. A rank that started alone would wait for the others
        forever, so each says what it found and all go by the worst answer."""
        _settle(
            self.slots[0]
        )  # what this rank says is about bytes that have landed, not about work still queued
        if self.n == 1:
            return ok
        import torch
        import torch.distributed as dist

        said = torch.tensor([int(ok)])
        dist.all_reduce(said, op=dist.ReduceOp.MIN, group=self.cpu_group)
        return bool(said.item())

    def reshard(self, role: str, tick=lambda: None) -> None:
        """m2n: the slots' bytes become that face's, moved between the ranks' GPUs. Toward the face not in force:
        every layer. Back to the face in force (a stage that failed, or was not committed): the layers that stage
        moved, last one first. Every rank runs this at the same time."""
        from sglang.srt.disaggregation import m2n

        up, now = (
            role == UPPER,
            ROLES[role == ROLES[0]],
        )  # `now`: the face the bytes are in
        src, dst, last = (
            self.faces[now].parts,
            self.faces[role].parts,
            len(self.slots) - 1,
        )
        if role == self.active:
            layers, self.moved = list(reversed(self.moved)), []
            m2n.shift(
                layers,
                up,
                src,
                dst,
                self.me,
                self.n,
                self.slots,
                self.swap,
                [],
                self.agree,
                tick=tick,
            )
        else:
            m2n.shift(
                range(last - 1, -1, -1) if up else range(last),
                up,
                src,
                dst,
                self.me,
                self.n,
                self.slots,
                self.swap,
                self.moved,
                self.agree,
                tick=tick,
            )

    def overwrite(
        self, role: str, step: str = "overwrite", tick=lambda: None
    ) -> Dict[str, float]:
        """That face's bytes into its slots (resharded in place, or from the pool), then the checksum.
        -> seconds of each. tick: called between the layers of this: the scheduler's thread is here for seconds,
        and the output of requests it handed to other engines must go on."""
        t0 = time.perf_counter()
        self.dirty = True
        gpu = self.slots[0].device if getattr(self.slots[0], "is_cuda", False) else None
        if gpu is not None:
            import torch

            held = torch.cuda.memory_allocated(gpu)
            torch.cuda.reset_peak_memory_stats(gpu)
        if self.store.in_place:
            self.reshard(role, tick)
        else:
            self.store.get(self.items(role))
        _settle(
            self.slots[0]
        )  # the copies are queued on the GPU: without this their time would be booked on the checksum
        if gpu is not None:
            peak = torch.cuda.max_memory_allocated(gpu) - held
            torch.cuda.empty_cache()  # the exchange buffers go back to the GPU, not into this process's cache
            logger.info(
                "role shape: the %s bytes are in place; getting them there took at most %.2f GiB of this GPU beyond what the engine held",
                role,
                peak / 2**30,
            )
        t1 = time.perf_counter()
        got, want = self.checksum(role, tick), self.expected(role)
        if got != want:
            raise RuntimeError(
                f"checksum of the {role} shape after the overwrite: {got}, an engine launched in it says {want}"
            )
        return {step: t1 - t0, "verify": time.perf_counter() - t1}


def _resident(t) -> bool:
    return t.is_cuda


def _tick(scheduler):
    """What a step that keeps the scheduler's thread for seconds calls between its parts: the output of requests
    this engine handed to other engines (migrate.py) arrives through this thread, and their clients must not see
    the switch as a silence."""
    try:
        from sglang.srt.disaggregation import migrate
    except ImportError:
        return lambda: None
    return (lambda: migrate.pump(scheduler)) if migrate.enabled() else (lambda: None)


def _settle(t) -> None:
    if getattr(t, "is_cuda", False):
        import torch

        torch.cuda.synchronize(t.device)


def _tensors(module) -> List[Tuple[Any, str, Any]]:
    """Every GPU tensor a MoE module owns: parameters, buffers, and tensors hung on a module as plain attributes
    (quant methods do that: MegaMoE keeps its repacked weights as layer._mega_w1 and points w13_weight at them)."""
    import torch

    out, seen = [], set()
    for path, m in module.named_modules():
        named = {
            **{k: v for k, v in vars(m).items() if isinstance(v, torch.Tensor)},
            **m._buffers,
            **m._parameters,
        }
        for name in sorted(named):
            t = named[name]
            if t is None or t.numel() == 0 or not _resident(t) or id(t) in seen:
                continue
            seen.add(id(t))
            out.append((m, f"{path}.{name}".lstrip("."), t.data))
    return out


def _span(t) -> Tuple[Any, ...]:
    """The bytes of its storage a tensor shows. Two tensors with the same span are one set of bytes (a view and
    its base) and keep being one in the region.
    TODO: a view of PART of another tensor gets bytes of its own; give it a place inside its base's when a
    quant method keeps such a pair (none does for V4 Pro's two shapes)."""
    if not t.is_contiguous():
        return ("own", id(t))
    return (
        t.untyped_storage().data_ptr(),
        t.storage_offset() * t.element_size(),
        t.numel() * t.element_size(),
    )


def _rebind(m, name: str, tensor) -> None:
    name = name.rpartition(".")[2]
    if m._parameters.get(name) is not None:
        m._parameters[name].data = tensor
    elif name in m._buffers:
        m._buffers[name] = tensor
    else:
        setattr(m, name, tensor)


def _lay(mlp) -> Tuple[List[Tuple[Any, str, Any, Any]], Dict[Any, int], int, str]:
    """Where a MoE module's tensors go in a slot. -> its tensors (module, name, tensor, span), each span's offset,
    the bytes they take together, and the layout written out (which tensor is where)."""
    owned = [(m, name, t, _span(t)) for m, name, t in _tensors(mlp)]
    spans = list(dict.fromkeys(span for _, _, _, span in owned))
    sizes = {span: t.numel() * t.element_size() for _, _, t, span in owned}
    offsets, total = layout([sizes[span] for span in spans])
    at = dict(zip(spans, offsets))
    said = ";".join(
        f"{name}:{t.dtype}:{tuple(t.shape)}@{at[span]}" for _, name, t, span in owned
    )
    return owned, at, total, said


def _bind(owned, at: Dict[Any, int], slot, move: bool) -> List[Tuple[int, int]]:
    """A module's tensors become views of a slot. With `move` (the face that was loaded) their bytes go there first;
    without, the views show whatever the slot holds until that face's bytes are brought in.
    -> (offset, bytes) of each of its tensors in the slot."""
    placed: Dict[Any, Tuple[int, int]] = {}
    for m, name, t, span in owned:
        n = t.numel() * t.element_size()
        view = slot[at[span] : at[span] + n].view(t.dtype).view(t.shape)
        if move and span not in placed:
            view.copy_(t)
        placed[span] = (at[span], n)
        _rebind(m, name, view)
    return sorted(placed.values())


def _post(mlp) -> None:
    """As the loaders do after loading: the tensors take their serving layout."""
    for m in mlp.modules():
        quant = getattr(m, "quant_method", None)
        if quant is not None:
            quant.process_weights_after_loading(m)
    mlp.eval()


def _logical(shape, units: int) -> List[int]:
    """A loaded tensor's shape with its units (experts) as dimension 0: (48, 6144, 3584) is that; block scales kept
    as (48 * 6144, 224) are (48, 6144, 224); a tensor without units gets one."""
    shape = list(shape)
    if units == 1:
        return [1] + shape
    if shape[0] == units:
        return shape
    if shape[0] % units:
        raise NotImplementedError(
            f"role shape: a tensor of shape {tuple(shape)} is not {units} experts"
        )
    return [units, shape[0] // units] + shape[1:]


def _held(name: str, logical: List[int], w: Dict[str, int]):
    """Which part of a MoE tensor one rank holds (m2n.Part.dims for that rank), by the loaders' rules
    (FusedMoE._load_w13 / _load_w2 in layers/moe/fused_moe_triton/layer.py): the routed experts are shared out over
    the EP ranks in runs; a merged gate/up projection is cut along its rows, each half on its own; a down projection
    along its columns; block scales as the weights they belong to; anything else is whole on every rank.
    w: the rank's widths under the shape (moe_widths); "dense": into how many shared experts that are modules of
    their own are cut; "fused": how many shared experts are fused into the routed experts' tensors instead."""
    from sglang.srt.disaggregation import m2n

    dims = [[(0, n)] for n in logical]
    if name.startswith("experts."):
        # the experts' own slots, then the shared experts fused in after them: one copy on every EP rank
        routed = (logical[0] - w["fused"]) * w["moe_ep_size"]
        dims[0] = m2n.shard(routed, w["moe_ep_size"], w["moe_ep_rank"]) + (
            [(routed, routed + w["fused"])] if w["fused"] else []
        )
        cut, rank = w["moe_tp_size"], w["moe_tp_rank"]
    elif name.startswith("shared_experts."):
        cut, rank = w["dense"], w["moe_tp_rank"] if w["dense"] > 1 else 0
    else:
        return dims
    if "w13" in name or "gate_up" in name:
        dims[1] = m2n.shard(logical[1] * cut, cut, rank, halves=2)
    elif "w2" in name or "down" in name:
        dims[-1] = m2n.shard(logical[-1] * cut, cut, rank)
    return dims


def _parts(mlp, n: int, widths) -> Tuple[Dict[str, Any], str]:
    """m2n's description of one face, from a MoE module of that face built for this and nothing else (its tensors
    are allocated, nothing is loaded): where the post-load step puts every loaded byte (traced on a pattern), and
    which part of each global tensor every rank holds. widths(g): moe_widths of the group's rank g under the face.
    -> the parts, and the module's layout written out: it must be the layout of the modules that serve."""
    from sglang.srt.disaggregation import m2n

    experts = mlp.experts
    loaded = [(name, t) for _, name, t in _tensors(mlp)]
    units = {
        name: experts.num_local_experts if name.startswith("experts.") else 1
        for name, _ in loaded
    }
    shapes = {name: (tuple(t.shape), t.element_size()) for name, t in loaded}
    kept = m2n.probe([(name, t, units[name]) for name, t in loaded])
    _post(mlp)
    owned, at, _, said = _lay(mlp)
    served = {
        span: (name, t) for _, name, t, span in reversed(owned)
    }  # a span's first name
    placed = m2n.decode(kept, list(served.values()))
    offset = {name: at[span] for span, (name, _) in served.items()}
    inter = experts.intermediate_size_per_partition * widths(0)["moe_tp_size"]
    gate_up = shapes.get("shared_experts.gate_up_proj.weight")
    dense = 2 * inter // gate_up[0][0] if gate_up else 1
    if dense not in (1, widths(0)["moe_tp_size"]):
        raise NotImplementedError(
            f"role shape: shared experts cut in {dense}, the routed experts in {widths(0)['moe_tp_size']}"
        )
    more = {
        "dense": dense,
        "fused": int(getattr(experts, "num_fused_shared_experts", 0) or 0),
    }
    return {
        name: m2n.Part(
            [
                _held(name, _logical(shape, units[name]), dict(widths(g), **more))
                for g in range(n)
            ],
            esize,
            offset[placed[name]["served"]],
            placed[name]["stride"],
            placed[name]["where"],
            placed[name]["pad_at"],
            placed[name]["pad_val"],
        )
        for name, (shape, esize) in shapes.items()
    }, said


def _entries(a2a) -> Dict[Any, Any]:
    """The per-role execution table of a face: the installed entries with the MoE choices main derives from that
    all-to-all backend, the way it derived the installed ones from the launch's (configs/model_execution.py
    build_moe_backends: the target's are the process's, a draft's follow from the target's and its algorithm).
    Everything else, the shared-expert layout too, stays as resolved at launch: both faces hold the same experts."""
    import msgspec

    from sglang.srt.configs.model_execution import (
        ModelRole,
        draft_builds_with_own_moe_backends,
    )
    from sglang.srt.layers.moe.utils import draft_build_moe_backends, draft_moe_backends
    from sglang.srt.runtime_context import get_model

    installed = get_model().execution_configs
    target = msgspec.structs.replace(
        installed[ModelRole.TARGET].moe_backends, a2a_backend=a2a
    )
    out = {}
    for role, entry in installed.items():
        backends = target
        if role is ModelRole.DRAFT:
            own_runner, own_a2a = draft_builds_with_own_moe_backends()
            backends = draft_build_moe_backends(
                draft_moe_backends(target, own_runner=own_runner, own_a2a=own_a2a)
            )
        out[role] = msgspec.structs.replace(entry, moe_backends=backends)
    return out


def _keeps_backend(model, moe: set) -> List[Any]:
    """The objects of a model that kept, from their construction, the all-to-all backend they were built under:
    main's DeepSeek V4 decoder layers, model, draft model and replay tail store it (``moe_a2a_backend``) and decide
    by it in the forward. Modules, and what a module holds as a plain attribute. Not inside the MoE modules
    (``moe``: their ids): each face has its own, built under its own backend."""
    found, seen = [], set(moe)
    for module in model.modules():
        if id(module) in moe:
            continue
        for holder in (module, *vars(module).values()):
            if id(holder) not in seen and "moe_a2a_backend" in getattr(
                holder, "__dict__", ()
            ):
                seen.add(id(holder))
                found.append(holder)
    return found


def activate(scheduler, face) -> None:
    """Make a face the one in force: parallel widths, ranks and groups, every model's MoE choices (the all-to-all
    backend among them), each layer's MoE. The engine is idle: no model scope but the scheduler's own is open."""
    from sglang.srt.configs.model_execution import ModelRole, model_role_scope
    from sglang.srt.layers.dp_attention import require_mlp_sync
    from sglang.srt.runtime_context import (
        get_context,
        get_flags,
        get_parallel,
        replace_model_execution_configs,
    )

    get_parallel().override_permanently(**face.stamp)
    # The layers and the forward read get_model().moe_backends, bound from the model's entry: by a runner for each
    # forward (ModelRunner.model_context), and by the scheduler once, for its own work, in a scope it keeps open.
    # That scope holds the old entry's values, so it is left and entered again around the replacement.
    scheduler._served_model_scope.close()
    try:
        replace_model_execution_configs(face.entries)
    finally:
        scheduler._served_model_scope = contextlib.ExitStack()
        scheduler._served_model_scope.enter_context(model_role_scope(ModelRole.TARGET))
    # The launch's view of the backend and the flags seeded from it (initialize_moe_config) follow the table, for
    # whatever reads them instead of a model's entry.
    get_context().override(
        "role_shape.activate", moe_a2a_backend=face.leaves["moe_a2a_backend"]
    )
    get_flags().moe.a2a_backend = face.a2a
    for (
        holder,
        backend,
    ) in (
        face.kept
    ):  # what was read once, at construction, and is decided by in the forward
        holder.moe_a2a_backend = backend
    for layer, mlp in face.mlps:
        layer.mlp = mlp
        layer.__dict__.pop(
            "_can_fuse_ffn_mhc", None
        )  # a cached property that read the old face
    scheduler.require_mlp_sync = require_mlp_sync()


def _draft_runners(scheduler) -> List[Any]:
    """The model runners of the draft model, if the engine decodes speculatively with one."""
    worker = getattr(scheduler, "draft_worker", None)
    r = getattr(worker, "draft_model_runner", None) or getattr(
        worker, "draft_runner", None
    )
    return [r] if r is not None and getattr(r, "model", None) is not None else []


def install(scheduler) -> None:
    """Build both faces. Called once per rank, when the weights are loaded and before anything depends on where
    they are: before the KV pool is sized (the slots take a little more than the loaded tensors did) and before a
    graph is captured (a graph records the weights' addresses, and those change here, once and for good)."""
    if not dual() or "st" in _STATE or not scheduler.server_args.enable_pd_role_switch:
        return
    import torch

    from sglang.srt.runtime_context import get_model

    runner = scheduler.tp_worker.model_runner
    if getattr(runner, "decode_cuda_graph_captured", False):
        raise RuntimeError(
            "role shape: decode graphs were captured before the two shapes were built; they point at memory that is about to be freed"
        )
    if get_model().is_startup_weight_load_overlap:
        raise NotImplementedError(
            "role shape: weights still loading while the engine starts up (startup weight load overlap) cannot be moved into slots"
        )
    # no_grad, not inference mode: the slots are written in place at every switch, from a no_grad event loop.
    with torch.no_grad():
        _install(scheduler)


def _install(scheduler) -> None:
    import torch

    from sglang.srt.configs.model_execution import entry_leaf_values
    from sglang.srt.layers.moe.utils import MoeA2ABackend, get_moe_a2a_backend
    from sglang.srt.model_loader.utils import set_default_torch_dtype
    from sglang.srt.models import deepseek_v2
    from sglang.srt.runtime_context import get_disagg, get_model, get_parallel

    t0 = time.perf_counter()
    par, sh = get_parallel(), shapes()
    home = get_disagg().disaggregation_mode
    if home not in ROLES:
        return
    other = ROLES[home == "prefill"]
    live = {
        "ep_size": par.ep_size,
        "moe_a2a_backend": get_moe_a2a_backend().value,
        "moe_dense_tp_size": par.moe_dense_tp_size,
    }
    if live != sh[home]:
        raise ValueError(
            f"role shape: launched as {home} with {live}, SGLANG_PD_ROLE_SWITCH_SHAPES says {sh[home]}"
        )
    # TODO: the other face reuses the groups this process built (EP-N <-> TP-N: an N-wide group and a one-wide
    # group exist under both); build the missing groups in initialize_model_parallel for any other pair of shapes
    groups = {
        par.moe_ep_group.world_size: par.moe_ep_group,
        par.moe_tp_group.world_size: par.moe_tp_group,
    }
    faces = {}
    for role in (home, other):
        w = moe_widths(par.tp_size, par.moe_dp_size, par.tp_rank, sh[role]["ep_size"])
        if w["moe_ep_size"] not in groups or w["moe_tp_size"] not in groups:
            raise NotImplementedError(
                f"role shape: no process group of width {w} for the {role} shape (have {sorted(groups)})"
            )
        stamp = dict(
            w,
            ep_size=sh[role]["ep_size"],
            moe_dense_tp_size=sh[role]["moe_dense_tp_size"],
            moe_ep_group=groups[w["moe_ep_size"]],
            moe_tp_group=groups[w["moe_tp_size"]],
        )
        a2a = MoeA2ABackend(sh[role]["moe_a2a_backend"])
        faces[role] = Face(role, sh[role], stamp, a2a, entries=_entries(a2a))
    if faces[home].entries != dict(get_model().execution_configs):
        # _entries must give back what main resolved for the shape the engine was launched in, or the other
        # face's entries are not what a launch in that shape would have resolved either
        raise NotImplementedError(
            "role shape: the installed model execution configs are not the ones derived from the launch's all-to-all backend"
        )

    runner = scheduler.tp_worker.model_runner
    runners = [runner] + _draft_runners(scheduler)
    owners = [
        (m, r)
        for r in runners
        for m in r.model.modules()
        if getattr(m, "_rsw_mlp_kwargs", None) is not None
    ]
    layers = [m for m, _ in owners]
    if not any(r is runner for _, r in owners):
        raise NotImplementedError(
            "role shape: this model's decoder layers do not keep their MoE arguments"
        )
    for r in runners[
        1:
    ]:  # a draft MoE left in one shape would be run in the other after a switch
        kept = sum(1 for _, o in owners if o is r)
        there = sum(
            1 for m in r.model.modules() if isinstance(m, deepseek_v2.DeepseekV2MoE)
        )
        if there != kept:
            raise NotImplementedError(
                f"role shape: the draft model has {there} MoE modules, {kept} in layers that keep their MoE arguments"
            )
    store = make_store()
    st = State(
        faces,
        home,
        store,
        [],
        par.tp_rank,
        envs.SGLANG_PD_ROLE_SWITCH_WEIGHTS_VERSION.get()
        or str(scheduler.server_args.served_model_name),
    )
    device = next(runner.model.parameters()).device
    wide = groups[max(groups)]  # the ranks that hold the MoE between them
    st.me, st.n = par.tp_rank % wide.world_size, wide.world_size

    @contextlib.contextmanager
    def as_built(i, role):
        """Layer i's MoE is built as its own model's loader would build it under that face: in the scope that
        selects the model's entry of the face (what ModelRunner.model_context() does with the installed one: its
        MoE choices, a draft's among them, and its shared-expert layout), and in the model's dtype."""
        r = owners[i][1]
        with (
            get_model().override(
                **entry_leaf_values(faces[role].entries[r.model_role])
            ),
            set_default_torch_dtype(r.model_config.dtype),
        ):
            yield

    def build(layer):
        mlp = deepseek_v2.DeepseekV2MoE(**layer._rsw_mlp_kwargs)
        for name in (
            "fp8_activations",
        ):  # what the layer set on its MoE after building it
            if hasattr(layer.mlp.experts, name):
                setattr(mlp.experts, name, getattr(layer.mlp.experts, name))
        if (
            type(layer).__name__ == "DeepseekV4CudaDecoderLayer"
        ):  # its __init__ sets this after building
            mlp.reduce_results = False
        return mlp

    def trace(
        role, layer, said
    ):  # under that face's widths: one more module of that layer, for the pattern and nothing else
        parts, probed = _parts(
            build(layer),
            st.n,
            lambda g: moe_widths(par.tp_size, par.moe_dp_size, g, sh[role]["ep_size"]),
        )
        torch.cuda.empty_cache()
        if probed != said:
            # the offsets m2n would use are the probe's: a module that serves and carries one tensor more is laid out otherwise
            raise NotImplementedError(
                f"role shape: a {role} MoE module as built is laid out unlike the one that serves: {probed} | {said}"
            )
        return parts

    def slot(nbytes):
        st.slots.append(torch.empty(nbytes, dtype=torch.uint8, device=device))
        store.register(int(st.slots[-1].data_ptr()), nbytes)

    def bind(role, i, lay, module):
        owned, at, total, said = lay
        faces[role].spans.append(_bind(owned, at, st.slot(role, i), move=role == home))
        faces[role].layout.update(said.encode())
        faces[role].mlps.append((layers[i], module))
        faces[role].nbytes.append(total)

    # The layers are not all alike (some carry a routing table more), so a slot is sized for what will lie in it:
    # layer i under the lower face and layer i - 1 under the upper face. A layer's upper face therefore waits for
    # the next layer to be known before it gets its slot.
    first: Dict[
        Tuple[bool, str, str], int
    ] = {}  # (the target's?, a layer's two layouts) -> the first layer that has them
    like: List[int] = []  # per layer: that first layer
    traced: Dict[str, Dict[int, Any]] = {home: {}, other: {}}
    said_home: Dict[int, str] = {}
    waiting = None
    par.override_permanently(
        **faces[other].stamp
    )  # the other face's widths, ranks and groups while its modules are built
    try:
        with set_default_torch_dtype(runner.model_config.dtype), torch.device(device):
            for i, layer in enumerate(layers):
                with as_built(i, other):
                    mlp = build(layer)
                    _post(mlp)
                lay, module = (
                    {home: _lay(layer.mlp), other: _lay(mlp)},
                    {home: layer.mlp, other: mlp},
                )
                like.append(
                    first.setdefault(
                        (owners[i][1] is runner, lay[home][3], lay[other][3]), i
                    )
                )
                if like[i] == i:
                    if (
                        par.tp_rank == 0
                    ):  # what goes into a slot: once for each kind of layer
                        for role in (home, other):
                            logger.info(
                                "role shape: layer %d, %s face: %s",
                                i,
                                role,
                                ", ".join(
                                    f"{name}{tuple(t.shape)}:{t.dtype}".replace(
                                        "torch.", ""
                                    )
                                    for _, name, t in _tensors(module[role])
                                ),
                            )
                    said_home[i] = lay[home][3]
                    if store.in_place:
                        with as_built(i, other):
                            traced[other][i] = trace(other, layer, lay[other][3])
                slot(max(lay[LOWER][2], waiting[0][2] if waiting else 0))
                if waiting:
                    bind(UPPER, i - 1, *waiting)
                bind(LOWER, i, lay[LOWER], module[LOWER])
                waiting = (lay[UPPER], module[UPPER])
                # the tensors that became views are free now; hand their blocks back, or the allocator keeps one
                # more copy of every layer reserved
                torch.cuda.empty_cache()
            slot(waiting[0][2])  # the spare
            bind(UPPER, len(layers) - 1, *waiting)
            torch.cuda.empty_cache()
    finally:
        par.override_permanently(**faces[home].stamp)
    if store.in_place:
        from sglang.srt.disaggregation import m2n

        with set_default_torch_dtype(runner.model_config.dtype), torch.device(device):
            for i in sorted(set(like)):
                with as_built(i, home):
                    traced[home][i] = trace(home, layers[i], said_home[i])
                m2n.check(traced[home][i], traced[other][i])
                m2n.check(traced[other][i], traced[home][i])
        for role in (home, other):
            faces[role].parts = [traced[role][i] for i in like]
        if wide.rank_in_group != st.me:
            raise NotImplementedError(
                f"role shape: rank {par.tp_rank} is number {wide.rank_in_group} of its MoE group, not {st.me}"
            )
        st.swap = m2n.swap(
            wide.device_group,
            wide.ranks,
            host_group=wide.cpu_group,
            host_only=envs.SGLANG_PD_ROLE_SWITCH_M2N_LINK.get() == "host",
        )
        st.cpu_group = wide.cpu_group
    # Outside the MoE, main's layers and models keep the backend they were built under: each face gives them their
    # model's. Under the face in force they must hold it already, or the attribute is not what it is taken for.
    moe = {
        id(m) for face in faces.values() for _, mlp in face.mlps for m in mlp.modules()
    }
    for role in (home, other):
        faces[role].kept = [
            (holder, faces[role].entries[r.model_role].moe_backends.a2a_backend)
            for r in runners
            for holder in _keeps_backend(r.model, moe)
        ]
    stale = [
        type(holder).__name__
        for holder, backend in faces[home].kept
        if holder.moe_a2a_backend != backend
    ]
    if stale:
        raise NotImplementedError(
            f"role shape: {sorted(set(stale))} keep another all-to-all backend than their model was built with"
        )
    if isinstance(store, UmbpStore):
        st.sumbuf = torch.empty(64, dtype=torch.uint8, device=device)
        store.register(int(st.sumbuf.data_ptr()), 64)
    st.bake(home)
    _STATE["st"] = st

    def dims(role):
        e = faces[role].mlps[0][1].experts
        return f"{faces[role].tag}: ep {faces[role].stamp['moe_ep_size']} tp {faces[role].stamp['moe_tp_size']} a2a {faces[role].a2a.value} local experts {e.num_local_experts} x {e.intermediate_size_per_partition}, {sum(faces[role].nbytes) / 2**30:.2f} GiB"

    logger.info(
        "role shape: rank %d has both faces over %d layers in %.1f s; resident %s | not resident %s; its bytes come by %s",
        par.tp_rank,
        len(layers),
        time.perf_counter() - t0,
        dims(home),
        dims(other),
        type(store).__name__,
    )


# --------------------------------------------------------------------------------------------------- one rank's part
def _draft_graphs(scheduler) -> None:
    """The draft model's decode graph, on an engine that was launched as prefill: its speculative worker decided at
    launch not to capture one (decode graphs were off then) and has run the draft eagerly since. It is asked again
    here, the way a decode engine's launch asks it (the worker's own init_cuda_graphs: a draft's graph is captured
    inside the draft's scopes). Once: a captured graph stays. Without this the engine that changed role decodes
    slower than one launched as decode."""
    worker, runners = (
        getattr(scheduler, "draft_worker", None),
        _draft_runners(scheduler),
    )
    if not runners or not hasattr(worker, "_decode_graph_allowed"):
        return

    def no_graph(r) -> bool:
        # not the runner's "captured" flag: a draft that was told not to capture keeps its eager runner where the
        # graph would be, and the flag says captured (model_runner.recapture_decode_cuda_graph tells them apart so)
        g = getattr(r, "decode_cuda_graph_runner", None)
        return g is None or g is getattr(r, "eager_runner", None)

    if all(no_graph(r) for r in runners):
        worker._decode_graph_allowed = True
        worker.init_cuda_graphs()


def _no_decode_room(scheduler) -> Optional[str]:
    """Why this engine could not take one request as a decode engine; None if it can. Sliding-window KV is counted in
    request slots (a page each), and an engine launched as prefill has max-running-requests / dp-size of them a
    rank; a decode engine sets a page and the reserved decode tokens aside for every request. This asks, before the
    role changes, what the decode side asks of a request at its door
    (DecodePreallocQueue._check_if_req_exceed_kv_capacity), of the smallest request there is. Without it an engine
    with too few slots switches and then refuses every request."""
    from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
    from sglang.srt.runtime_context import get_disagg, get_memory

    alloc = scheduler.token_to_kv_pool_allocator
    page, windows = getattr(alloc, "page_size", 1), alloc.window_pool_names()
    if page <= 1 or not windows or not hasattr(alloc, "alloc_extend_swa_tail"):
        return None  # no sliding-window KV preallocated by its tail: the pool's tokens are the decode side's bound
    reserved = get_disagg().num_reserved_decode_tokens
    window = page + (0 if get_memory().disable_radix_cache else reserved)
    # A request of one token as DecodePreallocQueue._prealloc_demand prices it: a page of the prompt and the
    # reservation, a page of every window and its reservation, a request row where the pool keeps those.
    # TODO: no state slots (DeepSeek V4 has none); add state.fresh_request_slots(...) when a model with
    # recurrent state changes role.
    demand = KVDemand(
        page + reserved,
        dict.fromkeys(windows, window),
        0,
        int(bool(alloc.request_allocators)),
    )
    fits = alloc.prealloc_ceiling_fits(demand)
    if (
        fits is None
    ):  # a pool without a ceiling of its own: its windows' capacity is the bound
        fits = window <= alloc.size_swa
    if fits:
        return None
    return (
        f"as a decode engine this rank must set {window} sliding-window KV tokens aside for a request ({demand.full_tokens} "
        f"tokens of the prompt's pool with them) and has room for {alloc.size_swa} ({alloc.size_swa // page} request slots): "
        "launch it with a larger --max-running-requests"
    )


def tree_follows_role(scheduler) -> None:
    """After the role changed: the prefix tree this engine keeps for its prefill stints is in use as a prefill
    engine and out of use as a decode engine (UnifiedRadixCache.follow_role)."""
    if not enabled():
        return
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    if isinstance(scheduler.tree_cache, UnifiedRadixCache):
        scheduler.tree_cache.follow_role()


def _linker_busy(scheduler) -> bool:
    """KV still on its way out to UMBP. Scheduler.is_fully_idle does not look at it, and the switch's teardown would
    then block on it (the linker's reset joins this queue)."""
    linker = getattr(getattr(scheduler, "tree_cache", None), "linker", None)
    for holder in (
        linker,
        getattr(linker, "cache_linker", None),
        getattr(linker, "_cache_linker", None),
    ):
        queue = getattr(holder, "_offload_queue", None)
        if queue is not None:
            return bool(queue.unfinished_tasks)
    return False


def handle(scheduler, req):
    """One phase of a switch on this rank (the scheduler process)."""
    from sglang.srt.disaggregation import role_switch as rs
    from sglang.srt.managers.io_struct import PdRoleSwitchReqOutput
    from sglang.srt.runtime_context import get_context

    st: Optional[State] = _STATE.get("st")
    old_role = scheduler.disaggregation_mode.value
    new_role = (req.new_role or "").lower()
    # The shape to take: the role's own, unless the request names one. A prefill engine may run in either (and so
    # change shape without changing role, or change role without resharding); a decode engine runs in its own.
    face = getattr(req, "target_shape", None) or new_role
    phase = "prepare" if req.prepare_only else req.phase

    def out(success, message, safe=False, steps=None, rolled_back=False):
        if not success:
            logger.warning(
                "PD role switch %s refused (%s -> %s): %s",
                phase,
                old_role,
                new_role,
                message,
            )
        return PdRoleSwitchReqOutput(
            success=success,
            message=message,
            old_role=old_role,
            new_role=new_role,
            safe_to_restore=safe,
            shape=st.active if st else old_role,
            steps=steps,
            rolled_back=rolled_back,
        )

    if phase == "abort":
        # Back to the bytes of the shape in force. A rank that never began its stage has nothing to do.
        if st is None or not st.dirty:
            return out(True, "nothing staged", safe=True, rolled_back=True)
        try:
            took = st.overwrite(st.active, step="rollback", tick=_tick(scheduler))
            st.dirty = False
            return out(
                True,
                "rolled back",
                safe=True,
                steps={"rollback": took["rollback"] + took["verify"]},
                rolled_back=True,
            )
        except Exception as e:
            scheduler._pd_role_switch_unhealthy = True
            logger.critical(
                "PD role switch: the %s shape could not be put back; instance unhealthy: %s",
                st.active,
                e,
            )
            return out(
                False, f"rollback failed; instance unhealthy, restart required: {e}"
            )

    def before():
        """Why this rank does not go on with the phase, as its reply; None if it does."""
        rejection = rs._reject_reason(scheduler, new_role)
        if rejection is not None:
            return out(False, *rejection)
        if st is None:
            return out(False, "the two shapes were not built on this rank", safe=True)
        if face not in st.faces or (face != new_role and new_role != "prefill"):
            return out(
                False,
                f"a {new_role} engine does not run in the {face!r} shape here: a prefill engine takes either "
                f"of {sorted(st.faces)}, a decode engine its own",
                safe=True,
            )
        if new_role == old_role and face == st.active:
            return out(True, SAME, safe=True)
        if phase == "commit":
            return None
        if st.dirty:
            return out(
                False,
                "an earlier switch was staged here and neither committed nor aborted; abort it or restart",
            )
        if not scheduler.is_fully_idle() or _linker_busy(scheduler):
            return out(
                False,
                "instance is not idle; drain all requests before switching",
                safe=True,
            )
        # as role_switch.handle_pd_role_switch: is_fully_idle does not count the requests a retract pause holds, and the teardown
        # would drop them unanswered
        from sglang.srt.managers.scheduler_components.request_list import ListKind

        if scheduler.request_lists().get(ListKind.PD_HELD):
            return out(
                False,
                "a retract pause holds requests; resume generation and drain them before switching",
                safe=True,
            )
        no_room = (
            _no_decode_room(scheduler)
            if new_role == "decode" and old_role != "decode"
            else None
        )
        if no_room is not None:
            return out(False, no_room, safe=True)
        if face == st.active or (st.store.in_place and not st.checked):
            return None  # nothing to reshard, or resharded without a checksum to compare with
        try:
            if not st.store.has([st.sum_key(face)]):
                return out(
                    False,
                    f"no engine launched in the {face} shape has made it known as this engine lays it out (key {st.sum_key(face)})",
                    safe=True,
                )
        except Exception as e:
            return out(False, f"the weight pool does not answer: {e}", safe=True)
        return None

    early = before()
    if (
        phase == "stage"
        and st is not None
        and st.store.in_place
        and not st.agree(early is None)
    ):
        # the ranks reshard together or not at all
        return early or out(
            False, "another rank of this engine cannot start the resharding", safe=True
        )
    if early is not None:
        return early
    if phase == "commit":
        if not st.dirty:
            return out(False, "commit without a stage", safe=True)
        scheduler._pd_role_switch_in_progress = True
        try:
            # As in role_switch.py: teardown, flip and rebuild are one step, and a failure in it leaves the role half built.
            # The same role in another shape: only the shape is put in force, the role's own state stays as it is.
            flip = new_role != old_role
            t0 = time.perf_counter()
            if flip:
                rs.teardown_disaggregation(scheduler)
                scheduler.gc_controller.on_cache_reset()  # as role_switch.handle_pd_role_switch, after its teardown
            t1 = time.perf_counter()
            activate(scheduler, st.faces[face])
            if flip:
                get_context().override("role_switch.flip", disaggregation_mode=new_role)
                tree_follows_role(scheduler)
            st.active, st.dirty, st.moved = face, False, []
            t2 = time.perf_counter()
            if flip:
                scheduler.init_disaggregation()
            t3 = time.perf_counter()
        except Exception as e:
            scheduler._pd_role_switch_unhealthy = True
            logger.critical(
                "PD role switch (%s -> %s) failed during teardown/rebuild; instance unhealthy: %s",
                old_role,
                new_role,
                e,
            )
            return out(
                False, f"role switch failed; instance unhealthy, restart required: {e}"
            )
        finally:
            scheduler._pd_role_switch_in_progress = False
        if (
            flip
            and new_role == "decode"
            and req.decode_cuda_graph_memory_gb is not None
        ):
            # Only when the caller asks for it by giving the graphs' footprint: the capture ENABLES decode graphs
            # on an engine launched without them, which is wrong where both roles run without.
            try:  # as in role_switch.py: best effort, a failure only degrades to eager
                scheduler.tp_worker.ensure_decode_cuda_graphs(req.decode_cuda_graph_bs)
                _draft_graphs(scheduler)
            except Exception:
                logger.exception("Decode CUDA graph capture on role switch failed")
        scheduler._event_loop_should_restart = True
        e = st.faces[face].mlps[0][1].experts
        logger.info(
            "PD role switch succeeded: %s -> %s; shape now ep %d tp %d a2a %s, local experts %d x %d",
            old_role,
            new_role,
            st.faces[face].stamp["moe_ep_size"],
            st.faces[face].stamp["moe_tp_size"],
            st.faces[face].a2a.value,
            e.num_local_experts,
            e.intermediate_size_per_partition,
        )
        return out(
            True, "ok", steps={"teardown": t1 - t0, "flip": t2 - t1, "rebuild": t3 - t2}
        )

    if phase == "prepare":
        return out(True, "ready", safe=True)
    if phase != "stage":
        return out(
            False,
            "a dual-shape switch is driven in phases by the tokenizer process",
            safe=True,
        )
    if (
        face == st.active
    ):  # the role changes, the shape stays: no byte moves, and the commit is the whole switch
        st.dirty = True
        return out(True, "staged", safe=True, steps={})
    try:
        return out(
            True, "staged", safe=True, steps=st.overwrite(face, tick=_tick(scheduler))
        )
    except Exception as e:
        return out(False, f"stage failed: {e}", safe=True)


# ------------------------------------------------------------------------------------------------- over all DP ranks
async def drive(send, obj, on_switched):
    """The whole switch, from the tokenizer process. send(request) -> one reply per DP rank."""
    from sglang.srt.managers.io_struct import PdRoleSwitchReqOutput

    def ask(**kw):
        req = copy.copy(obj)
        req.prepare_only, req.phase = False, None
        for k, v in kw.items():
            setattr(req, k, v)
        return req

    def reply(results, success, message, steps=None, rolled_back=False, safe=None):
        first = results[0] if results else None
        return PdRoleSwitchReqOutput(
            success=success,
            message=message,
            old_role=first.old_role if first else "",
            new_role=obj.new_role,
            safe_to_restore=(bool(results) and all(r.safe_to_restore for r in results))
            if safe is None
            else safe,
            shape=first.shape if first else "",
            steps=steps or None,
            rolled_back=rolled_back,
        )

    def said(results):
        return "; ".join(r.message for r in results if not r.success) or "no reply"

    if obj.phase == "abort":
        # asked for from outside: a switch that was cut short after its stage left the ranks holding the other
        # shape's bytes under the role in force, and nothing else brings them back
        back = await send(ask(phase="abort"))
        ok = bool(back) and all(r.success for r in back)
        return reply(
            back,
            ok,
            "rolled back" if ok else f"ROLLBACK FAILED: {said(back)}",
            merge_steps(back),
            rolled_back=ok,
            safe=ok,
        )
    ready = await send(ask(prepare_only=True))
    if not ready or not all(r.success for r in ready):
        return reply(ready, False, said(ready))
    if obj.prepare_only or all(r.message == SAME for r in ready):
        return reply(ready, True, SAME if ready[0].message == SAME else "ready")
    try:
        staged = await send(ask(phase="stage"))
        steps = merge_steps(staged)
        if staged and all(r.success for r in staged):
            done = await send(ask(phase="commit"))
            steps.update(merge_steps(done))
            if done and all(r.success for r in done):
                on_switched()
                return reply(done, True, "ok", steps)
            return reply(done, False, said(done), steps, safe=False)
    except BaseException:
        # cancelled or broken between the phases: do not leave the ranks staged
        await send(ask(phase="abort"))
        raise
    back = await send(ask(phase="abort"))
    steps.update(merge_steps(back))
    ok = bool(back) and all(r.success for r in back)
    return reply(
        back,
        False,
        f"{said(staged)}; "
        + (
            "rolled back, same role and shape as before"
            if ok
            else f"ROLLBACK FAILED: {said(back)}"
        ),
        steps,
        rolled_back=ok,
        safe=ok,
    )
