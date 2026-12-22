# SPDX-License-Identifier: Apache-2.0
"""One rank's Muse Spark launches on gfx950, TLX kernels (``--enable-amd-monokernel tlx``).

The runner the spec's forward drives (``spec._TlxBuilt``): ``launch`` takes a decoder
layer's ``(stream, attn_input)``, the fp32 residual rows and the layer's bf16 attention
input, and hands on the next pair. Layers 1-60 run one persistent launch each of the
TLX layer kernel (``kernels/``, vendored): q | k | v | gate, the KV write and the
attention over the cache, o_proj with its TP reduction, the residual
gate, the router and top-8, the pooler, the MXFP4 experts on this rank's slices of every
expert, the unpooler and the FFN boundary. Layers 0 and 61 (bf16 experts) run SGLang's
own layer.

Between two kernel layers a rank keeps only its 1024 hidden columns of the residual
(``_owned``) and hands the caller's ``stream`` back unread; a launch whose next layer
is SGLang's, whose output a DFlash2 draft reads, or that check mode compares writes the
whole rows into ``stream`` (``whole_rows``).

What the launch reads of SGLang (``launch``; the glue below is CPU-tested):

* each row's key count (``row_lengths``): a verify's ``seq_lens`` exclude its draft
  rows, a decode step's include its row;
* the rows' KV slots (``write_slots``): ``out_cache_loc``, through
  ``full_to_swa_index_mapping`` on a sliding layer (its own SWA pool);
* the request's page table: ``forward_metadata.kv_indices`` (full layers) or
  ``.swa_page_table`` (sliding layers), in pages of ``--page-size`` keys;
* the layer's K and V caches, ``[slots, 2, 64]`` FP8 e4m3 at unit scale in 16-key pages
  (the cookbook's) or BF16 in 64-key pages, the format compiled in
  at the build (``kv_format``), with SGLang's sliding window (``sliding_window - 1``).

The launches' mailboxes are one ``PeerBuffer`` (``common/peer.py``: every rank's
address in ``peers.addresses``, the kernels' peer bases, the scratch at offset 0 of
each). A launch's tag is ``step * LAYER_SLOTS + layer + 1``, ``step`` an int32 the host
moves on after a step's last launch, in the graph. A wait traps (``s_trap 2``) after
``MAX_RETRIES`` polls (``retries_for``: at least min(the server's deadline, ~8 s)).

Every launch variant compiles at the build (``precompile``; the spec then puts the ranks
through one CPU barrier), so a launch only launches. The experts' slices are built at
the first bind (``experts.tp_slices``, collective, eager), from the memory SGLang leaves
outside its static fraction. They are gathered from SGLang's stored MXFP4 experts, which
SGLang keeps beside its a4w4 copy for a monokernel: unless its own MoE reads them
(:func:`sglang_reads_stored_experts`, never in upstream SGLang), they wait in host
memory from the build to that bind (``_stage_stored_experts``), so SGLang sizes the KV
cache as without the monokernel.

No compile while serving: a launch's Triton key holds no value that changes from step
to step. The layer (``layer``) and the code range are ``do_not_specialize``; every other
int is the same at every launch (the experts' strides, ``TABLE_STRIDE``, the tap's
zeros); the step's tag is read from a tensor. What remains are the tensors' dtypes, 16-byte
alignment and, on AMD, whether a tensor's storage is within 2 GiB (buffer ops): the
build's stand-ins are small and aligned like the per-step tensors (SGLang's caching
allocator), but a KV cache or an expert slice may be larger, so the first bind compiles
every layer's variants again on its real caches and experts (a cache hit when the key is
the same). After that a compile is a bug: ``end_step`` (eager steps) logs an error when the
kernel's compiled binaries grew (``jit_entries``).

``SGLANG_AMD_MONO_MUSE_KERNELS=0`` (stage 0) runs every layer on SGLang's modules
through this runner.

The fail-stop test hook (``SGLANG_AMD_MONO_FAULT_INJECT=rank:site[:after]``, the format
of ``common/guard.fault_injection``) is host-side here, so the kernels compile the same
with it or without it: at site ``FAULT_SKIP_LAUNCH`` the armed rank enqueues no kernel
for its launch after ``after`` launches (``fault_skip``). Its peers' polls for that
launch then trap at their deadline, and the armed rank's next launch traps waiting for
them. The count is of ``_launch_layer`` calls, eager or captured: a graph captured
around the skipped launch replays without it.
"""

from __future__ import annotations

import dataclasses
import logging
import os

import torch

from sgl_amd_mono.muse_spark.muse_tlx import DEFAULT_RETRIES
from sgl_amd_mono.muse_spark.muse_tlx.setup import setup_phase

logger = logging.getLogger(__name__)

# The SGLang names the runner reads, by file under the sglang package;
# test/unit/test_contract.py pins them.
SGLANG_READS = {
    "srt/layers/attention/aiter_backend.py": (
        "AiterAttnBackend",
        "page_size",
        "kv_cache_dtype",
        "use_sliding_window_kv_pool",
        "forward_metadata",
        "max_num_pages",
        "swa_page_table",
        "kv_indices",
        "k_scale",
        "v_scale",
    ),
    "srt/mem_cache/swa_memory_pool.py": (
        "SWAKVPool",
        "layers_mapping",
        "get_kv_buffer",
        "full_to_swa_index_mapping",
    ),
    "srt/rocm_muse_spark/model.py": (
        "forward(attn_input)",
        "forward(ffn_boundary)",
        "forward(pre_norm_dtype)",
        "self_attn",
        "attn",
        "mlp",
        "experts",
        "w13_weight",
        "w2_weight",
        "w13_weight_scale",
        "w2_weight_scale",
        "local_expert_start",
    ),
    "srt/layers/radix_attention.py": ("sliding_window_size", "layer_id"),
    "srt/model_executor/forward_batch_info.py": (
        "out_cache_loc",
        "seq_lens",
        "forward_mode",
    ),
    # ForwardMode and CaptureHiddenMode, in forward_batch_info.py before forward_mode.py
    "srt/model_executor/forward_mode.py|srt/model_executor/forward_batch_info.py": (
        "is_target_verify",
    ),
}

HIDDEN = 8192
HEAD_DIM = 64
LOCAL_KV_HEADS = 2  # 16 / TP8
Q_K = 1024  # 16 local q heads x HEAD_DIM
WORLD = 8
OWNED = HIDDEN // WORLD  # a rank's residual columns between two kernel layers
WINDOW = 2047  # a sliding layer attends to sliding_window - 1 keys (SGLang's, FlyDSL's)
# The rows a launch serves: up to 16 one-token decode requests (the kernel's per-kind mode,
# ``layer.served_multi_req``: full layers share their attention tasks out over the rows by
# their keys, sliding layers run the request loop), or one DFlash2 verify of 8.
MAX_REQUESTS = 16
CHAIN_ROWS = 16
MAX_ROWS = 64  # the widest step the spec routes (the check-mode q / o are sized for it)
LAYER_SLOTS = 64  # mailbox tags: step * LAYER_SLOTS + layer + 1 (kernels/plan.py)
# A poll's retry takes at least ~0.12 us on MI350X (kernels/mailbox.py), so a wait traps
# after at least RETRY_S x MAX_RETRIES; the kernels' default 2**26 is ~8 s
RETRY_S = 0.12e-6
# One request's page table: the launch reads its row 0 only, so the row stride it takes
# is a constant (one compiled variant whatever the table's width). Several requests' rows
# are copied into the runner's tables of a fixed row stride (``_tables``), a multiple of
# 16 as this one: Triton specializes an int on its divisibility by 16, so both strides
# share the compiled variants.
TABLE_STRIDE = 16
FP8_CACHE = torch.float8_e4m3fn
# (cache dtype, keys a page) the kernels read: the cookbook's FP8 caches, or BF16 in 64-key pages
CACHES = frozenset({(FP8_CACHE, 16), (torch.bfloat16, 64)})
_KV_DTYPES = {
    "fp8_e4m3": FP8_CACHE,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}

# SGLANG_AMD_MONO_MUSE_KERNELS=0: every layer on SGLang's modules (stage 0), as for FlyDSL
USE_KERNELS = os.environ.get("SGLANG_AMD_MONO_MUSE_KERNELS", "1") == "1"

# the stored MXFP4 expert tensors SGLang keeps beside its a4w4 preshuffled copy for a monokernel
STORED_EXPERTS = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")


def _to_host(t: torch.Tensor) -> torch.Tensor:
    return t.to("cpu")


def sglang_reads_stored_experts() -> bool:
    """Whether SGLang's own MoE reads the stored MXFP4 experts. Upstream SGLang never does:
    its Muse Spark MoE reads the a4w4 preshuffled copy, and the stored one is the
    monokernel's alone (``model._a4w4_keeps_native``), so this is always false there. A
    SGLang build with the ROCm Muse Spark ``tlx_ops`` module routes its MoE to the stored
    experts under ``SGLANG_TLX_MOE_A16W4=1`` (read here as that module reads it); the
    stored experts must then stay on the device. Not a switch of this plugin."""
    return os.environ.get("SGLANG_TLX_MOE_A16W4", "0") == "1"


CHECK = os.environ.get("SGLANG_AMD_MONO_CHECK", "0") == "1"

# SGLANG_AMD_MONO_FAULT_INJECT's one site in the TLX runner: the armed rank skips a launch
FAULT_SKIP_LAUNCH = 1


def fault_injection(rank: int) -> tuple[int, int] | None:
    """This rank's test fault injection from ``SGLANG_AMD_MONO_FAULT_INJECT``
    (``rank:site[:after]``): (site, after), or None. ``common/guard.fault_injection``'s
    parse, repeated here because guard imports FlyDSL, which a TLX image may not have."""
    spec = os.environ.get("SGLANG_AMD_MONO_FAULT_INJECT", "")
    if not spec:
        return None
    r, site, after = (spec.split(":") + ["0", "0"])[:3]
    if int(r) != rank:
        return None
    if int(site or 0) != FAULT_SKIP_LAUNCH:
        raise ValueError(
            f"SGLANG_AMD_MONO_FAULT_INJECT={spec}: the TLX runner's one site is "
            f"{FAULT_SKIP_LAUNCH} (skip a launch)"
        )
    return int(site), int(after or 0)


def capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def no_capture(what: str) -> None:
    """Raise inside a CUDA graph capture: builds, binds and allocations run eagerly."""
    if capturing():
        raise RuntimeError(f"Muse Spark TLX monokernels: {what} inside a graph capture")


def max_requests(q_len: int) -> int:
    """The requests a launch takes: up to ``MAX_REQUESTS`` one-token decode requests, or
    one DFlash2 verify of ``q_len`` rows."""
    return MAX_REQUESTS if q_len == 1 else 1


def kv_format(kv_cache_dtype, page_size: int, window: int = WINDOW) -> tuple:
    """The launches' KV format ``(cache dtype, keys a page, sliding window)`` from
    ``--kv-cache-dtype`` (a name or a dtype) and ``--page-size``; raises on a cache the
    kernels do not read."""
    dtype = _KV_DTYPES.get(kv_cache_dtype, kv_cache_dtype)
    if (dtype, int(page_size)) not in CACHES:
        raise ValueError(
            f"KV cache {kv_cache_dtype} in {page_size}-key pages: the TLX kernels read "
            f"{sorted((str(d), p) for d, p in CACHES)}"
        )
    return dtype, int(page_size), int(window)


def retries_for(seconds) -> int:
    """The polls' retries before a trap: the kernels' ~8 s, or fewer for a shorter
    deadline (a retry takes at least ``RETRY_S``, so the trap comes after at least
    min(deadline, ~8 s); the s_memrealtime deadline of FlyDSL's guard is a follow-up)."""
    if seconds is None:
        return DEFAULT_RETRIES
    return max(1, min(DEFAULT_RETRIES, int(seconds / RETRY_S)))


def row_lengths(
    seq_lens: torch.Tensor, rows: int, q_len: int, verify: bool
) -> torch.Tensor:
    """Each row's key count (its own key included), as the launch reads them: SGLang's
    verify ``seq_lens`` count a request's keys before its ``q_len`` draft rows, a decode
    step's include its row. Graph safe (device ops only)."""
    n = rows // q_len
    lens = seq_lens[:n] + (q_len if verify else 0)
    if q_len == 1:
        return lens.to(torch.int32)
    steps = torch.arange(1 - q_len, 1, dtype=lens.dtype, device=lens.device)
    return (lens[:, None] + steps[None, :]).reshape(-1).to(torch.int32)


def write_slots(out_cache_loc: torch.Tensor, rows: int, swa_map) -> torch.Tensor:
    """The rows' KV write slots (int32) in a layer's pool: SGLang's full-pool slots, or
    (a sliding layer) their SWA pool slots through the full-to-SWA table."""
    slots = out_cache_loc[:rows]
    if swa_map is not None:
        slots = swa_map[slots.clamp_min(0)]
    return slots.to(torch.int32)


def page_table(meta, is_swa: bool, requests: int) -> torch.Tensor:
    """The requests' page tables of a layer's pool (int32 ``[requests, pages]``, page
    ids in ``--page-size`` keys, indexed by absolute position)."""
    table = meta.swa_page_table if is_swa else meta.kv_indices
    if (
        table is None
        or table.dtype != torch.int32
        or table.dim() != 2
        or table.shape[0] < requests
        or table.stride(1) != 1
    ):
        raise RuntimeError(f"Muse Spark TLX launch: {'SWA' if is_swa else 'full'} page table {None if table is None else (table.dtype, tuple(table.shape), table.stride())}")  # fmt: skip
    return table[:requests]


def whole_rows(i: int, kernel_layers, tapped: bool, checked: bool) -> bool:
    """Whether layer ``i``'s launch writes whole residual rows (into the caller's
    ``stream``): its next layer is SGLang's, a DFlash2 draft reads its output, or check
    mode compares it. Else it keeps the rank's 1024 owned columns for the next launch."""
    return i + 1 not in kernel_layers or tapped or checked


def owned(rank: int) -> slice:
    """Rank ``rank``'s residual columns between two kernel layers."""
    return slice(rank * OWNED, (rank + 1) * OWNED)


class MuseTlxRunner:
    """The buffers, kernels and launches of one TP rank's Muse Spark layers (TLX)."""

    def __init__(self, *, modules, boundaries, rank: int, npes: int, cpu_group, device, device_group=None, kv=None, copies=None):  # fmt: skip
        assert len(modules) == len(boundaries) <= LAYER_SLOTS
        self.modules, self.boundaries = list(modules), list(boundaries)
        self.rank, self.npes, self.device = rank, npes, torch.device(device)
        self.cpu_group, self.device_group = cpu_group, device_group
        self.use_kernels = USE_KERNELS
        # the layers a launch runs: every layer but the bf16-expert ends
        self.kernel_layers = frozenset(range(1, len(self.modules) - 1))
        # the launches' (cache dtype, keys a page, window): the build's, from the server args
        self.kv = kv
        self.deadline_s = None
        self.retries = DEFAULT_RETRIES
        # the fail-stop test hook (``fault_skip``) and the launches it counts
        self.fault = fault_injection(rank)
        self.launches = 0
        self._owned = (
            None  # [rows, OWNED] fp32: the residual columns the last launch wrote
        )
        self._ops = (
            None  # this step's (rows, q_len, row lengths, full slots, SWA slots)
        )
        self._positions_checked = False
        self.peers = None
        self.scratch = None
        self.layers = None  # by kernel layer: its pack.LayerWeights
        self.backend = None
        self.pool = None
        self.caches = None  # per layer: (k cache, v cache, is a sliding layer)
        self.swa_map = None
        self.windows = None
        self._tables = None  # [2, MAX_REQUESTS, pages] int32: full / SWA page tables of a multi-request step
        self._compiled: set = set()
        self._jit_entries = None  # the kernel's compiled binaries after the bind
        with setup_phase(self.cpu_group, self.npes, "buffer preparation"):
            self.step = torch.zeros(1, dtype=torch.int32, device=self.device)
            if self.use_kernels:
                if self.kv is None:
                    raise ValueError("Muse Spark TLX monokernels: the build passes the KV format")  # fmt: skip
                # before SGLang sizes the KV cache: the dense packs, the residual hand-off and
                # the mailboxes count against the static fraction; the experts wait for ``bind``
                self.layers = self._pack_layers(copies if copies is not None else {})
            self._host_layers: set = (
                set()
            )  # kernel layers whose stored experts wait in host memory
            if not sglang_reads_stored_experts():
                self._stage_stored_experts(keep=self.use_kernels)
            if self.use_kernels:
                f32, bf16, dev = torch.float32, torch.bfloat16, self.device
                # ping-pong by layer parity: a launch's outputs never alias its inputs
                self._own = torch.zeros(2, CHAIN_ROWS, OWNED, dtype=f32, device=dev)
                self._attn = torch.zeros(2, CHAIN_ROWS, HIDDEN, dtype=bf16, device=dev)
                nbytes = self._scratch_bytes()
        if self.use_kernels:
            from sgl_amd_mono.common.peer import PeerBuffer

            # the handshake is collective: every rank gets here (attach agreed first)
            self.peers = PeerBuffer(nbytes, cpu_group, rank, npes, self.device)
            with setup_phase(self.cpu_group, self.npes, "mailbox initialization"):
                self.peers.bytes.zero_()
                # the zeroing completes before the build finishes, so no rank's
                # first launch can find a peer's mailboxes not yet zeroed (CPU: the unit tests)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                self.scratch = self.peers.bytes[:nbytes].view(torch.int64)

    # ---------------------------------------------------------------- kernels
    @staticmethod
    def _kernels():
        """The vendored TLX layer module (imports TLX: GPU images only)."""
        from sgl_amd_mono.muse_spark.muse_tlx.kernels.muse_spark import layer

        return layer

    def _is_full(self, i: int) -> bool:
        return self.modules[i].self_attn.attn.sliding_window_size in (None, -1, 0)

    def _scratch_bytes(self) -> int:
        """The mailbox scratch of the widest launch: every plan of up to ``CHAIN_ROWS``
        rows, one request's or one-token requests' (the kernel's per-kind mode), lays its
        regions out alike for both kinds of layer (``layer_plan``)."""
        layer = self._kernels()
        pairs = max(
            layer.layer_plan(
                full,
                rows,
                chain,
                True,  # own_qkvg
                False,  # next_qkvg
                False,  # bf16_experts
                layer.served_multi_req(full, rows, chain),
            ).scratch_pairs  # fmt: skip
            for full in (False, True)
            for rows in range(1, CHAIN_ROWS + 1)
            for chain in {rows, 1}
        )
        return pairs * 8

    def _pack_layers(self, copies: dict) -> dict:
        """Per kernel layer, the operands the launch reads besides the experts
        (``pack.pack_layer``: N16 tiles of q | k | v | gate, o_proj and this rank's
        pooler / unpooler rows, ~71 MB a layer; the router columns of its hidden
        columns, the norm gains, the residual gate coefficients)."""
        from sgl_amd_mono.muse_spark.muse_tlx.pack import pack_layer

        tables = [
            m.self_attn.rotary_emb.cos_sin_cache.data
            for m in self.modules
            if m.self_attn.rotary_emb is not None
        ]
        if not tables:
            raise RuntimeError("Muse Spark TLX monokernels: no rotary table")
        return {
            i: pack_layer(
                self.modules[i], self.modules[i + 1], i, self.rank, tables[0], copies
            )  # fmt: skip
            for i in sorted(self.kernel_layers)
        }

    def _stage_stored_experts(self, keep: bool) -> None:
        """Drop the kernel layers' stored MXFP4 experts from the device before SGLang sizes
        the KV cache, so the server holds the experts as a server without the monokernel
        does: SGLang keeps them beside its a4w4 preshuffled copy only for a monokernel,
        and (:func:`sglang_reads_stored_experts` false) its own paths read the preshuffled
        copy once ``native_dropped`` is set
        (``mxfp4_moe.prepare_a4w4_weights(keep_native=False)``).
        ``keep``: the launches' slices are gathered from them at the first bind, so they
        wait in host memory until then (``_build_experts``); else they go."""
        import time

        t0, moved = time.time(), 0
        for i in sorted(self.kernel_layers):
            experts = getattr(getattr(self.modules[i], "mlp", None), "experts", None)
            params = [getattr(experts, n, None) for n in STORED_EXPERTS]
            if (
                experts is None
                or getattr(experts, "native_dropped", True)
                or any(p is None or p.numel() == 0 for p in params)
            ):
                continue
            for p in params:
                moved += p.numel() * p.element_size()
                p.data = _to_host(p.data) if keep else p.data.new_empty(0)
            experts.native_dropped = True
            if keep:
                self._host_layers.add(i)
        if moved:
            torch.cuda.empty_cache()
            logger.info(
                "Muse Spark TLX monokernels: rank %d stored experts %.1f GiB %s in %.1f s "
                "(%s)",
                self.rank, moved / 2**30,
                "moved to host for the first bind" if keep else "dropped",
                time.time() - t0,
                (
                    "reduces live GPU bytes in the build log; first bind allocates the TLX slices"
                    if keep else "SGLang's MoE reads its a4w4 copy"
                ),
            )  # fmt: skip

    def _build_experts(self) -> None:
        """This rank's slices of every expert for every kernel layer (MoE TP8 / EP1 out
        of the server's EP8 experts, ``experts.tp_slices``: w2 sliced along K, in the
        kernels' MXFP4 layout), ~0.8 GiB a layer. Collective and eager (the first
        bind); the ranks first agree that the memory outside SGLang's static fraction
        holds them, so no rank runs out of memory inside an all-to-all."""
        import time

        import torch.distributed as dist

        from sgl_amd_mono.muse_spark.muse_tlx import experts as ex

        with setup_phase(self.cpu_group, self.npes, "expert memory check"):
            lay = ex.prepared_layout(self.npes)
            per_layer = ex.layer_bytes(self.npes)
            # + one layer's temporaries (and its stored experts, when they come from host)
            need = per_layer * len(self.kernel_layers) + (6 if self._host_layers else 4) * per_layer  # fmt: skip
            free = torch.cuda.mem_get_info(self.device)[0]
            free += torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)  # fmt: skip
            ok = torch.tensor([int(free >= need)], dtype=torch.int32)
        if self.npes > 1:
            dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=self.cpu_group)
        if not ok.item():
            raise RuntimeError(
                f"Muse Spark TLX monokernels: the expert slices need {need / 2**30:.1f} GiB "
                f"outside SGLang's static fraction, rank {self.rank} has {free / 2**30:.1f} GiB "
                "(or another rank less): lower --mem-fraction-static"
            )
        with setup_phase(self.cpu_group, self.npes, "expert layout"):
            for i in sorted(self.kernel_layers):
                experts = self.modules[i].mlp.experts
                start = int(self.modules[i].mlp.local_expert_start)
                local = experts.w13_weight.shape[0]
                if local * self.npes != ex.EXPERTS or start != self.rank * local:
                    raise ValueError(f"layer {i}: {local} experts a rank from {start} on rank {self.rank}: the slices take EP's contiguous {ex.EXPERTS // self.npes} a rank")  # fmt: skip
        t0 = time.time()
        for i in sorted(self.kernel_layers):
            experts = self.modules[i].mlp.experts
            on_host = i in self._host_layers
            got = ex.tp_slices(experts, self.rank, self.npes, self.device_group, self.device if on_host else None, cpu_group=self.cpu_group)  # fmt: skip
            with setup_phase(self.cpu_group, self.npes, f"layer {i} expert pack"):
                if on_host:  # their only reader: the host copy goes
                    for n in STORED_EXPERTS:
                        p = getattr(experts, n)
                        p.data = p.data.new_empty(0)
                for t, (name, (shape, stride)) in zip(got, lay.items()):
                    if tuple(t.shape) != shape or t.stride() != stride:
                        raise RuntimeError(f"layer {i} {name}: {tuple(t.shape)} {t.stride()}, compiled for {shape} {stride}")  # fmt: skip
                self.layers[i] = dataclasses.replace(self.layers[i], experts=got)
        with setup_phase(self.cpu_group, self.npes, "expert pack synchronization"):
            torch.cuda.synchronize(self.device)
        logger.info(
            "Muse Spark TLX monokernels: rank %d expert slices %.1f GiB in %.1f s",
            self.rank, per_layer * len(self.kernel_layers) / 2**30, time.time() - t0,
        )  # fmt: skip

    def jit_entries(self) -> int:
        """The layer kernel's compiled binaries in this process (Triton's in-memory cache,
        every device): a launch whose key is new adds one."""
        layer = self._kernels()
        caches = layer.tlx_muse_spark_layer_gfx950.device_caches
        return sum(len(c[0]) for c in caches.values())

    def _call(self, i: int, *, full: bool, rows: int, chain: int, whole: bool, ops, compile_only: bool):  # fmt: skip
        """``kernels.muse_spark.layer.launch_layer`` of layer ``i`` (``ops``: the pack's
        ``kernel_args``) on the current stream: ``rows`` rows of requests of ``chain``
        (1: one-token decode requests, in the kernel's per-kind mode)."""
        layer = self._kernels()
        attn_ops, moe_ops = ops
        return layer.launch_layer(
            self.scratch, self.step, i, self.peers.addresses, attn_ops, moe_ops,
            None, None,  # tap, tap_slot: a tapped launch writes whole rows, copied to the aux
            None, None, None,  # proj_in, proj_out, next_qkvg: fused next-layer QKV projection (not enabled by the runner yet)
            self.rank, full, rows, chain,
            whole, False,  # bf16_experts: layers 1-60 are MXFP4
            compile_only,
            multi_req=None,  # the per-kind mode (layer.served_multi_req)
            kv_page=self.kv[1], window=self.kv[2], max_retries=self.retries,
        )  # fmt: skip

    def _layers_of(self, key: tuple) -> list:
        """The kernel layers that launch variant ``key`` serves."""
        full = key[0]
        return [j for j in sorted(self.kernel_layers) if self.layers[j].full == full]

    def _compile(self, key: tuple, i: int | None = None, bound: bool = False) -> None:
        """Compile one launch variant ``(full, rows, chain, whole)`` for this process
        without running it (layer ``i``, its first layer by default), on stand-in operands
        of the served dtypes, alignments and strides (Triton specializes on them): the
        experts' from ``prepared_layout``, the page table's row stride the constant
        ``TABLE_STRIDE``. ``bound``: on the layer's real caches and expert slices (their
        storage sizes are in the key on AMD), the per-step tensors still stand-ins."""
        from sgl_amd_mono.muse_spark.muse_tlx.experts import prepared_layout

        full, rows, chain, whole = key
        if i is None:
            i = self._layers_of(key)[0]
        w, dev = self.layers[i], self.device

        def stand_in(dtype, stride=(1,)):
            return torch.zeros(64, dtype=dtype, device=dev).as_strided((1,) * len(stride), stride)  # fmt: skip

        if bound:
            experts = w.experts
            k_cache, v_cache = self.caches[i][:2]
        else:
            experts = tuple(stand_in(torch.uint8, stride) for _, stride in prepared_layout(self.npes).values())  # fmt: skip
            k_cache, v_cache = stand_in(self.kv[0]), stand_in(self.kv[0])
        # several requests read the runner's tables (``_step_tables``): at the bind, their
        # row stride (Triton keys it as TABLE_STRIDE, both multiples of 16)
        stride = self._tables.stride(1) if bound and rows // chain > 1 else TABLE_STRIDE
        ops = w.kernel_args(
            h=stand_in(torch.float32), a=stand_in(torch.bfloat16), seq_len=stand_in(torch.int32),
            slot=stand_in(torch.int32), page_table=stand_in(torch.int32), table_stride=stride,
            k_cache=k_cache, v_cache=v_cache, h_out=stand_in(torch.float32),
            a_out=stand_in(torch.bfloat16), experts=experts,
        )  # fmt: skip
        self._call(i, full=full, rows=rows, chain=chain, whole=whole, ops=ops, compile_only=True)  # fmt: skip

    def _compile_bound(self) -> None:
        """The bind's compiles: every layer's variants on its real caches and experts
        (cache hits unless a storage over 2 GiB changes the key), then the count
        ``end_step`` watches."""
        import time

        t0, before = time.time(), self.jit_entries()
        for key in sorted(self._compiled):
            for i in self._layers_of(key):
                self._compile(key, i, bound=True)
        self._jit_entries = self.jit_entries()
        if self._jit_entries != before:
            logger.warning(
                "Muse Spark TLX monokernels: rank %d compiled %d variants again at the bind (%.1f s): a cache or an expert slice is not within 2 GiB",
                self.rank, self._jit_entries - before, time.time() - t0,
            )  # fmt: skip

    def _launch_layer(
        self, i: int, *, rows: int, chain: int, whole: bool, **operands
    ) -> None:
        """Layer ``i``'s persistent launch on the current stream (graph capturable)."""
        if self.fault_skip():
            return
        w = self.layers[i]
        self._call(i, full=w.full, rows=rows, chain=chain, whole=whole, ops=w.kernel_args(**operands), compile_only=False)  # fmt: skip

    def fault_skip(self) -> bool:
        """Count a launch; whether the fail-stop test hook skips it: on the armed rank,
        the launch after ``after`` launches (``SGLANG_AMD_MONO_FAULT_INJECT``)."""
        n, self.launches = self.launches, self.launches + 1
        if self.fault is None or n != self.fault[1]:
            return False
        logger.warning(
            "Muse Spark TLX monokernels: rank %d skips launch %d (SGLANG_AMD_MONO_FAULT_INJECT)",
            self.rank, n,
        )  # fmt: skip
        return True

    def set_deadline(self, seconds: float) -> None:
        """Every wait's deadline: the polls' retries (``retries_for``), compiled in."""
        self.deadline_s = float(seconds)
        self.retries = retries_for(seconds)

    def variants(self, rows: int, q_len: int) -> set:
        """The launch variants a step of ``rows`` rows can run, ``(full, rows, chain
        (q_len), whole rows out)``: whole rows before SGLang's layer 61, a DFlash2
        tap (the taps are set after the build, so every kind compiles both) or in check
        mode. Graph capture suppresses the checks, so it can use the owned-column
        variant even when check mode is enabled."""
        if not (
            self.use_kernels
            and rows <= CHAIN_ROWS
            and rows % q_len == 0
            and rows // q_len <= max_requests(q_len)
        ):
            return set()
        out = set()
        for i in sorted(self.kernel_layers):
            full = self._is_full(i)
            out.add((full, rows, q_len, True))
            if i + 1 in self.kernel_layers:
                out.add((full, rows, q_len, False))
        return out

    def precompile(self, rows: int, q_len: int = 1) -> None:
        """Compile every launch variant of a width (the spec agrees on the result:
        a first launch must not wait on a rank still compiling)."""
        no_capture("a compile")
        for key in sorted(self.variants(rows, q_len)):
            if key not in self._compiled:
                self._compile(key)
                self._compiled.add(key)

    # ---------------------------------------------------------------- caches
    def cache_reasons(self, backend, pool) -> list[str]:
        """Why the kernels cannot read this backend's caches (empty: they can)."""
        from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend

        if not isinstance(backend, AiterAttnBackend):
            return [
                f"attention backend {type(backend).__name__}, the kernels read the aiter backend's caches"
            ]
        why = []
        if (backend.kv_cache_dtype, backend.page_size) not in CACHES:
            why.append(
                f"KV cache {backend.kv_cache_dtype} in {backend.page_size}-key pages, "
                f"the kernels read {sorted((str(d), p) for d, p in CACHES)}"
            )
        elif (
            self.kv is not None
            and (backend.kv_cache_dtype, backend.page_size) != self.kv[:2]
        ):
            why.append(f"KV cache {backend.kv_cache_dtype} in {backend.page_size}-key pages, the launches were compiled for {self.kv[:2]}")  # fmt: skip
        if not backend.use_sliding_window_kv_pool or type(pool).__name__ != "SWAKVPool":
            return why + [
                f"KV pool {type(pool).__name__}, the kernels read the sliding-window pool"
            ]
        m = pool.full_to_swa_index_mapping
        if (
            m is None
            or m.dtype not in (torch.int32, torch.int64)
            or not m.is_contiguous()
        ):
            why.append("no contiguous int32 / int64 full-to-SWA slot table")
        for name in ("k_scale", "v_scale"):
            s = getattr(backend, name, None)
            if s is not None and (
                not isinstance(s, torch.Tensor) or s.numel() != 1 or float(s) != 1.0
            ):
                why.append(f"backend {name} {s}: the kernels read fp8 at unit scale")
        for i, layer in enumerate(self.modules):
            attn = layer.self_attn.attn
            _, is_swa = pool.layers_mapping[attn.layer_id]
            if is_swa != (attn.sliding_window_size == WINDOW):
                why.append(f"layer {i}: pool {'sliding' if is_swa else 'full'} vs window {attn.sliding_window_size}")  # fmt: skip
            k, v = pool.get_kv_buffer(attn.layer_id)
            for t, what in ((k, "K"), (v, "V")):
                if not (t.is_contiguous() and t.dim() == 3 and tuple(t.shape[-2:]) == (LOCAL_KV_HEADS, HEAD_DIM)):  # fmt: skip
                    why.append(f"layer {i} {what} cache: {t.dtype} {tuple(t.shape)} {t.stride()}, want contiguous [*, {LOCAL_KV_HEADS}, {HEAD_DIM}]")  # fmt: skip
                elif t.dtype != backend.kv_cache_dtype:
                    why.append(f"layer {i} {what} cache: {t.dtype}, the backend's {backend.kv_cache_dtype}")  # fmt: skip
        return why

    def bind(self, backend, pool) -> None:
        """The layers' caches, windows and the SWA slot table, after SGLang sized them;
        the expert slices (collective, eager: the first routed forward)."""
        with setup_phase(self.cpu_group, self.npes, "cache binding"):
            no_capture("the caches bound")
            self.caches, self.windows = [], []
            for layer in self.modules:
                attn = layer.self_attn.attn
                _, is_swa = pool.layers_mapping[attn.layer_id]
                k, v = pool.get_kv_buffer(attn.layer_id)
                self.caches.append((k, v, bool(is_swa)))
                w = int(attn.sliding_window_size or -1)
                self.windows.append(w if w > 0 else 0)
            self.swa_map = pool.full_to_swa_index_mapping
            if self.use_kernels and self._tables is None:
                # a multi-request step's page tables at a fixed row stride (``TABLE_STRIDE``)
                pages = -(-int(backend.max_num_pages) // 16) * 16
                self._tables = torch.zeros(2, MAX_REQUESTS, pages, dtype=torch.int32, device=self.device)  # fmt: skip
            if self.use_kernels and self.kv[2] not in {
                w for w in self.windows if w > 0
            }:
                raise RuntimeError(f"Muse Spark TLX monokernels: sliding window {sorted(set(self.windows))}, compiled for {self.kv[2]}")  # fmt: skip
        if self.use_kernels:
            if any(w.experts is None for w in self.layers.values()):
                self._build_experts()
            with setup_phase(self.cpu_group, self.npes, "bound precompile"):
                self._compile_bound()
        self.backend, self.pool = backend, pool

    # ---------------------------------------------------------------- launches
    def _step_ops(self, rows: int, q_len: int, forward_batch) -> tuple:
        """This step's row lengths and full / SWA write slots (int32 ``[rows]``), made at
        its first kernel launch (in the graph when capturing) and shared by its layers."""
        if self._ops is None:
            verify = forward_batch.forward_mode.is_target_verify()
            loc = forward_batch.out_cache_loc
            self._ops = (
                rows,
                q_len,
                row_lengths(forward_batch.seq_lens, rows, q_len, verify),
                write_slots(loc, rows, None),
                write_slots(loc, rows, self.swa_map),
                self._step_tables(rows // q_len),
            )
        if self._ops[:2] != (rows, q_len):
            raise RuntimeError(f"Muse Spark TLX launch: {rows} rows of {q_len} in a step of {self._ops[:2]}")  # fmt: skip
        return self._ops[2:]

    def _step_tables(self, requests: int) -> tuple:
        """This step's (full, SWA) page tables and their row stride: one request's
        SGLang tables as they are (row 0 read), several requests' copied into
        ``_tables`` (a fixed row stride, so every step shares the compiled variants)."""
        meta = self.backend.forward_metadata
        if requests == 1:
            return page_table(meta, False, 1), page_table(meta, True, 1), TABLE_STRIDE
        out = []
        for k, is_swa in enumerate((False, True)):
            src = page_table(meta, is_swa, requests)
            if src.shape[1] > self._tables.shape[2]:
                raise RuntimeError(f"Muse Spark TLX launch: {'SWA' if is_swa else 'full'} page table of {src.shape[1]} pages, the runner's hold {self._tables.shape[2]}")  # fmt: skip
            dst = self._tables[k, :requests]
            dst[:, : src.shape[1]].copy_(src)
            out.append(dst)
        return out[0], out[1], self._tables.stride(1)

    def _check_positions(self, positions, seq_len, rows: int) -> None:
        """Check mode, the first step: the launch derives positions from the row lengths
        (``seq_len - 1``); SGLang's positions must agree."""
        if self._positions_checked or positions is None:
            return
        self._positions_checked = True
        got = positions[:rows].to(torch.int64).cpu()
        want = seq_len.to(torch.int64).cpu() - 1
        if not torch.equal(got, want):
            logger.warning("monokernel tlx check: positions %s, the launch's seq_len - 1 %s", got.tolist(), want.tolist())  # fmt: skip

    def launch(
        self,
        *,
        i: int,
        rows: int,
        q_len: int,
        positions,
        forward_batch,
        stream,
        attn_input,
        pre_norm_dtype,
        aux=None,
        aux_slot: int = -1,
    ):
        """Layer ``i`` on ``rows`` rows (``q_len`` a request): (stream, next layer's
        attention input). With ``aux`` and ``aux_slot >= 0``, the layer's residual out
        (bf16) goes to ``aux[:, slot * HIDDEN : (slot + 1) * HIDDEN]``."""
        if i == 0 and self._ops is not None:
            # A prior step stopped before end_step. Retire its metadata and its
            # mailbox tag before any layer in this attempt uses them.
            self._advance_step()
        if not (self.use_kernels and i in self.kernel_layers and rows % q_len == 0):
            # (a kernel layer's successor: the launch wrote whole rows, ``_owned`` is None)
            assert self._owned is None, f"layer {i}: residual columns still owned"
            out = self.modules[i](
                positions, stream, forward_batch, attn_input=attn_input,
                ffn_boundary=self.boundaries[i], pre_norm_dtype=pre_norm_dtype,
            )  # fmt: skip
            if aux is not None and aux_slot >= 0:
                aux[:, aux_slot * HIDDEN : (aux_slot + 1) * HIDDEN].copy_(out[0])
            # newer SGLang layers also return an FP8 copy of the next attention input
            return out[0], out[1]
        if self.pool is None:
            raise RuntimeError("Muse Spark TLX monokernels: launch before bind")
        if rows > CHAIN_ROWS or rows // q_len > max_requests(q_len):
            raise RuntimeError(f"Muse Spark TLX launch: {rows} rows of {q_len} a request, the launch takes {CHAIN_ROWS} rows of up to {max_requests(q_len)} requests")  # fmt: skip
        if not (stream.dtype == torch.float32 and stream.is_contiguous() and tuple(stream.shape) == (rows, HIDDEN)):  # fmt: skip
            raise RuntimeError(f"Muse Spark TLX launch: stream {tuple(stream.shape)} {stream.dtype}")  # fmt: skip
        if not (attn_input.dtype == torch.bfloat16 and attn_input.is_contiguous() and tuple(attn_input.shape) == (rows, HIDDEN)):  # fmt: skip
            raise RuntimeError(f"Muse Spark TLX launch: attention input {tuple(attn_input.shape)} {attn_input.dtype}")  # fmt: skip
        k_cache, v_cache, is_swa = self.caches[i]
        seq_len, slot_full, slot_swa, (table_full, table_swa, stride) = self._step_ops(rows, q_len, forward_batch)  # fmt: skip
        tapped = aux is not None and aux_slot >= 0
        checked = CHECK and not capturing()
        if checked:
            self._check_positions(positions, seq_len, rows)
        whole = whole_rows(i, self.kernel_layers, tapped, checked)
        # this rank's residual columns: the previous launch's, or sliced off whole rows
        # (into the other parity's buffer: the outputs never alias the inputs)
        if self._owned is not None:
            h = self._owned
        else:
            h = self._own[(i + 1) & 1, :rows]
            h.copy_(stream[:, owned(self.rank)])
        h_out = stream if whole else self._own[i & 1, :rows]
        a_out = self._attn[i & 1, :rows]
        self._launch_layer(
            i, rows=rows, chain=q_len, whole=whole, h=h, a=attn_input, h_out=h_out, a_out=a_out,
            seq_len=seq_len, slot=slot_swa if is_swa else slot_full,
            page_table=table_swa if is_swa else table_full,
            table_stride=stride, k_cache=k_cache, v_cache=v_cache,
        )  # fmt: skip
        if tapped:
            aux[:, aux_slot * HIDDEN : (aux_slot + 1) * HIDDEN].copy_(h_out)
        self._owned = None if whole else h_out
        return stream, a_out

    def _advance_step(self) -> None:
        self._owned = None
        self._ops = None
        self.step.add_(1)

    def end_step(self) -> None:
        """The next step's tag, enqueued after this step's last launch; on an eager step,
        the no-compile watch (``jit_entries``)."""
        self._advance_step()
        if self._jit_entries is not None and not capturing():
            n = self.jit_entries()
            if n != self._jit_entries:
                logger.error(
                    "Muse Spark TLX monokernels: rank %d compiled %d launch variants while serving (a launch key the build did not compile)",
                    self.rank, n - self._jit_entries,
                )  # fmt: skip
                self._jit_entries = n
