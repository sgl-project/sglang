# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""DFlash2 draft layers as one PDL chain of megakernel stages for any block size and
several batch widths (rows = block x requests, B1..8), at the per-rank shards of any TP.

Per layer (``DraftChain``'s schedule, chain.py, without its TP16 B1 restrictions):

  x_norm -> attn conv projection (replicated 7168 -> 1792, split-K over the whole batch:
            one N tile, the weight read once) with the conv's side 0 (within the block)
            folded into its epilogue (convgemm.ConvSplitKGemm; δ columns permuted)
         -> attention: the caller's ``attn`` hook (x -> W_UV output [rows, heads * 128])
         -> o_proj hop: producer (side-1 conv on the rank partial) + all-reduce consumer
            (rank-order sum, residual add, post-attention RMSNorm) -> x_post
         -> mlp conv projection (side 0 folded) -> gate_up (split-K, one N tile)
         -> down hop (silu(gate) * up staged by the producer) -> x_norm of the next layer,
            or the final norm after the last

A hop of up to 8 rows is ``DraftFused`` (producer + consumer in one launch, chain.py's
schedule); wider hops are ``DraftProducerTiled`` + ``OprojConsumer(0)`` (the target's TP8
consumer: one 7-CTA cluster per row), which the producer triggers after its PDL wait.

Mailboxes: [hop, parity, TP, rows cap, 7168] BF16 (``LayerComm``); hop 2L = layer L's
o_proj, 2L + 1 its down. Serving replays parity 0 every round: a slot's reuse distance is
a whole round, as for the target's graph-baked parity, so a serving build allocates one
parity and only the rows its widest batch needs (tests keep both parities and 64 rows).

Numerics (declared, chain.py): the side-1 conv runs on each rank's partial before the
all-reduce (SGLang: after it), and the fused hops round at the target consumer's BF16
points; everything else is SGLang's arithmetic order (split-K GEMMs, the conv, RMSNorm)."""

import logging
import os
import types
from dataclasses import dataclass
from functools import cache
from typing import Callable, Optional

import cutlass
import cutlass.cute as cute
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from cutlass.cute.runtime import make_fake_stream

from ..k3.common.host import (
    architecture,
    dynamic_fake,
    dynamic_view,
    fake,
    stream,
    to_cute,
)
from ..k3.gemm.projection import PreparedProjection
from ..k3.oproj.consumer import OprojConsumer
from .attention import DraftAttention
from .chain import DraftLayerWeights, device_ranges
from .convgemm import PreparedConvProjections, conv_row_order
from .kernels import (
    DELTA,
    HIDDEN,
    TAPS,
    ConvPrepare,
    DraftFused,
    DraftProducerTiled,
    RowNorm,
)

logger = logging.getLogger(__name__)

MAX_ROWS = 64  # the mailbox rows cap; the target's TP8 consumer serves up to 64 rows
# The widest batch whose hops run as one DraftFused launch. 0: every width runs the tiled
# producer + consumer pair, which a TP8 sweep (GB300, 5 layers, CUDA graphs) measured
# faster at every width: 5 rows 298 vs 235 us, 8 rows 295 vs 241 us (chain.py's fused
# TP16 schedule keeps the down weights in registers, which spill at TP8's K 1792).
FUSED_ROWS = 0
# The conv's prepare side folded into the conv projections' split-K epilogue (bit for bit
# ConvPrepare's: the same FP32 expression per channel; δ is the same projection with its
# columns permuted, which the producers' side-1 conv reads permuted). A/B switch (to be
# removed before merge): 0 keeps the projection + ConvPrepare pair.
CONV_FOLD_ENV = "SGLANG_NVIDIA_MEGAKERNEL_DRAFT_CONV_FOLD"
CONV_FOLD = os.environ.get(CONV_FOLD_ENV, "1") != "0"
# The widest batch whose conv projections fold the prepare side: the epilogue's rows run on
# the owner CTA's 4 epilogue warps. GB300 (10 projections, L2 flushed, per round): 5 rows
# -16.1 us, 6 -10.8, 8 -12.2, 10 -10.2, 12 -9.4; 16 rows -0.6, 24 +3.6, 40 +25.6. Wider batches
# keep the projection + ConvPrepare, on the same permuted weight (ConvPrepare reads δ permuted).
FOLD_ROWS = 12


def projection_tactic(rows):
    """(M tile, N tile, split K, stages) of a replicated 7168-K draft projection (conv
    1792, gate_up 2 x inter) over ``rows`` rows: one N tile of the batch rounded to 8, so
    the weight is read once per call; split K 4 (the B1 DEFAULT's); as many stages (at
    most 8) as fit 200 KB of shared memory beside the split-K reduction mailbox
    (SplitKGemm: a stage holds (64 + N) x 128 BF16, the mailbox (split - 1) x 64 x N
    FP32)."""
    n = (rows + 7) // 8 * 8
    split = 4
    stage = (64 + n) * 128 * 2
    budget = 200 * 1024 - (split - 1) * 64 * n * 4
    return (64, n, split, max(2, min(8, budget // stage)))


def gate_up_tactic(rows, outputs, sms=152):
    """The gate_up projection's tactic: ``projection_tactic`` with split K lowered until
    its CTAs fit one wave (TP8's 3584 outputs at split 4 launch 224 CTAs)."""
    m, n, split, _ = projection_tactic(rows)
    while split > 1 and (outputs // m) * split > sms:
        split //= 2
    stage = (64 + n) * 128 * 2
    budget = 200 * 1024 - (split - 1) * 64 * n * 4
    return (m, n, split, max(2, min(8, budget // stage)))


def staged_blocks(k):
    """K blocks (of k / 128) the tiled producer stages in shared memory: weights in
    registers up to 64 per thread (8 blocks), the rest staged, as the target's TP8
    producers keep their register budget."""
    return max(0, k // 128 - 8)


@dataclass(frozen=True)
class LayerShapes:
    tp: int
    rank: int
    block: int  # rows per request (the DFlash block / speculative draft tokens)
    widths: tuple  # batch rows served, each a multiple of block
    heads: int  # per rank
    inter: int  # per rank
    eps: float = 1e-6


class LayerComm:
    """Lamport mailboxes of the draft hops over ``group`` (multicast symm_mem):
    [hops, parities, TP, rows, 7168] BF16 (``rows`` <= MAX_ROWS: the widest batch served;
    ``parities`` 1 when every round replays parity 0)."""

    def __init__(self, group, device, tp, rank, layers, *, rows=MAX_ROWS, parities=2):
        if not 0 < rows <= MAX_ROWS or parities not in (1, 2):
            raise ValueError(f"mailbox rows {rows} (cap {MAX_ROWS}), parities {parities}")
        self.tp, self.rank, self.hops = tp, rank, 2 * layers
        self.rows, self.parities = int(rows), int(parities)
        shape = (self.hops, self.parities, tp, self.rows, HIDDEN)
        self.buffer = symm_mem.empty(shape, dtype=torch.bfloat16, device=device)
        handle = symm_mem.rendezvous(self.buffer, group)
        self.mc = int(handle.multicast_ptr or 0)
        if not self.mc:
            raise RuntimeError("the draft layer hops need multicast memory")
        self.buffer.view(torch.int32).fill_(-0x80000000)
        torch.accelerator.synchronize(device)
        dist.barrier(group=group)

    def slot(self, hop, parity):
        return self.buffer[hop, parity]

    def mc_slot(self, hop, parity):
        return self.mc + (hop * self.parities + parity) * self.buffer[0, 0].numel() * 2

    def assert_disjoint(self, *targets):
        own = device_ranges(self.buffer)
        others = device_ranges(*targets, skip=(LayerComm,))
        if not others:
            raise RuntimeError(
                "draft mailbox check found no CUDA buffers in the targets"
            )
        clashes = [
            (hex(a), hex(b), hex(c), hex(d))
            for a, b in own
            for c, d in others
            if a < d and c < b
        ]
        if clashes:
            raise RuntimeError(f"draft mailboxes alias target buffers: {clashes[:4]}")
        return len(others)


@cache
def compile_fused(k, silu, rows, tp, block, deadline_ns, box_rows=MAX_ROWS):
    width = 2 * k if silu else k
    box = fake((tp, box_rows, HIDDEN), (box_rows * HIDDEN, HIDDEN, 1))
    x, w = fake((rows, width), (width, 1)), fake((HIDDEN, k), (k, 1))
    delta = fake((rows, DELTA), (DELTA, 1))
    base = fake((2 * TAPS, HIDDEN), (HIDDEN, 1), torch.float32)
    mc, slot, eps = cutlass.Int64(0), cutlass.Int32(0), cutlass.Float32(1e-6)
    row, weight = dynamic_fake(2), fake((HIDDEN,), (1,))
    tail = (row, dynamic_fake(3), weight, weight, weight, row, None, None, eps, eps)
    kernel = DraftFused(k, silu=silu, deadline_ns=deadline_ns, block=block)
    return cute.compile(
        kernel, x, w, box, mc, slot, delta, base, *tail, make_fake_stream()
    )


@cache
def compile_producer(k, silu, rows, tp, block, box_rows=MAX_ROWS, permuted=False):
    width = 2 * k if silu else k
    box = fake((tp, box_rows, HIDDEN), (box_rows * HIDDEN, HIDDEN, 1))
    x, w = fake((rows, width), (width, 1)), fake((HIDDEN, k), (k, 1))
    delta = fake((rows, DELTA), (DELTA, 1))
    base = fake((2 * TAPS, HIDDEN), (HIDDEN, 1), torch.float32)
    mc, slot = cutlass.Int64(0), cutlass.Int32(0)
    kernel = DraftProducerTiled(
        k, silu=silu, block=block, staged_blocks=staged_blocks(k), permuted=permuted
    )
    return cute.compile(kernel, x, w, box, mc, slot, delta, base, make_fake_stream())


@cache
def compile_consumer(rows, tp, deadline_ns, box_rows=MAX_ROWS):
    """The target's all-reduce consumer (nb = 0: residual add + RMSNorm), as
    ``oproj.prepared.compile_oproj("consumer")`` builds it."""
    box = fake((tp, box_rows, HIDDEN), (box_rows * HIDDEN, HIDDEN, 1))
    eps = cutlass.Float32(1e-6)
    row, weight = dynamic_fake(2), fake((HIDDEN,), (1,))
    tail = (row, dynamic_fake(3), weight, weight, weight, row, None, None, eps, eps)
    groups = 4 if rows <= 32 else 1
    kernel = OprojConsumer(0, groups=groups, deadline_ns=deadline_ns)
    return cute.compile(kernel, box, *tail, make_fake_stream())


@cache
def compile_conv(arch, block, permuted=False):
    base = fake((2 * TAPS, HIDDEN), (HIDDEN, 1), torch.float32)
    args = (dynamic_fake(2), dynamic_fake(2), base, dynamic_fake(2))
    return cute.compile(
        ConvPrepare(block, permuted),
        *args,
        make_fake_stream(),
        options=f"--gpu-arch={arch}",
    )


@cache
def compile_norm(arch):
    args = (dynamic_fake(2), fake((HIDDEN,), (1,)), dynamic_fake(2), dynamic_fake(2))
    args += (cutlass.Float32(1e-6),)
    return cute.compile(
        RowNorm(), *args, make_fake_stream(), options=f"--gpu-arch={arch}"
    )


def _bf16(tensor):
    return tensor.detach().to(torch.bfloat16).contiguous()


class _Layer:
    def __init__(self, w: DraftLayerWeights, shapes: LayerShapes):
        self.input_norm, self.post_norm = _bf16(w.input_norm), _bf16(w.post_norm)
        self.o_proj, self.down = _bf16(w.o_proj), _bf16(w.down)
        if self.o_proj.shape != (HIDDEN, shapes.heads * 128):
            raise ValueError(f"o_proj {tuple(self.o_proj.shape)}")
        if self.down.shape != (HIDDEN, shapes.inter):
            raise ValueError(f"down {tuple(self.down.shape)}")
        if tuple(w.gate_up.shape) != (2 * shapes.inter, HIDDEN):
            raise ValueError(f"gate_up {tuple(w.gate_up.shape)}")
        bases = (w.attn_conv_base, w.mlp_conv_base)
        self.attn_base, self.mlp_base = (
            b.detach().float().reshape(2 * TAPS, HIDDEN).contiguous() for b in bases
        )
        tactics = {rows: projection_tactic(rows) for rows in shapes.widths}
        self.fold = CONV_FOLD
        if self.fold:
            # One copy of each conv projection, rows in conv_row_order (δ permuted): the folded
            # projection at <= FOLD_ROWS rows, the projection + ConvPrepare above.
            folded = {r: t for r, t in tactics.items() if r <= FOLD_ROWS}
            plain = {r: t for r, t in tactics.items() if r > FOLD_ROWS}
            order = conv_row_order(w.attn_conv_proj.device)
            convs = []
            for p in (w.attn_conv_proj, w.mlp_conv_proj):
                weight = _bf16(p)[order].contiguous()
                convs.append(
                    (
                        PreparedConvProjections(weight, folded, shapes.block)
                        if folded
                        else None,
                        PreparedProjection(weight, plain).prepare() if plain else None,
                    )
                )
            self.attn_conv, self.mlp_conv = convs
        else:
            self.attn_conv, self.mlp_conv = (
                PreparedProjection(_bf16(p), tactics).prepare()
                for p in (w.attn_conv_proj, w.mlp_conv_proj)
            )
        outputs = int(w.gate_up.shape[0])
        gate_up = {rows: gate_up_tactic(rows, outputs) for rows in shapes.widths}
        self.gate_up = PreparedProjection(_bf16(w.gate_up), gate_up).prepare()
        self.views = {
            name: to_cute(getattr(self, name))
            for name in ("o_proj", "down", "attn_base", "mlp_base")
        }
        self.norm_views = {
            name: to_cute(getattr(self, name)) for name in ("input_norm", "post_norm")
        }
        self.weights = w


class _Width:
    """One batch width's activations and hop kernels."""

    def __init__(
        self, rows, shapes, device, deadline_ns, fused_rows=FUSED_ROWS, box_rows=MAX_ROWS
    ):
        new = lambda width: torch.empty(  # noqa: E731
            rows, width, dtype=torch.bfloat16, device=device
        )
        self.rows = rows
        self.x_norm, self.x_attn, self.x_post, self.x_mlp = (
            new(HIDDEN) for _ in "1234"
        )
        self.residual = new(HIDDEN)
        self.delta_attn, self.delta_mlp = new(DELTA), new(DELTA)
        self.gate_up = new(2 * shapes.inter)
        self.blocks = self.residual.view(rows, 1, HIDDEN)  # unused at nb = 0
        self.value = new(shapes.heads * 128)  # the MK attention's W_UV output
        self.attention = {}  # layer -> DraftAttention (MK attention), built on first use
        self.fused = rows <= fused_rows
        tp, block = shapes.tp, shapes.block
        if self.fused and CONV_FOLD:
            raise ValueError("the one-launch hop reads δ unpermuted; fold the conv only with tiled hops")
        if self.fused:
            self.attn_hop = compile_fused(
                shapes.heads * 128, False, rows, tp, block, deadline_ns, box_rows
            )
            self.mlp_hop = compile_fused(
                shapes.inter, True, rows, tp, block, deadline_ns, box_rows
            )
        else:
            self.attn_hop = compile_producer(
                shapes.heads * 128, False, rows, tp, block, box_rows, CONV_FOLD
            )
            self.mlp_hop = compile_producer(
                shapes.inter, True, rows, tp, block, box_rows, CONV_FOLD
            )
            self.consumer = compile_consumer(rows, tp, deadline_ns, box_rows)


class DraftLayerChain:
    """The draft layers' PDL chain for ``shapes.widths`` batch rows."""

    def __init__(
        self,
        shapes: LayerShapes,
        layers,
        final_norm,
        comm: LayerComm,
        *,
        targets=(),
        deadline_ns=0,
        fused_rows=FUSED_ROWS,
    ):
        """``fused_rows``: the widest batch the one-launch ``DraftFused`` hop serves."""
        for rows in shapes.widths:
            if rows % shapes.block or not 0 < rows <= comm.rows:
                raise ValueError(f"width {rows}: block {shapes.block}, cap {comm.rows}")
        if len(layers) * 2 > comm.hops:
            raise ValueError(f"{len(layers)} layers need {2 * len(layers)} hops")
        self.shapes, self.comm = shapes, comm
        self.target_buffers = comm.assert_disjoint(*targets) if targets else 0
        self.device = final_norm.device
        arch = architecture(self.device)
        self.layers = [_Layer(w, shapes) for w in layers]
        self.final_norm = _bf16(final_norm)
        self.final_view = to_cute(self.final_norm)
        self.eps = cutlass.Float32(shapes.eps)
        self.conv = compile_conv(arch, shapes.block, CONV_FOLD)
        self.norm = compile_norm(arch)
        self.widths = {
            rows: _Width(rows, shapes, self.device, deadline_ns, fused_rows, comm.rows)
            for rows in shapes.widths
        }
        self.rank = cutlass.Int32(shapes.rank)
        logger.info(
            "draft MK layer chain: layers=%d widths=%s block=%d tp=%d rank=%d heads=%d "
            "inter=%d fused<=%d rows target_buffers_disjoint=%d conv_fold=%s",
            len(self.layers),
            list(shapes.widths),
            shapes.block,
            shapes.tp,
            shapes.rank,
            shapes.heads,
            shapes.inter,
            FUSED_ROWS,
            self.target_buffers,
            CONV_FOLD,
        )

    def _conv_projection(self, layer, projection, x, delta, base, out):
        """δ = the conv projection of x, out = the conv's side 0 of x (folded, or ConvPrepare)."""
        if layer.fold:
            folded, plain = projection
            if int(x.shape[0]) <= FOLD_ROWS:
                folded.run(x, delta, getattr(layer, base), out)
                return
            projection = plain
        projection.run(x, delta)
        self._conv(x, delta, layer.views[base], out)

    def _conv(self, x, delta, base, out):
        views = (dynamic_view(x), dynamic_view(delta), base, dynamic_view(out))
        self.conv(*views, stream(self.device))

    def _hop(self, width, code, x, weight, hop, parity, delta, base, norm, out):
        box = to_cute(self.comm.slot(hop, parity))
        mc = cutlass.Int64(self.comm.mc_slot(hop, parity))
        rows = (dynamic_view(width.residual), dynamic_view(width.blocks))
        rows += (norm, norm, norm, dynamic_view(out), None, None, self.eps, self.eps)
        s = stream(self.device)
        head = (to_cute(x), weight, box, mc, self.rank, to_cute(delta), base)
        if width.fused:
            code(*head, *rows, s)
        else:
            code(*head, s)
            width.consumer(box, *rows, s)

    def _mk_attention(self, width, i, layer):
        """Layer i's MK attention sublayer at this width (attention.DraftAttention:
        fused_a, DraftMlaQuery with RoPE + the block's KV insert, the caller's core,
        DraftMlaValue). Built on first use, which serving makes an eager warm-up run."""
        if i not in width.attention:
            shapes = types.SimpleNamespace(
                heads=self.shapes.heads,
                tokens=width.rows,
                rows=self.shapes.block,
                requests=width.rows // self.shapes.block,
                eps=self.shapes.eps,
            )
            width.attention[i] = DraftAttention(
                layer.weights, shapes, projection_tactic(width.rows), self.device
            )
        return width.attention[i]

    def run(
        self,
        x0: torch.Tensor,
        out: torch.Tensor,
        parity: int,
        attn: Optional[Callable] = None,
        *,
        mla: Optional[tuple] = None,
        taps: Optional[dict] = None,
    ):
        """x0 [rows, 7168] BF16 block embeddings -> out [rows, 7168] BF16 (the final
        RMSNorm of the last layer's hidden + residual). The attention sublayer is either
        ``attn(layer, x)``, mapping the conv-prepared attention input [rows, 7168] to the
        W_UV output [rows, heads * 128] (contiguous), or with ``mla`` the MK attention
        around the caller's core (``_mk_attention``). ``taps`` (eager tests): name -> [layers] list of tensors to copy
        the per-layer activations into."""
        rows = int(x0.shape[0])
        width = self.widths.get(rows)
        if width is None:
            raise ValueError(
                f"draft layer chain: {rows} rows, built {list(self.widths)}"
            )
        tap = (lambda name, i, t: taps[name][i].copy_(t)) if taps else None  # noqa: E731
        s = stream(self.device)
        views = (dynamic_view(x0), self.layers[0].norm_views["input_norm"])
        views += (dynamic_view(width.residual), dynamic_view(width.x_norm), self.eps)
        self.norm(*views, s)
        for i, layer in enumerate(self.layers):
            self._conv_projection(
                layer, layer.attn_conv, width.x_norm, width.delta_attn, "attn_base", width.x_attn
            )
            if tap:
                tap("x_attn_in", i, width.x_attn)
            if mla is None:
                value = attn(i, width.x_attn)
            else:
                # (positions, cos_sin, caches [layer] FP8 [rows, 1, 576], slots [rows]
                # int64 (-1: no write here), core(layer, query, latent))
                positions, cos_sin, caches, slots, core = mla
                value = self._mk_attention(width, i, layer).run(
                    width.x_attn,
                    positions,
                    cos_sin,
                    caches[i],
                    slots,
                    lambda query, latent, i=i: core(i, query, latent),
                    width.value,
                )
            if value.shape != (rows, self.shapes.heads * 128) or not (
                value.is_contiguous()
            ):
                raise ValueError(f"attn output {tuple(value.shape)}")
            post = layer.norm_views["post_norm"]
            self._hop(
                width,
                width.attn_hop,
                value,
                layer.views["o_proj"],
                2 * i,
                parity,
                width.delta_attn,
                layer.views["attn_base"],
                post,
                width.x_post,
            )
            if tap:
                tap("x_post", i, width.x_post)
            self._conv_projection(
                layer, layer.mlp_conv, width.x_post, width.delta_mlp, "mlp_base", width.x_mlp
            )
            layer.gate_up.run(width.x_mlp, width.gate_up)
            last = i == len(self.layers) - 1
            norm = (
                self.final_view if last else self.layers[i + 1].norm_views["input_norm"]
            )
            self._hop(
                width,
                width.mlp_hop,
                width.gate_up,
                layer.views["down"],
                2 * i + 1,
                parity,
                width.delta_mlp,
                layer.views["mlp_base"],
                norm,
                out if last else width.x_norm,
            )
            if tap:
                tap("residual_out", i, width.residual)
        return out
