# SPDX-License-Identifier: Apache-2.0
"""K3.1 sparse verify: the MLA latent ([q-LoRA | compressed KV | rope], 2112 BF16 columns) projected TP-sharded and
all-gathered from the projection's epilogue (sm103/k3/gemm/latent_push.py) instead of on every rank.

The folded MLA projection replicates its 2112 qkv-a rows on every TP rank (as vLLM's ``fused_qkv_a_proj``,
``disable_tp``): at TP8 30 of its 55 MB per layer are the same bytes on all ranks. Here each rank streams 1/TP of
them; its projection epilogue multicasts its latent tiles into every rank's ``LatentBox`` (symmetric memory over the
DCP (= TP) group, three parities rotating by MLA layer), and the two readers of the latent, the DCP mailbox's MLA
query and the folded index front, poll its columns. The weights stay where they are (the packed projection keeps
every row; only the rows a rank streams change), so the stock model and the widths this path does not serve are
unaffected. Bitwise: the same split-K GEMM per column (see latent_push)."""

from __future__ import annotations

import logging

import torch

from ..sm103.k3.gemm.latent_push import (
    LATENT_CHUNKS,
    PARITIES,
    QKV_A_COLUMNS,
    SENTINEL,
    PreparedLatentProjection,
    latent_tiles,
)

logger = logging.getLogger(__name__)

# Verify widths (rows) up to which the projection is TP-sharded. GB300 TP8 chain microbenchmark (24 MLA layers, the
# projection then the index front beside the MLA query, us per layer, replicated -> sharded; 8 x GB300, ARIA 02921b57):
# 5-8 rows -2.8..-2.9, 10-16 rows -0.5..-0.9, 18-24 rows +0.0..-0.1, 30-32 rows +0.4..+0.6 (the projection itself saves
# 3.4-4.5 us at every width; above 16 rows the readers' wait for the last peer's tile eats it).
LATENT_MAX_ROWS = 16


class LatentBox:
    """[PARITIES, cap, pitch] BF16 symmetric box over ``group`` (the DCP = TP group): parity p is MLA layer i's for
    i % PARITIES == p, its columns [0, 2112) the latent (multicast by every rank's projection, sentinel-armed,
    re-armed by the projection of MLA layer i + 2), the rest this rank's own projected columns (gate, wk,
    weights_proj). A collective: every rank builds it once, before the layers' kernels compile."""

    def __init__(self, group, device, cap, pitch):
        import torch.distributed._symmetric_memory as symm_mem

        self.group, self.device, self.cap, self.pitch = group, device, int(cap), int(pitch)
        self.buffer = symm_mem.empty((PARITIES, self.cap, self.pitch), dtype=torch.bfloat16, device=device)
        self.handle = symm_mem.rendezvous(self.buffer, group)
        self.mc_base = int(self.handle.multicast_ptr or 0)
        self.parity_bytes = self.cap * self.pitch * 2

    def arm(self):
        """Sentinel-fill every parity's latent columns except row 0 of the last parity (the virtual MLA layer -1's
        pushes, which the first push waits for: every parity is armed), then wait for every rank (no rank pushes into
        a peer's box before the peer armed it)."""
        words = self.buffer.view(torch.int32).view(PARITIES, self.cap, self.pitch // 2)
        self.buffer.zero_()
        words[:, :, : QKV_A_COLUMNS // 2].fill_(SENTINEL - (1 << 32))
        words[PARITIES - 1, 0, : QKV_A_COLUMNS // 2].zero_()
        torch.accelerator.synchronize(self.device)
        torch.distributed.barrier(group=self.group)

    def view(self, parity, rows):
        return self.buffer[parity, :rows]

    def mc(self, parity):
        return self.mc_base + parity * self.parity_bytes

    def local(self, parity):
        return self.buffer[parity].data_ptr()


def latent_reasons(tp, dcp_box, folded, widths, tactics, pitch, mla_layers):
    """Every reason the sharded latent cannot serve this verify (empty when it can)."""
    reasons = []
    if mla_layers % PARITIES:
        reasons.append(f"{mla_layers} MLA layers (the box's parity rotation needs a multiple of {PARITIES})")
    if dcp_box is None:
        reasons.append("no DCP q mailbox (its MLA query is the latent's polling reader)")
    if not folded:
        reasons.append("the projection is not folded (no index front)")
    if tp < 2 or (QKV_A_COLUMNS // 64) < tp:
        reasons.append(f"TP{tp}")
    if pitch % 64 or pitch <= QKV_A_COLUMNS:
        reasons.append(f"projection rows {pitch}")
    if not any(tactics.get(w, (0,))[0] == 64 for w in widths):
        reasons.append(f"no front width up to {LATENT_MAX_ROWS} rows has a 64-row M-tile tactic")
    return reasons


def create_latent_box(group, device, rank, widths, cap, pitch, reasons):
    """The LatentBox (armed) or None, decided the same way on every rank (``reasons`` empty on all, multicast on
    all); the outcome is logged once on rank 0."""
    box = None
    if not reasons:
        box = LatentBox(group.device_group, device, cap, pitch)
        if not box.mc_base:
            reasons = ["no NVLink multicast"]
    ok = torch.tensor([int(not reasons)])
    torch.distributed.all_reduce(ok, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    if not ok.item():
        if rank == 0:
            logger.info(
                "NVIDIA megakernel: MLA latent TP all-gather off (%s); every rank projects the replicated qkv-a",
                "; ".join(reasons or ["another rank cannot run it"]),
            )
        return None
    box.arm()
    if rank == 0:
        lat0, n_lat = latent_tiles(group.world_size, 0)
        logger.info(
            "NVIDIA megakernel: MLA latent TP all-gather on: qkv-a %d rows over TP%d (rank 0 tiles %d-%d of 64 rows), "
            "epilogue multicast into box %s, polled by the MLA query and the index front; widths %s",
            QKV_A_COLUMNS,
            group.world_size,
            lat0,
            lat0 + n_lat - 1,
            tuple(box.buffer.shape),
            sorted(widths),
        )
    return box


class LatentProjection:
    """An MLA layer's projection: ``push`` (PreparedLatentProjection, returns the box view) at ``widths``, else
    ``base`` (the folded / width-split projection, into ``out``). The executor reads ``run``'s result."""

    def __init__(self, base, push, widths):
        self.base, self.push, self.widths = base, push, frozenset(widths)

    def run(self, x, out):
        if x.shape[0] in self.widths:
            return self.push.run(x)
        return self.base.run(x, out)

    def __getattr__(self, name):
        return getattr(self.base, name)


def folded_projection(projection):
    """The folded PreparedProjection behind ``projection`` (verify_spec._WidthProjection or itself)."""
    return getattr(projection, "folded", projection)


def install(resources, box, parity_of, widths, tp, rank, deadline_ns=0):
    """Wrap every MLA layer's projection (parity ``parity_of[layer_id]``, its MLA ordinal % PARITIES) and point the routed experts' next-weights
    L2 prefetch (moe.prepared ``bind_ahead``) of the layer before it at the rows this rank streams: its qkv-a tiles,
    then the gate / wk / weights_proj rows (the replicated table would prefetch other ranks' tiles)."""
    lat0, n_lat = latent_tiles(tp, rank)
    layers = list(resources.layers)
    for position, layer in enumerate(layers):
        layer_id = int(layer.layer_idx)
        if layer_id not in parity_of:
            continue
        attention = resources.attention[layer_id]
        folded = folded_projection(attention.projection)
        policies = {w: folded.policies[w] for w in widths if w in folded.policies}
        push = PreparedLatentProjection(
            folded.weight, policies, box, parity_of[layer_id], tp, rank, deadline_ns
        ).prepare()
        attention.projection = LatentProjection(attention.projection, push, policies)
        if position == 0:
            continue
        feed = resources.feed_forward.get(int(layers[position - 1].layer_idx))
        if getattr(feed, "ahead", None):
            weight = folded.weight
            following = (weight[lat0 * 64 : (lat0 + n_lat) * 64], weight[QKV_A_COLUMNS:])
            feed.bind_ahead((feed.tail.tail_weights.weight,), following)


__all__ = [
    "LATENT_MAX_ROWS",
    "LATENT_CHUNKS",
    "LatentBox",
    "LatentProjection",
    "create_latent_box",
    "install",
    "latent_reasons",
]
