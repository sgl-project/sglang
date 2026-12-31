# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Existing Python poster, chain-selected: per-layer data and independent source checks."""
import numpy as np

from atrium.mover.slots import merge_runs
from .exportepoch import ReadChecks
from .peerhandles import keep_sources


def post(core, reads, group, posted):
    mover, tier = core.mover, core.tier
    prepared, checks, locals_ = [], {}, []
    try:
        for rid, src, dst, *keys in reads:
            req = group.req_of[rid]
            if src.kind == "local":
                locals_.append((req, src, dst, keys[0] if keys else None))
                continue
            peer = getattr(src, "tier_members", None) is not None
            rq = req + group.requests if peer else req
            if src.handles:
                keep_sources(group, [src])
            rs = [r._replace(req=rq) for r in mover.prepare(src, dst, *keys)]
            if not any(r.rows for r in rs):
                raise RuntimeError(f"{rid}: no readable source buffers")
            for r in rs:
                if mover._peer_boots or r.versioned:
                    mover._check_read(r)
            prepared.extend(rs)
            if src.epochs and (peer or mover.epoch is not None):
                checks.setdefault(rq, []).extend(src.epochs.items())
            elif peer:
                group.rfail[rq] = 3  # no physical source label: this request cannot be accepted
    except Exception as error:  # (nothing is posted yet: this request alone fails and recomputes; the rest read)
        core.read_prep_failed(group, rid, error)
        return post(core, [read for read in reads if read[0] != rid], group, posted)
    order = list(core.counter.order)
    order += sorted(set(range(mover.nlayers)) - set(order))
    mover._note_group(group, {r.peer for r in prepared})
    local = prepare_local(tier, locals_, group, order)
    total, local_failed = 0, False
    for k, li in enumerate(order):
        if local:
            rows, handles = local[li]
            # Entries are already owned before any CUDA enqueue can fail. A failed enqueue leaves their
            # token unset; cancellation cannot pretend QUIET while a prior copy may still write.
            from .chainnotify import LOCAL
            group._handles.extend([LOCAL, h, li | (req + group.requests) << 16] for req, h in handles)
            if local_failed:
                group.local_ready(li)  # no copy of this layer was queued
            else:
                try:
                    post_local(tier, rows, group, li)
                except Exception:
                    local_failed = True
                    for req, _ in handles:
                        group.fail_req(req + group.requests)
                    core.unsafe_reads.append((group, li, getattr(tier, "_stream", None)))
        total += mover._post_layer(prepared, li, group)
        if k == len(order) - 1 and checks:
            reader = mover.read_checks
            if reader is None:
                if core.chain_checks is None:
                    core.chain_checks = ReadChecks(mover)
                reader = core.chain_checks
            for rq, grants in checks.items():
                reader.add(group, li, rq, grants)
        if k == len(order) - 1:
            group.arm()  # final seal and close precede posted: native checks need no later Python publication
        else:
            group.seal_layer(li)
        posted(k + 1)
    mover.stats["loads"] += len(prepared)
    return total


def prepare_local(tier, reads, group, order):
    if not reads:
        return None
    mapped = [(req, src, merge_runs(dst, src.src_pages), keys) for req, src, dst, keys in reads]
    out = {}
    for li in order:
        rows, handles = [], []
        for req, src, (d, s, n), keys in mapped:
            for b in tier.bufs:
                if tier.core.mover.layer_index[b.layer] == li and (keys is None or b.key in keys):
                    rows.append((b.base + d * b.page_bytes, b.base + s * b.page_bytes, n * b.page_bytes))
            final = li == order[-1]
            pages = src.src_pages if final else src.src_pages[:0]
            expected = src.source_generation if final else src.source_generation[:0]
            handles.append((req, group.add_local(li, req, tier.page_gen, pages, expected)))
        out[li] = (tuple(np.concatenate(x) for x in zip(*rows)) if rows else (), handles)
    tier.lstats["tier_read_pages"] += sum(len(src.src_pages) for _, src, *_ in reads)
    return out


def post_local(tier, rows, group, li):
    if tier._copy is not None:
        if rows:
            tier._copy(*rows)  # CPU acceptance mover: completion on return
        group.local_ready(li)
        return
    import torch
    if tier._copier is None:
        from atrium.mover.copier import Copier
        from atrium.mover.streams import make_stream
        tier._copier, tier._stream = Copier(), make_stream(tier.device, torch_mod=torch)
    with torch.cuda.device(tier.device):
        if rows:
            tier._copier.copy_ranges(*rows, tier._stream.cuda_stream)
        group.local_ready(li, tier._stream.cuda_stream)
