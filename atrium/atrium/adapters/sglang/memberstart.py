# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""All-member startup of head-sliced context workers, before threads or hello.

The exchange contains descriptions and loader facts, not model objects. Every member votes after local validation,
then after opening its own arena. A member exports nothing: prefill keeps no cache of its own. The members' prefill
rule is installed on every member once the second vote passes, so the members' trees never diverge.
"""
from atrium.platform import topology

from .layoutdocs import member_layouts_from_facts
from .membermover import MemberMover
from .memberrank import MemberRank
from .rankstate import RankConfig
from .settings import ConnectorSettings


def _accepted(every):
    errors = [f"member {i}: {x['why']}" for i, x in enumerate(every) if x.get("why")]
    if errors:
        raise ValueError("context instance does not start: " + "; ".join(errors))


def build(scheduler, caps, place, device, address, *, start):
    resources = []
    try:
        return _build(scheduler, caps, place, device, address, start=start, resources=resources)
    except Exception:
        for resource in reversed(resources):
            resource.close()
        raise


def _build(scheduler, caps, place, device, address, *, start, resources):
    from . import caps as C
    from . import connector
    from .membercontrol import MemberController, install_rule
    from .memberidle import MemberIdle
    from .memberloop import attach

    engine = connector.context_member_engine(scheduler)
    exchange = engine.group.all_gather_object
    layout, pages, facts, groups = None, None, {}, []
    mine = {"why": "", "layout": None, "heads": {}, "name": connector.rank_name("ctx", 0, device)}
    try:
        if getattr(scheduler, "_atrium_member_refusal", None):
            raise ValueError(scheduler._atrium_member_refusal)
        layout = connector.layout_of(scheduler, 0, 1)
        if not layout.groups or layout.draft:
            raise ValueError("context members require target MHA pools without draft KV")
        projections = engine.projections()
        facts = {layer: C.loader_heads(projections[layer])
                 for group in layout.groups for layer in group.geometry["layers"]}
        pages = connector.member_pages(scheduler, layout)
        storage, bindings = pages
        for group, binding in zip(layout.groups, bindings):
            band = storage._band(binding.sub_pool)
            groups.append({"lg": group.lg, "window": engine.window() if group.kind == "swa" else None,
                           "page_bytes": group.page_bytes, "num_slots": int(band.num_pages),
                           "tpb": layout.tpb, "pools": []})
        mine.update(layout=layout, heads=facts, groups=groups)
    except Exception as exc:  # noqa: BLE001 - every member must reach the startup vote
        mine["why"] = f"{type(exc).__name__}: {exc}"
    every = list(exchange(mine))
    _accepted(every)
    logical = {g.lg: g.page_bytes // g.head_num * g.geometry["heads"] for g in layout.groups}
    documents = member_layouts_from_facts([x["layout"] for x in every], [x["heads"] for x in every],
                                          kv_logical=logical)
    # Names share the leader's instance even when the engine's members span several physical machines.
    instance = connector.group_of(every[0]["name"])
    name = f"{instance}.member{place.index}"
    mover = None
    mine = {"why": ""}
    try:
        if not ConnectorSettings.read("mover"):
            raise ValueError("context members require their own arena and mover")
        mover = MemberMover(layout, device, name=name)
        resources.append(mover)
        mover.open(arena_bytes=int(connector.arena_gib(name) * (1 << 30)))
        cfg = RankConfig(role="ctx", name=name, host=topology.host_name(), device=device,
                         rank=place.index, stage=place.index, nstages=caps.server_gpus, group=instance, caps=caps,
                         address=address, tpb=layout.tpb, page_bytes=layout.groups[0].page_bytes,
                         kv_logical=logical[layout.groups[0].lg], num_pages=groups[0]["num_slots"],
                         fingerprint=layout.fingerprint(), layouts=documents, report_settings=True)
        rank = MemberRank(cfg, connector._channel_factory(address, name, cfg),
                          groups=groups, logical=logical, mover=mover)
        rank.layout = layout
        control = MemberController(rank, pages)
        control.idle = MemberIdle(scheduler, control)
        rank.control = control
    except Exception as exc:  # noqa: BLE001 - no member says hello on a partial startup
        mine["why"] = f"{type(exc).__name__}: {exc}"
    opened = list(exchange(mine))
    _accepted(opened)
    install_rule(scheduler)  # (decided by the vote: every member keeps nothing, even one that fails below)
    exchange, send_wake, recv_wake = connector.member_exchange(engine.group)
    attach(scheduler.request_receiver, control, exchange, send_wake=send_wake, recv_wake=recv_wake)
    control.idle.bind()
    scheduler._atrium_tpctx = control
    rank.hello_line = (f"hello role=ctx member={place.index}/{caps.server_gpus} device={device} "
                       f"groups={len(groups)} tpb={layout.tpb} fp={cfg.fingerprint} service={address}")
    if start:
        connector.start_rank(rank)
    return rank
