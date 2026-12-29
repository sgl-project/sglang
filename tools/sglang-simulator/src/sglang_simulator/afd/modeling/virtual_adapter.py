"""Built-in standalone virtual AFD execution adapter.

Models multi-stage Attention-FFN disaggregation (both F-side and Direct
routing, arbitrary S >= 1 pipeline stages) directly on top of the pure-Python
event coordinator and cost contracts, with zero dependency on native SGLang
AFD runtime modules.
"""

import copy

from ..event_graph.coordinator import EventCoordinator, ExecutionTrace
from ..native_config import DEFAULT_STAGE_CAPACITY
from .cost_shapes import resolve_ffn_recipe
from .direct_mapping import DirectMapping
from .event_backend import make_event_backend
from .f_side_mapping import FSideMapping
from .model_profiles import DeploymentLayout, resolve_model_profile

VIRTUAL_SOURCE_CONTROL = "virtual_afd_event_model"
DEFAULT_ATTENTION_RANKS = 8
DEFAULT_STAGES = 2
DEFAULT_DIRECT_ALPHA_NS = 10000
DEFAULT_DIRECT_LINK_BW_BPS = 450000000000.0
DEFAULT_DIRECT_POLICY = "shared_endpoint_nic"


def _request_placement(layout: DeploymentLayout) -> list[dict]:
    stage_rows = layout.stage_rows
    return [
        dict(
            attention_rank=i // (layout.stages * stage_rows),
            stage=(i // stage_rows) % layout.stages,
            slot=i % stage_rows,
        )
        for i in range(layout.batch_size)
    ]


class _Rendezvous:
    """Pairs multi-actor wire transfers (2 endpoints) and group collectives (N ranks)."""

    def __init__(self, clock: EventCoordinator):
        self.clock = clock
        self.entries: dict = {}

    def post(
        self,
        key,
        endpoint,
        deps: tuple,
        expected: int,
        *,
        actor_name: str,
        kind: str,
        metadata: dict,
        duplicate_error: str,
        duration_fn,
        resources: tuple,
    ):
        if key not in self.entries:
            self.entries[key] = {
                "event": self.clock.reserve(actor_name, kind, metadata=metadata),
                "posts": {},
            }
        item = self.entries[key]
        if endpoint in item["posts"]:
            raise ValueError(duplicate_error)
        item["posts"][endpoint] = deps
        if len(item["posts"]) == expected:
            merged = tuple(
                dict.fromkeys(e for vals in item["posts"].values() for e in vals)
            )
            self.clock.resolve(
                item["event"],
                deps=merged,
                duration_ns=duration_fn(),
                resources=resources,
            )
        return item["event"]

    def check_complete(self, expected: int, error_code: str) -> None:
        if any(len(item["posts"]) != expected for item in self.entries.values()):
            raise ValueError(error_code)


def _emit_output_head(
    clock: EventCoordinator,
    provider,
    actors_a: list,
    layout: DeploymentLayout,
    *,
    norm_extra: dict,
    lm_head_extra: dict,
    stage_join_layers: int | None = None,
) -> None:
    local_rows = layout.stages * layout.stage_rows
    world = layout.attention_ranks
    has_prepare = hasattr(provider, "has_cost") and provider.has_cost(
        "lm_hidden_prepare"
    )
    for actor in actors_a:
        if stage_join_layers is not None:
            actor.position = (stage_join_layers, -1)
            actor.compute("stage_join", rows=local_rows, **norm_extra)
        actor.compute("final_norm", rows=local_rows, **norm_extra)
        if has_prepare:
            actor.compute(
                "lm_hidden_prepare", rows=local_rows, global_rows=layout.batch_size
            )

    def output_collective(kind: str):
        return clock.submit(
            "A-output",
            kind,
            provider.quote(kind, world=world, global_rows=layout.batch_size),
            deps=tuple(a.last for a in actors_a),
            resources=tuple(a.name + ".compute" for a in actors_a),
            metadata=dict(world=world, global_rows=layout.batch_size),
        )

    gather = output_collective("lm_hidden_gather")
    for actor in actors_a:
        actor.last = gather
        actor.compute("lm_head", rows=layout.batch_size, **lm_head_extra)
    exchange = output_collective("logits_exchange")
    for actor in actors_a:
        actor.last = exchange
        actor.compute("logits_postprocess", rows=local_rows)
        actor.compute("sampling", rows=local_rows)


def _execute_virtual_f_side(provider) -> ExecutionTrace:
    layout = provider.mapping.layout
    profile = provider.mapping.profile
    config = provider.config
    stages = layout.stages
    if stages < 1:
        raise RuntimeError("AFD_GRAPH_STAGE_COUNT_UNSUPPORTED")
    attention_ranks, ffn_ranks = layout.attention_ranks, layout.ffn_ranks
    layers, stage_rows = config["layers"], layout.stage_rows
    local_rows = stages * stage_rows
    hidden = profile.hidden
    local_experts = profile.experts // ffn_ranks
    ffn_recipe = resolve_ffn_recipe(config, profile)
    group_width = attention_ranks // ffn_ranks

    clock = EventCoordinator()
    wires, collectors = _Rendezvous(clock), _Rendezvous(clock)
    actors = []

    class Actor:
        def __init__(self, role: str, rank: int):
            self.role, self.rank, self.name = role, rank, f"{role}{rank}"
            self.last, self.streams, self.position = None, {}, (0, 0)
            actors.append(self)

        def deps(self, stream=None):
            return tuple(
                dict.fromkeys(
                    e for e in (self.last, self.streams.get(stream)) if e is not None
                )
            )

        def compute(self, kind: str, **meta):
            layer, stage = self.position
            self.last = clock.submit(
                self.name,
                kind,
                provider.quote(
                    kind,
                    role=self.role,
                    rank=self.rank,
                    layer=layer,
                    stage=stage,
                    **meta,
                ),
                deps=self.deps(),
                resources=(self.name + ".compute",),
                metadata=dict(layer=layer, stage=stage, **meta),
            )
            return self.last

        def stream_wait(self, *eids):
            deps = self.deps() + tuple(e for e in eids if e is not None)
            self.last = clock.submit(self.name, "stream_wait", 0, deps=deps)
            return self.last

        def transfer(
            self, direction: str, a_rank: int, layer: int, stage: int, ep: str
        ):
            f_rank = a_rank // group_width
            eid = wires.post(
                (direction, a_rank, layer, stage),
                ep,
                self.deps(direction),
                2,
                actor_name="wire",
                kind=direction,
                metadata=dict(A=a_rank, F=f_rank, layer=layer, stage=stage),
                duplicate_error="duplicate wire endpoint",
                duration_fn=lambda: provider.quote(
                    "p2p",
                    direction=direction,
                    bytes=stage_rows * hidden * 2,
                    A=a_rank,
                    F=f_rank,
                    layer=layer,
                    stage=stage,
                ),
                resources=(f"link.A{a_rank}.F{f_rank}.{direction}",),
            )
            self.streams[direction] = eid
            return eid

        def collective(self, kind: str):
            layer, stage = self.position
            self.last = collectors.post(
                (kind, layer, stage),
                self.rank,
                self.deps(),
                ffn_ranks,
                actor_name="F-group",
                kind=kind,
                metadata=dict(layer=layer, stage=stage, world=ffn_ranks),
                duplicate_error="duplicate collective rank",
                duration_fn=lambda: provider.quote(
                    kind,
                    world=ffn_ranks,
                    global_stage_tokens=attention_ranks * stage_rows,
                    hidden=hidden,
                    layer=layer,
                    stage=stage,
                ),
                resources=tuple(f"F{i}.compute" for i in range(ffn_ranks)),
            )

    actors_a = []
    for rank in range(attention_ranks):
        actor = Actor("A", rank)
        actor.last = clock.submit(
            actor.name,
            "graph_replay_overhead",
            provider.quote("graph_replay_overhead", role="A", rank=rank),
            resources=(actor.name + ".host",),
        )
        actor.compute("embedding", rows=local_rows, hidden=hidden)
        pending_return: list[int | None] = [None] * stages
        for layer in range(layers):
            for stage in range(stages):
                if pending_return[stage] is not None:
                    actor.stream_wait(pending_return[stage])
                actor.position = (layer, stage)
                actor.compute("attention_module", rows=stage_rows)
                actor.transfer("A2F", rank, layer, stage, "send")
                pending_return[stage] = actor.transfer(
                    "F2A", rank, layer, stage, "recv"
                )
        for ret in pending_return:
            if ret is not None:
                actor.stream_wait(ret)
        actors_a.append(actor)

    for rank in range(ffn_ranks):
        actor = Actor("F", rank)
        actor.last = clock.submit(
            actor.name,
            "graph_replay_overhead",
            provider.quote("graph_replay_overhead", role="F", rank=rank),
            resources=(actor.name + ".host",),
        )
        lane_range = range(rank * group_width, (rank + 1) * group_width)

        def post_recv(recv_layer: int, recv_stage: int) -> list[int]:
            return [
                actor.transfer("A2F", a, recv_layer, recv_stage, "recv")
                for a in lane_range
            ]

        pending_recv: list[list[int] | None] = [None] * stages
        if layers > 0 and stages > 1:
            pending_recv[0] = post_recv(0, 0)
        for layer in range(layers):
            for stage in range(stages):
                actor.position = (layer, stage)
                if stages > 1:
                    next_stage = (stage + 1) % stages
                    next_layer = layer + (1 if stage + 1 == stages else 0)
                    if next_layer < layers:
                        pending_recv[next_stage] = post_recv(next_layer, next_stage)
                    cur_recv = pending_recv[stage]
                else:
                    cur_recv = post_recv(layer, stage)
                actor.stream_wait(*(cur_recv or ()))
                if ffn_ranks < attention_ranks:
                    actor.compute("pack", rows=stage_rows * group_width)
                actor.collective("all_gatherv")
                actor.compute(
                    "router_deepgemm_module",
                    global_stage_tokens=attention_ranks * stage_rows,
                    ep=ffn_ranks,
                    local_experts=local_experts,
                    recipe=ffn_recipe,
                )
                actor.collective("reduce_scatterv")
                for a_rank in lane_range:
                    actor.transfer("F2A", a_rank, layer, stage, "send")

    _emit_output_head(
        clock,
        provider,
        actors_a,
        layout,
        norm_extra={"hidden": hidden},
        lm_head_extra={"k": hidden},
        stage_join_layers=layers,
    )

    wires.check_complete(2, "UNPAIRED_VIRTUAL_WIRE")
    collectors.check_complete(ffn_ranks, "UNPAIRED_VIRTUAL_COLLECTIVE")

    fence = clock.submit(
        "step",
        "all_stream_join",
        0,
        deps=tuple(
            dict.fromkeys(
                e
                for actor in actors
                for e in (actor.last, *actor.streams.values())
                if e is not None
            )
        ),
    )
    clock.finish(fence)
    return ExecutionTrace(
        clock.export(),
        attention_ranks + ffn_ranks,
        _request_placement(layout),
        source_control=VIRTUAL_SOURCE_CONTROL,
    )


def _execute_virtual_direct(provider) -> ExecutionTrace:
    mapping = provider.mapping
    layout, profile, dense_placement = (
        mapping.layout,
        mapping.profile,
        mapping.dense_placement,
    )
    if layout.stages < 1:
        raise RuntimeError("AFD_GRAPH_STAGE_COUNT_UNSUPPORTED")

    attention_ranks, ffn_ranks, stages = (
        layout.attention_ranks,
        layout.ffn_ranks,
        layout.stages,
    )
    stage_rows, global_rows = layout.stage_rows, layout.global_stage_rows
    local_rows = stage_rows * stages
    first_dense = profile.first_dense_layers
    dense_group_width = (
        attention_ranks // ffn_ranks
        if first_dense > 0 and dense_placement == "ffn"
        else 1
    )

    runtime = make_event_backend(provider)
    dense_wires, dense_collectors = (
        _Rendezvous(runtime.clock),
        _Rendezvous(runtime.clock),
    )
    actors_a = []

    hidden_payload = runtime.Payload((stage_rows, profile.hidden), "BF16")
    topk_ids_payload = runtime.Payload((stage_rows, profile.topk), "I64")
    topk_weights_payload = runtime.Payload((stage_rows, profile.topk), "F32")
    partial_payload = runtime.Payload((stage_rows, profile.hidden), "BF16")
    dense_bytes = stage_rows * profile.hidden * 2

    def dense_transfer(
        actor, kind: str, a_rank: int, f_rank: int, *, dep=None, set_last=True
    ):
        post_dep = actor.last if dep is None else dep
        eid = dense_wires.post(
            (kind, a_rank, f_rank, *actor.position),
            actor.role,
            () if post_dep is None else (post_dep,),
            2,
            actor_name="dense-wire",
            kind=kind,
            metadata=dict(
                A=a_rank,
                F=f_rank,
                layer=actor.position[0],
                stage=actor.position[1],
                bytes=dense_bytes,
            ),
            duplicate_error="DUPLICATE_DENSE_ENDPOINT",
            duration_fn=lambda: provider.quote(
                kind,
                bytes=dense_bytes,
                A=a_rank,
                F=f_rank,
                layer=actor.position[0],
                stage=actor.position[1],
            ),
            resources=(f"dense.link.A{a_rank}.F{f_rank}.{kind}",),
        )
        if set_last:
            actor.last = eid
        return eid

    def dense_collective(actor, kind: str):
        actor.last = dense_collectors.post(
            (kind, *actor.position),
            actor.rank,
            () if actor.last is None else (actor.last,),
            ffn_ranks,
            actor_name="dense-group",
            kind=kind,
            metadata=dict(
                layer=actor.position[0], stage=actor.position[1], world=ffn_ranks
            ),
            duplicate_error="DUPLICATE_DENSE_COLLECTIVE_RANK",
            duration_fn=lambda: provider.quote(
                kind, world=ffn_ranks, layer=actor.position[0], stage=actor.position[1]
            ),
            resources=tuple(f"F{i}.compute" for i in range(ffn_ranks)),
        )

    for rank in range(attention_ranks):
        actor = runtime.Actor("A", rank)
        actor.compute("graph_replay_overhead")
        actor.compute("embedding", rows=local_rows)
        transport = runtime.Transport(actor)
        disp_streams = [runtime.Stream(actor, s, 0) for s in range(stages)]
        ret_streams = [runtime.Stream(actor, s, 1) for s in range(stages)]
        disp_bindings = [runtime.Binding(s) for s in disp_streams]
        ret_bindings = [runtime.Binding(s) for s in ret_streams]
        pending_return: list = [None] * stages
        pending_shared = [False] * stages

        def send_a2f(comm):
            comm.group_start()
            for f_rank in range(ffn_ranks):
                comm.send(hidden_payload, f_rank)
                comm.send(topk_ids_payload, f_rank)
                comm.send(topk_weights_payload, f_rank)
            comm.group_end()

        def recv_f2a(comm):
            comm.group_start()
            for f_rank in range(ffn_ranks):
                comm.recv(partial_payload, f_rank)
            comm.group_end()

        def drain_stage(stage: int, prev_layer: int):
            if pending_return[stage] is None:
                return
            transport.wait(pending_return[stage])
            if pending_shared[stage] or profile.has_mhc:
                actor.position = (prev_layer, stage)
            if pending_shared[stage]:
                actor.compute("routed_shared_add", rows=stage_rows)
            if profile.has_mhc:
                actor.compute("mhc_post", rows=stage_rows)
            pending_return[stage] = None
            pending_shared[stage] = False

        for layer in range(profile.layers):
            for stage in range(stages):
                drain_stage(stage, layer - 1)
                actor.position = (layer, stage)
                if profile.has_mhc:
                    actor.compute("mhc_pre", rows=stage_rows)
                actor.compute("attention_module", rows=stage_rows)
                if layer < first_dense:
                    if dense_placement == "attention":
                        for op in ("dense_up", "dense_act", "dense_down"):
                            actor.compute(op, rows=stage_rows)
                        if profile.has_mhc:
                            actor.compute("mhc_post", rows=stage_rows)
                    else:
                        f_peer = rank // dense_group_width
                        a2f_eid = dense_transfer(
                            actor, "dense_A2F", rank, f_peer, set_last=False
                        )
                        ret_eid = dense_transfer(
                            actor,
                            "dense_F2A",
                            rank,
                            f_peer,
                            dep=a2f_eid,
                            set_last=False,
                        )
                        pending_return[stage] = runtime.Event(ret_eid)
                    continue
                if layer < profile.num_hash_layers:
                    actor.compute("hash_router", rows=stage_rows)
                else:
                    actor.compute("router", rows=stage_rows)
                    actor.compute("topk", rows=stage_rows)
                actor.compute("direct_pack", rows=stage_rows)
                transport.fork(disp_streams[stage])
                disp_bindings[stage].invoke(send_a2f)
                transport.fork(ret_streams[stage])
                ret_bindings[stage].invoke(recv_f2a)
                actor.compute(
                    "direct_combine", stream=ret_streams[stage], rows=stage_rows
                )
                done_event = runtime.Event()
                done_event.record(ret_streams[stage])
                pending_return[stage] = done_event
                if profile.num_shared_experts > 0:
                    for op in ("shared_up", "shared_act", "shared_down"):
                        actor.compute(op, rows=stage_rows)
                    pending_shared[stage] = True
        for stage in range(stages):
            drain_stage(stage, profile.layers - 1)
        actor.position = (profile.layers, -1)
        actor.compute("stage_join", rows=local_rows)
        actors_a.append(actor)

    for rank in range(ffn_ranks):
        actor = runtime.Actor("F", rank)
        actor.compute("graph_replay_overhead")
        transport = runtime.Transport(actor)
        disp_streams = [runtime.Stream(actor, s, 0) for s in range(stages)]
        ret_streams = [runtime.Stream(actor, s, 1) for s in range(stages)]
        disp_bindings = [runtime.Binding(s) for s in disp_streams]
        ret_bindings = [runtime.Binding(s) for s in ret_streams]

        def recv_a2f(comm):
            comm.group_start()
            for a_rank in range(attention_ranks):
                peer = ffn_ranks + a_rank
                comm.recv(hidden_payload, peer)
                comm.recv(topk_ids_payload, peer)
                comm.recv(topk_weights_payload, peer)
            comm.group_end()

        def send_f2a(comm):
            comm.group_start()
            for a_rank in range(attention_ranks):
                comm.send(partial_payload, ffn_ranks + a_rank)
            comm.group_end()

        if first_dense > 0 and dense_placement == "ffn":
            lane_range = range(rank * dense_group_width, (rank + 1) * dense_group_width)
            for layer in range(first_dense):
                for stage in range(stages):
                    actor.position = (layer, stage)
                    for a_rank in lane_range:
                        dense_transfer(actor, "dense_A2F", a_rank, rank, set_last=True)
                    dense_collective(actor, "ffn_all_gather")
                    for op in ("dense_up", "dense_act", "dense_down"):
                        actor.compute(op, rows=global_rows)
                    dense_collective(actor, "ffn_reduce")
                    for a_rank in lane_range:
                        dense_transfer(actor, "dense_F2A", a_rank, rank, set_last=True)

        for layer in range(first_dense, profile.layers):
            for stage in range(stages):
                actor.position = (layer, stage)
                transport.fork(disp_streams[stage])
                disp_bindings[stage].invoke(recv_a2f)
                recv_event = runtime.Event()
                recv_event.record(disp_streams[stage])
                transport.wait(recv_event)
                actor.compute(
                    "routed_experts_local_combine",
                    rows=global_rows,
                    ep=ffn_ranks,
                    local_experts=profile.experts // ffn_ranks,
                )
                transport.fork(ret_streams[stage])
                ret_bindings[stage].invoke(send_f2a)
                # Preserve Direct buffer-aliasing fence before next stage step.
                done_event = runtime.Event()
                done_event.record(ret_streams[stage])
                transport.wait(done_event)

    _emit_output_head(
        runtime.clock,
        provider,
        actors_a,
        layout,
        norm_extra={},
        lm_head_extra={},
    )
    dense_wires.check_complete(2, "UNPAIRED_DENSE_PREFIX")
    dense_collectors.check_complete(ffn_ranks, "UNPAIRED_DENSE_COLLECTIVE")
    if any(len(wire["posts"]) != 2 for wire in runtime.wires.values()):
        raise ValueError("UNPAIRED_DIRECT_MESSAGE")
    fence = runtime.clock.submit(
        "step",
        "decode_complete",
        0,
        deps=tuple(actor.last for actor in runtime.actors),
    )
    runtime.clock.finish(fence)
    return ExecutionTrace(
        runtime.clock.export(),
        attention_ranks + ffn_ranks,
        _request_placement(layout),
        source_control=VIRTUAL_SOURCE_CONTROL,
    )


class VirtualAFDAdapter:
    """Standalone CPU event-graph adapter for multi-stage AFD (f-side and direct)."""

    def __init__(self, mode: str, *, routing: str = "f-side"):
        if mode != "afd":
            raise ValueError(f"AFD_ADAPTER_MODE_UNSUPPORTED: {mode}")
        if routing not in ("f-side", "direct"):
            raise ValueError(f"AFD_ROUTING_UNSUPPORTED: {routing}")
        self.mode = mode
        self.routing = routing

    def template_config(
        self,
        *,
        batch_size: int,
        effective_kv: int,
        ffn_ranks: int,
        model_config: dict,
        model: str | None = None,
        attention_ranks: int = DEFAULT_ATTENTION_RANKS,
        stages: int = DEFAULT_STAGES,
        attention_backend: str | None = None,
        direct_group_alpha_ns: int = DEFAULT_DIRECT_ALPHA_NS,
        direct_link_bandwidth_Bps: float = DEFAULT_DIRECT_LINK_BW_BPS,
        direct_resource_policy: str = DEFAULT_DIRECT_POLICY,
    ):
        profile = resolve_model_profile({"model_config": model_config})
        model_name = model or model_config.get("model_type") or profile.architecture
        backend = attention_backend or profile.supported_attention_backends[0]
        base = dict(
            model=model_name,
            mode=self.mode,
            ffn_ranks=ffn_ranks,
            batch_size=batch_size,
            effective_kv=effective_kv,
            layers=profile.layers,
            model_config=copy.deepcopy(model_config),
        )
        if self.routing == "direct":
            stage_rows = max(1, batch_size // (attention_ranks * stages))
            return dict(
                **base,
                routing="direct",
                native_config=dict(
                    ffn_backend="direct",
                    attention_lanes=attention_ranks,
                    lanes=ffn_ranks,
                    stages=stages,
                    experimental_direct_stage_rows=max(
                        DEFAULT_STAGE_CAPACITY, stage_rows
                    ),
                    attention_backend=backend,
                ),
                direct_group_alpha_ns=direct_group_alpha_ns,
                direct_link_bandwidth_Bps=direct_link_bandwidth_Bps,
                direct_resource_policy=direct_resource_policy,
            )
        if not profile.supports_f_side:
            raise ValueError("AFD_MODEL_PROFILE_UNSUPPORTED")
        return dict(
            **base,
            native_config=dict(
                ffn_backend="fixed",
                attention_lanes=attention_ranks,
                lanes=ffn_ranks,
                stages=stages,
                attention_backend=backend,
            ),
        )

    def cost_mapping(self, config):
        if config["mode"] != self.mode:
            raise ValueError("AFD_ADAPTER_CONFIG_MISMATCH")
        return (
            DirectMapping(config) if self.routing == "direct" else FSideMapping(config)
        )

    def execute(self, provider) -> ExecutionTrace:
        if provider.config["mode"] != self.mode:
            raise ValueError("AFD_ADAPTER_CONFIG_MISMATCH")
        if self.routing == "direct":
            return _execute_virtual_direct(provider)
        return _execute_virtual_f_side(provider)
