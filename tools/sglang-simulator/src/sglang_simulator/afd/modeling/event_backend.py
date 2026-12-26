"""Pure-Python event backend for Direct AFD compute, streams, and paired messages."""

import math
import types

from ..event_graph.coordinator import EventCoordinator

_DTYPE_BYTES = {"BF16": 2, "I64": 8, "F32": 4}


def make_event_backend(provider):
    clock = EventCoordinator()
    actors, wires = [], {}
    c = provider.config
    F = provider.mapping.layout.ffn_ranks
    shapes = provider.mapping.expected_shapes()

    class Actor:
        def __init__(self, role, rank):
            self.role = role
            self.rank = rank
            self.name = role + str(rank)
            self.last = None
            self.position = (0, 0)
            actors.append(self)

        def compute(self, kind, stream=None, **meta):
            data = dict(layer=self.position[0], stage=self.position[1], **meta)
            dep = stream.last if stream else self.last
            eid = clock.submit(
                self.name,
                kind,
                provider.quote(kind, role=self.role, rank=self.rank, **data),
                deps=() if dep is None else (dep,),
                resources=(self.name + ".compute",),
                metadata=data,
            )
            if stream:
                stream.last = eid
            else:
                self.last = eid
            return eid

        def wait(self, event):
            self.last = clock.submit(
                self.name,
                "stream_wait",
                0,
                deps=tuple(x for x in (self.last, event.eid) if x is not None),
            )

    class Stream:
        def __init__(self, actor, stage, direction):
            self.actor = actor
            self.stage = stage
            self.direction = direction
            self.last = None

    class Event:
        def __init__(self, eid=None):
            self.eid = eid

        def record(self, stream):
            self.eid = stream.last

    class Payload:
        def __init__(self, shape, dtype="BF16"):
            self.nbytes = math.prod(shape) * _DTYPE_BYTES[dtype]

    def post(stream, peer, fields, send):
        a = stream.actor
        f = peer if a.role == "A" else a.rank
        ar = a.rank if a.role == "A" else peer - F
        key = (stream.direction, ar, f, *a.position)
        kind = "direct_A2F_message" if stream.direction == 0 else "direct_F2A_message"
        bytecount = sum(field.nbytes for field in fields)
        expected = shapes[kind]["bytes"]
        if bytecount != expected:
            raise ValueError(
                "DIRECT_PAYLOAD_BYTES_MISMATCH " + str((bytecount, expected))
            )
        if key not in wires:
            wires[key] = dict(
                event=clock.reserve(
                    "wire",
                    kind,
                    metadata=dict(
                        A=ar,
                        F=f,
                        layer=a.position[0],
                        stage=a.position[1],
                        bytes=bytecount,
                    ),
                ),
                posts={},
            )
        wire = wires[key]
        endpoint = (a.role, "send" if send else "recv")
        if endpoint in wire["posts"]:
            raise ValueError("DUPLICATE_DIRECT_ENDPOINT")
        wire["posts"][endpoint] = stream.last
        if len(wire["posts"]) == 2:
            if {x[1] for x in wire["posts"]} != {"send", "recv"}:
                raise ValueError("DIRECT_ENDPOINT_DIRECTION")
            resources = (f"link.A{ar}.F{f}.{stream.direction}",)
            if c["direct_resource_policy"] == "shared_endpoint_nic":
                resources += (
                    f"A{ar}.nic.{stream.direction}",
                    f"F{f}.nic.{stream.direction}",
                )
            clock.resolve(
                wire["event"],
                deps=tuple(x for x in wire["posts"].values() if x is not None),
                duration_ns=provider.quote(
                    kind,
                    bytes=bytecount,
                    A=ar,
                    F=f,
                    layer=a.position[0],
                    stage=a.position[1],
                ),
                resources=resources,
            )
        return wire["event"]

    class Binding:
        def __init__(self, stream):
            self._stream = stream

        def invoke(self, operation):
            stream = self._stream
            a = stream.actor
            sent = []
            pending = {}

            class Comm:
                def group_start(self):
                    stream.last = clock.submit(
                        a.name,
                        "direct_group_startup",
                        provider.quote(
                            "direct_group_startup",
                            role=a.role,
                            rank=a.rank,
                            layer=a.position[0],
                            stage=a.position[1],
                        ),
                        deps=tuple(x for x in (stream.last, a.last) if x is not None),
                        resources=(a.name + ".group." + str(stream.direction),),
                        metadata=dict(layer=a.position[0], stage=a.position[1]),
                    )

                def send(self, payload, dst):
                    pending.setdefault((dst, True), []).append(payload)

                def recv(self, payload, src):
                    pending.setdefault((src, False), []).append(payload)

                def group_end(self):
                    for (peer, send), fields in pending.items():
                        sent.append(post(stream, peer, fields, send))
                    stream.last = clock.submit(
                        a.name, "group_completion", 0, deps=tuple(sent)
                    )

            operation(Comm())

    class Transport:
        def __init__(self, actor):
            self.actor = actor

        def fork(self, stream):
            stream.last = clock.submit(
                self.actor.name,
                "stream_fork",
                0,
                deps=tuple(x for x in (stream.last, self.actor.last) if x is not None),
            )

        def wait(self, event):
            self.actor.wait(event)

    return types.SimpleNamespace(
        clock=clock,
        actors=actors,
        wires=wires,
        Actor=Actor,
        Stream=Stream,
        Event=Event,
        Binding=Binding,
        Transport=Transport,
        Payload=Payload,
    )
