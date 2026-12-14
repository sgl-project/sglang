"""Inspect torch_npu Chrome traces for exposed expert-copy waits (times in us)."""

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path


def tag(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def kind(event):
    if event.get("ph") != "X" or event.get("cat") in {
        "cpu_op",
        "python_function",
        "user_annotation",
    }:
        return None
    names = {tag(event.get("name", ""))}
    names.update(
        tag(v) for k, v in event.get("args", {}).items() if tag(k) == "tasktype"
    )
    for role, labels in (
        ("wait", {"eventwait", "eventwaitsqe"}),
        ("record", {"eventrecord", "eventrecordsqe"}),
    ):
        if labels & names:
            return role
    if any(re.match(r"^(?:async)?memcpy|^memcpyasync", n) for n in names):
        return "copy"
    # Host ACL API calls, including aclrtStreamWaitEvent and aclrtRecordEvent,
    # are useful anchors in a viewer. Their durations are host execution time.
    return None


def event_id(event):
    values = {
        str(v)
        for k, v in event.get("args", {}).items()
        if tag(k) == "eventid" and type(v) in (int, str) and str(v).strip()
    }
    return next(iter(values)) if len(values) == 1 else None


def lane(event):
    return event.get("pid"), event.get("tid")


def span(event):
    try:
        start, duration = Decimal(str(event["ts"])), Decimal(str(event["dur"]))
        if start.is_finite() and duration.is_finite() and duration >= 0:
            return start, start + duration
    except (KeyError, InvalidOperation):
        pass
    return None


def merge(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


TRANSFER = (
    Path(__file__).resolve().parents[2]
    / "python/sglang/srt/layers/moe/paged_experts/transfer.py"
)


MARKER = re.compile(
    r"paged_experts/(write|wait)/((?:on-demand|next-layer)/\d+/\d+/(?:demand_h2d|prefetch_h2d|promote_d2d)/\d+)"
)


def marker_edges(events, roles):
    """A writer and consumer tag the same Python event. Relate both to device X tasks."""
    markers = defaultdict(list)
    writers = defaultdict(list)
    marker_list = []
    for i, e in enumerate(events):
        m = MARKER.fullmatch(str(e.get("name", "")))
        if m and e.get("ph") == "X" and span(e):
            markers[lane(e)].append((i, m[1], m[2], span(e)))
            if m[1] == "write":
                writers[m[2]].append(i)
            marker_list.append(
                {
                    "index": i,
                    "name": e["name"],
                    "pid": e.get("pid"),
                    "tid": e.get("tid"),
                    "ts": e.get("ts"),
                    "dur": e.get("dur"),
                }
            )
    if not marker_list:
        return [], []
    targets = defaultdict(list)
    flows = defaultdict(lambda: defaultdict(list))
    for i, e in enumerate(events):
        if "ts" not in e:
            continue
        try:
            t = Decimal(str(e["ts"]))
        except InvalidOperation:
            continue
        if not t.is_finite():
            continue
        if e.get("ph") == "X":
            targets[(*lane(e), t)].append(i)
        cat, name = e.get("cat"), e.get("name")
        if (
            (cat == "HostToDevice" or (cat, name) == ("async_npu", "torch_to_npu"))
            and e.get("ph") in ("s", "t", "f")
            and type(e.get("id")) in (int, str)
        ):
            flows[cat, name, e.get("scope"), e["id"]][e["ph"]].append((i, t))
    linked = defaultdict(lambda: defaultdict(dict))
    for (cat, _, _, flow_id), pts in flows.items():
        if set(pts) != {"s", "f"} or len(pts["s"]) != 1 or len(pts["f"]) != 1:
            continue
        (s, st), (f, ft) = pts["s"][0], pts["f"][0]
        if st > ft:
            continue
        dest = targets[(*lane(events[f]), ft)]
        if len(dest) != 1 or roles[dest[0]] is None:
            continue
        inside = [
            m for m in markers.get(lane(events[s]), ()) if m[3][0] <= st < m[3][1]
        ]
        if len(inside) == 1:
            mid, _, _, _ = inside[0]
            linked[mid][roles[dest[0]]][dest[0]] = {
                "id": flow_id,
                "cat": cat,
                "start": s,
                "finish": f,
            }
    proposals = []
    for track in markers.values():
        for wm, role, key, _ in track:
            if role != "wait" or len(writers[key]) != 1:
                continue
            cm = writers[key][0]
            recs, waits, copies = (
                linked[cm]["record"],
                linked[wm]["wait"],
                linked[cm]["copy"],
            )
            if len(recs) != 1 or len(waits) != 1 or not copies:
                continue
            r, w = next(iter(recs)), next(iter(waits))
            if any(span(events[c]) is None for c in copies):
                continue
            c = max(copies, key=lambda i: span(events[i])[1])
            proposals.append(
                {
                    "copy": c,
                    "record": r,
                    "wait": w,
                    "paging_evidence": f"write marker {cm}",
                    "compute_evidence": f"wait marker {wm}",
                    "origin": "matched_writer_markers",
                    "writer_key": key,
                    "write_marker": cm,
                    "wait_marker": wm,
                    "copy_flow": copies[c],
                    "record_flow": recs[r],
                    "wait_flow": waits[w],
                }
            )
    return marker_list, proposals


def stack_edges(events, roles, records):
    """Resolve unique torch_to_npu endpoints and exact paging stack frames."""
    flows = defaultdict(lambda: defaultdict(list))
    slices = defaultdict(list)
    for i, e in enumerate(events):
        if e.get("ts") is None:
            continue
        try:
            ts = Decimal(str(e["ts"]))
        except InvalidOperation:
            continue
        if e.get("ph") == "X":
            slices[(*lane(e), ts)].append(i)
        elif (e.get("cat"), e.get("name")) == ("async_npu", "torch_to_npu") and type(
            e.get("id")
        ) in (str, int):
            flows[e.get("scope"), e["id"]][e["ph"]].append((*lane(e), ts))
    origins = defaultdict(list)
    wait_lines = set()
    if TRANSFER.is_file():
        wait_lines = {
            str(i)
            for i, line in enumerate(TRANSFER.read_text().splitlines(), 1)
            if line.strip() == "compute.wait_event(self._writes[slot])"
        }
    for (_, flow_id), points in flows.items():
        if set(points) != {"s", "f"} or len(points["s"]) != 1 or len(points["f"]) != 1:
            continue
        src, dest = slices[points["s"][0]], slices[points["f"][0]]
        if len(src) != 1 or len(dest) != 1:
            continue
        h, d = src[0], dest[0]
        frame = {"wait": "wave", "copy": "copy"}.get(roles[d])
        if frame is None or lane(events[h]) == lane(events[d]):
            continue
        args = events[h].get("args", {})
        stack = "\n".join(str(v) for k, v in args.items() if tag(k) == "callstack")
        # torch_npu stack spelling can differ by release. Only accept a named
        # frame on the very same line as the exact paging module path.
        pattern = rf"(?:^|[/\\])paged_experts[/\\]transfer\.py[(:](\d+)\)?[\t :,]*(?:in[ ]+)?{frame}\b"
        match = re.search(pattern, stack, re.MULTILINE)
        if match and (frame != "wave" or match[1] in wait_lines):
            origins[d].append(
                f"torch_to_npu {flow_id}, host event {h}, paged_experts/transfer.py {frame}"
            )
    proposals = []
    copies = defaultdict(list)
    for d in origins:
        if roles[d] == "copy" and span(events[d]) is not None:
            copies[lane(events[d])].append(d)
    for w, evidence in origins.items():
        if roles[w] != "wait" or len(evidence) != 1:
            continue
        matches = records.get((events[w].get("pid"), event_id(events[w])), [])
        if len(matches) != 1 or span(events[matches[0]]) is None:
            continue
        r = matches[0]
        prev = [
            (span(events[c])[1], c)
            for c in copies[lane(events[r])]
            if span(events[c])[1] <= span(events[r])[0]
        ]
        if not prev:
            continue
        _, c = max(prev)
        if len(origins[c]) == 1:
            proposals.append(
                {
                    "copy": c,
                    "record": r,
                    "wait": w,
                    "paging_evidence": origins[c][0],
                    "compute_evidence": evidence[0],
                    "origin": "matched_stack_and_flow",
                }
            )
    return proposals


def inspect(events, digest, review=None, tokens=None):
    if not isinstance(events, list) or any(not isinstance(e, dict) for e in events):
        raise ValueError("expected a Chrome trace event array")
    roles = [kind(e) for e in events]
    flow_counts, flow_samples = Counter(), defaultdict(list)
    lanes, tasks, records = {}, defaultdict(list), defaultdict(list)
    candidates = []
    for i, (e, role) in enumerate(zip(events, roles)):
        track = lane(e)
        if e.get("ph") == "M" and e.get("name") in ("thread_name", "process_name"):
            lanes[track, e["name"]] = e.get("args", {}).get("name")
        if e.get("ph") in ("s", "t", "f"):
            key = str((e.get("cat"), e.get("name"), e["ph"]))
            flow_counts[key] += 1
            if len(flow_samples[key]) < 3:
                flow_samples[key].append(
                    {
                        "index": i,
                        **{
                            k: e.get(k)
                            for k in ("id", "id2", "scope", "pid", "tid", "ts")
                            if k in e
                        },
                    }
                )
        if e.get("ph") == "X":
            tasks[track].append(i)
        if role == "record" and event_id(e) is not None:
            records[e.get("pid"), event_id(e)].append(i)
        if role:
            candidates.append(
                {
                    "index": i,
                    "kind": role,
                    **{
                        k: e.get(k)
                        for k in ("name", "cat", "pid", "tid", "ts", "dur", "args")
                    },
                }
            )

    if review is None:
        review = {"trace_sha256": digest, "edges": []}
    if review.get("trace_sha256") != digest:
        raise ValueError("review belongs to a different trace (SHA-256 mismatch)")
    if not isinstance(review.get("edges"), list):
        raise ValueError("expected a review edges array")
    accepted, rejected, intervals = [], [], defaultdict(list)
    marker_list, marker_proposals = marker_edges(events, roles)
    verified_markers = {id(edge) for edge in marker_proposals}
    for edge in [
        *marker_proposals,
        *stack_edges(events, roles, records),
        *review["edges"],
    ]:
        try:
            c, r, w = (edge[key] for key in ("copy", "record", "wait"))
            if any(type(i) is not int or not 0 <= i < len(events) for i in (c, r, w)):
                raise ValueError("invalid event index")
            if [roles[i] for i in (c, r, w)] != ["copy", "record", "wait"]:
                raise ValueError(
                    "requires device memcpy, EVENT_RECORD and EVENT_WAIT X tasks"
                )
            if any(
                not isinstance(edge.get(k), str) or not edge[k].strip()
                for k in ("paging_evidence", "compute_evidence")
            ):
                raise ValueError(
                    "review must identify the expert copy and device compute track"
                )
            copy, record, wait = events[c], events[r], events[w]
            cp, ct = lane(copy)
            wp, wt = lane(wait)
            if (
                None in (cp, ct, wp, wt)
                or cp != wp
                or lane(copy) != lane(record)
                or ct == wt
            ):
                raise ValueError(
                    "requires two distinct device streams in the same Chrome process"
                )
            ident = event_id(wait)
            physical = [
                e.get("args", {}).get("Physic Stream Id") for e in (copy, record, wait)
            ]
            if any(i is not None for i in physical) and (
                None in physical
                or str(physical[0]) != str(physical[1])
                or str(physical[0]) == str(physical[2])
            ):
                raise ValueError(
                    "incomplete or conflicting physical stream identifiers"
                )
            if id(edge) in verified_markers:
                if (
                    ident is not None
                    and event_id(record) is not None
                    and ident != event_id(record)
                ):
                    raise ValueError("marker binding conflicts with device Event Id")
            elif ident is None or records.get((wp, ident)) != [r]:
                raise ValueError(
                    "missing, reused or ambiguous device record/wait Event Id"
                )
            if any(span(e) is None for e in (copy, record, wait)):
                raise ValueError("missing or invalid task duration")
            cs, ce = span(copy)
            rs, re_ = span(record)
            ws, we = span(wait)
            if not (cs < ce <= rs <= re_ <= we and ws < we):
                raise ValueError("invalid copy, record or wait ordering")
            # Only count the interval in which BOTH tasks are running. This
            # excludes host scheduling, earlier copies, queue gaps and record cost.
            for k in tasks[cp, ct]:
                if k in (c, r):
                    continue
                bounds = span(events[k])
                if (
                    bounds is None
                    or (bounds[0] < re_ and bounds[1] > cs)
                    or ce <= bounds[0] <= rs
                ):
                    raise ValueError(
                        "another task or ambiguous span on the copy/record stream"
                    )
            for k in tasks[wp, wt]:
                if k == w:
                    continue
                bounds = span(events[k])
                if bounds is None or (bounds[0] < we and bounds[1] > ws):
                    raise ValueError(
                        "concurrent task or ambiguous span on the compute stream"
                    )
            start, end = max(cs, ws), min(ce, we)
            if start < end:
                intervals[wp, wt].append((start, end))
            accepted.append(
                {**edge, "event_id": ident, "overlap_us": float(max(0, end - start))}
            )
        except (KeyError, TypeError, ValueError) as exc:
            rejected.append({"edge": edge, "reason": str(exc)})

    streams = []
    for (pid, tid), pairs in intervals.items():
        combined = merge(pairs)
        streams.append(
            {
                "pid": pid,
                "tid": tid,
                "intervals_us": [[str(s), str(e)] for s, e in combined],
                "exposed_us": float(sum(e - s for s, e in combined)),
            }
        )
    total = sum(s["exposed_us"] for s in streams) if accepted else None
    return {
        "trace_sha256": digest,
        "status": "reviewed_subset" if accepted else "unattributable",
        "reviewed_stream_us": total,
        "generated_tokens": tokens,
        "reviewed_stream_us_per_token": (
            total / tokens if total is not None and tokens else None
        ),
        "streams": streams,
        "accepted": accepted,
        "rejected": rejected,
        "track_names": [
            {"pid": p, "tid": t, "kind": k, "label": v}
            for ((p, t), k), v in lanes.items()
        ],
        "candidates": candidates,
        "paging_markers": marker_list,
        "flow_counts": dict(flow_counts),
        "flow_samples": dict(flow_samples),
        "manual_review": "Open this trace in MindStudio Insight or Perfetto. Follow host-to-device arrows and expert page-in stacks to identify device copies. Verify the compute track and device Event Id for each copy/record/wait triplet. See benchmark README for the SHA-bound review format.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--review", type=Path, help="SHA-bound reviewer evidence JSON")
    parser.add_argument(
        "--tokens", type=int, help="generated token count in this profile window"
    )
    args = parser.parse_args()
    if args.tokens is not None and args.tokens <= 0:
        parser.error("--tokens must be positive")
    with args.trace.open("rb") as source:
        h = hashlib.sha256()
        for block in iter(lambda: source.read(4 << 20), b""):
            h.update(block)
    opener = gzip.open if args.trace.suffix == ".gz" else open
    with opener(args.trace, "rt", encoding="utf-8") as source:
        raw = json.load(source, parse_float=Decimal)
    events = raw["traceEvents"] if isinstance(raw, dict) else raw
    review = json.loads(args.review.read_text()) if args.review else None
    report = inspect(events, h.hexdigest(), review, args.tokens)
    print(
        json.dumps(
            {"trace": str(args.trace.resolve()), **report},
            indent=2,
            default=str,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
