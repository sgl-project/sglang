"""AFD step execution, critical-path attribution, and unified summary helpers."""

from .event_graph.costs import CostTable


def critical_path(events, provider):
    by = {event["id"]: event for event in events}
    # Preserve the max-ID tie rule without rescanning all events at each wait.
    resource_end = {}
    for event in events:
        if event["duration"] > 0:
            for resource in event["resources"]:
                key = event["finish_ns"], resource
                resource_end[key] = (
                    max(resource_end[key], event["id"])
                    if key in resource_end
                    else event["id"]
                )
    current = max(events, key=lambda event: (event["finish_ns"], event["id"]))
    path, seen = [], set()
    while True:
        if current["id"] in seen:
            raise ValueError("AFD_CRITICAL_PATH_CYCLE")
        seen.add(current["id"])
        path.append(current)
        deps = [
            by[key]
            for key in current["deps"]
            if by[key]["finish_ns"] == current["start_ns"]
        ]
        if deps:
            current = max(deps, key=lambda event: event["id"])
            continue
        if current["start_ns"] == 0:
            break
        previous = [
            resource_end[key]
            for resource in current["resources"]
            if (key := (current["start_ns"], resource)) in resource_end
        ]
        if not previous:
            raise ValueError("AFD_UNEXPLAINED_RESOURCE_WAIT")
        current = by[max(previous)]
    total = sum(event["duration"] for event in path)
    if total <= 0 or total != max(event["finish_ns"] for event in events):
        raise ValueError("AFD_CRITICAL_PATH_MISMATCH")
    contributions = dict(
        exact=0.0, interpolation=0.0, formula=0.0, table_lookup_unknown=0.0, fixture=0.0
    )
    for event in path:
        if not event["duration"]:
            continue
        records = provider.event_components(event)
        denominator = sum(record["duration_ns"] for _, record in records)
        for _, record in records:
            contributions[record["basis"]] += (
                event["duration"] * record["duration_ns"] / denominator
            )
    return {
        "duration_ns": total,
        "contributions_ns": contributions,
        "declared_exact_interpolation_fraction": (
            contributions["exact"] + contributions["interpolation"]
        )
        / total,
    }


def step_summary(result: dict, *, include_events: bool = False) -> dict:
    """Unified per-step summary schema shared by standalone and serving runs."""
    summary = {
        "kind": result["kind"],
        "source_control": result["source_control"],
        "total_devices": result["total_devices"],
        "control_completion_ns": result["control_completion_ns"],
        "step_ms": result["step_ms"],
        "total_tgs": result["total_tgs"],
        "per_device_tgs": result["per_device_tgs"],
        "event_count": len(result["events"]),
        "capacity_fit": result["capacity_fit"],
        "service_accuracy_verified": result["service_accuracy_verified"],
        "critical_path": result["critical_path"],
    }
    if include_events:
        summary["events"] = result["events"]
    return summary


def run_step(adapter, provider, *, total_tokens: int, kind: str | None = None) -> dict:
    """Execute one AFD step through adapter+provider and compute critical path."""
    trace = adapter.execute(provider)
    path = critical_path(trace.events, provider)
    end = path["duration_ns"]
    syn = provider.synthetic
    return {
        "kind": ("control_fixture" if syn else (kind or "conditional_decode_estimate")),
        "deployment": provider.config,
        "source_control": trace.source_control,
        "total_devices": trace.total_devices,
        "control_completion_ns": end,
        "step_ms": None if syn else end / 1e6,
        "total_tgs": None if syn else total_tokens * 1e9 / end,
        "per_device_tgs": (
            None if syn else total_tokens * 1e9 / end / trace.total_devices
        ),
        "capacity_fit": "unknown",
        "service_accuracy_verified": False,
        "critical_path": path,
        "events": trace.events,
        "queries": provider.queries,
        "request_placement": trace.request_placement,
    }


def simulate(document, *, adapter=None) -> dict:
    config = document["deployment"]
    if adapter is None:
        from .modeling import create_adapter

        adapter = create_adapter(
            config["mode"], routing=config.get("routing", "f-side")
        )
    provider = CostTable(document, adapter.cost_mapping(config))
    res = run_step(adapter, provider, total_tokens=provider.config["batch_size"])
    res["cost_ledger"] = document["costs"]
    return res
