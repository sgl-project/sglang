"""Compute interval metrics from this benchmark's two /server_info snapshots."""

COUNTERS = (
    "requested_pages",
    "ready_hits",
    "demand_misses",
    "demand_h2d_bytes",
    "prefetch_h2d_bytes",
    "d2d_bytes",
    "prefetch_submitted",
    "prefetch_used",
    "prefetch_unused",
    "wait_events",
    "writer_backpressure_events",
)
GAUGES = (
    "prefetch_pending",
    "budget_bytes",
    "resident_bytes",
    "staging_bytes",
    "inflight_bytes",
    "prefetch_occupied_bytes",
)
PREFETCH = (
    "prefetch_h2d_bytes",
    "prefetch_submitted",
    "prefetch_used",
    "prefetch_unused",
    "prefetch_pending",
    "prefetch_occupied_bytes",
    "prefetch_unused_bytes",
)
WORKER_PEAKS = (
    "rss_peak_bytes",
    "device_allocated_peak_bytes",
    "device_reserved_peak_bytes",
)


def nonnegative(values, key):
    v = values[key]
    if type(v) is not int or v < 0:
        raise ValueError(f"invalid {key}: {v!r}")
    return v


def delta(before, after, key):
    value = nonnegative(after, key) - nonnegative(before, key)
    if value < 0:
        raise ValueError(f"counter reset: {key}")
    return value


def check_layer(layer, mode):
    for key in COUNTERS + GAUGES:
        nonnegative(layer, key)
    budget = layer["budget_bytes"]
    if not budget or budget != layer["resident_bytes"] + layer["staging_bytes"]:
        raise ValueError("invalid layer allocation/budget")
    if (
        layer["inflight_bytes"] > budget
        or layer["prefetch_occupied_bytes"] > layer["staging_bytes"]
    ):
        raise ValueError("layer occupancy exceeds its pool")
    if layer["demand_misses"] + layer["ready_hits"] != layer["requested_pages"]:
        raise ValueError("requested pages do not match misses plus ready hits")
    if layer["prefetch_submitted"] != sum(
        layer[key] for key in ("prefetch_used", "prefetch_unused", "prefetch_pending")
    ):
        raise ValueError(
            "submitted prefetch pages do not match used, unused and pending pages"
        )
    if mode == "on-demand" and any(
        layer.get(key, 0) for key in (*PREFETCH, "d2d_bytes")
    ):
        raise ValueError("on-demand server reports prefetch activity")


def page_state(snapshot):
    states = snapshot["internal_states"]
    if len(states) != 1 or not states[0]["paged_experts"]["layers"]:
        raise ValueError("expected one worker with nonempty paged-expert layers")
    return states[0]["paged_experts"]


def interval(before, after, mode):
    first, last = page_state(before), page_state(after)
    if first["layers"].keys() != last["layers"].keys():
        raise ValueError("layer IDs changed during run")
    w0, w1 = first["worker"], last["worker"]
    if nonnegative(w0, "pid") != nonnegative(w1, "pid"):
        raise ValueError("worker restarted during run")
    io = {
        k: delta(w0, w1, k) if w0.get(k) is not None and w1.get(k) is not None else None
        for k in ("read_bytes", "major_faults")
    }
    peaks = {k: w1.get(k) for k in WORKER_PEAKS}
    for k, v in peaks.items():
        if v is not None:
            nonnegative(w1, k)
            if w0.get(k) is not None:
                delta(w0, w1, k)
    by_layer, budgets = {}, {}
    totals = dict.fromkeys(COUNTERS, 0)
    unused_bytes = pending_before = pending_after = 0
    for name, a in first["layers"].items():
        b = last["layers"][name]
        check_layer(a, mode)
        check_layer(b, mode)
        if any(
            a[k] != b[k] for k in ("budget_bytes", "resident_bytes", "staging_bytes")
        ):
            raise ValueError(f"layer {name} allocation changed")
        budgets[name] = b["budget_bytes"]
        d = {k: delta(a, b, k) for k in COUNTERS}
        for k, v in d.items():
            totals[k] += v
        # Implementations may export either unused bytes or uniform page size.
        if "prefetch_unused_bytes" in a and "prefetch_unused_bytes" in b:
            wasted = delta(a, b, "prefetch_unused_bytes")
        elif a.get("page_bytes") == b.get("page_bytes") and b.get("page_bytes"):
            wasted = d["prefetch_unused"] * nonnegative(b, "page_bytes")
        else:
            wasted = 0 if d["prefetch_unused"] == 0 else None
        unused_bytes = (
            None if unused_bytes is None or wasted is None else unused_bytes + wasted
        )
        by_layer[name] = {**d, "prefetch_unused_bytes": wasted}
        pending_before += a["prefetch_pending"]
        pending_after += b["prefetch_pending"]
    resolved = totals["prefetch_used"] + totals["prefetch_unused"]
    return {
        "per_layer_delta": by_layer,
        "total_delta": {**totals, "prefetch_unused_bytes": unused_bytes},
        "budget_bytes_by_layer": budgets,
        "allocated_cache_bytes": sum(budgets.values()),
        "worker_pid": w1["pid"],
        "worker_io_delta": io,
        "worker_lifetime_peaks": peaks,
        "ready_hit_rate": (
            totals["ready_hits"] / totals["requested_pages"]
            if totals["requested_pages"]
            else None
        ),
        "prefetch_accuracy_resolved": (
            totals["prefetch_used"] / resolved if resolved else None
        ),
        "prefetch_pending_before": pending_before,
        "prefetch_pending_after": pending_after,
    }
