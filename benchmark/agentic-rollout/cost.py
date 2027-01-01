"""Measure output token goodput and fleet cost from a completed rollout."""

import argparse
import json
import math
from pathlib import Path


def summarize_cost(directory, *, hourly_cost, ttft_ms, tpot_ms, e2e_ms):
    limits = {
        "ttft_s": ttft_ms,
        "avg_token_time_s": tpot_ms,
        "latency_s": e2e_ms,
    }
    limits = {key: limit for key, limit in limits.items() if limit is not None}
    if not limits:
        raise ValueError("Specify at least one latency target")
    if any(not math.isfinite(x) or x < 0 for x in [hourly_cost, *limits.values()]):
        raise ValueError("Cost and latency targets must be finite and nonnegative")

    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["status"] != "completed":
        raise ValueError("Cost comparisons require a completed run")
    duration = manifest["finished_at"] - manifest["started_at"]
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Run duration must be finite and positive")

    requests = met = tokens = good_tokens = 0
    with (directory / "requests.jsonl").open() as file:
        for row in map(json.loads, file):
            if "error" in row:
                raise ValueError("Completed run contains a failed request")
            count = row["meta_info"]["completion_tokens"]
            if type(count) is not int or count <= 0:
                raise ValueError("Expected a positive completion token count")
            requests += 1
            tokens += count
            passed = True
            for key, limit in limits.items():
                if key == "avg_token_time_s" and count == 1:
                    continue
                seconds = row[key]
                if seconds is None or not math.isfinite(seconds) or seconds < 0:
                    raise ValueError(f"Cannot evaluate {key} for request {requests}")
                if seconds > limit / 1000:
                    passed = False
            if passed:
                met += 1
                good_tokens += count

    args = manifest["arguments"]
    if requests != args["conversations"] * args["turns"]:
        raise ValueError("Request count does not match the recorded workload")
    if not requests:
        raise ValueError("No requests in recording")
    cost = hourly_cost * duration / 3600
    return {
        "duration_s": duration,
        "fleet_cost_usd": cost,
        "requests": requests,
        "slo_met_requests": met,
        "output_tokens": tokens,
        "slo_met_output_tokens": good_tokens,
        "output_tokens_s": tokens / duration,
        "output_goodput_tokens_s": good_tokens / duration,
        "usd_per_million_output_tokens": cost * 1e6 / tokens,
        "usd_per_million_slo_output_tokens": (
            cost * 1e6 / good_tokens if good_tokens else None
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--hourly-cost", type=float, required=True, help="Whole fleet USD/hour"
    )
    parser.add_argument("--ttft-ms", type=float, help="Maximum time to first token")
    parser.add_argument(
        "--tpot-ms",
        type=float,
        help="Maximum average time per output token after the first chunk",
    )
    parser.add_argument("--e2e-ms", type=float, help="Maximum request latency")
    try:
        result = summarize_cost(**vars(parser.parse_args()))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
