import argparse
import json
import math
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

from sglang.srt.environ import envs

CANARY = "The quick brown fox jumps over the lazy dog. " * 64
SAMPLING = {"temperature": 0, "max_new_tokens": 8, "ignore_eos": True}


def request(base, path, body=None, *, key=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(base.rstrip("/") + path, data, headers), timeout=10) as reply:
        payload = reply.read(2 << 20)
        if "json" in reply.headers.get("Content-Type", ""):
            return json.loads(payload)


def _validate_recovery_target(
    engine,
    *,
    previous_instance_id,
    ingress_paused,
    policy,
    timeout,
    max_score_diff,
):
    if not ingress_paused:
        raise ValueError(
            "Close external ingress first and attest with --ingress-paused; keep it closed through both canaries"
        )
    if not previous_instance_id or policy not in ("fail-open", "fail-closed"):
        raise ValueError("A previous scorer ID and valid policy are required")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Timeout must be positive and finite")
    if max_score_diff is not None and (
        not math.isfinite(max_score_diff) or max_score_diff < 0
    ):
        raise ValueError("Maximum score difference must be finite and nonnegative")
    info = engine("/server_info")
    if info.get("frontend") != "python" or info.get("disaggregation_mode") != "null":
        raise ValueError("Only one Python non-PD engine is supported")
    if any(
        info.get(k) != 1
        for k in ("dp_size", "attn_dp_size", "pp_size", "tokenizer_worker_num")
    ):
        raise ValueError(
            "Recovery requires one replica, one attention-DP group, one pipeline stage and one tokenizer worker"
        )
    if info.get("hicache_storage_backend"):
        raise ValueError("Recovery refuses L3; coordinate namespace invalidation")
    if info.get("enable_hierarchical_cache") is not False:
        live = engine("/hicache/storage-backend")
        if (
            "hicache_storage_backend" not in live
            or live["hicache_storage_backend"] is not None
        ):
            raise ValueError("L3 is enabled or unknown; recovery refused")
    monitors = {p["name"] for p in info.get("activation_monitor_sidecar_probes") or ()}
    if not monitors:
        raise ValueError("Engine has no configured sidecar probes")
    return monitors, info.get("disable_radix_cache", False)


def _run_canary(engine, wait, lookup, *, warm, radix_disabled, instance, monitors):
    rid = "sidecar-recovery-" + uuid4().hex
    generated = engine(
        "/generate",
        {"rid": rid, "text": CANARY, "sampling_params": SAMPLING},
    )
    tokens, meta = generated["output_ids"], generated["meta_info"]
    if (
        len(tokens) != 8
        or meta["completion_tokens"] != 8
        or meta["id"] != rid
        or (not warm and meta["cached_tokens"] != 0)
        or (warm and not radix_disabled and meta["cached_tokens"] <= 0)
    ):
        raise ValueError(
            "Canary must miss then hit the enabled radix cache, with 8 output tokens"
        )
    scores = wait(
        lambda: (
            v if (v := lookup("/v1/monitor_scores/" + rid)).get("complete") else None
        ),
        "complete canary scores",
    )
    if (
        scores.get("scorer_instance_id") != instance
        or scores.get("rid") != rid
        or scores.get("status") != "completed"
        or scores.get("reason") is not None
        or set(scores["monitors"]) != monitors
    ):
        raise ValueError("Canary scorer identity/status/probe set is invalid")
    for probe in scores["monitors"].values():
        if (
            not probe["outputs"]
            or probe["valid"] != [True] * 8
            or len(probe["scores"]) != 8
            or any(
                len(row) != len(probe["outputs"])
                or not all(math.isfinite(x) for x in row)
                for row in probe["scores"]
            )
        ):
            raise ValueError("Canary score rows are invalid or incomplete")
    return (tokens, scores["monitors"], rid, meta["cached_tokens"])


def _compare_canaries(cold, warm, monitors, max_score_diff):
    if cold[0] != warm[0]:
        raise ValueError("Cold/warm token IDs differ; scores cannot be compared")
    differences = {}
    for name in sorted(monitors):
        a, b = cold[1][name], warm[1][name]
        if a["outputs"] != b["outputs"]:
            raise ValueError("Cold/warm probe output schemas differ")
        differences[name] = max(
            abs(x - y)
            for row_a, row_b in zip(a["scores"], b["scores"], strict=True)
            for x, y in zip(row_a, row_b, strict=True)
        )
        if max_score_diff is not None and differences[name] > max_score_diff:
            raise ValueError(
                f"Cold/warm {name} score difference {differences[name]} exceeds {max_score_diff} logits"
            )
    return differences


def _wait_until(deadline, check, description):
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.2)
    raise TimeoutError(f"Timed out waiting for {description}")


def _lookup_scorer(scorer, path):
    try:
        return scorer(path)
    except HTTPError as error:
        if error.code not in (404, 503):
            raise
    except (URLError, TimeoutError, ConnectionError):
        pass
    return {}


def _engine_drained(engine):
    try:
        engine("/flush_cache?timeout=1", {})
        return True
    except HTTPError as error:
        if error.code != 400 or error.read() != b"Timed out waiting for idle state.":
            raise
        return False


def recover(
    engine,
    scorer,
    *,
    previous_instance_id,
    ingress_paused=False,
    policy="fail-closed",
    timeout=300,
    max_score_diff=None,
):
    monitors, radix_disabled = _validate_recovery_target(
        engine,
        previous_instance_id=previous_instance_id,
        ingress_paused=ingress_paused,
        policy=policy,
        timeout=timeout,
        max_score_diff=max_score_diff,
    )
    deadline = time.monotonic() + timeout

    def wait(check, description):
        return _wait_until(deadline, check, description)

    def lookup(path):
        return _lookup_scorer(scorer, path)

    def new_instance():
        health = lookup("/health")
        value = health.get("scorer_instance_id")
        return (
            value
            if health.get("status") == "ok" and value and value != previous_instance_id
            else None
        )

    def drained():
        return _engine_drained(engine)

    def pause():
        engine("/pause_generation", {"mode": "abort"})

    try:
        if policy == "fail-open":
            wait(
                drained, "in-flight generation to drain under the external ingress gate"
            )
        pause()
        instance = wait(new_instance, "the supervisor to start a new healthy scorer")
        wait(drained, "aborted generation to drain and local caches to flush")
        engine("/continue_generation", {})
        runs = [
            _run_canary(
                engine,
                wait,
                lookup,
                warm=warm,
                radix_disabled=radix_disabled,
                instance=instance,
                monitors=monitors,
            )
            for warm in (False, True)
        ]
        differences = _compare_canaries(runs[0], runs[1], monitors, max_score_diff)
        if new_instance() != instance:
            raise ValueError("Scorer changed again during the canaries")
        return {
            "scorer_instance_id": instance,
            "previous_scorer_instance_id": previous_instance_id,
            "previous_undelivered_scores": "lost",
            "policy": policy,
            "canary_rids": [r[2] for r in runs],
            "cached_tokens": [r[3] for r in runs],
            "max_score_diff": differences,
            "warm_hit_check": (
                "skipped_radix_cache_disabled" if radix_disabled else "passed"
            ),
        }
    except BaseException:
        pause()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Recovery for one surviving engine behind an externally closed ingress gate."
    )
    parser.add_argument("--engine-url", required=True)
    parser.add_argument("--scorer-url", required=True)
    parser.add_argument("--previous-instance-id", required=True)
    parser.add_argument(
        "--ingress-paused",
        action="store_true",
        help="Attest that external ingress stays closed through the canaries",
    )
    parser.add_argument(
        "--policy", choices=("fail-closed", "fail-open"), default="fail-closed"
    )
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument(
        "--max-score-diff",
        type=float,
        help="Optional maximum absolute cold/warm score difference in logits",
    )
    args = parser.parse_args(argv)

    def engine(path, body=None):
        key = envs.SGLANG_API_KEY.get()
        if path.split("?")[0] in (
            "/pause_generation",
            "/continue_generation",
            "/flush_cache",
            "/hicache/storage-backend",
        ):
            key = envs.SGLANG_ADMIN_API_KEY.get() or key
        return request(args.engine_url, path, body, key=key)

    try:
        result = recover(
            engine,
            lambda path: request(args.scorer_url, path),
            previous_instance_id=args.previous_instance_id,
            ingress_paused=args.ingress_paused,
            policy=args.policy,
            timeout=args.timeout,
            max_score_diff=args.max_score_diff,
        )
    except Exception as error:
        parser.exit(1, f"Recovery failed: {error}. Keep external ingress closed.\n")
    print(json.dumps(result))
