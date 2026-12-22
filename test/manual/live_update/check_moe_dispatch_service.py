"""Probe the four MoE edits on an isolated live-update test server.

Requires the full /live_update server, not just the standalone graph RPC.
Set LU_URL and LU_KEY and use the same sglang source on this client and the
idle, disposable server. Set SGLANG_LIVE_UPDATE_CUDA_GRAPH=1 and start with
--enable-live-update, --moe-runner-backend triton, --disable-prefill-cuda-graph,
--disable-radix-cache, --enable-tokenizer-batch-encode and a decode graph
limit of at least 8. Restart-level edits are prepare-only.

For the two one-line controls, start a separate test server from a temporary
package copy with MOE_PATH replaced by control_baseline(original_source).
Run this client with that same copy on PYTHONPATH. It detects the preloaded
kernel. The corresponding isolated GPU run is bench_moe_dispatch.py --controls.
"""

import importlib.util
import os
import time
from pathlib import Path

import requests
from moe_dispatch_cases import CASES, CONTROLS, MOE_PATH, candidate_source


def main():
    require_reuse = os.environ.get("LU_REQUIRE_OPERATOR_REUSE") == "1"
    source = (
        Path(importlib.util.find_spec("sglang").origin).parent / MOE_PATH
    ).read_text()
    session = requests.Session()
    session.trust_env = False
    session.headers["Authorization"] = "Bearer " + os.environ["LU_KEY"]
    url = os.environ["LU_URL"].rstrip("/")

    def phase(action, **kwargs):
        response = session.post(
            url + "/live_update",
            json=dict(phase=action, deadline_s=600, **kwargs),
            timeout=650,
        )
        result = response.json()
        if not response.ok or not result.get("success"):
            raise RuntimeError(
                (
                    action,
                    response.status_code,
                    result.get("error_code"),
                    result.get("message"),
                )
            )
        return result

    def sample():
        rows = []
        for n in (1, 4, 8):
            response = session.post(
                url + "/generate",
                json=dict(
                    text=["The capital of France is"] * n,
                    sampling_params=dict(temperature=0, max_new_tokens=6),
                    return_logprob=True,
                    top_logprobs_num=2,
                ),
                timeout=120,
            )
            response.raise_for_status()
            batch = response.json()
            assert len(batch) == n
            for row in batch:
                tokens = row["output_ids"]
                pairs = row["meta_info"]["output_top_logprobs"][1:]
                assert len(tokens) > 1 and len(pairs) == len(tokens) - 1
                rows.append((tokens, [p[0][0] - p[1][0] for p in pairs]))
        return rows

    failures = []

    def compare(label):
        mismatches, gap = 0, 0.0
        for (a, x), (b, y) in zip(reference, sample(), strict=True):
            if a != b:
                mismatches += 1
                continue
            gap = max(gap, max(abs(i - j) for i, j in zip(x, y, strict=True)))
        print(
            "STAGE compare",
            label,
            "different_sequences",
            mismatches,
            "max_gap_error",
            gap,
            flush=True,
        )
        if mismatches or not gap < 1e-4:
            failures.append(label)

    for _ in range(90):
        status = phase("status")
        if status.get("tree_digest") and status.get("message") != "not_ready":
            break
        time.sleep(1)
    base = status["tree_digest"]
    # Compile lazy paths before the two
    # unchanged-model controls. Never tune the tolerance to a failing control.
    sample()
    reference = sample()
    compare("baseline")
    cases = CONTROLS if "_unrolled_expert_reduce" in source else CASES
    for case in cases:
        prepared = phase(
            "prepare",
            base_digest=base,
            files={MOE_PATH: candidate_source(source, case)},
        )
        plan = prepared["plan"]
        print("STAGE", case, plan["level"], plan.get("refused", [])[:2], flush=True)
        if plan["level"] in ("warm restart", "full restart", "Weight"):
            assert not prepared["tx_id"] and phase("status")["tree_digest"] == base
            if require_reuse:
                failures.append((case, plan["level"]))
            continue
        result = phase("commit", tx_id=prepared["tx_id"], base_digest=base)
        try:
            action = result["graph_action"]
            assert result["tree_digest"] != base
            print("COMMIT", case, action, result["seconds"].get("commit"), flush=True)
            if action in ("patch", "reinstantiate"):
                assert (
                    "graph_apply" in result["seconds"]
                    and "graph_recapture" not in result["seconds"]
                )
            elif require_reuse:
                failures.append((case, action, result.get("graph_reasons")))
            compare(case)
        finally:
            undo = phase("rollback", base_digest=result["tree_digest"])
            assert undo["tree_digest"] == base
            print("ROLLBACK", case, undo.get("graph_action"), flush=True)
        compare(case + "-undo")
    assert not failures, failures
    print("VERIFIED MoE service source decisions and committed outputs")


if __name__ == "__main__":
    main()
