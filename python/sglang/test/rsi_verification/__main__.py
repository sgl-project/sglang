"""CLI entry point for running SGLang Scheduler/KV-Cache RSI verification and evolution."""

from __future__ import annotations

import argparse
import json
import sys

import msgspec

from sglang.test.rsi_verification.formal_gate import has_z3
from sglang.test.rsi_verification.pipeline import (
    build_reference_candidate,
    run_rsi_verification_pipeline,
    verify_meta_kill_rate,
)
from sglang.test.rsi_verification.real_radix_harness import (
    run_verified_policy_evolution,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run SGLang Scheduler/KV-Cache RSI multi-gate verification."
    )
    parser.add_argument(
        "--meta-calibrate",
        action="store_true",
        help="Run baseline plus all 13 canonical mutants and verify 100%% kill rate.",
    )
    parser.add_argument(
        "--evolve",
        action="store_true",
        help="Run verified Tier A RSI policy evolution on real RadixCache hold-out workloads.",
    )
    args = parser.parse_args(argv)

    if args.meta_calibrate:
        reports = verify_meta_kill_rate()
        payload = {
            "z3_enabled": has_z3(),
            "mutants_killed": len(reports) - 1,
            "reports": {
                name: {
                    "passed": rep.passed,
                    "verdicts": [
                        {"gate": v.gate, "passed": v.passed, "detail": v.detail}
                        for v in rep.verdicts
                    ],
                }
                for name, rep in reports.items()
            },
        }
        print(json.dumps(payload, indent=2))
        return 0

    if args.evolve:
        evo = run_verified_policy_evolution()
        print(json.dumps(msgspec.to_builtins(evo), indent=2))
        return 0 if evo.winner_name is not None else 1

    report = run_rsi_verification_pipeline(build_reference_candidate())
    print(
        json.dumps(
            {
                "candidate": report.candidate_name,
                "z3_enabled": has_z3(),
                "passed": report.passed,
                "verdicts": [
                    {"gate": v.gate, "passed": v.passed, "detail": v.detail}
                    for v in report.verdicts
                ],
            },
            indent=2,
        )
    )
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
