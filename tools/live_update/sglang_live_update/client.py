"""Single-writer example for a private local server. Never write the checkout."""

import argparse
import json
import os
from pathlib import Path

import requests
from sglang_live_update.git_changes import discover_changes
from sglang_live_update.source_tree import SourceTree


def request(phase, **fields):
    port = int(os.environ.get("SGLANG_PORT", "30000"))
    with requests.Session() as http:
        http.trust_env = False
        response = http.post(
            f"http://127.0.0.1:{port}/live_update",
            headers={"Authorization": "Bearer " + os.environ["SGLANG_ADMIN_API_KEY"]},
            json={"phase": phase, **fields},
            allow_redirects=False,
            timeout=1200,
        )
    # A failed check can still carry a useful plan.
    try:
        result = response.json()
    except ValueError:
        raise SystemExit(
            f"{phase}: HTTP {response.status_code}. Verify server status."
        ) from None
    if not result.get("success") or response.status_code != 200:
        if plan := result.get("plan"):
            print(json.dumps(plan["diagnostics"], indent=2))
            print("Rewrite limit", plan["rewrite_limit"])
        message = result.get("message") or result.get("error", response.status_code)
        raise SystemExit(f"{phase}: {result.get('error_code', '')} {message}")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("init", "check", "apply", "undo", "restart"))
    cli.add_argument("--reload-weights", action="store_true")
    cli.add_argument(
        "--config", help="JSON object for a config-only check, apply or restart"
    )
    args = cli.parse_args()
    if args.config is not None:
        if args.action not in ("check", "apply", "restart") or args.reload_weights:
            cli.error("--config needs check, apply or restart without --reload-weights")
        try:
            config = json.loads(args.config)
        except ValueError as exc:
            cli.error(str(exc))
        if not isinstance(config, dict) or not config:
            cli.error("--config requires a non-empty JSON object")
    if args.reload_weights and args.action != "restart":
        cli.error("--reload-weights requires restart")

    if not (Path.cwd() / "python/sglang").is_dir():
        cli.error("Run from the SGLang repository root")
    if not os.environ.get("LU_STATE") or not os.environ.get("SGLANG_ADMIN_API_KEY"):
        cli.error("Set LU_STATE and SGLANG_ADMIN_API_KEY as described in the README")
    work = Path(os.environ["LU_STATE"]).resolve(strict=True)
    if work.is_relative_to(Path.cwd().resolve()) or work.stat().st_mode & 0o077:
        cli.error("Use a private mktemp -d directory outside the repository")
    snapshot = work / "sglang"
    journal = work / "undo.json"
    status = request("status")["status"]
    if not status["ready"]:
        raise SystemExit("Server not ready")
    base = status["tree_digest"]
    if args.action == "init":
        if snapshot.exists():
            raise SystemExit("Use a new LU_STATE for each session")
        if SourceTree.copy_from("python/sglang", snapshot).digest() != base:
            raise SystemExit("Start from a matching checkout before editing")
        print("Ready", base)
        return

    if not snapshot.is_dir():
        raise SystemExit("Run init before editing the checkout")
    tree = SourceTree(str(snapshot))
    if args.action == "undo":
        record = json.loads(journal.read_text()) if journal.exists() else {}
        if status["rollback_depth"] != 1 or record.get("trial") != base:
            raise SystemExit("No matching trial to undo")
        if tree.digest() != base:
            raise SystemExit("Local snapshot drifted")
        reply = request("rollback", base_digest=base)
        files = record["inverse"]
    else:
        digest, delta = discover_changes(tree)
        if digest != base:
            raise SystemExit("Server changed. Reconcile before starting a new session")
        if args.config is not None:
            if delta:
                cli.error("Submit source and configuration separately")
            phase = "commit" if args.action == "apply" else args.action
            reply = request(phase, base_digest=base, config=config)
            if reply["graph_action"] in ("restart", "recapture"):
                journal.unlink(missing_ok=True)
            print(reply["level"], reply["graph_action"], config)
            return
        if not delta and args.action != "restart":
            print("No changes. Previous undo is untouched.")
            return
        files = {
            p: b.decode("utf-8") if b is not None else None for p, b in delta.items()
        }
        print("Files", sorted(files))
        if args.action == "restart":
            reply = request(
                "restart",
                base_digest=base,
                files=files,
                force_reload_weights=args.reload_weights,
            )
        else:
            caps = request("capabilities", base_digest=base)["capabilities"]
            if not caps["ready"] or caps["tree_digest"] != base:
                raise SystemExit("Refresh the engine state")
            change = dict(
                files=files,
                base_digest=base,
                capability_epoch=caps["capability_epoch"],
                allow_fallback=False,
            )
            plan = request("check", **change)["plan"]
            print("Plan", plan["level"], plan["target_roles"])
            if not plan["live_eligible"]:
                print(json.dumps(plan["diagnostics"], indent=2))
                raise SystemExit(
                    f"Review this edit. Rewrite limit {plan['rewrite_limit']}"
                )
            if args.action == "check":
                return
            tx = request("prepare", **change)
            reply = request("commit", base_digest=base, tx_id=tx["tx_id"])

    active = reply["tree_digest"]
    print(args.action, reply["level"], reply["graph_action"], active)
    if args.action == "undo" and record["base"] != active:
        raise SystemExit("Unexpected server version after undo")
    inverse = tree.write(files, base)
    if tree.digest() != active:
        raise SystemExit("Server and local snapshot differ. Stop and reconcile")
    if active == base:
        # A restart without a source change replaced the previous server slot.
        journal.unlink(missing_ok=True)
        print("Restarted without a code change. No source edit to undo.")
    elif args.action == "undo":
        journal.unlink()
        print("Undo complete. Reconcile your checkout before the next trial.")
    else:
        journal.write_text(json.dumps(dict(base=base, trial=active, inverse=inverse)))


if __name__ == "__main__":
    main()
