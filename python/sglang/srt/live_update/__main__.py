"""Command-line entry point for sglang.srt.live_update (#55337)."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional, Sequence

from sglang.srt.live_update.recorder import STAGE_MARKERS
from sglang.srt.live_update.stage_checks import check_stage_markers

_CLIENT_COMMANDS = ("status", "check", "prepare", "commit", "rollback", "restart")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sglang.srt.live_update",
        description="Inspect stage markers or send live-update requests to a running SGLang server.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("stages", help="Print the canonical startup stage marker table.")
    sub.add_parser(
        "verify",
        aliases=["verify-stages"],
        help="Verify STAGE_MARKERS and post-capture steps against the source tree.",
    )
    for cmd in _CLIENT_COMMANDS:
        p = sub.add_parser(cmd, help=f"Send phase={cmd!r} to /live_update.")
        p.add_argument(
            "--url", default="http://127.0.0.1:30000", help="Server base URL."
        )
        p.add_argument(
            "--admin-key",
            default="",
            help="Admin API key (sent as Authorization: Bearer <key>).",
        )
        p.add_argument("--base-digest", default="", help="Expected active tree digest.")
        p.add_argument(
            "--target-digest", default="", help="Retained target digest for restart."
        )
        p.add_argument("--tx-id", default="", help="Prepared transaction ID.")
        if cmd == "restart":
            p.add_argument(
                "--force-reload-weights",
                action="store_true",
                help="Require a fresh weight generation when restarting workers.",
            )
        p.add_argument(
            "--file",
            action="append",
            default=[],
            metavar="REL_PATH=LOCAL_FILE",
            help="Upload LOCAL_FILE as REL_PATH inside the sglang package (repeatable).",
        )
        p.add_argument(
            "--delete",
            action="append",
            default=[],
            metavar="REL_PATH",
            help="Delete REL_PATH inside the sglang package (repeatable).",
        )
        p.add_argument(
            "--deadline", type=float, default=120.0, help="Deadline in seconds."
        )
    return parser


def _build_client_payload(args: argparse.Namespace) -> dict[str, Any]:
    files: dict[str, Optional[str]] = {}
    for spec in args.file:
        if "=" not in spec:
            raise ValueError(f"--file expects REL_PATH=LOCAL_FILE, got {spec!r}")
        rel, local = spec.split("=", 1)
        files[rel] = Path(local).read_bytes().decode("utf-8")
    for rel in args.delete:
        files[rel] = None

    payload: dict[str, Any] = {
        "phase": args.command,
        "base_digest": args.base_digest,
        "target_digest": args.target_digest,
        "tx_id": args.tx_id,
        "deadline_s": args.deadline,
    }
    if files or args.command in ("check", "prepare"):
        payload["files"] = files
    if args.command == "restart" and args.force_reload_weights:
        payload["force_reload_weights"] = True
    return payload


def _send_live_update_request(
    url: str, admin_key: str, payload: dict[str, Any], timeout_s: float
) -> tuple[int, dict[str, Any]]:
    endpoint = url.rstrip("/") + "/live_update"
    headers = {"Content-Type": "application/json"}
    if admin_key:
        headers["Authorization"] = f"Bearer {admin_key}"
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=max(timeout_s + 5.0, 10.0)) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"success": False, "message": raw}
        return err.code, body


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "stages":
        for (rel_path, qualname), stage in STAGE_MARKERS.items():
            print(f"{stage.value:<14} {rel_path}::{qualname}")
        return 0
    if args.command in ("verify", "verify-stages"):
        errors = check_stage_markers()
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        print("OK: all stage markers and post-capture steps match source.")
        return 0
    if args.command in _CLIENT_COMMANDS:
        payload = _build_client_payload(args)
        code, body = _send_live_update_request(
            args.url, args.admin_key, payload, args.deadline
        )
        print(json.dumps(body, indent=2, sort_keys=True))
        return 0 if code == 200 and body.get("success") else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
