"""Show a single coordinator run on loopback, or record one public milestone."""

import argparse
import json
import os
import re
import runpy
import socket
import stat
import sys
import webbrowser
from datetime import datetime, timezone
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "dashboard"
STAGES = ("E0", "S1", "S2", "S3", "S3.5", "S4", "S5", "S6")
STATUSES = ("in_progress", "waiting_user", "blocked", "done")
OUTCOMES = (
    "started",
    "progress",
    "waiting",
    "completed",
    "verified",
    "retained",
    "reverted",
    "invalid",
    "blocked",
)
ROLES = (
    "pm",
    "environment",
    "scan",
    "architecture",
    "knowledge",
    "operator",
    "service",
    "analysis",
    "delivery",
)
FEED = "dashboard.jsonl"
MAX_FEED = 4 * 1024 * 1024
# Public summaries still require review. Reject common accidental pastes up front.
PRIVATE_TEXT = re.compile(
    r"\b(?:https?://|(?:\d{1,3}\.){3}\d{1,3}\b|bearer\s+|sk-[\w-]{12,})"
    r"|(?:api[_ -]?key|password|secret|token)\s*[:=]|PRIVATE KEY---"
    r"|(?:^|\s)(?:[A-Z]:[\\/]|/\w+/)",
    re.IGNORECASE,
)


def timestamp(value: str) -> str:
    if not isinstance(value, str) or len(value) > 40:
        raise ValueError("Invalid timestamp")
    when = datetime.fromisoformat(value)
    if when.tzinfo is None:
        raise ValueError("Use a timestamp with a time zone")
    return when.astimezone(timezone.utc).isoformat(timespec="seconds")


def valid_context(usage: dict) -> bool:
    return (
        isinstance(usage, dict)
        and usage.keys() - {"compactions"} == {"input", "window"}
        and all(type(v) is int and 0 <= v <= 10**9 for v in usage.values())
        and usage["window"] > 0
    )


def public_event(event: dict, *, read_legacy: bool = False) -> dict:
    if not isinstance(event, dict) or event.keys() - {
        "at",
        "stage",
        "role",
        "agent",
        "context",
        "phase",
        "title",
        "note",
        "result",
        "formal",
        "completed",
    }:
        raise ValueError("Unexpected event fields")
    if (
        event.get("stage") not in STAGES
        or event.get("role") not in ROLES
        or event.get("result") not in OUTCOMES
        or event.get("phase") not in (None, "P", "D")
    ):
        raise ValueError("Invalid stage, role, result or phase")
    if "agent" in event and (
        not isinstance(event["agent"], str)
        or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,23}", event["agent"])
        or PRIVATE_TEXT.search(event["agent"])
    ):
        raise ValueError("Use a short public agent alias")
    if "context" in event and not valid_context(event["context"]):
        raise ValueError(
            "Expected latest input, effective window and optional compactions"
        )
    for key, limit in (("title", 90), ("note", 240)):
        text = event.get(key, "")
        if not isinstance(text, str) or not text.isprintable() or len(text) > limit:
            raise ValueError("Expected short, single-line public text")
        if PRIVATE_TEXT.search(text):
            raise ValueError("Remove private values from dashboard text")
        if key == "title" and not text.strip():
            raise ValueError("Missing public title")
    if "formal" in event:
        data = event["formal"]
        # Keep throughput from old feeds, but never use a percentile as a mean.
        legacy = read_legacy and isinstance(data, dict) and "p95_ms" in data
        latency = "p95_ms" if legacy else "avg_ms"
        if (
            event["stage"] not in ("S3", "S3.5", "S4", "S5", "S6")
            or not event.get("phase")
            or event["result"] not in ("verified", "retained", "reverted")
            or not isinstance(data, dict)
            or data.keys() - {"group"} != {"c", "n", "tps", latency}
            or (
                "group" in data
                and (type(data["group"]) is not int or not 1 <= data["group"] <= 10**9)
            )
            or any(
                type(data[k]) is not int or not 0 < data[k] <= 10**9 for k in ("c", "n")
            )
            or any(
                type(data[k]) not in (float, int) or not 0 < data[k] < 10**12
                for k in ("tps", latency)
            )
        ):
            raise ValueError(
                "Expected a verified P or D measurement with C, N, throughput and average latency"
            )
        if legacy:
            event = {**event, "formal": {k: v for k, v in data.items() if k != latency}}
    if "completed" in event and (
        event["stage"] != "S6"
        or not event.get("phase")
        or "formal" in event
        or type(event["completed"]) is not int
        or not 0 <= event["completed"] <= 198
    ):
        raise ValueError("Expected S6 progress for a single path")
    return {**event, "at": timestamp(event.get("at"))}


def checkpoint(text: str) -> dict:
    # Never pass free-form STATE fields (including workers, paths and evidence) to the client.
    fields = dict(
        re.findall(r"^- (stage|status|updated_at|gates): ([^\r\n]+)", text, re.M)
    )
    state = {}
    if fields.get("stage") in (*STAGES, "blocked"):
        state["stage"] = fields["stage"]
    if fields.get("status") in STATUSES:
        state["status"] = fields["status"]
    if "updated_at" in fields:
        try:
            state["updated_at"] = timestamp(fields["updated_at"].strip())
        except (ValueError, OverflowError):
            state["updated_at"] = None
    if re.search(
        r"^- last_evidence: trials/[^/\r\n]+/s1/summary\.json status=ok sha256=[0-9a-f]{64}\r?$",
        text,
        re.M,
    ):
        state["scan_imported"] = True
    state["gates"] = dict(
        re.findall(
            r"\b(G[1-4])=(pending|pass|fail|invalid|blocked)\b", fields.get("gates", "")
        )
    )
    return state


def check_file(path: Path, limit: int) -> None:
    if path.resolve() != path:
        raise ValueError("Linked dashboard input")
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
        raise ValueError("Unsafe or oversized dashboard input")


def read_input(path: Path, limit: int) -> bytes:
    check_file(path, limit)
    try:
        with path.open("rb") as file:
            return file.read(limit)
    except FileNotFoundError:
        return b""


def record(run: Path, raw: str) -> None:
    if raw == "-":
        if sys.stdin.isatty():
            raise ValueError("Pipe one UTF-8 JSON object to --record -")
        payload = sys.stdin.buffer.read(16385)
        if len(payload) > 16384:
            raise ValueError("Dashboard event exceeds 16 KiB")
        raw = payload.decode("utf-8-sig")
    entry = json.loads(raw)
    if not isinstance(entry, dict) or "at" in entry:
        raise ValueError("Use a JSON object without a timestamp")
    event = public_event({**entry, "at": datetime.now(timezone.utc).isoformat()})
    path = run / FEED
    check_file(path, MAX_FEED)
    flags = os.O_APPEND | os.O_RDWR | os.O_CREAT
    flags |= os.O_BINARY if os.name == "nt" else os.O_NOFOLLOW
    with os.fdopen(os.open(path, flags, 0o600), "a+b") as file:
        # Serialize the size check and append. Closing the file releases the lock.
        if os.name == "nt":
            import msvcrt

            # A lock beyond the feed allows concurrent Windows readers.
            file.seek(MAX_FEED + 1)
            msvcrt.locking(file.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX)
        size = file.seek(0, os.SEEK_END)
        if size:
            file.seek(-1, os.SEEK_END)
            if file.read(1) != b"\n":
                raise ValueError("Incomplete last event. Reconcile it before appending")
        event["at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        line = (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
        if size + len(line) > MAX_FEED:
            raise ValueError("Dashboard feed is full")
        file.write(line)


def snapshot(run: Path | None) -> dict:
    if run is None:
        demo = json.loads((ASSETS / "demo.json").read_bytes())
        return {
            "demo": True,
            "state": demo["state"],
            "agents": demo["agents"],
            "events": [public_event(e) for e in demo["events"]],
        }
    state = checkpoint(read_input(run / "STATE.md", 128 * 1024).decode("utf-8-sig"))
    lines = read_input(run / FEED, MAX_FEED).split(b"\n")
    events = []
    skipped = 0
    for line in lines[:-1]:
        try:
            events.append(public_event(json.loads(line), read_legacy=True))
        except (ValueError, RecursionError, OverflowError):
            skipped += 1
    return {
        "demo": False,
        "state": state,
        "events": events,
        "skipped": skipped,
        "partial": bool(lines[-1]),
    }


def has_desktop() -> bool:
    return sys.platform in ("win32", "darwin") or bool(
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    )


def open_browser(port: int) -> None:
    url = f"http://127.0.0.1:{port}/"
    try:
        if sys.platform == "win32":
            os.startfile(url)
            return
        if webbrowser.open_new_tab(url):
            return
    except (OSError, webbrowser.Error) as exc:
        print(
            f"Browser launch failed ({type(exc).__name__}). Open {url} manually.",
            file=sys.stderr,
        )
        return
    print(f"No browser available. Open {url} manually.", file=sys.stderr)


def open_existing(port: int) -> None:
    # A host-networked container can expose the page but cannot open the host GUI.
    connection = HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        connection.request("GET", "/snapshot")
        response = connection.getresponse()
        if (
            response.status != 200
            or response.getheader("Content-Type", "").split(";")[0]
            != "application/json"
        ):
            raise ValueError("No dashboard snapshot on this port")
        data = json.loads(response.read(8 * 1024 * 1024))
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("events"), list)
            or not isinstance(data.get("state"), dict)
        ):
            raise ValueError("Unexpected dashboard snapshot")
    except (OSError, HTTPException, ValueError) as exc:
        raise ValueError("Cannot verify a local dashboard on this port") from exc
    finally:
        connection.close()
    open_browser(port)


def serve(
    run: Path | None,
    port: int,
    title: str,
    *,
    launch_browser: bool = True,
    codex: bool = False,
) -> None:
    activity = None
    if codex:
        adapter = Path(__file__).resolve().with_name("dashboard_codex.py")
        activity = runpy.run_path(str(adapter))["CodexActivity"]()
    files = {
        "/": ("text/html", (ASSETS / "index.html").read_bytes()),
        "/style.css": ("text/css", (ASSETS / "style.css").read_bytes()),
        "/chip.svg": ("image/svg+xml", (ASSETS / "chip.svg").read_bytes()),
        "/app.js": ("text/javascript", (ASSETS / "app.js").read_bytes()),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            # Requests may contain arbitrary private text.
            pass

        def handle(self):
            try:
                super().handle()
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                # A browser can abandon a request during navigation or refresh.
                return

        def do_GET(self):
            if self.headers.get("Host") != host or (
                self.path == "/snapshot"
                and self.headers.get("Sec-Fetch-Site") == "cross-site"
            ):
                self.send_error(403)
                return
            if self.path == "/snapshot":
                try:
                    result = snapshot(run)
                    if activity is not None:
                        result.update(
                            activity.read(STAGES, ROLES, valid_context, timestamp)
                        )
                    data = json.dumps(
                        {**result, "title": title}, allow_nan=False
                    ).encode()
                except (OSError, ValueError, RuntimeError, OverflowError):
                    self.send_error(503)
                    return
                mime = "application/json"
            elif self.path in files:
                mime, data = files[self.path]
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

    # Check inputs before announcing readiness even when sandboxed loopback probes fail.
    snapshot(run)
    with ThreadingHTTPServer(
        ("127.0.0.1", port), Handler, bind_and_activate=False
    ) as server:
        if sys.platform == "win32":
            # Windows address reuse can route requests to a different viewer.
            server.allow_reuse_address = False
            server.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        server.server_bind()
        server.server_activate()
        host = f"127.0.0.1:{server.server_port}"
        print(f"http://{host}/", flush=True)
        if launch_browser and has_desktop():
            # Some browser launchers wait for the first HTTP response.
            Thread(target=open_browser, args=(server.server_port,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="Private local run directory")
    source.add_argument(
        "--demo", action="store_true", help="Use only bundled synthetic milestones"
    )
    source.add_argument(
        "--open-port",
        type=int,
        metavar="PORT",
        help="Open an existing loopback dashboard on this desktop and exit",
    )
    parser.add_argument(
        "--codex",
        action="store_true",
        help="Include local activity for this Codex PM and its direct workers",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Print the URL without opening a browser",
    )
    parser.add_argument(
        "--port", type=int, default=0, help="Local port (default: automatic)"
    )
    parser.add_argument(
        "--title",
        nargs="+",
        default=[],
        help="Optional public model alias for this viewer",
    )
    parser.add_argument(
        "--record",
        metavar="JSON",
        help="Append one public event from JSON or '-' for UTF-8 stdin, then exit",
    )
    args = parser.parse_args()
    args.title = " ".join(args.title)
    if args.run and (
        not args.run.is_dir()
        or args.run.is_symlink()
        or args.run.resolve() != args.run.absolute()
    ):
        parser.error("Choose an existing, unlinked coordinator run directory")
    if args.title and (
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._()+-]{0,47}", args.title)
        or PRIVATE_TEXT.search(args.title)
    ):
        parser.error("Use a short public model alias without paths or private values")
    if args.codex and (not args.run or args.record is not None):
        parser.error("Use --codex only when serving a run")
    if args.record is not None and (not args.run or args.port or args.title):
        parser.error("Use --record only with --run")
    if args.open_port is not None:
        if args.no_browser or args.port or args.title:
            parser.error("Use --open-port by itself")
        if not 1 <= args.open_port <= 65535:
            parser.error("Port out of range")
        if not has_desktop():
            parser.error("Run --open-port on the desktop host")
    if not 0 <= args.port <= 65535:
        parser.error("Port out of range")
    try:
        if args.open_port is not None:
            open_existing(args.open_port)
        elif args.record is not None:
            record(args.run.resolve(), args.record)
        else:
            serve(
                args.run.resolve() if args.run else None,
                args.port,
                args.title,
                launch_browser=not args.no_browser,
                codex=args.codex,
            )
    except json.JSONDecodeError:
        parser.error("Invalid JSON. Supply one complete milestone object")
    except ValueError as exc:
        parser.error(str(exc))
    except (OSError, RecursionError, OverflowError) as exc:
        parser.error(
            f"Dashboard operation failed ({type(exc).__name__}). Check the local port, directory and event format."
        )


if __name__ == "__main__":
    main()
