"""Optional, local-only Codex thread metadata for the bring-up dashboard."""

import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from threading import Lock

_CHILDREN = """
    SELECT id, rollout_path, agent_path, agent_nickname FROM threads WHERE id = ?
    UNION ALL
    SELECT t.id, t.rollout_path, t.agent_path, t.agent_nickname
    FROM thread_spawn_edges AS e JOIN threads AS t ON e.child_thread_id = t.id
    WHERE e.parent_thread_id = ? ORDER BY id
"""


class Activity:
    def __init__(self):
        self.offset = 0
        self.compactions = 0
        self.wait = None
        self.status = None
        self.at = None
        self.usage = None

    def update(self, item: dict) -> None:
        kind = item.get("type")
        payload = item.get("payload")
        if not isinstance(payload, dict):
            return
        event = payload.get("type")
        if kind == "event_msg" and event == "task_started":
            self.status = "running"
            self.wait = None
            self.usage = None
        elif self.status not in ("running", "waiting"):
            return
        elif kind == "event_msg" and event == "task_complete":
            self.status = "returned" if payload.get("last_agent_message") else "stopped"
        elif kind == "event_msg" and event in ("turn_aborted", "turn_failed", "error"):
            self.status = "stopped"
        elif kind == "event_msg" and event == "token_count":
            info = payload.get("info") or {}
            if not info:
                return
            self.usage = {
                "input": (info.get("last_token_usage") or {}).get("input_tokens"),
                "window": info.get("model_context_window"),
            }
        elif kind == "compacted":
            self.compactions += 1
            self.usage = None
        elif kind == "response_item" and event == "function_call":
            if payload.get("name") in ("wait_agent", "wait"):
                self.wait = payload.get("call_id")
                self.status = "waiting"
        elif kind == "response_item" and event == "function_call_output":
            if self.wait and payload.get("call_id") == self.wait:
                self.wait = None
                self.status = "running"
        else:
            return
        self.at = item.get("timestamp")

    def consume(self, path: Path, uid: str, parent: str | None) -> None:
        with path.open("rb") as file:
            if not self.offset:
                header = json.loads(file.readline(1024 * 1024))
                meta = header.get("payload") or {}
                if header.get("type") != "session_meta" or meta.get("id") != uid:
                    raise ValueError("Unexpected thread")
                if parent and meta.get("parent_thread_id") != parent:
                    raise ValueError("Unexpected parent")
                # A fork can replay another thread's actions before its own turn.
                if meta.get("forked_from_id"):
                    raise ValueError("Inherited history is not a worker signal")
            else:
                file.seek(self.offset)
            for line in file:
                if not line.endswith(b"\n"):
                    file.seek(-len(line), os.SEEK_CUR)
                    break
                if line.startswith(b"{") and len(line) <= 1024 * 1024:
                    self.update(json.loads(line))
            self.offset = file.tell()


class CodexActivity:
    def __init__(self):
        self.home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")).resolve()
        self.root = os.environ.get("CODEX_THREAD_ID", "")
        self.threads = {}
        self.lock = Lock()

    def bindings(self) -> list:
        if not re.fullmatch(r"[0-9a-f-]{36}", self.root):
            return []
        db = self.home / "state_5.sqlite"
        if db.resolve() != db or not db.is_file():
            return []
        with closing(
            sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=0.2)
        ) as conn:
            return conn.execute(_CHILDREN, (self.root, self.root)).fetchall()

    def read(self, stages, roles, valid_context, timestamp) -> dict:
        agents = []
        unavailable = False
        with self.lock:
            try:
                bindings = self.bindings()
            except (sqlite3.Error, OSError, RuntimeError):
                bindings = []
            for uid, filename, task, name in bindings:
                parent = None if uid == self.root else self.root
                stage, role = None, "pm"
                if parent:
                    match = re.fullmatch(
                        r"/root/(e0|s[1-6]|s3[._]5)[_-]([a-z]+)(?:[_-][a-z0-9_-]+)?",
                        task or "",
                    )
                    if not match:
                        continue
                    stage, role = match[1].upper().replace("_", "."), match[2]
                    if stage not in stages or role not in roles or role == "pm":
                        continue
                try:
                    path = Path(filename)
                    if (
                        not path.is_relative_to(self.home / "sessions")
                        or path.resolve() != path
                        or not path.name.endswith(f"-{uid}.jsonl")
                        or not path.is_file()
                        or path.stat().st_nlink != 1
                    ):
                        raise ValueError("Unsafe thread file")
                    info = path.stat()
                    key = (uid, info.st_ino)
                    if (
                        key not in self.threads
                        or self.threads[key].offset > info.st_size
                    ):
                        self.threads[key] = Activity()
                    state = self.threads[key]
                    state.consume(path, uid, parent)
                    if not state.status:
                        continue
                    alias = (
                        name
                        if parent and re.fullmatch(r"[A-Za-z]{1,24}", name or "")
                        else role.upper()
                    )
                    row = dict(
                        stage=stage,
                        role=role,
                        agent=alias,
                        status=state.status,
                        at=timestamp(state.at),
                        compactions=state.compactions,
                    )
                    if valid_context(state.usage):
                        row["context"] = state.usage
                    agents.append(row)
                except (
                    OSError,
                    ValueError,
                    AttributeError,
                    TypeError,
                    RuntimeError,
                    OverflowError,
                ):
                    unavailable = True
        return {
            "agents": agents,
            "activity_unavailable": unavailable
            or not any(a["role"] == "pm" for a in agents),
        }
