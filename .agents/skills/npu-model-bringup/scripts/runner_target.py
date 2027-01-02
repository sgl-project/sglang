"""Linux side of one remote command. No listener, shell hooks or log parsing."""

import base64
import contextlib
import fcntl
import hashlib
import json
import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def send(**fields):
    print(json.dumps(fields), flush=True)


def checked(path):
    if path.resolve() != path:
        raise ValueError("Linked remote path")
    return path


def child_path(root, name):
    if not name or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("Expected a relative path under the remote root")
    return checked(root / name)


def reader(path):
    fd = os.open(checked(path), os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        os.close(fd)
        raise ValueError("Expected an unlinked regular file")
    return os.fdopen(fd, "rb")


def publish(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(json.dumps(value).encode())
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def transfer(root, action, request):
    name = request["path"]
    path = child_path(root, name)
    if name.split("/")[0] == "jobs" and not (
        action == "download" and re.fullmatch(r"jobs/[a-f0-9]{32}/work/.+", name)
    ):
        raise ValueError("Reserved job metadata")
    sha = hashlib.sha256()
    if action == "download":
        with reader(path) as stream:
            for chunk in iter(lambda: stream.read(65536), b""):
                sha.update(chunk)
                send(data=base64.b64encode(chunk).decode())
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            try:
                for chunk in iter(lambda: sys.stdin.buffer.read(65536), b""):
                    sha.update(chunk)
                    temp.write(chunk)
                if sha.hexdigest() != request["sha256"]:
                    raise ValueError("Upload digest mismatch")
                temp.flush()
                os.link(temp.name, path)
            finally:
                os.unlink(temp.name)
    return {"sha256": sha.hexdigest()}


def stage(job, binding, request):
    raw = base64.b64decode(request["spec"], validate=True)
    if hashlib.sha256(raw).hexdigest() != binding:
        raise ValueError("Invalid job digest")
    spec = json.loads(raw)
    job.parent.mkdir(exist_ok=True)
    job.mkdir()
    work = job / "work"
    work.mkdir()
    for name, expected in spec["files"].items():
        data = base64.b64decode(request["files"][name], validate=True)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Input digest mismatch")
        path = child_path(work, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    with (job / "helper.py").open("xb") as f:
        f.write(globals()["helper_source"])
    with (job / "job.json").open("xb") as f:
        f.write(raw)
    return {"status": "staged"}


def identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
    except (ProcessLookupError, FileNotFoundError):
        return None
    if fields[0] in (b"Z", b"X"):
        return None
    return {"pid": pid, "pgid": int(fields[2]), "start_ticks": int(fields[19])}


def group_active(pgid):
    # A zombie can keep a process group visible after all work has ended.
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            process = identity(int(p.name))
            if process and process["pgid"] == pgid:
                return True
    return False


def claim(job):
    try:
        (job / "claim").mkdir()
        return True
    except FileExistsError:
        return False


def acquire(root, names, stack):
    handles = []
    for name in names:
        path = child_path(root, name)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        stack.callback(os.close, fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Invalid lock file")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        handles.append(fd)
    return handles


def supervise(job, child):
    stopping = False
    while True:
        try:
            return child.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            if not stopping and (job / "stop").exists():
                # Only this parent can signal its own unreaped session leader.
                try:
                    if (
                        os.getsid(child.pid) == child.pid
                        and os.getpgid(child.pid) == child.pid
                    ):
                        os.killpg(child.pid, signal.SIGTERM)
                        stopping = True
                except ProcessLookupError:
                    pass


def run_job(root, job, spec):
    if not claim(job):
        return
    state = dict(
        wrapper=identity(os.getpid()),
        status="starting",
        exit_code=None,
        resources="held",
    )
    receipt = job / "status.json"
    publish(receipt, state)
    try:
        with contextlib.ExitStack() as stack:
            handles = acquire(root, spec["locks"], stack)
            if handles:
                publish(receipt, {**state, "status": "reserved"})
                # Expire only an unanswered reservation, not the workload.
                deadline = time.monotonic() + 90
                while not (job / "approved").exists():
                    if time.monotonic() >= deadline or (job / "stop").exists():
                        state.update(status="refused", reason="reservation_cancelled")
                        return
                    time.sleep(0.1)
            if (job / "stop").exists():
                state.update(status="refused", reason="cancelled_before_start")
                return
            for name, expected in spec["files"].items():
                with reader(child_path(job / "work", name)) as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                        raise ValueError("Staged input changed")
            out = stack.enter_context((job / "stdout.log").open("xb"))
            err = stack.enter_context((job / "stderr.log").open("xb"))
            try:
                child = subprocess.Popen(
                    spec["argv"],
                    cwd=checked(job / "work") if spec["files"] else root,
                    env=os.environ | spec["env"],
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    start_new_session=True,
                    pass_fds=handles,
                )
            except OSError as exc:
                err.write(f"{spec['argv'][0]}: {exc.strerror}\n".encode())
                state.update(
                    status="refused",
                    reason="exec_failed",
                    code=127 if exc.errno == 2 else 126,
                )
                return
            state.update(status="running", pid=child.pid, pgid=child.pid)
            publish(receipt, state)
            rc = supervise(job, child)
            state.update(status="exited", exit_code=rc)
            if group_active(child.pid):
                publish(receipt, state)
                while group_active(child.pid):
                    time.sleep(1)
    except BlockingIOError:
        state.update(status="refused", reason="lock_busy", code=75)
    except (OSError, ValueError) as exc:
        state.update(
            status="unknown" if "pid" in state else "refused", reason=type(exc).__name__
        )
    finally:
        state.pop("wrapper")
        state["resources"] = "unknown" if state["status"] == "unknown" else "released"
        publish(receipt, state)


def status(job):
    try:
        with reader(job / "status.json") as stream:
            row = json.load(stream)
    except FileNotFoundError:
        return {"status": "starting", "exit_code": None}
    owner = row.pop("wrapper", None)
    if owner and identity(owner["pid"]) != owner:
        row["resources"] = "unknown"
        if row["exit_code"] is None:
            row.update(status="unknown", reason="wrapper_missing")
    elif row["status"] == "running" and (job / "stop").exists():
        row["status"] = "stopping"
    return row


def output(job, offsets):
    for name in ("stdout", "stderr"):
        try:
            stream = reader(job / (name + ".log"))
        except FileNotFoundError:
            continue
        with stream:
            stream.seek(offsets.get(name, 0))
            remaining = os.fstat(stream.fileno()).st_size - stream.tell()
            while remaining > 0:
                data = stream.read(min(remaining, 65536))
                if not data:
                    break
                send(**{name: base64.b64encode(data).decode()})
                remaining -= len(data)
            offsets[name] = stream.tell()


def observe(job, action):
    if action == "stop":
        if claim(job):
            publish(
                job / "status.json",
                dict(
                    status="refused",
                    reason="cancelled_before_start",
                    exit_code=None,
                    resources="released",
                ),
            )
        elif status(job)["status"] in ("starting", "reserved", "running"):
            fd = os.open(job / "stop", os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            os.close(fd)
    elif action == "approve" and status(job)["status"] == "reserved":
        with (job / "approved").open("xb"):
            pass
    offsets = {}
    deadline = time.monotonic() + 90
    while True:
        row = status(job)
        if action in ("wait", "logs"):
            output(job, offsets)
        if (action == "begin" and row["status"] == "starting") or (
            action == "approve" and row["status"] == "reserved"
        ):
            if time.monotonic() >= deadline:
                return {
                    "status": "unknown",
                    "reason": "start_unconfirmed",
                    "exit_code": None,
                }
        elif action != "wait" or row["status"] not in ("running", "stopping"):
            return row
        time.sleep(0.2)


def main():
    os.umask(0o077)
    action, directory, job_id, binding = sys.argv[1:]
    root = checked(Path(directory))
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("Missing remote root")
    if action in ("upload", "download"):
        return transfer(root, action, json.loads(sys.stdin.buffer.readline()))
    if not re.fullmatch("[0-9a-f]{32}", job_id):
        raise ValueError("Invalid job ID")
    job = checked(root / "jobs" / job_id)
    if action == "stage":
        return stage(job, binding, json.load(sys.stdin.buffer))
    with reader(job / "job.json") as stream:
        data = stream.read()
    if hashlib.sha256(data).hexdigest() != binding:
        raise ValueError("Job binding mismatch")
    if action == "launch":
        run_job(root, job, json.loads(data))
        return None
    return observe(job, action)


if __name__ == "__main__":
    try:
        result = main()
        if result is not None:
            send(result=result)
    except (OSError, ValueError) as exc:
        send(error=exc.strerror if isinstance(exc, OSError) else str(exc))
