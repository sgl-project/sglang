"""Execute programs in the bound remote container and return their original streams."""

import argparse
import base64
import hashlib
import json
import os
import re
import runpy
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
TARGET = (SCRIPTS / "runner_target.py").read_text(encoding="utf8").encode()
# Keep the SSH command short. Only the detached launcher lacks a stdin pipe.
BOOTSTRAP = """import hashlib, sys
from pathlib import Path
size, expected = int(sys.argv.pop()), sys.argv.pop()
if sys.argv[1] == "launch":
    path = Path(sys.argv[2]) / "jobs" / sys.argv[3] / "helper.py"
    if path.resolve() != path or not path.is_file() or path.stat().st_size != size:
        sys.exit("Invalid helper file")
    source = path.read_bytes()
else:
    source = sys.stdin.buffer.read(size)
if hashlib.sha256(source).hexdigest() != expected:
    sys.exit("Runner helper digest mismatch")
exec(compile(source, "runner_target.py", "exec"), {"__name__": "__main__", "helper_source": source})
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def relative(name):
    if any(
        not part
        or part in (".", "..")
        or part.endswith((".", " "))
        or re.search(r'[\\:*?"<>|\x00-\x1f]', part)
        or re.fullmatch(
            r"(?i)(?:con|aux|prn|nul|com[1-9]|lpt[1-9])", part.split(".")[0]
        )
        for part in name.split("/")
    ):
        raise ValueError("Use a relative file name with forward slashes")
    return name


def local_file(path):
    info = path.lstat()
    if path.resolve() != path or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("Expected an unlinked regular file")
    return path


def job_id(value):
    if not re.fullmatch("[0-9a-f]{32}", value):
        raise ValueError("Expected the job ID returned by exec")
    return value


def command(args, run):
    argv = args.argv
    if args.argv_file:
        if argv:
            raise ValueError("Use either --argv-file or trailing arguments")
        argv = json.loads(local_file(run / args.argv_file).read_bytes())
        if not isinstance(argv, list) or not all(isinstance(v, str) for v in argv):
            raise ValueError("Expected a JSON array of strings")
    elif argv and argv[0] == "--":
        argv = argv[1:]
    names = list(args.file)
    if args.script:
        interpreter = {".py": "python3", ".sh": "bash"}.get(Path(args.script).suffix)
        if not interpreter:
            raise ValueError(
                "Use --file and an explicit interpreter for this script type"
            )
        argv = [interpreter, "--", args.script, *argv]
        names.append(args.script)
    if not argv or not argv[0] or any("\x00" in arg for arg in argv):
        raise ValueError("Specify --script or -- PROGRAM [ARG ...]")
    files = {}
    remaining = 16 * 1024 * 1024
    for name in dict.fromkeys(names):
        with local_file(run / name).open("rb") as stream:
            data = stream.read(remaining + 1)
            if len(data) > remaining:
                raise ValueError("Use upload for inputs over 16 MiB")
        if name == args.script and data.startswith((b"\xff\xfe", b"\xfe\xff")):
            data = data.decode("utf-16").encode("utf8")
        if name == args.script and name.endswith(".sh"):
            data = data.removeprefix(b"\xef\xbb\xbf").replace(b"\r\n", b"\n")
        remaining -= len(data)
        if remaining < 0:
            raise ValueError("Use upload for inputs over 16 MiB")
        files[name] = data
    return argv, files


def receive(stream, download):
    outputs = {"stdout": sys.stdout.buffer, "stderr": sys.stderr.buffer}
    if download is not None:
        outputs = {"data": download}
    for line in stream:
        frame = json.loads(line)
        if "error" in frame:
            raise RuntimeError(frame["error"])
        if "result" in frame:
            return frame["result"]
        (name,) = frame
        dest = outputs[name]
        dest.write(base64.b64decode(frame[name], validate=True))
        dest.flush()
    raise RuntimeError("Connection closed without a remote result")


def call(
    target, action, job=None, *, request=None, upload=None, download=None, devices=None
):
    instance = target.verify(devices)
    if job and instance != job["instance"]:
        raise ValueError("Container instance changed; reconcile the original job")
    detached = action == "launch"
    command_line = shlex.join(
        [
            "docker",
            "exec",
            "-d" if detached else "-i",
            target.cid,
            "python3",
            "-I",
            "-B",
            "-c",
            BOOTSTRAP,
            action,
            str(target.root),
            job["id"] if job else "-",
            job["digest"] if job else "-",
            digest(TARGET),
            str(len(TARGET)),
        ]
    )
    # Frame stdout and stderr separately; SSH banners are not program output.
    with (
        tempfile.TemporaryFile() as errors,
        subprocess.Popen(
            [*target.route, command_line],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        ) as proc,
    ):
        try:
            with proc.stdin:
                if not detached:
                    proc.stdin.write(TARGET)
                    if request is not None:
                        proc.stdin.write(json.dumps(request).encode() + b"\n")
                    if upload is not None:
                        shutil.copyfileobj(upload, proc.stdin)
            result = None if detached else receive(proc.stdout, download)
            if proc.wait():
                raise RuntimeError(
                    f"Transport failed during {action} (exit {proc.returncode})"
                )
            return result
        except BaseException:
            proc.kill()
            raise


def transfer(target, run, args):
    path = run / args.local
    if args.local.split("/")[0].lower() == "jobs" or path.resolve() != path:
        raise ValueError("Reserved or linked local path")
    request = {"path": args.remote}
    if args.action == "upload":
        target.check_active()
        with local_file(path).open("rb") as stream:
            request["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            result = call(target, "upload", request=request, upload=stream)
            if result != {"sha256": request["sha256"]}:
                raise ValueError("Upload digest mismatch")
    else:
        if path.exists() or path.is_symlink():
            raise ValueError("Choose a new download destination")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            try:
                result = call(target, "download", request=request, download=out)
                out.seek(0)
                if hashlib.file_digest(out, "sha256").hexdigest() != result["sha256"]:
                    raise ValueError("Download digest mismatch")
                os.link(out.name, path)
            finally:
                out.close()
                os.unlink(out.name)
    print(json.dumps(result))
    return 0


def submit(target, run, args, path):
    argv, files = command(args, run)
    devices = target.devices(args.devices)
    locks, env = target.resources(devices)
    spec = json.dumps(
        dict(
            id=path.stem,
            argv=argv,
            locks=locks,
            env=env,
            files={k: digest(v) for k, v in files.items()},
        )
    ).encode()
    job = dict(
        id=path.stem,
        instance=target.verify(devices),
        root=str(target.root),
        container=target.cid,
        receipt=target.receipt,
        digest=digest(spec),
        helper=digest(TARGET),
    )
    # Inherit the private workspace ACL on Windows, including the calling sandbox.
    path.parent.mkdir(mode=0o777 if os.name == "nt" else 0o700, exist_ok=True)
    with path.open("x", encoding="utf8") as stream:
        json.dump(job, stream)
        stream.flush()
        os.fsync(stream.fileno())
    payload = dict(
        spec=base64.b64encode(spec).decode(),
        files={k: base64.b64encode(v).decode() for k, v in files.items()},
    )
    if call(target, "stage", job, request=payload)["status"] != "staged":
        raise RuntimeError("Input transfer not confirmed")
    call(target, "launch", job)
    row = call(target, "begin", job)
    if row["status"] == "reserved":
        row = call(target, "approve", job, devices=devices)
    return job, row


def existing(target, path):
    job = json.loads(local_file(path).read_bytes())
    if (
        job["id"] != path.stem
        or job["container"] != target.cid
        or job["root"] != str(target.root)
        or job["receipt"] != target.receipt
        or job["helper"] != digest(TARGET)
        or not re.fullmatch("[a-f0-9]{64}", job["digest"])
    ):
        raise ValueError("Use the original job, run directory and Runner version")
    return job


def execute(target, run, args):
    if args.action in ("upload", "download"):
        return transfer(target, run, args)
    submitting = args.action == "exec"
    identifier = uuid.uuid4().hex if submitting else args.id
    path = run / "jobs" / (identifier + ".json")
    if path.resolve() != path:
        raise ValueError("Unsafe job record path")
    try:
        if submitting:
            job, row = submit(target, run, args, path)
            if not args.background:
                row = call(target, "wait", job)
        else:
            job = existing(target, path)
            row = call(target, args.action, job)
    except (KeyboardInterrupt, Exception):
        if path.exists():
            print(f"Job {identifier}: check status before retrying.", file=sys.stderr)
        raise
    if args.action == "logs":
        return 0
    if args.action in ("status", "stop") or (submitting and args.background):
        print(json.dumps(dict(job_id=identifier, **row)))
        if args.action != "exec":
            return 0
    if row["status"] == "refused":
        print(f"Job {identifier} not started: {row['reason']}", file=sys.stderr)
        return row.get("code", 125)
    if row["status"] == "exited":
        rc = row["exit_code"]
        return 128 - rc if rc < 0 else rc
    if submitting and args.background and row["status"] == "running":
        return 0
    print(
        f"Job {identifier}: {row['status']}; check status, do not resubmit.",
        file=sys.stderr,
    )
    return 125


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--run", required=True, type=Path, help="Private coordinator run directory"
    )
    actions = parser.add_subparsers(dest="action", required=True)
    cmd = actions.add_parser("exec", allow_abbrev=False)
    cmd.add_argument(
        "--background",
        action="store_true",
        help="Return a job handle instead of following the command",
    )
    cmd.add_argument("--devices", help="Authorized original device IDs or all")
    cmd.add_argument("--script", type=relative, help="Stage a local .sh or .py script")
    cmd.add_argument(
        "--file",
        type=relative,
        action="append",
        default=[],
        help="Stage an additional local file",
    )
    cmd.add_argument(
        "--argv-file", type=relative, help="Local JSON argument array instead of -- ..."
    )
    cmd.add_argument(
        "argv", nargs=argparse.REMAINDER, help="-- PROGRAM ARG ... or -- SCRIPT_ARG ..."
    )
    for action in ("status", "logs", "wait", "stop"):
        actions.add_parser(action).add_argument("id", type=job_id)
    for action in ("upload", "download"):
        cmd = actions.add_parser(action)
        for name in ("local", "remote") if action == "upload" else ("remote", "local"):
            cmd.add_argument(name, type=relative)
    return parser.parse_args()


def main():
    args = parse_args()
    run = args.run.absolute()
    if run.resolve() != run or not run.is_dir():
        raise ValueError("Use an existing unlinked private run directory")
    connection = runpy.run_path(str(SCRIPTS / "e0/runner_connection.py"))["Connection"]
    with tempfile.TemporaryDirectory(prefix="runner-") as tmp:
        return execute(connection(run, Path(tmp)), run, args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"Runner: {exc}", file=sys.stderr)
        sys.exit(125)
