#!/usr/bin/env python3
"""Orchestrate E0 for a single Ascend A3 or A5 target, without NPU computation."""

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import uuid
from pathlib import Path, PurePosixPath

TASKS = Path(__file__).resolve().parent
SCHEMA = "npu-bringup-e0/v1"
PHASES = ("local", "host", "container", "repos", "benchmark", "kb", "accuracy")
EVALSCOPE_VERSION = "1.16.0"
GPQA_REVISION = "a80d702519042a0dadaff048289cc008839a8e22"
GPQA_SHA256 = "514eb956ff0f47448621996533cfd30882130cec57984e267846c0e1d58fc50f"
GPQA_COUNT = 198
PRODUCTS = {"A3": "Ascend910", "A5": "Ascend950"}
RUNTIME = {
    "sglang": ("https://github.com/sgl-project/sglang.git", "main"),
    "sgl-kernel-npu": ("https://github.com/sgl-project/sgl-kernel-npu.git", "main"),
    "ops-transformer": ("https://gitcode.com/cann/ops-transformer.git", "cann"),
}
BENCH = {
    "benchmark": ("https://github.com/AISBench/benchmark.git", "master"),
    "tools": ("https://github.com/rayn-zzz/aisbench_auto_tools_prefix.git", "main"),
}
KNOWLEDGE = {
    "cannbot-knowledge": ("https://gitcode.com/cann/cannbot-knowledge.git", "master"),
    "sglang-kb": ("https://gitcode.com/pengpengR/sglang-kb.git", "main"),
}
RUNTIME_MOUNTS = {
    "/usr/local/Ascend/driver",
    "/usr/local/Ascend/firmware",
    "/usr/local/dcmi",
    "/usr/local/sbin",
    "/usr/local/sbin/npu-smi",
    "/etc/ascend_install.info",
    "/etc/hccn.conf",
    "/var/queue_schedule",
}


def validate(cfg):
    if cfg["schema"] != SCHEMA:
        raise ValueError(f"Expected {SCHEMA}")
    t, c, m = cfg["target"], cfg["container"], cfg.setdefault("mindie", {})
    if t.setdefault("npu_mode", "static-only") not in ("static-only", "direct"):
        raise ValueError("Use static-only for setup or direct for authorized NPU execution")
    if not re.fullmatch(r"[A-Za-z0-9][\w.:-]*", t["alias"]):
        raise ValueError("Invalid SSH alias; specify user and port separately")
    if not m.get("client") and (os.getenv("CODEX_THREAD_ID") or os.getenv("CODEX_SESSION_ID")):
        m["client"] = "codex"
    if m.get("client") not in ("codex", "cc", "agy", "dsh", "kimi", "wb", "oc", "omp", "zcode"):
        raise ValueError("Use the client ID (codex or cc), not a hostname")
    for section, key in (
        (c, "privileged"),
        (m, "auto_install"),
        (cfg.get("aisbench", {}), "install"),
    ):
        if key in section and type(section[key]) is not bool:
            raise ValueError(f"{key} must be a JSON boolean")
    for field in ("weights_path", "work_root"):
        path = PurePosixPath(c[field])
        if (
            not path.is_absolute()
            or str(path) == "/"
            or ".." in path.parts
            or re.search(r"[<>\r\n]", c[field])
        ):
            raise ValueError(f"Invalid absolute container path: {field}")
    if c.get("name"):
        if not re.fullmatch(r"[a-zA-Z0-9][\w.-]*", c["name"]):
            raise ValueError("Invalid container name")
    else:
        if c.get("privileged") is not True:
            raise ValueError("Need approval for privileged Docker with host network and IPC")
        path = PurePosixPath(c["weights_path"])
        if (
            not c.get("image")
            or c.get("approved_mounts")
            or len(path.parts) < 3
            or str(path) == "/home/weights"
            or path.parts[1] in ("dev", "proc", "sys", "etc", "root", "run")
            or re.search(r"[,\"]", str(path))
        ):
            raise ValueError("Supply a trusted image and only a dedicated model directory")
    if c.get("image") and not re.fullmatch(r"[\w][\w./:-]*(?:@sha256:[0-9a-f]{64})?", c["image"]):
        raise ValueError("Invalid image reference")
    if t.get("machine_type") not in PRODUCTS:
        raise ValueError("Set target.machine_type to A3 or A5")
    tag = c.get("image", "").rsplit("/", 1)[-1].partition(":")[2]
    markers = set(re.findall(r"(?:^|[-_.])(a3|a5|950(?:dt|pr)?)(?=[-_.]|$)", tag.lower()))
    if any(("A3" if x == "a3" else "A5") != t["machine_type"] for x in markers):
        raise ValueError(
            "Image platform marker differs from the requested platform; confirm the image"
        )


def run(*args, stdin=None, timeout=600):
    proc = subprocess.run(
        args,
        input=stdin,
        capture_output=True,
        timeout=timeout,
        text=True,
        encoding="utf8",
        errors="replace",
    )
    if proc.returncode:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"{args[0]} exit {proc.returncode}: {detail[-420:]}")
    return proc.stdout.strip()


def save(path, data):
    if path.is_symlink():
        raise ValueError("Unsafe result path")
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False, encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(f.name, path)


def ssh_route(t, scratch):
    args = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ForwardAgent=no",
    ]
    original = Path(t.get("ssh_config", Path.home() / ".ssh/config")).expanduser().resolve()
    if t.get("ssh_config") and not original.is_file():
        raise ValueError("SSH config not found")
    if original.is_file():
        config = scratch / "ssh_config"
        include = str(original).replace("\\", "\\\\").replace('"', '\\"')
        mux = ""
        if os.name != "nt":
            # OpenSSH expands %C to 40 bytes and appends a 17-byte temporary suffix.
            # Leave room for the NUL on Unix systems with a 104-byte sun_path.
            if len(os.fsencode(scratch / "ssh-")) + 40 + 17 < 104 and "%" not in str(scratch):
                mux = (
                    "    ControlMaster auto\n    ControlPersist 30\n"
                    f'    ControlPath "{scratch}/ssh-%C"\n'
                )
            else:
                mux = "    ControlMaster no\n    ControlPath none\n"
        config.write_text(
            "Host *\n    BatchMode yes\n    StrictHostKeyChecking yes\n"
            "    GSSAPIAuthentication no\n    ForwardAgent no\n"
            f'{mux}    Include "{include}"\n',
            encoding="utf8",
        )
        config.chmod(0o600)
        args += ["-F", str(config)]
    for key, flag in [("identity_file", "-i"), ("port", "-p"), ("user", "-l")]:
        if t.get(key):
            args += [flag, str(t[key])]
    if t.get("identity_file"):
        args += ["-o", "IdentitiesOnly=yes"]
    return [*args, "--", t.get("host", t["alias"])]


def remote(route, task, *args, cid=None):
    prefix = ["docker", "exec", "-i", cid] if cid else []
    command = shlex.join([*prefix, "bash", "-s", "--", *args])
    return run(*route, command, stdin=(TASKS / task).read_text(encoding="utf8"))


def local(options, action, scratch):
    if sys.version_info < (3, 11):
        raise ValueError("Need Python 3.11+")
    os.environ["MINDIE_PYTHON"] = sys.executable
    bundle = options.get("bundle_dir")
    lines = run(
        "bash",
        TASKS / "install_mindie.sh",
        options["client"],
        action if options.get("auto_install", True) else "check",
        str(Path(bundle).resolve()) if bundle else "",
        options.get("bin", ""),
        scratch,
    ).splitlines()
    cli, version, installed, fixed = lines[-4:]
    checks = json.loads((scratch / "doctor.json").read_bytes())["checks"]
    privacy = next((x.get("details") for x in checks if x["name"] == "privacy"), None)
    return dict(
        cli=cli,
        client=options["client"],
        version=version,
        doctor_ok=True,
        installed=installed == "1",
        repaired_privacy=fixed == "1",
        privacy=privacy,
    )


def inventory(t, observed):
    listing = observed["listing"]
    cards = re.search(r"Total Count\s*:\s*(\d+)", listing)
    card_ids = [int(x) for x in re.findall(r"NPU ID\s*:\s*(\d+)", listing)]
    nodes = observed["nodes"]
    if (
        not cards
        or not nodes
        or len(card_ids) != int(cards[1])
        or len(set(card_ids)) != len(card_ids)
        or len(nodes) != len(set(nodes))
    ):
        raise ValueError("Host device or physical card count mismatch")

    info = observed["info"]
    header = re.search(r"\bProcess id\b", info, re.I)
    if not header:
        raise ValueError("Missing NPU process inventory; do not allocate")
    health = info[: header.start()]
    platform = t["machine_type"]
    products = set()
    mapping = {}
    rows = health.splitlines()
    for i, row in enumerate(rows):
        match = re.match(r"\|\s*(\d+)\s+(Ascend\w+)\s*\|\s*([^|]+)\|", row.strip())
        if not match:
            continue
        card, product, status = match.groups()
        card = int(card)
        if not product.startswith(PRODUCTS[platform]):
            raise ValueError("Host product and requested platform differ")
        if status.strip() != "OK":
            raise ValueError(f"Unhealthy or unknown device on card {card}; do not allocate")
        products.add(product)
        # Dual-chip cards expose Chip and Phy-ID on the second line of each health row.
        detail = (
            re.match(r"\|\s*(\d+)\s+(\d+)\s*\|", rows[i + 1].strip()) if i + 1 < len(rows) else None
        )
        if detail:
            chip, device = map(int, detail.groups())
        elif len(nodes) == len(card_ids):
            chip, device = 0, card
        else:
            raise ValueError("Missing chip / physical device mapping")
        if (card, chip) in mapping:
            raise ValueError("Duplicate NPU chip mapping")
        mapping[card, chip] = device
    if {card for card, _ in mapping} != set(card_ids) or sorted(mapping.values()) != sorted(nodes):
        raise ValueError("NPU health rows differ from physical cards or device nodes")

    busy, idle = set(), set()
    for line in info[header.end() :].splitlines():
        empty = re.search(r"No running processes found in NPU\s+(\d+)", line, re.I)
        if empty:
            idle.add(int(empty[1]))
            continue
        row = re.match(r"\|\s*(\d+)(?:\s+(\d+))?\s*\|\s*(\d+)\s*\|", line.strip())
        if row:
            card = int(row[1])
            if card not in card_ids:
                raise ValueError("Unknown NPU card in process inventory")
            if row[2] is None:
                busy.update(device for (c, _), device in mapping.items() if c == card)
            elif (card, int(row[2])) in mapping:
                busy.add(mapping[card, int(row[2])])
            else:
                raise ValueError("Unknown NPU chip in process inventory")
    occupied = {card for (card, _), device in mapping.items() if device in busy}
    if idle & occupied or idle | occupied != set(card_ids):
        raise ValueError("Incomplete or conflicting NPU process inventory; do not allocate")
    return dict(
        python=observed["python"],
        tz=observed["tz"],
        products=sorted(products),
        physical_cards=len(card_ids),
        alias=t["alias"],
        machine_type=platform,
        device_ids=sorted(nodes),
        busy=sorted(busy),
        npu_mode=t["npu_mode"],
    )


def host(t, route):
    return inventory(t, json.loads(remote(route, "setup_host.sh")))


def check_mounts(info, c):
    weights = PurePosixPath(c["weights_path"])
    root = PurePosixPath(c["work_root"])
    found = False
    for m in info["Mounts"]:
        dest = PurePosixPath(m["Destination"])
        source = m["Source"]
        if root.is_relative_to(dest) or dest.is_relative_to(root):
            raise ValueError(f"Work directory overlaps mount {dest}")
        if (
            dest == weights
            and not m["RW"]
            and m["Type"] == "bind"
            and (c.get("name") or source == str(weights))
        ):
            found = True
        elif str(dest) in RUNTIME_MOUNTS and not m["RW"] and source == str(dest):
            continue
        elif (
            dest.is_relative_to(weights)
            or source in ("/", "/home", "/root")
            or f"{source}:{dest}:{'rw' if m['RW'] else 'ro'}" not in c.get("approved_mounts", [])
        ):
            raise ValueError(f"Unexpected mount {dest}")
    if not found:
        raise ValueError("Expected an exact read-only weight mount")


def container_binding(t, c):
    return dict(
        target=t["alias"],
        host=t.get("host"),
        port=t.get("port"),
        user=t.get("user"),
        image=c["image"],
        weights_path=c["weights_path"],
        work_root=c["work_root"],
        privileged=True,
    )


def bound_container(t, c, h, action, state, docker):
    binding = container_binding(t, c)
    if state.is_symlink():
        raise ValueError("Invalid binding path")
    if state.exists():
        saved = json.loads(state.read_bytes())
        if saved["binding"] != binding or not re.fullmatch(
            r"bringup-e0-[0-9a-f]{16}", saved["name"]
        ):
            raise ValueError("Target changed; use a new private config directory")
        if docker("image", c["image"], "check", c["weights_path"]) != saved["image_id"]:
            raise ValueError("Image ID changed")
    else:
        if action != "apply":
            raise ValueError("Missing prior container binding")
        image_id = docker("image", c["image"], "apply", c["weights_path"])
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
            raise ValueError("Invalid image ID")
        saved = dict(binding=binding, name="bringup-e0-" + uuid.uuid4().hex[:16], image_id=image_id)
        # Record intent before creation. A lost reply must not trigger another container.
        with state.open("x", encoding="utf8") as f:
            json.dump(saved, f)
    if action == "apply" and not saved.get("id"):
        raw = docker(
            "create",
            saved["name"],
            saved["image_id"],
            c["weights_path"],
            ",".join(map(str, h["device_ids"])),
            h["machine_type"],
            "--privileged",
        )
    else:
        raw = docker("inspect", saved.get("id", saved["name"]))
    info = json.loads(raw)
    conf = info["Config"]
    runtime = info["HostConfig"]
    if (
        info["Name"] != "/" + saved["name"]
        or (conf.get("Labels") or {}).get("sglang.bringup.e0") != saved["name"]
        or info["Id"] != saved.get("id", info["Id"])
        or info["Image"] != saved["image_id"]
        or not runtime["Privileged"]
        or runtime["NetworkMode"] != "host"
        or runtime["IpcMode"] != "host"
        or conf["Entrypoint"] != ["sleep"]
        or conf["Cmd"] != ["infinity"]
    ):
        raise ValueError("Container identity mismatch")
    if not saved.get("id") and action == "apply":
        save(state, dict(saved, id=info["Id"]))
    return info


def container(cfg, h, route, action, state):
    c = cfg["container"]

    def docker(*args):
        return remote(route, "create_container.sh", *args)

    if c.get("name"):
        info = json.loads(docker("inspect", c["name"]))
        if info["Name"] != "/" + c["name"] or (
            c.get("image")
            and docker("image", c["image"], "check", c["weights_path"]) != info["Image"]
        ):
            raise ValueError("Named container identity mismatch")
    else:
        info = bound_container(cfg["target"], c, h, action, state, docker)
    check_mounts(info, c)
    hc = info["HostConfig"]
    cid = info["Id"]
    ids = sorted(
        int(d["PathOnHost"][12:])
        for d in hc.get("Devices") or []
        if re.fullmatch(r"/dev/davinci\d+", d["PathOnHost"])
        and d["PathOnHost"] == d["PathInContainer"]
    )
    if ids != h["device_ids"] or len(ids) != cfg["target"].get("expected_npu_count", len(ids)):
        raise ValueError(f"Device mismatch: host={h['device_ids']}, mapped={ids}")
    if "privileged" in c and hc["Privileged"] != c["privileged"]:
        raise ValueError("Privilege mismatch")
    if not info["State"]["Running"]:
        if c.get("name") or action != "apply" or info["State"]["Status"] != "created":
            raise ValueError("Not running; no automatic restart")
        run(*route, shlex.join(["docker", "start", "--", cid]))
    data = json.loads(docker("inventory", cid, c["weights_path"], c["work_root"]))
    if data["device_ids"] != ids or not data["weights_bytes"]:
        raise ValueError("Missing device nodes or weights")
    if h["machine_type"] == "A5" and not c.get("name") and data["ascend_use_fia"] != "1":
        raise ValueError("Expected ASCEND_USE_FIA=1 in new A5 container")
    return dict(
        **data,
        name=info["Name"][1:],
        id=cid,
        image_id=info["Image"],
        provider="existing" if c.get("name") else "docker",
        privileged=hc["Privileged"],
        network=hc["NetworkMode"],
        ipc=hc["IpcMode"],
        work_root=c["work_root"],
        runtime_verified=data["torch_npu_count"] == len(ids),
        weights_ro=True,
        npu_device_nodes=len(ids),
        mounts=[{k: m[k] for k in ("Source", "Destination", "RW")} for m in info["Mounts"]],
    )


def upload(route, cid, parent, files):
    def inside(*args):
        return run(*route, shlex.join(["docker", "exec", cid, *args]))

    inside("mkdir", "-p", "--", parent)
    stage = inside("mktemp", "-d", parent + "/.incoming-XXXXXXXX")
    if str(PurePosixPath(stage).parent) != parent:
        raise ValueError("Invalid staging directory")
    cmd = shlex.join(
        ["docker", "exec", "-i", cid, "tar", "--no-same-owner", "-xf", "-", "-C", stage]
    )
    with tempfile.TemporaryFile() as stream:
        with tarfile.open(fileobj=stream, mode="w") as tar:
            for item in files:
                tar.add(item, arcname=item.name)
        stream.seek(0)
        p = subprocess.run([*route, cmd], stdin=stream, capture_output=True, timeout=3600)
    if p.returncode:
        raise RuntimeError(f"Upload failed to {stage}: {p.stderr[-220:].decode(errors='replace')}")
    return stage


def specs(defaults, overrides):
    result = {}
    for k, (url, ref) in defaults.items():
        spec = dict(url=url, ref=ref)
        spec.update(overrides.get(k, {}))
        url = spec["url"]
        if not url.startswith(("https://", "ssh://", "file:///")) or re.search(
            r"https://[^/]*@|://[^/]*:[^/]*@|[?#\r\n]", url
        ):
            raise ValueError("Use credential-free Git URLs")
        result[k] = spec
    return result


def operator_revision(directory, container, path, url, action):
    version = container["cann"]
    if not version:
        raise ValueError("Set repos.ops-transformer.ref for unknown CANN")
    # A shallow checkout alone cannot prove that the upstream lacked the CANN branch.
    for filename in ("E0_RESULT.json", "E0_RESULT.repos.json", "E0_RESULT.benchmark.json"):
        receipt = directory / filename
        if receipt.is_symlink() or not receipt.is_file():
            continue
        evidence = json.loads(receipt.read_bytes()).get("evidence", {})
        previous = evidence.get("container", {})
        pin = evidence.get("repos", {}).get("ops-transformer", {})
        if (
            all(previous.get(k) == container[k] for k in ("id", "image_id", "cann"))
            and pin.get("path") == path
            and pin.get("url") == url
            and pin.get("ref") in (version, "master")
        ):
            return pin["ref"], pin["commit"]
    if action == "apply" and not url.startswith("file:///"):
        if not run("git", "ls-remote", "--heads", "--", url, "refs/heads/" + version):
            return "master", None
    return version, None


def repository_sources(cfg):
    bench = specs(BENCH, cfg.get("aisbench", {}))
    return {
        **specs(RUNTIME, cfg.get("repos", {})),
        "aisbench_benchmark": bench["benchmark"],
        "aisbench_auto_tools_prefix": bench["tools"],
    }


def repos(cfg, c, route, action, directory):
    root = c["work_root"]
    cid = c["id"]
    result = {}
    for name, spec in repository_sources(cfg).items():
        print(f"[E0] repos: {name}", file=sys.stderr, flush=True)
        parent = root + ("/repos" if name in RUNTIME else "/aisbench")
        path = parent + "/" + name
        url, ref = spec["url"], spec["ref"]
        pinned = None
        if name == "ops-transformer" and ref == "cann":
            ref, pinned = operator_revision(directory, c, path, url, action)
        exists = run(
            *route,
            shlex.join(
                [
                    "docker",
                    "exec",
                    cid,
                    "bash",
                    "-c",
                    "if [[ -e $1 || -L $1 ]]; then printf yes; else printf no; fi",
                    "--",
                    path,
                ]
            ),
        )
        if exists not in ("yes", "no"):
            raise ValueError("Cannot determine repository state")
        if pinned and exists == "no":
            raise ValueError(f"Missing pinned {name} at {path}; restore {pinned} or use a new root")
        args = (path, url, ref)
        if action == "apply" and exists == "no" and not url.startswith("file:///"):
            with tempfile.TemporaryDirectory(prefix="e0-source-") as temp:
                local = Path(temp) / "repo"
                head = run("bash", TASKS / "prepare_repos.sh", "fetch", local, url, ref)
                stage = upload(route, cid, parent, [local / ".git"])
                commit = remote(route, "prepare_repos.sh", "import", *args, stage, head, cid=cid)
                if commit != head:
                    raise ValueError(f"Changed target commit: {name}")
        else:
            commit = remote(
                route, "prepare_repos.sh", "clone" if action == "apply" else "check", *args, cid=cid
            )
        if pinned and commit != pinned:
            raise ValueError(f"{name} {ref} moved from {pinned} to {commit}; use a new root")
        result[name] = dict(path=path, url=url, ref=ref, commit=commit, cloned=exists == "no")
    return result


def kb(options, action, directory):
    root = Path(options.get("root", directory / "knowledge")).expanduser().resolve()
    sources = specs(KNOWLEDGE, options.get("repos", {}))
    args = [v[k] for v in sources.values() for k in ("url", "ref")]
    rows = run(
        "bash", TASKS / "prepare_kb.sh", root, "clone" if action == "apply" else "check", *args
    )
    result = {}
    for row in rows.splitlines():
        name, commit, created = row.split()
        result[name] = dict(
            **sources[name], path=str(root / name), commit=commit, cloned=created == "1"
        )
    if result.keys() != sources.keys():
        raise ValueError("Missing KB checkout")
    return result


def install_wheels(route, c, root):
    modules = {
        "mmengine-lite": "mmengine",
        "addict": "addict",
        "termcolor": "termcolor",
        "yapf": "yapf",
        "platformdirs": "platformdirs",
        "rich": "rich",
        "pyyaml": "yaml",
        "markdown-it-py": "markdown_it",
        "mdurl": "mdurl",
        "pygments": "pygments",
        "evaluate": "evaluate",
        "janus": "janus",
    }
    cid = c["id"]
    py = ".".join(c["python"].split(".")[:2])
    arch = c["architecture"]
    probe = (
        "from importlib.util import find_spec;print(*[n for n,m in "
        + repr(modules)
        + ".items() if not find_spec(m)])"
    )
    missing = run(
        *route, shlex.join(["docker", "exec", cid, "python3", "-I", "-B", "-c", probe])
    ).split()
    if not missing or not set(missing) <= modules.keys():
        raise ValueError("Benchmark imports failed; see E0.5")
    with tempfile.TemporaryDirectory(prefix="e0-wheel-") as temp:
        run(
            sys.executable,
            "-I",
            "-m",
            "pip",
            "download",
            "--disable-pip-version-check",
            "--only-binary=:all:",
            "--no-deps",
            "--platform",
            "manylinux2014_" + arch,
            "--implementation",
            "cp",
            "--python-version",
            py,
            "--abi",
            "cp" + py.replace(".", ""),
            "--dest",
            temp,
            *missing,
        )
        wheels = sorted(Path(temp).glob("*.whl"))
        if len(wheels) != len(missing):
            raise ValueError("Incomplete wheelhouse")
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in wheels}
        manifest = Path(temp) / "SHA256SUMS"
        manifest.write_text("".join(f"{sha}  {n}\n" for n, sha in hashes.items()))
        stage = upload(route, cid, root, [*wheels, manifest])
    remote(route, "prepare_aisbench.sh", root, "wheels", stage, cid=cid)
    return hashes


def benchmark(cfg, c, route, action):
    a = cfg.get("aisbench", {})
    root = c["work_root"] + "/aisbench"
    weights = c["weights_path"]
    model = cfg.get("model", {}).get("served_model_name") or PurePosixPath(weights).name
    ip = a.get("host_ip", "127.0.0.1")
    port = int(a.get("host_port", 30000))
    install = a.get("install", True)
    if (
        not re.fullmatch(r"/[\w./-]+", root)
        or not 1 <= port <= 65535
        or any(re.search(r'["\\\r\n]', v) for v in (model, weights, ip))
    ):
        raise ValueError("Unsafe AISBench configuration")
    settings = dict(
        DATASET_PATH=root + "/datasets",
        WORK_PATH=root + "/aisbench_benchmark",
        MODEL_NAME=model,
        MODEL_PATH=weights,
        HOST_IP=ip,
        HOST_PORT=str(port),
        URL="",
        API_KEY="",
        DEFAULT_PERFORMANCE_TEST="default_perf",
        OUTPUT_DIR=root + "/outputs",
        POD_INFO=a.get("pod_info", []),
    )
    config = "import os\n" + "".join(f"{k} = {v!r}\n" for k, v in settings.items())
    config += (
        'if "BRINGUP_PORT" in os.environ:\n    HOST_PORT = str(int(os.environ["BRINGUP_PORT"]))\n'
    )

    def verify():
        return remote(
            route, "prepare_aisbench.sh", root, action, config, str(int(install)), cid=c["id"]
        )

    wheels = {}
    try:
        out = verify()
    except RuntimeError as exc:
        if not (action == "apply" and install and "No module named" in str(exc)):
            raise
        wheels = install_wheels(route, c, root)
        out = verify()
    cli_sha, config_sha = (
        line.split()[0] for line in out.splitlines() if re.match(r"^[a-f0-9]{64}\s", line)
    )
    if config_sha != hashlib.sha256(config.encode()).hexdigest():
        raise ValueError("AISBench config hash mismatch")
    return dict(
        cli=root + "/bin/ais_bench",
        cli_ok=True,
        cli_sha256=cli_sha,
        config_sha256=config_sha,
        installed_wheels=wheels,
        tools_path=root + "/tools",
        benchmark_path=settings["WORK_PATH"],
        dataset_dir=settings["DATASET_PATH"],
        output_dir=settings["OUTPUT_DIR"],
        host=ip,
        port=port,
        served_model_name=model,
    )


def accuracy_contract(directory, container=None, *, cli=None, version=None):
    if container is not None:
        directory = PurePosixPath(container["work_root"])
    root = directory / "accuracy"
    return dict(
        runtime="container" if container is not None else "coordinator",
        container_id=container["id"] if container is not None else None,
        version=version if container is not None else EVALSCOPE_VERSION,
        cli=cli if container is not None else str(root / "venv/bin/evalscope"),
        dataset="gpqa_diamond",
        dataset_dir=str(root / "gpqa_diamond"),
        revision=GPQA_REVISION,
        sha256=GPQA_SHA256,
        samples=GPQA_COUNT,
    )


def gpqa_source(directory, action):
    data = directory / "accuracy/gpqa_diamond"
    source = data / "train.jsonl"
    if source.resolve() != source:
        raise ValueError("Refusing symlink in GPQA-Diamond path")
    if not source.exists() and action == "apply":
        data.mkdir(mode=0o700, parents=True, exist_ok=True)
        url = "https://www.modelscope.cn/datasets/AI-ModelScope/gpqa_diamond/resolve/"
        with tempfile.NamedTemporaryFile(dir=data) as tmp:
            run(
                "curl", "-qfsSL", "--proto", "=https", "--retry", "2", "--max-filesize",
                "4000000", "-o", tmp.name, f"{url}{GPQA_REVISION}/train.jsonl",
            )
            if hashlib.sha256(tmp.read()).hexdigest() != GPQA_SHA256:
                raise ValueError("GPQA-Diamond download digest mismatch")
            os.link(tmp.name, source)
    if not source.is_file() or source.stat().st_size > 4_000_000 or set(data.iterdir()) != {source}:
        raise ValueError("Expected only gpqa_diamond/train.jsonl in the dataset directory")
    if hashlib.sha256(source.read_bytes()).hexdigest() != GPQA_SHA256:
        raise ValueError("GPQA-Diamond dataset digest mismatch")
    return source


# Run the same offline loader under the image Python and the isolated fallback.
GPQA_PROBE = """
import hashlib, json, os, shutil, subprocess, sys, tempfile
from importlib.metadata import version
from pathlib import Path

cfg = json.loads(sys.argv[1])
data = Path(cfg['dataset_dir'])
source = data / 'train.jsonl'
if source.resolve() != source:
    sys.exit('Unsafe GPQA dataset path')
cli = cfg['cli'] or shutil.which('evalscope')
if not cli or not os.access(cli, os.X_OK):
    print('missing')
    sys.exit(0)
if not source.exists():
    raw = sys.stdin.buffer.read(4000001)
    if not raw:
        print('needs_data')
        sys.exit(0)
    if hashlib.sha256(raw).hexdigest() != cfg['sha256']:
        sys.exit('GPQA transfer digest mismatch')
    data.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=data) as tmp:
        tmp.write(raw)
        tmp.flush()
        os.link(tmp.name, source)
if not source.is_file() or source.stat().st_size > 4000000 or set(data.iterdir()) != {source}:
    sys.exit('Invalid GPQA directory')
if hashlib.sha256(source.read_bytes()).hexdigest() != cfg['sha256']:
    sys.exit('GPQA-Diamond dataset digest mismatch')
with tempfile.TemporaryDirectory() as home:
    os.environ.update(HOME=home, HF_HOME=home, HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      HF_HUB_DISABLE_TELEMETRY='1', MODELSCOPE_CACHE=home, TORCH_DEVICE_BACKEND_AUTOLOAD='0')
    try:
        help_text = subprocess.run([sys.executable, '-I', '-B', cli, 'eval', '--help'],
                                   capture_output=True, text=True, check=True, timeout=90).stdout
        if not all(opt in help_text for opt in ('--judge ', '--no-timestamp', '--dataset-args',
                                                 '--generation-config', '--eval-batch-size', 'openai_api')):
            raise ValueError('Incompatible EvalScope CLI')
        from evalscope.api.registry import get_benchmark
        from evalscope.config import TaskConfig
        from evalscope.report.report import Report
        name = cfg['dataset']
        config = TaskConfig(model='preflight', eval_type='openai_api', api_url='http://127.0.0.1:1/v1',
                            datasets=[name], judge={'strategy': 'rule'},
                            dataset_args={name: {'local_path': str(data), 'few_shot_num': 0}})
        adapter = get_benchmark(name, config)
        if (adapter.dataset_id != str(data) or adapter.eval_split != 'train'
                or adapter.metric_list != ['accuracy'] or config.judge.strategy != 'rule'
                or 'execution_summary' not in Report.model_fields or not Report.primary_metric
                or not callable(Report.from_json)):
            raise ValueError('Incompatible EvalScope API')
        count = sum(len(part) for part in adapter.load_dataset().values())
        installed = version('evalscope')
    except (ImportError, AttributeError, TypeError, ValueError, RuntimeError, subprocess.CalledProcessError) as err:
        if cfg['runtime'] != 'container':
            raise
        print('incompatible:' + type(err).__name__)
        sys.exit(0)
if count != cfg['samples']:
    sys.exit('GPQA-Diamond sample count mismatch')
print(json.dumps(dict(cfg, cli=cli, version=installed)))
"""


def image_accuracy(container, route, action, directory):
    contract = accuracy_contract(directory, container)
    prefix = ["docker", "exec", "-i", container["id"], "python3", "-I", "-B", "-c"]
    command = shlex.join([*prefix, GPQA_PROBE, json.dumps(contract)])
    answer = run(*route, command, stdin="").rpartition("\n")[2]
    if answer == "needs_data" and action == "apply":
        source = gpqa_source(directory, action)
        answer = run(*route, command, stdin=source.read_text(encoding="utf8")).rpartition("\n")[2]
    if answer in ("missing", "needs_data") or answer.startswith("incompatible:"):
        print(f"[E0] image EvalScope: {answer}; checking coordinator", file=sys.stderr)
        return None
    result = json.loads(answer)
    if not verify_accuracy_contract(result, directory, container) or result["runtime"] != "container":
        raise ValueError("Invalid image EvalScope evidence")
    return result


def accuracy(action, directory, container=None, route=None):
    if container is not None:
        result = image_accuracy(container, route, action, directory)
        if result is not None:
            return result
    contract = accuracy_contract(directory)
    cli = Path(contract["cli"])
    venv = cli.parents[1]
    python = cli.with_name("python")
    if cli.resolve() != cli:
        raise ValueError("Refusing symlink in accuracy setup")
    if action == "apply" and not venv.exists():
        run(sys.executable, "-I", "-m", "venv", venv)
    if not (venv / "pyvenv.cfg").is_file():
        raise ValueError("Missing private EvalScope installation")
    if action == "apply" and not cli.exists():
        run(
            python, "-I", "-m", "pip", "install", "--disable-pip-version-check",
            f"evalscope=={EVALSCOPE_VERSION}", timeout=1800,
        )
    if not os.access(cli, os.X_OK):
        raise ValueError("Missing private EvalScope installation")
    gpqa_source(directory, action)
    loaded = run(python, "-I", "-B", "-c", GPQA_PROBE, json.dumps(contract), stdin="")
    if json.loads(loaded.rpartition("\n")[2]) != contract:
        raise ValueError("EvalScope version or GPQA-Diamond sample count mismatch")
    return contract


def verify_accuracy_contract(evidence, directory, container):
    if not isinstance(evidence, dict):
        return False
    if evidence.get("runtime") == "container":
        cli, version = evidence.get("cli"), evidence.get("version")
        if not isinstance(cli, str) or not cli.startswith("/") or not cli.endswith("/evalscope"):
            return False
        if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+(?:\.\d+)?[\w.+-]*", version):
            return False
        return evidence == accuracy_contract(directory, container, cli=cli, version=version)
    return evidence == accuracy_contract(directory)


def prepare(cfg, action, result, directory, scratch):
    t = cfg["target"]
    m = cfg["mindie"]
    e = result["evidence"]
    route = ssh_route(t, scratch)
    for step in result["steps"]:
        result["step"] = step
        print(f"[E0] {step}", file=sys.stderr, flush=True)
        if step == "local":
            e[step] = local(m, action, scratch)
        elif step == "host":
            e[step] = host(t, route)
        elif step == "container":
            mode = "check" if result["phase"] == "accuracy" else action
            e[step] = container(cfg, e["host"], route, mode, directory / "E0_CONTAINER.json")
            if not e[step]["runtime_verified"]:
                result["blockers"].append(
                    dict(
                        step=step,
                        error=f"Runtime reports {e[step]['torch_npu_count']} devices; mapped {e[step]['npu_device_nodes']}. Do not allocate; see E0.3",
                    )
                )
        elif step == "repos":
            e[step] = repos(cfg, e["container"], route, action, directory)
        elif step == "benchmark":
            e[step] = benchmark(cfg, e["container"], route, action)
        elif step == "kb":
            e[step] = kb(cfg.get("kb", {}), action, directory)
        elif step == "accuracy":
            e[step] = accuracy(action, directory, e["container"], route)


def handoff(config_path, digest):
    """Check the worker's saved evidence locally, without replaying any E0 side effects."""
    path = config_path.resolve().with_name("E0_RESULT.json")
    if path.is_symlink():
        raise ValueError("Unsafe receipt path")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Receipt digest mismatch")
    receipt = json.loads(raw)
    config = config_path.read_bytes()
    if (
        receipt["schema"] != SCHEMA
        or receipt["config_sha256"] != hashlib.sha256(config).hexdigest()
        or receipt["phase"] != "all"
        or receipt["action"] not in ("apply", "check")
        or receipt["status"] != "ok"
        or receipt["blockers"]
        or receipt["steps"] != list(PHASES)
    ):
        raise ValueError("Expected a successful full E0 receipt for this configuration")
    cfg = json.loads(config)
    target, container = cfg["target"], cfg["container"]
    evidence = receipt["evidence"]
    host, actual = evidence["host"], evidence["container"]
    ids = host["device_ids"]
    pins = evidence["repos"]
    if (
        not isinstance(pins, dict)
        or pins.keys() != repository_sources(cfg).keys()
        or not all(pin["commit"] for pin in pins.values())
    ):
        raise ValueError("Repository pins do not match the bootstrap receipt contract")
    if (
        evidence["local"]["doctor_ok"] is not True
        or evidence["benchmark"]["cli_ok"] is not True
        or not verify_accuracy_contract(evidence.get("accuracy"), path.parent, actual)
        or not all(evidence["kb"][name]["commit"] for name in KNOWLEDGE)
        or host["alias"] != target["alias"]
        or host["machine_type"] != target["machine_type"]
        or host["npu_mode"] != target.get("npu_mode", "static-only")
        or not ids
        or host["physical_cards"] <= 0
        or actual["device_ids"] != ids
        or actual["torch_npu_count"] != len(ids)
        or actual["runtime_verified"] is not True
        or actual["weights_ro"] is not True
        or actual["weights_path"] != container["weights_path"]
        or actual["work_root"] != container["work_root"]
        or not re.fullmatch(r"[0-9a-f]{64}", actual["id"])
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", actual["image_id"])
    ):
        raise ValueError("Incomplete or mismatched E0 evidence")
    if container.get("name"):
        if actual["name"] != container["name"] or actual["provider"] != "existing":
            raise ValueError("Named container mismatch")
    else:
        binding = path.with_name("E0_CONTAINER.json")
        if binding.is_symlink():
            raise ValueError("Unsafe binding path")
        saved = json.loads(binding.read_bytes())
        if (
            saved["binding"] != container_binding(target, container)
            or any(saved[k] != actual[k] for k in ("id", "name", "image_id"))
            or actual["provider"] != "docker"
            or container["privileged"] is not True
        ):
            raise ValueError("Container binding mismatch")
    return dict(
        phase="all",
        status="ok",
        receipt_sha256=digest,
        action=receipt["action"],
        target=host["alias"],
        platform=host["machine_type"],
        npu_mode=host["npu_mode"],
        container=actual["name"],
        id=actual["id"],
        image=container.get("image"),
        image_id=actual["image_id"],
        work_root=actual["work_root"],
        weights_path=actual["weights_path"],
        logical_devices=len(ids),
        physical_cards=host["physical_cards"],
        busy=host["busy"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("e0.json"))
    parser.add_argument("--phase", choices=("all", *PHASES), default="all")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--apply", action="store_true", help="Prepare missing resources in approved locations"
    )
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Only validate and plan, no remote commands or writes",
    )
    mode.add_argument(
        "--handoff", metavar="SHA256", help="Read-only check of a completed E0 receipt"
    )
    parser.add_argument("--json", action="store_true", help="Print a compact JSON receipt")
    args = parser.parse_args()
    if args.handoff is not None:
        if args.phase != "all":
            parser.error("Handoff requires the full E0 result")
        try:
            summary = handoff(args.config, args.handoff)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            print(json.dumps(dict(status="blocked", step="handoff", error=str(exc)[:200])))
            return 1
        print(json.dumps(summary))
        return 0
    phases = list(PHASES) if args.phase == "all" else [args.phase]
    if args.phase == "accuracy":
        phases = ["host", "container", "accuracy"]
    elif args.phase in ("container", "repos", "benchmark"):
        phases = list(PHASES[1 : PHASES.index(args.phase) + 1])
    result = dict(
        schema=SCHEMA,
        phase=args.phase,
        steps=phases,
        step="config",
        evidence={},
        blockers=[],
        status="planned",
    )
    filename = "E0_RESULT.json" if args.phase == "all" else f"E0_RESULT.{args.phase}.json"
    output = args.config.resolve().with_name(filename)
    rc = 0
    try:
        config = args.config.read_bytes()
        cfg = json.loads(config)
        result["config_sha256"] = hashlib.sha256(config).hexdigest()
        result["action"] = "apply" if args.apply else "check" if not args.dry_run else "plan"
        validate(cfg)
        if output == args.config.resolve() or output.is_symlink():
            raise ValueError("Unsafe result path")
        if not args.dry_run:
            with tempfile.TemporaryDirectory(prefix="e0-") as temp:
                prepare(cfg, result["action"], result, output.parent, Path(temp))
            result["status"] = "blocked" if result["blockers"] else "ok"
            rc = int(bool(result["blockers"]))
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        msg = "Command timed out" if isinstance(exc, subprocess.TimeoutExpired) else str(exc)
        msg = re.sub(r"(://)[^\s/]+@", r"\1[redacted]@", msg)
        result["blockers"].append(dict(step=result["step"], error=msg[-600:]))
        result["status"] = "blocked"
        rc = 2 if result["step"] == "config" else 1
    if not args.dry_run and rc != 2:
        save(output, result)
        result["result_json"] = str(output)
    result.pop("evidence")
    result.pop("step")
    print(json.dumps(result, ensure_ascii=False, indent=None if args.json else 2))
    return rc


if __name__ == "__main__":
    sys.exit(main())
