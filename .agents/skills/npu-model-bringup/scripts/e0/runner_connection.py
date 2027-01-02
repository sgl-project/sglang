"""Adapt an existing E0 handoff to a verified SSH and Docker connection."""

import hashlib
import json
import re
import runpy
from pathlib import Path, PurePosixPath

E0 = runpy.run_path(str(Path(__file__).with_name("e0_bootstrap.py")))


def field(text, name):
    matches = re.findall(rf"^- {name}: ([^\r\n]+)", text, re.M)
    if len(matches) != 1:
        raise ValueError(f"Expected one {name} field in the run records")
    return matches[0].strip()


def select_devices(selection, allowed):
    if selection == "all":
        return sorted(set(allowed))
    devices = set()
    for item in selection.split(","):
        match = re.fullmatch(r"([0-9]+)(?:-([0-9]+))?", item.strip())
        if not match:
            raise ValueError("Select logical device IDs, ranges or all")
        first, last = int(match[1]), int(match[2] or match[1])
        if first > last or last - first >= len(allowed):
            raise ValueError("Invalid logical device range")
        devices.update(range(first, last + 1))
    if not devices.issubset(allowed):
        raise ValueError("Device selection exceeds the run authorization")
    return sorted(devices)


def record(run, name):
    path = run / name
    if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f"Missing or linked handoff record: {name}")
    return path.read_bytes()


class Connection:
    def __init__(self, run, scratch):
        self.context = record(run, "CONTEXT.md").decode("utf-8-sig")
        self.state = record(run, "STATE.md").decode("utf-8-sig")
        match = re.search(
            r"\bsha256=([0-9a-f]{64})\b", field(self.context, "e0_receipt")
        )
        if not match:
            raise ValueError("Missing original E0 receipt digest")
        self.receipt = match[1]
        raw = record(run, "E0_RESULT.json")
        cfg = record(run, "e0.json")
        if hashlib.sha256(raw).hexdigest() != self.receipt:
            raise ValueError("E0 receipt changed")
        handoff = E0["handoff"](run / "e0.json", self.receipt)
        if (
            handoff["action"] != "apply"
            or hashlib.sha256(cfg).hexdigest() != json.loads(raw)["config_sha256"]
        ):
            raise ValueError("Expected the original E0 apply configuration")
        evidence = json.loads(raw)["evidence"]
        self.cfg = json.loads(cfg)
        if not self.cfg.get("mindie", {}).get("client"):
            self.cfg.setdefault("mindie", {})["client"] = evidence["local"]["client"]
        E0["validate"](self.cfg)
        self.container = evidence["container"]
        self.cid = handoff["id"]
        root = PurePosixPath(handoff["work_root"])
        self.root = PurePosixPath(field(self.context, "remote_run"))
        if (
            not root.is_absolute()
            or not self.root.is_relative_to(root)
            or self.root == root
            or ".." in self.root.parts
            or self.root.name != field(self.state, "run_id")
        ):
            raise ValueError("Remote run directory does not match the E0 binding")
        self.route = E0["ssh_route"](self.cfg["target"], scratch)

    def check_active(self):
        if field(self.state, "status") != "in_progress":
            raise ValueError(
                "Run is not active; only inspect or reconcile existing work"
            )

    def devices(self, selection):
        self.check_active()
        if selection is None:
            return []
        if (
            self.cfg["target"]["npu_mode"] != "direct"
            or field(self.state, "npu_access_mode") != "direct"
        ):
            raise ValueError("No compute authorization for this run")
        inventory = field(self.context, "npu_devices")
        matches = re.findall(r"(?:^|\s)authorized=(.*?)(?=\s+\w+=|$)", inventory)
        if len(matches) != 1:
            raise ValueError("Expected one authorized device set in CONTEXT.md")
        allowed = select_devices(matches[0].strip(), self.container["device_ids"])
        return select_devices(selection, allowed)

    def resources(self, ids):
        if not ids:
            return [], {}
        return [f"npu-{i}.lock" for i in ids], {
            "ASCEND_RT_VISIBLE_DEVICES": ",".join(map(str, ids))
        }

    def verify(self, devices=()):
        c = self.container
        current = E0["host"](self.cfg["target"], self.route)
        if current["device_ids"] != c["device_ids"]:
            raise ValueError("Host device mapping changed")
        if devices and set(devices).intersection(current["busy"]):
            raise ValueError("Requested devices are busy")
        info = json.loads(
            E0["remote"](self.route, "create_container.sh", "inspect", self.cid)
        )
        runtime = info["HostConfig"]
        mounts = [
            {k: m[k] for k in ("Source", "Destination", "RW")} for m in info["Mounts"]
        ]
        mapped = sorted(
            int(x["PathOnHost"][12:])
            for x in runtime.get("Devices") or []
            if re.fullmatch(r"/dev/davinci\d+", x["PathOnHost"])
            and x["PathOnHost"] == x["PathInContainer"]
        )
        if (
            info["Id"] != self.cid
            or info["Image"] != c["image_id"]
            or info["Name"] != "/" + c["name"]
            or not info["State"]["Running"]
            or runtime["NetworkMode"] != c["network"]
            or runtime["IpcMode"] != c["ipc"]
            or runtime["Privileged"] != c["privileged"]
            or mapped != c["device_ids"]
            or sorted(mounts, key=lambda m: m["Destination"])
            != sorted(c["mounts"], key=lambda m: m["Destination"])
            or (
                c["provider"] == "docker"
                and (info["Config"].get("Labels") or {}).get("sglang.bringup.e0")
                != c["name"]
            )
        ):
            raise ValueError("Live target differs from the E0 container")
        E0["check_mounts"](info, self.cfg["container"])
        return info["State"]["StartedAt"]
