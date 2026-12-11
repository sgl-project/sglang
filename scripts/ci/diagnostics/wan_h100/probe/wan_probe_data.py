"""Numerical-only records and private rank-local storage."""

import hashlib
import json
import os
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

SCHEMA = "wan720.worker.v1"
CASE = "wan2_1_i2v_14b_720P_2gpu"


class ProbeError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise ProbeError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def raw(t):
    flat = t.detach().reshape(-1)
    if flat.stride(0) != 1:
        flat = flat.clone(memory_format=torch.contiguous_format)
    return memoryview(flat.view(torch.uint8).cpu().numpy())


def record(t):
    require(
        isinstance(t, torch.Tensor) and t.layout == torch.strided,
        "expected strided tensor",
    )
    return dict(
        sha256=digest(raw(t)),
        shape=list(t.shape),
        dtype=str(t.dtype),
        strides=list(t.stride()),
    )


def arguments(x):
    if isinstance(x, torch.Tensor):
        return record(x)
    if type(x) is dict and all(type(k) is str for k in x):
        return {k: arguments(v) for k, v in x.items()}
    if type(x) is list:
        return [arguments(v) for v in x]
    if type(x) is tuple:
        return {"tuple": [arguments(v) for v in x]}
    if x is None or type(x) in (int, bool, float):
        return x
    raise ProbeError("unexpected model argument type")


def private_dir(p, create=False):
    if create:
        p.mkdir(mode=0o700, exist_ok=True)
    s = p.lstat()
    require(
        stat.S_ISDIR(s.st_mode) and s.st_uid == os.getuid() and not s.st_mode & 0o077,
        "expected a private directory owned by the worker",
    )
    return p


def private_read(p, limit):
    with os.fdopen(os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
        s = os.fstat(f.fileno())
        require(
            stat.S_ISREG(s.st_mode)
            and s.st_uid == os.getuid()
            and not s.st_mode & 0o077
            and s.st_size <= limit,
            "invalid private input",
        )
        data = f.read(limit + 1)
        require(len(data) == s.st_size, "input size changed")
        return data


class Store:
    def __init__(self, root, arm, rank):
        require(arm in ("A", "B", "D") and rank in (0, 1), "bad arm/rank")
        root = Path(root)
        require(
            root.is_absolute() and ".." not in root.parts, "WAN_ROOT must be absolute"
        )
        self.arms = private_dir(private_dir(root) / "arms", True)
        self.directory = private_dir(self.arms / arm, True)
        self.arm, self.rank = arm, rank
        self.name = f"r{rank}"
        self.path = self.directory / (self.name + ".json")
        # Claim once before writing. Never treat a stale completed trace as a new run.
        os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        self.refs = {}
        self.donors = {}

    def checkpoint(self, trace):
        with NamedTemporaryFile(dir=self.directory, delete=False) as f:
            f.write(canonical(trace))
        os.replace(f.name, self.path)

    def controls(self):
        for arm in ("A", "B"):
            directory = private_dir(self.arms / arm)
            ref = json.loads(private_read(directory / self.path.name, 4 << 20))
            expected = (SCHEMA, CASE, arm, self.rank, 2)
            require(
                tuple(ref[k] for k in ("schema", "case", "arm", "rank", "world_size"))
                == expected
                and ref["complete"] is True
                and ref["status"] == "complete"
                and ref["operations"] == {"clip": 1, "adapter": 100}
                and [c["index"] for c in ref["calls"]] == list(range(100)),
                "invalid native control",
            )
            self.refs[arm] = ref

    def returned(self, name, native, meta, index=0):
        require(
            name in ("clip", "adapter") and (index == 0 or name == "adapter"),
            "unexpected intervention",
        )
        p = self.arms / "B" / f"{self.name}.{name}.bin"
        source = native
        expected = meta
        if self.arm == "B" and index == 0:
            with os.fdopen(
                os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
            ) as f:
                f.write(raw(native))
        elif self.arm == "D":
            ref = self.refs["B"]
            receipt = ref["clip"] if name == "clip" else ref["calls"][index]["adapter"]
            expected = receipt["effective"]
            require(
                receipt["native"] == expected
                and all(expected[k] == meta[k] for k in ("shape", "dtype", "strides")),
                "B donor geometry/control mismatch",
            )
            if name not in self.donors:
                size = native.numel() * native.element_size()
                data = private_read(p, size)
                require(
                    len(data) == size and digest(data) == expected["sha256"],
                    "B donor bytes mismatch",
                )
                self.donors[name] = torch.frombuffer(
                    bytearray(data), dtype=native.dtype
                ).reshape(native.shape)
            source = self.donors[name]
        result = torch.empty_strided(
            native.shape, native.stride(), dtype=native.dtype, device=native.device
        )
        result.copy_(source)
        effective = record(result)
        require(
            result.device == native.device and effective == expected,
            "returned tensor mismatch",
        )
        return result, effective
