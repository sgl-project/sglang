"""Drain-and-replace an EP pool between eager A dispatches (one A).

Each generation has its own rendezvous port. F publishes readiness only after
weight loading. The A process retains its model and KV while switching groups.
The control directory is private and shared by all participants.
"""

import argparse
import fcntl
import json
import os
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .cam import CAM
from .config import AFDConfig, Shape


def directory(cfg):
    if not cfg.elastic_dir:
        raise ValueError("Missing elastic_dir")
    path = Path(cfg.elastic_dir)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
        raise PermissionError("Use a private (0700) AFD control directory")
    return path


def publish(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def ready(cfg, shard):
    port = cfg.address.rsplit(":", 1)[1]
    return directory(cfg) / f"pool-{port}-{shard}.ready"


def register(cfg, shape, shard):
    publish(ready(cfg, shard), cfg.signature(shape))


def request_resize(cfg):
    path = directory(cfg)
    with (path / "control.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _submit(cfg, path)


def _submit(cfg, path):
    current = AFDConfig.parse((path / "current.json").read_text())
    if (
        replace(current, address=cfg.address, ffn=cfg.ffn) != cfg
        or cfg.address.rsplit(":", 1)[1] == current.address.rsplit(":", 1)[1]
    ):
        raise ValueError("Use a new port and change only the F width and address")
    if (path / "requested.json").exists():
        raise RuntimeError("A resize is pending")
    shape = Shape(**json.loads((path / "shape.json").read_text()))
    if shape.experts % cfg.ffn or any(
        json.loads(ready(cfg, i).read_text()) != cfg.signature(shape)
        for i in range(cfg.ffn)
    ):
        raise ValueError("Worker contract or EP mismatch")
    publish(path / "requested.json", asdict(cfg))


class ElasticCAM:
    def __init__(self, cfg, shape, rank):
        self.root = directory(cfg)
        self.link = CAM(cfg, shape, rank)
        self.commit()

    def commit(self):
        cfg = self.link.cfg
        for i in range(cfg.ffn):
            ready(cfg, i).unlink(missing_ok=True)
        publish(self.root / "shape.json", asdict(self.link.shape))
        publish(self.root / "current.json", asdict(cfg))

    def signal(self, command):
        for shard in range(self.link.cfg.ffn):
            self.link.store.queue_push(f"control/{shard}", command)

    def resize(self, cfg):
        old = self.link
        if replace(old.cfg, address=cfg.address, ffn=cfg.ffn) != cfg:
            raise ValueError("Incompatible replacement pool")
        if cfg.address == old.cfg.address or old.shape.experts % cfg.ffn:
            raise ValueError("Use a fresh rendezvous and an even EP partition")
        for i in range(cfg.ffn):
            if json.loads(ready(cfg, i).read_text()) != cfg.signature(old.shape):
                raise ValueError("Incompatible replacement weights")
        # combine_recv is asynchronous. Finish its device work before drain.
        torch.npu.synchronize()
        new = CAM(cfg, old.shape, old.rank)
        self.signal(b"drain")
        old.close()
        self.link = new
        self.commit()
        print(f"AFD resized EP {old.cfg.ffn} -> {cfg.ffn}", flush=True)

    def dispatch(self, layer, x, ids, weights):
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Disable A graphs when using live resize")
        path = self.root / "requested.json"
        if path.exists():
            self.resize(AFDConfig.parse(path.read_text()))
            path.unlink()
        self.signal(b"work")
        return self.link.dispatch(layer, x, ids, weights)

    def combine(self, pending):
        return self.link.combine(pending)

    def close(self):
        torch.npu.synchronize()
        self.signal(b"drain")
        self.link.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", required=True, help="JSON for the prepared replacement F pool"
    )
    request_resize(AFDConfig.parse(parser.parse_args().config))
