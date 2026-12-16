"""Drain and replace a shared EP pool between eager attention dispatches.

Each generation has its own rendezvous port. F publishes readiness only after
weight loading. The A process retains its model and KV while switching groups.
The control directory is private and shared by all participants.
"""

import argparse
import fcntl
import json
import logging
import os
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.distributed as dist

from .cam import CAM
from .config import AFDConfig, Shape

logger = logging.getLogger(__name__)
_IDLE_CHECK_SECONDS = 120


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


def rendezvous_store(cfg, shape, rank, timeout):
    host, port = cfg.address.rsplit(":", 1)
    path = directory(cfg) / f"listening-{port}.json"
    if rank:
        deadline = time.monotonic() + cfg.timeout
        while not path.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("No AFD source announced the new rendezvous")
            time.sleep(0.05)
        if json.loads(path.read_text()) != cfg.signature(shape):
            raise ValueError("Incompatible AFD rendezvous")
    store = dist.TCPStore(
        host,
        int(port),
        cfg.attention + cfg.ffn,
        rank == 0,
        timeout,
        wait_for_workers=False,
    )
    if rank == 0:
        publish(path, cfg.signature(shape))
    return store


def request_resize(cfg):
    path = directory(cfg)
    with (path / "control.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _submit(cfg, path)


def _submit(cfg, path):
    if (path / "failed.json").exists():
        raise RuntimeError("AFD switch failed. Restart the group")
    current = AFDConfig.parse((path / "current.json").read_text())
    if (
        replace(current, address=cfg.address, ffn=cfg.ffn) != cfg
        or cfg.address.rsplit(":", 1)[1] == current.address.rsplit(":", 1)[1]
    ):
        raise ValueError("Use a new port and change only the F width and address")
    if (path / "requested.json").exists():
        raise RuntimeError("A resize is pending")
    shape = Shape(**json.loads((path / "shape.json").read_text()))
    cfg.experts_per_rank(shape.experts)
    if any(
        json.loads(ready(cfg, i).read_text()) != cfg.signature(shape)
        for i in range(cfg.ffn)
    ):
        raise ValueError("Worker contract or EP mismatch")
    publish(path / "requested.json", asdict(cfg))


def wait_for_pool(cfg, timeout):
    root = directory(cfg)
    deadline = time.monotonic() + timeout
    target = replace(cfg, offset=0)
    while True:
        if (root / "failed.json").exists():
            raise RuntimeError(
                "AFD switch failed. Check worker logs and restart the group"
            )
        current = AFDConfig.parse((root / "current.json").read_text())
        if current == target and not (root / "requested.json").exists():
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(
                "Pool switch has not completed. The request remains pending"
            )
        time.sleep(0.05)


class ElasticCAM:
    def __init__(self, cfg, shape, rank):
        self.root = directory(cfg)
        self.link = CAM(cfg, shape, rank)
        self._submitted = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._failure = None
        if rank == 0:
            if any(
                (self.root / name).exists()
                for name in ("requested.json", "failed.json")
            ):
                raise RuntimeError("Use a fresh control directory for each elastic job")
            self.commit()
        self.link.source_fence("initial_pool")
        # An idle source must join too, even when the controller scales an
        # idle single-source service before admitting the next request.
        self._watcher = threading.Thread(
            target=self._watch,
            args=(torch.npu.current_device(),),
            name="afd-pool-watch",
            daemon=True,
        )
        self._watcher.start()

    def _watch(self, device):
        torch.npu.set_device(device)
        path = self.root / "requested.json"
        deadline = time.monotonic() + _IDLE_CHECK_SECONDS
        previous = 0
        while not self._stop.wait(0.05):
            try:
                if path.exists():
                    cfg = AFDConfig.parse(path.read_text())
                    with torch.npu.stream(torch.npu.Stream()):
                        self.resize(replace(cfg, offset=self.link.cfg.offset))
                    previous = 0
                    deadline = time.monotonic() + _IDLE_CHECK_SECONDS
                elif self.link.rank == 0 and time.monotonic() >= deadline:
                    previous = self._keepalive(previous)
                    deadline = time.monotonic() + _IDLE_CHECK_SECONDS
            except Exception as exc:
                self._failure = exc
                publish(
                    self.root / "failed.json",
                    {"rank": self.link.rank, "error": str(exc)},
                )
                logger.exception("AFD pool watcher failed on source %d", self.link.rank)
                return

    def _keepalive(self, previous):
        # An idle F already has DispatchRecv spinning on the device. Bound
        # that wait without adding a clock read to each model layer. One
        # source reaches every shard, including shards with zero tokens.
        with self._lock:
            if previous == self._submitted and not self._stop.is_set():
                torch.npu.synchronize()
                stream = torch.npu.Stream()
                with torch.npu.stream(stream):
                    self.link.send_probe(0)
                stream.synchronize()
                # The probe consumes a graph replay slot just like a request.
                self._submitted += 1
                logger.info("AFD idle probe completed on EP %d", self.link.cfg.ffn)
            return self._submitted

    def commit(self):
        cfg = self.link.cfg
        port = cfg.address.rsplit(":", 1)[1]
        (self.root / f"listening-{port}.json").unlink(missing_ok=True)
        for i in range(cfg.ffn):
            ready(cfg, i).unlink(missing_ok=True)
        publish(self.root / "shape.json", asdict(self.link.shape))
        publish(self.root / "current.json", asdict(cfg))

    def _retire(self):
        # All sources have finished their last combine. The layer after
        # the final real layer (including draft layers) marks the last
        # receive on every F, including those with zero routed tokens.
        link = self.link
        k = link.cfg.submit_batch_size
        if k > 1:
            link.store.add("submitted", self._submitted)
        link.source_fence("paused")
        if link.rank == 0:
            if k > 1:
                # F serves the first receive eagerly, then observes only
                # the last header of each k replays. With N real receives,
                # pad so that N + padding + drain is 1 modulo k.
                total = int(link.store.get("submitted"))
                for _ in range(-total % k):
                    link.send_probe(0)
            link.send_probe(link.shape.layers + link.cfg.draft_layers)
        link.close()
        self._submitted = 0

    def resize(self, cfg):
        start = time.monotonic()
        old = self.link
        if replace(old.cfg, address=cfg.address, ffn=cfg.ffn) != cfg:
            raise ValueError("Incompatible replacement pool")
        cfg.experts_per_rank(old.shape.experts)
        if cfg.address == old.cfg.address:
            raise ValueError("Use a fresh rendezvous")
        for i in range(cfg.ffn):
            if json.loads(ready(cfg, i).read_text()) != cfg.signature(old.shape):
                raise ValueError("Incompatible replacement weights")
        # Let the old pool keep serving while the watcher establishes
        # the new communicator and warms its independent CAM windows.
        new = CAM(cfg, old.shape, old.rank)
        joined = time.monotonic()
        with self._lock:
            paused = time.monotonic()
            # combine_recv is asynchronous. No source can drain until
            # all sources have stopped issuing work on the old group.
            torch.npu.synchronize()
            synced = time.monotonic()
            self._retire()
            self.link = new
            new.source_fence("retired_old")
            if new.rank == 0:
                self.commit()
                (self.root / "requested.json").unlink()
            new.source_fence("published")
        end = time.monotonic()
        logger.info(
            "AFD resized EP %d -> %d in %.3f s (join %.3f, pause %.3f, sync %.3f)",
            old.cfg.ffn,
            cfg.ffn,
            end - start,
            joined - start,
            end - paused,
            synced - paused,
        )

    def dispatch(self, layer, x, ids, weights):
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Disable A graphs when using live resize")
        # One live transaction per source. Keep the same group through the
        # matching combine, including the intervening local shared expert.
        self._lock.acquire()
        try:
            if self._failure is not None:
                raise RuntimeError(
                    "AFD switch failed, restart this group"
                ) from self._failure
            return self.link.dispatch(layer, x, ids, weights)
        except BaseException:
            self._lock.release()
            raise

    def combine(self, pending):
        try:
            out = self.link.combine(pending)
            self._submitted += 1
            return out
        finally:
            self._lock.release()

    def close(self):
        self._stop.set()
        self._watcher.join()
        with self._lock:
            torch.npu.synchronize()
            self._retire()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", required=True, help="JSON for the prepared replacement F pool"
    )
    parser.add_argument(
        "--wait",
        type=float,
        default=0,
        help="Wait up to this many seconds for the new pool",
    )
    args = parser.parse_args()
    cfg = AFDConfig.parse(args.config)
    request_resize(cfg)
    if args.wait > 0:
        wait_for_pool(cfg, args.wait)
