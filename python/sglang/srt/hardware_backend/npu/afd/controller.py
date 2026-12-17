"""Optional single-host FFN provisioning on an explicit set of spare devices.

Run alongside an elastic service, on the same host as attention rank 0.
The HTTP socket lives inside the deployment's private control directory.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException

from .config import AFDConfig, Shape
from .elastic import directory, ready, request_resize, wait_for_pool


def devices(spec):
    ids = tuple(int(x) for x in spec.split(","))
    if min(ids) < 0 or len(ids) != len(set(ids)):
        raise ValueError("Use a comma-separated list of distinct nonnegative devices")
    return ids


class Controller:
    def __init__(self, root, model, pools):
        self.root = Path(root)
        self.model = Path(model)
        self.pools = pools
        self.jobs = {}
        self.active_job = None
        self.lock = threading.Lock()
        self.degraded = False
        self.ports = set()
        active = self.current()
        if directory(
            active
        ).resolve() != self.root.resolve() or not active.address.startswith(
            "127.0.0.1:"
        ):
            raise ValueError("Use a local elastic deployment with loopback CAM")
        if active.model_id != os.environ.get("AFD_MODEL_ID", self.model.name):
            raise ValueError("Controller and attention model IDs differ")
        visible = set(devices(os.environ["ASCEND_RT_VISIBLE_DEVICES"]))
        allocated = set()
        for pool in self.pools:
            if not visible.issuperset(pool) or allocated.intersection(pool):
                raise ValueError(
                    "Specify disjoint pools within the reserved spare devices"
                )
            allocated.update(pool)
        self.shape = Shape(**json.loads((self.root / "shape.json").read_text()))
        self.ports.add(int(active.address.rsplit(":", 1)[1]))

    def current(self):
        return AFDConfig.parse((self.root / "current.json").read_text())

    def state(self):
        active = self.current()
        # A launcher is expected to exit only after its pool is retired.
        # Check the generation, since a later pool may reuse the same width.
        job = self.active_job
        exited = (
            job is not None and job[0] == active.address and job[1].poll() is not None
        )
        return {
            "ffn": active.ffn,
            "is_scaling": self.lock.locked() or (self.root / "requested.json").exists(),
            "degraded": exited or self.degraded or (self.root / "failed.json").exists(),
        }

    def reserve(self, size):
        for pool in self.pools:
            if len(pool) != size:
                continue
            previous = self.jobs.get(pool)
            if previous is None:
                return pool
            job, published = previous
            status = job.poll()
            # Failed standbys can retry after torchrun exits. Once published,
            # a pool must retire cleanly before its devices can be reused.
            if status is not None and (not published or status == 0):
                return pool
        raise RuntimeError("No free spare pool of the requested size")

    def load(self, pool, cfg, port):
        env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=",".join(map(str, pool)))
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node",
            str(len(pool)),
            "-m",
            "sglang.srt.hardware_backend.npu.afd.serve",
            "--model-path",
            str(self.model),
            "--config",
            json.dumps(asdict(cfg)),
            "--status-port",
            "0",
            "--status-file",
            str(self.root / f"ffn-{port}.json"),
        ]
        with (self.root / f"ffn-{port}.log").open("xb") as log:
            return subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
            )

    def scale(self, size, timeout):
        if type(size) is not int or size < 1:
            raise ValueError("new_data_parallel_size must be a positive integer")
        if type(timeout) is not int or timeout < 1:
            raise ValueError("drain_timeout must be a positive integer")
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("A resize is in progress")
        try:
            if self.state()["degraded"] or (self.root / "requested.json").exists():
                raise RuntimeError("Previous switch pending or failed")
            active = self.current()
            if size == active.ffn:
                raise ValueError("Size unchanged")
            replace(active, ffn=size).experts_per_rank(self.shape.experts)
            pool = self.reserve(size)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            if port in self.ports:
                raise RuntimeError("Rendezvous port reused, retry the request")
            self.ports.add(port)
            target = replace(active, ffn=size, address=f"127.0.0.1:{port}")
            start = time.monotonic()
            job = self.load(pool, target, port)
            self.jobs[pool] = (job, False)
            try:
                while not all(ready(target, i).exists() for i in range(size)):
                    if job.poll() is not None:
                        raise RuntimeError("Standby job exited before loading")
                    if time.monotonic() - start >= timeout:
                        raise TimeoutError("Standby load timed out")
                    time.sleep(0.1)
                loaded = time.monotonic()
                if loaded - start >= timeout or job.poll() is not None:
                    raise RuntimeError("Standby job unavailable")
                if self.state()["degraded"]:
                    raise RuntimeError("Active pool failed during standby load")
                request_resize(target)
            except BaseException:
                # The active deployment has not been asked to switch yet.
                if job.poll() is None:
                    job.terminate()
                raise
            self.jobs[pool] = (job, True)
            try:
                wait_for_pool(target, timeout - (loaded - start))
                self.active_job = (target.address, job)
                if job.poll() is not None:
                    raise RuntimeError("Published FFN job exited during switch")
            except BaseException:
                # After publication a peer might already be using the new
                # group. Never destroy either pool or enqueue another change.
                self.degraded = True
                raise
            return {
                "ffn": size,
                "load_s": loaded - start,
                "switch_s": time.monotonic() - loaded,
            }
        finally:
            self.lock.release()


def make_app(controller):
    app = FastAPI(docs_url=None, redoc_url=None)

    @app.get("/is_scaling_elastic_ep")
    def status():
        return controller.state()

    @app.post("/scale_elastic_ep")
    def scale(body: dict):
        if body.get("role") != "ffn":
            raise HTTPException(400, "This controller only scales role=ffn")
        try:
            return controller.scale(
                body.get("new_data_parallel_size"), body.get("drain_timeout", 120)
            )
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        except TimeoutError as e:
            raise HTTPException(408, str(e)) from e
        except (RuntimeError, OSError) as e:
            raise HTTPException(503, str(e)) from e

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-dir", required=True, type=Path)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--pool", action="append", type=devices, required=True)
    args = parser.parse_args()
    controller = Controller(args.control_dir, args.model_path, args.pool)
    path = args.control_dir / "scale.sock"
    if path.exists():
        raise RuntimeError("Use one controller per fresh control directory")
    uvicorn.run(make_app(controller), uds=str(path), access_log=False)
