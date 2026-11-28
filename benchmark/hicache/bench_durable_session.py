"""Compare durable-session replay and checkpoint performance on DSV4.1."""

import argparse
import asyncio
import csv
import json
import os
import random
import secrets
import signal
import statistics
import subprocess
import sys
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from threading import Lock

import requests

MODES = ("base", "disabled", "facts", "checkpoint")
CASES = ("short_gap", "long_gap", "cross_worker", "cold", "checkpoint_miss")
ACK_LOSS_SESSION = "benchmark-ack-loss"
PORT = int(os.environ.get("DURABLE_BENCH_PORT", "31489"))
URL = f"http://127.0.0.1:{PORT}"


def record(kind, **sample):
    print("DURABLE_BENCH " + json.dumps({"kind": kind, **sample}), flush=True)


def serve(mode):
    if mode in ("facts", "checkpoint"):
        from sglang.srt.session.durable_service import DurableStoreClient

        call = DurableStoreClient.call
        ack_loss_path = os.environ.get("DURABLE_BENCH_ACK_LOSS")

        async def measure_commit(self, method, *args, **kwargs):
            if method != "commit_turn":
                if (
                    ack_loss_path
                    and method == "read_prefill_input"
                    and args[0].key.session_id == ACK_LOSS_SESSION
                ):
                    record("ack_loss_prefill")
                return await call(self, method, *args, **kwargs)
            start = time.perf_counter()
            result = await call(self, method, *args, **kwargs)
            session = args[0].key.session_id
            record(
                "commit",
                session=session,
                ms=(time.perf_counter() - start) * 1000,
            )
            if ack_loss_path and session == ACK_LOSS_SESSION:
                path = Path(ack_loss_path)
                # The reader must be able to expose an erroneous second commit.
                if not path.exists():
                    marker = path.with_suffix(".tmp")
                    marker.write_text(
                        json.dumps(
                            {"receipt": asdict(result), "output": args[2].output_ids}
                        )
                    )
                    marker.replace(path)
                    await asyncio.get_running_loop().create_future()
            return result

        DurableStoreClient.call = measure_commit
    if publication_root := os.environ.get("DURABLE_BENCH_PUBLICATION_PROBE"):
        from durable_publication_fault import install

        install(publication_root)
    if os.environ.get("DURABLE_BENCH_TRANSFERS") == "1":
        measure_file_transfers()
        if mode == "checkpoint":
            measure_checkpoint_transfers()


def measure_file_transfers():
    from sglang.srt.mem_cache.hicache_storage import HiCacheFile

    bundle_io = HiCacheFile._bundle_io_v2

    def measure(self, transfers, *, write, **kwargs):
        start = time.perf_counter()
        result = bundle_io(self, transfers, write=write, **kwargs)
        duration = (time.perf_counter() - start) * 1000
        size = sum(
            sum(hits) * self._bundle_page_bytes[str(pool)]
            for pool, hits in result.items()
            if str(pool) in self._bundle_page_bytes
        )
        record(
            "l3_write" if write else "l3_read",
            ms=duration,
            bytes=size,
            immutable=kwargs.get("refs") is not None,
        )
        return result

    HiCacheFile._bundle_io_v2 = measure


def measure_checkpoint_transfers():
    from sglang.srt.session.artifact_catalog import FileBoundaryArtifacts
    from sglang.srt.session.checkpoint_publisher import Dsv41CheckpointPublisher
    from sglang.srt.session.checkpoint_restore import Dsv41CheckpointRestorer
    from sglang.srt.session.dsv41_checkpoint_codec import Dsv41CheckpointCodec

    freeze = Dsv41CheckpointCodec.freeze
    publish = Dsv41CheckpointPublisher._publish
    read = FileBoundaryArtifacts.read
    write = FileBoundaryArtifacts.write
    submit = Dsv41CheckpointRestorer._submit_copy
    status = Dsv41CheckpointRestorer._copy_status
    release_task = Dsv41CheckpointRestorer._release_task
    pending = {}
    staging_lock = Lock()
    staging_bytes = staging_peak = 0

    def release_staging(size):
        nonlocal staging_bytes
        with staging_lock:
            staging_bytes -= size

    def measure_freeze(self, *args, **kwargs):
        nonlocal staging_bytes, staging_peak
        snapshot = freeze(self, *args, **kwargs)
        if snapshot is not None:
            size = 1 + sum(size for _, size in snapshot.layout.component_sizes)
            with staging_lock:
                staging_bytes += size
                if staging_bytes > staging_peak:
                    staging_peak = staging_bytes
                    record(
                        "d2h_staging_peak",
                        rank=snapshot.layout.tp_rank,
                        bytes=staging_peak,
                    )
            weakref.finalize(snapshot, release_staging, size)
        return snapshot

    class TimedEvent:
        def __init__(self, event, session, rank, size):
            self.event = event
            self.session = session
            self.rank = rank
            self.size = size

        def synchronize(self):
            start = time.perf_counter()
            self.event.synchronize()
            record(
                "d2h",
                session=self.session,
                rank=self.rank,
                ms=(time.perf_counter() - start) * 1000,
                bytes=self.size,
            )

        def query(self):
            return self.event.query()

    def measure_publish(self, snapshot, attempt):
        size = 1 + sum(size for _, size in snapshot.layout.component_sizes)
        ready = TimedEvent(
            snapshot.ready, attempt.key.session_id, snapshot.layout.tp_rank, size
        )
        publish(self, replace(snapshot, ready=ready), attempt)

    def measure_read(self, prefix, layout, ref):
        start = time.perf_counter()
        payload = read(self, prefix, layout, ref)
        record(
            "state_read",
            bytes=len(payload) if payload is not None else 0,
            ms=(time.perf_counter() - start) * 1000,
        )
        return payload

    def measure_write(self, prefix, layout, ref, payload):
        start = time.perf_counter()
        write(self, prefix, layout, ref, payload)
        record(
            "state_write", bytes=len(payload), ms=(time.perf_counter() - start) * 1000
        )

    def measure_submit(self, ready, host_indices, full, window):
        start = time.perf_counter()
        copy = submit(self, ready, host_indices, full, window)
        pending[copy.ready] = (start, ready)
        return copy

    def measure_status(task):
        result = status(task)
        if (
            task.copy is not None
            and task.copy.ready in pending
            and task.copy.ready.query()
        ):
            start, ready = pending.pop(task.copy.ready)
            descriptor = ready.checkpoint
            size = sum(
                obj.size for page in descriptor.prefix_pages for obj in page.objects
            )
            size += sum(ref.size_bytes for ref in descriptor.component_refs)
            record(
                "h2d",
                session=ready.attempt.key.session_id,
                rank=descriptor.tp_rank,
                ms=(time.perf_counter() - start) * 1000,
                bytes=size,
            )
        return result

    def release_measured_task(self, task, *, installed=False):
        # A cancelled copy can retire after its ACK without another status poll.
        if task.copy is not None:
            pending.pop(task.copy.ready, None)
        return release_task(self, task, installed=installed)

    Dsv41CheckpointCodec.freeze = measure_freeze
    Dsv41CheckpointPublisher._publish = measure_publish
    Dsv41CheckpointRestorer._submit_copy = measure_submit
    Dsv41CheckpointRestorer._copy_status = staticmethod(measure_status)
    Dsv41CheckpointRestorer._release_task = release_measured_task
    FileBoundaryArtifacts.read = measure_read
    FileBoundaryArtifacts.write = measure_write


def post(path, body, *, timeout=120):
    response = requests.post(URL + path, json=body, timeout=timeout)
    response.raise_for_status()
    return response.json()


def inspect(session, *, include_tokens=True):
    response = requests.get(
        URL + f"/v1/durable/sessions/{session}",
        params={"include_checkpoints": "true", "include_tokens": include_tokens},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


def send_prefill(url, body, timeout):
    response = requests.post(
        url + "/generate", json={**body, "stream": False}, timeout=timeout
    )
    response.raise_for_status()
    result = response.json()
    assert result["meta_info"]["finish_reason"]["type"] == "length", result


@contextmanager
def generation_request(args, prefill_executor, endpoint, body, *, timeout=None):
    timeout = args.request_timeout if timeout is None else timeout
    prefill = None
    if args.prefill_gpus and endpoint == "/generate":
        body = {
            **body,
            "bootstrap_host": "127.0.0.1",
            "bootstrap_port": args.bootstrap_port,
            "bootstrap_room": secrets.randbits(63) or 1,
        }
        prefill = prefill_executor.submit(send_prefill, args.prefill_url, body, timeout)
    with requests.post(
        URL + endpoint,
        json=body,
        stream=body.get("stream", False),
        timeout=timeout,
    ) as response:
        response.raise_for_status()
        yield response
    if prefill is not None:
        prefill.result()


def generate(args, mode, prefill_executor, row, turn):
    durable = mode in ("facts", "checkpoint")
    ids = row["prompt"] if turn == 1 else row["suffix"]
    params = {
        "temperature": 0,
        "ignore_eos": True,
        "max_new_tokens": 1 if turn == 1 else 12,
    }
    body = {"input_ids": ids, "sampling_params": params, "stream": True}
    if durable:
        body.update(
            session_id=row["id"],
            incarnation_id=row["incarnation"],
            turn_id=f"t{turn}",
            idempotency_key=f"k{turn}",
            expected_head_version=turn - 1,
        )
    else:
        body["cache_salt"] = "default"
        if turn == 2:
            body["input_ids"] = row["prompt"] + row["seed"]["output"] + ids
    endpoint = "/v1/durable/generate" if durable else "/generate"
    wall_start = time.time()
    start = time.perf_counter()
    first = last = None
    previous = 0
    result = None
    done = False
    with generation_request(args, prefill_executor, endpoint, body) as response:
        for line in response.iter_lines(chunk_size=128):
            if not line.startswith(b"data: "):
                continue
            if line == b"data: [DONE]":
                done = True
                break
            result = json.loads(line[6:])
            if "error" in result:
                raise RuntimeError(result)
            now = time.perf_counter()
            count = len(result.get("output_ids", []))
            if count > previous:
                if first is None:
                    first = now
                last = now
                previous = count
    assert done and result is not None, "Generation stream ended without completion"
    meta = result["meta_info"]
    output = result["output_ids"]
    # In P/D, the first scheduled forward on the response worker is Decode's.
    forward = meta.get("forward_entry_time")
    assert forward is not None and forward >= wall_start, meta
    assert first is not None and len(output) == params["max_new_tokens"], result
    assert meta["finish_reason"]["type"] == "length", meta
    if durable:
        assert meta["durable_session"]["durable"], meta
    return {
        "output": output,
        "prompt_tokens": meta["prompt_tokens"],
        "cached_tokens": meta["cached_tokens"],
        "replay_tokens": meta["prompt_tokens"] - meta["cached_tokens"],
        "ready_ms": (forward - wall_start) * 1000,
        "storage_prefetch_ms": meta.get("storage_prefetch_wait", 0) * 1000,
        "storage_staging_ms": meta.get("storage_staging_wait", 0) * 1000,
        "ttft_ms": (first - start) * 1000,
        "tpot_ms": (
            (last - first) * 1000 / (len(output) - 1) if len(output) > 1 else None
        ),
        "elapsed_ms": (time.perf_counter() - start) * 1000,
        "start_s": start,
        "end_s": time.perf_counter(),
    }


def wait(proc, ready, timeout=240):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if proc.poll() is not None:
            raise RuntimeError(
                f"{proc.args[0]} pid={proc.pid} exited {proc.returncode}"
            )
        if ready():
            return
        time.sleep(0.1)
    raise TimeoutError(f"pid={proc.pid} readiness")


def healthy(url):
    try:
        return requests.get(url + "/server_info", timeout=1).ok
    except requests.RequestException:
        return False


def tree_snapshot(path):
    return {item for item in path.rglob("*") if item.is_file()}


def stop(proc):
    if proc.poll() is None:
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=15)


def crash(proc):
    if proc.poll() is not None:
        raise RuntimeError(f"Crash target {proc.pid} already exited: {proc.returncode}")
    os.killpg(proc.pid, signal.SIGKILL)
    code = proc.wait(timeout=15)
    if code != -signal.SIGKILL:
        raise RuntimeError(f"Crash target {proc.pid} exited with status {code}")


async def ledger_ready(sock, pid):
    from sglang.srt.session.durable_service import DurableStoreClient
    from sglang.srt.session.durable_types import StoreUnavailable

    try:
        health = await DurableStoreClient(str(sock), timeout=1).call("health")
    except StoreUnavailable:
        return False
    return health["pid"] == pid


def start_ack_loss_turn(args, executor, root, writer, prompt):
    key = post("/v1/durable/sessions", {"session_id": ACK_LOSS_SESSION})["key"]
    common = {"incarnation_id": key["incarnation_id"]}
    events_path = f"/v1/durable/sessions/{ACK_LOSS_SESSION}/events"
    event = {
        **common,
        "idempotency_key": "tool-result",
        "kind": "tool_complete",
        "payload": {"tool_call_id": "bench-tool", "result": "recorded"},
    }
    tool_fact = post(events_path, event)
    turn = {
        **common,
        "session_id": ACK_LOSS_SESSION,
        "turn_id": "t1",
        "idempotency_key": "k1",
        "expected_head_version": 0,
        "input_ids": prompt,
        "sampling_params": {"temperature": 0, "ignore_eos": True, "max_new_tokens": 1},
    }
    pending = executor.submit(
        post, "/v1/durable/generate", turn, timeout=args.request_timeout
    )
    marker = root / "ack-loss.json"

    def committed():
        if pending.done():
            raise AssertionError(f"Turn replied before the fault: {pending.result()}")
        return marker.is_file()

    wait(writer, committed, args.request_timeout)
    return pending, turn, tool_fact, json.loads(marker.read_text())


def verify_ack_loss(turn, tool_fact, saved):
    retried = post("/v1/durable/generate", turn)
    receipt = saved["receipt"]
    actual_receipt = retried["meta_info"]["durable_session"]
    assert actual_receipt["durable"], retried
    assert {name: actual_receipt[name] for name in receipt} == receipt
    assert retried["output_ids"] == saved["output"], retried
    stored = inspect(ACK_LOSS_SESSION)
    assert stored["token_ids"] == turn["input_ids"] + saved["output"], stored
    assert stored["head"]["head_version"] == 1
    assert stored["head"]["head_commit_id"] == receipt["commit_id"]

    path = f"/v1/durable/sessions/{ACK_LOSS_SESSION}"
    response = requests.get(URL + path + "/events", timeout=10)
    response.raise_for_status()
    tool, event = response.json()["events"]
    assert tool == tool_fact, tool
    assert (
        event["kind"] == "turn_committed" and event["commit_id"] == receipt["commit_id"]
    )
    assert event["event_seq"] == receipt["event_seq"]
    post(path + "/close", {"incarnation_id": turn["incarnation_id"]})
    return {**saved, "tool_event": tool_fact}


async def rank_state_objects(sock, state, sessions, tp_size):
    from sglang.srt.session.artifact_catalog import FileBoundaryArtifacts
    from sglang.srt.session.durable_service import DurableStoreClient
    from sglang.srt.session.durable_types import SessionKey

    client = DurableStoreClient(str(sock))
    artifact_root = FileBoundaryArtifacts(state).root
    selected = []
    peers = set()
    for session in sessions:
        key = SessionKey(**session["session"]["key"])
        commit_id = session["head"]["head_commit_id"]
        checkpoints = await client.call(
            "read_checkpoints", key, commit_id, complete_only=True
        )
        assert len(checkpoints) == tp_size, checkpoints
        by_rank = {item.tp_rank: item for item in checkpoints}
        assert set(by_rank) == set(range(tp_size)), by_rank.keys()
        obj = by_rank[0].component_refs[0]
        path = artifact_root / obj.locator
        assert path.resolve().is_relative_to(artifact_root.resolve()), path
        assert path.stat().st_size == obj.size_bytes, path
        peers.update(
            artifact_root / other.locator
            for rank, checkpoint in by_rank.items()
            for other in checkpoint.component_refs
            if rank != 0
        )
        selected.append(
            {
                "session": key.session_id,
                "rank": 0,
                "component": obj.component,
                "file": str(path.relative_to(state)),
            }
        )
    paths = {state / item["file"] for item in selected}
    assert len(paths) == len(selected) and paths.isdisjoint(peers), selected
    return selected, peers


def wait_checkpoint(row, tp_size, timeout):
    expected_ranks = set(range(tp_size))
    expected_boundary = len(row["prompt"])
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        record = inspect(row["id"], include_tokens=False)
        published_ranks = {
            part["tp_rank"]
            for part in record["published_checkpoints"]
            if part["complete_rank_set"]
            and part["tp_size"] == tp_size
            and part["checkpoint_boundary"] == expected_boundary
        }
        if published_ranks == expected_ranks:
            return
        time.sleep(0.02)
    raise RuntimeError(
        f"{row['id']} did not publish a complete {tp_size}-rank checkpoint "
        f"at boundary {expected_boundary}"
    )


def seed_publication_fault(args, root, writer, rng, generate_turn):
    from durable_publication_fault import (
        BEFORE_MANIFEST,
        SESSIONS,
        arm_manifest_fault,
        manifest_markers,
    )

    probes = []
    for session in SESSIONS:
        key = post("/v1/durable/sessions", {"session_id": session})["key"]
        row = {
            "id": session,
            "incarnation": key["incarnation_id"],
            "prompt": [rng.randrange(1, 30000) for _ in range(args.prompt)],
            "suffix": [71, 83, 97],
        }
        if session == BEFORE_MANIFEST:
            arm_manifest_fault(root, row["prompt"], key["tenant_id"])
            ready = partial(manifest_markers, root)
        else:
            ready = (root / "before-association.json").is_file
        row["seed"] = generate_turn(row, 1)
        wait(writer, ready, args.checkpoint_timeout)
        seeded = inspect(session)
        assert seeded["token_ids"] == row["prompt"] + row["seed"]["output"]
        assert seeded["head"]["head_version"] == 1
        assert not seeded["published_checkpoints"], seeded
        row["seed_commit_id"] = seeded["head"]["head_commit_id"]
        probes.append(row)
    return probes


def verify_publication_replay(probes, generate_turn):
    for row in probes:
        stored = inspect(row["id"])
        assert stored["head"]["head_commit_id"] == row["seed_commit_id"]
        assert stored["token_ids"] == row["prompt"] + row["seed"]["output"]
        assert not stored["published_checkpoints"], stored
        row["resume"] = generate_turn(row, 2)
        assert row["resume"]["cached_tokens"] == 0, row["resume"]
        resumed = inspect(row["id"])
        assert resumed["head"]["head_version"] == 2
        assert resumed["token_ids"] == (
            row["prompt"]
            + row["seed"]["output"]
            + row["suffix"]
            + row["resume"]["output"]
        )
        post(
            f"/v1/durable/sessions/{row['id']}/close",
            {"incarnation_id": row["incarnation"]},
        )


def run(args, mode):
    root = args.output / mode
    root.mkdir()
    prefix = (
        args.file_storage_root / mode if args.file_storage_root else root / "prefix"
    )
    prefix.mkdir()
    state = root / "boundary"
    sock = root / "ledger.sock"
    durable = mode in ("facts", "checkpoint")
    options = [
        "--model-path",
        str(args.model),
        "--trust-remote-code",
        "--host",
        "127.0.0.1",
        "--tp-size",
        str(args.tp_size),
        "--ep-size",
        str(args.tp_size),
        "--attention-backend",
        "dsv4",
        "--dsv4-attn-backend",
        "flashmla",
        "--moe-runner-backend",
        "flashinfer_mxfp4",
        "--page-size",
        "256",
        "--context-length",
        str(args.context_length),
        "--chunked-prefill-size",
        str(args.chunked_prefill_size),
        "--max-total-tokens",
        str(args.max_total_tokens),
        "--max-running-requests",
        "2",
        "--random-seed",
        "73",
        "--mem-fraction-static",
        str(args.mem_fraction_static),
        "--disable-custom-all-reduce",
        "--disable-overlap-schedule",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
        "--enforce-disable-flashinfer-allreduce-fusion",
        "--disable-flashinfer-autotune",
        "--enable-cache-report",
        "--enable-metrics",
        "--skip-server-warmup",
    ]
    compute_recipe = (
        f"durable-bench-{args.topology}-h20-tp{args.tp_size}"
        f"-v1-topk{args.topk_v2_mode}"
    )
    bounded_replay = args.decoder_swa_bounded_replay
    if bounded_replay is not None:
        options.append(
            "--enable-decoder-swa-bounded-replay"
            if bounded_replay
            else "--no-enable-decoder-swa-bounded-replay"
        )
        compute_recipe += f"-decoder-swa-bounded-replay{int(bounded_replay)}"
    cache_options = [
        "--enable-hierarchical-cache",
        "--hicache-ratio",
        "2",
        "--hicache-write-policy",
        "write_through",
        "--hicache-io-backend",
        "kernel",
        "--hicache-mem-layout",
        "page_first",
        "--hicache-storage-backend",
        "file",
        "--file-storage-path",
        str(prefix),
        "--hicache-storage-prefetch-policy",
        "wait_complete",
        "--hicache-storage-backend-extra-config",
        json.dumps(
            {
                "enable_metadata_cache": False,
                "dsv4_cache_namespace": {
                    "checkpoint_id": args.identity,
                    "compute_recipe": compute_recipe,
                },
            }
        ),
    ]
    if args.dummy:
        options += ["--load-format", "dummy"]
    if args.engram_config is not None:
        options += ["--engram-config", args.engram_config]
    if durable:
        options += [
            "--durable-session-store-socket",
            str(sock),
            "--durable-session-model-identity",
            args.identity,
        ]
    checkpoint_options = (
        ["--durable-session-checkpoint-dir", str(state)] if mode == "checkpoint" else []
    )
    if args.prefill_gpus:
        options += [
            "--disaggregation-transfer-backend",
            "mooncake",
            "--disaggregation-bootstrap-port",
            str(args.bootstrap_port),
        ]
    process_env = {
        **os.environ,
        "DURABLE_BENCH_TRANSFERS": str(int(args.transfer_timings)),
        "DURABLE_BENCH_MODE": mode,
        "SGLANG_TOPK_V2_MODE": str(args.topk_v2_mode),
        "DURABLE_BENCH_ACK_LOSS": (
            str(root / "ack-loss.json") if args.crash_restart else ""
        ),
    }
    if mode == "base":
        process_env["PYTHONPATH"] = os.pathsep.join((str(args.base_python), args.deps))
    parts = []

    def launch(name, command, gpus):
        environment = {**process_env, "CUDA_VISIBLE_DEVICES": gpus}
        if args.publication_crash and name in ("writer", "writer-prefill"):
            environment["DURABLE_BENCH_PUBLICATION_PROBE"] = str(root)
        with (root / f"{name}.log").open("w") as log:
            job = subprocess.Popen(
                [sys.executable, *command],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
                start_new_session=True,
            )
            parts.append(job)
        return job

    def start_workers(name, gpus):
        runner = [str(Path(__file__).resolve()), "--serve"]
        decode_options = [*runner, *options, "--port", str(PORT)]
        if args.prefill_gpus:
            prefill_options = [
                *runner,
                *options,
                *cache_options,
                *checkpoint_options,
                "--disaggregation-mode",
                "prefill",
                "--port",
                str(args.prefill_port),
            ]
            prefill = launch(f"{name}-prefill", prefill_options, args.prefill_gpus)
            decode_options += ["--disaggregation-mode", "decode"]
            if durable:
                decode_options += ["--durable-session-prefill-url", args.prefill_url]
            members = [(prefill, args.prefill_url)]
            if args.decode_l3:
                decode_options += [
                    "--disaggregation-decode-enable-radix-cache",
                    *cache_options,
                ]
        else:
            decode_options += cache_options + checkpoint_options
            members = []
        worker = launch(name, decode_options, gpus)
        members.append((worker, URL))
        for process, url in members:
            wait(process, partial(healthy, url), args.startup_timeout)
        body = {
            "input_ids": [17] * (args.prompt + 10),
            "cache_salt": "durable-bench-warmup",
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": 12,
                "ignore_eos": True,
            },
        }
        with generation_request(
            args, prefill_executor, "/generate", body, timeout=args.startup_timeout
        ) as response:
            assert len(response.json()["output_ids"]) == 12
        # With server warmup disabled, the automatic freeze can race HTTP startup.
        for _, url in members:
            response = requests.post(url + "/freeze_gc", timeout=args.startup_timeout)
            response.raise_for_status()
        print(mode, name, "ready", flush=True)
        return members

    def start_ledger(name):
        command = [
            "-m",
            "sglang.srt.session.durable_service",
            "--socket",
            str(sock),
            "--database",
            str(root / "facts.db"),
            "--gc-interval-seconds",
            "1",
            "--retention-grace-seconds",
            "1" if args.drain_after_run or args.publication_crash else "600",
            "--checkpoint-max-count",
            str(2 * args.tp_size * len(CASES) * args.samples),
            "--checkpoint-max-bytes",
            str(args.checkpoint_max_bytes),
        ]
        if mode == "checkpoint":
            command += ["--checkpoint-dir", str(state)]
        job = launch(name, command, "")
        wait(job, lambda: asyncio.run(ledger_ready(sock, job.pid)), 20)
        return job

    workers = {}
    rng = random.Random(91232)
    for case in CASES:
        workers[case] = [
            {
                "id": f"{case}-{i}",
                "prompt": [rng.randrange(1, 30000) for _ in range(args.prompt)],
                "suffix": [rng.randrange(1, 30000) for _ in range(9)],
            }
            for i in range(args.samples)
        ]
    prefill_executor = ThreadPoolExecutor(2)
    generate_turn = partial(generate, args, mode, prefill_executor)
    crash_result = None
    publication_result = None
    missing_rank_state = []
    try:
        if durable:
            ledger = start_ledger("ledger")
        writer = start_workers("writer", args.writer_gpus)
        with ThreadPoolExecutor(2) as executor:
            for case, rows in workers.items():
                before_state = tree_snapshot(state)
                before_prefix = tree_snapshot(prefix)
                for offset in range(0, len(rows), 2):
                    batch = rows[offset : offset + 2]
                    if durable:
                        for row in batch:
                            row["incarnation"] = post(
                                "/v1/durable/sessions", {"session_id": row["id"]}
                            )["key"]["incarnation_id"]
                    for row, result in zip(
                        batch, executor.map(partial(generate_turn, turn=1), batch)
                    ):
                        row["seed"] = result
                    if mode == "checkpoint" and case not in ("short_gap", "long_gap"):
                        for row in batch:
                            wait_checkpoint(row, args.tp_size, args.checkpoint_timeout)
                    if case in ("short_gap", "long_gap"):
                        gap = args.short if case == "short_gap" else args.long
                        deadline = max(row["seed"]["end_s"] for row in batch) + gap
                        time.sleep(max(0, deadline - time.perf_counter()))
                        for row, result in zip(
                            batch,
                            executor.map(partial(generate_turn, turn=2), batch),
                        ):
                            row["resume"] = result
                time.sleep(0.4)
                if case == "cold":
                    cold_files = (tree_snapshot(prefix) - before_prefix) | (
                        tree_snapshot(state) - before_state
                    )
                if case == "checkpoint_miss":
                    miss_files = sorted(
                        path
                        for path in tree_snapshot(state) - before_state
                        if path.suffix == ".bin"
                    )
                print(mode, "seeded", case, flush=True)
            if args.rank_state_miss and mode == "checkpoint":
                missing_rank_state, other_rank_state = asyncio.run(
                    rank_state_objects(
                        sock,
                        state,
                        [
                            inspect(row["id"], include_tokens=False)
                            for row in workers["checkpoint_miss"]
                        ],
                        args.tp_size,
                    )
                )
            if args.publication_crash:
                from durable_publication_fault import (
                    association_artifacts,
                    manifest_markers,
                    verify_unpublished_bundle,
                    wait_for_private_collection,
                )

                probes = seed_publication_fault(
                    args, root, writer[-1][0], rng, generate_turn
                )
                association, private_paths = association_artifacts(root, state, prefix)
                for worker, _ in reversed(writer):
                    crash(worker)
                markers = manifest_markers(root)
                verify_unpublished_bundle(markers)
                crash(ledger)
                ledger = start_ledger("ledger-restarted")
                orphan_peak = wait_for_private_collection(
                    private_paths, lambda: asyncio.run(read_usage(sock))
                )
                publication_result = {
                    "before_manifest": markers,
                    "before_association": association,
                    "private_orphan_peak_bytes": orphan_peak,
                }
                print(mode, "crashed at both publication boundaries", flush=True)
            elif args.crash_restart:
                pending, turn, tool_fact, unacknowledged = start_ack_loss_turn(
                    args,
                    executor,
                    root,
                    writer[-1][0],
                    [rng.randrange(1, 30000) for _ in range(args.prompt)],
                )
                crashed = [worker for worker, _ in reversed(writer)] + [ledger]
                for process in crashed:
                    crash(process)
                try:
                    pending.result(timeout=10)
                except requests.ConnectionError:
                    print(
                        mode, "committed turn lost its HTTP acknowledgment", flush=True
                    )
                else:
                    raise AssertionError(
                        "A crashed writer returned an HTTP acknowledgment"
                    )
                ledger = start_ledger("ledger-restarted")
            else:
                for worker, _ in reversed(writer):
                    stop(worker)
            normal = sorted(prefix.rglob("dsv41b1m_*.json"))
            assert normal, "benchmark did not persist ordinary File manifests"
            for path in set(normal) | cold_files:
                path.unlink(missing_ok=True)
            if mode == "checkpoint":
                if missing_rank_state:
                    for item in missing_rank_state:
                        (state / item["file"]).unlink()
                    assert all(path.is_file() for path in other_rank_state)
                    miss_files = []
                else:
                    assert miss_files
                    for path in miss_files:
                        with path.open("r+b") as out:
                            first = out.read(1)
                            out.seek(0)
                            out.write(bytes([first[0] ^ 1]))
            reader = start_workers("reader", args.reader_gpus)
            if args.publication_crash:
                assert all(not Path(item["staging"]).exists() for item in markers)
                verify_publication_replay(probes, generate_turn)
                publication_result["manifest_staging_reclaimed"] = len(markers)
                publication_result["probes"] = probes
                print(mode, "replayed both interrupted publications", flush=True)
            if args.crash_restart:
                crash_result = verify_ack_loss(turn, tool_fact, unacknowledged)
                crash_result["crashed_processes"] = {
                    job.pid: job.returncode for job in crashed
                }
                crash_result["ledger_restart_pid"] = ledger.pid
                print(mode, "recovered the original receipt and tool event", flush=True)
            for case in CASES[2:]:
                rows = workers[case]
                for offset in range(0, len(rows), 2):
                    batch = rows[offset : offset + 2]
                    for row, result in zip(
                        batch, executor.map(partial(generate_turn, turn=2), batch)
                    ):
                        row["resume"] = result
                print(mode, "resumed", case, flush=True)
            for _, url in reader:
                final = requests.post(
                    url + "/flush_cache", params={"timeout": 20}, timeout=30
                )
                final.raise_for_status()
                assert "Cache flushed" in final.text, final.text
            if durable:
                for rows in workers.values():
                    for row in rows:
                        assert (
                            inspect(row["id"])["token_ids"]
                            == row["prompt"]
                            + row["seed"]["output"]
                            + row["suffix"]
                            + row["resume"]["output"]
                        )
                usage = asyncio.run(read_usage(sock))
                if args.drain_after_run:
                    drained = drain(workers, sock, state)
                else:
                    drained = None
            else:
                usage = drained = None
            for worker, _ in reversed(reader):
                stop(worker)
            if args.publication_crash:
                from durable_publication_fault import reclaim_native_objects

                publication_result["native_orphans_reclaimed"] = reclaim_native_objects(
                    markers, prefix
                )
        traces = {}
        names = ["writer", "reader"]
        if args.prefill_gpus:
            names += ["writer-prefill", "reader-prefill"]
        for name in names:
            lines = (root / f"{name}.log").read_text().splitlines()
            assert any(
                "Cache flushed successfully!" in line for line in lines
            ) or name.startswith("writer"), name
            traces[name] = [
                json.loads(line.removeprefix("DURABLE_BENCH "))
                for line in lines
                if line.startswith("DURABLE_BENCH ")
            ]
        if durable:
            commits = [
                sample
                for trace in traces.values()
                for sample in trace
                if sample["kind"] == "commit"
            ]
            fault_commits = [
                item for item in commits if item["session"] == ACK_LOSS_SESSION
            ]
            assert len(commits) - len(fault_commits) == (
                2 * len(CASES) * args.samples + 4 * int(args.publication_crash)
            )
            assert len(fault_commits) == int(args.crash_restart), fault_commits
            if args.crash_restart:
                before = sum(
                    item["kind"] == "ack_loss_prefill"
                    for item in traces["writer-prefill"]
                )
                after = sum(
                    item["kind"] == "ack_loss_prefill"
                    for item in traces["reader-prefill"]
                )
                assert (before, after) == (1, 0), (before, after)
                crash_result["prefill_calls_before_crash"] = before
                crash_result["prefill_calls_after_restart"] = after
                crash_result["commits"] = len(fault_commits)
        result = {
            "workload": workers,
            "usage": usage,
            "drained": drained,
            "traces": traces,
            "removed_manifests": len(normal),
            "corrupt_state_files": len(miss_files),
            "ordinary_file_bytes": sum(p.stat().st_size for p in tree_snapshot(prefix)),
        }
        if crash_result is not None:
            result["crash_recovery"] = crash_result
        if publication_result is not None:
            result["publication_crash"] = publication_result
        if missing_rank_state:
            result["missing_rank_state"] = missing_rank_state
        (root / "result.json").write_text(json.dumps(result, indent=2))
        for case, rows in workers.items():
            for row in rows:
                cached = row["resume"]["cached_tokens"]
                if case in ("short_gap", "long_gap"):
                    assert 0 < cached <= args.prompt, (case, row["id"], row["resume"])
                else:
                    expected = (
                        args.prompt
                        if case == "cross_worker" and mode == "checkpoint"
                        else 0
                    )
                    assert cached == expected, (
                        case,
                        row["id"],
                        expected,
                        row["resume"],
                    )
        return result
    finally:
        with ExitStack() as cleanup:
            cleanup.callback(prefill_executor.shutdown, wait=True, cancel_futures=True)
            for job in parts:
                cleanup.callback(stop, job)


async def read_usage(sock):
    from sglang.srt.session.durable_service import DurableStoreClient

    return await DurableStoreClient(str(sock)).call("retention_usage")


def drain(workload, sock, state):
    for rows in workload.values():
        for row in rows:
            post(
                f"/v1/durable/sessions/{row['id']}/close",
                {"incarnation_id": row["incarnation"]},
            )
    limit = time.monotonic() + 20
    while time.monotonic() < limit:
        usage = asyncio.run(read_usage(sock))
        if not any(usage.values()) and not any(state.rglob("*.bin")):
            return usage
        time.sleep(0.2)
    raise RuntimeError(
        f"Ledger or private File artifacts still retained after closing all sessions: {usage}"
    )


def terminate_benchmark(signum, _frame):
    raise SystemExit(128 + signum)


def checkpoint_payload(model):
    index = json.loads((model / "model.safetensors.index.json").read_text())
    by_shard = {}
    for name, shard in index["weight_map"].items():
        if name.startswith("mtp.") or name.endswith(
            (".engram.embed.weight", ".engram.embed.scale")
        ):
            by_shard.setdefault(shard, []).append(name)

    draft_bytes = embedding_bytes = 0
    for shard, names in by_shard.items():
        with (model / shard).open("rb") as source:
            header_size = int.from_bytes(source.read(8), "little")
            if not 0 < header_size <= 100_000_000:
                raise ValueError(f"Invalid safetensors header size in {shard}")
            header = json.loads(source.read(header_size))
        for name in names:
            start, end = header[name]["data_offsets"]
            if name.startswith("mtp."):
                draft_bytes += end - start
            else:
                embedding_bytes += end - start
    return index["metadata"]["total_size"], draft_bytes, embedding_bytes


def capacity_report(args):
    total, draft, embedding = checkpoint_payload(args.model)
    engram = json.loads(args.engram_config) if args.engram_config else {}
    if not isinstance(engram, dict):
        raise ValueError("--engram-config must be a JSON object")
    host_payload = embedding if engram.get("placement") == "cpu" else 0
    gpu_payload = total - draft - host_payload

    listing = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    devices = list(csv.reader(listing.splitlines(), skipinitialspace=True))
    roles = {"writer": args.writer_gpus, "reader": args.reader_gpus}
    if args.prefill_gpus:
        roles["prefill"] = args.prefill_gpus
    workers = {}
    for role, gpu_ids in roles.items():
        selected = []
        for gpu_id in gpu_ids.split(","):
            matches = [
                device
                for device in devices
                if gpu_id == device[0]
                or (gpu_id.startswith("GPU-") and device[1].startswith(gpu_id))
            ]
            if len(matches) != 1:
                raise ValueError(f"GPU {gpu_id!r} does not identify one NVIDIA device")
            index, uuid, name, capacity, free = matches[0]
            selected.append(
                {
                    "index": int(index),
                    "uuid": uuid,
                    "name": name,
                    "total_bytes": int(capacity) * (1 << 20),
                    "free_bytes": int(free) * (1 << 20),
                }
            )
        free_bytes = sum(device["free_bytes"] for device in selected)
        if len({device["uuid"] for device in selected}) != len(selected):
            raise ValueError(f"{role} must select distinct NVIDIA devices")
        workers[role] = {
            "devices": selected,
            "free_bytes": free_bytes,
            "free_minus_gpu_checkpoint_payload_bytes": free_bytes - gpu_payload,
        }
    if args.prefill_gpus:
        prefill_uuids = {device["uuid"] for device in workers["prefill"]["devices"]}
        for role in ("writer", "reader"):
            role_uuids = {device["uuid"] for device in workers[role]["devices"]}
            if prefill_uuids & role_uuids:
                raise ValueError(
                    f"Prefill and {role} must select disjoint NVIDIA devices"
                )
    return {
        "model": str(args.model.resolve()),
        "checkpoint_bytes": total,
        "unused_mtp_checkpoint_bytes": draft,
        "engram_embedding_checkpoint_bytes": embedding,
        "host_checkpoint_payload_bytes_per_worker": host_payload,
        "gpu_checkpoint_payload_bytes_per_worker": gpu_payload,
        "workers": workers,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--capacity-only",
        action="store_true",
        help="Report local DSV4.1 checkpoint payload and free GPU memory without launching",
    )
    parser.add_argument("--transfer-timings", action="store_true")
    parser.add_argument("--drain-after-run", action="store_true")
    parser.add_argument("--publication-crash", action="store_true")
    parser.add_argument(
        "--crash-restart",
        action="store_true",
        help="Test a lost durable acknowledgment",
    )
    parser.add_argument(
        "--rank-state-miss",
        action="store_true",
        help="Remove one private SWA object on rank 0",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--file-storage-root",
        type=Path,
        help="Create a separate directory for native File L3 objects and manifests",
    )
    parser.add_argument("--base-python", type=Path, required=True)
    parser.add_argument("--deps", default="")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--identity", required=True)
    parser.add_argument("--dummy", action="store_true")
    parser.add_argument(
        "--engram-config", help="Shared worker Engram configuration JSON"
    )
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--prompt", type=int, default=512)
    parser.add_argument("--context-length", type=int, default=4096)
    parser.add_argument("--max-total-tokens", type=int, default=8192)
    parser.add_argument("--chunked-prefill-size", type=int, default=1024)
    parser.add_argument("--mem-fraction-static", type=float, default=0.85)
    parser.add_argument("--short", type=float, default=0.05)
    parser.add_argument("--long", type=float, default=2)
    parser.add_argument("--writer-gpus", default="0,1")
    parser.add_argument("--reader-gpus", default="2,3")
    parser.add_argument("--prefill-gpus", help="Enable native Mooncake P/D")
    parser.add_argument("--decode-l3", action="store_true")
    parser.add_argument(
        "--decoder-swa-bounded-replay",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Set decoder SWA bounded replay on every worker. Omit to use the model's default.",
    )
    parser.add_argument("--prefill-port", type=int, default=PORT + 1)
    parser.add_argument("--bootstrap-port", type=int, default=PORT + 2)
    parser.add_argument("--startup-timeout", type=int, default=240)
    parser.add_argument("--request-timeout", type=int, default=120)
    parser.add_argument("--checkpoint-timeout", type=int, default=15)
    parser.add_argument("--checkpoint-max-bytes", type=int, default=536870912)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = parser.parse_args()
    topk_v2_mode = os.environ.get("SGLANG_TOPK_V2_MODE", "1")
    if topk_v2_mode not in ("0", "1", "2"):
        parser.error("SGLANG_TOPK_V2_MODE must be 0, 1, or 2")
    args.topk_v2_mode = int(topk_v2_mode)
    if args.publication_crash and (
        not args.prefill_gpus or args.modes != ["checkpoint"] or args.crash_restart
    ):
        parser.error("--publication-crash needs P/D and checkpoint-only mode")
    if args.crash_restart and (
        not args.prefill_gpus
        or any(mode in ("base", "disabled") for mode in args.modes)
    ):
        parser.error("--crash-restart needs P/D and durable modes only")
    if args.prompt <= 0 or args.prompt % 256 or args.samples < 2:
        parser.error(
            "--prompt must be a positive multiple of 256; --samples must be at least two"
        )
    # A resumed request adds the previous accepted token, a 9-token suffix,
    # and 12 output tokens. Keep room for the entire request in both limits.
    if args.prompt + 22 >= min(args.context_length, args.max_total_tokens):
        parser.error("Both token limits must accommodate the prompt plus 22 tokens")
    if args.chunked_prefill_size <= 0 or not 0 < args.mem_fraction_static < 1:
        parser.error("Chunked prefill size and static memory fraction are invalid")
    workers = [args.writer_gpus.split(","), args.reader_gpus.split(",")]
    args.tp_size = len(workers[0])
    if args.rank_state_miss and (args.tp_size < 2 or "checkpoint" not in args.modes):
        parser.error(
            "--rank-state-miss needs checkpoint mode and at least two TP ranks"
        )
    args.topology = "pd" if args.prefill_gpus else "colocated"
    args.prefill_url = None
    if args.decode_l3 and not args.prefill_gpus:
        parser.error("--decode-l3 requires --prefill-gpus")
    if args.prefill_gpus:
        prefill_gpus = args.prefill_gpus.split(",")
        if any(set(prefill_gpus).intersection(gpus) for gpus in workers):
            parser.error("Prefill and Decode GPUs must be disjoint")
        workers.append(prefill_gpus)
        ports = (PORT, args.prefill_port, args.bootstrap_port)
        if len(set(ports)) != 3 or any(not 0 < port < 65536 for port in ports):
            parser.error("Prefill, Decode, and bootstrap require distinct valid ports")
        args.prefill_url = f"http://127.0.0.1:{args.prefill_port}"
    if any(
        "" in devices
        or len(devices) != args.tp_size
        or len(set(devices)) != len(devices)
        for devices in workers
    ):
        parser.error("Each worker must list the same number of distinct devices")
    if (
        min(
            args.startup_timeout,
            args.request_timeout,
            args.checkpoint_timeout,
            args.checkpoint_max_bytes,
        )
        <= 0
    ):
        parser.error("Timeouts and --checkpoint-max-bytes must be positive")
    if args.capacity_only:
        if args.dummy:
            parser.error("--capacity-only requires real DSV4.1 safetensors weights")
        try:
            report = capacity_report(args)
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
            parser.error(f"Cannot report capacity: {error}")
        print(json.dumps(report, indent=2))
        return
    signal.signal(signal.SIGTERM, terminate_benchmark)
    args.output.mkdir()
    if args.file_storage_root is not None:
        args.file_storage_root.mkdir()
        args.file_storage_device = args.file_storage_root.stat().st_dev
    (args.output / "configuration.json").write_text(
        json.dumps(
            {**vars(args), "freeze_gc_after_warmup": True}, default=str, indent=2
        )
    )
    summary = {}
    for mode in args.modes:
        result = run(args, mode)
        summary[mode] = summarize(result)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    reference_mode = "base" if "base" in summary else args.modes[0]
    reference = json.loads((args.output / reference_mode / "result.json").read_text())[
        "workload"
    ]
    for mode in args.modes:
        if mode == reference_mode:
            continue
        result = json.loads((args.output / mode / "result.json").read_text())[
            "workload"
        ]
        for case in CASES:
            for baseline, row in zip(reference[case], result[case], strict=True):
                assert all(
                    baseline[key] == row[key] for key in ("id", "prompt", "suffix")
                )
                for turn in ("seed", "resume"):
                    assert baseline[turn]["output"] == row[turn]["output"], (
                        reference_mode,
                        mode,
                        case,
                        row["id"],
                        turn,
                    )
    print("benchmark finished", flush=True)


def percentiles(samples):
    ordered = sorted(samples)
    if ordered:
        return {
            "n": len(ordered),
            "p50": statistics.median(ordered),
            "p95": ordered[(95 * len(ordered) - 1) // 100],
            "p99": ordered[(99 * len(ordered) - 1) // 100],
        }
    return None


def summarize(result):
    summary = {}
    for case, rows in result["workload"].items():
        resumed = [row["resume"] for row in rows]
        burst_seconds = sum(
            max(r["end_s"] for r in resumed[batch : batch + 2])
            - min(r["start_s"] for r in resumed[batch : batch + 2])
            for batch in range(0, len(rows), 2)
        )
        summary[case] = {
            name: percentiles([row[name] for row in resumed])
            for name in (
                "ttft_ms",
                "ready_ms",
                "tpot_ms",
                "replay_tokens",
                "storage_prefetch_ms",
                "storage_staging_ms",
            )
        }
        summary[case]["actual_gap_s"] = percentiles(
            [row["resume"]["start_s"] - row["seed"]["end_s"] for row in rows]
        )
        summary[case]["output_tokens_per_active_s"] = (
            sum(len(row["output"]) for row in resumed) / burst_seconds
        )
    traces = [
        sample
        for trace in result["traces"].values()
        for sample in trace
        if sample["kind"] != "ack_loss_prefill"
        and sample.get("session") != ACK_LOSS_SESSION
    ]
    for kind in sorted({sample["kind"] for sample in traces}):
        matching = [sample for sample in traces if sample["kind"] == kind]
        if kind == "d2h_staging_peak":
            summary[kind] = {}
            for phase, samples in result["traces"].items():
                ranks = {}
                for sample in samples:
                    if sample["kind"] == kind:
                        rank, size = sample["rank"], sample["bytes"]
                        ranks[rank] = max(size, ranks.get(rank, 0))
                summary[kind][phase] = ranks
        else:
            summary[kind] = {
                "elapsed_ms": percentiles([sample["ms"] for sample in matching]),
                "payload_bytes": sum(sample.get("bytes", 0) for sample in matching),
            }
    summary["usage"] = result["usage"]
    summary["after_gc"] = result["drained"]
    if result["usage"] is not None:
        usage = result["usage"]
        retained = sum(
            usage[name]
            for name in (
                "required_history_bytes",
                "prefix_bytes",
                "boundary_state_bytes",
                "draft_bytes",
            )
        )
        summary["average_retained_bytes_per_session"] = retained / sum(
            map(len, result["workload"].values())
        )
    return summary


if mode := os.environ.get("DURABLE_BENCH_MODE"):
    serve(mode)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--serve":
        import runpy

        del sys.argv[1]
        runpy.run_module("sglang.launch_server", run_name="__main__")
    else:
        main()
