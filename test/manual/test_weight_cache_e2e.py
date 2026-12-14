"""E2E test for WeightCacheDaemon with real model loading.

Checks that all TP/PP daemons publish one version and every shard can
be fetched and imported through the versioned IPC protocol.

Usage:
    # With a small model (single GPU):
    python test/manual/test_weight_cache_e2e.py --model-path /path/to/model --tp-size 1

    # With a large model (multi-GPU):
    python test/manual/test_weight_cache_e2e.py --model-path /path/to/model --tp-size 4

Requires GPUs and the model to be available on disk.
"""

import argparse
import multiprocessing as mp
import os
import socket
import tempfile
import time

import msgspec

from sglang.srt.weight_cache.protocol import (
    PROTOCOL_VERSION,
    handshake_with_daemon,
    recv_msg,
    send_msg,
)
from sglang.srt.weight_cache.schema import LoadSpec, SnapshotManifest
from sglang.srt.weight_cache.transport import (
    TORCH_IPC_BACKEND,
    TorchIpcTransportBackend,
)


def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_single_daemon(args, rank, dist_init_method, socket_path):
    from sglang.srt.distributed.parallel_state import cleanup_dist_env_and_memory
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.weight_cache.daemon import WeightCacheDaemon

    pp_rank, tp_rank = divmod(rank, args.tp_size)
    server_args = ServerArgs(
        model_path=args.model_path,
        tp_size=args.tp_size,
        pp_size=args.pp_size,
        dp_size=1,
        load_format=args.load_format,
        dtype=args.dtype,
        quantization=args.quantization,
        trust_remote_code=args.trust_remote_code,
        weight_cache_transport=TORCH_IPC_BACKEND,
    )
    daemon = WeightCacheDaemon(
        server_args=server_args,
        gpu_id=rank,
        tp_rank=tp_rank,
        pp_rank=pp_rank,
        dist_init_method=dist_init_method,
    )
    daemon.socket_path = socket_path
    daemon.ready_path = socket_path + ".ready"
    daemon.load()
    try:
        daemon.serve()
    finally:
        cleanup_dist_env_and_memory()
        daemon.shutdown()


def _exchange(path, backend, kind, **fields):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(300 if kind == "fetch_state" else 10)
        sock.connect(path)
        announced = handshake_with_daemon(
            sock, expected_publication=fields.get("version")
        )
        assert announced == backend.name, announced
        send_msg(sock, {"type": kind, "protocol_version": PROTOCOL_VERSION, **fields})
        reply = recv_msg(sock)
        if reply["status"] == "ok" and kind != "query_config":
            assert reply["transport_backend"] == announced
            assert reply["config"] == fields["config"]
            if kind == "fetch_state":
                return backend.recv_fetch_state_response(sock, reply)
        return reply


def check_snapshots(paths, tp_size):
    backend = TorchIpcTransportBackend()
    shards = []
    for rank, path in enumerate(paths):
        reply = _exchange(path, backend, "query_config")
        assert reply["status"] == "ok", reply
        config = reply["config"]
        spec = msgspec.convert(config, type=LoadSpec)
        assert (spec.pp_rank, spec.tp_rank) == divmod(rank, tp_size)

        lookup = _exchange(path, backend, "lookup", config=config)
        assert lookup["status"] == "ok", lookup
        assert "entries" not in lookup
        version = lookup["version"]
        assert isinstance(version, str) and version
        manifest = None
        if lookup.get("manifest") is not None:
            manifest = msgspec.msgpack.decode(lookup["manifest"], type=SnapshotManifest)
            assert manifest.version == version
            assert manifest.spec_digest == spec.digest()
            assert manifest.source["transport_backend"] == backend.name
        shards.append((path, config, version, manifest))

    versions = {version for _, _, version, _ in shards}
    assert len(versions) == 1, f"Daemons disagree on publication version: {versions}"
    for rank, (path, config, version, manifest) in enumerate(shards):
        tic = time.perf_counter()
        result = _exchange(path, backend, "fetch_state", config=config, version=version)
        assert result["status"] == "ok", result
        entries = result["entries"]
        assert entries, f"Rank {rank} exported no tensors"
        if manifest is not None:
            assert entries.keys() == manifest.storages.keys()
        print(
            f"Rank {rank} fetched {len(entries)} handles for publication {version} "
            f"in {time.perf_counter() - tic:.2f}s"
        )
        # Consume every handle and release the IPC references before the owners exit.
        for name, entry in entries.items():
            tensor = backend.import_tensor(entry)
            assert list(tensor.shape) == entry["shape"], name
            assert str(tensor.dtype).removeprefix("torch.") == entry["dtype"], name
            if manifest is not None:
                assert tensor.nbytes == manifest.storages[name].nbytes, name
            del tensor

    _, config, version, _ = shards[0]
    mismatch = {**config, "tp_size": tp_size + 1}
    for kind, fields in (("lookup", {}), ("fetch_state", {"version": version})):
        reply = _exchange(paths[0], backend, kind, config=mismatch, **fields)
        assert reply["status"] == "mismatch", f"{kind} accepted a different TP size"
        assert "entries" not in reply


def main():
    parser = argparse.ArgumentParser(description="E2E test for WeightCacheDaemon")
    parser.add_argument("--model-path", required=True, help="Path to model weights")
    parser.add_argument("--tp-size", type=int, default=1, help="Tensor parallel size")
    parser.add_argument("--pp-size", type=int, default=1, help="Pipeline parallel size")
    parser.add_argument("--load-format", default="auto", help="Weight load format")
    parser.add_argument("--dtype", default="auto", help="Model dtype")
    parser.add_argument("--quantization", default=None, help="Quantization method")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--timeout", type=int, default=1800, help="Timeout in seconds")
    args = parser.parse_args()

    tp_size = args.tp_size
    pp_size = args.pp_size
    total_ranks = tp_size * pp_size
    print(f"=== E2E Test: WeightCacheDaemon TP={tp_size} PP={pp_size} ===")
    print(f"Model: {args.model_path}")

    dist_port = find_free_port()
    dist_init_method = f"tcp://127.0.0.1:{dist_port}"
    print(f"dist_init_method = {dist_init_method}")

    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="sglang-ipc-", dir="/tmp") as tmp:
        paths = [os.path.join(tmp, f"rank{rank}.sock") for rank in range(total_ranks)]
        procs = []
        try:
            for rank, path in enumerate(paths):
                proc = ctx.Process(
                    target=run_single_daemon,
                    args=(args, rank, dist_init_method, path),
                    name=f"daemon_gpu{rank}",
                )
                proc.start()
                procs.append(proc)
                print(f"Launched daemon rank={rank} pid={proc.pid}")

            start = time.monotonic()
            while not all(os.path.exists(path + ".ready") for path in paths):
                for proc in procs:
                    if not proc.is_alive():
                        raise RuntimeError(
                            f"{proc.name} exited with code {proc.exitcode}"
                        )
                if time.monotonic() - start > args.timeout:
                    raise TimeoutError(f"Daemons did not start within {args.timeout}s")
                time.sleep(1)
            print(f"All {total_ranks} daemons ready in {time.monotonic() - start:.1f}s")
            check_snapshots(paths, tp_size)
        finally:
            for proc in procs:
                if proc.is_alive():
                    proc.terminate()
            for proc in procs:
                proc.join(timeout=15)
                if proc.is_alive():
                    proc.kill()
                    proc.join()

    print("\n=== E2E Test Passed! ===")


if __name__ == "__main__":
    main()
