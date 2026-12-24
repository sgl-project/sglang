#!/usr/bin/env python3
"""Four-GPU prefill-CP2 / decode-DP2 heterogeneous PD codec experiment.

Layout: 2 prefill GPUs with PCP=2 (TP=2, attn CP=2, attention TP=1) and
2 decode GPUs with DP=2 (two independent TP=1 decode replicas). Request 0 is
routed to decode DP rank 0, request 1 to decode DP rank 1. Each prefill CP
rank owns a contiguous token-page shard of the request (native
filter_kv_indices_for_cp_rank partition); rolling state snapshots are sent
by CP rank 0. Both CP ranks RDMA-write their shards into the selected decode
replica's landing buffer, and each decode replica validates/imports the
assembled request on its own GPU.

Run inside the GPU container:
    CUDA_VISIBLE_DEVICES=4 CODEC_DECODE_GPUS=6,7 \
    CODEC_PREFILL_PEER_GPU=5 CODEC_IB_DEVICE=mlx5_2 \
    PYTHONPATH=<repo>/python python codec_pcp2_dp2_mooncake_e2e_test.py
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import yaml

import codec_two_gpu_mooncake_e2e_test as b
from sglang.srt.disaggregation.codec.adapters.glm53_flash import Glm53FlashAdapter
from sglang.srt.disaggregation.codec.kv_source import NativeKVSource
from sglang.srt.disaggregation.codec.session import load_session_from_contract
from sglang.srt.disaggregation.codec.service import CodecService
from sglang.srt.disaggregation.codec.sink import MooncakeSink

PAGE = b.PAGE
STRIDE = b.STRIDE
IB = os.environ.get("CODEC_IB_DEVICE", "mlx5_2")
N_TOKENS = 128            # 2 native pages; CP2 -> 1 page (64 tokens) per rank
CHUNK_TOKENS = 128
PREFILL_CP = 2
PREFILL_TP = 2
DECODE_DP = 2
DECODE_TP = 1
REQUESTS = (0, 1)         # room / request id -> decode DP rank = room

# Base script helpers use module globals for token count.
b.N_TOKENS = N_TOKENS
b.CHUNK_TOKENS = CHUNK_TOKENS

CONTRACT = copy.deepcopy(b.CONTRACT)
CONTRACT["model"]["name"] = "glm53_flash"
CONTRACT["service"]["parallel"] = {
    "dp": 1, "tp": PREFILL_TP, "ep": 1, "cp": PREFILL_CP,
}
CONTRACT["handoff"]["ring_slots"] = {
    "c_KV": 8, "idx_k": 8, "idx_tail": 8, "kda_conv": 8, "kda_state": 8,
}
CONTRACT["transfer"]["block_tokens"] = PAGE
CONTRACT["transfer"]["layers_per_group"] = 1
CONTRACT["transfer"]["mode"] = "layerwise"
CONTRACT["decode"]["parallel"] = {
    "dp": DECODE_DP, "tp": DECODE_TP, "ep": 1,
}


def _write_contract(path: str) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(CONTRACT, f, sort_keys=False)


def _make_p_session(contract_path: str, cp_rank: int):
    session = load_session_from_contract(
        contract_path,
        b.TEXT_CONFIG,
        dst_tp=None,
        backend="",
        device="cpu",
        backend_device="cuda",
        chunk_tokens=CHUNK_TOKENS,
        src_cp_rank=cp_rank,
    )
    pool, req_to_token = b.build_pool(
        [0, 1], [0, 1], b.N_PAGES, "cuda", seed=2026 + cp_rank
    )
    source = NativeKVSource(
        pool, req_to_token, PAGE,
        mamba_index_map=torch.tensor([[1]]),
        src_tp=session.config.src_tp,
        dst_tp=session.config.dst_tp,
    )
    return session, source


def send_prefill_rank(
    cp_rank: int,
    cp_size: int,
    contract_path: str,
    decode_sessions: dict,
    decode_bases: dict,
    counts_per_rank: list,
    rooms,
) -> int:
    dev = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    print(
        f"PREFILL_CP{cp_rank}_GPU {dev} {torch.cuda.get_device_name(dev)} "
        f"uuid={props.uuid}",
        flush=True,
    )
    session, source = _make_p_session(contract_path, cp_rank)
    assert session.config.src_cp_size == cp_size
    assert session.config.src_cp_rank == cp_rank
    svc = CodecService(session, source)
    # Per-request routing to the selected decode DP replica (DP2).
    sink = MooncakeSink(
        session.pools,
        session_id=decode_sessions[0],
        dst_addrs=[0],
        dst_lengths=[0],
        ib_device=IB,
        hostname=decode_sessions[0].split(":", 1)[0],
        metadata_server="P2PHANDSHAKE",
        protocol="rdma",
        session_ids_by_request={
            f"req-{room}": decode_sessions[room] for room in rooms
        },
    )
    svc.start(sink)
    count = counts_per_rank[cp_rank]
    offset_start = sum(counts_per_rank[:cp_rank])
    for room in rooms:
        req_id = f"req-{room}"
        base = decode_bases[room]
        addrs = [base + (offset_start + i) * STRIDE for i in range(count)]
        sink.attach_grant(req_id, addrs, [STRIDE] * count)
        ok = svc.submit_chunk(
            request_id=req_id,
            chunk_start=0,
            chunk_end=N_TOKENS,
            last_chunk=True,
            req_pool_idx=0,
            src_rank=0,
            room=room,
        )
        assert ok, f"CP{cp_rank} submit failed for {req_id}"

    expected_total = count * len(rooms)
    deadline = time.time() + 120
    while time.time() < deadline:
        st = sink.stats()
        if st["messages_sent"] >= expected_total and st["inflight"] == 0:
            break
        time.sleep(0.05)
    st = sink.stats()
    print(
        f"PREFILL_CP{cp_rank}_DONE cp_rank={cp_rank} count_per_req={count} "
        f"stats={json.dumps(st, sort_keys=True)}",
        flush=True,
    )
    assert st["messages_sent"] == expected_total and st["inflight"] == 0, st
    assert st["messages_failed"] == 0 and st["route_fallbacks"] == 0, st
    report = svc.stop(timeout_s=15)
    assert not report["errors"], report
    return 0


def build_references(contract_path: str, rooms):
    """Plan each CP rank shard and build per-request reference digests."""
    layers_kv, layers_idx = [0, 1], [0, 1]
    refs_by_room = {room: {} for room in rooms}
    counts = [0, 0]
    for cp_rank in range(PREFILL_CP):
        session, source = _make_p_session(contract_path, cp_rank)
        msgs = list(
            session.pack_chunk(
                session.plan_chunk(0, N_TOKENS, last_chunk=True, epoch=1, src_rank=0)
            )
        )
        counts[cp_rank] = len(msgs)
        payloads = []
        for msg in msgs:
            payload = b.message_ref_bytes(
                msg, source._source_pool, source._req_to_token, source
            )
            assert len(payload) == msg.payload_bytes, (
                cp_rank, len(payload), msg.payload_bytes
            )
            payloads.append(hashlib.sha256(payload).hexdigest())
        for room in rooms:
            for msg, digest in zip(msgs, payloads):
                desc = msg.descriptor
                old = desc.request_id
                desc.request_id = room
                key = b.message_key(desc, msg.payload_bytes)
                desc.request_id = old
                assert key not in refs_by_room[room], key
                refs_by_room[room][key] = digest
        print(
            f"REF CP{cp_rank}: {len(msgs)} packs/request "
            f"(components={[int(m.descriptor.component) for m in msgs]})",
            flush=True,
        )
    return refs_by_room, counts


def run_prefill_worker(config_path: str) -> int:
    with open(config_path) as f:
        cfg = json.load(f)
    return send_prefill_rank(
        cp_rank=int(cfg["cp_rank"]),
        cp_size=int(cfg["cp_size"]),
        contract_path=cfg["contract_path"],
        decode_sessions={int(k): v for k, v in cfg["decode_sessions"].items()},
        decode_bases={int(k): int(v) for k, v in cfg["decode_bases"].items()},
        counts_per_rank=[int(x) for x in cfg["counts_per_rank"]],
        rooms=[int(x) for x in cfg["rooms"]],
    )


def main() -> int:
    if len(sys.argv) > 2 and sys.argv[1] == "--prefill-worker":
        return run_prefill_worker(sys.argv[2])

    fd, contract_path = tempfile.mkstemp(suffix=".yaml", prefix="codec-pcp2-")
    os.close(fd)
    _write_contract(contract_path)
    decode_gpus = [
        g.strip()
        for g in os.environ.get("CODEC_DECODE_GPUS", "6,7").split(",")
        if g.strip()
    ]
    peer_gpu = os.environ.get("CODEC_PREFILL_PEER_GPU", "5")
    repo_python = os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..")
    )
    base_script = os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "codec_two_gpu_mooncake_e2e_test.py")
    )
    d_procs = []
    sessions = {}
    bases = {}
    peer_proc = None
    pcfg_path = None
    try:
        # 1. decode DP replicas (2 cards)
        for dp_rank, gpu in enumerate(decode_gpus):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            env["PYTHONPATH"] = repo_python + os.pathsep + env.get("PYTHONPATH", "")
            proc = subprocess.Popen(
                [sys.executable, "-u", base_script, "--decode-worker", "512", contract_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            d_procs.append(proc)
            sid = base = None
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(
                        f"D{dp_rank} exited early:\n{proc.stderr.read()}"
                    )
                line = line.strip()
                print(f"[D{dp_rank}] {line}", flush=True)
                if line.startswith("SESSION="):
                    sid = line.split("=", 1)[1]
                elif line.startswith("BASE="):
                    base = int(line.split()[0].split("=", 1)[1], 16)
                elif line == "READY":
                    break
            sessions[dp_rank] = sid
            bases[dp_rank] = base
        print(f"DECODE sessions={sessions}", flush=True)

        # 2. reference per CP rank / request
        refs_by_room, counts = build_references(contract_path, REQUESTS)
        total_per_decode = sum(counts)
        print(
            f"PCP{ PREFILL_CP } pack counts per CP rank={counts}, "
            f"packs per decode replica={total_per_decode}",
            flush=True,
        )

        # 3. prefill rank 1 on the peer GPU (child process)
        pcfg_fd, pcfg_path = tempfile.mkstemp(suffix=".json", prefix="codec-pcp1-")
        os.close(pcfg_fd)
        with open(pcfg_path, "w") as f:
            json.dump(
                {
                    "cp_rank": 1,
                    "cp_size": PREFILL_CP,
                    "contract_path": contract_path,
                    "decode_sessions": {str(k): v for k, v in sessions.items()},
                    "decode_bases": {str(k): str(v) for k, v in bases.items()},
                    "counts_per_rank": counts,
                    "rooms": list(REQUESTS),
                },
                f,
            )
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = peer_gpu
        env["PYTHONPATH"] = repo_python + os.pathsep + env.get("PYTHONPATH", "")
        peer_proc = subprocess.Popen(
            [sys.executable, "-u", os.path.abspath(__file__), "--prefill-worker", pcfg_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )

        # 4. prefill rank 0 (this process) and wait for rank 1
        send_prefill_rank(
            cp_rank=0,
            cp_size=PREFILL_CP,
            contract_path=contract_path,
            decode_sessions=sessions,
            decode_bases=bases,
            counts_per_rank=counts,
            rooms=REQUESTS,
        )
        peer_out, peer_err = peer_proc.communicate(timeout=120)
        for line in peer_out.splitlines():
            print(f"[P1] {line}", flush=True)
        if peer_proc.returncode != 0:
            raise RuntimeError(
                f"prefill rank1 failed rc={peer_proc.returncode}:\n{peer_err}"
            )

        # 5. each decode DP replica validates/imports its request
        for dp_rank, proc in enumerate(d_procs):
            proc.stdin.write(f"import {total_per_decode} {STRIDE}\n")
            proc.stdin.flush()
            result = None
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(
                        f"D{dp_rank} exited early:\n{proc.stderr.read()}"
                    )
                line = line.strip()
                print(f"[D{dp_rank}] {line}", flush=True)
                if line.startswith("RESULT "):
                    result = json.loads(line[len("RESULT ") :])
                    break
                if line.startswith("ERR "):
                    raise RuntimeError(f"D{dp_rank} error: {line}")
            assert result is not None
            room = REQUESTS[dp_rank]
            assert result["imported"] == total_per_decode, result
            assert result["completed"] == [room], result["completed"]
            assert result["stats"]["failed"] == 0, result["stats"]
            assert result["stats"]["layers"] == total_per_decode, result["stats"]
            layers = result["layers_by_request"][str(room)]
            assert layers["MLA_KV"] == [0, 1], layers
            assert layers["IDX_K"] == [0, 1], layers
            assert layers["IDX_TAIL"] == [0, 1], layers
            assert layers["KDA_CONV"] == [2], layers
            assert layers["KDA_RECURRENT"] == [2], layers
            expected = refs_by_room[room]
            assert result["digests"] == expected, (
                f"decode DP rank{dp_rank} payload mismatch",
                result["digests"],
                expected,
            )
            print(
                f"VERIFY decode DP rank{dp_rank} (GPU{decode_gpus[dp_rank]}): "
                f"request room={room}, {total_per_decode} packs assembled from "
                f"PCP ranks 0/1 and byte-exact",
                flush=True,
            )

        for proc in d_procs:
            proc.stdin.write("stop\n")
            proc.stdin.flush()
        print(
            f"VERIFY ok: prefill TP{PREFILL_TP}/PCP{PREFILL_CP} on 2 GPUs -> "
            f"decode DP{DECODE_DP}/TP{DECODE_TP} on 2 GPUs, 2 requests, "
            f"Mooncake RDMA({IB}), all pack digests match",
            flush=True,
        )
        return 0
    finally:
        if peer_proc is not None and peer_proc.poll() is None:
            peer_proc.terminate()
        for proc in d_procs:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except Exception:  # noqa: BLE001
                    proc.kill()
        for path in (contract_path,):
            try:
                os.remove(path)
            except OSError:
                pass
        if pcfg_path:
            try:
                os.remove(pcfg_path)
            except Exception:  # noqa: BLE001
                pass


if __name__ == "__main__":
    sys.exit(main())
