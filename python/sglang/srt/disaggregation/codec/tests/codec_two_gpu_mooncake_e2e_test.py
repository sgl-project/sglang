#!/usr/bin/env python3
"""Two-GPU heterogeneous-PD codec experiment over Mooncake RDMA.

Same H20 cards simulate heterogeneous P/D hardware:
  * P process (CUDA_VISIBLE_DEVICES=0): synthetic fp8-e4m3 MLA/index-K KV
    pool -> cuda operator conversion to bf16 wire -> PDW2 layer-wise
    envelopes -> MooncakeSink RDMA write to the D staging buffer.
  * D process (CUDA_VISIBLE_DEVICES=1): Mooncake TransferEngine registers a
    staging buffer; after the RDMA write it validates every PDW2 envelope
    and imports it through CodecImportSession into CUDA tensors on the
    second GPU (via the registered CUDA import operator), then compares
    sha256 of imported GPU buffers with the reference dequantization.

Run inside the GPU container:
    CUDA_VISIBLE_DEVICES=4 CODEC_DECODE_GPU=5 PYTHONPATH=<repo>/python \
        python codec_two_gpu_mooncake_e2e_test.py
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".."))

import torch
import yaml

from sglang.srt.disaggregation.codec import (
    FLAG_LAST,
    HEADER_SIZE,
    BufferImportTarget,
    CodecImportSession,
    ComponentId,
    ExecutionDevice,
    ImportTarget,
    unpack_header,
)

PAGE = 64
INDEX_KPOOL = 4
IPS = PAGE // INDEX_KPOOL
IB = os.environ.get("CODEC_IB_DEVICE", "mlx5_2")
STRIDE = 256 * 1024
N_TOKENS = 65
CHUNK_TOKENS = 128
N_PAGES = 8
SNAPSHOT_COMPONENTS = frozenset({
    ComponentId.IDX_TAIL, ComponentId.KDA_CONV, ComponentId.KDA_RECURRENT,
})

TEXT_CONFIG = {
    "model_type": "glm5.3-flash",
    "num_hidden_layers": 3,
    "kv_lora_rank": 512,
    "index_head_dim": 128,
    "index_kpool": INDEX_KPOOL,
    "linear_attn_config": {
        "kda_layers": [2],
        "full_attn_layers": [0, 1],
        "num_heads": 2,
        "head_dim": 8,
    },
}

CONTRACT = {
    "schema_version": "1.0",
    "role": "prefill",
    "model": {"name": "glm53_flash"},
    "service": {
        "parallel": {"dp": 1, "tp": 1, "ep": 1},
        "page_size": PAGE,
        "kv_cache_dtype": "fp8",
    },
    "handoff": {"ring_slots": {
        "c_KV": 4, "idx_k": 4, "idx_tail": 4, "kda_conv": 4, "kda_state": 4,
    }},
    "transfer": {
        "block_tokens": PAGE,
        "layers_per_group": 1,
        "mode": "layerwise",
        "min_message_bytes": 1,
        "max_message_bytes": 1 << 20,
        "mix_components": False,
    },
    "integrity": {"payload_crc32c": True},
    "decode": {
        "parallel": {"dp": 1, "tp": 1, "ep": 1},  # filled by _write_contract
        "page_size": PAGE,
        "kv_cache_dtype": "bf16",
        "components": {
            "c_KV": {"dtype": "bf16"},
            "idx_k": {"dtype": "bf16"},
            "idx_tail": {"dtype": "bf16"},
            "kda_conv": {"dtype": "bf16"},
            "kda_state": {"dtype": "fp32"},
        },
    },
    "conversion": {
        "is_converter": True,
        "vendor": "cuda",
        "components": {
            "c_KV": {"dtype": "bf16", "axis": "token-major", "page_tokens": PAGE},
            "idx_k": {"dtype": "bf16", "axis": "token-major", "page_tokens": PAGE},
            "idx_tail": {"dtype": "bf16", "axis": "bank-token", "banks": 2, "tokens": 4},
            "kda_conv": {"dtype": "bf16", "axis": "head-major", "dims": 24576, "heads": 3},
            "kda_state": {"dtype": "fp32", "axis": "head-major", "dims": 8, "heads": 2, "inner": 8},
        },
    },
}


def _write_contract(path: str, decode_tp: int) -> None:
    doc = json.loads(json.dumps(CONTRACT))
    doc["decode"]["parallel"]["tp"] = int(decode_tp)
    with open(path, "w") as f:
        yaml.safe_dump(doc, f, sort_keys=False)


# ---------------------------------------------------------------------------
# D-side worker: Mooncake RDMA landing buffer + CodecImportSession on GPU 1
# ---------------------------------------------------------------------------
class _GpuTensorBuffer:
    """Destination wrapper accepted by CudaCopyImportOperator._copy_to_dst."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def write(self, data: bytes) -> None:
        src = torch.frombuffer(bytearray(data), dtype=torch.uint8).to(
            self.tensor.device
        )
        self.tensor[: len(data)].copy_(src)


def message_key(desc, payload_bytes: int) -> str:
    """Stable verification key for one wire message.

    Replicated components carry dst_rank=0xFF and identical bytes on every
    decode rank; split components carry their real target rank and distinct
    per-rank bytes. Token-scaled messages key by their covered page range
    (the PDW2 header carries pages, not exact token counts); snapshots key by
    layer + payload size.
    """
    rid = int(getattr(desc, "request_id", 0) or 0)
    if desc.component in SNAPSHOT_COMPONENTS:
        parts = (
            rid, int(desc.component), int(desc.layer_id), int(desc.layer_count),
            int(desc.dst_rank), int(payload_bytes),
        )
    else:
        page_tokens = int(getattr(desc, "page_tokens", 0) or PAGE)
        pages = desc.n_pages
        if pages < 0:
            span = max(0, int(desc.position_end) - int(desc.position_start))
            pages = -(-span // page_tokens)
        parts = (
            rid, int(desc.component), int(desc.layer_id), int(desc.layer_count),
            int(desc.position_start) // page_tokens, int(pages),
            int(desc.dst_rank), int(payload_bytes),
        )
    return ",".join(str(x) for x in parts)


class GpuImportTarget(ImportTarget):
    def __init__(self):
        self.buffers: dict = {}

    @staticmethod
    def key(desc, payload_bytes: int):
        return message_key(desc, payload_bytes)

    def resolve(self, desc, payload_bytes: int):
        key = self.key(desc, payload_bytes)
        tensor = self.buffers.get(key)
        if tensor is None:
            tensor = torch.zeros(payload_bytes, dtype=torch.uint8, device="cuda")
            self.buffers[key] = tensor
        return _GpuTensorBuffer(tensor)

    def digests(self) -> dict:
        out = {}
        for key, tensor in self.buffers.items():
            data = bytes(tensor.cpu().numpy().tobytes())
            out[key] = hashlib.sha256(data).hexdigest()
        return out


def _pick_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    finally:
        s.close()


def run_decode_worker(buffer_mib: int, contract_path: str) -> None:
    from mooncake.engine import TransferEngine

    from sglang.srt.disaggregation.codec.adapters.glm53_flash import Glm53FlashAdapter
    from sglang.srt.disaggregation.codec.operators import (
        register_builtin_operators,
        reset_operator_registry_for_tests,
    )

    dev = torch.cuda.current_device()
    uuid = torch.cuda.get_device_properties(dev).uuid
    print(f"DECODE_GPU {dev} {torch.cuda.get_device_name(dev)} uuid={uuid}", flush=True)

    n = buffer_mib * 1024 * 1024
    buf = (ctypes.c_char * n)()
    base = ctypes.addressof(buf)
    mv = memoryview(buf).cast("B")
    ip = _pick_ip()
    engine = TransferEngine()
    ret = engine.initialize(f"{ip}:0", "P2PHANDSHAKE", "rdma", IB)
    if ret != 0:
        print(f"ERR engine initialize failed: {ret}", flush=True)
        return
    rpc = engine.get_rpc_port()
    session_id = f"{ip}:{rpc}"
    ret = engine.register_memory(base, n)
    if ret != 0:
        print(f"ERR register_memory failed: {ret}", flush=True)
        return
    print(f"SESSION={session_id}", flush=True)
    print(f"BASE=0x{base:x} SIZE={n}", flush=True)

    reset_operator_registry_for_tests()
    register_builtin_operators()
    target = GpuImportTarget()
    import_session = CodecImportSession.from_yaml(
        contract_path,
        Glm53FlashAdapter(),
        TEXT_CONFIG,
        target,
        device=ExecutionDevice.CUDA,
        expected_layers={
            ComponentId.MLA_KV: (0, 1),
            ComponentId.IDX_K: (0, 1),
            ComponentId.IDX_TAIL: (0, 1),
            ComponentId.KDA_CONV: (2,),
            ComponentId.KDA_RECURRENT: (2,),
        },
        on_layer=lambda d: print(
            f"LAYER component={int(d.component)} layer={int(d.layer_id)} "
            f"bytes={int(d.layer_count)}",
            flush=True,
        ),
    )
    print("READY", flush=True)

    for line in sys.stdin:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "stop":
            break
        if parts[0] != "import":
            print(f"ERR unknown command {parts}", flush=True)
            continue
        n_packs, stride = int(parts[1]), int(parts[2])
        try:
            for i in range(n_packs):
                off = i * stride
                raw = mv[off : off + HEADER_SIZE]
                desc, payload_bytes, _, _ = unpack_header(
                    memoryview(raw), page_tokens=PAGE
                )
                env = mv[off : off + HEADER_SIZE + payload_bytes]
                import_session.accept_envelope(env)
            def _layers_for(rid):
                return {
                    "MLA_KV": sorted(
                        import_session.received_layers(rid, ComponentId.MLA_KV)
                    ),
                    "IDX_K": sorted(
                        import_session.received_layers(rid, ComponentId.IDX_K)
                    ),
                    "IDX_TAIL": sorted(
                        import_session.received_layers(rid, ComponentId.IDX_TAIL)
                    ),
                    "KDA_CONV": sorted(
                        import_session.received_layers(rid, ComponentId.KDA_CONV)
                    ),
                    "KDA_RECURRENT": sorted(
                        import_session.received_layers(rid, ComponentId.KDA_RECURRENT)
                    ),
                }

            result = {
                "imported": n_packs,
                "stats": import_session.stats(),
                "completed": sorted(import_session.completed_requests),
                "layers": _layers_for(0),
                "layers_by_request": {
                    str(rid): _layers_for(rid)
                    for rid in sorted(import_session.completed_requests)
                },
                "digests": target.digests(),
            }
            print("RESULT " + json.dumps(result, sort_keys=True), flush=True)
        except Exception as exc:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            print(f"ERR {type(exc).__name__}: {exc}", flush=True)
    print("DONE", flush=True)


# ---------------------------------------------------------------------------
# P side helpers: synthetic fp8 KV pool + reference dequantization
# ---------------------------------------------------------------------------
def build_pool(layers_kv, layers_idx, n_pages, device, seed=2026):
    g = torch.Generator(device="cpu").manual_seed(seed)
    k_buffer, index_buffer = {}, {}
    n_slots = n_pages * PAGE
    for layer in layers_kv:
        q = torch.randn(n_slots, 512, generator=g).to(device)
        q8 = q.to(torch.float8_e4m3fn)
        scales = torch.rand(n_slots, 4, generator=g).to(device) + 0.5
        k_buffer[layer] = torch.cat(
            [q8.view(torch.uint8), scales.view(torch.uint8)], dim=1
        ).view(n_slots, 1, 528).contiguous()
    n_islots = n_slots // INDEX_KPOOL
    for layer in layers_idx:
        q = torch.randn(n_islots, 128, generator=g).to(device)
        q8 = q.to(torch.float8_e4m3fn)
        scales = torch.rand(n_islots, 1, generator=g).to(device) + 0.5
        keys = q8.view(torch.uint8).view(n_pages, IPS * 128)
        scls = scales.view(torch.uint8).view(n_pages, IPS * 4)
        index_buffer[layer] = torch.cat([keys, scls], dim=1).contiguous()

    class Pool:
        pass

    pool = Pool()
    pool.k_buffer = k_buffer
    pool.index_buffer = index_buffer
    pool.index_kpool = INDEX_KPOOL
    pool.get_key_buffer = lambda layer_id, scale=None: pool.k_buffer[layer_id]
    pool.get_index_k_with_scale_buffer = lambda layer_id: pool.index_buffer[layer_id]
    perm = torch.randperm(n_pages, generator=g)
    req_to_token = torch.zeros(1, n_slots, dtype=torch.int64)
    tok = torch.arange(N_TOKENS)
    req_to_token[0, :N_TOKENS] = (
        perm[torch.div(tok, PAGE, rounding_mode="floor")] * PAGE + tok % PAGE
    )
    # DSA indexer-tail ring banks for layers_idx (bf16 [req, slot, dim]).
    g2 = torch.Generator(device="cpu").manual_seed(77)
    tail = {}
    for layer in layers_idx:
        k = torch.randn(1, INDEX_KPOOL, 128, generator=g2).to(torch.bfloat16).to(device)
        s = torch.randn(1, INDEX_KPOOL, 128, generator=g2).to(torch.bfloat16).to(device)
        tail[layer] = (k, s)
    pool.kpool_use_compress = True
    pool.use_dsa = False
    pool.tail_extra_slots = 0
    pool.get_compress_tail_buffers = lambda layer_id: tail[layer_id]
    # KDA per-layer state blobs for layer 2: conv [slots, 2, 73728] and
    # recurrent [slots, 2, 256] uint8 (logical 147456 / 512 bytes per slot,
    # split across dst TP=2 by byte blocks).
    g3 = torch.Generator(device="cpu").manual_seed(99)
    conv = torch.randint(0, 256, (3, 2, 73728), generator=g3, dtype=torch.uint8).to(device)
    temporal = torch.randint(0, 256, (3, 2, 256), generator=g3, dtype=torch.uint8).to(device)
    state_infos = [("conv", conv, 0, 2), ("temporal", temporal, 0, 2)]
    pool.get_state_entry_infos = lambda: list(state_infos)
    pool.get_state_dim_per_tensor = lambda: [2, 2]
    pool.get_state_slice_outer_counts = lambda: [1, 1]
    pool.get_state_conv_shard_groups = lambda: [None, None]
    return pool, req_to_token


def ref_ckv_bytes(k_buf_layer, slots):
    rows = k_buf_layer[slots]
    vals = rows[..., :512].view(torch.float8_e4m3fn).float()
    scales = rows[..., 512:].view(torch.float32)
    ref = (vals.reshape(-1, 4, 128) * scales.reshape(-1, 4, 1)).reshape(
        -1, 512
    ).to(torch.bfloat16)
    return ref.contiguous().view(torch.uint8).cpu().numpy().tobytes()


def ref_idx_bytes(idx_buf_layer, islots):
    n_pages = idx_buf_layer.shape[0]
    keys = idx_buf_layer[:, : IPS * 128].view(n_pages, IPS, 128)
    scales = idx_buf_layer[:, IPS * 128 :].view(torch.float32).view(n_pages, IPS)
    pages = torch.div(islots, IPS, rounding_mode="floor")
    si = islots % IPS
    k = keys[pages, si].view(torch.float8_e4m3fn).float()
    s = scales[pages, si]
    ref = (k * s.unsqueeze(1)).to(torch.bfloat16)
    return ref.contiguous().view(torch.uint8).cpu().numpy().tobytes()


def expand(pages, page_size):
    offs = torch.arange(page_size)
    return (pages[:, None] * page_size + offs[None, :]).reshape(-1)


def _state_ref_bytes(src, payload_bytes: int) -> bytes:
    from sglang.srt.disaggregation.codec.resolver import StateSliceSource

    assert isinstance(src, StateSliceSource), type(src)
    flat = src.tensor[src.slot].contiguous().reshape(-1).view(torch.uint8)
    flat_cpu = flat.cpu().numpy()
    out = bytearray(payload_bytes)
    for src_off, dst_off, length in src.blocks:
        out[dst_off : dst_off + length] = flat_cpu[src_off : src_off + length].tobytes()
    return bytes(out)


def _tail_ref_bytes(src, payload_bytes: int) -> bytes:
    from sglang.srt.disaggregation.codec.resolver import TailSliceSource

    assert isinstance(src, TailSliceSource), type(src)
    out = bytearray(payload_bytes)
    bank_bytes = payload_bytes // 2
    row_bytes = bank_bytes // len(src.slots)
    for bank, tensor in enumerate(src.tensors):
        for slot in src.valid_slots:
            pos = src.slots.index(slot)
            row = tensor[src.req_pool_idx, slot].contiguous()
            data = row.reshape(-1).view(torch.uint8).cpu().numpy().tobytes()
            off = bank * bank_bytes + pos * row_bytes
            out[off : off + row_bytes] = data
    return bytes(out)


def message_ref_bytes(msg, pool, req_to_token, source):
    out = []
    for frame in msg.frames:
        d = frame.descriptor
        pages = torch.div(
            req_to_token[0, d.position_start : d.position_end : PAGE],
            PAGE,
            rounding_mode="floor",
        )
        if d.component == ComponentId.MLA_KV:
            slots = expand(pages, PAGE)
            out.append(ref_ckv_bytes(pool.k_buffer[d.layer_id], slots))
        elif d.component == ComponentId.IDX_K:
            islots = expand(pages, IPS)
            out.append(ref_idx_bytes(pool.index_buffer[d.layer_id], islots))
        elif d.component in (ComponentId.IDX_TAIL, ComponentId.KDA_CONV,
                             ComponentId.KDA_RECURRENT):
            src = source.resolve(0, d, frame.payload_bytes, seq_len=N_TOKENS)
            if d.component == ComponentId.IDX_TAIL:
                out.append(_tail_ref_bytes(src, frame.payload_bytes))
            else:
                out.append(_state_ref_bytes(src, frame.payload_bytes))
        else:
            raise AssertionError(f"unexpected component {d.component}")
    return b"".join(out)


# ---------------------------------------------------------------------------
# P-side orchestrator
# ---------------------------------------------------------------------------
def run_prefill_side(contract_path: str, decode_gpus: list[str], decode_tp: int) -> int:
    from sglang.srt.disaggregation.codec.kv_source import NativeKVSource
    from sglang.srt.disaggregation.codec.session import load_session_from_contract
    from sglang.srt.disaggregation.codec.service import CodecService
    from sglang.srt.disaggregation.codec.sink import MooncakeSink

    dev = torch.cuda.current_device()
    uuid = torch.cuda.get_device_properties(dev).uuid
    print(f"PREFILL_GPU {dev} {torch.cuda.get_device_name(dev)} uuid={uuid}", flush=True)

    session = load_session_from_contract(
        contract_path,
        TEXT_CONFIG,
        dst_tp=None,
        backend="",
        device="cpu",
        backend_device="cuda",
        chunk_tokens=CHUNK_TOKENS,
    )
    msgs = list(
        session.pack_chunk(
            session.plan_chunk(0, N_TOKENS, last_chunk=True, epoch=1, src_rank=0)
        )
    )
    n_packs = len(msgs)
    print(f"PREFILL packs={n_packs} components="
          f"{[int(m.descriptor.component) for m in msgs]}", flush=True)

    layers_kv = sorted({
        f.descriptor.layer_id for m in msgs for f in m.frames
        if f.descriptor.component == ComponentId.MLA_KV
    })
    layers_idx = sorted({
        f.descriptor.layer_id for m in msgs for f in m.frames
        if f.descriptor.component == ComponentId.IDX_K
    })
    pool, req_to_token = build_pool(layers_kv, layers_idx, N_PAGES, "cuda")
    source = NativeKVSource(
        pool, req_to_token, PAGE,
        mamba_index_map=torch.tensor([[1]]),
        src_tp=1, dst_tp=decode_tp,
    )

    refs = {}
    ref_rank = {}
    for msg in msgs:
        key = message_key(msg.descriptor, msg.payload_bytes)
        payload = message_ref_bytes(msg, pool, req_to_token, source)
        assert len(payload) == msg.payload_bytes, (key, len(payload), msg.payload_bytes)
        digest = hashlib.sha256(payload).hexdigest()
        if key in refs:
            assert refs[key] == digest, f"replicated rank copies disagree for {key}"
        refs[key] = digest
        ref_rank[key] = int(msg.descriptor.dst_rank)

    # Start decode workers: one process (and one GPU) per decode TP rank.
    assert len(decode_gpus) == decode_tp, (decode_gpus, decode_tp)
    if decode_tp == 1:
        per_rank = n_packs
    else:
        # The planner duplicates replicated components per target rank; split
        # components divide payload per rank. This synthetic non-last chunk has
        # replicated MLA_KV/IDX_K only, so every rank gets n_packs/decode_tp.
        assert n_packs % decode_tp == 0, (n_packs, decode_tp)
        per_rank = n_packs // decode_tp
    repo_python = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".."
    )
    procs = []
    sessions = {}
    bases = {}
    for rank, decode_gpu in enumerate(decode_gpus):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = decode_gpu
        env["PYTHONPATH"] = os.path.abspath(repo_python) + os.pathsep + env.get(
            "PYTHONPATH", ""
        )
        proc = subprocess.Popen(
            [sys.executable, "-u", os.path.abspath(__file__), "--decode-worker", "512", contract_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        procs.append(proc)
        session_id = None
        base = None
        while True:
            line = proc.stdout.readline()
            if not line:
                err = proc.stderr.read()
                raise RuntimeError(f"decode worker rank{rank} exited early:\n{err}")
            line = line.strip()
            print(f"[D{rank}] {line}", flush=True)
            if line.startswith("SESSION="):
                session_id = line.split("=", 1)[1]
            elif line.startswith("BASE="):
                base = int(line.split()[0].split("=")[1], 16)
            elif line == "READY":
                break
        sessions[rank] = session_id
        bases[rank] = base

    try:
        svc = CodecService(session, source)
        sink = MooncakeSink(
            session.pools,
            session_id=sessions[0],
            dst_addrs=[0],
            dst_lengths=[0],
            ib_device=IB,
            hostname=sessions[0].split(":", 1)[0],
            metadata_server="P2PHANDSHAKE",
            protocol="rdma",
            session_ids_by_rank=sessions,
        )
        for rank in range(1, decode_tp):
            sink.register_session(rank, sessions[rank])
        svc.start(sink)
        # One unique request_id per dst rank so each rank has its own grant
        # queue (mirrors the staging plane's chunk_key = room:chunk:rank).
        for rank in range(decode_tp):
            req_id = f"req-1-r{rank}"
            addrs = [bases[rank] + i * STRIDE for i in range(per_rank)]
            lens = [STRIDE] * per_rank
            sink.attach_grant(req_id, addrs, lens)
            ok = svc.submit_chunk(
                request_id=req_id,
                chunk_start=0,
                chunk_end=N_TOKENS,
                last_chunk=True,
                req_pool_idx=0,
                src_rank=0,
                room=0,
                dst_rank_filter=rank,
            )
            assert ok, f"codec submit failed rank{rank}"
        deadline = time.time() + 120
        while time.time() < deadline:
            st = sink.stats()
            if st["messages_sent"] >= n_packs and st["inflight"] == 0:
                break
            time.sleep(0.05)
        st = sink.stats()
        print(f"PREFILL sink stats: {st}", flush=True)
        assert st["messages_sent"] == n_packs and st["inflight"] == 0, st
        assert st["route_fallbacks"] == 0, st

        # Each rank validates/imports its own landing buffer on its own GPU.
        for rank, proc in enumerate(procs):
            proc.stdin.write(f"import {per_rank} {STRIDE}\n")
            proc.stdin.flush()
            result = None
            while True:
                line = proc.stdout.readline()
                if not line:
                    err = proc.stderr.read()
                    raise RuntimeError(f"decode worker rank{rank} exited early:\n{err}")
                line = line.strip()
                print(f"[D{rank}] {line}", flush=True)
                if line.startswith("RESULT "):
                    result = json.loads(line[len("RESULT ") :])
                    break
                if line.startswith("ERR "):
                    raise RuntimeError(f"decode worker rank{rank} error: {line}")
            assert result is not None
            assert result["imported"] == per_rank, result
            assert result["completed"] == [0], result["completed"]
            assert result["layers"]["MLA_KV"] == [0, 1], result["layers"]
            assert result["layers"]["IDX_K"] == [0, 1], result["layers"]
            assert result["layers"]["IDX_TAIL"] == [0, 1], result["layers"]
            assert result["layers"]["KDA_CONV"] == [2], result["layers"]
            assert result["layers"]["KDA_RECURRENT"] == [2], result["layers"]
            assert result["stats"]["layers"] == per_rank, result["stats"]
            expected = {
                k: v for k, v in refs.items()
                if ref_rank[k] in (255, rank)
            }
            assert result["digests"] == expected, (
                f"rank{rank} imported GPU payload mismatch",
                result["digests"],
                expected,
            )
            print(
                f"VERIFY rank{rank}: {per_rank} layerwise packs converted on "
                f"GPU{dev}, RDMA-written via Mooncake({IB}), imported on "
                f"decode GPU{decode_gpus[rank]} and byte-exact vs reference",
                flush=True,
            )

        for proc in procs:
            proc.stdin.write("stop\n")
            proc.stdin.flush()
        report = svc.stop(timeout_s=15)
        assert not report["errors"], report
        print(
            f"VERIFY ok: decode_tp={decode_tp} asymmetric TP "
            f"(prefill_tp=1, decode_tp={decode_tp}), {n_packs} packs total, "
            f"{per_rank}/rank byte-exact",
            flush=True,
        )
        return 0
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except Exception:  # noqa: BLE001
                    proc.kill()


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--decode-worker":
        run_decode_worker(int(sys.argv[2]), sys.argv[3])
        return 0
    contract_fd, contract_path = tempfile.mkstemp(suffix=".yaml", prefix="codec-2gpu-")
    os.close(contract_fd)
    decode_tp = int(os.environ.get("CODEC_DECODE_TP", "1"))
    decode_gpus_env = os.environ.get(
        "CODEC_DECODE_GPUS", os.environ.get("CODEC_DECODE_GPU", "1")
    )
    decode_gpus = [g.strip() for g in decode_gpus_env.split(",") if g.strip()]
    _write_contract(contract_path, decode_tp)
    try:
        return run_prefill_side(contract_path, decode_gpus, decode_tp)
    finally:
        try:
            os.remove(contract_path)
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
