"""Drop-in RL trainer client for SGLang Weight Cache VMM hot-swap.

Designed for direct integration with RL post-training frameworks such as
**verl** (``SGLangRollout`` / ``get_named_tensor_buckets``), **Slime**, and
**NeMo-RL**:

- Streams trainer weights over CUDA IPC directly into the Weight Cache Daemon's
  pinned VMM physical pages (``direct_vmm=True``, ``zero_copy_ipc=True``) with
  1x daemon HBM and 0 VMM repack copies.
- Triggers Mode B online hot-swap (``POST /update_weights_from_cache``) across
  1 or N rollout engines sharing the same VMM physical pages (0 graph recapture).
- Drives Mode A colocated Sleep/Wake (``release_memory_occupation`` /
  ``resume_memory_occupation``) so colocated FSDP2/Megatron training reclaims
  rollout GPU memory during the optimizer step.
"""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch

from .protocol import PROTOCOL_VERSION, handshake_with_daemon, recv_msg, send_msg


def _http_post_json(
    url: str,
    body: Dict[str, Any],
    *,
    admin_api_key: Optional[str] = None,
    timeout: float = 120.0,
) -> Tuple[int, Dict[str, Any]]:
    headers = {"Content-Type": "application/json"}
    if admin_api_key:
        headers["Authorization"] = f"Bearer {admin_api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else {}
        except Exception:
            parsed = {"raw": raw}
        return exc.code, parsed


class WeightCacheRLClient:
    """Trainer-side RL weight-sync client for one or more local Weight Cache Daemons."""

    def __init__(
        self,
        daemon_sockets: Union[str, Sequence[str]],
        *,
        timeout: float = 300.0,
    ) -> None:
        if isinstance(daemon_sockets, str):
            self.daemon_sockets = [daemon_sockets]
        else:
            self.daemon_sockets = list(daemon_sockets)
        if not self.daemon_sockets:
            raise ValueError("daemon_sockets must contain at least one socket path")
        self.timeout = float(timeout)

    def sync_weights(
        self,
        named_tensors_or_buckets: Iterable[Any],
        *,
        op_id: str,
        bucket_bytes: int = 512 << 20,
        pre_bucketed: bool = False,
        expected_keys: Optional[Sequence[str]] = None,
        parent_version: Optional[str] = None,
        role: str = "target",
        direct_vmm: bool = True,
        zero_copy_ipc: bool = True,
        socket_index: int = 0,
    ) -> Dict[str, Any]:
        """Stream trainer weights over CUDA IPC into the local Weight Cache Daemon.

        Parameters
        ----------
        named_tensors_or_buckets:
            Either an iterable of ``(name, tensor)`` pairs (when
            ``pre_bucketed=False``) or an iterable of pre-grouped buckets
            ``list[(name, tensor)]`` such as ``verl``'s
            ``get_named_tensor_buckets()`` output (when ``pre_bucketed=True``).
        direct_vmm:
            Request direct-to-VMM ingest on the daemon (1x HBM, 0 repack copies).
        zero_copy_ipc:
            When True, the daemon yields raw CUDA IPC tensors directly into
            ``model.load_weights()`` and defers ``BUCKET_ACK`` until AFTER
            ``load_weights()`` completes and CUDA synchronizes. Callers MUST
            keep streamed tensors immutable until ``sync_weights()`` returns.
        """
        from sglang.srt.utils import MultiprocessingSerializer
        from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

        patched_cuda_ipc = False
        sock_path = self.daemon_sockets[socket_index]
        tic = time.perf_counter()

        def _iter_buckets() -> Iterable[List[Tuple[str, torch.Tensor]]]:
            if pre_bucketed:
                for batch in named_tensors_or_buckets:
                    if batch:
                        yield list(batch)
                return
            cur: List[Tuple[str, torch.Tensor]] = []
            cur_bytes = 0
            for name, tensor in named_tensors_or_buckets:
                t_bytes = int(tensor.numel()) * int(tensor.element_size())
                if cur and cur_bytes + t_bytes > bucket_bytes:
                    yield cur
                    cur = []
                    cur_bytes = 0
                cur.append((name, tensor))
                cur_bytes += t_bytes
            if cur:
                yield cur

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(sock_path)
        all_keys: List[str] = []
        num_buckets = 0
        # Keep producer tensors alive until final response when zero_copy_ipc=True
        retained_tensors: List[torch.Tensor] = []
        try:
            handshake_with_daemon(sock)
            send_msg(
                sock,
                {
                    "type": "ingest_stream",
                    "protocol_version": PROTOCOL_VERSION,
                    "op_id": op_id,
                    "parent_version": parent_version,
                    "role": role,
                    "direct_vmm": bool(direct_vmm),
                    "zero_copy_ipc": bool(zero_copy_ipc),
                },
            )
            ready = recv_msg(sock)
            if ready.get("status") != "ready":
                raise RuntimeError(f"daemon rejected ingest_stream: {ready}")

            for bid, batch in enumerate(_iter_buckets()):
                num_buckets += 1
                payload = []
                for name, tensor in batch:
                    all_keys.append(name)
                    t = tensor.detach()
                    if zero_copy_ipc:
                        retained_tensors.append(t)
                    if t.is_cuda:
                        if not patched_cuda_ipc:
                            monkey_patch_torch_reductions()
                            patched_cuda_ipc = True
                        payload.append((name, MultiprocessingSerializer.serialize(t)))
                    else:
                        payload.append((name, t))
                send_msg(
                    sock,
                    {
                        "type": "bucket",
                        "protocol_version": PROTOCOL_VERSION,
                        "bucket_id": bid,
                        "weights": payload,
                    },
                )
                if not zero_copy_ipc:
                    ack = recv_msg(sock)
                    if ack.get("type") != "bucket_ack":
                        raise RuntimeError(f"unexpected response to bucket {bid}: {ack}")

            eos_keys = list(expected_keys) if expected_keys is not None else all_keys
            send_msg(
                sock,
                {
                    "type": "end_of_stream",
                    "protocol_version": PROTOCOL_VERSION,
                    "bucket_id": num_buckets,
                    "expected_keys": eos_keys,
                },
            )
            # Drain all deferred bucket ACKs until final status frame arrives.
            final_msg: Dict[str, Any] = {}
            while True:
                msg = recv_msg(sock)
                if msg.get("type") == "bucket_ack":
                    continue
                final_msg = msg
                break
            if final_msg.get("status") != "ok":
                raise RuntimeError(f"daemon ingest_stream failed: {final_msg}")
            result = dict(final_msg)
            if isinstance(final_msg.get("result"), dict):
                result.update(final_msg["result"])
            result["client_elapsed_ms"] = round((time.perf_counter() - tic) * 1000.0, 2)
            result["buckets"] = num_buckets
            return result
        finally:
            retained_tensors.clear()
            sock.close()

    @staticmethod
    def swap_engines(
        engine_urls: Union[str, Sequence[str]],
        *,
        op_id: str,
        admin_api_key: Optional[str] = None,
        target_version: Optional[str] = None,
        allow_delta: bool = True,
        timeout: float = 120.0,
    ) -> List[Dict[str, Any]]:
        """Trigger Mode B online VMM hot-swap across 1 or N SGLang rollout engines."""
        urls = [engine_urls] if isinstance(engine_urls, str) else list(engine_urls)
        body: Dict[str, Any] = {"op_id": op_id, "allow_delta": bool(allow_delta)}
        if target_version is not None:
            body["target_version"] = target_version
        results = []
        for base in urls:
            t0 = time.perf_counter()
            status, resp = _http_post_json(
                f"{base.rstrip('/')}/update_weights_from_cache",
                body,
                admin_api_key=admin_api_key,
                timeout=timeout,
            )
            results.append(
                {
                    "engine_url": base,
                    "http_status": status,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "response": resp,
                }
            )
        return results

    @staticmethod
    def sleep_engines(
        engine_urls: Union[str, Sequence[str]],
        *,
        evict_weight_cache: bool = True,
        tags: Sequence[str] = ("weights", "kv_cache"),
        admin_api_key: Optional[str] = None,
        timeout: float = 120.0,
    ) -> List[Dict[str, Any]]:
        """Mode A colocated Sleep (matches ``verl`` SGLangRollout.release())."""
        urls = [engine_urls] if isinstance(engine_urls, str) else list(engine_urls)
        body = {
            "tags": list(tags),
            "evict_weight_cache": bool(evict_weight_cache),
        }
        results = []
        for base in urls:
            t0 = time.perf_counter()
            status, resp = _http_post_json(
                f"{base.rstrip('/')}/release_memory_occupation",
                body,
                admin_api_key=admin_api_key,
                timeout=timeout,
            )
            results.append(
                {
                    "engine_url": base,
                    "http_status": status,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "response": resp,
                }
            )
        return results

    def evict_unleased(
        self,
        *,
        keep_visible: bool = True,
        version: Optional[str] = None,
        socket_index: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Evict old unleased weight versions from local daemon(s) to reclaim
        GPU VMM physical pages between RL training steps."""
        indices = (
            [socket_index]
            if socket_index is not None
            else list(range(len(self.daemon_sockets)))
        )
        results = []
        for idx in indices:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(self.timeout)
            sock.connect(self.daemon_sockets[idx])
            try:
                handshake_with_daemon(sock)
                req: Dict[str, Any] = {
                    "type": "evict",
                    "protocol_version": PROTOCOL_VERSION,
                    "keep_visible": bool(keep_visible),
                }
                if version is not None:
                    req["version"] = version
                send_msg(sock, req)
                results.append(recv_msg(sock))
            finally:
                sock.close()
        return results

    @staticmethod
    def wake_engines(
        engine_urls: Union[str, Sequence[str]],
        *,
        weight_version: Optional[str] = None,
        tags: Sequence[str] = ("weights", "kv_cache"),
        admin_api_key: Optional[str] = None,
        timeout: float = 120.0,
    ) -> List[Dict[str, Any]]:
        """Mode A colocated Wake (matches ``verl`` SGLangRollout.resume())."""
        urls = [engine_urls] if isinstance(engine_urls, str) else list(engine_urls)
        body: Dict[str, Any] = {"tags": list(tags)}
        if weight_version is not None:
            body["weight_version"] = weight_version
        results = []
        for base in urls:
            t0 = time.perf_counter()
            status, resp = _http_post_json(
                f"{base.rstrip('/')}/resume_memory_occupation",
                body,
                admin_api_key=admin_api_key,
                timeout=timeout,
            )
            results.append(
                {
                    "engine_url": base,
                    "http_status": status,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "response": resp,
                }
            )
        return results
