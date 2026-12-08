"""Drop-in RL trainer client for SGLang Weight Cache VMM hot-swap.

Designed for direct integration with RL post-training frameworks such as
**verl** (``SGLangRollout`` / ``get_named_tensor_buckets``), **Slime**, and
**NeMo-RL**:

- Connects via ``daemon_loader._connect()`` (verifying Unix socket type, same
  UID ownership, and protocol handshake before sending CUDA IPC handles).
- Streams trainer weights over CUDA IPC directly into one or more local Weight
  Cache Daemons' pinned VMM physical pages (``direct_vmm=True``,
  ``zero_copy_ipc=True``) concurrently across TP/PP ranks.
- Triggers Mode B online hot-swap (``POST /update_weights_from_cache``) pinned
  to a single published version across 1 or N rollout engines sharing VMM pages.
- Drives Mode A colocated Sleep/Wake (``release_memory_occupation`` /
  ``resume_memory_occupation``) and safe ``evict_unleased(keep_visible=True)``.
"""

from __future__ import annotations

import concurrent.futures
import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch

from .daemon_loader import _connect as _connect_verified_daemon
from .protocol import PROTOCOL_VERSION, recv_msg, send_msg


def _http_post_json(
    url: str,
    body: Dict[str, Any],
    *,
    admin_api_key: Optional[str] = None,
    timeout: float = 120.0,
) -> Tuple[Optional[int], Dict[str, Any], Optional[str]]:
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
            parsed = json.loads(raw) if raw else {}
            if not isinstance(parsed, dict):
                parsed = {}
            return resp.status, parsed, None
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else {}
            if not isinstance(parsed, dict):
                parsed = {"raw": raw}
        except Exception:
            parsed = {"raw": raw}
        return exc.code, parsed, f"HTTP {exc.code}"
    except Exception as exc:
        return None, {}, f"{type(exc).__name__}: {exc}"


def _connect_daemon_or_raise(sock_path: str, timeout: float):
    sock = _connect_verified_daemon(sock_path)
    if sock is None:
        raise RuntimeError(
            f"[WeightCacheRLClient] daemon socket not found: {sock_path}"
        )
    sock.settimeout(timeout)
    return sock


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

    def _sync_single_socket(
        self,
        sock_path: str,
        buckets_iter: Iterable[List[Tuple[str, torch.Tensor]]],
        *,
        op_id: str,
        expected_keys: Optional[Sequence[str]],
        parent_version: Optional[str],
        role: str,
        direct_vmm: bool,
        zero_copy_ipc: bool,
    ) -> Dict[str, Any]:
        from sglang.srt.utils import MultiprocessingSerializer
        from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

        patched_cuda_ipc = False
        tic = time.perf_counter()
        sock = _connect_daemon_or_raise(sock_path, self.timeout)
        all_keys: List[str] = []
        retained_tensors: List[torch.Tensor] = []
        num_buckets = 0
        sent_any_bucket = False
        try:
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

            for bid, batch in enumerate(buckets_iter):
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
                sent_any_bucket = True
                if not zero_copy_ipc:
                    ack = recv_msg(sock)
                    if ack.get("type") != "bucket_ack":
                        raise RuntimeError(
                            f"unexpected response to bucket {bid}: {ack}"
                        )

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
        except BaseException:
            # Under zero_copy_ipc=True, notify the daemon to abort and wait for
            # its synchronized error frame BEFORE releasing retained_tensors!
            if zero_copy_ipc and sent_any_bucket:
                try:
                    send_msg(
                        sock,
                        {
                            "type": "abort",
                            "protocol_version": PROTOCOL_VERSION,
                            "op_id": op_id,
                        },
                    )
                    while True:
                        msg = recv_msg(sock)
                        if msg.get("type") != "bucket_ack":
                            break
                except Exception:
                    pass
            raise
        finally:
            retained_tensors.clear()
            sock.close()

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
        socket_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Stream trainer weights over CUDA IPC into local Weight Cache Daemon(s).

        For a single target socket, iterates ``named_tensors_or_buckets`` lazily
        so ring-buffer trainers reusing a single staging tensor across buckets
        with ``zero_copy_ipc=False`` never overwrite earlier buckets before send.
        """

        clone_for_batching = not zero_copy_ipc

        def _lazy_buckets() -> Iterable[List[Tuple[str, torch.Tensor]]]:
            if pre_bucketed:
                for batch in named_tensors_or_buckets:
                    if batch:
                        if clone_for_batching and len(self.daemon_sockets) > 1 and socket_index is None:
                            yield [(n, t.detach().clone()) for n, t in batch]
                        else:
                            yield list(batch)
                return
            cur: List[Tuple[str, torch.Tensor]] = []
            cur_bytes = 0
            for name, tensor in named_tensors_or_buckets:
                t_bytes = int(tensor.numel()) * int(tensor.element_size())
                t_item = tensor.detach().clone() if clone_for_batching else tensor.detach()
                if cur and cur_bytes + t_bytes > bucket_bytes:
                    yield cur
                    cur = []
                    cur_bytes = 0
                cur.append((name, t_item))
                cur_bytes += t_bytes
            if cur:
                yield cur

        if socket_index is not None:
            return self._sync_single_socket(
                self.daemon_sockets[socket_index],
                _lazy_buckets(),
                op_id=op_id,
                expected_keys=expected_keys,
                parent_version=parent_version,
                role=role,
                direct_vmm=direct_vmm,
                zero_copy_ipc=zero_copy_ipc,
            )

        if len(self.daemon_sockets) == 1:
            return self._sync_single_socket(
                self.daemon_sockets[0],
                _lazy_buckets(),
                op_id=op_id,
                expected_keys=expected_keys,
                parent_version=parent_version,
                role=role,
                direct_vmm=direct_vmm,
                zero_copy_ipc=zero_copy_ipc,
            )

        # Multi-rank local daemon fan-out: open all verified sockets and stream
        # ONE bucket at a time across all sockets (bounds client extra HBM to
        # 1 bucket instead of cloning the full model before sending).
        from sglang.srt.utils import MultiprocessingSerializer
        from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

        patched_cuda_ipc = False
        tic = time.perf_counter()
        socks = [_connect_daemon_or_raise(sp, self.timeout) for sp in self.daemon_sockets]
        all_keys: List[str] = []
        retained_tensors: List[torch.Tensor] = []
        num_buckets = 0
        sent_any_bucket = False
        try:
            init_req = {
                "type": "ingest_stream",
                "protocol_version": PROTOCOL_VERSION,
                "op_id": op_id,
                "parent_version": parent_version,
                "role": role,
                "direct_vmm": bool(direct_vmm),
                "zero_copy_ipc": bool(zero_copy_ipc),
            }
            for s in socks:
                send_msg(s, init_req)
            for idx, s in enumerate(socks):
                ready = recv_msg(s)
                if ready.get("status") != "ready":
                    raise RuntimeError(
                        f"daemon[{idx}] rejected ingest_stream: {ready}"
                    )

            for bid, batch in enumerate(_lazy_buckets()):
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
                frame = {
                    "type": "bucket",
                    "protocol_version": PROTOCOL_VERSION,
                    "bucket_id": bid,
                    "weights": payload,
                }
                for s in socks:
                    send_msg(s, frame)
                sent_any_bucket = True
                if not zero_copy_ipc:
                    for idx, s in enumerate(socks):
                        ack = recv_msg(s)
                        if ack.get("type") != "bucket_ack":
                            raise RuntimeError(
                                f"daemon[{idx}] unexpected response to bucket {bid}: {ack}"
                            )

            eos_keys = list(expected_keys) if expected_keys is not None else all_keys
            eos_frame = {
                "type": "end_of_stream",
                "protocol_version": PROTOCOL_VERSION,
                "bucket_id": num_buckets,
                "expected_keys": eos_keys,
            }
            for s in socks:
                send_msg(s, eos_frame)

            def _await_final(s):
                while True:
                    msg = recv_msg(s)
                    if msg.get("type") == "bucket_ack":
                        continue
                    if msg.get("status") != "ok":
                        raise RuntimeError(f"daemon ingest_stream failed: {msg}")
                    res = dict(msg)
                    if isinstance(msg.get("result"), dict):
                        res.update(msg["result"])
                    return res

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(socks)) as ex:
                rank_results = list(ex.map(_await_final, socks))

            versions = {r.get("version") for r in rank_results}
            if len(versions) != 1:
                raise RuntimeError(
                    f"multi-rank sync_weights version divergence across sockets: {versions}"
                )
            merged = dict(rank_results[0])
            merged["client_elapsed_ms"] = round((time.perf_counter() - tic) * 1000.0, 2)
            merged["buckets"] = num_buckets
            merged["per_socket"] = rank_results
            return merged
        except BaseException:
            if zero_copy_ipc and sent_any_bucket:
                for s in socks:
                    try:
                        send_msg(
                            s,
                            {
                                "type": "abort",
                                "protocol_version": PROTOCOL_VERSION,
                                "op_id": op_id,
                            },
                        )
                        while True:
                            msg = recv_msg(s)
                            if msg.get("type") != "bucket_ack":
                                break
                    except Exception:
                        pass
            raise
        finally:
            retained_tensors.clear()
            for s in socks:
                try:
                    s.close()
                except OSError:
                    pass

    def evict_unleased(
        self,
        *,
        keep_visible: bool = True,
        skip_leased: bool = True,
        version: Optional[str] = None,
        socket_index: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Evict old unleased weight versions from verified local daemon(s) to
        reclaim GPU VMM physical pages between RL training steps."""
        indices = (
            [socket_index]
            if socket_index is not None
            else list(range(len(self.daemon_sockets)))
        )
        results = []
        for idx in indices:
            sock = _connect_daemon_or_raise(self.daemon_sockets[idx], self.timeout)
            try:
                req: Dict[str, Any] = {
                    "type": "evict",
                    "protocol_version": PROTOCOL_VERSION,
                    "keep_visible": bool(keep_visible),
                    "skip_leased": bool(skip_leased),
                }
                if version is not None:
                    req["version"] = version
                send_msg(sock, req)
                results.append(recv_msg(sock))
            finally:
                sock.close()
        return results

    @staticmethod
    def swap_engines(
        engine_urls: Union[str, Sequence[str]],
        *,
        op_id: str,
        admin_api_key: Optional[str] = None,
        target_version: Optional[str] = None,
        allow_delta: bool = True,
        timeout: float = 120.0,
        raise_on_error: bool = False,
    ) -> List[Dict[str, Any]]:
        """Trigger Mode B online VMM hot-swap across 1 or N SGLang rollout engines.

        Requires an explicit ``target_version`` when swapping more than one
        engine so concurrent publishes cannot land replicas on different versions.
        """
        urls = [engine_urls] if isinstance(engine_urls, str) else list(engine_urls)
        if len(urls) > 1 and not target_version:
            raise ValueError(
                "swap_engines requires explicit target_version when targeting "
                "multiple engines to prevent cross-replica version skew"
            )
        body: Dict[str, Any] = {"op_id": op_id, "allow_delta": bool(allow_delta)}
        if target_version is not None:
            body["target_version"] = target_version
        results = []
        for base in urls:
            t0 = time.perf_counter()
            status, resp, err = _http_post_json(
                f"{base.rstrip('/')}/update_weights_from_cache",
                body,
                admin_api_key=admin_api_key,
                timeout=timeout,
            )
            ok = status == 200 and bool(resp.get("success", True))
            results.append(
                {
                    "engine_url": base,
                    "ok": ok,
                    "http_status": status,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "response": resp,
                    "error": err,
                }
            )
        if raise_on_error and not all(r["ok"] for r in results):
            failed = [r for r in results if not r["ok"]]
            raise RuntimeError(f"swap_engines failed on {len(failed)}/{len(results)}: {failed}")
        return results

    @staticmethod
    def sleep_engines(
        engine_urls: Union[str, Sequence[str]],
        *,
        evict_weight_cache: bool = True,
        tags: Sequence[str] = ("weights", "kv_cache"),
        admin_api_key: Optional[str] = None,
        timeout: float = 120.0,
        raise_on_error: bool = False,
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
            status, resp, err = _http_post_json(
                f"{base.rstrip('/')}/release_memory_occupation",
                body,
                admin_api_key=admin_api_key,
                timeout=timeout,
            )
            ok = status == 200 and bool(resp.get("success", True))
            results.append(
                {
                    "engine_url": base,
                    "ok": ok,
                    "http_status": status,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "response": resp,
                    "error": err,
                }
            )
        if raise_on_error and not all(r["ok"] for r in results):
            failed = [r for r in results if not r["ok"]]
            raise RuntimeError(f"sleep_engines failed on {len(failed)}/{len(results)}: {failed}")
        return results

    @staticmethod
    def wake_engines(
        engine_urls: Union[str, Sequence[str]],
        *,
        weight_version: Optional[str] = None,
        tags: Sequence[str] = ("weights", "kv_cache"),
        admin_api_key: Optional[str] = None,
        timeout: float = 120.0,
        raise_on_error: bool = False,
    ) -> List[Dict[str, Any]]:
        """Mode A colocated Wake (matches ``verl`` SGLangRollout.resume())."""
        urls = [engine_urls] if isinstance(engine_urls, str) else list(engine_urls)
        if len(urls) > 1 and not weight_version:
            raise ValueError(
                "wake_engines requires explicit weight_version when targeting "
                "multiple engines to prevent cross-replica version skew"
            )
        body: Dict[str, Any] = {"tags": list(tags)}
        if weight_version is not None:
            body["weight_version"] = weight_version
        results = []
        for base in urls:
            t0 = time.perf_counter()
            status, resp, err = _http_post_json(
                f"{base.rstrip('/')}/resume_memory_occupation",
                body,
                admin_api_key=admin_api_key,
                timeout=timeout,
            )
            ok = status == 200 and bool(resp.get("success", True))
            results.append(
                {
                    "engine_url": base,
                    "ok": ok,
                    "http_status": status,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "response": resp,
                    "error": err,
                }
            )
        if raise_on_error and not all(r["ok"] for r in results):
            failed = [r for r in results if not r["ok"]]
            raise RuntimeError(f"wake_engines failed on {len(failed)}/{len(results)}: {failed}")
        return results
