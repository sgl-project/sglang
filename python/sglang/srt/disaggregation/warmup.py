"""Warm and check the real KV transfer between two running PD workers."""

import argparse
import asyncio
import json
import math
import secrets
import sys
import uuid
from urllib.parse import urlsplit

import aiohttp

from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.runtime_context import derive_attn_tp_size
from sglang.srt.utils.auth import admin_auth_headers, bearer_auth_headers


def _worker_url(value):
    url = urlsplit(value)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.hostname == FAKE_BOOTSTRAP_HOST
        or url.username is not None
        or url.path not in ("", "/")
        or url.query
        or url.fragment
    ):
        raise argparse.ArgumentTypeError("expected a direct HTTP(S) worker URL")
    try:
        port = url.port
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if port == 0:
        raise argparse.ArgumentTypeError("worker port must be nonzero")
    return url.geturl().rstrip("/")


async def _worker_info(session, url, role):
    async with session.get(f"{url}/health", allow_redirects=False) as response:
        if response.status != 200:
            raise RuntimeError(f"{role} worker is not ready (HTTP {response.status})")
    async with session.get(f"{url}/server_info", allow_redirects=False) as response:
        if response.status != 200:
            raise RuntimeError(f"{role} /server_info returned HTTP {response.status}")
        info = await response.json()
    if not isinstance(info, dict) or info.get("disaggregation_mode") != role:
        raise RuntimeError(f"expected a {role} worker at {url}")
    if info.get("disaggregation_transfer_backend") != "mooncake":
        raise RuntimeError(f"{role} worker must use the Mooncake transfer backend")
    if info.get("dp_size") != 1 or info.get("attn_dp_size") != 1:
        raise RuntimeError(f"{role} worker must have one DP rank")
    return info


async def _generate(session, url, role, payload):
    async with session.post(
        f"{url}/generate", json=payload, allow_redirects=False
    ) as response:
        if response.status != 200:
            raise RuntimeError(f"{role} /generate returned HTTP {response.status}")
        metadata = {}
        async for line in response.content:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                finish = metadata.get("finish_reason")
                if (
                    not isinstance(finish, dict)
                    or finish.get("type") != "length"
                    or metadata.get("prompt_tokens") != len(payload["input_ids"])
                    or (role == "decode" and metadata.get("completion_tokens") != 1)
                ):
                    raise RuntimeError(f"{role} returned an incomplete warmup result")
                return
            event = json.loads(data)
            if not isinstance(event, dict) or event.get("error"):
                raise RuntimeError(f"{role} reported a warmup error")
            metadata = event.get("meta_info")
            if not isinstance(metadata, dict):
                raise RuntimeError(
                    f"{role} returned missing or invalid generation metadata"
                )
    raise RuntimeError(f"{role} closed the warmup stream before completion")


async def _abort(session, url, role, rid, admin_headers):
    try:
        async with session.post(
            f"{url}/abort_request",
            json={"rid": rid, "abort_all": False},
            headers=admin_headers,
            timeout=aiohttp.ClientTimeout(total=5),
            allow_redirects=False,
        ) as response:
            if response.status != 200:
                print(f"{role} abort returned HTTP {response.status}", file=sys.stderr)
    except (aiohttp.ClientError, TimeoutError) as exc:
        print(f"{role} abort failed: {exc}", file=sys.stderr)


async def warmup(prefill_url, decode_url, timeout, api_key=None, admin_api_key=None):
    """Return the probe's input length after both workers complete it."""
    headers = bearer_auth_headers(api_key)
    admin_headers = admin_auth_headers(admin_api_key)
    async with aiohttp.ClientSession(headers=headers) as session:
        workers = ((prefill_url, "prefill"), (decode_url, "decode"))
        tasks = []
        rid = f"pd-warmup-{uuid.uuid4().hex}"
        try:
            async with asyncio.timeout(timeout):
                prefill, decode = await asyncio.gather(
                    *(_worker_info(session, url, role) for url, role in workers)
                )
                page_size = prefill.get("page_size")
                cp_size = prefill.get("attn_cp_size")
                bootstrap_port = prefill.get("disaggregation_bootstrap_port")
                if (
                    not isinstance(page_size, int)
                    or page_size < 1
                    or not isinstance(cp_size, int)
                    or cp_size < 1
                    or not isinstance(bootstrap_port, int)
                    or not 1 <= bootstrap_port <= 65535
                ):
                    raise RuntimeError(
                        "prefill reported an invalid KV or bootstrap layout"
                    )
                decode_dcp_size = decode.get("dcp_size", 1)
                if type(decode_dcp_size) is not int or decode_dcp_size < 1:
                    raise RuntimeError("decode reported an invalid DCP size")
                kv_sharding = prefill.get("enable_kv_cache_sharding", False)
                if type(kv_sharding) is not bool:
                    raise RuntimeError("prefill reported an invalid KV-sharding flag")
                prefill_attention_backend = prefill.get(
                    "prefill_attention_backend"
                ) or prefill.get("attention_backend")
                if kv_sharding and cp_size == 1 and prefill_attention_backend is None:
                    raise RuntimeError(
                        "prefill did not report the attention backend needed to size "
                        "the KV-sharded warmup"
                    )
                kv_shard_size = 1
                if (
                    kv_sharding
                    and cp_size == 1
                    and prefill_attention_backend == "trtllm_mla"
                ):
                    # Plain-TP MLA stripes logical pages across attention TP.
                    # Other supported shard layouts already have their width
                    # covered by the CP factor below.
                    tp_size = prefill.get("tp_size")
                    attn_dp_size = prefill.get("attn_dp_size", 1)
                    if type(tp_size) is not int or type(attn_dp_size) is not int:
                        raise RuntimeError(
                            "prefill reported an invalid topology for KV-sharded warmup"
                        )
                    kv_shard_size = derive_attn_tp_size(
                        tp_size=tp_size,
                        attn_cp_size=cp_size,
                        attn_dp_size=attn_dp_size,
                    )
                    if kv_shard_size < 1:
                        raise RuntimeError(
                            "prefill reported an invalid attention TP size for "
                            "KV-sharded warmup"
                        )
                # CP ranks own contiguous page ranges. Give each range enough
                # tokens to exercise every source shard and decode DCP rank.
                input_tokens = cp_size * math.lcm(
                    page_size * kv_shard_size, decode_dcp_size
                )
                payload = {
                    "rid": rid,
                    "input_ids": [10] * input_tokens,
                    "cache_salt": rid,
                    "bootstrap_host": urlsplit(prefill_url).hostname,
                    "bootstrap_port": bootstrap_port,
                    "bootstrap_room": secrets.randbits(62),
                    "sampling_params": {
                        "max_new_tokens": 1,
                        "temperature": 0,
                        "ignore_eos": True,
                    },
                    "stream": True,
                    "log_metrics": False,
                }
                tasks = [
                    asyncio.create_task(_generate(session, url, role, payload))
                    for url, role in workers
                ]
                await asyncio.gather(*tasks)
                return input_tokens
        except (Exception, asyncio.CancelledError):
            if tasks:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                await asyncio.gather(
                    *(
                        _abort(session, url, role, rid, admin_headers)
                        for url, role in workers
                    )
                )
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefill-url", required=True, type=_worker_url)
    parser.add_argument("--decode-url", required=True, type=_worker_url)
    parser.add_argument("--timeout", type=float, default=30, help="Deadline in seconds")
    parser.add_argument("--api-key", help="Shared worker API key, if configured")
    parser.add_argument(
        "--admin-api-key",
        help="Worker key for aborts, defaults to SGLANG_ADMIN_API_KEY",
    )
    args = parser.parse_args()
    if args.prefill_url == args.decode_url:
        parser.error("prefill and decode URLs must be distinct")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive number of seconds")
    try:
        tokens = asyncio.run(
            warmup(
                args.prefill_url,
                args.decode_url,
                args.timeout,
                args.api_key,
                args.admin_api_key,
            )
        )
    except TimeoutError:
        parser.exit(1, f"PD warmup timed out after {args.timeout:g} seconds\n")
    except (aiohttp.ClientError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"PD warmup failed: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "PD warmup interrupted\n")
    print(f"PD warmup completed with {tokens} input tokens")


if __name__ == "__main__":
    main()
