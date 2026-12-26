r"""Exercise NIXL between two dedicated, idle workers (one GPU per host).

For AWS, use the same freshly pulled lmsysorg/sglang-nightly:dev image on
both hosts with the EFA devices and memlock settings from
docs/docs/advanced_features/pd_disaggregation.mdx. On each host set ROLE
to prefill or decode and HOST to its routable private IP.

    fi_info -p efa -t FI_EP_RDM
    export SGLANG_DISAGGREGATION_NIXL_BACKEND=LIBFABRIC FI_PROVIDER=efa
    python3 -m sglang.launch_server --model-path Qwen/Qwen2.5-1.5B-Instruct \
        --host "$HOST" --port 30000 --disaggregation-mode "$ROLE" \
        --disaggregation-transfer-backend nixl --disaggregation-enable-kv-checksum \
        --enable-metrics

Check both startup logs for "NIXL KVManager initialized with backend: LIBFABRIC".
The HTTP API identifies NIXL, but does not expose the selected provider.
Once both workers are ready, use their addresses from the test checkout.

    PREFILL_URL=http://10.0.0.1:30000 DECODE_URL=http://10.0.0.2:30000 \
        python3 -m pytest -q test/manual/kv_transfer/test_nixl_multinode.py
"""

import asyncio
import json
import os
import secrets
import sys
from collections import Counter
from urllib.parse import urlsplit

import aiohttp
import pytest
from prometheus_client.parser import text_string_to_metric_families

_TOKENS = 32
_COUNT = "sglang:kv_transfer_total_mb_count"
_SIZE = "sglang:kv_transfer_total_mb_sum"
_BUCKET = "sglang:kv_transfer_total_mb_bucket"
_FAILURES = (
    "sglang:num_bootstrap_failed_reqs_total",
    "sglang:num_transfer_failed_reqs_total",
)


async def _worker_info(session, url, role):
    async with session.get(f"{url}/server_info") as response:
        info = await response.json()
    assert info["disaggregation_mode"] == role, url
    assert info["disaggregation_transfer_backend"] == "nixl", url
    assert info["disaggregation_enable_kv_checksum"], f"Enable KV checksums on {url}"
    assert info["enable_metrics"], f"Enable metrics on {url}"
    return info


async def _metrics(session, url):
    # Labeled series can be absent until the first observation.
    totals = Counter()
    async with session.get(f"{url}/metrics") as response:
        for family in text_string_to_metric_families(await response.text()):
            for sample in family.samples:
                if sample.name in (_COUNT, _SIZE, *_FAILURES):
                    totals[sample.name] += sample.value
                elif sample.name == _BUCKET and float(sample.labels["le"]) == 1:
                    totals[_BUCKET] += sample.value
    return totals


async def _prefill(session, url, payload):
    async with session.post(f"{url}/generate", json=payload) as response:
        result = await response.json()
    assert result["meta_info"]["finish_reason"]["type"] == "length", result
    assert len(result["output_ids"]) == result["meta_info"]["completion_tokens"] == 1
    return result["output_ids"][0]


async def _decode(session, url, payload):
    async with session.post(
        f"{url}/generate", json={**payload, "stream": True}
    ) as response:
        assert response.content_type == "text/event-stream"
        final = None
        partial_tokens = 0
        async for line in response.content:
            line = line.strip()
            if not line:
                continue
            if line == b"data: [DONE]":
                assert final is not None and partial_tokens, (
                    "Expected a partial and a final decode event"
                )
                return final
            assert final is None and line.startswith(b"data: "), line
            event = json.loads(line[6:])
            assert "error" not in event, event
            assert isinstance(event["text"], str)
            assert isinstance(event["output_ids"], list) and event["output_ids"]
            meta = event["meta_info"]
            reason = meta["finish_reason"]
            if reason is None:
                assert partial_tokens < meta["completion_tokens"] < _TOKENS
                partial_tokens = meta["completion_tokens"]
            else:
                assert reason["type"] == "length", reason
                assert meta["completion_tokens"] == len(event["output_ids"]) == _TOKENS
                assert event["text"].strip()
                final = event
    pytest.fail("Decode stream ended without [DONE]")


async def _turn(session, prefill, decode, port, prompt):
    # Pair the two requests directly, so each stream has a known sender.
    payload = {
        "text": prompt,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": _TOKENS,
            "ignore_eos": True,
        },
        "bootstrap_host": urlsplit(prefill).hostname,
        "bootstrap_port": port,
        "bootstrap_room": secrets.randbelow(2**63 - 1) + 1,
    }
    async with asyncio.TaskGroup() as group:
        sent = group.create_task(_prefill(session, prefill, payload))
        received = group.create_task(_decode(session, decode, payload))
    result = received.result()
    assert result["output_ids"][0] == sent.result(), payload["bootstrap_room"]
    return result["text"]


async def _run(prefill, decode):
    assert urlsplit(prefill).hostname != urlsplit(decode).hostname, "Use separate hosts"
    async with (
        asyncio.timeout(120),
        aiohttp.ClientSession(raise_for_status=True) as session,
    ):
        sender = await _worker_info(session, prefill, "prefill")
        receiver = await _worker_info(session, decode, "decode")
        # Decode can skip checksum verification when layouts differ.
        for key in ("model_path", "tp_size", "pp_size", "page_size", "kv_cache_dtype"):
            assert sender[key] == receiver[key], key
        assert not receiver["incremental_streaming_output"]
        port = sender["disaggregation_bootstrap_port"]
        # Both prompts exceed the first (1 MiB) bucket on Qwen2.5-1.5B.
        # A zero-byte handoff must not hide behind the other request's transfer.
        prompts = [
            "Continue this sequence: " + ", ".join(map(str, range(start, 200, 2)))
            for start in (0, 1)
        ]
        before = {url: await _metrics(session, url) for url in (prefill, decode)}
        for turn in range(2):
            async with asyncio.TaskGroup() as group:
                replies = [
                    group.create_task(_turn(session, prefill, decode, port, prompt))
                    for prompt in prompts
                ]
            after = {url: await _metrics(session, url) for url in (prefill, decode)}
            for url in (prefill, decode):
                for name in _FAILURES:
                    assert after[url][name] == before[url][name], (url, name)
            # Only prefill records the transfer histogram on a successful handoff.
            old, new = before[prefill], after[prefill]
            assert new[_COUNT] - old[_COUNT] == len(prompts), (
                f"Expected one KV transfer per request on turn {turn + 1}"
            )
            assert new[_SIZE] > old[_SIZE], "No KV data transferred"
            assert _BUCKET in new and new[_BUCKET] == old[_BUCKET], (
                "Expected both KV transfers to exceed 1 MiB"
            )
            before = after
            prompts = [
                f"{prompt}\n{reply.result()}\nExplain the pattern."
                for prompt, reply in zip(prompts, replies)
            ]


def test_nixl_multinode_streaming():
    prefill = os.getenv("PREFILL_URL", "").rstrip("/")
    decode = os.getenv("DECODE_URL", "").rstrip("/")
    if not prefill or not decode:
        pytest.fail("Set PREFILL_URL and DECODE_URL to the two NIXL worker URLs")
    asyncio.run(_run(prefill, decode))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
