# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/6366efc67b0aedd2c1721c14385370e50b297fb3/benchmarks/backend_request_func.py

"""Request records, per-backend request functions and server calls of the traffic benchmark."""

import argparse
import contextlib
import contextvars
import json
import os
import sys
import time
import traceback
import uuid
import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import aiohttp
import meteorjson
import requests
from tqdm.asyncio import tqdm

from sglang.benchmark.utils import parse_custom_headers
from sglang.srt.constants import ROUTING_KEY_HEADER
from sglang.srt.environ import envs
from sglang.srt.utils.auth import admin_auth_headers

if TYPE_CHECKING:
    from sglang.benchmark.traffic_args import TrafficArgs


# Set only by the deprecated set_global_args.
_global_args = None


def args_or_global(args: Optional["TrafficArgs"]) -> "TrafficArgs":
    """The options a caller passed, else those of the deprecated
    set_global_args, else the defaults."""
    if args is not None:
        return args
    # Imported here: traffic_args imports this module for its backend list.
    from sglang.benchmark.traffic_args import TrafficArgs

    if _global_args is None:
        return TrafficArgs()
    return TrafficArgs.from_namespace(_global_args)


def set_global_args(args_: argparse.Namespace):
    warnings.warn(
        "set_global_args is deprecated and will be removed in a future release; "
        "pass a TrafficArgs as benchmark(args=...) or RequestFuncInput(args=...).",
        FutureWarning,
        stacklevel=2,
    )
    global _global_args
    _global_args = args_


def _new_bench_client_session(**kwargs) -> aiohttp.ClientSession:
    # When the pressure is big, the read buffer could be full before aio thread read
    # the content. We increase the read_bufsize from 64K to 10M.
    # Define constants for timeout and buffer size for clarity and maintainability
    BENCH_AIOHTTP_TIMEOUT_SECONDS = 6 * 60 * 60  # 6 hours
    BENCH_AIOHTTP_READ_BUFSIZE_BYTES = 10 * 1024**2  # 10 MB

    aiohttp_timeout = aiohttp.ClientTimeout(total=BENCH_AIOHTTP_TIMEOUT_SECONDS)
    return aiohttp.ClientSession(
        timeout=aiohttp_timeout, read_bufsize=BENCH_AIOHTTP_READ_BUFSIZE_BYTES, **kwargs
    )


# The session that benchmark() shares across its requests.
_SHARED_BENCH_SESSION: contextvars.ContextVar[Optional[aiohttp.ClientSession]] = (
    contextvars.ContextVar("_SHARED_BENCH_SESSION", default=None)
)


@contextlib.asynccontextmanager
async def _create_bench_client_session():
    """Yield the session of the running benchmark, or a new one outside it.

    A new session per request opens a new connection per request, and that
    connection setup is counted in the request's TTFT.
    """
    shared = _SHARED_BENCH_SESSION.get()
    if shared is not None:
        yield shared
        return
    async with _new_bench_client_session() as session:
        yield session


@contextlib.asynccontextmanager
async def shared_bench_client_session():
    """Share one client session between all requests sent inside this context."""
    # limit=0: max_concurrency, not the connector, bounds the open requests.
    # keepalive_timeout: below the default 5 s of SGLANG_TIMEOUT_KEEP_ALIVE, so a
    # request does not reuse a connection that the server is closing.
    # DummyCookieJar: requests stay independent, as with one session each.
    async with _new_bench_client_session(
        connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=4),
        cookie_jar=aiohttp.DummyCookieJar(),
    ) as session:
        token = _SHARED_BENCH_SESSION.set(session)
        try:
            yield session
        finally:
            _SHARED_BENCH_SESSION.reset(token)


@dataclass
class RequestFuncInput:
    prompt: Union[str, List[str], List[Dict[str, str]]]
    api_url: str
    prompt_len: int
    output_len: int
    model: str
    lora_name: str
    image_data: Optional[List[str]]
    extra_request_body: Dict[str, Any]
    timestamp: Optional[float] = None
    routing_key: Optional[str] = None
    # Not in the repr: --print-requests prints each input.
    args: Optional["TrafficArgs"] = field(default=None, repr=False)


@dataclass
class RequestFuncOutput:
    generated_text: str = ""
    success: bool = False
    latency: float = 0.0
    ttft: float = 0.0  # Time to first token
    tpot: Optional[float] = None  # Time per output token
    itl: List[float] = field(default_factory=list)  # List of inter-token latencies
    text_chunks: List[Union[str, Tuple[str, ...]]] = field(default_factory=list)
    prompt_len: int = 0
    error: str = ""
    output_len: int = 0
    start_time: float = 0.0
    cached_tokens: int = 0
    cached_tokens_details: Optional[Dict[str, Any]] = None
    spec_accept_length: float = 0.0
    spec_cap_length: float = 0.0
    spec_block_accept_length: float = 0.0
    spec_cap_lens_histogram: List[int] = field(default_factory=list)
    # Defaults to True so direct callers (e.g. lora_bench) keep treating
    # output_len as authoritative; init_new() resets it to False until the
    # server explicitly reports completion_tokens.
    output_len_reported: bool = True
    # Additional generated text segments (e.g. n > 1 extra choices and
    # tool-call names/arguments) kept separate from generated_text so
    # multi-turn replay is unchanged while fallback retokenization encodes
    # each segment independently.
    extra_generated_texts: List[str] = field(default_factory=list)

    @staticmethod
    def init_new(request_func_input: RequestFuncInput):
        output = RequestFuncOutput()
        output.prompt_len = request_func_input.prompt_len
        output.output_len_reported = False
        return output


def get_auth_headers() -> Dict[str, str]:
    openai_api_key = os.environ.get("OPENAI_API_KEY")
    if openai_api_key:
        return {"Authorization": f"Bearer {openai_api_key}"}
    else:
        api_key = os.environ.get("API_KEY")
        if api_key:
            return {"Authorization": f"{api_key}"}
        return {}


def get_server_info(base_url: str, timeout: Optional[float] = None) -> dict:
    """The server's /server_info, requested with the benchmark's API key headers."""
    response = requests.get(
        base_url + "/server_info", headers=get_auth_headers(), timeout=timeout
    )
    response.raise_for_status()
    return response.json()


def server_accept_length(server_info: dict) -> Optional[float]:
    """Mean speculative accept length over the ranks that report one; behind a PD
    router, over its decode workers', where speculative decoding runs."""
    workers = server_info["decode"] if "decode" in server_info else [server_info]
    lengths = [
        state["avg_spec_accept_length"]
        for worker in workers
        for state in worker.get("internal_states") or []
        if state.get("avg_spec_accept_length") is not None
    ]
    return sum(lengths) / len(lengths) if lengths else None


def get_request_headers(args: "TrafficArgs") -> Dict[str, str]:
    headers = get_auth_headers()
    if h := args.header:
        headers.update(parse_custom_headers(h))
    return headers


def _combine_openai_chat_content(message: Dict[str, Any]) -> str:
    # Most OpenAI-compatible servers use ``reasoning_content``. vLLM's Kimi
    # parser instead streams its reasoning in ``reasoning``. Prefer the
    # standard field when both are present to avoid counting the same tokens
    # twice on servers that expose aliases.
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    return reasoning + (message.get("content") or "")


def _collect_openai_tool_call_texts(
    message: Dict[str, Any],
    choice_idx: int,
    tool_names: Dict[Tuple[int, int], List[str]],
    tool_args: Dict[Tuple[int, int], List[str]],
) -> List[str]:
    """Collect generated tool-call names/arguments without mutating generated_text."""
    frame_parts: List[str] = []
    for pos, tool_call in enumerate(message.get("tool_calls") or ()):
        if not isinstance(tool_call, dict):
            continue
        func = tool_call.get("function")
        if not isinstance(func, dict):
            continue
        tool_idx = tool_call.get("index")
        key = (choice_idx, pos if tool_idx is None else tool_idx)
        name = func.get("name")
        if isinstance(name, str) and name:
            tool_names.setdefault(key, []).append(name)
            frame_parts.append(name)
        arguments = func.get("arguments")
        if isinstance(arguments, str):
            if arguments:
                tool_args.setdefault(key, []).append(arguments)
                frame_parts.append(arguments)
        elif arguments is not None:
            serialized = json.dumps(arguments, ensure_ascii=False)
            if serialized:
                tool_args.setdefault(key, []).append(serialized)
                frame_parts.append(serialized)
    return frame_parts


def _finalize_generated_texts(
    choice_chunks: Dict[int, List[str]],
    output: RequestFuncOutput,
    tool_names: Optional[Dict[Tuple[int, int], List[str]]] = None,
    tool_args: Optional[Dict[Tuple[int, int], List[str]]] = None,
) -> None:
    """Populate generated_text from choice 0 and keep extra segments separate."""
    output.generated_text = "".join(choice_chunks.get(0, ()))
    extras: List[str] = []
    for key, parts in sorted(choice_chunks.items()):
        if key == 0:
            continue
        joined = "".join(parts)
        if joined:
            extras.append(joined)
    if tool_names or tool_args:
        all_keys = sorted(set(tool_names or ()) | set(tool_args or ()))
        for key in all_keys:
            name_str = "".join((tool_names or {}).get(key, ()))
            if name_str:
                extras.append(name_str)
            args_str = "".join((tool_args or {}).get(key, ()))
            if args_str:
                extras.append(args_str)
    output.extra_generated_texts = extras


def wait_for_endpoint(url: str, timeout_sec: int = 60) -> bool:
    """Wait for the server to become ready by polling the given URL."""
    print(f"Waiting up to {timeout_sec}s for {url} to become ready...")
    start_time = time.perf_counter()
    headers = get_auth_headers()
    while True:
        try:
            response = requests.get(url, headers=headers, timeout=5)
            if response.status_code == 200:
                elapsed = time.perf_counter() - start_time
                print(f"Server ready in {elapsed:.1f}s.")
                return True
        except requests.exceptions.RequestException:
            pass
        elapsed = time.perf_counter() - start_time
        if elapsed >= timeout_sec:
            print(f"Server did not become ready within {timeout_sec}s timeout.")
            return False
        time.sleep(1)


async def _stream_payloads(response: aiohttp.ClientResponse, prefix: bytes = b"data: "):
    """Each non-empty line of a streamed response body, without its SSE prefix."""
    async for line in response.content:
        line = line.strip()
        if line:
            yield line[len(prefix) :] if line.startswith(prefix) else line


class _TokenTimer:
    """Fills a streamed request's TTFT and inter-token latencies from the arrival
    times of the chunks its caller records."""

    def __init__(self, output: RequestFuncOutput, start: float):
        self.output = output
        self.start = start
        self.last_time = start

    def record(
        self,
        num_tokens: int = 1,
        text_chunk: Optional[Union[str, Tuple[str, ...]]] = None,
    ) -> None:
        """A chunk carrying num_tokens new tokens arrived now.

        The first chunk sets the TTFT. A later one splits the gap since the last
        recorded chunk evenly over its tokens, is skipped when it has none, and
        keeps text_chunk, if given, in text_chunks.
        """
        now = time.perf_counter()
        if self.output.ttft == 0.0:
            self.output.ttft = now - self.start
        elif num_tokens == 0:
            return
        else:
            if text_chunk is not None:
                self.output.text_chunks.append(text_chunk)
            gap = (now - self.last_time) / num_tokens
            self.output.itl.extend([gap] * num_tokens)
        self.last_time = now


# trt llm does not support ignore_eos
# https://github.com/triton-inference-server/tensorrtllm_backend/issues/505
async def async_request_trt_llm(
    request_func_input: RequestFuncInput,
    pbar: Optional[tqdm] = None,
) -> RequestFuncOutput:
    args = args_or_global(request_func_input.args)
    api_url = request_func_input.api_url
    assert api_url.endswith("generate_stream")

    async with _create_bench_client_session() as session:
        payload = {
            "accumulate_tokens": True,
            "text_input": request_func_input.prompt,
            "temperature": 0.000001,
            "top_p": 1.0,
            "max_tokens": request_func_input.output_len,
            "stream": True,
            "min_length": request_func_input.output_len,
            "end_id": 1048576,
            **request_func_input.extra_request_body,
        }
        if args.disable_ignore_eos:
            del payload["min_length"]
            del payload["end_id"]
        output = RequestFuncOutput.init_new(request_func_input)

        st = time.perf_counter()
        timer = _TokenTimer(output, st)
        try:
            async with session.post(url=api_url, json=payload) as response:
                if response.status == 200:
                    async for payload_bytes in _stream_payloads(response, b"data:"):
                        data = json.loads(payload_bytes)
                        output.generated_text += data["text_output"]
                        timer.record()

                    output.latency = timer.last_time - st
                    output.success = True
                    output.output_len = request_func_input.output_len

                else:
                    output.error = (
                        (response.reason or "") + ": " + (await response.text())
                    )
                    output.success = False
        except Exception:
            output.success = False
            exc_info = sys.exc_info()
            output.error = "".join(traceback.format_exception(*exc_info))

        if pbar:
            pbar.update(1)
        return output


def _extract_cache_from_sglext(data, output):
    """Extract cache hit details from sglext in OAI-compatible responses."""
    sglext = data.get("sglext") or {}
    details = sglext.get("cached_tokens_details")
    if details:
        output.cached_tokens = (
            (details.get("device") or 0)
            + (details.get("host") or 0)
            + (details.get("storage") or 0)
        )
        output.cached_tokens_details = details


def _record_server_prompt_len(data, output):
    """Take the prompt length from the server, the only side that knows it.

    ``RequestFuncOutput.prompt_len`` is seeded from the dataset row by
    ``RequestFuncOutput.init_new``. That is correct for a single-turn row, where
    one row is one request. A multi-turn row is instead replayed as one request
    per round, and every round's output inherits the row's single value -- so
    summing ``prompt_len`` across outputs counts one number once per round
    rather than adding up each request's own prompt.

    Two consumers divide by that sum: the ``--cache-report`` hit rate, and
    ``input_lens`` in the JSON output.

    The server reports the real figure as ``usage.prompt_tokens`` on the
    OpenAI-compatible routes and ``meta_info.prompt_tokens`` on the native one.
    It is the same quantity for a single-turn row, so preferring it needs no
    per-dataset branch, and leaving the seeded value in place when the server
    reports nothing keeps behaviour unchanged for any backend that does not.
    """
    reported = data.get("usage") or data.get("meta_info") or {}
    prompt_tokens = reported.get("prompt_tokens")
    if prompt_tokens:
        output.prompt_len = prompt_tokens


def _record_server_output_len(
    completion_tokens: Optional[int], output: RequestFuncOutput, fallback: int
) -> int:
    if completion_tokens is not None:
        output.output_len_reported = True
        return completion_tokens
    return fallback


class _StreamingUsageTracker:
    """Tracks reported completion_tokens across OpenAI streaming chunks.

    With ``continuous_usage_stats=true`` and ``n > 1``, each choice chunk
    reports that choice's cumulative ``completion_tokens``, whereas a final
    ``choices=[]`` frame (when ``include_usage=true``) reports the aggregate
    total across all choices.
    """

    def __init__(self, output: RequestFuncOutput, fallback: int):
        self.output = output
        self.fallback = fallback
        self._per_choice: Dict[int, int] = {}
        self._aggregate: Optional[int] = None

    def record(self, data: Dict[str, Any], choices: List[Dict[str, Any]]) -> int:
        completion_tokens = (data.get("usage") or {}).get("completion_tokens")
        if completion_tokens is None:
            return self.output_len
        self.output.output_len_reported = True
        if len(choices) == 1:
            choice_idx = choices[0].get("index")
            self._per_choice[0 if choice_idx is None else choice_idx] = (
                completion_tokens
            )
            self._aggregate = None
        else:
            self._aggregate = completion_tokens
        return self.output_len

    @property
    def output_len(self) -> int:
        if self._aggregate is not None:
            return self._aggregate
        if self._per_choice:
            return sum(self._per_choice.values())
        return self.fallback


def _expected_echo_prefix(payload: Dict[str, Any], choice_index: int) -> str:
    prompt = payload.get("prompt")
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list) and prompt and isinstance(prompt[0], str):
        n = payload.get("n") or 1
        prompt_idx = choice_index // n if isinstance(n, int) and n > 0 else 0
        return prompt[prompt_idx] if prompt_idx < len(prompt) else ""
    return ""


def _strip_echo_prefix(
    text: str,
    payload: Dict[str, Any],
    choice_index: int,
    remaining_echo: Dict[int, str],
) -> str:
    """Strip the echoed prompt prefix per choice when ``echo=true``."""
    if not text or not payload.get("echo"):
        return text
    if choice_index not in remaining_echo:
        remaining_echo[choice_index] = _expected_echo_prefix(payload, choice_index)
    remaining = remaining_echo[choice_index]
    if not remaining:
        return text
    if text.startswith(remaining):
        remaining_echo[choice_index] = ""
        return text[len(remaining) :]
    if remaining.startswith(text):
        remaining_echo[choice_index] = remaining[len(text) :]
        return ""
    remaining_echo[choice_index] = ""
    return text


# set ignore_eos True by default
async def async_request_openai_completions(
    request_func_input: RequestFuncInput,
    pbar: Optional[tqdm] = None,
) -> RequestFuncOutput:
    args = args_or_global(request_func_input.args)
    api_url = request_func_input.api_url
    assert api_url.endswith("completions"), (
        "OpenAI Completions API URL must end with 'completions'."
    )

    prompt = request_func_input.prompt

    async with _create_bench_client_session() as session:
        # Build payload with defaults that can be overridden by extra_request_body
        payload = {
            "model": request_func_input.model,
            "prompt": prompt,
            "best_of": 1,
            "max_tokens": request_func_input.output_len,
            "stream": not args.disable_stream,
        }

        # Add temperature default only if not specified in extra_request_body
        if "temperature" not in request_func_input.extra_request_body:
            payload["temperature"] = 0.0

        # Add ignore_eos default only if not specified in extra_request_body
        if "ignore_eos" not in request_func_input.extra_request_body:
            payload["ignore_eos"] = not args.disable_ignore_eos

        if args.return_logprob and args.top_logprobs_num > 0:
            payload["logprobs"] = args.top_logprobs_num

        # Merge in extra parameters - these will override defaults if present
        payload.update(request_func_input.extra_request_body)

        # hack to accommodate different LoRA conventions between SGLang and vLLM.
        if request_func_input.lora_name:
            payload["model"] = request_func_input.lora_name
            payload["lora_path"] = request_func_input.lora_name

        if request_func_input.image_data:
            payload.update({"image_data": request_func_input.image_data})

        headers = get_request_headers(args)
        if request_func_input.routing_key:
            headers[ROUTING_KEY_HEADER] = request_func_input.routing_key

        output = RequestFuncOutput.init_new(request_func_input)

        generated_chunks: Dict[int, List[str]] = {}
        output_len = request_func_input.output_len
        usage_tracker = _StreamingUsageTracker(output, output_len)
        remaining_echo: Dict[int, str] = {}
        st = time.perf_counter()
        output.start_time = st
        timer = _TokenTimer(output, st)
        try:
            async with session.post(
                url=api_url, json=payload, headers=headers
            ) as response:
                if response.status == 200:
                    received_frame = False
                    async for payload_bytes in _stream_payloads(response):
                        latency = time.perf_counter() - st
                        if payload_bytes == b"[DONE]":
                            continue
                        data = json.loads(payload_bytes)
                        _record_server_prompt_len(data, output)

                        if args.cache_report:
                            _extract_cache_from_sglext(data, output)

                        if data.get("error"):
                            raise RuntimeError(
                                f"Error in streaming response: {data['error']}"
                            )

                        choices = data.get("choices") or []
                        if choices:
                            if not all(
                                isinstance(choice, dict) and "text" in choice
                                for choice in choices
                            ):
                                raise ValueError(
                                    "Malformed choice in completions response"
                                )
                            received_frame = True
                        elif isinstance(data.get("usage"), dict):
                            received_frame = True
                        # A last usage-summary chunk may carry no text or choices.
                        output_len = usage_tracker.record(data, choices)
                        if not choices:
                            continue

                        frame_texts: List[str] = []
                        for choice in choices:
                            choice_idx = choice.get("index")
                            choice_idx = 0 if choice_idx is None else choice_idx
                            text = _strip_echo_prefix(
                                choice.get("text") or "",
                                payload,
                                choice_idx,
                                remaining_echo,
                            )
                            if text:
                                frame_texts.append(text)
                                generated_chunks.setdefault(choice_idx, []).append(text)
                        if frame_texts:
                            timer.record(
                                text_chunk=(
                                    frame_texts[0]
                                    if len(frame_texts) == 1
                                    else tuple(frame_texts)
                                )
                            )

                    if not received_frame:
                        raise RuntimeError("Empty streaming response")

                    _finalize_generated_texts(generated_chunks, output)
                    output.success = True
                    output.latency = latency
                    output.output_len = output_len
                else:
                    output.error = (
                        (response.reason or "") + ": " + (await response.text())
                    )
                    output.success = False
        except Exception:
            output.success = False
            exc_info = sys.exc_info()
            output.error = "".join(traceback.format_exception(*exc_info))

    if pbar:
        pbar.update(1)
    return output


async def async_request_openai_chat_completions(
    request_func_input: RequestFuncInput,
    pbar: Optional[tqdm] = None,
) -> RequestFuncOutput:
    """Makes a request to the OpenAI Chat Completions API.

    Handles both streaming and non-streaming responses, including support
    for image data in messages. Calculates and returns various performance
    metrics.

    Args:
        request_func_input: Input parameters for the request.
        pbar: Optional tqdm progress bar to update.

    Returns:
        RequestFuncOutput: Output of the request, including generated text,
                           latency, TTFT, ITL, and success status.
    """
    args = args_or_global(request_func_input.args)
    api_url = request_func_input.api_url
    assert api_url.endswith("chat/completions"), (
        "OpenAI Chat Completions API URL must end with 'chat/completions'."
    )

    # TODO put it to other functions when `pbar` logic is refactored
    if args.print_requests:
        rid = str(uuid.uuid4())
        input_partial = deepcopy(request_func_input)
        input_partial.prompt = "..."
        request_start_time = time.time()
        print(
            f'rid={rid} time={request_start_time} message="request start" request_func_input="{str(input_partial)}"'
        )

    if isinstance(request_func_input.prompt, list):
        messages = request_func_input.prompt
    elif request_func_input.image_data:
        # Build multi-image content: a list of image_url entries followed by the text
        content_items = [
            {
                "type": "image_url",
                "image_url": {"url": img_url},
            }
            for img_url in request_func_input.image_data
        ]
        content_items.append({"type": "text", "text": request_func_input.prompt})
        messages = [
            {
                "role": "user",
                "content": content_items,
            },
        ]
    else:
        messages = [{"role": "user", "content": request_func_input.prompt}]

    async with _create_bench_client_session() as session:
        # Build payload with defaults that can be overridden by extra_request_body
        payload = {
            "model": request_func_input.model,
            "messages": messages,
            "max_completion_tokens": request_func_input.output_len,
            "stream": not args.disable_stream,
        }

        # Add temperature default only if not specified in extra_request_body
        if "temperature" not in request_func_input.extra_request_body:
            payload["temperature"] = 0.0

        # Add ignore_eos default only if not specified in extra_request_body
        # Default to False for more realistic behavior (respect EOS tokens)
        if "ignore_eos" not in request_func_input.extra_request_body:
            payload["ignore_eos"] = not args.disable_ignore_eos

        # Merge in extra parameters (tools, temperature, top_p, etc.)
        # These will override defaults if present
        payload.update(request_func_input.extra_request_body)

        # hack to accommodate different LoRA conventions between SGLang and vLLM.
        if request_func_input.lora_name:
            payload["model"] = request_func_input.lora_name
            payload["lora_path"] = request_func_input.lora_name

        headers = get_request_headers(args)
        if request_func_input.routing_key:
            headers[ROUTING_KEY_HEADER] = request_func_input.routing_key

        output = RequestFuncOutput.init_new(request_func_input)

        generated_chunks: Dict[int, List[str]] = {}
        tool_names: Dict[Tuple[int, int], List[str]] = {}
        tool_args: Dict[Tuple[int, int], List[str]] = {}
        output_len = request_func_input.output_len
        usage_tracker = _StreamingUsageTracker(output, output_len)
        st = time.perf_counter()
        output.start_time = st
        timer = _TokenTimer(output, st)
        try:
            async with session.post(
                url=api_url, json=payload, headers=headers
            ) as response:
                if response.status == 200:
                    if not payload.get("stream"):
                        # Non-streaming response
                        response_json = await response.json()
                        if response_json.get("error"):
                            raise RuntimeError(
                                f"Error in response: {response_json['error']}"
                            )
                        choices = response_json.get("choices") or []
                        if not choices or not all(
                            isinstance(choice, dict)
                            and isinstance(choice.get("message"), dict)
                            for choice in choices
                        ):
                            raise ValueError(
                                "Missing or malformed choices in non-streaming chat response"
                            )
                        for choice in choices:
                            choice_idx = choice.get("index")
                            choice_idx = 0 if choice_idx is None else choice_idx
                            message = choice.get("message") or {}
                            content = _combine_openai_chat_content(message)
                            if content:
                                generated_chunks.setdefault(choice_idx, []).append(
                                    content
                                )
                            _collect_openai_tool_call_texts(
                                message, choice_idx, tool_names, tool_args
                            )
                        _finalize_generated_texts(
                            generated_chunks, output, tool_names, tool_args
                        )
                        output.success = True
                        output.latency = time.perf_counter() - st
                        output.ttft = (
                            output.latency
                        )  # For non-streaming, TTFT = total latency
                        output.output_len = _record_server_output_len(
                            (response_json.get("usage") or {}).get("completion_tokens"),
                            output,
                            output_len,
                        )
                        _record_server_prompt_len(response_json, output)
                        _meta_info = choices[0].get("meta_info") or {}
                        output.spec_accept_length = (
                            _meta_info.get("spec_accept_length", 0.0) or 0.0
                        )
                        output.spec_cap_length = (
                            _meta_info.get("spec_cap_length", 0.0) or 0.0
                        )
                        output.spec_block_accept_length = (
                            _meta_info.get("spec_block_accept_length", 0.0) or 0.0
                        )
                        output.spec_cap_lens_histogram = (
                            _meta_info.get("spec_cap_lens_histogram", []) or []
                        )
                        if args.cache_report:
                            _extract_cache_from_sglext(response_json, output)
                    else:
                        # Streaming response
                        received_frame = False
                        async for payload_bytes in _stream_payloads(response):
                            latency = time.perf_counter() - st
                            if payload_bytes == b"[DONE]":
                                continue
                            data = json.loads(payload_bytes)
                            if data.get("error"):
                                raise RuntimeError(
                                    f"Error in streaming response: {data['error']}"
                                )
                            choices = data.get("choices") or []
                            if choices:
                                if not all(
                                    isinstance(choice, dict)
                                    and "delta" in choice
                                    and (
                                        choice["delta"] is None
                                        or isinstance(choice["delta"], dict)
                                    )
                                    for choice in choices
                                ):
                                    raise ValueError(
                                        "Malformed choice in streaming chat response"
                                    )
                                received_frame = True
                            elif isinstance(data.get("usage"), dict):
                                received_frame = True
                            # Check for usage info in final chunks. OpenAI-compatible
                            # servers may emit usage-only chunks with choices=[].
                            output_len = usage_tracker.record(data, choices)
                            _record_server_prompt_len(data, output)

                            if args.cache_report:
                                _extract_cache_from_sglext(data, output)

                            if not choices:
                                continue

                            # Reasoning models stream thoughts via
                            # `reasoning_content`; count them like content.
                            frame_texts: List[str] = []
                            for choice in choices:
                                choice_idx = choice.get("index")
                                choice_idx = 0 if choice_idx is None else choice_idx
                                delta = choice.get("delta") or {}
                                content = _combine_openai_chat_content(delta)
                                if content:
                                    frame_texts.append(content)
                                    generated_chunks.setdefault(choice_idx, []).append(
                                        content
                                    )
                                tool_parts = _collect_openai_tool_call_texts(
                                    delta, choice_idx, tool_names, tool_args
                                )
                                if tool_parts:
                                    frame_texts.extend(tool_parts)
                            if frame_texts:
                                timer.record(
                                    text_chunk=(
                                        frame_texts[0]
                                        if len(frame_texts) == 1
                                        else tuple(frame_texts)
                                    )
                                )

                        if not received_frame:
                            raise RuntimeError("Empty streaming response")

                        _finalize_generated_texts(
                            generated_chunks, output, tool_names, tool_args
                        )
                        output.success = True
                        output.latency = latency
                        output.output_len = output_len
                else:
                    output.error = (
                        (response.reason or "") + ": " + (await response.text())
                    )
                    output.success = False
        except Exception:
            output.success = False
            exc_info = sys.exc_info()
            output.error = "".join(traceback.format_exception(*exc_info))

    # TODO put it to other functions when `pbar` logic is refactored
    if args.print_requests:
        curr_t = time.time()
        output_partial = deepcopy(output)
        output_partial.generated_text = "..."
        print(
            f'rid={rid} time={curr_t} time_delta={curr_t - request_start_time} message="request end" output="{str(output_partial)}"'
        )

    if pbar:
        pbar.update(1)
    return output


async def async_request_truss(
    request_func_input: RequestFuncInput,
    pbar: Optional[tqdm] = None,
) -> RequestFuncOutput:
    args = args_or_global(request_func_input.args)
    api_url = request_func_input.api_url

    prompt = request_func_input.prompt

    async with _create_bench_client_session() as session:
        payload = {
            "model": request_func_input.model,
            "prompt": prompt,
            "temperature": 0.0,
            "best_of": 1,
            "max_tokens": request_func_input.output_len,
            "stream": not args.disable_stream,
            "ignore_eos": not args.disable_ignore_eos,
            **request_func_input.extra_request_body,
        }
        headers = get_request_headers(args)

        output = RequestFuncOutput.init_new(request_func_input)

        generated_text = ""
        st = time.perf_counter()
        timer = _TokenTimer(output, st)
        try:
            async with session.post(
                url=api_url, json=payload, headers=headers
            ) as response:
                if response.status == 200:
                    async for payload_bytes in _stream_payloads(response):
                        latency = time.perf_counter() - st
                        if payload_bytes == b"[DONE]":
                            continue
                        data = json.loads(payload_bytes)

                        # A last usage-summary chunk may carry no text.
                        text = data["choices"][0]["text"]
                        if text:
                            timer.record()
                            generated_text += text

                    output.generated_text = generated_text
                    output.success = True
                    output.latency = latency
                    output.output_len = request_func_input.output_len
                else:
                    output.error = (
                        (response.reason or "") + ": " + (await response.text())
                    )
                    output.success = False
        except Exception:
            output.success = False
            exc_info = sys.exc_info()
            output.error = "".join(traceback.format_exception(*exc_info))

    if pbar:
        pbar.update(1)
    return output


async def async_request_sglang_generate(
    request_func_input: RequestFuncInput,
    pbar: Optional[tqdm] = None,
) -> RequestFuncOutput:
    args = args_or_global(request_func_input.args)
    api_url = request_func_input.api_url
    prompt = request_func_input.prompt

    async with _create_bench_client_session() as session:
        sampling_params = {
            "temperature": args.temperature,
            "max_new_tokens": request_func_input.output_len,
            "ignore_eos": not args.disable_ignore_eos,
        }
        if args.top_p < 1.0:
            sampling_params["top_p"] = args.top_p
        payload = {
            ("text" if isinstance(prompt, str) else "input_ids"): prompt,
            "sampling_params": sampling_params,
            "stream": not args.disable_stream,
            "lora_path": request_func_input.lora_name,
            "return_logprob": args.return_logprob,
            "return_routed_experts": args.return_routed_experts,
            "logprob_start_len": args.logprob_start_len,
            **request_func_input.extra_request_body,
        }
        if args.top_logprobs_num > 0:
            payload["top_logprobs_num"] = args.top_logprobs_num
        if args.token_ids_logprob is not None:
            payload["token_ids_logprob"] = args.token_ids_logprob

        # Add image data if available (list of image urls/base64)
        if request_func_input.image_data:
            payload["image_data"] = request_func_input.image_data

        headers = get_request_headers(args)
        if request_func_input.routing_key:
            headers[ROUTING_KEY_HEADER] = request_func_input.routing_key

        output = RequestFuncOutput.init_new(request_func_input)

        generated_text = ""
        output_len = request_func_input.output_len
        st = time.perf_counter()
        output.start_time = st
        timer = _TokenTimer(output, st)
        last_output_len = 0
        try:
            async with session.post(
                url=api_url, json=payload, headers=headers
            ) as response:
                if response.status == 200:
                    async for payload_bytes in _stream_payloads(response):
                        latency = time.perf_counter() - st
                        if payload_bytes == b"[DONE]":
                            continue
                        # Cumulative chunks make parsing O(n^2) per request on this
                        # single asyncio thread; meteorjson on raw bytes is ~2.2x cheaper.
                        data = meteorjson.loads(payload_bytes)

                        _meta_info = data.get("meta_info") or {}
                        if _meta_info.get("spec_accept_length") is not None:
                            output.spec_accept_length = _meta_info["spec_accept_length"]

                        _record_server_prompt_len(data, output)

                        if args.cache_report:
                            output.cached_tokens = _meta_info.get("cached_tokens", 0)
                            output.cached_tokens_details = _meta_info.get(
                                "cached_tokens_details"
                            )

                        completion_tokens = _meta_info.get("completion_tokens")
                        if completion_tokens is not None:
                            output_len = _record_server_output_len(
                                completion_tokens, output, output_len
                            )
                            if completion_tokens > last_output_len:
                                timer.record(
                                    num_tokens=completion_tokens - last_output_len
                                )
                                last_output_len = completion_tokens

                        if data.get("text"):
                            # Each chunk carries the whole text so far.
                            generated_text = data["text"]
                            if completion_tokens is None:
                                timer.record()

                    output.generated_text = generated_text
                    output.success = True
                    output.latency = latency
                    output.output_len = output_len
                else:
                    output.error = (
                        (response.reason or "") + ": " + (await response.text())
                    )
                    output.success = False
        except Exception:
            output.success = False
            exc_info = sys.exc_info()
            output.error = "".join(traceback.format_exception(*exc_info))
            print(f"{output.error=}")

    if pbar:
        pbar.update(1)
    return output


async def async_request_openai_embeddings(
    request_func_input: RequestFuncInput,
    pbar: Optional[tqdm] = None,
) -> RequestFuncOutput:
    args = args_or_global(request_func_input.args)
    api_url = request_func_input.api_url

    async with _create_bench_client_session() as session:
        payload = {
            "input": request_func_input.prompt,
            "model": request_func_input.model,
        }

        if request_func_input.lora_name:
            payload["model"] = request_func_input.lora_name
            payload["lora_path"] = request_func_input.lora_name

        payload.update(request_func_input.extra_request_body)

        headers = get_request_headers(args)
        if request_func_input.routing_key:
            headers[ROUTING_KEY_HEADER] = request_func_input.routing_key

        output = RequestFuncOutput.init_new(request_func_input)

        st = time.perf_counter()
        output.start_time = st
        try:
            async with session.post(
                url=api_url, json=payload, headers=headers
            ) as response:
                if response.status == 200:
                    await response.json()
                    output.latency = time.perf_counter() - st
                    output.success = True
                    output.output_len = 0
                    output.output_len_reported = True
                else:
                    output.error = (
                        (response.reason or "") + ": " + (await response.text())
                    )
                    output.success = False
        except Exception:
            output.success = False
            exc_info = sys.exc_info()
            output.error = "".join(traceback.format_exception(*exc_info))

    if pbar:
        pbar.update(1)
    return output


async def async_request_profile(
    api_url: str, args: Optional["TrafficArgs"] = None
) -> RequestFuncOutput:
    args = args_or_global(args)
    async with _create_bench_client_session() as session:
        output = RequestFuncOutput()
        try:
            if api_url.endswith("/start_profile"):
                num_steps = args.profile_num_steps
                profile_by_stage = args.profile_by_stage
                if profile_by_stage and num_steps is None:
                    num_steps = 5

                output_dir = args.profile_output_dir
                if output_dir is None:
                    output_dir = envs.SGLANG_TORCH_PROFILER_DIR.get()
                output_dir = Path(os.path.abspath(os.path.normpath(output_dir))) / str(
                    time.time()
                )
                output_dir.mkdir(exist_ok=True, parents=True)
                output_dir = str(output_dir)

                body = {
                    "activities": list(args.profile_activities),
                    "num_steps": num_steps,
                    "profile_by_stage": profile_by_stage,
                    "profile_stages": args.profile_stages,
                    "output_dir": output_dir,
                    "profile_prefix": args.profile_prefix,
                }
            else:
                # stop_profile doesn't need any parameters
                body = {}
            print(f"async_request_profile {api_url=} {body=}")
            # Add optional profiling parameters if provided
            if args.profile_start_step is not None:
                body["start_step"] = str(args.profile_start_step)
            if args.profile_steps is not None:
                body["num_steps"] = str(args.profile_steps)
            headers = admin_auth_headers(args.admin_api_key)
            async with session.post(
                url=api_url, json=body, headers=headers
            ) as response:
                if response.status == 200:
                    output.success = True
                else:
                    output.error = (
                        (response.reason or "") + ": " + (await response.text())
                    )
                    output.success = False
        except Exception:
            output.success = False
            exc_info = sys.exc_info()
            output.error = "".join(traceback.format_exception(*exc_info))

    return output


def build_profile_urls(
    profile_prefill_url: Optional[List[str]],
    profile_decode_url: Optional[List[str]],
) -> List[Tuple[str, str]]:
    """Build profile URLs list from prefill/decode URL arguments.

    Returns:
        List of (worker_type, url) tuples. e.g., [("Prefill-0", "http://..."), ("Decode-0", "http://...")]
    """
    profile_urls = []
    if profile_prefill_url:
        for idx, url in enumerate(profile_prefill_url):
            profile_urls.append((f"Prefill-{idx}", url))
    if profile_decode_url:
        for idx, url in enumerate(profile_decode_url):
            profile_urls.append((f"Decode-{idx}", url))
    return profile_urls


async def call_profile_pd(
    profile_urls: List[Tuple[str, str]], mode: str, args: "TrafficArgs"
) -> None:
    """Call profile endpoint (start/stop) on PD separated workers.

    Args:
        profile_urls: List of (worker_type, url) tuples
        mode: "start" or "stop"
        args: The benchmark's options, for the profile request body.
    """
    endpoint = "/start_profile" if mode == "start" else "/stop_profile"
    action = "Starting" if mode == "start" else "Stopping"
    action_past = "started" if mode == "start" else "stopped"

    print(f"{action} profiler...")

    for worker_type, url in profile_urls:
        profile_output = await async_request_profile(api_url=url + endpoint, args=args)
        if profile_output.success:
            print(f"Profiler {action_past} for {worker_type} worker at {url}")
        else:
            print(
                f"Failed to {mode} profiler for {worker_type} worker at {url}: {profile_output.error}"
            )


ASYNC_REQUEST_FUNCS = {
    "sglang": async_request_sglang_generate,
    "sglang-native": async_request_sglang_generate,
    "sglang-oai": async_request_openai_completions,
    "sglang-oai-chat": async_request_openai_chat_completions,
    "sglang-embedding": async_request_openai_embeddings,
    "vllm": async_request_openai_completions,
    "vllm-chat": async_request_openai_chat_completions,
    "vllm-embedding": async_request_openai_embeddings,
    "lmdeploy": async_request_openai_completions,
    "lmdeploy-chat": async_request_openai_chat_completions,
    "trt": async_request_trt_llm,
    "truss": async_request_truss,
}

# API path appended to the base URL per backend.
BACKEND_API_PATHS = {
    "sglang": "/generate",
    "sglang-native": "/generate",
    "sglang-oai": "/v1/completions",
    "sglang-oai-chat": "/v1/chat/completions",
    "sglang-embedding": "/v1/embeddings",
    "vllm": "/v1/completions",
    "vllm-chat": "/v1/chat/completions",
    "vllm-embedding": "/v1/embeddings",
    "lmdeploy": "/v1/completions",
    "lmdeploy-chat": "/v1/chat/completions",
    "trt": "/v2/models/ensemble/generate_stream",
    "truss": "/v1/models/model:predict",
}

EMBEDDING_BACKENDS = frozenset(("sglang-embedding", "vllm-embedding"))

DEFAULT_SGLANG_FLUSH_CACHE_TIMEOUT = 60.0


def flush_server_cache(
    base_url: str,
    backend: str,
    flush_cache_timeout: float = DEFAULT_SGLANG_FLUSH_CACHE_TIMEOUT,
    admin_api_key: Optional[str] = None,
) -> None:
    """Flush an engine's prefix cache after benchmark warmup."""
    if backend.startswith("vllm"):
        response = requests.post(
            base_url + "/reset_prefix_cache", headers=get_auth_headers()
        )
    elif backend.startswith("sglang"):
        response = requests.post(
            base_url + "/flush_cache",
            headers=admin_auth_headers(admin_api_key) or get_auth_headers(),
            params={"timeout": flush_cache_timeout},
        )
    else:
        response = requests.post(base_url + "/flush_cache", headers=get_auth_headers())
    response.raise_for_status()
