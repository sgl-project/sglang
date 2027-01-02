from __future__ import annotations

import array
import hashlib
import json
import threading
import weakref
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, Optional

import msgspec
from fastapi import HTTPException

from sglang.srt.entrypoints.openai import chat_encoding_adapters as _cea
from sglang.srt.entrypoints.openai.chat_encoding import continues_final_assistant
from sglang.srt.entrypoints.openai.protocol import FunctionResponse, ToolCall
from sglang.srt.function_call.core_types import ToolCallItem
from sglang.srt.runtime_context import get_serving

if TYPE_CHECKING:
    from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer

_TOKEN_CACHE_MAX_TOKENS = 1 << 20
_TOKEN_CACHE_MAX_TOTAL_TOKENS = 4 << 20
_TOKEN_CACHE_MIN_CHARS = 512
_TOKEN_CACHE_MAX_BYTES = 64 << 20
_TOKEN_CACHE_MAX_ENTRY_BYTES = 8 << 20
_TOKEN_CACHE_CHUNK_CHARS = 65_536
_TOKEN_CACHE_TAIL_CHUNK_CHARS = 4_096
_TOKEN_CACHE_ENTRY_OVERHEAD = 160


class _TokenCache(msgspec.Struct):
    entries: OrderedDict[tuple[int, bytes], array.array] = msgspec.field(
        default_factory=OrderedDict
    )
    tokens: int = 0
    cache_bytes: int = 0
    can_split_newlines: Optional[bool] = None


_TOKEN_CACHES: weakref.WeakKeyDictionary[ErgoTokenizer, _TokenCache] = (
    weakref.WeakKeyDictionary()
)
_TOKEN_CACHE_LOCK = threading.Lock()


def _check_newline_split_safe(tokenizer: ErgoTokenizer) -> bool:
    sp = getattr(tokenizer, "sp_model", None)
    if sp is None:
        return False
    try:
        # lazy: optional sentencepiece proto dependency
        from sentencepiece import sentencepiece_model_pb2

        mp = sentencepiece_model_pb2.ModelProto()
        mp.ParseFromString(sp.serialized_model_proto())
        ns = mp.normalizer_spec
        if ns.add_dummy_prefix or ns.remove_extra_whitespaces:
            return False
        if ns.name not in ("", "identity"):
            return False
        if sp.piece_to_id("\n") == sp.unk_id():
            return False
        for i in range(sp.vocab_size()):
            piece = sp.id_to_piece(i)
            if "\n" in piece and any(ch != "\n" for ch in piece):
                return False
        return True
    except Exception:
        return False


def _split_newline_chunks(text: str) -> list[str]:
    n = len(text)
    if n <= _TOKEN_CACHE_TAIL_CHUNK_CHARS:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < n:
        rem = n - start
        if rem <= _TOKEN_CACHE_TAIL_CHUNK_CHARS:
            chunks.append(text[start:])
            break
        step = (
            _TOKEN_CACHE_CHUNK_CHARS
            if rem > _TOKEN_CACHE_CHUNK_CHARS
            else _TOKEN_CACHE_TAIL_CHUNK_CHARS
        )
        nl = text.find("\n", start + step)
        if nl == -1:
            chunks.append(text[start:])
            break
        end = nl + 1
        while end < n and text[end] == "\n":
            end += 1
        chunks.append(text[start:end])
        start = end
    return chunks


def _evict_cache(cache: _TokenCache) -> None:
    while cache.entries and (
        cache.tokens > _TOKEN_CACHE_MAX_TOTAL_TOKENS
        or cache.cache_bytes > _TOKEN_CACHE_MAX_BYTES
    ):
        _, evicted = cache.entries.popitem(last=False)
        cache.tokens -= len(evicted)
        cache.cache_bytes -= (
            len(evicted) * evicted.itemsize + _TOKEN_CACHE_ENTRY_OVERHEAD
        )


def _encode_cached_segment(
    tokenizer: ErgoTokenizer,
    cache: _TokenCache,
    segment: str,
) -> list[int]:
    if (
        len(segment) < _TOKEN_CACHE_MIN_CHARS
        or len(segment) > _TOKEN_CACHE_MAX_ENTRY_BYTES
    ):
        return tokenizer.encode(segment)
    raw = segment.encode("utf-8")
    if len(raw) > _TOKEN_CACHE_MAX_ENTRY_BYTES:
        return tokenizer.encode(segment)
    key = (len(raw), hashlib.blake2b(raw, digest_size=32).digest())
    with _TOKEN_CACHE_LOCK:
        _evict_cache(cache)
        cached = cache.entries.get(key)
        if cached is not None:
            cache.entries.move_to_end(key)
            return cached.tolist()
    ids = tokenizer.encode(segment)
    if 0 < len(ids) <= _TOKEN_CACHE_MAX_TOKENS:
        arr = array.array("I", ids)
        entry_bytes = len(arr) * arr.itemsize + _TOKEN_CACHE_ENTRY_OVERHEAD
        if entry_bytes <= _TOKEN_CACHE_MAX_BYTES:
            with _TOKEN_CACHE_LOCK:
                if key not in cache.entries:
                    cache.entries[key] = arr
                    cache.tokens += len(arr)
                    cache.cache_bytes += entry_bytes
                _evict_cache(cache)
    return ids


def _encode_text(tokenizer: ErgoTokenizer, text: str) -> list[int]:
    if len(text) < _TOKEN_CACHE_MIN_CHARS:
        return tokenizer.encode(text)
    with _TOKEN_CACHE_LOCK:
        cache = _TOKEN_CACHES.setdefault(tokenizer, _TokenCache())
        can_split = cache.can_split_newlines
    if can_split is None:
        can_split = _check_newline_split_safe(tokenizer)
        with _TOKEN_CACHE_LOCK:
            cache.can_split_newlines = can_split
    if not can_split or len(text) <= _TOKEN_CACHE_TAIL_CHUNK_CHARS:
        return _encode_cached_segment(tokenizer, cache, text)
    chunks = _split_newline_chunks(text)
    if len(chunks) == 1:
        return _encode_cached_segment(tokenizer, cache, text)
    out: list[int] = []
    for chunk in chunks:
        out.extend(_encode_cached_segment(tokenizer, cache, chunk))
    return out


_TEXT_PARSING_ERROR = (
    "Ergo reasoning and tool calls are framed by CONTROL token ids, not decoded text"
)
_COMPLETION_ONLY_ERROR = (
    "Ergo tokenizer has no CONTROL pieces; serves /generate and /v1/completions only."
)
_JOINED = object()


class ErgoChatEncodingAdapter:
    collects_openai_media = renders_response_format = False
    history_tool_call_arguments = "strict"
    uncounted_prompt_tokens = 0
    wire, native_encoder = _cea.OPENAI_CHAT_WIRE, None

    def __init__(self, *, tokenizer, reasoning_parser, tool_call_parser, chat_hooks):
        if (reasoning_parser, tool_call_parser) != _cea.ADAPTER_OUTPUT_PARSERS["ergo"]:
            raise ValueError(
                f"Ergo requires ergo parsers; got --reasoning-parser {reasoning_parser!r} "
                f"and --tool-call-parser {tool_call_parser!r}. Leave both unset."
            )
        self._tokenizer, self._hooks = tokenizer, chat_hooks

    output = property(lambda self: self)
    validate_request = lambda s, _: (
        None if s._tokenizer.control_protocol else _COMPLETION_ONLY_ERROR
    )

    @staticmethod
    def joined_assistant_indices(msgs: Sequence[Mapping[str, Any]]) -> frozenset[int]:
        joined, calls = set(), False
        for i, m in enumerate(msgs):
            if not isinstance(m, Mapping) or m.get("role") != "assistant":
                calls = False
                continue
            p = msgs[i - 1] if i > 0 else None
            if isinstance(p, Mapping) and p.get("role") == "assistant":
                r = p.get("reasoning_content") and not p.get("content")
                p_open = calls or (r and not p.get("tool_calls"))
                if p_open or m.get("reasoning_content") or m.get("tool_calls"):
                    joined.add(i)
            calls = calls or bool(m.get("tool_calls"))
        return frozenset(joined)

    def encode_messages(self, *, messages, request, tools, thinking, image_data):
        kw = {"tokenizer": self._tokenizer, "tools": tools, "thinking": thinking}
        kw |= {"continue_final_message": request.continue_final_message}
        kw["joined_indices"] = request._joined_assistant_indices
        return encode_messages(messages, **kw)

    def parse_chat_response(self, *, request, output_ids, finish_reason):
        p, keep = self._new_chat_parser(request), request.no_stop_trim
        d = p.finish(output_ids, finish_reason, keep_matched_stop=keep)
        if not d.tool_calls:
            return d.reasoning or None, d.content, None, finish_reason
        if finish_reason["type"] == "stop":
            finish_reason = {**finish_reason, "type": "tool_calls", "matched": None}
        calls = self._chat_tool_calls(d.tool_calls, request)
        return d.reasoning or None, d.content, calls, finish_reason

    def stream_chat_chunks(self, **kw) -> list[str]:
        content, idx, req = kw["content"], kw["index"], kw["request"]
        meta, frt = content["meta_info"], kw["finish_reason_type"]
        lp = kw["choice_logprobs"]
        parser = kw["parser_dict"].setdefault(idx, self._new_chat_parser(req))
        inc = get_serving().incremental_streaming_output
        s_kw = {"output_ids": content["output_ids"], "finish_reason_type": frt}
        s_kw |= {"num_consumed_tokens": parser.num_consumed_tokens, "incremental": inc}
        s_kw["completion_tokens"] = meta["completion_tokens"]
        ids = _cea.select_new_output_ids(**s_kw)
        fr, k, p = meta["finish_reason"], req.no_stop_trim, parser
        d = p.feed(ids) if frt is None else p.finish(ids, fr, keep_matched_stop=k)
        if d.tool_calls:
            kw["has_tool_calls"][idx] = True
        chunks, items = [], d.segments or ((("", ""),) if lp is not None else ())
        base = {"chunk_id": meta["id"], "created": kw["created"], "model": req.model}
        base |= {"index": idx, "usage": kw["usage"]}
        for k, v in items:
            calls = self._chat_tool_calls((v,), req) if k == "tool_call" else []
            r, c = (v if k == "reasoning" else ""), (v if k == "content" else "")
            c_kw = {**base, "logprobs": lp, "reasoning": r, "content": c}
            chunks.extend(_cea.token_output_sse_chunks(**c_kw, tool_calls=calls))
            lp = None
        return chunks

    def _resp_parser(self, *, require_reasoning, **kw):
        kw["starts_in_reasoning"] = require_reasoning
        return ErgoOutputParser(self._tokenizer, **kw)

    def parse_responses_segments(
        self, *, request, output_ids, finish_reason, tools, **kw
    ):
        lp = kw.pop("output_logprobs", None)
        p = self._resp_parser(track_spans=lp is not None, **kw)
        keep = bool(request.no_stop_trim)
        d, out = p.finish(output_ids, finish_reason, keep_matched_stop=keep), []
        for (k, v), sp in zip(d.segments, p._spans):
            ok = k == "content" and lp is not None
            slp = [lp[i] for _, i in sp if i < len(lp)] if ok else None
            out.append((k, _tool_item(v) if k == "tool_call" else v, slp))
        return tuple(out)

    def parse_responses_output(self, *, request, **kwargs):
        segs = self.parse_responses_segments(request=request, **kwargs)
        j = lambda k: "".join(v for t, v, _ in segs if t == k)
        return j("reasoning"), j("content"), [v for k, v, _ in segs if k == "tool_call"]

    def new_responses_stream(self, *, request, tools, **kw) -> ErgoResponsesStream:
        p = self._resp_parser(stop=_request_stops(request), track_spans=False, **kw)
        return ErgoResponsesStream(p, keep_matched_stop=bool(request.no_stop_trim))

    def _no_text(self, *_, **__):
        raise HTTPException(HTTPStatus.BAD_REQUEST, _TEXT_PARSING_ERROR)

    separate_reasoning_text = parse_function_call_text = _no_text

    def _new_chat_parser(self, req: Any) -> ErgoOutputParser:
        last = req.messages[-1].role if req.messages else None
        cf = req.continue_final_message
        cont = continues_final_assistant(last_role=last, continue_final_message=cf)
        kw = {"starts_in_reasoning": self._hooks.thinking_requested(req) and not cont}
        kw |= {"parse_tool_calls": self._hooks.tool_call_parsing_active(req)}
        kw |= {"separate_reasoning": req.separate_reasoning, "track_spans": False}
        kw |= {"stream_reasoning": req.stream_reasoning, "ignore_eos": req.ignore_eos}
        kw["stop"] = _request_stops(req)
        kw["ignore_stop_in_reasoning"] = req.ignore_stop_in_reasoning
        return ErgoOutputParser(self._tokenizer, **kw)

    def _chat_tool_calls(self, calls, req: Any) -> list[ToolCall]:
        h, tid = self._hooks.history_tool_calls_count(req), self._hooks.tool_call_id
        out = []
        for c in calls:
            cid = tid(ToolCallItem(tool_index=c.index, name=c.name, parameters=""), h)
            fn = FunctionResponse(name=c.name, arguments=c.arguments)
            out.append(ToolCall(id=cid, index=c.index, function=fn))
        return out


class ErgoResponsesStream:
    def __init__(self, parser: ErgoOutputParser, *, keep_matched_stop: bool):
        self._parser, self._inc = parser, get_serving().incremental_streaming_output
        self._keep = keep_matched_stop

    def _step_delta(self, chunk: dict[str, Any], fr: Optional[dict[str, Any]]):
        m, p = chunk["meta_info"], self._parser
        kw = {"output_ids": chunk.get("output_ids") or [], "incremental": self._inc}
        f = fr["type"] if fr else None
        kw |= {"num_consumed_tokens": p.num_consumed_tokens, "finish_reason_type": f}
        kw["completion_tokens"] = m["completion_tokens"]
        ids = _cea.select_new_output_ids(**kw)
        return (
            p.feed(ids)
            if fr is None
            else p.finish(ids, fr, keep_matched_stop=self._keep)
        )

    def step(self, chunk: dict[str, Any], fr: Optional[dict[str, Any]]):
        d = self._step_delta(chunk, fr)
        return d.reasoning, d.content, [_tool_item(c) for c in d.tool_calls]

    def step_segments(self, chunk: dict[str, Any], fr: Optional[dict[str, Any]]):
        segs = self._step_delta(chunk, fr).segments
        return tuple((k, _tool_item(v) if k == "tool_call" else v) for k, v in segs)


def _request_stops(req: Any) -> tuple[str, ...]:
    s = getattr(req, "stop", None)
    return tuple(x for x in ((s,) if isinstance(s, str) else (s or ())) if x)


def _tool_item(c: ErgoToolCall) -> ToolCallItem:
    return ToolCallItem(tool_index=c.index, name=c.name, parameters=c.arguments)


DEFAULT_SYSTEM_PROMPT = (
    "You are Ergo, a model built by Amazon. You are a helpful agent that is good "
    "at everything. Do not present yourself as a real human being; act as a "
    "helpful assistant."
)
_SPK_K = "system developer user assistant tool function".split()
_SPK_V = "System System User Assistant CodeExecutor CodeExecutor".split()
_SPEAKER_LABELS = dict(zip(_SPK_K, _SPK_V))


def encode_messages(messages, *, tokenizer: Any, **kw) -> list[int]:
    tools, thinking = kw.get("tools"), kw.get("thinking", True)
    cont_f, joined_indices = (
        kw.get("continue_final_message", False),
        kw.get("joined_indices", ()),
    )
    if (p := tokenizer.control_protocol) is None:
        raise ValueError(_COMPLETION_ONLY_ERROR)
    msgs = [dict(m) for m in messages]
    for i in joined_indices:
        if 0 < i < len(msgs) and msgs[i]["role"] == "assistant" == msgs[i - 1]["role"]:
            msgs[i][_JOINED] = True
    ordered = _order_tool_results(msgs)
    if not any(m["role"] in ("system", "developer") for m in messages):
        ordered.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
    cont = continues_final_assistant(
        last_role=ordered[-1]["role"], continue_final_message=cont_f
    )
    out, pending_tools = [], list(tools or [])
    for idx, msg in enumerate(ordered):
        role, joined = msg["role"], bool(msg.get(_JOINED))
        if role not in _SPEAKER_LABELS:
            raise ValueError(f"Unsupported Ergo chat role: {role!r}")
        if not joined:
            pre = _encode_text(tokenizer, "\n") if out else ()
            out += [*pre, *_encode_text(tokenizer, _SPEAKER_LABELS[role]), p.open_id]
        if role == "assistant":
            out += _encode_assistant_body(msg, tokenizer, joined=joined)
        else:
            text = _content_to_text(msg.get("content"), role=role)
            if role in ("system", "developer") and pending_tools:
                # Concatenate before tokenizing so trailing "\n" merges as in training.
                text, pending_tools = text + _format_tool_definitions(pending_tools), []
            out += _encode_text(tokenizer, text)
        nxt = ordered[idx + 1] if idx + 1 < len(ordered) else None
        if not (nxt and nxt.get(_JOINED)) and not (cont and nxt is None):
            out.append(p.close_id)
    if not cont:
        out += [*_encode_text(tokenizer, "\nAssistant"), p.open_id, p.reasoning_open_id]
        if not thinking:
            out.append(p.reasoning_close_id)
    return out


def _order_tool_results(messages: list[dict]) -> list[dict]:
    # CONTROL framing pairs results by position, so every run must cover all calls.
    ordered, i = [], 0
    while i < len(messages):
        msg, i = messages[i], i + 1
        if msg["role"] in ("tool", "function"):
            raise ValueError("Ergo tool results must follow assistant tool calls")
        ordered.append(msg)
        if msg["role"] != "assistant":
            continue
        calls = list(msg.get("tool_calls") or ())
        while i < len(messages) and messages[i].get(_JOINED):
            ordered.append(messages[i])
            calls.extend(messages[i].get("tool_calls") or ())
            i += 1
        if not calls:
            continue
        start = i
        while i < len(messages) and messages[i]["role"] in ("tool", "function"):
            i += 1
        res = messages[start:i]
        if not res and i == len(messages):
            continue
        if len(res) != len(calls):
            m = f"Ergo tool-result run requires {len(calls)} results; got {len(res)}"
            raise ValueError(m)
        rids = [r.get("tool_call_id") for r in res]
        if all(x is None for x in rids):
            ordered.extend(res)
            continue
        if any(x is None for x in rids):
            raise ValueError("Ergo tool-result run must provide/omit all tool_call_id")
        cids = [c.get("id") for c in calls]
        if None in cids or len(set(cids)) != len(cids):
            raise ValueError("Ergo assistant tool calls must have unique ids")
        if len(set(rids)) != len(rids) or set(rids) != set(cids):
            raise ValueError(f"Ergo tool_call_id mismatch: {cids!r} vs {rids!r}")
        by_id = dict(zip(rids, res))
        ordered.extend(by_id[cid] for cid in cids)
    return ordered


def _encode_assistant_body(msg, tok: Any, *, joined: bool = False):
    p = tok.control_protocol
    r = _content_to_text(msg.get("reasoning_content"), role="assistant reasoning")
    c = _content_to_text(msg.get("content"), role="assistant")
    out = []
    if r or not joined:
        out = [p.reasoning_open_id, *_encode_text(tok, r), p.reasoning_close_id]
    out += _encode_text(tok, c)
    for call in msg.get("tool_calls") or []:
        fn = call["function"]
        args = fn.get("arguments") or {}
        args = json.loads(args) if isinstance(args, str) else args
        if not isinstance(args, dict):
            raise ValueError("Ergo assistant tool call arguments must be a JSON object")
        d = {"name": fn["name"], "arguments": args}
        js = json.dumps(d, ensure_ascii=False, separators=(",", ":"))
        out += [p.function_open_id, *_encode_text(tok, js), p.function_close_id]
    return out


def _content_to_text(content: Any, *, role: str) -> str:
    if content is None or isinstance(content, str):
        return content or ""
    if not isinstance(content, list):
        raise ValueError(f"Ergo {role} content must be a string or a list of parts")
    out = []
    for p in content:
        if isinstance(p, str) or p.get("type") == "text":
            out.append(p if isinstance(p, str) else p["text"])
        else:
            raise ValueError(f"Ergo {role} text parts only, got {p.get('type')!r}")
    return "".join(out)


def _format_tool_definitions(tools: Sequence[Mapping[str, Any]]) -> str:
    js = json.dumps(
        [_tool_definition(t) for t in tools], ensure_ascii=False, separators=(",", ":")
    )
    return f"\nThe tool definition is:\n\n```json\n{js}\n```"


def _tool_definition(tool: Mapping[str, Any]) -> dict[str, Any]:
    tool = tool.model_dump() if hasattr(tool, "model_dump") else tool
    if not isinstance(tool, Mapping):
        raise ValueError("Ergo tool definitions must be objects")
    fn = tool.get("function") or {}
    name, desc = fn.get("name"), fn.get("description") or ""
    params = {} if fn.get("parameters") is None else fn["parameters"]
    if not isinstance(params, dict):
        raise ValueError(f"tool {name!r}: parameters must be a JSON object")
    params = dict(params) if "type" in params else {"type": "object", **params}
    if "properties" not in params:
        items, at = list(params.items()), list(params).index("type") + 1
        params = dict([*items[:at], ("properties", {}), *items[at:]])
    return {
        "type": "function",
        "function": {"name": name, "description": desc, "parameters": params},
    }


# Preceding tokens kept so SentencePiece preserves word-boundary spaces.
_DECODE_CONTEXT_TOKENS = 5


class ErgoToolCall(msgspec.Struct, frozen=True):
    index: int
    name: str
    arguments: str


class ErgoOutputDelta(msgspec.Struct, frozen=True):
    reasoning: str = ""
    content: str = ""
    tool_calls: tuple[ErgoToolCall, ...] = ()
    segments: tuple[tuple[str, str | ErgoToolCall], ...] = ()


class ErgoOutputParser:
    def __init__(self, tokenizer, *, starts_in_reasoning, parse_tool_calls, **kw):
        self._tok, p = tokenizer, tokenizer.control_protocol
        self._p, end_ids = p, (p.close_id, tokenizer.eos_token_id)
        self._end_ids = () if kw.get("ignore_eos", False) else end_ids
        c = (p.open_id, p.reasoning_open_id, p.reasoning_close_id)
        f = (p.function_open_id, p.function_close_id)
        self._ctrl_ids = {*end_ids, *c, *f} | getattr(
            tokenizer, "control_token_ids", frozenset()
        )
        self._parse_tools = parse_tool_calls
        self._sep_reason = kw.get("separate_reasoning", True)
        self._stop_start = (
            None if starts_in_reasoning and kw.get("ignore_stop_in_reasoning") else 0
        )
        self._hold_r = not kw.get("stream_reasoning", True) and self._sep_reason
        self._track_spans, self._r_buf = kw.get("track_spans", True), []
        self._in_reasoning, self._payload_ids = starts_in_reasoning, None
        self._n_calls, self._ended, self.num_consumed_tokens = 0, False, 0
        self._pos, self._upos, self._ppos, self._spans = 0, [], [], []
        self._ctx_ids, self._undecoded, self._pending = [], [], []
        self._hold = max(0, max((len(s) for s in kw.get("stop", ())), default=0) - 1)

    def feed(self, token_ids: Sequence[int], *, final: bool = False) -> ErgoOutputDelta:
        if final:
            return self.finish(token_ids)
        self.num_consumed_tokens += len(token_ids)
        self._spans = []
        if self._ended:
            return ErgoOutputDelta()
        self._pending.extend(token_ids)
        if not (ready := self._release_pending()):
            return ErgoOutputDelta()
        segs: list[tuple[str, str | ErgoToolCall]] = []
        self._consume(ready, segs)
        if self._ended:
            self._finish(segs)
        return _build_delta(segs)

    def _decode_suffix(self, prefix: list[int], suffix: Sequence[int]) -> str:
        ctx = prefix[-_DECODE_CONTEXT_TOKENS:]
        a, b = self._tok.decode(ctx), self._tok.decode([*ctx, *suffix])
        n = min(len(a), len(b))
        return b[next((j for j in range(n) if a[j] != b[j]), n) :]

    def finish(self, token_ids=(), finish_reason=None, *, keep_matched_stop=False):
        self.num_consumed_tokens += len(token_ids)
        self._spans = []
        if self._ended:
            return ErgoOutputDelta()
        ids, self._pending = self._pending + list(token_ids), []
        m = (finish_reason or {}).get("matched")
        if isinstance(m, int) and not keep_matched_stop and ids and ids[-1] == m:
            ids = ids[:-1] if m not in self._ctrl_ids else ids
        is_str = isinstance(m, str) and bool(m) and bool(ids)
        pre = self._ctx_ids + self._undecoded + (self._payload_ids or []) + ids[:-1]
        tail = len(self._decode_suffix(pre, ids[-1:])) if is_str else 0
        segs: list[tuple[str, str | ErgoToolCall]] = []
        offset = self._pos
        self._consume(ids, segs)
        self._finish(segs)
        if is_str and segs and segs[-1][0] in ("reasoning", "content"):
            remaining = tail + len(m) - 1
            # Match the scheduler's answer-only window even when reasoning and
            # content have already been folded into a single output segment.
            if self._stop_start is None:
                remaining = 0
            elif self._stop_start > offset:
                answer = ids[self._stop_start - offset :]
                remaining = min(remaining, len(self._tok.decode(answer)))
            suffix = []
            for kind, text in reversed(segs):
                if kind == "tool_call" or not remaining:
                    break
                suffix.append(text[-remaining:])
                remaining -= len(suffix[-1])
            text = "".join(reversed(suffix))
            hit = text.find(m)
            if hit != -1:
                trim = len(text) - hit - (len(m) if keep_matched_stop else 0)
                while trim and len(segs[-1][1]) <= trim:
                    trim -= len(segs.pop()[1])
                    self._spans.pop()
                if trim:
                    k, txt = segs[-1]
                    cut = len(txt) - trim
                    segs[-1] = (k, txt[:cut])
                    self._spans[-1] = [x for x in self._spans[-1] if x[0] < cut]
        return _build_delta(segs)

    def _release_pending(self) -> list[int]:
        if not self._hold:
            ready, self._pending = self._pending, []
            return ready
        b, p, dec = self._ctx_ids + self._undecoded, self._pending, self._decode_suffix
        h = len(p)
        while h > 0 and len(dec(b + p[:h], p[h:]).rstrip("\ufffd")) < self._hold:
            h -= 1
        self._pending = p[h:]
        return p[:h]

    def _add(self, segs: list, kind: str, text: str, pos: Sequence[int]) -> None:
        if not text:
            return
        kind = "content" if kind == "reasoning" and not self._sep_reason else kind
        if segs and segs[-1][0] == kind:
            off = len(segs[-1][1])
            segs[-1] = (kind, segs[-1][1] + text)
            self._spans[-1].extend((off, i) for i in pos)
        else:
            segs.append((kind, text))
            self._spans.append([(0, i) for i in pos])

    def _consume(self, tids: Sequence[int], segs: list) -> None:
        p = self._p
        for tid in tids:
            pos, self._pos = self._pos, self._pos + 1
            if self._ended:
                break
            if tid in self._end_ids:
                self._ended = True
            elif self._in_reasoning:
                if tid == p.reasoning_close_id:
                    if self._stop_start is None:
                        self._stop_start = self._pos
                    self._flush_r(segs)
                    self._add(segs, "reasoning", *self._flush())
                    self._in_reasoning = False
                elif tid != p.reasoning_open_id:
                    txt, tpos = self._dec(tid, pos)
                    if self._hold_r and txt:
                        self._r_buf.append(txt)
                    elif not self._hold_r:
                        self._add(segs, "reasoning", txt, tpos)
            elif self._payload_ids is not None:
                if tid != p.function_close_id:
                    self._payload_ids.append(tid)
                    self._ppos.append(pos)
                else:
                    pids, ppos = self._payload_ids, self._ppos
                    self._payload_ids, self._ppos = None, []
                    payload = self._tok.decode(pids)
                    if (call := self._parse_call(payload)) is None:
                        self._emit_raw(segs, pids, ppos, payload)
                    else:
                        segs.append(("tool_call", call))
                        self._spans.append([])
                        self._n_calls += 1
            elif tid in (p.reasoning_open_id, p.function_open_id):
                self._add(segs, "content", *self._flush())
                if tid == p.reasoning_open_id:
                    self._in_reasoning = True
                else:
                    self._payload_ids, self._ppos = [], []
            elif tid != p.function_close_id:
                self._add(segs, "content", *self._dec(tid, pos))

    def _parse_call(self, payload: str) -> Optional[ErgoToolCall]:
        try:
            v = json.loads(payload) if self._parse_tools else None
        except json.JSONDecodeError:
            return None
        name = v.get("name") if isinstance(v, dict) else None
        args = v.get("arguments") if isinstance(v, dict) else None
        if not (isinstance(name, str) and isinstance(args, dict)):
            return None
        return ErgoToolCall(self._n_calls, name, json.dumps(args, ensure_ascii=False))

    def _emit_raw(self, segs: list, ids, ppos, text=None):
        if not self._track_spans:
            out = self._tok.decode(ids) if text is None else text
            return self._add(segs, "content", out, ())
        self._ctx_ids, self._undecoded, self._upos = [], [], []
        for tid, pos in zip(ids, ppos):
            self._add(segs, "content", *self._dec(tid, pos))
        self._add(segs, "content", *self._flush())

    def _flush_r(self, segs: list) -> None:
        if self._r_buf:
            self._add(segs, "reasoning", "".join(self._r_buf), ())
            self._r_buf.clear()

    def _finish(self, segs: list) -> None:
        self._flush_r(segs)
        self._add(
            segs, "reasoning" if self._in_reasoning else "content", *self._flush()
        )
        if (pids := self._payload_ids) is not None:
            ppos, self._payload_ids, self._ppos = self._ppos, None, []
            self._emit_raw(segs, pids, ppos)
        self._ended = True

    def _dec(self, tid: int, pos: int) -> tuple[str, list[int]]:
        self._undecoded.append(tid)
        self._upos.append(pos)
        out = self._decode_suffix(self._ctx_ids, self._undecoded)
        # Hold incomplete multi-byte characters (U+FFFD) until the final byte arrives.
        if out.endswith("\ufffd"):
            return "", []
        self._ctx_ids = (self._ctx_ids + self._undecoded)[-_DECODE_CONTEXT_TOKENS:]
        ppos, self._undecoded, self._upos = self._upos, [], []
        return out, ppos

    def _flush(self) -> tuple[str, list[int]]:
        out = (
            self._decode_suffix(self._ctx_ids, self._undecoded)
            if self._undecoded
            else ""
        )
        ppos, self._ctx_ids, self._undecoded, self._upos = self._upos, [], [], []
        return out, ppos


def _build_delta(segs: list[tuple[str, str | ErgoToolCall]]) -> ErgoOutputDelta:
    j = lambda k: "".join(v for t, v in segs if t == k)
    calls = tuple(v for t, v in segs if t == "tool_call")
    return ErgoOutputDelta(j("reasoning"), j("content"), calls, tuple(segs))
