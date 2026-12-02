from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, Optional

import msgspec
from fastapi import HTTPException

from sglang.srt.entrypoints.openai.chat_encoding import continues_final_assistant
from sglang.srt.entrypoints.openai.chat_encoding_adapters import (
    ADAPTER_OUTPUT_PARSERS,
    OPENAI_CHAT_WIRE,
    select_new_output_ids,
    token_output_sse_chunks,
)
from sglang.srt.entrypoints.openai.protocol import FunctionResponse, ToolCall
from sglang.srt.function_call.core_types import ToolCallItem
from sglang.srt.runtime_context import get_serving

if TYPE_CHECKING:
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest, Tool
    from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer

_TEXT_PARSING_ERROR = "Ergo reasoning and tool calls are framed by CONTROL token ids, which decoded text does not carry"
_COMPLETION_ONLY_ERROR = (
    "Ergo tokenizer has no CONTROL pieces; serves /generate and /v1/completions only."
)
_JOINED = object()


class ErgoChatEncodingAdapter:
    collects_openai_media = False
    history_tool_call_arguments = "strict"
    renders_response_format = False
    uncounted_prompt_tokens = 0
    wire = OPENAI_CHAT_WIRE
    native_encoder = None

    def __init__(self, *, tokenizer, reasoning_parser, tool_call_parser, chat_hooks):
        if (reasoning_parser, tool_call_parser) != ADAPTER_OUTPUT_PARSERS["ergo"]:
            raise ValueError(
                f"Ergo requires ergo parsers; got --reasoning-parser {reasoning_parser!r} "
                f"and --tool-call-parser {tool_call_parser!r}. Leave both unset."
            )
        self._tokenizer, self._hooks = tokenizer, chat_hooks

    @property
    def output(self) -> ErgoChatEncodingAdapter:
        return self

    def validate_request(self, request: ChatCompletionRequest) -> Optional[str]:
        return None if self._tokenizer.control_protocol else _COMPLETION_ONLY_ERROR

    @staticmethod
    def joined_assistant_indices(msgs: Sequence[Mapping[str, Any]]) -> frozenset[int]:
        joined, calls = set(), False
        for i, m in enumerate(msgs):
            if not isinstance(m, Mapping) or m.get("role") != "assistant":
                calls = False
                continue
            p = msgs[i - 1] if i > 0 else None
            if isinstance(p, Mapping) and p.get("role") == "assistant":
                r = p.get("reasoning_content") and not (
                    p.get("content") or p.get("tool_calls")
                )
                if calls or r or m.get("reasoning_content") or m.get("tool_calls"):
                    joined.add(i)
            calls = calls or bool(m.get("tool_calls"))
        return frozenset(joined)

    def encode_messages(self, *, messages, request, tools, thinking, image_data):
        return encode_messages(
            messages,
            tokenizer=self._tokenizer,
            tools=tools,
            thinking=thinking,
            continue_final_message=request.continue_final_message,
            joined_indices=request._joined_assistant_indices,
        )

    def parse_chat_response(self, *, request, output_ids, finish_reason):
        d = self._new_chat_parser(request).finish(
            output_ids, finish_reason, keep_matched_stop=request.no_stop_trim
        )
        if not d.tool_calls:
            return d.reasoning or None, d.content, None, finish_reason
        if finish_reason["type"] == "stop":
            finish_reason = {**finish_reason, "type": "tool_calls", "matched": None}
        calls = self._chat_tool_calls(d.tool_calls, request)
        return d.reasoning or None, d.content, calls, finish_reason

    def stream_chat_chunks(
        self,
        *,
        content,
        index,
        request,
        created,
        parser_dict,
        has_tool_calls,
        choice_logprobs,
        finish_reason_type,
        usage,
    ) -> list[str]:
        meta = content["meta_info"]
        parser = parser_dict.setdefault(index, self._new_chat_parser(request))
        new_ids = select_new_output_ids(
            output_ids=content["output_ids"],
            num_consumed_tokens=parser.num_consumed_tokens,
            completion_tokens=meta["completion_tokens"],
            finish_reason_type=finish_reason_type,
            incremental=get_serving().incremental_streaming_output,
        )
        keep = request.no_stop_trim
        delta = (
            parser.feed(new_ids)
            if finish_reason_type is None
            else parser.finish(new_ids, meta["finish_reason"], keep_matched_stop=keep)
        )
        if delta.tool_calls:
            has_tool_calls[index] = True
        chunks: list[str] = []
        items = delta.segments or ((("", ""),) if choice_logprobs is not None else ())
        for kind, val in items:
            calls = (
                self._chat_tool_calls((val,), request) if kind == "tool_call" else []
            )
            chunks.extend(
                token_output_sse_chunks(
                    chunk_id=meta["id"],
                    created=created,
                    model=request.model,
                    index=index,
                    usage=usage,
                    logprobs=choice_logprobs,
                    reasoning=val if kind == "reasoning" else "",
                    content=val if kind == "content" else "",
                    tool_calls=calls,
                )
            )
            choice_logprobs = None
        return chunks

    def _resp_parser(self, *, require_reasoning, **kw):
        return ErgoOutputParser(
            self._tokenizer, starts_in_reasoning=require_reasoning, **kw
        )

    def parse_responses_segments(
        self, *, request, output_ids, finish_reason, output_logprobs=None, **kw
    ):
        parser = self._resp_parser(**kw)
        d = parser.finish(output_ids, finish_reason, keep_matched_stop=False)
        lp, out = output_logprobs, []
        for (k, v), sp in zip(d.segments, parser._spans):
            seg_lp = None
            if k == "content" and lp is not None:
                seg_lp = [lp[i] for _, i in sp if i < len(lp)]
            out.append((k, _tool_item(v) if k == "tool_call" else v, seg_lp))
        return tuple(out)

    def parse_responses_output(self, *, request, **kwargs):
        segs = self.parse_responses_segments(request=request, **kwargs)
        r = "".join(v for k, v, _ in segs if k == "reasoning")
        c = "".join(v for k, v, _ in segs if k == "content")
        return r, c, [v for k, v, _ in segs if k == "tool_call"]

    def new_responses_stream(self, *, request, **kw) -> ErgoResponsesStream:
        s = _request_stops(request)
        return ErgoResponsesStream(self._resp_parser(stop=s, **kw))

    def separate_reasoning_text(self, text: str):
        raise HTTPException(HTTPStatus.BAD_REQUEST, _TEXT_PARSING_ERROR)

    def parse_function_call_text(self, text: str, tools: list[Tool]):
        raise HTTPException(HTTPStatus.BAD_REQUEST, _TEXT_PARSING_ERROR)

    def _new_chat_parser(self, req: ChatCompletionRequest) -> ErgoOutputParser:
        cont = continues_final_assistant(
            last_role=req.messages[-1].role if req.messages else None,
            continue_final_message=req.continue_final_message,
        )
        return ErgoOutputParser(
            self._tokenizer,
            starts_in_reasoning=self._hooks.thinking_requested(req) and not cont,
            parse_tool_calls=self._hooks.tool_call_parsing_active(req),
            separate_reasoning=req.separate_reasoning,
            stop=_request_stops(req),
            ignore_eos=req.ignore_eos,
        )

    def _chat_tool_calls(self, calls, req: ChatCompletionRequest) -> list[ToolCall]:
        h, tid = self._hooks.history_tool_calls_count(req), self._hooks.tool_call_id
        return [
            ToolCall(
                id=tid(ToolCallItem(tool_index=c.index, name=c.name, parameters=""), h),
                index=c.index,
                function=FunctionResponse(name=c.name, arguments=c.arguments),
            )
            for c in calls
        ]


class ErgoResponsesStream:
    def __init__(self, parser: ErgoOutputParser):
        self._parser = parser
        self._incremental = get_serving().incremental_streaming_output

    def _step_delta(self, chunk: dict[str, Any], fr: Optional[dict[str, Any]]):
        meta = chunk["meta_info"]
        new_ids = select_new_output_ids(
            output_ids=chunk.get("output_ids") or [],
            num_consumed_tokens=self._parser.num_consumed_tokens,
            completion_tokens=meta["completion_tokens"],
            finish_reason_type=fr["type"] if fr else None,
            incremental=self._incremental,
        )
        if fr is None:
            return self._parser.feed(new_ids)
        return self._parser.finish(new_ids, fr, keep_matched_stop=False)

    def step(self, chunk: dict[str, Any], finish_reason: Optional[dict[str, Any]]):
        d = self._step_delta(chunk, finish_reason)
        return d.reasoning, d.content, [_tool_item(c) for c in d.tool_calls]

    def step_segments(self, chunk: dict[str, Any], fr: Optional[dict[str, Any]]):
        return tuple(
            (k, _tool_item(v) if k == "tool_call" else v)
            for k, v in self._step_delta(chunk, fr).segments
        )


def _request_stops(req: Any) -> tuple[str, ...]:
    s = getattr(req, "stop", None)
    s = (s,) if isinstance(s, str) else (s or ())
    return tuple(x for x in s if x)


def _tool_item(c: ErgoToolCall) -> ToolCallItem:
    return ToolCallItem(tool_index=c.index, name=c.name, parameters=c.arguments)


DEFAULT_SYSTEM_PROMPT = (
    "You are Ergo, a model built by Amazon. You are a helpful agent that is good "
    "at everything. Do not present yourself as a real human being; act as a "
    "helpful assistant."
)

_SPEAKER_LABELS = dict(
    zip(
        "system developer user assistant tool function".split(),
        "System System User Assistant CodeExecutor CodeExecutor".split(),
    )
)


def encode_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    tokenizer: ErgoTokenizer,
    tools=None,
    thinking: bool = True,
    continue_final_message: bool = False,
    joined_indices: Collection[int] = (),
) -> list[int]:
    p = tokenizer.control_protocol
    if p is None:
        raise ValueError(_COMPLETION_ONLY_ERROR)
    msgs = [dict(m) for m in messages]
    for i in joined_indices:
        if 0 < i < len(msgs) and msgs[i]["role"] == "assistant" == msgs[i - 1]["role"]:
            msgs[i][_JOINED] = True
    ordered = _order_tool_results(msgs)
    if not any(m["role"] in ("system", "developer") for m in messages):
        ordered.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
    cont = continues_final_assistant(
        last_role=ordered[-1]["role"], continue_final_message=continue_final_message
    )
    out: list[int] = []
    pending_tools = list(tools or [])
    for idx, msg in enumerate(ordered):
        role = msg["role"]
        if role not in _SPEAKER_LABELS:
            raise ValueError(f"Unsupported Ergo chat role: {role!r}")
        joined = bool(msg.get(_JOINED))
        if not joined:
            pre = tokenizer.encode("\n") if out else ()
            out += [*pre, *tokenizer.encode(_SPEAKER_LABELS[role]), p.open_id]
        if role == "assistant":
            out += _encode_assistant_body(msg, tokenizer, joined=joined)
        else:
            text = _content_to_text(msg.get("content"), role=role)
            if role in ("system", "developer") and pending_tools:
                # Concatenate before tokenizing so trailing "\n" merges as in training.
                text += _format_tool_definitions(pending_tools)
                pending_tools = []
            out += tokenizer.encode(text)
        nxt = ordered[idx + 1] if idx + 1 < len(ordered) else None
        if not (nxt and nxt.get(_JOINED)) and not (cont and nxt is None):
            out.append(p.close_id)
    if not cont:
        out += [*tokenizer.encode("\nAssistant"), p.open_id, p.reasoning_open_id]
        if not thinking:
            out.append(p.reasoning_close_id)
    return out


def _order_tool_results(messages: list[dict]) -> list[dict]:
    # CONTROL framing pairs results by position, so every run must cover all calls.
    ordered, i = [], 0
    while i < len(messages):
        msg = messages[i]
        if msg["role"] in ("tool", "function"):
            raise ValueError("Ergo tool results must follow assistant tool calls")
        ordered.append(msg)
        i += 1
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
            nc, nr = len(calls), len(res)
            raise ValueError(f"Ergo tool-result run requires {nc} results; got {nr}")
        rids = [r.get("tool_call_id") for r in res]
        if all(x is None for x in rids):
            ordered.extend(res)
            continue
        if any(x is None for x in rids):
            raise ValueError(
                "Ergo tool-result run must provide or omit tool_call_id on all results"
            )
        cids = [c.get("id") for c in calls]
        if None in cids or len(set(cids)) != len(cids):
            raise ValueError("Ergo assistant tool calls must have unique ids")
        if len(set(rids)) != len(rids):
            raise ValueError("Ergo tool-result run contains duplicate tool_call_id")
        if set(rids) != set(cids):
            raise ValueError(
                f"Ergo tool_call_id mismatch: expected {cids!r}, got {rids!r}"
            )
        by_id = dict(zip(rids, res))
        ordered.extend(by_id[cid] for cid in cids)
    return ordered


def _encode_assistant_body(
    msg: Mapping[str, Any], tok: ErgoTokenizer, *, joined: bool = False
) -> list[int]:
    p = tok.control_protocol
    r = _content_to_text(msg.get("reasoning_content"), role="assistant reasoning")
    c = _content_to_text(msg.get("content"), role="assistant")
    out: list[int] = []
    if r or not joined:
        out += [p.reasoning_open_id, *tok.encode(r), p.reasoning_close_id]
    out += tok.encode(c)
    for call in msg.get("tool_calls") or []:
        fn = call["function"]
        args = fn.get("arguments") or {}
        args = json.loads(args) if isinstance(args, str) else args
        if not isinstance(args, dict):
            raise ValueError("Ergo assistant tool call arguments must be a JSON object")
        d = {"name": fn["name"], "arguments": args}
        js = json.dumps(d, ensure_ascii=False, separators=(",", ":"))
        out += [p.function_open_id, *tok.encode(js), p.function_close_id]
    return out


def _content_to_text(content: Any, *, role: str) -> str:
    if content is None or isinstance(content, str):
        return content or ""
    if not isinstance(content, list):
        raise ValueError(f"Ergo {role} content must be a string or a list of parts")
    out = []
    for p in content:
        if isinstance(p, str):
            out.append(p)
        elif p.get("type") == "text":
            out.append(p["text"])
        else:
            t = p.get("type")
            raise ValueError(f"Ergo {role} supports text parts only, got {t!r}")
    return "".join(out)


def _format_tool_definitions(tools: Sequence[Mapping[str, Any]]) -> str:
    ts = [_tool_definition(t) for t in tools]
    payload = json.dumps(ts, ensure_ascii=False, separators=(",", ":"))
    return f"\nThe tool definition is:\n\n```json\n{payload}\n```"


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
    fn_d = {"name": name, "description": desc, "parameters": params}
    return {"type": "function", "function": fn_d}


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
    def __init__(
        self,
        tokenizer: ErgoTokenizer,
        *,
        starts_in_reasoning: bool,
        parse_tool_calls: bool,
        separate_reasoning: bool = True,
        stop: Sequence[str] = (),
        ignore_eos: bool = False,
    ):
        self._tok = tokenizer
        p = self._p = tokenizer.control_protocol
        end_ids = (p.close_id, tokenizer.eos_token_id)
        self._end_ids = () if ignore_eos else end_ids
        c = (p.open_id, p.reasoning_open_id, p.reasoning_close_id)
        f = (p.function_open_id, p.function_close_id)
        extra = getattr(tokenizer, "control_token_ids", frozenset())
        self._ctrl_ids = {*end_ids, *c, *f} | extra
        self._parse_tools, self._sep_reason = parse_tool_calls, separate_reasoning
        self._in_reasoning, self._payload_ids = starts_in_reasoning, None
        self._n_calls, self._ended, self.num_consumed_tokens = 0, False, 0
        self._pos, self._upos, self._ppos = 0, [], []
        self._spans: list[list[tuple[int, int]]] = []
        self._ctx_ids, self._undecoded, self._pending = [], [], []
        self._hold = max(0, max((len(s) for s in stop), default=0) - 1)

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
        return self._tok.decode([*ctx, *suffix])[len(self._tok.decode(ctx)) :]

    def finish(self, token_ids=(), finish_reason=None, *, keep_matched_stop=False):
        self.num_consumed_tokens += len(token_ids)
        self._spans = []
        if self._ended:
            return ErgoOutputDelta()
        ids, self._pending = self._pending + list(token_ids), []
        m = (finish_reason or {}).get("matched")
        if isinstance(m, int) and not keep_matched_stop and ids and ids[-1] == m:
            if m not in self._ctrl_ids:
                ids = ids[:-1]
        is_str = isinstance(m, str) and bool(m) and bool(ids)
        pre = self._ctx_ids + self._undecoded + ids[:-1]
        tail = len(self._decode_suffix(pre, ids[-1:])) if is_str else 0
        segs: list[tuple[str, str | ErgoToolCall]] = []
        self._consume(ids, segs)
        self._finish(segs)
        if is_str and segs and segs[-1][0] in ("reasoning", "content"):
            k, txt = segs[-1]
            cut = txt.find(m, max(0, len(txt) - (tail + len(m) - 1)))
            if cut != -1:
                cut += len(m) if keep_matched_stop else 0
                segs[-1:] = [(k, txt[:cut])] if cut else []
                sp = self._spans[-1]
                self._spans[-1:] = [[x for x in sp if x[0] < cut]] if cut else []
        return _build_delta(segs)

    def _release_pending(self) -> list[int]:
        if not self._hold:
            ready, self._pending = self._pending, []
            return ready
        b, p = self._ctx_ids + self._undecoded, self._pending
        h = len(p)
        while h > 0 and len(self._decode_suffix(b + p[:h], p[h:])) < self._hold:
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
                    self._add(segs, "reasoning", *self._flush())
                    self._in_reasoning = False
                elif tid != p.reasoning_open_id:
                    self._add(segs, "reasoning", *self._dec(tid, pos))
            elif self._payload_ids is not None:
                if tid != p.function_close_id:
                    self._payload_ids.append(tid)
                    self._ppos.append(pos)
                else:
                    payload, ppos = self._tok.decode(self._payload_ids), self._ppos
                    self._payload_ids, self._ppos = None, []
                    if (call := self._parse_call(payload)) is None:
                        self._add(segs, "content", payload, ppos)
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
        if not self._parse_tools:
            return None
        try:
            v = json.loads(payload)
        except json.JSONDecodeError:
            return None
        if not isinstance(v, dict):
            return None
        name, args = v.get("name"), v.get("arguments")
        if not (isinstance(name, str) and isinstance(args, dict)):
            return None
        return ErgoToolCall(self._n_calls, name, json.dumps(args, ensure_ascii=False))

    def _finish(self, segs: list) -> None:
        k = "reasoning" if self._in_reasoning else "content"
        self._add(segs, k, *self._flush())
        if self._payload_ids is not None:
            self._add(segs, "content", self._tok.decode(self._payload_ids), self._ppos)
            self._payload_ids, self._ppos = None, []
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
        out, ppos = self._decode_suffix(self._ctx_ids, self._undecoded), self._upos
        self._ctx_ids, self._undecoded, self._upos = [], [], []
        return out, ppos


def _build_delta(segs: list[tuple[str, str | ErgoToolCall]]) -> ErgoOutputDelta:
    r = "".join(v for k, v in segs if k == "reasoning")
    c = "".join(v for k, v in segs if k == "content")
    return ErgoOutputDelta(
        r, c, tuple(v for k, v in segs if k == "tool_call"), tuple(segs)
    )
