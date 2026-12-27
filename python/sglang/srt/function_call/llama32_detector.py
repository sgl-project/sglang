import json
import logging
from json.decoder import WHITESPACE
from typing import List

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    StructureInfo,
    _GetInfoFunc,
)
from sglang.srt.function_call.utils import safe_literal_eval

logger = logging.getLogger(__name__)

_PY_LITERALS = {"True": "true", "False": "false", "None": "null"}
_NUMBER_CHARS = frozenset("0123456789+-.eE_xXoObBjJ")


def _string_to_json(literal: str) -> str:
    """A complete Python string literal spelled as a JSON string."""
    if literal[0] == '"':
        try:
            json.loads(literal)
            return literal
        except json.JSONDecodeError:
            pass
    try:
        value = safe_literal_eval(literal)
    except Exception:
        return literal
    return json.dumps(value, ensure_ascii=False) if isinstance(value, str) else literal


def _token_to_json(token: str, is_key: bool) -> str:
    """A complete Python number or True/False/None token spelled as JSON, as a
    quoted string when it is a dict key, the way json.dumps writes the key."""
    if token in _PY_LITERALS:
        value = {"True": True, "False": False, "None": None}[token]
    else:
        try:
            json.loads(token)
            value = token if not is_key else safe_literal_eval(token)
        except (json.JSONDecodeError, ValueError):
            try:
                value = safe_literal_eval(token)
            except Exception:
                return token
            if not isinstance(value, (int, float)):
                return token
    if is_key:
        try:
            return json.dumps(next(iter(json.loads(json.dumps({value: 0})))))
        except (TypeError, ValueError):
            return token
    return value if isinstance(value, str) else json.dumps(value)


# Inside a call's braces, Python strings, True/False/None and non-string keys
# become JSON. A string or token cut off at the end is left as is, so the result
# does not depend on how the text was chunked and converting it again changes nothing.
def _python_literals_to_json(text: str) -> str:
    out = []
    i, n, depth = 0, len(text), 0
    while i < n:
        ch = text[i]
        if ch in "\"'":
            j = i + 1
            while j < n and text[j] != ch:
                j += 2 if text[j] == "\\" else 1
            if j >= n or depth == 0:
                out.append(text[i : j + 1])
            else:
                out.append(_string_to_json(text[i : j + 1]))
            i = j + 1
            continue
        if depth > 0 and (ch.isalnum() or ch in "_-"):
            j = i
            while j < n and (text[j].isalnum() or text[j] in _NUMBER_CHARS):
                j += 1
            token = text[i:j]
            k = j
            while k < n and text[k].isspace():
                k += 1
            if k >= n:
                out.append(token)  # still streaming: its role is not known yet
            else:
                out.append(_token_to_json(token, is_key=text[k] == ":"))
            i = j
            continue
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth = max(depth - 1, 0)
        out.append(ch)
        i += 1
    return "".join(out)


_SIMPLE_PARAMETER_SCHEMA_KEYS = {
    "type",
    "properties",
    "required",
    "additionalProperties",
    "maxProperties",
    "title",
    "description",
    "default",
    "examples",
    "$schema",
}


def _is_parameterless_tool(name: str, tools: List[Tool]) -> bool:
    for tool in tools:
        if tool.function.name == name:
            schema = tool.function.parameters
            if not isinstance(schema, dict):
                return schema is None

            max_properties = schema.get("maxProperties", 0)
            # Other schema keywords can introduce inputs even with empty properties.
            return (
                schema.keys() <= _SIMPLE_PARAMETER_SCHEMA_KEYS
                and schema.get("type", "object") == "object"
                and schema.get("properties", {}) == {}
                and schema.get("required", []) == []
                and schema.get("additionalProperties", False) is False
                # Distinguish JSON numeric zero (0 or 0.0) from False.
                and type(max_properties) in (int, float)
                and max_properties == 0
            )
    return False


class Llama32Detector(BaseFormatDetector):
    """
    Detector for Llama 3.2 models with json tool call format.

    Format Structure:
    ```
    <python_tag>{"name":"xxx", "arguments":{...}}
    ```
    """

    def __init__(self):
        super().__init__()
        self.bot_token = "<|python_tag|>"
        # NOTE: technically Llama3.2 doesn't support well with parallel tool calls
        # They need specific prompt engineering to support parallel tool calls
        # Here we use ';' as the separator, which might have compatibility issues
        # if users define to use a different separator in their prompt
        self.tool_call_separator = ";"

    def _convert_python_dict_to_json(self, text: str) -> str:
        """Convert Python dict strings to JSON format."""
        try:
            parsed = safe_literal_eval(text.strip())
            if isinstance(parsed, dict):
                return json.dumps(parsed, ensure_ascii=False)
        except:
            pass
        return text

    def supports_json_answer_or_tools(self) -> bool:
        # has_tool_call() matches bare "{" without <|python_tag|>, colliding with JSON answers.
        return False

    def has_tool_call(self, text: str) -> bool:
        """Check if the text contains a Llama 3.2 format tool call."""
        # depending on the prompt format the Llama model may or may not
        # prefix the output with the <|python_tag|> token
        return "<|python_tag|>" in text or text.startswith("{")

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """Parse function calls from text, handling multiple JSON objects."""
        if "<|python_tag|>" not in text and not text.startswith("{"):
            return StreamingParseResult(normal_text=text, calls=[])

        if "<|python_tag|>" in text:
            normal_text, action_text = text.split("<|python_tag|>", maxsplit=1)
        else:
            normal_text, action_text = "", text

        decoder = json.JSONDecoder()
        idx = 0
        last_call_end = None
        after_invalid_name = False
        safe_idx = idx  # End of the last tool call and its optional separator.
        all_actions = []
        action_text_len = len(action_text)
        while idx < action_text_len:
            unseparated = idx == last_call_end
            idx = WHITESPACE.match(action_text, idx).end()
            if action_text.startswith(self.bot_token, idx):
                idx += len(self.bot_token)
                continue
            # Python literals can include leading comments. Never parse past prose.
            if idx == action_text_len or action_text[idx] != "{":
                break
            try:
                obj, end = decoder.raw_decode(action_text, idx)
            except json.JSONDecodeError:
                # Try Python dict conversion as fallback
                obj = None
                try:
                    dict_end = idx
                    brace_count = 0
                    for i in range(idx, action_text_len):
                        if action_text[i] == "{":
                            brace_count += 1
                        elif action_text[i] == "}":
                            brace_count -= 1
                            if brace_count == 0:
                                dict_end = i + 1
                                break

                    if dict_end > idx:
                        potential_dict = action_text[idx:dict_end]
                        json_version = self._convert_python_dict_to_json(potential_dict)
                        if json_version != potential_dict:
                            obj, _ = decoder.raw_decode(json_version)
                            end = dict_end
                except json.JSONDecodeError:
                    pass

                if obj is None:
                    # Only scan ahead to recover a malformed first call.
                    if all_actions or after_invalid_name:
                        break
                    idx = action_text.find('{"name":', idx + 1)
                    if idx == -1:
                        break
                    continue

            name = obj.get("name")
            if not isinstance(name, str) or not name:
                if unseparated:
                    break
                after_invalid_name = True
                idx = WHITESPACE.match(action_text, end).end()
                if action_text.startswith(self.tool_call_separator, idx):
                    idx += len(self.tool_call_separator)
                elif action_text.startswith(self.bot_token, idx):
                    idx += len(self.bot_token)
                elif idx > end:
                    last_call_end = idx
                else:
                    break
                continue

            if unseparated:
                # Match parse_base_json's precedence when both keys are present.
                args = obj.get("parameters")
                if not args and "arguments" in obj:
                    args = obj["arguments"]
                if not isinstance(args, dict) and not (
                    obj.keys() == {"name"} and _is_parameterless_tool(name, tools)
                ):
                    break

            all_actions.append(obj)
            after_invalid_name = False
            idx = last_call_end = WHITESPACE.match(action_text, end).end()
            if action_text.startswith(self.tool_call_separator, idx):
                idx += len(self.tool_call_separator)
            safe_idx = idx

        # Only process if we found valid JSON objects
        calls = self.parse_base_json(all_actions, tools) if all_actions else []
        # Use safe_idx to avoid idx containing the last part of an invalid JSON object
        trailing_text = (
            action_text[safe_idx:].strip() if safe_idx < action_text_len else ""
        )
        return StreamingParseResult(
            normal_text=normal_text + trailing_text, calls=calls
        )

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        """Override to handle Python dict format in streaming."""
        # Parse the call in JSON spelling, as the non-streaming path does. The
        # conversion is unchanged by repeating it, so the buffer keeps it.
        self._buffer += new_text
        start = self._buffer.find(self.bot_token)
        # After a call, the next one follows the separator untagged.
        if start == -1 and (
            self._buffer.startswith("{")
            or (
                self.current_tool_id > 0
                and self._buffer.lstrip().startswith(self.tool_call_separator)
            )
        ):
            start = 0
        if start != -1:
            self._buffer = self._buffer[:start] + _python_literals_to_json(
                self._buffer[start:]
            )
        return super().parse_streaming_increment("", tools)

    def structure_info(self) -> _GetInfoFunc:
        return lambda name: StructureInfo(
            begin='<|python_tag|>{"name":"' + name + '", "arguments":',
            end="}",
            trigger="<|python_tag|>",
        )
