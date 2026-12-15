r"""Keep control-token spellings in caller text out of the prompt's control ids.

A Jinja chat template renders the conversation to one string, and encoding
that string maps every added-token spelling to its id, wherever it came from.
When a user message, a tool result or a tool schema spells one (``</think>``,
``<|im_start|>``, ``<tool_call>``, ...), the model sees the control token
itself: caller text can close the reasoning, open a tool call or start a fake
turn. Ordinary data hits it too. An agent that reads a review comment about
chat templates gets real reasoning boundaries in its context, copies them, and
its turn ends early.

Before rendering, each spelling in caller text is swapped for a placeholder
that no template rewrites. After rendering, the prompt is cut at the
placeholders: the text between them is encoded as before, so its ids do not
change, and each spelling is encoded with the base vocabulary only, as the
ordinary text it is. A request without such a spelling is encoded exactly as
before.

Cutting is only id-preserving when the normalizer and the pre-tokenizer act on
each piece independently of its place in the sequence. SentencePiece-style
backends -- a Metaspace pre-tokenizer that prepends its word separator
(``prepend_scheme="first"`` or ``"always"``) or a ``Prepend`` normalizer --
rewrite whatever starts a sequence, and so does a ByteLevel pre-tokenizer with
``add_prefix_space``, so each slice would gain a space and the mask is left off:
those tokenizers keep today's encoding.

Caller text is the content of system, developer, user and tool messages, tool
call names and arguments, and the tool schemas. An assistant message's own
content is left alone: templates parse a reasoning block out of it by its
spelling.

Gated by ``SGLANG_ENABLE_ORDINARY_TEXT_CONTENT``.
"""

import copy
import json
import logging
import re
import secrets
import weakref
from typing import Any, Dict, List, Optional, Tuple

from sglang.srt.entrypoints.openai.parallel_prompt_encode import _pre_tokenizer_safe
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Roles whose content a template renders as received.
_CALLER_ROLES = frozenset({"system", "developer", "user", "tool", "function"})

# Normalizers that rewrite the start of a sequence, so a slice cut out of the
# middle of the prompt normalizes differently from the whole text.
_UNSAFE_NORMALIZERS = frozenset({"Prepend"})

_ENCODERS: "weakref.WeakKeyDictionary[Any, Optional[_SpellingEncoder]]" = (
    weakref.WeakKeyDictionary()
)


class _SpellingEncoder:
    """The added-token spellings of a fast tokenizer and their ordinary ids."""

    def __init__(self, tokenizer: Any, backend: Any):
        self.tokenizer = tokenizer
        self.backend = backend
        spellings = sorted(
            {
                token.content
                for token in backend.get_added_tokens_decoder().values()
                if len(token.content) > 1
            },
            key=len,
            reverse=True,
        )
        self.pattern = (
            re.compile("|".join(re.escape(s) for s in spellings)) if spellings else None
        )
        self._ids: Dict[str, Optional[List[int]]] = {}

    def ordinary_ids(self, spelling: str) -> Optional[List[int]]:
        """The ids of ``spelling`` from the base vocabulary, or None when the
        backend cannot encode it that way and still decode it back."""
        if spelling in self._ids:
            return self._ids[spelling]
        ids = None
        try:
            text = spelling
            if self.backend.normalizer is not None:
                text = self.backend.normalizer.normalize_str(text)
            pieces = (
                self.backend.pre_tokenizer.pre_tokenize_str(text)
                if self.backend.pre_tokenizer is not None
                else [(text, None)]
            )
            # The pieces need not join back to the spelling: ByteLevel rewrites
            # the characters of every one of them, and the decode check below
            # compares against the spelling as it was added. What a decode check
            # alone cannot tell apart -- a word separator injected at position 0
            # that the decoder strips again -- is a backend that rewrites the
            # start of a sequence, and `_cut_safe` rejects those before an
            # encoder is built for one.
            ids = [
                t.id for piece, _ in pieces for t in self.backend.model.tokenize(piece)
            ]
            if not ids or self.tokenizer.decode(ids) != spelling:
                ids = None
        except Exception:
            ids = None
        self._ids[spelling] = ids
        return ids


def _normalizer_safe(cfg: Optional[Dict[str, Any]]) -> bool:
    if cfg is None:
        return True
    if cfg.get("type") == "Sequence":
        return all(_normalizer_safe(c) for c in cfg.get("normalizers", []))
    return cfg.get("type") not in _UNSAFE_NORMALIZERS


def _prefixes_sequence_start(cfg: Optional[Dict[str, Any]]) -> bool:
    """Whether a pre-tokenizer prepends its word separator to whatever starts a
    sequence. ByteLevel does when ``add_prefix_space`` is on, exactly like
    Metaspace with ``prepend_scheme="first"`` or ``"always"``, so every slice cut
    after a placeholder would gain a leading space. `_pre_tokenizer_safe` accepts
    ByteLevel whatever its settings are, so read them here."""
    if cfg is None:
        return False
    if cfg.get("type") == "Sequence":
        return any(_prefixes_sequence_start(c) for c in cfg.get("pretokenizers", []))
    return cfg.get("type") == "ByteLevel" and bool(cfg.get("add_prefix_space"))


def _cut_safe(backend: Any) -> bool:
    """Whether the rendered prompt can be cut at a spelling and each slice
    encoded on its own: the normalizer and the pre-tokenizer must act on each
    piece independently of its place in the sequence."""
    try:
        cfg = json.loads(backend.to_str())
    except Exception:
        logger.debug(
            "Cannot read the backend configuration of %r", backend, exc_info=True
        )
        return False
    pre_tokenizer = cfg.get("pre_tokenizer")
    return (
        _normalizer_safe(cfg.get("normalizer"))
        and _pre_tokenizer_safe(pre_tokenizer)
        and not _prefixes_sequence_start(pre_tokenizer)
    )


def _encoder_for(tokenizer: Any) -> Optional[_SpellingEncoder]:
    try:
        return _ENCODERS[tokenizer]
    except (KeyError, TypeError):
        pass
    encoder = None
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if (
        backend is not None
        and hasattr(backend, "get_added_tokens_decoder")
        and _cut_safe(backend)
    ):
        try:
            encoder = _SpellingEncoder(tokenizer, backend)
        except Exception:
            logger.debug("No ordinary-text encoder for %r", tokenizer, exc_info=True)
            encoder = None
    try:
        _ENCODERS[tokenizer] = encoder
    except TypeError:
        pass
    return encoder


class CallerTextMask:
    """Placeholders put into caller text, and how to encode the rendered prompt."""

    def __init__(self, encoder: _SpellingEncoder):
        self.encoder = encoder
        # Letters and digits only: no template filter (trim, tojson, ...) changes it.
        self.nonce = secrets.token_hex(6)
        self.spellings: List[str] = []
        self._placeholder_re = re.compile(rf"SGLANGCTRL{self.nonce}N(\d+)Q")

    def _sub(self, text: str) -> str:
        def repl(match: "re.Match[str]") -> str:
            self.spellings.append(match.group(0))
            return f"SGLANGCTRL{self.nonce}N{len(self.spellings) - 1}Q"

        return self.encoder.pattern.sub(repl, text)

    def _mask_value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self._sub(value)
        if isinstance(value, list):
            return [self._mask_value(v) for v in value]
        if isinstance(value, dict):
            return {k: self._mask_value(v) for k, v in value.items()}
        return value

    def _mask_content(self, content: Any) -> Any:
        if isinstance(content, str):
            return self._sub(content)
        if isinstance(content, list):
            out = []
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    part = {**part, "text": self._sub(part["text"])}
                out.append(part)
            return out
        return content

    def mask(
        self, messages: List[Dict[str, Any]], tools: Optional[List[Dict]]
    ) -> Tuple[List[Dict[str, Any]], Optional[List[Dict]]]:
        masked = []
        for message in messages:
            if not isinstance(message, dict):
                masked.append(message)
                continue
            message = dict(message)
            if message.get("role") in _CALLER_ROLES and "content" in message:
                message["content"] = self._mask_content(message["content"])
            if message.get("tool_calls"):
                message["tool_calls"] = self._mask_value(
                    copy.deepcopy(message["tool_calls"])
                )
            masked.append(message)
        return masked, (self._mask_value(tools) if tools else tools)

    def encode(self, rendered: str, encode_kwargs: Dict[str, Any]) -> List[int]:
        """Encode ``rendered``: the text between placeholders as before, each
        placeholder as its spelling's ordinary ids."""

        # A spelling the base vocabulary cannot round-trip keeps today's ids.
        def keep_unencodable(match: "re.Match[str]") -> str:
            spelling = self.spellings[int(match.group(1))]
            if self.encoder.ordinary_ids(spelling) is None:
                return spelling
            return match.group(0)

        rendered = self._placeholder_re.sub(keep_unencodable, rendered)
        tokenizer = self.encoder.tokenizer
        ids: List[int] = []
        pos = 0
        first = True
        for match in self._placeholder_re.finditer(rendered):
            ids += _encode(
                tokenizer, rendered[pos : match.start()], encode_kwargs, first
            )
            first = False
            ids += self.encoder.ordinary_ids(self.spellings[int(match.group(1))])
            pos = match.end()
        ids += _encode(tokenizer, rendered[pos:], encode_kwargs, first)
        return ids


def _encode(
    tokenizer: Any, text: str, encode_kwargs: Dict[str, Any], first: bool
) -> List[int]:
    if not text and not first:
        return []
    kwargs = (
        dict(encode_kwargs) if first else {**encode_kwargs, "add_special_tokens": False}
    )
    return list(tokenizer.encode(text, **kwargs))


def mask_caller_text(
    tokenizer: Any,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict]],
) -> Tuple[List[Dict[str, Any]], Optional[List[Dict]], Optional[CallerTextMask]]:
    """``messages`` and ``tools`` with each control-token spelling in caller
    text swapped for a placeholder, and the mask to encode the rendered
    prompt with. The mask is None, and the inputs are returned as given, when
    nothing was swapped."""
    if not envs.SGLANG_ENABLE_ORDINARY_TEXT_CONTENT.get():
        return messages, tools, None
    encoder = _encoder_for(tokenizer)
    if encoder is None or encoder.pattern is None:
        return messages, tools, None
    mask = CallerTextMask(encoder)
    masked_messages, masked_tools = mask.mask(messages, tools)
    if not mask.spellings:
        return messages, tools, None
    return masked_messages, masked_tools, mask
