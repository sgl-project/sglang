# Copyright 2026 SGLang Team
# Copyright the HuggingFace Inc. team.
# Licensed under the Apache License, Version 2.0.
"""Render and score Nemotron Decision's checkpoint-owned prompts."""

import json
import math
import re

import msgspec

from sglang.srt.configs.nemotron_decision import (
    PACKED_ATTENTION_LAYOUT,
    is_nemotron_decision,
    nemotron_decision_attention_layout,
    nemotron_decision_packing_error,
    nemotron_decision_state_end_token_id,
)
from sglang.srt.entrypoints.openai.protocol import (
    DecisionChoiceQuestion,
    DecisionScoreQuestion,
)
from sglang.srt.entrypoints.systemone.nemotron_packing import score_packed_decisions
from sglang.srt.entrypoints.systemone.protocol import NemotronDecisionRequest
from sglang.srt.runtime_context import get_device


class _RequestCache(msgspec.Struct):
    # The state is constant, but the rendered prefix can vary by question.
    state_prefix: str | None = None
    prefix_ids: dict[str, list[int]] = msgspec.field(default_factory=dict)


class NemotronDecisionEncoder:
    # Version 1 uses the generic /v1/decisions prompt, not the checkpoint template.
    prompt_format_version = 2

    def __init__(
        self, *, config, metadata, tokenizer, max_prompt_tokens, packing_error=None
    ):
        self.default_attention_layout = nemotron_decision_attention_layout(config)
        self.packing_error = packing_error
        self.tokenizer = tokenizer
        self.metadata = metadata
        self.mask_token_id = config.mask_token_id
        self.max_prompt_tokens = min(max_prompt_tokens, metadata["max_input_tokens"])
        self.label_ids = {}
        for kind, labels in metadata["labels"].items():
            ids = [
                tokenizer.encode(label, add_special_tokens=False) for label in labels
            ]
            if any(len(item) != 1 for item in ids) or len(
                {item[0] for item in ids}
            ) != len(ids):
                raise ValueError(
                    f"Nemotron Decision {kind} labels must use distinct single tokens"
                )
            self.label_ids[kind] = [item[0] for item in ids]
        controls = sorted(
            (token for token in tokenizer.get_added_vocab() if token),
            key=lambda token: (-len(token), token),
        )
        self.control_tokens = re.compile("|".join(map(re.escape, controls)) or "(?!)")
        self.state_end_token_id = nemotron_decision_state_end_token_id(config)
        self.state_end_token = ""
        self.can_reuse_state_prefix = False
        if self.state_end_token_id is not None:
            token_id = self.state_end_token_id
            added = {
                value: token for token, value in tokenizer.get_added_vocab().items()
            }
            if (
                token_id not in added
                or not added[token_id]
                or token_id == self.mask_token_id
            ):
                raise ValueError(
                    "state_end_token_id must name an added tokenizer token other than the mask token"
                )
            self.state_end_token = added[token_id]
            separator_token = tokenizer.added_tokens_decoder[token_id]
            # Reuse needs a separator that matches independently of its neighbors.
            self.can_reuse_state_prefix = (
                not separator_token.normalized
                and not separator_token.single_word
                and not any(
                    self.state_end_token in token
                    for other_id, token in added.items()
                    if other_id != token_id
                )
            )
            self._encode_content(dict(state=None, question="", options=[]), check=True)

    def resolve_attention_layout(self, read_kwargs):
        options = read_kwargs or {}
        allowed_keys = {"decision_attention_layout"}
        unknown = options.keys() - allowed_keys
        if unknown:
            raise ValueError(f"unsupported read_kwargs: {sorted(unknown)}")
        layout = options.get("decision_attention_layout", self.default_attention_layout)
        if layout not in ("state_sees_own_question", PACKED_ATTENTION_LAYOUT):
            raise ValueError(
                "read_kwargs.decision_attention_layout must be "
                "'state_sees_own_question' or 'state_sees_no_questions', "
                f"got {layout!r}"
            )
        if layout == PACKED_ATTENTION_LAYOUT:
            if self.state_end_token_id is None:
                raise ValueError(
                    "Packed reads require state_end_token_id in the checkpoint"
                )
            if self.packing_error is not None:
                raise ValueError(self.packing_error)
        return layout

    async def score(
        self,
        manager,
        prompts,
        label_token_ids,
        request,
        *,
        read_kwargs=None,
        temperature=1.0,
        lora_path=None,
    ):
        if self.resolve_attention_layout(read_kwargs) == PACKED_ATTENTION_LAYOUT:
            return await score_packed_decisions(
                manager,
                self,
                prompts,
                label_token_ids,
                request,
                self.packing_prefix(prompts[0]),
                lora_path=lora_path,
            )
        adapter = {"lora_path": lora_path} if lora_path is not None else {}
        return await manager.score_prompts(
            prompts=prompts,
            label_token_ids=label_token_ids,
            apply_softmax=True,
            request=request,
            temperature=temperature,
            return_token_logprobs=True,
            **adapter,
        )

    def validate_request(self, request):
        if len(request.questions) > self.metadata["max_questions"]:
            return f"Nemotron Decision supports at most {self.metadata['max_questions']} questions"
        for name, question in request.questions.items():
            count = 2 if question.type == "noul" else len(question.criteria)
            limit = min(
                len(self.label_ids[question.type]),
                self.metadata["max_candidates_per_read"],
            )
            if not 2 <= count <= limit:
                return f"question {name!r} needs 2–{limit} options or levels"
        return None

    def encode(
        self,
        state,
        question,
        chat_template_kwargs,
        *,
        prefix_cache: _RequestCache | None = None,
    ):
        if chat_template_kwargs:
            raise ValueError(
                "Nemotron Decision's trained prompt takes no chat_template_kwargs"
            )
        kind = question.type
        if kind == "noul":
            criteria = (
                question.criteria.model_dump(exclude_unset=True)
                if question.criteria is not None
                else {}
            )
            entries = [
                ("false", criteria.get("false", "No, the condition does not hold.")),
                ("true", criteria.get("true", "Yes, the condition holds.")),
            ]
        elif kind == "score":
            entries = list(
                zip(map(str, range(len(question.criteria))), question.criteria)
            )
        else:
            entries = list(question.criteria.items())
        labels = self.metadata["labels"][kind][: len(entries)]
        if (
            len(labels) != len(entries)
            or len(labels) > self.metadata["max_candidates_per_read"]
        ):
            raise ValueError(f"Nemotron Decision has too many {kind} candidates")
        options = [
            dict(code=code, label=name, meaning=description)
            for code, (name, description) in zip(labels, entries)
        ]
        ids = self._encode_content(
            dict(state=state, question=question.instructions, options=options),
            prefix_cache=prefix_cache,
            check=True,
        )
        if len(ids) > self.max_prompt_tokens:
            raise ValueError(
                f"the prompt has {len(ids)} tokens, limit {self.max_prompt_tokens}; a bidirectional read cannot be chunked"
            )
        label_ids = self.label_ids[kind][: len(labels)]
        # The API's boolean view is yes/no; the trained head is false/true.
        return ids, label_ids[::-1] if kind == "noul" else label_ids, []

    def encode_questions(self, state, questions, chat_template_kwargs):
        # Keep state tokens within this request, including when iterators interleave.
        prefix_cache = _RequestCache()
        for name, question in questions.items():
            try:
                yield self.encode(
                    state, question, chat_template_kwargs, prefix_cache=prefix_cache
                )
            except ValueError as error:
                raise ValueError(f"question {name!r}: {error}") from error

    def encode_decisions(self, request, chat_template_kwargs):
        questions = {}
        for question in request.questions:
            if isinstance(question, DecisionChoiceQuestion):
                kind = "choice"
                criteria = {
                    option.name: option.description for option in question.options
                }
            elif isinstance(question, DecisionScoreQuestion):
                kind, criteria = "score", question.levels
            else:
                kind = "noul"
                criteria = {
                    {"yes": "true", "no": "false"}[name]: value
                    for name, value in question.model_dump(
                        include={"yes", "no"}, exclude_unset=True
                    ).items()
                }
            questions[question.id] = dict(
                type=kind, instructions=question.question, criteria=criteria
            )
        adapted = NemotronDecisionRequest(
            model=request.model,
            state=request.input,
            questions=questions,
            chat_template_kwargs=chat_template_kwargs,
        )
        error = self.validate_request(adapted)
        if error is not None:
            raise ValueError(error)
        yield from self.encode_questions(
            adapted.state, adapted.questions, adapted.chat_template_kwargs
        )

    def calibrate(self, kind, probabilities, logprobs, temperature=1.0):
        model_temperature = self.metadata.get("temperature", {}).get(kind, 1.0)
        if model_temperature == temperature == 1.0:
            return probabilities
        maximum = max(logprobs)
        weights = [
            math.exp((value - maximum) / model_temperature / temperature)
            for value in logprobs
        ]
        total = math.fsum(weights)
        return [weight / total for weight in weights]

    def packing_prefix(self, prompt):
        # The trained separator fixes the boundary even for one question.
        return prompt[: prompt.index(self.state_end_token_id) + 1]

    def _json_content(self, value):
        text = json.dumps(value, ensure_ascii=False, allow_nan=False)
        if self.control_tokens.search(text) is None:
            return text
        return re.sub(r'"((?:[^"\\]|\\.)*)"', self._escape_literal, text)

    def _escape_literal(self, literal):
        text = literal[1]
        while True:
            escapes = list(re.finditer(r"\\(?:u[0-9a-fA-F]{4}|.)", text))
            pieces, last, position = [], 0, 0
            for match in self.control_tokens.finditer(text):
                start = match.start()
                while position < len(escapes) and escapes[position].end() <= start:
                    position += 1
                if position < len(escapes) and escapes[position].start() <= start:
                    continue
                # JSON escapes preserve the value without producing a control token.
                ch = text[start]
                escaped = (
                    f"\\u{ord(ch):04x}"
                    if ord(ch) <= 0xFFFF
                    else json.dumps(ch, ensure_ascii=True)[1:-1]
                )
                pieces.extend(
                    (
                        text[last:start],
                        escaped,
                        text[start + 1 : match.end()],
                    )
                )
                last = match.end()
            if not pieces:
                return '"' + text + '"'
            text = "".join((*pieces, text[last:]))

    def _state_prefix(self, state):
        return self._json_content(dict(state=state))[:-1] + self.state_end_token + ", "

    def _encode_content(
        self,
        content,
        *,
        prefix_cache: _RequestCache | None = None,
        check: bool = False,
    ):
        if prefix_cache is None:
            state_prefix = self._state_prefix(content["state"])
        else:
            if prefix_cache.state_prefix is None:
                prefix_cache.state_prefix = self._state_prefix(content["state"])
            state_prefix = prefix_cache.state_prefix
        question = self._json_content(
            {key: value for key, value in content.items() if key != "state"}
        )[1:]
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": ""}],
            chat_template=self.metadata["chat_template"],
            decision_content=state_prefix + question,
            tokenize=False,
            add_generation_prompt=False,
        )
        if prefix_cache is None or not self.can_reuse_state_prefix:
            ids = self.tokenizer.encode(rendered, add_special_tokens=False)
            if check:
                self._check_prompt(ids)
            return ids
        # Another added token can contain the separator text.
        if rendered.count(self.state_end_token) != 1:
            ids = self.tokenizer.encode(rendered, add_special_tokens=False)
            if check:
                self._check_prompt(ids)
            return ids
        prefix, separator, suffix = rendered.partition(self.state_end_token)
        cached = prefix_cache.prefix_ids.get(prefix) if separator else None
        if cached is not None:
            # Include the added token so its whitespace rules stay the same.
            tail = self.tokenizer.encode(separator + suffix, add_special_tokens=False)
            if tail and tail[0] == self.state_end_token_id:
                tail_ids = tail[1:]
                if check:
                    self._check_prompt(tail_ids, cached_prefix=True)
                return cached + tail_ids
        ids = self.tokenizer.encode(rendered, add_special_tokens=False)
        if check:
            self._check_prompt(ids)
        if separator and (check or ids.count(self.state_end_token_id) == 1):
            boundary = ids.index(self.state_end_token_id) + 1
            prefix_ids = ids[:boundary]
            if check or self.mask_token_id not in prefix_ids:
                prefix_cache.prefix_ids[prefix] = prefix_ids
        return ids

    def _check_prompt(self, ids, *, cached_prefix: bool = False):
        if (
            not ids
            or ids[-1] != self.mask_token_id
            or ids.count(self.mask_token_id) != 1
        ):
            raise ValueError(
                "The Decision template must produce exactly one trailing mask token"
            )
        if self.state_end_token_id is not None:
            expected = 0 if cached_prefix else 1
            if ids.count(self.state_end_token_id) != expected:
                raise ValueError(
                    "The Decision template must preserve exactly one state-end token"
                )


def create_decision_encoder(model_config, tokenizer, max_prompt_tokens):
    if tokenizer is None or not is_nemotron_decision(model_config.hf_config):
        return None
    error = nemotron_decision_packing_error(
        model_config.hf_config, model_config.dtype, get_device().device
    )
    if (
        nemotron_decision_attention_layout(model_config.hf_config)
        == PACKED_ATTENTION_LAYOUT
        and error
    ):
        raise ValueError(error)
    return NemotronDecisionEncoder(
        config=model_config.hf_config,
        metadata=model_config.nemotron_decision_config,
        tokenizer=tokenizer,
        max_prompt_tokens=max_prompt_tokens,
        packing_error=error,
    )
