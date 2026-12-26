# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""
Template detection utilities for auto-detecting reasoning and tool-call parsers.

Provides rule-based detection of reasoning mode, reasoning parser, and tool-call
parser from chat templates and tokenizer vocabularies.
"""

import logging
import os
import re
from dataclasses import dataclass, replace
from typing import Callable, Dict, Optional, Tuple

import jinja2
import jinja2.ext
import jinja2.nodes
import jinja2.sandbox

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.muse_spark_hook import muse_spark_chat_template_default
from sglang.srt.arg_groups.overrides import declare_resolution

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TemplateDetectionContext:
    template: str
    reasoning_config: Optional["ReasoningToggleConfig"]
    force_reasoning: bool
    vocab: set[str]

    def has_text(self, needle: str) -> bool:
        return needle in self.template

    def has_vocab(self, token: str) -> bool:
        return token in self.vocab

    def has_pattern(self, pattern: str, flags: int = 0) -> bool:
        return re.search(pattern, self.template, flags) is not None

    def has_vocab_pattern(self, pattern: str) -> bool:
        compiled = re.compile(pattern)
        return any(isinstance(tok, str) and compiled.search(tok) for tok in self.vocab)


@dataclass(frozen=True)
class DetectionRule:
    name: str
    value: object
    predicate: Callable[[TemplateDetectionContext], bool]


@dataclass(frozen=True)
class ReasoningToggleConfig:
    toggle_param: Optional[str] = None
    default_enabled: Optional[bool] = None
    special_case: Optional[str] = None
    effort_kwarg: Optional[str] = None
    default_effort: Optional[str] = None
    # Whether the template also applies default_effort to an explicit None.
    default_effort_covers_null: bool = False
    supports_low_effort: bool = True

    @property
    def always_on(self) -> bool:
        return self.special_case == "always"


class _GenerationTagExtension(jinja2.ext.Extension):
    """Parse-only support for the ``{% generation %}`` blocks emitted by
    transformers chat templates (assistant token masking). Needed so the
    toggle-default parser below can build an AST for templates that use it."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.Scope(body).set_lineno(lineno)


def _parse_template(template: str) -> Optional[jinja2.nodes.Template]:
    try:
        env = jinja2.Environment(
            extensions=[jinja2.ext.loopcontrols, _GenerationTagExtension]
        )
        return env.parse(template)
    except Exception:
        # Malformed or pathologically nested templates must not abort startup.
        return None


def _hunyuan_supports_low_effort(template: str) -> bool:
    # Preserve Hy3 behavior unless the template explicitly restricts effort.
    tree = _parse_template(template)
    if tree is None:
        return True
    for test in tree.find_all(jinja2.nodes.Compare):
        if (
            isinstance(test.expr, jinja2.nodes.Name)
            and test.expr.name == "reasoning_effort"
            and len(test.ops) == 1
            and test.ops[0].op == "notin"
            and isinstance(test.ops[0].expr, jinja2.nodes.List)
        ):
            items = test.ops[0].expr.items
            if all(isinstance(item, jinja2.nodes.Const) for item in items):
                allowed = [item.value for item in items]
                if "high" in allowed and "no_think" in allowed:
                    return "low" in allowed
    return True


def _unset_guard_covers_none(test: jinja2.nodes.Node, param: str) -> Optional[bool]:
    """For ``param is not defined [or param is none]`` in either order, whether
    the ``is none`` term is present; None for any other test."""
    terms = [test.left, test.right] if isinstance(test, jinja2.nodes.Or) else [test]
    undefined = [
        isinstance(t, jinja2.nodes.Not)
        and isinstance(t.node, jinja2.nodes.Test)
        and t.node.name == "defined"
        and isinstance(t.node.node, jinja2.nodes.Name)
        and t.node.node.name == param
        for t in terms
    ]
    is_none = [
        isinstance(t, jinja2.nodes.Test)
        and t.name == "none"
        and isinstance(t.node, jinja2.nodes.Name)
        and t.node.name == param
        for t in terms
    ]
    if not any(undefined) or not all(u or n for u, n in zip(undefined, is_none)):
        return None
    return any(is_none)


def _template_omission_default(template: str, param: str) -> Optional[Tuple[str, bool]]:
    """The constant a top-level ``{% if param is not defined %}{% set param =
    '…' %}{% endif %}`` assigns, if nothing else binds ``param`` or reads it
    earlier; only then does passing that value render the same as omitting it.
    The flag says whether the guard also assigns it over an explicit None."""
    tree = _parse_template(template)
    if tree is None:
        return None
    bindings = [
        node
        for node in tree.find_all(jinja2.nodes.Name)
        if node.name == param and node.ctx in ("store", "param")
    ]
    if len(bindings) != 1:
        return None
    for node in tree.body:
        covers_none = (
            _unset_guard_covers_none(node.test, param)
            if isinstance(node, jinja2.nodes.If)
            else None
        )
        if (
            covers_none is not None
            and not node.elif_
            and not node.else_
            and len(node.body) == 1
            and isinstance(node.body[0], jinja2.nodes.Assign)
            and node.body[0].target is bindings[0]
            and isinstance(node.body[0].node, jinja2.nodes.Const)
            and isinstance(node.body[0].node.value, str)
        ):
            return node.body[0].node.value, covers_none
        if any(name.name == param for name in node.find_all(jinja2.nodes.Name)):
            return None
    return None


def _has_toggle_default_assignment(
    ctx: TemplateDetectionContext, param: str, default: bool
) -> bool:
    """True if a guarded assignment or Jinja's ``default`` filter (or its ``d``
    alias) gives ``param`` working-toggle semantics and the given default,
    e.g. ``{%- set enable_thinking = enable_thinking | default(false) -%}``
    (Laguna-XS-2.1) or ``default(true)`` (Laguna-S-2.1).

    Matches on the parsed ``Filter`` node, so comments, ``{% raw %}`` blocks,
    and string literals cannot shadow a live assignment. Boolean-mode handling:
    ``default(x, false)`` is equivalent to ``default(x)``; ``default(false,
    true)`` still maps False -> False and True -> True, so it is a working
    default-off toggle; only ``default(true, true)`` collapses the toggle
    (an explicit False is replaced by True) and is not matched.
    """
    tree = _parse_template(ctx.template)
    if tree is None:
        return False
    guarded_default = _get_guarded_toggle_default(tree, param)
    if guarded_default is not None:
        return guarded_default is default
    for node in tree.find_all(jinja2.nodes.Filter):
        if node.name not in ("default", "d") or node.dyn_args or node.dyn_kwargs:
            continue
        if not isinstance(node.node, jinja2.nodes.Name) or node.node.name != param:
            continue
        args = list(node.args)
        kwargs = {kw.key: kw.value for kw in node.kwargs}
        if not args or not isinstance(args[0], jinja2.nodes.Const):
            continue
        default_value = args[0].value
        if not isinstance(default_value, bool):
            continue
        boolean_arg = args[1] if len(args) > 1 else kwargs.get("boolean")
        if boolean_arg is not None and not isinstance(boolean_arg, jinja2.nodes.Const):
            continue
        boolean_mode = bool(boolean_arg.value) if boolean_arg is not None else False
        if boolean_mode and default_value:
            # default(true, true): any falsy value is replaced by True, so an
            # explicit enable_thinking=false still renders thinking on -- the
            # assignment is not a working toggle.
            continue
        if default_value is default:
            return True
    return False


def _get_guarded_toggle_default(tree, param) -> Optional[bool]:
    # Only infer a single binding; competing writes and nested scopes are not
    # evaluated. The existing rules handle other template conventions.
    writes = [
        node
        for node in tree.find_all(jinja2.nodes.Name)
        if node.name == param and node.ctx == "store"
    ]
    if len(writes) != 1:
        return None
    for guard in tree.body:
        if not isinstance(guard, jinja2.nodes.If) or guard.else_ or guard.elif_:
            continue
        test = guard.test
        negated = isinstance(test, jinja2.nodes.Not)
        if negated:
            test = test.node
        if not (
            isinstance(test, jinja2.nodes.Test)
            and isinstance(test.node, jinja2.nodes.Name)
            and test.node.name == param
            and (
                (test.name == "defined" and negated)
                or (test.name == "undefined" and not negated)
            )
        ):
            continue
        for statement in guard.body:
            if (
                isinstance(statement, jinja2.nodes.Assign)
                and statement.target is writes[0]
                and isinstance(statement.node, jinja2.nodes.Const)
                and isinstance(statement.node.value, bool)
            ):
                return statement.node.value
    return None


# ---------------------------------------------------------------------------
# Reasoning mode rules (detect toggle config from template)
# ---------------------------------------------------------------------------

REASONING_MODE_RULES = (
    DetectionRule(
        name="k2_v3_reasoning_effort",
        value=ReasoningToggleConfig(special_case="always"),
        predicate=lambda ctx: (
            ctx.has_text("<ifm|think>")
            and ctx.has_text("<ifm|think_fast>")
            and ctx.has_text("reasoning_effort")
        ),
    ),
    DetectionRule(
        name="gpt_oss_channel_markers",
        value=ReasoningToggleConfig(special_case="always"),
        predicate=lambda ctx: ctx.has_text("<|channel|>"),
    ),
    DetectionRule(
        name="force_reasoning_pattern",
        value=ReasoningToggleConfig(special_case="always"),
        predicate=lambda ctx: (
            ctx.has_pattern(r"<\|im_start\|>assistant\\n<think>\\n")
            and not ctx.has_text("enable_thinking")
            and not ctx.has_text("thinking")
        ),
    ),
    DetectionRule(
        name="glm53_always_think",
        value=ReasoningToggleConfig(special_case="always"),
        # GLM-5.3's generation prompt opens <think>, so the output carries no
        # opening tag; lambda because _is_glm53 is defined below.
        predicate=lambda ctx: _is_glm53(ctx),
    ),
    DetectionRule(
        name="mistral_reasoning_effort",
        value=ReasoningToggleConfig(special_case="mistral"),
        predicate=lambda ctx: (
            ctx.has_text("reasoning_effort") and ctx.has_text("[THINK]")
        ),
    ),
    DetectionRule(
        name="hunyuan_reasoning_effort",
        value=ReasoningToggleConfig(special_case="hunyuan_effort"),
        predicate=lambda ctx: (
            ctx.has_text("reasoning_effort")
            and ctx.has_text("reasoning_mode_token")
            and ctx.has_text("no_think")
        ),
    ),
    DetectionRule(
        name="qwen4_reasoning_effort",
        value=ReasoningToggleConfig(
            toggle_param="enable_thinking", default_enabled=True
        ),
        # Thinking is on unless enable_thinking is false or reasoning_effort is
        # "off"; serving folds the effort into the toggle. Lambda because
        # _is_qwen4 is defined below.
        predicate=lambda ctx: _is_qwen4(ctx),
    ),
    DetectionRule(
        name="explicit_enable_thinking_default_false",
        value=ReasoningToggleConfig(
            toggle_param="enable_thinking", default_enabled=False
        ),
        predicate=lambda ctx: _has_toggle_default_assignment(
            ctx, "enable_thinking", False
        ),
    ),
    DetectionRule(
        name="nemotron_3_super_low_effort",
        value=ReasoningToggleConfig(
            toggle_param="enable_thinking",
            default_enabled=True,
            effort_kwarg="low_effort",
        ),
        predicate=lambda ctx: (
            ctx.has_text("low_effort") and ctx.has_text("truncate_history_thinking")
        ),
    ),
    DetectionRule(
        name="enable_thinking_default_true",
        value=ReasoningToggleConfig(
            toggle_param="enable_thinking", default_enabled=True
        ),
        predicate=lambda ctx: (
            ctx.has_pattern(
                r"set\s+enable_thinking\s*=\s*enable_thinking\s+if\s+enable_thinking\s+is\s+defined\s+else\s+(?:true|True|['\"]hybrid['\"])"
            )
            or ctx.has_pattern(
                r"enable_thinking\s+is\s+defined\s+and\s+(?:enable_thinking\s+is\s+false|not\s+enable_thinking)"
            )
            or ctx.has_pattern(
                r"enable_thinking\s+is\s+not\s+defined\s+or\s+enable_thinking"
            )
            or ctx.has_pattern(r"namespace\([^)]*enable_thinking\s*=\s*true")
            or _has_toggle_default_assignment(ctx, "enable_thinking", True)
        ),
    ),
    DetectionRule(
        name="explicit_thinking_default_false",
        value=ReasoningToggleConfig(toggle_param="thinking", default_enabled=False),
        predicate=lambda ctx: _has_toggle_default_assignment(ctx, "thinking", False),
    ),
    DetectionRule(
        name="thinking_default_true",
        value=ReasoningToggleConfig(toggle_param="thinking", default_enabled=True),
        predicate=lambda ctx: (
            ctx.has_pattern(
                r"set\s+thinking\s*=\s*thinking\s+if\s+thinking\s+is\s+defined\s+else\s+(?:true|True)"
            )
            or ctx.has_pattern(
                r"thinking\s+is\s+defined\s+and\s+(?:thinking\s+is\s+false|not\s+thinking)"
            )
            or ctx.has_pattern(r"thinking\s+is\s+not\s+defined\s+or\s+thinking")
            or ctx.has_pattern(r"namespace\([^)]*thinking\s*=\s*true")
            or _has_toggle_default_assignment(ctx, "thinking", True)
        ),
    ),
)


# ---------------------------------------------------------------------------
# Shared predicates for model-family detection
# ---------------------------------------------------------------------------


def _is_apertus2509(ctx):
    return ctx.has_vocab("<|inner_prefix|>")


def _is_gemma4(ctx):
    return ctx.has_text("<|channel>")


def _is_kimi(ctx):
    return ctx.has_text("◁think▷")


def _is_interns1(ctx):
    return ctx.has_text("default_thinking_sys") and ctx.reasoning_config == (
        ReasoningToggleConfig(toggle_param="enable_thinking", default_enabled=True)
    )


def _is_mistral(ctx):
    return (
        ctx.reasoning_config is not None
        and ctx.reasoning_config.special_case == "mistral"
    )


def _is_beam(ctx):
    return ctx.has_text("<|channel|>") and ctx.has_text("<rfl:parameter")


def _is_gpt_oss(ctx):
    return ctx.has_text("<|channel|>")


def _is_kimi_k2(ctx):
    return ctx.has_vocab("<|tool_calls_section_begin|>")


def _is_k2_v3(ctx):
    return (
        ctx.has_text("<ifm|think>")
        and ctx.has_text("<ifm|tool_calls>")
        and ctx.has_text("<ifm|tool_call>")
    )


def _is_granite_thinking_parser(ctx):
    # Nemotron-3 templates share the same <parameter= tool-call block, so it
    # cannot discriminate; defer_loading is Granite's deferred tool loading.
    return (
        ctx.has_text("truncate_history_thinking")
        and ctx.has_text("defer_loading")
        and ctx.reasoning_config is not None
        and ctx.reasoning_config.toggle_param == "enable_thinking"
        and ctx.reasoning_config.default_enabled is True
    )


def _is_nemotron_3(ctx):
    return ctx.has_text("truncate_history_thinking") and (
        ctx.reasoning_config is not None
        and ctx.reasoning_config.toggle_param == "enable_thinking"
        and ctx.reasoning_config.default_enabled is True
    )


def _is_glm45(ctx):
    return (
        (
            ctx.has_text("[gMASK]<sop>")
            or ctx.has_pattern(r"(?<!<)/nothink")
            or ctx.has_pattern(r"(?<!<)/think")
        )
        and ctx.has_vocab("<tool_call>")
        and ctx.reasoning_config
        == ReasoningToggleConfig(toggle_param="enable_thinking", default_enabled=True)
        and (ctx.has_vocab("<|user|>") or ctx.has_vocab("<|endoftext|>"))
    )


def _is_glm53(ctx):
    # GLM-5.3 keeps the GLM-4.5 prompt and tool-call format but replaces the
    # enable_thinking toggle with an always-on "Reasoning Effort:" header.
    return (
        ctx.has_text("[gMASK]<sop>")
        and ctx.has_text("Reasoning Effort:")
        and not ctx.has_text("enable_thinking")
        and ctx.has_text("<tool_call>")
        and ctx.has_text("<arg_key>")
        and ctx.has_text("<arg_value>")
    )


def _is_glm_family(ctx):
    return _is_glm45(ctx) or _is_glm53(ctx)


def _is_glm47(ctx):
    return _is_glm_family(ctx) and ctx.has_pattern(
        r"\{\{[-\s]*['\"]<tool_call>['\"]\s*[+~]\s*tc\.name"
    )


def _is_xml_kv_tool_call(ctx):
    # Structural signature for the GLM-4.5 / GLM-4.6 style tool-call format
    # (`<tool_call>name<arg_key>k</arg_key>\n<arg_value>v</arg_value>...</tool_call>`).
    # Matches any model whose tokenizer carries `<arg_key>` and `<arg_value>` as
    # added tokens — e.g., inclusionAI/Ring-2.6, which borrows GLM's tool-call
    # format but doesn't share the `[gMASK]<sop>` / `enable_thinking` family
    # signature checked by `_is_glm45`.
    return ctx.has_vocab("<arg_key>") and ctx.has_vocab("<arg_value>")


def _is_deepseek_v31(ctx):
    return ctx.has_text("<｜tool▁calls▁begin｜>") and ctx.has_text("<｜tool▁sep｜>")


def _is_deepseek_v32(ctx):
    return ctx.has_text("<｜DSML｜function_calls>")


def _is_deepseek_v4(ctx):
    return ctx.has_text("<｜DSML｜tool_calls>")


def _is_deepseek_v41(ctx):
    return ctx.has_text("<｜DSML｜ calls>")


def _is_hunyuan(ctx):
    # The shipping Hy3 tokenizer appends a shared suffix to each special token
    # (e.g. ``<tool_calls:opensource>``), so match the bare or suffixed form.
    tc = ctx.has_text("<tool_calls>") or ctx.has_vocab_pattern(
        r"^<tool_calls(?::[^>]+)?>$"
    )
    sep = ctx.has_text("<tool_sep>") or ctx.has_vocab_pattern(
        r"^<tool_sep(?::[^>]+)?>$"
    )
    return (
        (tc and sep)
        or (
            tc
            and ctx.reasoning_config is not None
            and ctx.reasoning_config.special_case == "hunyuan_effort"
            and ctx.has_vocab_pattern(r"^<arg_key(?::[^>]+)?>$")
            and ctx.has_vocab_pattern(r"^<arg_value(?::[^>]+)?>$")
        )
        or (ctx.has_text("reasoning_effort") and ctx.has_text("interleaved_thinking"))
    )


def _is_poolside_v1(ctx):
    has_poolside_tool_format = (
        ctx.has_text("<arg_key>")
        and ctx.has_text("<arg_value>")
        and (
            # Laguna-XS.2 spells out the tool-call format in prose;
            # Laguna-S-2.1 does not, so also key on the tool preamble both
            # template families share. The Poolside identity must not depend
            # on the enable_thinking default, which differs between families.
            ctx.has_text("unescaped XML-like object")
            or ctx.has_text("All available function signatures are listed below")
        )
    )
    return has_poolside_tool_format or (
        ctx.reasoning_config
        == ReasoningToggleConfig(toggle_param="enable_thinking", default_enabled=False)
        and not _is_hunyuan(ctx)
        and (ctx.has_text("<arg_key>") or ctx.has_vocab("<arg_key>"))
        and (ctx.has_text("<arg_value>") or ctx.has_vocab("<arg_value>"))
    )


def _is_mimo(ctx):
    # A newly detected default-off toggle alone does not identify MiMo.
    return (
        ctx.has_text("You are MiMo") or ctx.has_text("keep_all_reasoning")
    ) and ctx.reasoning_config == ReasoningToggleConfig(
        toggle_param="enable_thinking", default_enabled=False
    )


def _is_minimax(ctx):
    return ctx.has_text("<minimax:tool_call>")


def _is_minimax_m3(ctx):
    return ctx.has_text("<mm:think>") or ctx.has_text("]<]minimax[>[")


def _is_minicpm5(ctx):
    if ctx.has_vocab("<function") and ctx.has_vocab("<param"):
        return True
    return ctx.has_pattern(r"<function\s+name=") and ctx.has_pattern(r"<param\s+name=")


def _is_lfm2(ctx):
    return ctx.has_text("<|tool_call_start|>") and ctx.has_text("<|tool_call_end|>")


def _is_step3p5(ctx):
    return ctx.has_pattern(r"Step-?3(?:\.|p)?[57]", re.IGNORECASE) or (
        ctx.has_text("reasoning_effort")
        and ctx.has_text("Reasoning: ")
        and _is_qwen3_coder(ctx)
    )


def _is_step5(ctx):
    return (
        _is_step3p5(ctx)
        and ctx.has_text("preserve_thinking")
        and ctx.has_pattern(r"\{%-?\s*generation\s*-?%\}")
    )


def _is_step3(ctx):
    return ctx.has_text("<steptml:invoke") or (
        ctx.has_text("<｜tool_calls_begin｜>") and ctx.has_text("<｜tool_sep｜>")
    )


def _is_zyphra_xml(ctx):
    return ctx.has_text("<zyphra_tool_call>") and ctx.has_text("<function=")


def _is_qwen3_coder(ctx):
    return ctx.has_text("<function=") and ctx.has_text("<parameter=")


def _is_qwen4(ctx):
    # The system line every Qwen4 prompt opens with, as rendered by the
    # checkpoint's tokenizer-compat/chat_template.jinja.
    return (
        ctx.has_text("Reasoning effort is set to ")
        and ctx.has_text("preserve_thinking")
        and _is_qwen3_coder(ctx)
    )


def _is_qwen3(ctx):
    return (
        ctx.reasoning_config is not None
        and ctx.reasoning_config.toggle_param == "enable_thinking"
        and ctx.reasoning_config.default_enabled is not None
    )


def _is_ling3(ctx):
    return (
        ctx.has_text("<role>SYSTEM</role>")
        and ctx.has_text("<role>ASSISTANT</role>")
        and ctx.has_text("<|role_end|>")
        and ctx.has_text("<arg_key>")
        and ctx.has_text("<arg_value>")
    )


def _is_deepseek_v3(ctx):
    return ctx.reasoning_config == ReasoningToggleConfig(
        toggle_param="thinking", default_enabled=False
    )


def _is_deepseek_r1(ctx):
    return ctx.force_reasoning


def _is_deepseek_r1_think_tags(ctx):
    return not _is_lfm2(ctx) and (ctx.has_text("<think>") or ctx.has_text("</think>"))


def _is_gigachat35(ctx):
    return ctx.has_text("<｜GCML｜tool_calls>")


def _is_iquest_q1(ctx):
    return ctx.has_text("<|iquest_assistant|>")


# ---------------------------------------------------------------------------
# Reasoning parser rules
# ---------------------------------------------------------------------------

REASONING_PARSER_RULES = (
    DetectionRule(name="qwen4", value="qwen4", predicate=_is_qwen4),
    DetectionRule(name="iquest_q1", value="iquest_q1", predicate=_is_iquest_q1),
    DetectionRule(name="k2_horizon", value="k2_horizon", predicate=_is_k2_v3),
    DetectionRule(name="apertus2509", value="apertus2509", predicate=_is_apertus2509),
    DetectionRule(name="gemma4", value="gemma4", predicate=_is_gemma4),
    DetectionRule(name="kimi", value="kimi", predicate=_is_kimi),
    DetectionRule(name="interns1", value="interns1", predicate=_is_interns1),
    DetectionRule(name="mistral", value="mistral", predicate=_is_mistral),
    DetectionRule(name="beam", value="beam", predicate=_is_beam),
    DetectionRule(name="gpt_oss", value="gpt-oss", predicate=_is_gpt_oss),
    DetectionRule(name="kimi_k2", value="kimi_k2", predicate=_is_kimi_k2),
    DetectionRule(
        name="granite_thinking_parser",
        value="granite_thinking_parser",
        predicate=_is_granite_thinking_parser,
    ),
    DetectionRule(name="nemotron_3", value="nemotron_3", predicate=_is_nemotron_3),
    DetectionRule(name="glm45", value="glm45", predicate=_is_glm_family),
    DetectionRule(name="hunyuan", value="hunyuan", predicate=_is_hunyuan),
    DetectionRule(name="ling3", value="ling3", predicate=_is_ling3),
    DetectionRule(name="poolside_v1", value="poolside_v1", predicate=_is_poolside_v1),
    DetectionRule(name="mimo", value="mimo", predicate=_is_mimo),
    DetectionRule(name="minimax_m3", value="minimax-m3", predicate=_is_minimax_m3),
    DetectionRule(name="minimax", value="minimax", predicate=_is_minimax),
    DetectionRule(name="step5", value="step5", predicate=_is_step5),
    DetectionRule(name="step3p5", value="step3p5", predicate=_is_step3p5),
    DetectionRule(name="step3", value="step3", predicate=_is_step3),
    DetectionRule(name="qwen3", value="qwen3", predicate=_is_qwen3),
    DetectionRule(
        name="deepseek_v41", value="deepseek-v41", predicate=_is_deepseek_v41
    ),
    DetectionRule(name="deepseek_v4", value="deepseek-v4", predicate=_is_deepseek_v4),
    DetectionRule(name="deepseek_v3", value="deepseek-v3", predicate=_is_deepseek_v3),
    DetectionRule(name="gigachat35", value="gigachat35", predicate=_is_gigachat35),
    DetectionRule(
        name="deepseek_r1_force", value="deepseek-r1", predicate=_is_deepseek_r1
    ),
    DetectionRule(
        name="deepseek_r1_think_tags",
        value="deepseek-r1",
        predicate=_is_deepseek_r1_think_tags,
    ),
)

# ---------------------------------------------------------------------------
# Tool-call parser rules (reuse shared predicates, different values)
# ---------------------------------------------------------------------------

TOOL_CALL_PARSER_RULES = (
    DetectionRule(name="qwen4", value="qwen4", predicate=_is_qwen4),
    DetectionRule(name="iquest_q1", value="iquest_q1", predicate=_is_iquest_q1),
    DetectionRule(name="gigachat35", value="gigachat35", predicate=_is_gigachat35),
    DetectionRule(name="k2_horizon", value="k2_horizon", predicate=_is_k2_v3),
    DetectionRule(name="apertus2509", value="apertus2509", predicate=_is_apertus2509),
    DetectionRule(name="gemma4", value="gemma4", predicate=_is_gemma4),
    DetectionRule(name="beam", value="beam", predicate=_is_beam),
    DetectionRule(name="gpt_oss", value="gpt-oss", predicate=_is_gpt_oss),
    DetectionRule(name="kimi_k2", value="kimi_k2", predicate=_is_kimi_k2),
    DetectionRule(name="minimax_m3", value="minimax-m3", predicate=_is_minimax_m3),
    DetectionRule(name="minimax", value="minimax-m2", predicate=_is_minimax),
    DetectionRule(name="interns1", value="interns1", predicate=_is_interns1),
    DetectionRule(name="mistral", value="mistral", predicate=_is_mistral),
    DetectionRule(name="deepseek_v41", value="deepseekv41", predicate=_is_deepseek_v41),
    DetectionRule(name="deepseek_v4", value="deepseekv4", predicate=_is_deepseek_v4),
    DetectionRule(name="deepseek_v32", value="deepseekv32", predicate=_is_deepseek_v32),
    DetectionRule(name="deepseek_v31", value="deepseekv31", predicate=_is_deepseek_v31),
    DetectionRule(name="lfm2", value="lfm2", predicate=_is_lfm2),
    DetectionRule(name="glm47", value="glm47", predicate=_is_glm47),
    DetectionRule(name="glm45", value="glm", predicate=_is_glm_family),
    DetectionRule(name="minicpm5", value="minicpm5", predicate=_is_minicpm5),
    DetectionRule(name="hunyuan", value="hunyuan", predicate=_is_hunyuan),
    DetectionRule(name="ling3", value="ling3", predicate=_is_ling3),
    DetectionRule(name="poolside_v1", value="poolside_v1", predicate=_is_poolside_v1),
    DetectionRule(name="step5", value="step5", predicate=_is_step5),
    DetectionRule(name="step3p5", value="step3p5", predicate=_is_step3p5),
    DetectionRule(name="step3", value="step3", predicate=_is_step3),
    DetectionRule(name="xml_kv_tool_call", value="glm", predicate=_is_xml_kv_tool_call),
    DetectionRule(name="mimo", value="mimo", predicate=_is_mimo),
    DetectionRule(
        name="granite_toolcall_parser",
        value="granite_toolcall_parser",
        predicate=lambda ctx: _is_granite_thinking_parser(ctx) and _is_qwen3_coder(ctx),
    ),
    DetectionRule(name="zyphra_xml", value="zyphra_xml", predicate=_is_zyphra_xml),
    DetectionRule(name="qwen3_coder", value="qwen3_coder", predicate=_is_qwen3_coder),
    DetectionRule(name="qwen", value="qwen", predicate=_is_qwen3),
    DetectionRule(name="deepseek_v3", value="deepseekv3", predicate=_is_deepseek_v3),
    DetectionRule(name="deepseek_r1", value="deepseekv3", predicate=_is_deepseek_r1),
)


# ---------------------------------------------------------------------------
# Detection functions
# ---------------------------------------------------------------------------


def build_detection_context(
    template: Optional[str],
    tokenizer,
    reasoning_config: Optional[ReasoningToggleConfig] = None,
    force_reasoning: bool = False,
) -> Optional[TemplateDetectionContext]:
    if not isinstance(template, str):
        return None
    vocab = set()
    if tokenizer is not None:
        try:
            vocab = set(tokenizer.get_vocab().keys())
        except Exception as e:
            logger.warning(
                "Failed to load tokenizer vocab for template detection: %s. "
                "Vocab-dependent detection rules will be skipped.",
                e,
            )
    return TemplateDetectionContext(
        template=template,
        reasoning_config=reasoning_config,
        force_reasoning=force_reasoning,
        vocab=vocab,
    )


def match_rules(
    ctx: TemplateDetectionContext,
    rules: Tuple[DetectionRule, ...],
    label: str,
) -> Optional[str]:
    for rule in rules:
        try:
            if rule.predicate(ctx):
                return rule.value
        except Exception as e:
            logger.warning(
                "Detection rule '%s' for %s raised an exception: %s. Skipping.",
                rule.name,
                label,
                e,
                exc_info=True,
            )
    return None


def detect_reasoning_pattern(
    template: Optional[str],
) -> Tuple[bool, Optional[ReasoningToggleConfig]]:
    """Detect if the chat template contains reasoning/thinking patterns."""
    if not isinstance(template, str):
        return False, None

    ctx = TemplateDetectionContext(
        template=template,
        reasoning_config=None,
        force_reasoning=False,
        vocab=set(),
    )
    for rule in REASONING_MODE_RULES:
        if rule.predicate(ctx):
            config = rule.value
            if config.special_case == "hunyuan_effort":
                config = replace(
                    config, supports_low_effort=_hunyuan_supports_low_effort(template)
                )
            elif config.special_case == "mistral":
                omission = _template_omission_default(template, "reasoning_effort")
                if omission is not None:
                    config = replace(
                        config,
                        default_effort=omission[0],
                        default_effort_covers_null=omission[1],
                    )
            return config.always_on, config

    return False, None


def detect_reasoning_parser(
    template: Optional[str],
    tokenizer,
    reasoning_config: Optional[ReasoningToggleConfig] = None,
    force_reasoning: bool = False,
) -> Optional[str]:
    """Auto-detect which reasoning parser to use from the chat template."""
    ctx = build_detection_context(
        template, tokenizer, reasoning_config, force_reasoning
    )
    if ctx is None:
        return None
    return match_rules(ctx, REASONING_PARSER_RULES, "reasoning parser")


def detect_tool_call_parser(
    template: Optional[str],
    tokenizer,
    reasoning_config: Optional[ReasoningToggleConfig] = None,
    force_reasoning: bool = False,
) -> Optional[str]:
    """Auto-detect which tool-call parser to use from the chat template."""
    ctx = build_detection_context(
        template, tokenizer, reasoning_config, force_reasoning
    )
    if ctx is None:
        return None
    return match_rules(ctx, TOOL_CALL_PARSER_RULES, "tool-call parser")


def is_glm53_template(template: Optional[str]) -> bool:
    """True if ``template`` is a GLM-5.3 family chat template."""
    if not template:
        return False
    return _is_glm53(
        TemplateDetectionContext(
            template=template, reasoning_config=None, force_reasoning=False, vocab=set()
        )
    )


def detect_inline_system_support(chat_template: Optional[str]) -> bool:
    """True if mid-conversation ``role: "system"`` renders inline; False if the
    template raises or silently drops it (then merge into the leading block).

    The probe requires the second system's sentinel to appear in the output —
    not raising isn't enough, since some templates ignore non-leading system."""
    if not chat_template:
        return False
    sentinel = "__sglang_inline_system_sentinel__"
    try:
        env = jinja2.sandbox.ImmutableSandboxedEnvironment(
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=[jinja2.ext.loopcontrols],
        )
        rendered = env.from_string(chat_template).render(
            messages=[
                {"role": "system", "content": "t"},
                {"role": "user", "content": "t"},
                {"role": "system", "content": sentinel},
                {"role": "user", "content": "t"},
            ],
            add_generation_prompt=False,
        )
        return sentinel in rendered
    except jinja2.TemplateError:
        return False
    except Exception:
        return False


def _detect_auto_parser(
    attr: str,
    ctx: TemplateDetectionContext,
    rules: Tuple[DetectionRule, ...],
    label: str,
) -> Optional[str]:
    """The parser one auto field resolves to (``None`` disables it)."""
    detected = match_rules(ctx, rules, label)
    if detected:
        logger.info(
            f"Auto-detected --{attr.replace('_', '-')} as '{detected}' from chat template"
        )
        return detected
    return None


def _load_explicit_jinja_template(chat_template_arg: Optional[str]) -> Optional[str]:
    if not chat_template_arg or not isinstance(chat_template_arg, str):
        return None
    if not chat_template_arg.endswith(".jinja") or not os.path.exists(
        chat_template_arg
    ):
        return None
    with open(chat_template_arg, encoding="utf-8") as f:
        return f.read().replace("\\n", "\n")


def _select_chat_template(
    template: object, preferred_name: Optional[str] = None
) -> Optional[str]:
    """Select a Jinja template string from a string or named-template dict.

    Matches ``TemplateManager._select_named_template``: when ``preferred_name``
    is set, select that entry without falling back to another template if it is
    missing; otherwise select the first available entry.
    """
    if isinstance(template, str):
        return template
    if isinstance(template, dict):
        if not template:
            logger.warning("Empty HuggingFace chat_template dict provided.")
            return None
        available_names = list(template.keys())
        if preferred_name:
            if preferred_name not in template:
                logger.warning(
                    "Specified chat template '%s' not found. Available templates: %s",
                    preferred_name,
                    available_names,
                )
                return None
            selected = template[preferred_name]
        else:
            selected = template[available_names[0]]
        if not isinstance(selected, str):
            logger.warning(
                "Selected HuggingFace chat template is not a string (got %s).",
                type(selected).__name__,
            )
            return None
        return selected
    return None


def _log_undetected_parser(attr: str, label: str) -> None:
    logger.warning(
        f"--{attr.replace('_', '-')}=auto specified but could not detect "
        f"{label} from chat template. Disabling {label}."
    )


_MISTRAL_COMMON_PARSERS = (
    ("reasoning_parser", "reasoning parser", ("[THINK]", "[/THINK]")),
    ("tool_call_parser", "tool-call parser", ("[TOOL_CALLS]",)),
)


def _mistral_common_auto_parsers(
    tokenizer, needs: Tuple[str, ...]
) -> Dict[str, Optional[str]]:
    """The mistral parsers for the control tokens a mistral-common tokenizer defines."""
    vocab = tokenizer.get_vocab()
    resolved: Dict[str, Optional[str]] = {}
    for attr, label, tokens in _MISTRAL_COMMON_PARSERS:
        if attr not in needs:
            continue
        if all(token in vocab for token in tokens):
            resolved[attr] = "mistral"
            logger.info(
                f"Auto-detected --{attr.replace('_', '-')} as 'mistral' from "
                "the mistral-common tokenizer's control tokens"
            )
        else:
            _log_undetected_parser(attr, label)
            resolved[attr] = None
    return resolved


def _declare_python_template_parsers(server_args, template, needs) -> None:
    """Resolve the ``auto`` parsers to the ones a Python chat template declares."""
    detected = {attr: getattr(template, attr) for attr in needs}
    for attr, value in detected.items():
        logger.info(
            f"Auto-detected --{attr.replace('_', '-')} as '{value}' from "
            f"Python chat template '{template.name}'"
        )
    declare_resolution(server_args, "template-detection", **detected)


def _checkpoint_python_chat_template(server_args, template):
    """Resolve templates whose automatic parsers need config-aware matching."""
    from sglang.srt.parser.python_chat_template import (
        may_replace_jinja_template,
        resolve_python_chat_template,
    )

    if not may_replace_jinja_template(template):
        return None

    cfg = resolving_view(server_args)
    try:
        from sglang.srt.hf_transformers import get_config

        config = get_config(
            cfg.model_path,
            trust_remote_code=cfg.trust_remote_code,
            revision=getattr(cfg, "revision", None),
            model_config_parser=getattr(cfg, "model_config_parser", "auto"),
        )
    except Exception as e:
        logger.warning(
            "Failed to load model config to resolve a Python chat template: %s", e
        )
        return None
    return resolve_python_chat_template(config, template)


_QWEN4_MODEL_TYPES = ("qwen4", "qwen4_moe")


def is_qwen4_checkpoint(config) -> bool:
    text_config = getattr(config, "text_config", config)
    return any(
        value in _QWEN4_MODEL_TYPES
        for value in (
            getattr(config, "model_type", None),
            getattr(text_config, "model_type", None),
            getattr(text_config, "source_model_type", None),
        )
    )


def _architecture_auto_parsers(server_args, needs: Tuple[str, ...]) -> Dict[str, str]:
    """The parsers the model architecture implies, for the fields still on auto."""
    from sglang.srt.entrypoints.openai.chat_encoding import is_deepseek_v41_arch
    from sglang.srt.hf_transformers import get_config

    cfg = resolving_view(server_args)
    config = get_config(
        cfg.model_path,
        trust_remote_code=cfg.trust_remote_code,
        revision=getattr(cfg, "revision", None),
        model_config_parser=getattr(cfg, "model_config_parser", "auto"),
    )
    architectures = getattr(config, "architectures", None) or []
    arch = architectures[0] if architectures else ""
    model_type = getattr(config, "model_type", "")

    if "KimiK3" in arch or model_type == "kimi_k3":
        reasoning_parser, tool_call_parser = "kimi_k3", "kimi_k3"
    elif "Ernie5_5" in arch or model_type == "ernie5_5_moe":
        reasoning_parser, tool_call_parser = "ernie55", "ernie55"
    elif arch == "IQuestQ1ForCausalLM":
        reasoning_parser, tool_call_parser = "iquest_q1", "iquest_q1"
    elif arch in (
        "BailingMoeV3ForCausalLM",
        "BailingMoeV3VLForConditionalGeneration",
    ) or model_type in ("bailing_hybrid", "bailing_moe_v3_vl"):
        reasoning_parser, tool_call_parser = "ling3", "ling3"
    elif is_deepseek_v41_arch(arch=arch, model_type=model_type):
        reasoning_parser, tool_call_parser = "deepseek-v41", "deepseekv41"
    elif "DeepseekV4" in arch:
        reasoning_parser, tool_call_parser = "deepseek-v4", "deepseekv4"
    elif "DeepseekV3" in arch:
        reasoning_parser, tool_call_parser = "deepseek-v3", "deepseekv32"
    elif arch in (
        "MiniMaxM3SparseForCausalLM",
        "MiniMaxM3SparseForConditionalGeneration",
    ) or model_type in ("minimax_m3", "minimax_m3_vl"):
        reasoning_parser, tool_call_parser = "minimax-m3", "minimax-m3"
    elif arch == "MiniMaxM2ForCausalLM" or model_type == "minimax_m2":
        reasoning_parser, tool_call_parser = "minimax", "minimax-m2"
    elif is_qwen4_checkpoint(config):
        reasoning_parser, tool_call_parser = "qwen4", "qwen4"
    else:
        return {}

    resolved = {}
    for attr, detected in (
        ("reasoning_parser", reasoning_parser),
        ("tool_call_parser", tool_call_parser),
    ):
        if attr in needs:
            resolved[attr] = detected
            logger.info(
                f"Auto-detected --{attr.replace('_', '-')} as '{detected}' "
                f"from model architecture '{arch}'"
            )
    return resolved


def _architecture_parser_defaults(server_args) -> Dict[str, str]:
    """Parser settings implied by an architecture for omitted or auto fields."""
    cfg = resolving_view(server_args)
    missing = tuple(
        attr
        for attr in ("reasoning_parser", "tool_call_parser")
        if getattr(cfg, attr) in (None, "auto")
    )
    if not missing:
        return {}

    model_config = getattr(server_args, "_model_config", None)
    if model_config is None:
        return {}
    config = model_config.hf_config
    architectures = getattr(config, "architectures", None) or []
    arch = architectures[0] if architectures else ""
    if arch == "MuseSparkForConditionalGeneration":
        parser, unresolved = "muse", None
    elif arch in ("GigaChat4ForCausalLM", "GigaChat4ForCausalLMNextN"):
        parser, unresolved = "gigachat4", "auto"
    else:
        return {}

    defaults = {attr: parser for attr in missing if getattr(cfg, attr) == unresolved}
    for attr, value in defaults.items():
        logger.info(
            "Defaulting --%s to '%s' for model architecture '%s'",
            attr.replace("_", "-"),
            value,
            arch,
        )
    return defaults


def resolve_auto_parsers(server_args) -> None:
    """Resolve architecture defaults and explicit ``auto`` parser requests;
    ``auto`` is detected from the chat template or checkpoint metadata.

    Performs a lightweight tokenizer load, so it runs once in engine init. The
    decision goes to this instance's declaration stash, so every holder of it
    carries it -- the schedulers it forks, the HTTP server, the tokenizer
    workers it is serialized for -- and each publishes bags projected from it.
    The fields stay what the operator passed.
    """
    architecture_defaults = _architecture_parser_defaults(server_args)
    if architecture_defaults:
        declare_resolution(
            server_args,
            "architecture-parser-defaults",
            **architecture_defaults,
        )

    chat_template_default = muse_spark_chat_template_default(server_args)
    if chat_template_default is not None:
        declare_resolution(
            server_args,
            "architecture-chat-template-default",
            chat_template=chat_template_default,
        )

    cfg = resolving_view(server_args)
    needs = tuple(
        attr
        for attr in ("reasoning_parser", "tool_call_parser")
        if getattr(cfg, attr) == "auto"
    )
    if not needs:
        return

    chat_template_arg = getattr(cfg, "chat_template", None)
    if isinstance(chat_template_arg, str):
        from sglang.srt.parser.python_chat_template import get_python_chat_template

        # A built-in Python chat template declares its parsers, so neither the
        # tokenizer nor a Jinja source needs loading.
        python_template = get_python_chat_template(chat_template_arg)
        if python_template is not None:
            _declare_python_template_parsers(server_args, python_template, needs)
            return

    from sglang.srt.hf_transformers import get_tokenizer
    from sglang.srt.hf_transformers.mistral_utils import is_mistral_common_tokenizer

    try:
        explicit_jinja_template = _load_explicit_jinja_template(chat_template_arg)
    except Exception as e:
        logger.warning("Failed to load explicit Jinja chat template: %s", e)
        explicit_jinja_template = None
    has_explicit_template_without_detection = (
        chat_template_arg is not None and explicit_jinja_template is None
    )

    tokenizer = None
    try:
        tokenizer = get_tokenizer(
            cfg.tokenizer_path,
            tokenizer_mode=cfg.tokenizer_mode,
            trust_remote_code=cfg.trust_remote_code,
            revision=cfg.revision,
            tokenizer_backend=cfg.tokenizer_backend,
        )
    except Exception as e:
        logger.warning(f"Failed to load tokenizer for auto-detection: {e}")

    # A mistral-common tokenizer renders chats without Jinja; its chat_template
    # is a placeholder that no template rule can match.
    if chat_template_arg is None and is_mistral_common_tokenizer(tokenizer):
        declare_resolution(
            server_args,
            "template-detection",
            **_mistral_common_auto_parsers(tokenizer, needs),
        )
        return

    template = explicit_jinja_template
    if template is None and tokenizer is not None:
        template = _select_chat_template(
            getattr(tokenizer, "chat_template", None),
            getattr(cfg, "hf_chat_template_name", None),
        )

    # A Python chat template replacing the checkpoint's renders this model's
    # prompts, so its declared parsers decide; the Jinja source is not consulted.
    if chat_template_arg is None:
        python_template = _checkpoint_python_chat_template(server_args, template)
        if python_template is not None:
            _declare_python_template_parsers(server_args, python_template, needs)
            return

    force_reasoning, reasoning_config = detect_reasoning_pattern(template)
    ctx = build_detection_context(
        template, tokenizer, reasoning_config, force_reasoning
    )

    detected: Dict[str, Optional[str]] = {}
    if ctx is None:
        if has_explicit_template_without_detection:
            logger.warning(
                "--chat-template=%s is explicit but is not a readable Jinja template, so "
                "parser auto-detection from chat template is not available.",
                chat_template_arg,
            )
        else:
            try:
                detected.update(_architecture_auto_parsers(server_args, needs))
            except Exception as e:
                logger.warning(
                    "Failed to load model config for architecture-based auto-detection: %s",
                    e,
                )
        for attr, label in (
            ("reasoning_parser", "reasoning parser"),
            ("tool_call_parser", "tool-call parser"),
        ):
            if attr in needs and attr not in detected:
                detected[attr] = None
    else:
        for attr, rules, label in (
            ("reasoning_parser", REASONING_PARSER_RULES, "reasoning parser"),
            ("tool_call_parser", TOOL_CALL_PARSER_RULES, "tool-call parser"),
        ):
            if attr in needs:
                detected[attr] = _detect_auto_parser(attr, ctx, rules, label)

    unresolved = tuple(attr for attr in needs if detected.get(attr) is None)
    if unresolved and tokenizer is not None and chat_template_arg is None:
        from sglang.srt.parser.response_template import (
            resolve_response_template,
            validate_response_template_for_serving,
        )

        response_template = resolve_response_template(tokenizer)
        if response_template is not None:
            try:
                response_template = validate_response_template_for_serving(
                    response_template
                )
            except (TypeError, ValueError) as exc:
                logger.warning(
                    "Ignoring invalid response_template from tokenizer configuration: %s",
                    exc,
                )
            else:
                for attr, field in (
                    ("reasoning_parser", "thinking"),
                    ("tool_call_parser", "tool_calls"),
                ):
                    if attr in unresolved and field in response_template.fields:
                        detected[attr] = "response_template"
                        logger.info(
                            "Auto-detected --%s as 'response_template' from tokenizer configuration",
                            attr.replace("_", "-"),
                        )

    for attr, label in (
        ("reasoning_parser", "reasoning parser"),
        ("tool_call_parser", "tool-call parser"),
    ):
        if attr in needs and detected.get(attr) is None:
            _log_undetected_parser(attr, label)

    if detected:
        declare_resolution(server_args, "template-detection", **detected)
