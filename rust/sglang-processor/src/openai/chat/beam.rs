use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use serde_json::{Map, Value};
use sglang_api_types::api::v1::SamplingParams;

use super::super::beam_tag::{
    REASONING_IN_GRAMMAR_KEY, beam_answer_rest_structural_tag_for_prefix,
    beam_json_answer_structural_tag, beam_tool_choice_structural_tag_opt, beam_turn_structural_tag,
};
use super::{OpenAiSettings, OpenAiTokenizer, Unsupported};
use crate::beam_format::{
    BEAM_TOOL_CLOSE_TOKEN, BeamGrammarStart, BeamStopSettlementConfig, CONTENT_OPEN, START_ANCHOR,
    beam_json_param_keys, beam_starts_message, settle_beam_stop,
};

pub(super) enum BeamToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

pub(super) fn parse_tool_choice(choice: Option<&Value>) -> Result<BeamToolChoice, Unsupported> {
    match choice {
        None | Some(Value::Null) => Ok(BeamToolChoice::Auto),
        Some(Value::String(s)) if s == "auto" => Ok(BeamToolChoice::Auto),
        Some(Value::String(s)) if s == "none" => Ok(BeamToolChoice::None),
        Some(Value::String(s)) if s == "required" => Ok(BeamToolChoice::Required),
        Some(Value::Object(obj)) if obj.get("type").and_then(Value::as_str) == Some("function") => {
            let Some(name) = obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
            else {
                return Err(Unsupported("tool_choice"));
            };
            Ok(BeamToolChoice::Named(name.to_owned()))
        }
        _ => Err(Unsupported("tool_choice")),
    }
}

pub(super) fn request_tools(
    raw: &Map<String, Value>,
    beam_choice: &BeamToolChoice,
) -> Result<bool, Unsupported> {
    if raw
        .get("parallel_tool_calls")
        .is_some_and(|p| !p.is_boolean())
    {
        return Err(Unsupported("tool_choice"));
    }
    let tools = match raw.get("tools") {
        None | Some(Value::Null) => {
            validate_tool_choice(beam_choice, None)?;
            return Ok(false);
        }
        Some(Value::Array(tools)) => tools,
        Some(_) => return Err(Unsupported("invalid_request")),
    };
    let mut names = Vec::with_capacity(tools.len());
    for tool in tools {
        let function = &tool["function"];
        let well_formed = tool.get("type").is_none_or(Value::is_string)
            && tool.get("defer_loading").is_none_or(Value::is_null)
            && function.get("defer_loading").is_none_or(Value::is_null)
            && function
                .get("strict")
                .is_none_or(|s| s.is_boolean() || s.is_null())
            && function
                .get("description")
                .is_none_or(|d| d.is_string() || d.is_null())
            && (function["parameters"].is_null() || function["parameters"].is_object());
        let (true, Some(name)) = (well_formed, function["name"].as_str()) else {
            return Err(Unsupported("tool_definition"));
        };
        names.push(name.to_owned());
    }
    validate_tool_choice(beam_choice, Some(&names))?;
    Ok(!tools.is_empty() && !matches!(beam_choice, BeamToolChoice::None))
}

fn validate_tool_choice(
    choice: &BeamToolChoice,
    tool_names: Option<&[String]>,
) -> Result<(), Unsupported> {
    match (choice, tool_names) {
        (BeamToolChoice::Required, None) | (BeamToolChoice::Required, Some([])) => {
            Err(Unsupported("tool_choice"))
        }
        (BeamToolChoice::Named(_), None) => Err(Unsupported("tool_choice")),
        (BeamToolChoice::Named(name), Some(names)) if !names.iter().any(|n| n == name) => {
            Err(Unsupported("tool_choice"))
        }
        _ => Ok(()),
    }
}

pub(super) struct BeamLowerContext<'a> {
    pub(super) settings: &'a OpenAiSettings,
    pub(super) reasoning_parser: Option<&'a str>,
    pub(super) tool_call_parser: Option<&'a str>,
    pub(super) has_tools: bool,
    pub(super) tool_choice: &'a BeamToolChoice,
    pub(super) tool_definitions: Option<&'a [Value]>,
    pub(super) tool_parsing: Option<&'a (String, Vec<Value>)>,
    pub(super) parallel_tool_calls: bool,
    pub(super) thinking: bool,
    pub(super) continuation_message: Option<&'a Value>,
    pub(super) rendered_prompt: Option<String>,
    pub(super) no_stop_trim: bool,
    pub(super) caller_stop_token_ids: Vec<i64>,
    pub(super) tokenizer: Option<&'a Arc<dyn OpenAiTokenizer>>,
}

pub(super) struct BeamLowering {
    pub(super) clear_require_reasoning: bool,
    pub(super) constrained: bool,
    pub(super) json_keys: HashMap<String, HashSet<String>>,
    pub(super) grammar_start: Option<BeamGrammarStart>,
    pub(super) prompt_prefix: String,
    pub(super) stream_state: BeamStreamState,
}

pub(super) struct BeamStreamState {
    settlement: BeamStopSettlementConfig,
    raw_output: HashMap<u64, String>,
}

impl BeamStreamState {
    pub(super) fn holds_calls(&self) -> bool {
        self.settlement.holds_calls()
    }

    pub(super) fn prompt_prefix(&self) -> &str {
        &self.settlement.prompt_prefix
    }

    pub(super) fn settle_unary(
        &self,
        text: &mut String,
        finish_type: Option<&str>,
        matched_stop: &Value,
        tool_defs: &[Value],
    ) {
        if self.settlement.active() {
            let full_raw = text.clone();
            settle_beam_stop(
                &self.settlement,
                text,
                &full_raw,
                finish_type,
                matched_stop.as_i64(),
                tool_defs,
            );
        }
    }

    pub(super) fn settle_stream(
        &mut self,
        index: u64,
        delta: &mut String,
        finish_type: Option<&str>,
        matched_stop: &Value,
        tool_defs: &[Value],
    ) {
        if !self.settlement.active() {
            return;
        }
        let full_raw = {
            let full = self.raw_output.entry(index).or_default();
            full.push_str(delta);
            finish_type.is_some().then(|| full.clone())
        };
        if let Some(full_raw) = full_raw {
            settle_beam_stop(
                &self.settlement,
                delta,
                &full_raw,
                finish_type,
                matched_stop.as_i64(),
                tool_defs,
            );
        }
    }
}

fn flatten_text_content(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| (p["type"] == "text").then(|| p["text"].as_str()).flatten())
            .collect::<Vec<_>>()
            .join(" "),
        _ => String::new(),
    }
}

fn set_reasoning_in_grammar(sampling: &mut SamplingParams) {
    let mut params = sampling
        .custom_params
        .as_deref()
        .and_then(|s| serde_json::from_str::<Map<String, Value>>(s).ok())
        .unwrap_or_default();
    params.insert(REASONING_IN_GRAMMAR_KEY.to_owned(), Value::Bool(true));
    sampling.custom_params = Some(serde_json::to_string(&params).expect("JSON object"));
}

fn extract_beam_tools<'a>(ctx: &BeamLowerContext<'a>) -> Vec<(&'a str, Option<&'a Value>, bool)> {
    ctx.tool_definitions
        .filter(|_| ctx.has_tools && ctx.tool_call_parser == Some("beam"))
        .map(|defs| {
            defs.iter()
                .filter_map(|def| {
                    let func = def.get("function")?;
                    let name = func.get("name")?.as_str()?;
                    let params = func.get("parameters").filter(|v| !v.is_null());
                    let strict = func.get("strict").and_then(Value::as_bool).unwrap_or(false);
                    Some((name, params, strict))
                })
                .collect()
        })
        .unwrap_or_default()
}

fn resolve_prompt_prefix(ctx: &BeamLowerContext<'_>) -> String {
    let fallback_prev = ctx
        .continuation_message
        .map(|last| flatten_text_content(&last["content"]));
    ctx.rendered_prompt
        .clone()
        .unwrap_or_else(|| match fallback_prev.as_deref() {
            Some(prev) if !prev.is_empty() && ctx.reasoning_parser == Some("beam") => {
                format!("{START_ANCHOR}{CONTENT_OPEN}{prev}")
            }
            Some(prev) if !prev.is_empty() => format!("{START_ANCHOR}{prev}"),
            _ => START_ANCHOR.to_owned(),
        })
}

fn has_no_output_constraint(sampling: &SamplingParams) -> bool {
    [
        &sampling.regex,
        &sampling.ebnf,
        &sampling.json_schema,
        &sampling.structural_tag,
    ]
    .iter()
    .all(|value| value.as_deref().is_none_or(str::is_empty))
}

fn apply_forced_tool_grammar(
    ctx: &BeamLowerContext<'_>,
    starts_message: bool,
    sampling: &mut SamplingParams,
) -> Result<(), Unsupported> {
    if !has_no_output_constraint(sampling) {
        return Err(Unsupported("tool_choice"));
    }
    let all_tools = extract_beam_tools(ctx);
    let (selected, parallel): (Vec<_>, bool) = match ctx.tool_choice {
        BeamToolChoice::Named(name) => (
            all_tools
                .into_iter()
                .filter(|(tname, _, _)| *tname == name.as_str())
                .collect(),
            false,
        ),
        _ => (all_tools, ctx.parallel_tool_calls),
    };
    let include_thinking = ctx.thinking && ctx.reasoning_parser == Some("beam") && starts_message;
    let tag = beam_tool_choice_structural_tag_opt(&selected, parallel, include_thinking)
        .map_err(|_| Unsupported("invalid_request"))?
        .ok_or(Unsupported("tool_choice"))?;
    sampling.structural_tag = Some(tag);
    if include_thinking {
        set_reasoning_in_grammar(sampling);
    }
    Ok(())
}

fn apply_json_schema_grammar(
    ctx: &BeamLowerContext<'_>,
    schema: &str,
    starts_message: bool,
    sampling: &mut SamplingParams,
) -> Result<BeamGrammarStart, Unsupported> {
    let beam_tools = extract_beam_tools(ctx);
    let tag = beam_json_answer_structural_tag(
        schema,
        &beam_tools,
        ctx.parallel_tool_calls,
        starts_message,
    )
    .map_err(|_| Unsupported("invalid_request"))?;
    if let Some(tag) = tag {
        sampling.json_schema = None;
        sampling.structural_tag = Some(tag);
        if starts_message {
            set_reasoning_in_grammar(sampling);
        }
        Ok(BeamGrammarStart::AtAnswer)
    } else {
        Ok(BeamGrammarStart::AfterReasoning)
    }
}

fn apply_turn_grammar(
    ctx: &BeamLowerContext<'_>,
    prompt_prefix: &str,
    starts_message: bool,
    sampling: &mut SamplingParams,
) -> Result<bool, Unsupported> {
    if let Some(rest_tag) = beam_answer_rest_structural_tag_for_prefix(prompt_prefix) {
        sampling.structural_tag = Some(rest_tag);
        return Ok(true);
    }
    let beam_tools = extract_beam_tools(ctx);
    let include_thinking = ctx.thinking && ctx.reasoning_parser == Some("beam") && starts_message;
    let tag = beam_turn_structural_tag(&beam_tools, ctx.parallel_tool_calls, include_thinking)
        .map_err(|_| Unsupported("invalid_request"))?;
    sampling.structural_tag = Some(tag);
    if include_thinking {
        set_reasoning_in_grammar(sampling);
    }
    Ok(false)
}

struct GrammarOutcome {
    grammar_start: Option<BeamGrammarStart>,
    tool_grammar: bool,
    clear_require_reasoning: bool,
}

fn has_non_schema_constraint(sampling: &SamplingParams) -> bool {
    [&sampling.regex, &sampling.ebnf, &sampling.structural_tag]
        .iter()
        .any(|v| v.as_deref().is_some_and(|s| !s.is_empty()))
}

fn turn_grammar_enabled(ctx: &BeamLowerContext<'_>, explicit_non_parallel: bool) -> bool {
    explicit_non_parallel
        || (ctx.settings.grammar_backend.as_deref() == Some("xgrammar")
            && ctx.settings.enable_response_template_turn_grammar != Some(false))
}

fn apply_beam_grammar(
    ctx: &BeamLowerContext<'_>,
    prompt_prefix: &str,
    sampling: &mut SamplingParams,
) -> Result<GrammarOutcome, Unsupported> {
    let starts_message = beam_starts_message(prompt_prefix);
    let explicit_non_parallel =
        ctx.tool_call_parser == Some("beam") && ctx.has_tools && !ctx.parallel_tool_calls;
    if explicit_non_parallel && has_non_schema_constraint(sampling) {
        return Err(Unsupported("tool_choice"));
    }
    let mut outcome = GrammarOutcome {
        grammar_start: None,
        tool_grammar: false,
        clear_require_reasoning: false,
    };
    let is_forced_tool = ctx.tool_call_parser == Some("beam")
        && matches!(
            ctx.tool_choice,
            BeamToolChoice::Required | BeamToolChoice::Named(_)
        );
    let non_empty_schema = sampling
        .json_schema
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    if is_forced_tool {
        apply_forced_tool_grammar(ctx, starts_message, sampling)?;
        outcome.tool_grammar = true;
    } else if ctx.reasoning_parser == Some("beam")
        && sampling.structural_tag.is_none()
        && let Some(schema) = non_empty_schema
    {
        outcome.grammar_start = Some(if ctx.thinking {
            apply_json_schema_grammar(ctx, &schema, starts_message, sampling)?
        } else {
            BeamGrammarStart::FromStart
        });
    } else if ctx.tool_call_parser == Some("beam")
        && has_no_output_constraint(sampling)
        && turn_grammar_enabled(ctx, explicit_non_parallel)
    {
        outcome.clear_require_reasoning =
            apply_turn_grammar(ctx, prompt_prefix, starts_message, sampling)?;
        outcome.tool_grammar = true;
    }
    Ok(outcome)
}

pub(super) fn lower(
    ctx: BeamLowerContext<'_>,
    sampling: &mut SamplingParams,
) -> Result<BeamLowering, Unsupported> {
    let is_beam = ctx.reasoning_parser == Some("beam")
        || (ctx.tool_call_parser == Some("beam") && ctx.has_tools);
    if is_beam {
        sampling.spaces_between_special_tokens = Some(false);
    }
    let prompt_prefix = resolve_prompt_prefix(&ctx);
    let outcome = apply_beam_grammar(&ctx, &prompt_prefix, sampling)?;
    let constrained =
        outcome.tool_grammar || outcome.grammar_start == Some(BeamGrammarStart::AtAnswer);
    let json_keys = if constrained {
        ctx.tool_parsing
            .map(|(_, defs)| beam_json_param_keys(defs))
            .unwrap_or_default()
    } else {
        HashMap::new()
    };
    let call_token_id = (ctx.tool_call_parser == Some("beam"))
        .then(|| {
            ctx.tokenizer
                .and_then(|t| t.token_id(BEAM_TOOL_CLOSE_TOKEN))
                .map(i64::from)
        })
        .flatten();
    let settlement = BeamStopSettlementConfig {
        tool_grammar: outcome.tool_grammar,
        grammar_start: outcome.grammar_start,
        no_stop_trim: ctx.no_stop_trim,
        call_token_id,
        caller_stop_token_ids: ctx.caller_stop_token_ids,
        prompt_prefix: prompt_prefix.clone(),
    };
    Ok(BeamLowering {
        clear_require_reasoning: outcome.clear_require_reasoning,
        constrained,
        json_keys,
        grammar_start: outcome.grammar_start,
        prompt_prefix,
        stream_state: BeamStreamState {
            settlement,
            raw_output: HashMap::new(),
        },
    })
}
