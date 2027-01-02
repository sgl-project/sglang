use std::collections::HashMap;

use serde_json::{Map, Value};
use sglang_api_types::api::v1::SamplingParams;

use super::Unsupported;
use crate::beam_format::{BeamStopSettlementConfig, CONTENT_OPEN, START_ANCHOR, settle_beam_stop};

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
    pub(super) reasoning_parser: Option<&'a str>,
    pub(super) tool_call_parser: Option<&'a str>,
    pub(super) has_tools: bool,
    pub(super) tool_choice: &'a BeamToolChoice,
    pub(super) tool_definitions: Option<&'a [Value]>,
    pub(super) parallel_tool_calls: bool,
    pub(super) continuation_message: Option<&'a Value>,
    pub(super) rendered_prompt: Option<String>,
}

pub(super) struct BeamLowering {
    pub(super) prompt_prefix: String,
    pub(super) stream_state: BeamStreamState,
}

pub(super) struct BeamStreamState {
    prompt_prefix: String,
    settlement: Option<BeamStopSettlementConfig>,
    raw_output: HashMap<u64, String>,
}

impl BeamStreamState {
    pub(super) fn holds_calls(&self) -> bool {
        self.settlement
            .as_ref()
            .is_some_and(BeamStopSettlementConfig::holds_calls)
    }

    pub(super) fn prompt_prefix(&self) -> &str {
        &self.prompt_prefix
    }

    pub(super) fn settle_unary(
        &self,
        text: &mut String,
        finish_type: Option<&str>,
        matched_stop: &Value,
        tool_defs: &[Value],
    ) {
        if let Some(cfg) = self.settlement.as_ref().filter(|cfg| cfg.active()) {
            let full_raw = text.clone();
            settle_beam_stop(
                cfg,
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
        let Some(cfg) = self.settlement.as_ref().filter(|cfg| cfg.active()) else {
            return;
        };
        if !cfg.needs_full_output() {
            if finish_type.is_some() {
                settle_beam_stop(
                    cfg,
                    delta,
                    "",
                    finish_type,
                    matched_stop.as_i64(),
                    tool_defs,
                );
            }
            return;
        }
        let full_raw = {
            let full = self.raw_output.entry(index).or_default();
            full.push_str(delta);
            finish_type.is_some().then(|| full.clone())
        };
        if let Some(full_raw) = full_raw {
            settle_beam_stop(
                cfg,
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

fn has_strict_tool(definitions: Option<&[Value]>) -> bool {
    definitions.is_some_and(|defs| {
        defs.iter()
            .any(|def| def["function"]["strict"].as_bool() == Some(true))
    })
}

fn resolve_prompt_prefix(
    rendered_prompt: Option<String>,
    continuation_message: Option<&Value>,
    reasoning_parser: Option<&str>,
) -> String {
    let fallback_prev = continuation_message.map(|last| flatten_text_content(&last["content"]));
    rendered_prompt.unwrap_or_else(|| match fallback_prev.as_deref() {
        Some(prev) if !prev.is_empty() && reasoning_parser == Some("beam") => {
            format!("{START_ANCHOR}{CONTENT_OPEN}{prev}")
        }
        Some(prev) if !prev.is_empty() => format!("{START_ANCHOR}{prev}"),
        _ => START_ANCHOR.to_owned(),
    })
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
    if ctx.tool_call_parser == Some("beam") {
        let forced = matches!(
            ctx.tool_choice,
            BeamToolChoice::Required | BeamToolChoice::Named(_)
        );
        let strict = ctx.has_tools && has_strict_tool(ctx.tool_definitions);
        let non_parallel = ctx.has_tools && !ctx.parallel_tool_calls;
        if forced || strict || non_parallel {
            return Err(Unsupported("tool_choice"));
        }
    }
    if ctx.reasoning_parser == Some("beam")
        && sampling.structural_tag.is_none()
        && sampling
            .json_schema
            .as_deref()
            .is_some_and(|s| !s.is_empty())
    {
        return Err(Unsupported("response_format"));
    }
    let prompt_prefix = resolve_prompt_prefix(
        ctx.rendered_prompt,
        ctx.continuation_message,
        ctx.reasoning_parser,
    );
    Ok(BeamLowering {
        prompt_prefix: prompt_prefix.clone(),
        stream_state: BeamStreamState {
            prompt_prefix,
            settlement: None,
            raw_output: HashMap::new(),
        },
    })
}
