use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use serde_json::{Map, Value};
use sglang_api_types::api::v1::SamplingParams;

pub(super) use super::super::beam_tag::BeamToolChoice;
use super::super::beam_tag::{BeamGrammarInput, REASONING_IN_GRAMMAR_KEY, plan_beam_grammar};
use super::{OpenAiSettings, OpenAiTokenizer, Unsupported};
use crate::beam_format::{
    BEAM_TOOL_CLOSE_TOKEN, BeamGrammarStart, BeamStopSettlementConfig, CONTENT_OPEN, START_ANCHOR,
    beam_json_param_keys, settle_beam_stop,
};

pub(super) fn parse_tool_choice(choice: Option<&Value>) -> Result<BeamToolChoice, Unsupported> {
    match choice {
        None | Some(Value::Null) => Ok(BeamToolChoice::Auto),
        Some(Value::String(s)) if s == "auto" => Ok(BeamToolChoice::Auto),
        Some(Value::String(s)) if s == "none" => Ok(BeamToolChoice::None),
        Some(Value::String(s)) if s == "required" => Ok(BeamToolChoice::Required),
        Some(Value::Object(obj))
            if obj
                .get("type")
                .is_none_or(|t| t.as_str() == Some("function")) =>
        {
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

pub(super) fn validate_tool_choice_msg(
    choice: &BeamToolChoice,
    tool_names: Option<&[String]>,
) -> Result<(), String> {
    let names = tool_names.unwrap_or(&[]);
    match choice {
        BeamToolChoice::Required if names.is_empty() => {
            Err("Tools cannot be empty if tool choice is set to required.".into())
        }
        BeamToolChoice::Named(_) if names.is_empty() => {
            Err("Tools cannot be empty if tool choice is set to a specific tool.".into())
        }
        BeamToolChoice::Named(name) if !names.iter().any(|n| n == name) => {
            Err(format!("Tool '{name}' not found in tools list."))
        }
        _ => Ok(()),
    }
}

fn validate_tool_choice(
    choice: &BeamToolChoice,
    tool_names: Option<&[String]>,
) -> Result<(), Unsupported> {
    validate_tool_choice_msg(choice, tool_names).map_err(|_| Unsupported("tool_choice"))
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
    pub(super) skip_tool_extraction: bool,
    pub(super) json_keys: HashMap<String, HashSet<String>>,
    pub(super) grammar_start: Option<BeamGrammarStart>,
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

fn apply_grammar_plan(
    ctx: &BeamLowerContext<'_>,
    prompt_prefix: &str,
    sampling: &mut SamplingParams,
) -> Result<super::super::beam_tag::BeamGrammarPlan, Unsupported> {
    let beam_tools = extract_beam_tools(ctx);
    let has_other_constraint = [&sampling.regex, &sampling.ebnf, &sampling.structural_tag]
        .iter()
        .any(|v| v.as_deref().is_some_and(|s| !s.is_empty()));
    let plan = plan_beam_grammar(&BeamGrammarInput {
        is_beam_reasoning: ctx.reasoning_parser == Some("beam"),
        is_beam_tools: ctx.tool_call_parser == Some("beam"),
        thinking: ctx.thinking,
        prompt_prefix,
        tools: &beam_tools,
        tool_choice: ctx.tool_choice,
        parallel_tool_calls: ctx.parallel_tool_calls,
        enable_turn_grammar: ctx.settings.grammar_backend.as_deref() == Some("xgrammar")
            && ctx.settings.enable_response_template_turn_grammar != Some(false),
        existing_json_schema: sampling.json_schema.as_deref(),
        has_other_constraint,
    })
    .map_err(|_| Unsupported("invalid_request"))?;
    if plan.clear_json_schema {
        sampling.json_schema = None;
    }
    if let Some(tag) = &plan.structural_tag {
        sampling.structural_tag = Some(tag.clone());
    }
    if plan.reasoning_in_grammar {
        set_reasoning_in_grammar(sampling);
    }
    Ok(plan)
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
    let plan = apply_grammar_plan(&ctx, &prompt_prefix, sampling)?;
    let json_keys = if plan.constrained {
        ctx.tool_parsing
            .map(|(_, defs)| beam_json_param_keys(defs))
            .unwrap_or_default()
    } else {
        HashMap::new()
    };
    let is_beam_tools = ctx.tool_call_parser == Some("beam");
    let call_token_id = is_beam_tools
        .then(|| {
            ctx.tokenizer
                .and_then(|t| t.token_id(BEAM_TOOL_CLOSE_TOKEN))
                .map(i64::from)
        })
        .flatten();
    let settlement = BeamStopSettlementConfig {
        tool_grammar: plan.tool_grammar,
        grammar_start: plan.grammar_start,
        no_stop_trim: ctx.no_stop_trim,
        call_token_id,
        caller_stop_token_ids: ctx.caller_stop_token_ids,
        prompt_prefix: prompt_prefix.clone(),
    };
    if is_beam_tools && settlement.active() && call_token_id.is_none() {
        return Err(Unsupported("beam_stop_settlement"));
    }
    Ok(BeamLowering {
        clear_require_reasoning: plan.clear_require_reasoning,
        constrained: plan.constrained,
        skip_tool_extraction: plan.skip_tool_extraction,
        json_keys,
        grammar_start: plan.grammar_start,
        prompt_prefix: prompt_prefix.clone(),
        stream_state: BeamStreamState {
            prompt_prefix,
            settlement: settlement.active().then_some(settlement),
            raw_output: HashMap::new(),
        },
    })
}
