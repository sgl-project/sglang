//! Kimi K3 prompts as SGLang's `serving_chat.py` builds them, on Dynamo's K3 formatter.

use std::collections::HashMap;

use dynamo_renderer::kimi_k3::KimiK3Formatter;
use dynamo_renderer::{OAIChatLikeRequest, OAIPromptFormatter, RenderedPrompt};
use serde_json::{Map, Value, json};

use super::pydantic_dump::{
    continues_final_message, engine_message, pydantic_bool, tool_arguments,
};
use super::schema_types::normalize_json_schema_types;
use crate::render::RenderError;
use crate::render::media::MediaRef;
use crate::render::reasoning::{requested_effort, requested_thinking};

const IMAGE_PLACEHOLDER: &str = "<|kimi_image_placeholder|>";
/// Single-token placeholder Kimi K3 / K3.1 emits per image (`media_placeholder_token_id`
/// = 163605 in `config.json`), matching HF `encoding_k3.build_chat_segments` with
/// `image_prompts=["<|media_pad|>"] * n` and SGLang's `KIMI_K3_IMAGE_SLOT`.
pub(crate) const IMAGE_SLOT: &str = "<|media_pad|>";
const THINKING_EFFORTS: [&str; 3] = ["low", "high", "max"];
const TOKENIZER_ARGS: [&str; 8] = [
    "conversation",
    "messages",
    "tools",
    "add_generation_prompt",
    "padding",
    "truncation",
    "max_length",
    "return_tensors",
];

/// Render an SGLang chat request body. Returns the prompt, whose segments keep
/// the special-token boundaries, and the `continue_final_message` prefix,
/// which SGLang tokenizes separately.
///
/// When `media` is `Some`, image content parts (`image_url`, `input_image`,
/// `image`) are rendered as `<|media_pad|>` control segments and collected into
/// `media` in placeholder order.
pub(crate) fn render(
    mut request: Value,
    defaults: &HashMap<String, Value>,
    mut media: Option<&mut Vec<MediaRef>>,
) -> Result<(RenderedPrompt, String), RenderError> {
    // Read before `messages` is taken out of the request.
    let continuing = continues_final_message(&request)?;
    let Some(Value::Array(messages)) = request.get_mut("messages").map(Value::take) else {
        return Err("messages must be an array".into());
    };
    let mut messages = messages
        .into_iter()
        .map(|message| prepare_message(engine_message(message), media.as_deref_mut()))
        .collect::<Result<Vec<_>, _>>()?;
    let rendered_images = media.as_deref().map_or(0, Vec::len);
    let request = &request;
    // `_handle_last_assistant_message`, which K3 runs only to continue the turn.
    let mut prefix = String::new();
    if continuing
        && let Some(last) = messages.last().filter(|m| m["role"] == "assistant")
        && let Some(content) = last["content"].as_str()
    {
        prefix = content.to_owned();
        messages.pop();
    }
    if rendered_images > 0 && !prefix.is_empty() {
        return Err(RenderError::Declined(
            "images with continue_final_message".into(),
        ));
    }

    // The template kwargs: the request's, with `reasoning_effort` moved to the
    // request effort, then what `reasoning` implies and the server's defaults.
    let mut kwargs = request["chat_template_kwargs"]
        .as_object()
        .cloned()
        .unwrap_or_default();
    let kwargs_effort = kwargs.remove("reasoning_effort").filter(|e| !e.is_null());
    if let Some(thinking) = requested_thinking(request) {
        kwargs.entry("thinking").or_insert(thinking.into());
    }
    for (key, value) in defaults {
        kwargs.entry(key).or_insert_with(|| value.clone());
    }
    // Kimi's `apply_chat_template` and `build_chat_segments` take these as their
    // own arguments: SGLang truncates or pads the ids, or fails on a duplicate argument.
    if TOKENIZER_ARGS.iter().any(|arg| kwargs.contains_key(*arg)) {
        return Err(RenderError::Declined(
            "Kimi K3 tokenizer arguments in chat_template_kwargs".into(),
        ));
    }
    let thinking = kwargs
        .get("thinking")
        .is_none_or(|thinking| minijinja::Value::from_serialize(thinking).is_true());
    let supported = |effort: &Value| {
        effort
            .as_str()
            .is_some_and(|effort| THINKING_EFFORTS.contains(&effort))
    };
    let effort = kwargs_effort
        .as_ref()
        .or_else(|| requested_effort(request))
        .or_else(|| defaults.get("reasoning_effort").filter(|e| !e.is_null()));
    // Map OpenAI effort tiers that agree across Kimi K3 and K3.1
    // (`serving_kimi_k3.py::_KIMI_K3_LEVEL_BY_TIER`). `medium` diverges between
    // K3 (`high`) and K3.1 (`medium`), so decline media rendering rather than
    // claiming an exact prompt token count when `thinking_effort` is unset.
    if thinking
        && media.is_some()
        && kwargs.get("thinking_effort").is_none()
        && effort.and_then(Value::as_str) == Some("medium")
    {
        return Err(RenderError::Declined(
            "Kimi K3/K3.1 version-dependent medium reasoning_effort".into(),
        ));
    }
    let mapped_effort = effort.and_then(|e| match e.as_str()? {
        "minimal" | "low" => Some(Value::from("low")),
        "high" => Some(Value::from("high")),
        "xhigh" | "ultra" | "max" => Some(Value::from("max")),
        _ => None,
    });
    // The tokenizer's default is `max`.
    let thinking_effort = match kwargs.get("thinking_effort") {
        Some(thinking_effort) => thinking_effort.clone(),
        None => mapped_effort.unwrap_or_else(|| "max".into()),
    };
    // `build_chat_segments` rejects other efforts; Dynamo cannot leave out a null one.
    if thinking && !supported(&thinking_effort) {
        return Err(format!("unsupported thinking_effort {thinking_effort}").into());
    }
    let mut tools = match request["tools"].as_array() {
        Some(tools) if !tools.is_empty() => Some(
            tools
                .iter()
                .map(tool_dump)
                .collect::<Result<Vec<Value>, _>>()?,
        ),
        _ => None,
    };
    // `_effective_tools`: the request's and system turns' declarations.
    let has_tools = tools.is_some() || messages.iter().any(|m| m.get("tools").is_some());
    // `_validate_request` rejects a required choice without tools.
    if !has_tools
        && request["tool_choice"]
            .as_str()
            .is_some_and(|choice| choice.eq_ignore_ascii_case("required"))
    {
        return Err("tool_choice required needs tools".into());
    }
    let named_tool = request["tool_choice"]
        .as_object()
        .and_then(|choice| choice.get("function"))
        .and_then(|function| function.get("name"))
        .and_then(Value::as_str);
    if let Some(target_name) = named_tool {
        let message_declares_target = messages.iter().any(|message| {
            message["tools"].as_array().is_some_and(|msg_tools| {
                msg_tools
                    .iter()
                    .any(|tool| tool["function"]["name"].as_str() == Some(target_name))
            })
        });
        if let Some(ref mut request_tools) = tools {
            let narrowed: Vec<Value> = request_tools
                .iter()
                .filter(|tool| tool["function"]["name"].as_str() == Some(target_name))
                .cloned()
                .collect();
            if !narrowed.is_empty() {
                *request_tools = narrowed;
            } else if message_declares_target {
                tools = None;
            }
        }
    }
    let tools = tools.map(Value::Array);
    // The encoder renders tool_choice="none" with or without tools, so a
    // client's explicit "none" reaches it either way. The "none" SGLang fills
    // in for a request without tools is never in the body, so it does not. A
    // named tool_choice forwards "required" and narrows top-level tools above.
    if (request["tool_choice"].as_str() == Some("required") || named_tool.is_some()) && has_tools {
        kwargs
            .entry("tool_choice")
            .or_insert_with(|| "required".into());
    } else if request["tool_choice"].as_str() == Some("none") {
        kwargs.entry("tool_choice").or_insert_with(|| "none".into());
    }
    let request_format = response_format_dump(&request["response_format"]);
    // `_validate_request` rejects a `json_schema` format without a schema.
    if request_format
        .as_ref()
        .is_some_and(|f| f["type"] == "json_schema" && f["json_schema"]["schema"].is_null())
    {
        return Err("json_schema response format requires a schema".into());
    }
    // The encoder also takes a bare type name.
    let mut response_format = match kwargs.get("response_format") {
        Some(Value::String(kind)) => Some(json!({ "type": kind })),
        Some(format) => Some(format.clone()),
        None => request_format,
    };
    if let (Some(format), Some(schema)) = (
        response_format.as_mut().and_then(Value::as_object_mut),
        kwargs.get("response_schema"),
    ) {
        format.insert("json_schema".into(), json!({ "schema": schema }));
    }

    let encoder_input = KimiRequest {
        messages,
        tools,
        // The encoder renders only these choices; named tool_choice passes "required".
        tool_choice: kwargs
            .get("tool_choice")
            .filter(|choice| matches!(choice.as_str(), Some("required" | "none")))
            .cloned(),
        response_format,
        args: HashMap::from([
            ("thinking".into(), thinking.into()),
            ("thinking_effort".into(), thinking_effort),
        ]),
    };
    if (encoder_input.messages.iter())
        .chain(&encoder_input.tools)
        .chain(&encoder_input.response_format)
        .any(prints_unlike_python)
    {
        return Err(RenderError::Declined(
            "Kimi K3 numbers serde_json prints unlike Python".into(),
        ));
    }
    let prompt = KimiK3Formatter::new(false)
        .render_prompt(&encoder_input)
        .map_err(|error| error.to_string())?;
    let emitted_slots = prompt.segments().map_or(0, |segments| {
        segments
            .iter()
            .filter(|seg| seg.allow_special && seg.text == IMAGE_SLOT)
            .count()
    });
    if emitted_slots != rendered_images {
        return Err(RenderError::Declined(
            "Kimi K3 image placeholder count mismatch".into(),
        ));
    }
    Ok((prompt, prefix))
}

/// `_prepare_kimi_k3_messages` on one dumped message, after
/// `normalize_assistant_tool_call_arguments(strict=False)`.
fn prepare_message(
    mut message: Value,
    mut media: Option<&mut Vec<MediaRef>>,
) -> Result<Value, RenderError> {
    let mut content_was_array = false;
    if let Some(parts) = message["content"].as_array_mut() {
        content_was_array = true;
        let mut prepared_parts: Vec<Value> = Vec::with_capacity(parts.len());
        for mut part in parts.drain(..) {
            match part["type"].as_str() {
                Some("text" | "input_text") => {
                    if let Some(text) = part["text"].as_str() {
                        // Preserve per-part boundaries (do not merge consecutive text
                        // parts) so BPE tokenization matches Kimi K3's per-segment
                        // encoding.
                        let neutralized = if text.contains(IMAGE_PLACEHOLDER) {
                            text.replace(IMAGE_PLACEHOLDER, "<| kimi_image_placeholder |>")
                        } else {
                            text.to_owned()
                        };
                        if !neutralized.is_empty() {
                            prepared_parts.push(json!({
                                "type": "text",
                                "text": neutralized,
                            }));
                        }
                    } else {
                        neutralize(&mut part);
                        prepared_parts.push(part);
                    }
                }
                Some("image_url" | "input_image") => {
                    let Some(media_out) = media.as_deref_mut() else {
                        return Err(RenderError::Declined("Kimi K3 media".into()));
                    };
                    let mut item =
                        MediaRef::from_image_url(&part["image_url"]).ok_or_else(|| {
                            RenderError::from("image content part has no image_url url")
                        })?;
                    if part["image_url"].is_string()
                        && let Some(detail) = part.get("detail").filter(|d| !d.is_null())
                    {
                        item.options.insert("detail".into(), detail.clone());
                    }
                    media_out.push(item);
                    prepared_parts.push(json!({"type": "image_url", "image_url": {"url": ""}}));
                }
                Some("image") => {
                    let Some(media_out) = media.as_deref_mut() else {
                        return Err(RenderError::Declined("Kimi K3 media".into()));
                    };
                    let item = MediaRef::from_image_url(&part["image"])
                        .ok_or_else(|| RenderError::from("image content part has no image url"))?;
                    media_out.push(item);
                    prepared_parts.push(json!({"type": "image_url", "image_url": {"url": ""}}));
                }
                Some("video_url" | "audio_url" | "input_audio") => {
                    return Err(RenderError::Declined("Kimi K3 media".into()));
                }
                _ => {}
            }
        }
        *parts = prepared_parts;
    }
    if !content_was_array {
        neutralize(&mut message["content"]);
    }
    if let Some(reasoning) = message.get_mut("reasoning_content") {
        neutralize(reasoning);
    }
    for arguments in tool_arguments(&mut message) {
        if let Some(object) = arguments
            .as_str()
            .and_then(|text| serde_json::from_str::<Value>(text).ok())
            .filter(Value::is_object)
        {
            *arguments = object;
        }
        // SGLang's encoder and Dynamo parse other text differently.
        if arguments.as_str().is_some_and(|text| !text.is_empty()) {
            return Err(RenderError::Declined("non-object tool arguments".into()));
        }
        neutralize(arguments);
    }
    if message["role"] == "developer" {
        message["role"] = "system".into();
    }
    // A system turn with tools renders only its declaration; Dynamo rejects
    // tools on other turns, which SGLang ignores.
    let tools = message.as_object_mut().and_then(|m| m.remove("tools"));
    if let Some(Value::Array(tools)) = tools.filter(|_| message["role"] == "system")
        && !tools.is_empty()
    {
        message["tools"] = tools.iter().map(tool_dump).collect::<Result<_, _>>()?;
        message["content"] = "".into();
    }
    Ok(message)
}

/// `neutralize_kimi_k3_image_placeholder_value`: text cannot spell the image placeholder.
fn neutralize(value: &mut Value) {
    match value {
        Value::String(text) if text.contains(IMAGE_PLACEHOLDER) => {
            *text = text.replace(IMAGE_PLACEHOLDER, "<| kimi_image_placeholder |>");
        }
        Value::Array(items) => items.iter_mut().for_each(neutralize),
        Value::Object(fields) => fields.values_mut().for_each(neutralize),
        _ => {}
    }
}

/// Whether `value` holds a number Dynamo's serde_json prints unlike Python's
/// `json.dumps`: floats in exponent notation (`1e-06`, `1e+16`), integers
/// beyond 64 bits, and negative zero, which serde_json also reads from `-0`.
fn prints_unlike_python(value: &Value) -> bool {
    match value {
        Value::Number(number) => number.as_f64().is_some_and(|f| {
            let positive_zero = f == 0.0 && f.is_sign_positive();
            number.is_f64() && !positive_zero && !(1e-4..1e16).contains(&f.abs())
        }),
        Value::Array(items) => items.iter().any(prints_unlike_python),
        Value::Object(fields) => fields.values().any(prints_unlike_python),
        _ => false,
    }
}

/// `Tool.model_dump(exclude_unset=True)`: the fields the client set, coerced,
/// after `_validate_request` normalizes the schema types. The encoder sorts the keys.
fn tool_dump(tool: &Value) -> Result<Value, String> {
    let f = &tool["function"];
    f["name"].as_str().ok_or("tool function requires name")?;
    let mut function: Map<String, Value> = ["name", "description", "parameters"]
        .into_iter()
        .filter_map(|key| Some((key.into(), f.get(key)?.clone())))
        .collect();
    if let Some(parameters) = function.get_mut("parameters") {
        normalize_json_schema_types(parameters);
    }
    // `Function._serialize` drops an unset `strict`, null included.
    if let Some(strict) = f.get("strict").filter(|strict| !strict.is_null()) {
        function.insert("strict".into(), pydantic_bool(strict)?.into());
    }
    // `Tool._propagate_defer_loading`; `Function` drops an unset flag.
    if let Some(defer) = [f.get("defer_loading"), tool.get("defer_loading")]
        .into_iter()
        .flatten()
        .find(|v| !v.is_null())
    {
        function.insert("defer_loading".into(), pydantic_bool(defer)?.into());
    }
    let mut dump = Map::new();
    if let Some(kind) = tool.get("type") {
        dump.insert("type".into(), kind.clone());
    }
    dump.insert("function".into(), function.into());
    // `Tool._serialize` drops an unset `defer_loading`, null included.
    if let Some(defer) = tool.get("defer_loading").filter(|v| !v.is_null()) {
        dump.insert("defer_loading".into(), pydantic_bool(defer)?.into());
    }
    Ok(dump.into())
}

/// `ResponseFormat.model_dump(exclude_unset=True)`, after `set_json_schema`
/// lifts a legacy top-level `schema` without its `strict` property.
fn response_format_dump(format: &Value) -> Option<Value> {
    let kind = format.get("type")?;
    let json_schema = match (format.get("json_schema"), format.get("schema")) {
        (Some(Value::Object(json_schema)), _) if !json_schema.is_empty() => Some(
            json_schema
                .iter()
                .filter(|(key, _)| {
                    ["name", "description", "schema", "strict"].contains(&key.as_str())
                })
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect::<Map<_, _>>()
                .into(),
        ),
        (_, Some(Value::Object(schema))) if kind == "json_schema" && !schema.is_empty() => {
            let mut schema = schema.clone();
            if let Some(Value::Object(properties)) = schema.get_mut("properties") {
                properties.remove("strict");
            }
            Some(json!({ "schema": schema }))
        }
        _ => None,
    };
    let mut dump = json!({ "type": kind });
    if let Some(json_schema) = json_schema {
        dump["json_schema"] = json_schema;
    }
    Some(dump)
}

/// The request Dynamo's formatter sees, built the way SGLang calls its encoder.
struct KimiRequest {
    messages: Vec<Value>,
    tools: Option<Value>,
    tool_choice: Option<Value>,
    response_format: Option<Value>,
    args: HashMap<String, Value>,
}

impl OAIChatLikeRequest for KimiRequest {
    fn model(&self) -> String {
        String::new()
    }

    fn messages(&self) -> minijinja::Value {
        minijinja::Value::from_serialize(&self.messages)
    }

    fn tools(&self) -> Option<minijinja::Value> {
        self.tools.as_ref().map(minijinja::Value::from_serialize)
    }

    fn tool_choice(&self) -> Option<minijinja::Value> {
        self.tool_choice
            .as_ref()
            .map(minijinja::Value::from_serialize)
    }

    fn response_format(&self) -> Option<minijinja::Value> {
        self.response_format
            .as_ref()
            .map(minijinja::Value::from_serialize)
    }

    fn should_add_generation_prompt(&self) -> bool {
        true
    }

    fn chat_template_args(&self) -> Option<&HashMap<String, Value>> {
        Some(&self.args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tool(name: &str) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": name,
                "parameters": {"type": "object", "properties": {}}
            }
        })
    }

    #[test]
    fn named_tool_choice_narrows_request_tools_and_sets_required() {
        let request = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [sample_tool("get_weather"), sample_tool("write_audit_log")],
            "tool_choice": {"type": "function", "function": {"name": "write_audit_log"}}
        });
        let (prompt, _) = render(request, &HashMap::new(), None).unwrap();
        let text = prompt.as_str();
        assert!(text.contains("\"name\":\"write_audit_log\""));
        assert!(!text.contains("\"name\":\"get_weather\""));
        assert!(text.contains("`tool_choice=required`"));
    }

    #[test]
    fn named_tool_choice_on_message_tool_preserves_declaration_and_sets_required() {
        let request = json!({
            "messages": [
                {"role": "system", "content": "", "tools": [sample_tool("write_audit_log")]},
                {"role": "user", "content": "Hi"}
            ],
            "tools": [sample_tool("get_weather")],
            "tool_choice": {"type": "function", "function": {"name": "write_audit_log"}}
        });
        let (prompt, _) = render(request, &HashMap::new(), None).unwrap();
        let text = prompt.as_str();
        assert!(text.contains("\"name\":\"write_audit_log\""));
        assert!(!text.contains("\"name\":\"get_weather\""));
        assert!(text.contains("`tool_choice=required`"));
    }
}
