//! Kimi K3 prompts as SGLang's `serving_chat.py` builds them, on Dynamo's K3 formatter.

use std::collections::HashMap;

use dynamo_renderer::kimi_k3::KimiK3Formatter;
use dynamo_renderer::{OAIChatLikeRequest, OAIPromptFormatter};
use serde_json::{Map, Value, json};

use super::pydantic_dump::{
    engine_message, pydantic_bool, tool_arguments, validate_tool_call_names,
};
use super::template_context::prints_unlike_python;
use crate::py::py_truthy;
use crate::render::media::is_media_part_type;
use crate::render::template::{ChatInput, template_reasoning_args};
use crate::render::{PreparedChat, RenderError};

const IMAGE_PLACEHOLDER: &str = "<|kimi_image_placeholder|>";
const THINKING_EFFORTS: [&str; 3] = ["low", "high", "max"];
const DUPLICATE_TEMPLATE_ARGS: [&str; 3] = ["conversation", "messages", "tools"];
const UNSUPPORTED_TOKENIZER_ARGS: [&str; 5] = [
    "add_generation_prompt",
    "padding",
    "truncation",
    "max_length",
    "return_tensors",
];

/// Prepare a segmented K3 prompt and its separately encoded assistant prefix.
pub(crate) fn render(
    request: &Value,
    defaults: &HashMap<String, Value>,
    input: ChatInput,
) -> Result<PreparedChat, RenderError> {
    let Some(messages) = request["messages"].as_array() else {
        return Err("messages must be an array".into());
    };
    let mut messages = messages
        .iter()
        .map(|message| prepare_message(engine_message(message), input))
        .collect::<Result<Vec<_>, _>>()?;
    // `_handle_last_assistant_message`, which K3 runs only to continue the turn.
    let mut prefix = String::new();
    if request
        .get("continue_final_message")
        .map_or(Ok(false), pydantic_bool)?
        && let Some(last) = messages.last().filter(|m| m["role"] == "assistant")
        && let Some(content) = last["content"].as_str()
    {
        prefix = content.to_owned();
        messages.pop();
    }

    let (mut kwargs, effort) = template_reasoning_args(request, defaults, Default::default())?;
    if let Some(arg) = DUPLICATE_TEMPLATE_ARGS
        .iter()
        .find(|arg| kwargs.contains_key(**arg))
    {
        return Err(RenderError::Failed(format!(
            "chat_template_kwargs duplicates Kimi K3 template argument {arg}"
        )));
    }
    if request["chat_template_kwargs"]
        .as_object()
        .is_some_and(|own| own.contains_key("chat_template"))
    {
        return Err(RenderError::Failed(
            "Request-supplied chat_template is not allowed.".into(),
        ));
    }
    if kwargs.contains_key("chat_template") {
        return Err(RenderError::Declined(
            "chat_template_kwargs.chat_template".into(),
        ));
    }
    // The remaining tokenizer options require Python's handling of padding,
    // truncation, or output tensor types.
    if UNSUPPORTED_TOKENIZER_ARGS
        .iter()
        .any(|arg| kwargs.contains_key(*arg))
    {
        return Err(RenderError::Declined(
            "Kimi K3 tokenizer arguments in chat_template_kwargs".into(),
        ));
    }
    let thinking = kwargs.get("thinking").is_none_or(py_truthy);
    let thinking_effort = resolve_effort(&kwargs, effort.as_ref(), thinking)?;
    let tools = match request["tools"].as_array() {
        Some(tools) if !tools.is_empty() => Some(
            tools
                .iter()
                .map(|tool| tool_dump(tool, input))
                .collect::<Result<Value, _>>()?,
        ),
        _ => None,
    };
    // `_effective_tools`: the request's and system turns' declarations.
    let has_tools = tools.is_some() || messages.iter().any(|m| m.get("tools").is_some());
    // The encoder renders tool_choice="none" with or without tools, so a
    // client's explicit "none" reaches it either way. The "none" SGLang fills
    // in for a request without tools is never in the body, so it does not.
    let passes_tool_choice = match request["tool_choice"].as_str() {
        Some("required") => has_tools,
        Some("none") => true,
        _ => false,
    };
    if passes_tool_choice {
        kwargs
            .entry("tool_choice".into())
            .or_insert_with(|| request["tool_choice"].clone());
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
        // The encoder renders only these choices; a named one stays a constraint.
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
    // SGLang renders every declared tool, whatever the tool_choice.
    let prompt = KimiK3Formatter::new(false)
        .render_prompt(&encoder_input)
        .map_err(|error| {
            let msg = error.to_string();
            // Definite Python request validation errors fail with 400 rather
            // than declining to fallback.
            if msg.contains("does not support message role") || msg.contains("tool messages need") {
                RenderError::Failed(msg)
            } else {
                RenderError::Declined(format!("Kimi K3 formatter: {msg}"))
            }
        })?;
    let mut prepared = PreparedChat::new(prompt, prefix);
    prepared.chunking = crate::render::PromptChunking::KimiK3;
    Ok(prepared)
}

/// `tokenization_kimi.py` splits long text into 400k-char windows at 25k-char
/// runs.
#[cfg(feature = "tokenizer")]
pub(crate) fn kimi_k3_chunks<'a>(
    segments: &[dynamo_tokenizers::EncodeSegment<'a>],
) -> Vec<dynamo_tokenizers::EncodeSegment<'a>> {
    use dynamo_tokenizers::EncodeSegment;
    let mut chunks = Vec::with_capacity(segments.len());
    for segment in segments {
        let mut start = 0;
        if segment.text.len() > 25_000 {
            let (mut run, mut was_space) = (0, false);
            for (index, (offset, ch)) in segment.text.char_indices().enumerate() {
                let space = ch.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&ch);
                run = if space == was_space { run + 1 } else { 1 };
                if (index > 0 && index % 400_000 == 0) || run > 25_000 {
                    chunks.push(EncodeSegment::new(
                        &segment.text[start..offset],
                        segment.allow_special,
                    ));
                    (start, run) = (offset, 1);
                }
                was_space = space;
            }
        }
        chunks.push(EncodeSegment::new(
            &segment.text[start..],
            segment.allow_special,
        ));
    }
    chunks
}

/// `KimiK3ChatEncodingAdapter.encode_messages`: explicit tokenizer levels
/// take precedence over OpenAI tiers mapped from the effective request effort.
fn resolve_effort(
    kwargs: &HashMap<String, Value>,
    effort: Option<&Value>,
    thinking: bool,
) -> Result<Value, RenderError> {
    let supported = |effort: &Value| {
        effort
            .as_str()
            .is_some_and(|effort| THINKING_EFFORTS.contains(&effort))
    };
    let thinking_effort = match kwargs.get("thinking_effort") {
        Some(thinking_effort) => thinking_effort.clone(),
        None => effort
            .filter(|effort| supported(effort))
            .cloned()
            .unwrap_or_else(|| "max".into()),
    };
    // `build_chat_segments` rejects other efforts; Dynamo cannot leave out a null one.
    if thinking && !supported(&thinking_effort) {
        if thinking_effort.is_null() {
            return Err(RenderError::Declined("Kimi K3 null thinking_effort".into()));
        }
        return Err(format!("unsupported thinking_effort {thinking_effort}").into());
    }
    Ok(thinking_effort)
}

/// `KimiK3ChatEncodingAdapter.validate_request` checks declarations before encoding.
pub(in crate::render) fn validate_request(request: &Value) -> Result<(), String> {
    for (index, message) in request["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        let Some(tools) = message["tools"]
            .as_array()
            .filter(|tools| !tools.is_empty())
        else {
            continue;
        };
        let role = message["role"].as_str().unwrap_or_default();
        if !(role.eq_ignore_ascii_case("system") || role.eq_ignore_ascii_case("developer")) {
            return Err(format!(
                "messages[{index}]: only a system or developer message can declare tools"
            ));
        }
        if py_truthy(&message["content"]) {
            return Err(format!(
                "messages[{index}]: a message that declares tools must have no content"
            ));
        }
        for tool in tools {
            let name = tool["function"]["name"]
                .as_str()
                .unwrap_or_default()
                .as_bytes();
            if tool["type"] != "function"
                || name.is_empty()
                || name.len() > 256
                || !(name[0].is_ascii_alphabetic() || name[0] == b'_')
                || !name
                    .iter()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
            {
                return Err(format!(
                    "messages[{index}]: invalid function tool declaration"
                ));
            }
        }
    }
    let thinking = &request["thinking"];
    if !thinking.is_null()
        && !(thinking.is_object()
            && (thinking["type"].is_null()
                || matches!(
                    thinking["type"].as_str(),
                    Some("enabled" | "disabled" | "adaptive")
                )))
    {
        return Err("invalid thinking: expected an object whose type, if set, is enabled, disabled or adaptive".into());
    }
    Ok(())
}

/// `_prepare_kimi_k3_messages` on one dumped message, after
/// `normalize_assistant_tool_call_arguments(strict=False)`.
fn prepare_message(mut message: Value, input: ChatInput) -> Result<Value, RenderError> {
    validate_tool_call_names(&message)?;
    if let Some(parts) = message["content"].as_array_mut() {
        // Media expands into image tokens only on the engine.
        if parts
            .iter()
            .any(|part| part["type"].as_str().is_some_and(is_media_part_type))
        {
            return Err(RenderError::Declined("Kimi K3 media".into()));
        }
        if parts
            .iter()
            .any(|part| matches!(part["type"].as_str(), Some("thinking" | "reasoning")))
        {
            return Err(RenderError::Declined("thinking content parts".into()));
        }
        parts.retain(|part| part["type"] == "text");
    }
    neutralize(&mut message["content"]);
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
        message["tools"] = tools
            .iter()
            .map(|tool| tool_dump(tool, input))
            .collect::<Result<_, _>>()?;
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

/// `Tool.model_dump(exclude_unset=True)`: the fields the client set, coerced,
/// after `_validate_request` normalizes the schema types. The encoder sorts the keys.
fn tool_dump(tool: &Value, input: ChatInput) -> Result<Value, String> {
    let f = &tool["function"];
    f["name"].as_str().ok_or("tool function requires name")?;
    let mut function: Map<String, Value> = ["name", "description", "parameters"]
        .into_iter()
        .filter_map(|key| Some((key.into(), f.get(key)?.clone())))
        .collect();
    if let Some(parameters) = function.get_mut("parameters") {
        input.normalize_schema(parameters);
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

#[cfg(all(test, feature = "tokenizer"))]
mod chunk_tests {
    use dynamo_tokenizers::EncodeSegment;

    use super::kimi_k3_chunks;

    #[test]
    fn kimi_k3_chunks_splits_long_runs_and_preserves_utf8_boundaries() {
        // Short segment stays intact.
        let short = [EncodeSegment::new("hello world", true)];
        let out = kimi_k3_chunks(&short);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].text, "hello world");
        assert!(out[0].allow_special);

        // A 25,001-char run of 4-byte UTF-8 scalars splits cleanly at char 25,000.
        let long_utf8 = "🦀".repeat(25_005);
        let segs = [EncodeSegment::new(&long_utf8, false)];
        let out = kimi_k3_chunks(&segs);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].text.chars().count(), 25_000);
        assert_eq!(out[1].text.chars().count(), 5);
        assert!(out.iter().all(|s| !s.allow_special));
        let reassembled: String = out.iter().map(|s| s.text).collect();
        assert_eq!(reassembled, long_utf8);

        // ASCII separators U+001C..U+001F count as whitespace alongside spaces.
        let ws_run = format!("{}{}", " ".repeat(20_000), "\u{1c}".repeat(5_002));
        let out = kimi_k3_chunks(&[EncodeSegment::new(&ws_run, true)]);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].text.chars().count(), 25_000);
        assert_eq!(out[1].text.chars().count(), 2);

        // Alternating whitespace/non-whitespace still splits at the 400,000-char window.
        let alternating = "€ ".repeat(200_005);
        let out = kimi_k3_chunks(&[EncodeSegment::new(&alternating, true)]);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].text.chars().count(), 400_000);
        assert_eq!(out[1].text.chars().count(), 10);
        let reassembled: String = out.iter().map(|s| s.text).collect();
        assert_eq!(reassembled, alternating);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::json;

    use crate::render::{ChatFormatter, TemplateError};

    #[test]
    fn assistant_reasoning_alias_reaches_kimi_k3_renderer() {
        let defaults = HashMap::new();
        let with_alias = json!({
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Answer", "reasoning": "Plan"},
                {"role": "user", "content": "Follow up"},
            ]
        });
        let with_canonical = json!({
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Answer", "reasoning_content": "Plan"},
                {"role": "user", "content": "Follow up"},
            ]
        });
        let alias_prompt = ChatFormatter::KimiK3
            .render_request(with_alias, &defaults)
            .unwrap()
            .0
            .into_text();
        let canonical_prompt = ChatFormatter::KimiK3
            .render_request(with_canonical, &defaults)
            .unwrap()
            .0
            .into_text();
        assert_eq!(alias_prompt, canonical_prompt);

        let precedence = json!({
            "messages": [
                {"role": "user", "content": "Hi"},
                {
                    "role": "assistant",
                    "content": "Answer",
                    "reasoning_content": "Plan",
                    "reasoning": "Ignored",
                },
                {"role": "user", "content": "Follow up"},
            ]
        });
        let precedence_prompt = ChatFormatter::KimiK3
            .render_request(precedence, &defaults)
            .unwrap()
            .0
            .into_text();
        assert_eq!(precedence_prompt, canonical_prompt);
    }

    #[test]
    fn assistant_tool_call_requires_non_empty_function_name() {
        let defaults = HashMap::new();
        for function in [
            json!({"arguments": "{}"}),
            json!({"name": "", "arguments": "{}"}),
        ] {
            let request = json!({
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{"id": "c1", "type": "function", "function": function}],
                    },
                    {"role": "user", "content": "Next"},
                ]
            });
            let err = ChatFormatter::KimiK3
                .render_request(request, &defaults)
                .unwrap_err();
            assert!(
                matches!(
                    err,
                    TemplateError::Renderer { ref message }
                        if message.contains("'function.name' is required")
                ),
                "expected missing function.name error, got {err:?}"
            );
        }
    }

    #[test]
    fn off_effort_matches_none_and_invalid_request_effort_fails() {
        let formatter = ChatFormatter::KimiK3;
        let none_req = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "reasoning_effort": "none",
        });
        let off_req = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "reasoning_effort": "off",
        });
        let (none_prompt, _) = formatter.render_request(none_req, &HashMap::new()).unwrap();
        let (off_prompt, _) = formatter.render_request(off_req, &HashMap::new()).unwrap();
        assert_eq!(off_prompt.into_text(), none_prompt.into_text());

        let invalid = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "reasoning_effort": "bogus",
        });
        match formatter.render_request(invalid, &HashMap::new()) {
            Err(TemplateError::Renderer { message }) => {
                assert!(message.contains("invalid reasoning effort"), "{message}");
            }
            other => panic!("expected invalid effort error, got {other:?}"),
        }

        let required_without_tools = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "tool_choice": "required",
        });
        match formatter.render_request(required_without_tools, &HashMap::new()) {
            Err(TemplateError::Renderer { message }) => {
                assert_eq!(
                    message,
                    "Tools cannot be empty if tool choice is set to required."
                );
            }
            other => panic!("expected required-without-tools error, got {other:?}"),
        }
    }

    #[test]
    fn add_generation_prompt_kwarg_declines_instead_of_returning_400() {
        let formatter = ChatFormatter::KimiK3;
        let defaults = HashMap::new();
        // Python `serving_kimi_k3.py` pops `add_generation_prompt` instead of raising 400;
        // decline to fallback rather than returning a bogus client error.
        let req = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {"add_generation_prompt": false},
        });
        match formatter.prepare_chat(&req, &defaults) {
            Err(TemplateError::NeedsRenderFallback { message }) => {
                assert!(
                    message.contains("Kimi K3 tokenizer arguments"),
                    "unexpected decline message: {message}"
                );
            }
            other => {
                panic!("expected NeedsRenderFallback for add_generation_prompt, got {other:?}")
            }
        }

        // Duplicate template arguments (`conversation`, `messages`, `tools`) still fail with 400.
        for key in ["conversation", "messages", "tools"] {
            let dup = json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "chat_template_kwargs": {key: []},
            });
            match formatter.prepare_chat(&dup, &defaults) {
                Err(TemplateError::Renderer { message }) => {
                    assert!(
                        message.contains(&format!("duplicates Kimi K3 template argument {key}")),
                        "unexpected error for {key}: {message}"
                    );
                }
                other => panic!("expected Renderer 400 for {key}, got {other:?}"),
            }
        }
    }
}
