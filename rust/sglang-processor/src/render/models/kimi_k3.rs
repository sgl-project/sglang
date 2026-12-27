//! Kimi K3 prompts as SGLang's `serving_chat.py` builds them, on Dynamo's K3 formatter.

use std::collections::HashMap;

use dynamo_renderer::kimi_k3::KimiK3Formatter;
use dynamo_renderer::{OAIChatLikeRequest, OAIPromptFormatter};
use serde_json::{Map, Value, json};

use super::pydantic_dump::{
    continues_final_message, engine_message, tool_arguments, validate_tool_call_names,
};
use super::template_context::{prints_unlike_python, request_chat_template_error};
use crate::chat_protocol::{is_media_part_type, pydantic_bool};
use crate::py::py_truthy;
use crate::render::template::{ChatInput, template_reasoning_args};
use crate::render::{PreparedChat, RenderError};

const IMAGE_PLACEHOLDER: &str = "<|kimi_image_placeholder|>";
const THINKING_EFFORTS: [&str; 3] = ["low", "high", "max"];
const THINKING_EFFORTS_K31: [&str; 4] = ["low", "medium", "high", "max"];
const DUPLICATE_TEMPLATE_ARGS: [&str; 3] = ["conversation", "messages", "tools"];
const UNSUPPORTED_TOKENIZER_ARGS: [&str; 2] = ["padding", "return_tensors"];

/// Prepare a segmented K3 prompt and its separately encoded assistant prefix.
pub(crate) fn render(
    is_k31: bool,
    request: &Value,
    defaults: &HashMap<String, Value>,
    input: ChatInput,
) -> Result<PreparedChat, RenderError> {
    validate_request(request)?;
    let continuing = continues_final_message(request)?;
    let Some(messages) = request["messages"].as_array() else {
        return Err("messages must be an array".into());
    };
    let mut messages = messages
        .iter()
        .map(|message| prepare_message(engine_message(message)?, input))
        .collect::<Result<Vec<_>, _>>()?;
    // `_handle_last_assistant_message`, which K3 runs only to continue the turn.
    let mut prefix = String::new();
    if continuing
        && let Some(last) = messages.last().filter(|m| m["role"] == "assistant")
        && let Some(content) = last["content"].as_str()
    {
        prefix = content.to_owned();
        messages.pop();
    }

    let (mut kwargs, effort) = template_reasoning_args(request, defaults, Default::default())?;
    let truncate_prompt_to = truncation(&kwargs)?;
    if let Some(arg) = DUPLICATE_TEMPLATE_ARGS
        .iter()
        .find(|arg| kwargs.contains_key(**arg))
    {
        return Err(RenderError::Failed(format!(
            "chat_template_kwargs duplicates Kimi K3 template argument {arg}"
        )));
    }
    if let Some(message) = request_chat_template_error(request, Some(defaults)) {
        return Err(RenderError::Failed(message.into()));
    }
    if kwargs.contains_key("chat_template") {
        return Err(RenderError::Declined(
            "chat_template_kwargs.chat_template".into(),
        ));
    }
    // The remaining tokenizer options require Python's handling of padding or
    // output tensor types.
    if UNSUPPORTED_TOKENIZER_ARGS
        .iter()
        .any(|arg| kwargs.contains_key(*arg))
    {
        return Err(RenderError::Declined(
            "Kimi K3 tokenizer arguments in chat_template_kwargs".into(),
        ));
    }
    let thinking = kwargs.get("thinking").is_none_or(py_truthy);
    let thinking_effort = resolve_effort(is_k31, &kwargs, effort.as_ref())?;
    let mut tools = match request["tools"].as_array() {
        Some(tools) if !tools.is_empty() => Some(
            tools
                .iter()
                .map(|tool| tool_dump(tool, input))
                .collect::<Result<Vec<Value>, _>>()?,
        ),
        _ => None,
    };
    // `_effective_tools`: the request's and system turns' declarations.
    let has_tools = tools.is_some() || messages.iter().any(|m| m.get("tools").is_some());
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
            .entry("tool_choice".into())
            .or_insert_with(|| "required".into());
    } else if request["tool_choice"].as_str() == Some("none") {
        kwargs
            .entry("tool_choice".into())
            .or_insert_with(|| "none".into());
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

    let mut encoder_args = HashMap::from([("thinking".into(), thinking.into())]);
    match thinking_effort {
        Some(level) => {
            encoder_args.insert("thinking_effort".into(), level.into());
        }
        None => {
            encoder_args.insert("emit_default_thinking_effort".into(), false.into());
        }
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
        args: encoder_args,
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
    validate_kimi_messages(&encoder_input.messages)?;
    let formatter = if is_k31 {
        KimiK3Formatter::new_k31(false)
    } else {
        KimiK3Formatter::new(false)
    };
    let prompt = formatter
        .render_prompt(&encoder_input)
        .map_err(|error| RenderError::Declined(format!("Kimi K3 formatter: {error}")))?;
    let mut prepared = PreparedChat::new(prompt, prefix);
    prepared.chunking = crate::render::PromptChunking::KimiK3;
    prepared.truncate_prompt_to = truncate_prompt_to;
    Ok(prepared)
}

/// Validate definite Kimi K3 message-level client errors before calling
/// `dynamo-renderer`'s `KimiK3Formatter` so remaining formatter errors represent
/// unsupported-shape declines rather than fragile substring matches.
fn validate_kimi_messages(messages: &[Value]) -> Result<(), RenderError> {
    let mut previous_tool_calls: Option<&Value> = None;
    let mut tool_index: usize = 0;
    for message in messages {
        let role = message["role"].as_str().unwrap_or_default();
        match role {
            "user" | "system" | "developer" => {}
            "assistant" => {
                previous_tool_calls = message.get("tool_calls");
                tool_index = 0;
            }
            "tool" => {
                tool_index += 1;
                let fallback_name = previous_tool_calls
                    .and_then(Value::as_array)
                    .and_then(|calls| calls.get(tool_index - 1))
                    .map(|call| call.get("function").unwrap_or(call))
                    .and_then(|function| function.get("name"))
                    .and_then(Value::as_str);
                let has_name = message
                    .get("tool")
                    .or_else(|| message.get("name"))
                    .and_then(Value::as_str)
                    .or(fallback_name)
                    .is_some();
                if !has_name {
                    return Err(RenderError::Failed(
                        "Kimi K3 tool messages need a tool/name or a preceding assistant tool call"
                            .into(),
                    ));
                }
            }
            unsupported => {
                return Err(RenderError::Failed(format!(
                    "Kimi K3 does not support message role {unsupported:?}"
                )));
            }
        }
    }
    Ok(())
}

/// `tokenization_kimi.py` splits long text into 400k-char windows at 25k-char
/// runs so BPE stays aligned with Kimi-K3's Python tokenizer.
#[cfg(feature = "tokenizer")]
pub fn kimi_k3_chunks<'a>(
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

/// K3's `_truncate` slices IDs with `ids[:max_length]` when truncation is truthy.
fn truncation(kwargs: &HashMap<String, Value>) -> Result<Option<i64>, RenderError> {
    if !kwargs.get("truncation").is_some_and(py_truthy) {
        return Ok(None);
    }
    match kwargs.get("max_length") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(length)) => Ok(Some(i64::from(*length))),
        Some(Value::Number(length)) if length.is_i64() => Ok(length.as_i64()),
        // A positive integer larger than i64 cannot truncate an in-memory prompt.
        Some(Value::Number(length)) if length.is_u64() => Ok(Some(i64::MAX)),
        Some(_) => Err("Kimi K3 max_length must be an integer when truncation is enabled".into()),
    }
}

/// `KimiK3ChatEncodingAdapter.encode_messages`: explicit tokenizer levels
/// take precedence over OpenAI tiers mapped from the effective request effort.
fn resolve_effort(
    is_k31: bool,
    kwargs: &HashMap<String, Value>,
    effort: Option<&Value>,
) -> Result<Option<&'static str>, RenderError> {
    let levels: &[&'static str] = if is_k31 {
        &THINKING_EFFORTS_K31
    } else {
        &THINKING_EFFORTS
    };
    if let Some(explicit) = kwargs.get("thinking_effort") {
        return match explicit {
            Value::Null => Ok(None),
            value => levels
                .iter()
                .copied()
                .find(|level| value == *level)
                .map(Some)
                .ok_or_else(|| {
                    format!("invalid chat_template_kwargs.thinking_effort {value}").into()
                }),
        };
    }
    if kwargs.get("thinking") == Some(&Value::Bool(false)) {
        return Ok(Some("max"));
    }
    match effort {
        None => Ok(Some("max")),
        Some(value) => match value.as_str() {
            Some("minimal" | "low") => Ok(Some("low")),
            Some("medium") if is_k31 => Ok(Some("medium")),
            Some("medium" | "high") => Ok(Some("high")),
            Some("none" | "xhigh" | "ultra" | "max") => Ok(Some("max")),
            _ => Err(format!("unsupported Kimi K3 reasoning_effort {value}").into()),
        },
    }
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
        // Neutralize raw JSON text before parsing, matching Python's `as_sent` order.
        neutralize(arguments);
        if let Some(text) = arguments.as_str().filter(|text| !text.is_empty()) {
            // Python uses `history_tool_call_arguments = "as_sent"` (`serving_kimi_k3.py`),
            // preserving raw JSON literal bytes for non-string values and keeping
            // duplicate keys in `_parse_arguments_object`. Only flatten unique-key
            // string-valued objects for Dynamo, preserving insertion order.
            *arguments = Value::Object(parse_string_arguments_object(text)?);
        }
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

fn parse_string_arguments_object(text: &str) -> Result<Map<String, Value>, RenderError> {
    use serde::Deserializer as _;

    struct StringObjectVisitor<'a> {
        duplicate_key: &'a mut bool,
    }

    impl<'de> serde::de::Visitor<'de> for StringObjectVisitor<'_> {
        type Value = Map<String, Value>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a JSON object with string values and unique keys")
        }

        fn visit_map<A>(self, mut access: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::MapAccess<'de>,
        {
            let mut map = Map::new();
            while let Some(key) = access.next_key::<String>()? {
                if map.contains_key(&key) {
                    *self.duplicate_key = true;
                    return Err(serde::de::Error::custom("duplicate key"));
                }
                let value = access.next_value::<String>()?;
                map.insert(key, Value::String(value));
            }
            Ok(map)
        }
    }

    let mut duplicate_key = false;
    let mut deserializer = serde_json::Deserializer::from_str(text);
    let result = deserializer
        .deserialize_map(StringObjectVisitor {
            duplicate_key: &mut duplicate_key,
        })
        .and_then(|map| deserializer.end().map(|()| map));
    result.map_err(|_| {
        if duplicate_key {
            RenderError::Declined("Kimi K3 duplicate tool argument keys".into())
        } else {
            RenderError::Declined("Kimi K3 raw tool arguments".into())
        }
    })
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
    use super::*;
    use crate::render::{ChatFormatter, TemplateError};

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
        let prepared = render(false, &request, &HashMap::new(), ChatInput::Chat).unwrap();
        let text = prepared.prompt.as_str();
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
        let prepared = render(false, &request, &HashMap::new(), ChatInput::Chat).unwrap();
        let text = prepared.prompt.as_str();
        assert!(text.contains("\"name\":\"write_audit_log\""));
        assert!(!text.contains("\"name\":\"get_weather\""));
        assert!(text.contains("`tool_choice=required`"));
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

        let required_without_tools = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "tool_choice": "required",
        });
        match ChatFormatter::KimiK3.render_request(required_without_tools, &HashMap::new()) {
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
    fn add_generation_prompt_kwarg_is_ignored_while_duplicate_args_return_400() {
        let defaults = HashMap::new();
        let base = json!({
            "messages": [{"role": "user", "content": "Hi"}],
        });
        // Python `serving_kimi_k3.py` pops `add_generation_prompt` and ignores it.
        let with_add_gen = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {"add_generation_prompt": false},
        });
        for formatter in [ChatFormatter::KimiK3, ChatFormatter::KimiK31] {
            let expected = formatter
                .prepare_chat(&base, &defaults)
                .unwrap()
                .into_text();
            let actual = formatter
                .prepare_chat(&with_add_gen, &defaults)
                .unwrap()
                .into_text();
            assert_eq!(actual, expected);

            // Duplicate template arguments (`conversation`, `messages`, `tools`) fail with 400.
            for key in ["conversation", "messages", "tools"] {
                let dup = json!({
                    "messages": [{"role": "user", "content": "Hi"}],
                    "chat_template_kwargs": {key: []},
                });
                match formatter.prepare_chat(&dup, &defaults) {
                    Err(TemplateError::Renderer { message }) => {
                        assert!(
                            message
                                .contains(&format!("duplicates Kimi K3 template argument {key}")),
                            "unexpected error for {key}: {message}"
                        );
                    }
                    other => panic!("expected Renderer 400 for {key}, got {other:?}"),
                }
            }

            // Unsupported tokenizer arguments (`padding`, `return_tensors`) decline to fallback.
            for key in ["padding", "return_tensors"] {
                let req = json!({
                    "messages": [{"role": "user", "content": "Hi"}],
                    "chat_template_kwargs": {key: true},
                });
                match formatter.prepare_chat(&req, &defaults) {
                    Err(TemplateError::NeedsRenderFallback { message }) => {
                        assert!(
                            message.contains("Kimi K3 tokenizer arguments"),
                            "unexpected decline message for {key}: {message}"
                        );
                    }
                    other => panic!("expected NeedsRenderFallback for {key}, got {other:?}"),
                }
            }
        }
    }

    fn tool_call_request(arguments: &str) -> Value {
        json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": arguments}
                    }]
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
                {"role": "user", "content": "next"}
            ]
        })
    }

    #[test]
    fn tool_argument_visitor_accepts_colons_and_declines_non_strings_or_duplicates() {
        let accepted = [
            ("empty_object", "{}", vec![]),
            (
                "url_and_timestamp",
                r#"{"url":"https://a.b:8443/x?t=12:34:56","ts":"12:34:56"}"#,
                vec![("url", "https://a.b:8443/x?t=12:34:56"), ("ts", "12:34:56")],
            ),
            (
                "escaped_unicode_order",
                r#"{"z:clé":"a\"b:c\\d","a:1":"é:2"}"#,
                vec![("z:clé", r#"a"b:c\d"#), ("a:1", "é:2")],
            ),
            ("empty_key_and_ws", r#"{"":"v:1"}   "#, vec![("", "v:1")]),
        ];
        for (name, raw, expected) in accepted {
            let map =
                parse_string_arguments_object(raw).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            let actual: Vec<(&str, &str)> = map
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str().unwrap()))
                .collect();
            assert_eq!(actual, expected, "{name}");
        }

        for raw in [r#"{"a":"1","a":"2"}"#, r#"{"a":"1","\u0061":"2"}"#] {
            assert!(matches!(
                parse_string_arguments_object(raw),
                Err(RenderError::Declined(ref msg)) if msg.contains("duplicate")
            ));
        }

        for raw in [
            r#"{"a":{"b":"c"}}"#,
            r#"{"a":["1"]}"#,
            r#"{"a":42}"#,
            r#"{"a":true}"#,
            r#"{"a":null}"#,
            r#"["a"]"#,
            r#""hello""#,
            "not json",
            r#"{"a":"1"} extra"#,
        ] {
            assert!(
                matches!(
                    parse_string_arguments_object(raw),
                    Err(RenderError::Declined(ref msg)) if msg.contains("raw tool arguments")
                ),
                "{raw}"
            );
        }

        let rendered = render(
            false,
            &tool_call_request(r#"{"url":"https://a.b:8443/x?t=12:34:56","ts":"12:34:56"}"#),
            &HashMap::new(),
            ChatInput::Chat,
        )
        .unwrap();
        assert!(rendered.prompt.as_str().contains(
            r#"<|open|>argument key="url" type="string"<|sep|>https://a.b:8443/x?t=12:34:56<|close|>argument<|sep|>"#
        ));
    }

    #[test]
    fn kimi_k31_effort_null_thinking_effort_and_render_template() {
        assert_eq!(
            resolve_effort(false, &HashMap::new(), Some(&json!("medium"))).unwrap(),
            Some("high")
        );
        assert_eq!(
            resolve_effort(true, &HashMap::new(), Some(&json!("medium"))).unwrap(),
            Some("medium")
        );
        // Exact `Bool(false)` overrides effort to `"max"`, whereas falsy `0`/`null` do not.
        let low = json!("low");
        assert_eq!(
            resolve_effort(
                false,
                &HashMap::from([("thinking".into(), json!(false))]),
                Some(&low)
            )
            .unwrap(),
            Some("max")
        );
        assert_eq!(
            resolve_effort(
                false,
                &HashMap::from([("thinking".into(), json!(0))]),
                Some(&low)
            )
            .unwrap(),
            Some("low")
        );
        assert!(matches!(
            resolve_effort(true, &HashMap::new(), Some(&json!(0.5))),
            Err(RenderError::Failed(ref msg)) if msg.contains("unsupported Kimi K3 reasoning_effort")
        ));

        // Explicit `thinking_effort: null` omits the default effort system message cleanly.
        let null_effort = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"thinking_effort": null}
        });
        let null_rendered = render(false, &null_effort, &HashMap::new(), ChatInput::Chat).unwrap();
        assert!(!null_rendered.prompt.as_str().contains("thinking_effort="));

        // K3 maps OpenAI `"medium"` to `"high"`, while K3.1 maps it to `"medium"` (declined below).
        let req_medium = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "medium"
        });
        assert!(
            render(false, &req_medium, &HashMap::new(), ChatInput::Chat)
                .unwrap()
                .prompt
                .as_str()
                .contains("thinking_effort=high")
        );
        // K3.1 maps OpenAI "medium" to "medium" (declined cleanly until Dynamo supports it).
        assert!(matches!(
            render(true, &req_medium, &HashMap::new(), ChatInput::Chat),
            Err(RenderError::Declined(ref msg)) if msg.contains("medium")
        ));
        assert!(matches!(
            render(
                false,
                &json!({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"thinking_effort": "medium"}}),
                &HashMap::new(),
                ChatInput::Chat,
            ),
            Err(RenderError::Failed(ref msg)) if msg.contains("thinking_effort") && msg.contains("medium")
        ));

        // `ChatFormatter::KimiK31.render_template` splits trailing assistant turns only when continuing.
        let defaults = HashMap::new();
        let body = json!({"model": "m", "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hel"}]});
        let typed: dynamo_protocols::types::CreateChatCompletionRequest =
            serde_json::from_value(body.clone()).unwrap();
        let (prompt, cont) = ChatFormatter::KimiK31
            .render_template(&typed, &crate::render::TemplateArgs::new(&body, &defaults))
            .unwrap();
        assert!(cont.is_empty() && prompt.as_str().contains("Hel"));
        let mut cont_body = body;
        cont_body["continue_final_message"] = json!(true);
        let (prompt_c, cont_c) = ChatFormatter::KimiK31
            .render_template(
                &typed,
                &crate::render::TemplateArgs::new(&cont_body, &defaults),
            )
            .unwrap();
        assert_eq!(cont_c, "Hel");
        assert!(!prompt_c.as_str().contains("Hel"));
    }

    #[test]
    fn neutralize_runs_before_parsing_string_tool_arguments() {
        let prepared = render(
            false,
            &tool_call_request(r#"{"<|kimi_image_placeholder|>":"v"}"#),
            &HashMap::new(),
            ChatInput::Chat,
        )
        .unwrap();
        assert!(
            prepared
                .prompt
                .as_str()
                .contains(r#"argument key="<| kimi_image_placeholder |>""#)
        );
        // JSON-escaped placeholder (`\u003c`) is NOT matched by pre-parse neutralization.
        let escaped = render(
            false,
            &tool_call_request(r#"{"k":"\u003c|kimi_image_placeholder|>"}"#),
            &HashMap::new(),
            ChatInput::Chat,
        )
        .unwrap();
        assert!(
            escaped
                .prompt
                .as_str()
                .contains("<|sep|><|kimi_image_placeholder|><|close|>argument")
        );
        // Raw + spaced placeholder keys collide into duplicate keys after neutralization.
        assert!(matches!(
            render(
                false,
                &tool_call_request(
                    r#"{"<|kimi_image_placeholder|>":"1","<| kimi_image_placeholder |>":"2"}"#
                ),
                &HashMap::new(),
                ChatInput::Chat,
            ),
            Err(RenderError::Declined(ref msg)) if msg.contains("duplicate")
        ));
    }

    #[test]
    fn truncation_kwargs_and_validate_request_boundaries() {
        let defaults = HashMap::new();
        let trunc_req = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"truncation": true, "max_length": 8},
        });
        for formatter in [ChatFormatter::KimiK3, ChatFormatter::KimiK31] {
            assert!(matches!(
                formatter.render_request(trunc_req.clone(), &defaults),
                Err(TemplateError::NeedsRenderFallback { ref message })
                    if message.contains("token-level truncation")
            ));
        }

        let kw = |entries: &[(&str, Value)]| -> HashMap<String, Value> {
            entries
                .iter()
                .map(|(k, v)| ((*k).to_owned(), v.clone()))
                .collect()
        };
        for (entries, want) in [
            (
                &[("truncation", json!(false)), ("max_length", json!("bad"))][..],
                None,
            ),
            (
                &[("truncation", json!(true)), ("max_length", Value::Null)],
                None,
            ),
            (
                &[("truncation", json!(true)), ("max_length", json!(true))],
                Some(1),
            ),
            (
                &[("truncation", json!(true)), ("max_length", json!(false))],
                Some(0),
            ),
            (
                &[("truncation", json!(true)), ("max_length", json!(-3))],
                Some(-3),
            ),
            (
                &[("truncation", json!(true)), ("max_length", json!(u64::MAX))],
                Some(i64::MAX),
            ),
        ] {
            assert_eq!(truncation(&kw(entries)).unwrap(), want);
        }
        assert!(matches!(
            truncation(&kw(&[("truncation", json!(true)), ("max_length", json!(1.5))])),
            Err(RenderError::Failed(ref msg)) if msg.contains("max_length must be an integer")
        ));

        let name_256 = format!("_{}", "a".repeat(255));
        let name_257 = format!("_{}", "a".repeat(256));
        validate_request(&json!({
            "messages": [{"role": "system", "content": [], "tools": [sample_tool(&name_256)]}, {"role": "user", "content": "hi"}],
            "thinking": {"type": null},
        }))
        .unwrap();
        assert!(
            validate_request(&json!({
                "messages": [{"role": "system", "content": [{"type": "text", "text": ""}], "tools": [sample_tool("ok")]}, {"role": "user", "content": "hi"}]
            }))
            .unwrap_err()
            .contains("must have no content")
        );
        for bad_tool in [
            json!({"type": "custom", "function": {"name": "ok"}}),
            sample_tool("1foo"),
            sample_tool(&name_257),
        ] {
            assert!(
                validate_request(&json!({"messages": [{"role": "system", "content": "", "tools": [bad_tool]}, {"role": "user", "content": "hi"}]}))
                    .unwrap_err()
                    .contains("invalid function tool declaration")
            );
        }
        assert!(
            validate_request(
                &json!({"messages": [{"role": "user", "content": "hi"}], "thinking": "enabled"})
            )
            .unwrap_err()
            .contains("invalid thinking")
        );
    }
}
