use serde_json::{Map, Value};

fn is_text_part(part: &Value) -> bool {
    part.as_object().is_some_and(|part| {
        part.len() == 2
            && part.get("type").and_then(Value::as_str) == Some("text")
            && part.get("text").is_some_and(Value::is_string)
    })
}

fn validate_message(message: &Value) -> Result<(), &'static str> {
    let message = message.as_object().ok_or("expected a message object")?;
    if message
        .keys()
        .any(|key| !matches!(key.as_str(), "role" | "content"))
    {
        return Err("only role and content are supported");
    }
    if !matches!(
        message.get("role").and_then(Value::as_str),
        Some("system" | "user" | "assistant")
    ) {
        return Err("expected a system, user or assistant role");
    }
    match message.get("content") {
        Some(Value::String(_)) => Ok(()),
        Some(Value::Array(parts)) if !parts.is_empty() && parts.iter().all(is_text_part) => Ok(()),
        _ => Err("content must be a string or a nonempty list of text parts"),
    }
}

pub(crate) fn validate_render_request(body: &Map<String, Value>) -> Result<(), String> {
    let present = |key: &str| body.get(key).filter(|v| !v.is_null());
    let messages = present("messages")
        .and_then(Value::as_array)
        .filter(|messages| !messages.is_empty())
        .ok_or("messages must be a nonempty array")?;
    for (index, message) in messages.iter().enumerate() {
        validate_message(message).map_err(|reason| format!("messages[{index}]: {reason}"))?;
    }
    if present("n").is_some_and(|v| v.as_u64() != Some(1)) {
        return Err("only n=1 is supported".into());
    }
    if present("tools").is_some_and(|v| !v.as_array().is_some_and(Vec::is_empty)) {
        return Err("tools must be empty".into());
    }
    if present("tool_choice").is_some_and(|v| !matches!(v.as_str(), Some("none" | "auto"))) {
        return Err("unsupported tool_choice".into());
    }
    for key in [
        "functions",
        "function_call",
        "input_ids",
        "doc_split_options",
        "mm_processor_kwargs",
        "modalities",
        "audio",
        "prediction",
        "web_search_options",
    ] {
        if present(key).is_some() {
            return Err(format!("unsupported field: {key}"));
        }
    }
    if let Some(params) = present("kv_transfer_params") {
        let params = params
            .as_object()
            .ok_or("kv_transfer_params must be an object")?;
        if params
            .get("prompt_token_ids")
            .is_some_and(|ids| !ids.is_null())
        {
            return Err("kv_transfer_params already supplies prompt_token_ids".into());
        }
    }
    if let Some(kwargs) = present("chat_template_kwargs") {
        let kwargs = kwargs
            .as_object()
            .ok_or("chat_template_kwargs must be an object")?;
        if kwargs.contains_key("chat_template") {
            return Err("chat_template_kwargs cannot set chat_template".into());
        }
    }
    if body.keys().any(|key| key.starts_with("_format_")) {
        return Err("reserved _format_ field".into());
    }
    if let Some(format) = present("response_format") {
        let format = format
            .as_object()
            .ok_or("response_format must be an object")?;
        if format.len() != 1 || format.get("type").and_then(Value::as_str) != Some("text") {
            return Err("only the text response_format is supported".into());
        }
    }
    // llm-d's forwardtokens/plugin.go::hasField also treats false and "" as absent.
    for key in ["echo", "return_prompt_text"] {
        if present(key).is_some_and(|v| v.as_bool() != Some(false) && v.as_str() != Some("")) {
            return Err(format!("{key} is unsupported for forwarded IDs"));
        }
    }
    Ok(())
}
