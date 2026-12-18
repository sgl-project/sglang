// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

pub(crate) const IMAGE_TEMPLATE: &str = "{% for m in messages %}{% if m.content is string %}\
    {{ m.content }}{% else %}{% for p in m.content %}{% if p.type == 'image' %}]<]image[>[\
    {% else %}{{ p.text }}{% endif %}{% endfor %}{% endif %}|{% endfor %}";

pub(crate) const IMAGE_TOKENS: [&str; 3] =
    ["]<]image[>[", "]<]start of image[>[", "]<]end of image[>["];

pub(crate) fn image_tokenizer(dir: &std::path::Path) -> String {
    image_model_dir(
        dir,
        &IMAGE_TOKENS,
        serde_json::json!({ "chat_template": IMAGE_TEMPLATE }),
        Some(serde_json::json!({
            "model_type": "minimax_m3_vl",
            "architectures": ["MiniMaxM3SparseForConditionalGeneration"]
        })),
    )
}

pub(crate) fn image_model_dir(
    dir: &std::path::Path,
    tokens: &[&str],
    tokenizer_config: serde_json::Value,
    config: Option<serde_json::Value>,
) -> String {
    let mut tokenizer: serde_json::Value =
        serde_json::from_str(include_str!("tiny_tokenizer.json")).unwrap();
    for (id, content) in (257..).zip(tokens) {
        tokenizer["added_tokens"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": id, "content": content, "special": true, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false
            }));
    }
    let path = dir.join("tokenizer.json");
    std::fs::write(&path, tokenizer.to_string()).unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        tokenizer_config.to_string(),
    )
    .unwrap();
    if let Some(config) = config {
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    }
    path.to_str().unwrap().to_owned()
}
