use std::collections::HashMap;
use std::process::ExitCode;
use std::sync::Arc;

use clap::Parser;
use serde_json::Value;
use sglang_processor::TokenizerBackend;
use sglang_renderer::{ChatRenderer, RendererConfig, bind_and_serve};

#[derive(Debug, Parser)]
#[command(
    name = "sglang-renderer",
    about = "Standalone CPU-only Rust chat renderer and tokenizer service"
)]
struct Args {
    /// Local checkpoint directory or HuggingFace model path.
    #[arg(long)]
    model_path: String,

    /// Optional tokenizer path (defaults to --model-path).
    #[arg(long)]
    tokenizer_path: Option<String>,

    /// Optional model/tokenizer revision.
    #[arg(long)]
    revision: Option<String>,

    /// Bind host address.
    #[arg(long, default_value = "0.0.0.0")]
    host: String,

    /// Bind TCP port.
    #[arg(long, default_value_t = 8400)]
    port: u16,

    /// Optional chat template override (built-in name or file path).
    #[arg(long)]
    chat_template: Option<String>,

    /// Optional named HuggingFace chat template variant.
    #[arg(long)]
    hf_chat_template_name: Option<String>,

    /// Optional reasoning parser name (inferred from model when unset).
    #[arg(long)]
    reasoning_parser: Option<String>,

    /// Optional tool-call parser name.
    #[arg(long)]
    tool_call_parser: Option<String>,

    /// Optional JSON object of default chat_template_kwargs.
    #[arg(long)]
    default_chat_template_kwargs: Option<String>,

    /// Tokenizer backend: huggingface or fastokens.
    #[arg(long, default_value = "huggingface")]
    tokenizer_backend: TokenizerBackend,
}

#[tokio::main]
async fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let default_chat_template_kwargs = match parse_default_kwargs(args.default_chat_template_kwargs)
    {
        Ok(kwargs) => kwargs,
        Err(err) => {
            tracing::error!(%err, "invalid --default-chat-template-kwargs");
            return ExitCode::FAILURE;
        }
    };

    let config = RendererConfig {
        model_path: args.model_path,
        tokenizer_path: args.tokenizer_path,
        revision: args.revision,
        chat_template: args.chat_template,
        hf_chat_template_name: args.hf_chat_template_name,
        reasoning_parser: args.reasoning_parser,
        tool_call_parser: args.tool_call_parser,
        default_chat_template_kwargs,
        tokenizer_backend: args.tokenizer_backend,
    };

    let renderer = match ChatRenderer::load(&config) {
        Ok(renderer) => Arc::new(renderer),
        Err(err) => {
            tracing::error!(%err, "failed to load renderer");
            return ExitCode::FAILURE;
        }
    };

    if let Err(err) = bind_and_serve(&args.host, args.port, renderer).await {
        tracing::error!(%err, "server failed");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn parse_default_kwargs(raw: Option<String>) -> Result<HashMap<String, Value>, String> {
    let Some(raw) = raw else {
        return Ok(HashMap::new());
    };
    let parsed: Value = serde_json::from_str(&raw).map_err(|err| err.to_string())?;
    let object = parsed
        .as_object()
        .ok_or_else(|| "must be a JSON object".to_owned())?;
    Ok(object.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
}
