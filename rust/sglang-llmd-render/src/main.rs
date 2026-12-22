use std::collections::HashMap;
use std::sync::Arc;

use clap::Parser;
use serde_json::Value;
use sglang_llmd_render::{RenderConfig, RenderService, build_router};
use tokio::net::TcpListener;
use tokio::signal;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Checkpoint directory or locally cached Hugging Face model ID.
    #[arg(long)]
    model_dir: String,
    /// Exact model name accepted in render requests.
    #[arg(long)]
    model_name: String,
    #[arg(long)]
    revision: Option<String>,
    #[arg(long)]
    chat_template: Option<String>,
    #[arg(long)]
    tool_call_parser: Option<String>,
    #[arg(long)]
    reasoning_parser: Option<String>,
    #[arg(long)]
    hf_chat_template_name: Option<String>,
    /// Apply multimodal worker restrictions even without checkpoint metadata.
    #[arg(long)]
    multimodal: bool,
    #[arg(long, default_value = "{}", value_parser = parse_kwargs)]
    default_chat_template_kwargs: HashMap<String, Value>,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8090)]
    port: u16,
    #[arg(long, default_value_t = 8 * 1024 * 1024)]
    max_body_bytes: usize,
}

fn parse_kwargs(raw: &str) -> Result<HashMap<String, Value>, serde_json::Error> {
    serde_json::from_str(raw)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();
    let service = RenderService::new(RenderConfig {
        model_dir: args.model_dir,
        model_name: args.model_name,
        revision: args.revision,
        chat_template: args.chat_template,
        tool_call_parser: args.tool_call_parser,
        reasoning_parser: args.reasoning_parser,
        hf_chat_template_name: args.hf_chat_template_name,
        multimodal: args.multimodal,
        default_chat_template_kwargs: args.default_chat_template_kwargs,
        max_body_bytes: args.max_body_bytes,
    })?;
    let listener = TcpListener::bind((args.host.as_str(), args.port)).await?;
    tracing::info!(address = %listener.local_addr()?, "listening for render requests");
    axum::serve(listener, build_router(Arc::new(service)))
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        let mut terminate = signal::unix::signal(signal::unix::SignalKind::terminate())
            .expect("install SIGTERM handler");
        tokio::select! {
            result = signal::ctrl_c() => result.expect("install SIGINT handler"),
            _ = terminate.recv() => {}
        }
    }
    #[cfg(not(unix))]
    signal::ctrl_c().await.expect("install Ctrl-C handler");
}

#[cfg(test)]
mod tests {
    use super::*;

    const REQUIRED: [&str; 5] = [
        "render",
        "--model-dir",
        "checkpoint",
        "--model-name",
        "served",
    ];

    #[test]
    fn cli_defaults() {
        let args = Args::try_parse_from(REQUIRED).unwrap();
        assert_eq!(args.host, "127.0.0.1");
        assert_eq!(args.port, 8090);
        assert_eq!(args.max_body_bytes, 8 * 1024 * 1024);
        assert!(!args.multimodal);
        assert!(args.default_chat_template_kwargs.is_empty());
        assert!(args.revision.is_none());
        assert!(args.chat_template.is_none());
        assert!(args.hf_chat_template_name.is_none());
        assert!(args.tool_call_parser.is_none());
        assert!(args.reasoning_parser.is_none());
    }

    #[test]
    fn template_kwargs_require_a_json_object() {
        let parse = |raw| {
            Args::try_parse_from(
                REQUIRED
                    .into_iter()
                    .chain(["--default-chat-template-kwargs", raw]),
            )
        };
        let args = parse(r#"{"enable_thinking":false}"#).unwrap();
        assert_eq!(args.default_chat_template_kwargs["enable_thinking"], false);
        for raw in ["[]", r#""x""#] {
            let err = parse(raw).err().expect("non-object kwargs must fail");
            assert!(err.to_string().contains("expected a map"), "{raw}: {err}");
        }
    }
}
