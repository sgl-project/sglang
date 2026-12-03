//! HTTP chat prompt rendering for llm-d prefix-cache routing.

mod http;
mod startup;
mod validate;

pub use http::build_router;
pub use startup::{RenderConfig, RenderService, StartupError};
