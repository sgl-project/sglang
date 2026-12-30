pub mod error;
pub mod protocol;
pub mod renderer;
pub mod server;
pub mod vision;

pub use error::RenderError;
pub use protocol::{HealthResponse, ImageMetadataInput, MmItem, RenderResponse};
pub use renderer::{ChatRenderer, RendererConfig};
pub use server::{bind_and_serve, build_router, serve};
pub use vision::{ImageGrid, VisionConfig, num_image_tokens, plan_deepseek_v41_grid};
