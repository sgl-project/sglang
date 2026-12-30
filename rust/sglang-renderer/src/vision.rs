use serde_json::Value;

use crate::error::RenderError;
use crate::protocol::ImageMetadataInput;

// Defaults match `python/sglang/srt/configs/deepseek_v4.py`.
pub const DEFAULT_VISION_PATCH_SIZE: u32 = 14;
pub const DEFAULT_VISION_DOWNSAMPLE_RATIO: u32 = 3;
pub const DEFAULT_VISION_MAX_N_TOKEN: u32 = 1024;
pub const DEFAULT_VISION_MIN_PIXELS: u64 = 295_936;
pub const DEFAULT_DEEPSEEK_V41_IMAGE_TOKEN_ID: u32 = 129_264;

/// Vision grid parameters matching `python/sglang/srt/multimodal/deepseek_v41_image_processing.py`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionConfig {
    pub patch_size: u32,
    pub downsample_ratio: u32,
    pub max_n_token: u32,
    pub min_pixels: u64,
    pub max_wh_ratio: Option<u32>,
    pub image_token_id: Option<u32>,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            patch_size: DEFAULT_VISION_PATCH_SIZE,
            downsample_ratio: DEFAULT_VISION_DOWNSAMPLE_RATIO,
            max_n_token: DEFAULT_VISION_MAX_N_TOKEN,
            min_pixels: DEFAULT_VISION_MIN_PIXELS,
            max_wh_ratio: None,
            image_token_id: None,
        }
    }
}

impl VisionConfig {
    /// Load vision parameters from `config.json` and `preprocessor_config.json`,
    /// following `normalize_deepseek_v41_config` precedence.
    pub fn from_model_files(
        config_json: Option<&Value>,
        preprocessor_json: Option<&Value>,
    ) -> Result<Self, RenderError> {
        let vision_cfg = config_json.and_then(|c| c.get("vision_config"));
        let text_cfg = config_json.and_then(|c| c.get("text_config"));

        let patch_size = first_some([
            lookup_u32(config_json, "vision_patch_size"),
            lookup_u32(vision_cfg, "patch_size"),
            lookup_u32(preprocessor_json, "vision_patch_size"),
            lookup_u32(preprocessor_json, "patch_size"),
        ])
        .unwrap_or(DEFAULT_VISION_PATCH_SIZE);

        let downsample_ratio = first_some([
            lookup_u32(config_json, "vision_downsample_ratio"),
            lookup_u32(vision_cfg, "downsample_ratio"),
            lookup_u32(preprocessor_json, "vision_downsample_ratio"),
            lookup_u32(preprocessor_json, "downsample_ratio"),
            lookup_u32(preprocessor_json, "merge_size"),
        ])
        .unwrap_or(DEFAULT_VISION_DOWNSAMPLE_RATIO);

        let max_n_token = first_some([
            lookup_u32(config_json, "vision_max_n_token"),
            lookup_u32(vision_cfg, "max_image_tokens"),
            lookup_u32(preprocessor_json, "vision_max_n_token"),
            lookup_u32(preprocessor_json, "max_image_tokens"),
            lookup_u32(preprocessor_json, "max_n_token"),
        ])
        .unwrap_or(DEFAULT_VISION_MAX_N_TOKEN);

        let min_pixels = first_some([
            lookup_u64(config_json, "vision_min_pixels"),
            lookup_u64(vision_cfg, "min_pixels"),
            lookup_u64(preprocessor_json, "vision_min_pixels"),
            lookup_u64(preprocessor_json, "min_pixels"),
        ])
        .unwrap_or(DEFAULT_VISION_MIN_PIXELS);

        let max_wh_ratio = first_some([
            lookup_u32(config_json, "vision_max_wh_ratio"),
            lookup_u32(vision_cfg, "max_wh_ratio"),
            lookup_u32(preprocessor_json, "vision_max_wh_ratio"),
            lookup_u32(preprocessor_json, "max_wh_ratio"),
        ]);

        let image_token_id = first_some([
            lookup_u32(config_json, "image_token_id"),
            lookup_u32(text_cfg, "image_token_id"),
        ]);

        let cfg = Self {
            patch_size,
            downsample_ratio,
            max_n_token,
            min_pixels,
            max_wh_ratio,
            image_token_id,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), RenderError> {
        if self.patch_size == 0 {
            return Err(RenderError::Config("vision patch_size must be > 0".into()));
        }
        if self.downsample_ratio == 0 {
            return Err(RenderError::Config(
                "vision downsample_ratio must be > 0".into(),
            ));
        }
        if self.max_n_token < 4 {
            return Err(RenderError::Config(
                "vision max_n_token must be >= 4".into(),
            ));
        }
        if self.max_wh_ratio == Some(0) {
            return Err(RenderError::Config(
                "vision max_wh_ratio must be > 0 when set".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageGrid {
    pub vit_h: u32,
    pub vit_w: u32,
    pub grid_h: u32,
    pub grid_w: u32,
    pub num_tokens: usize,
}

/// Token count for `[IMAGE_START] + ([IMAGE] * grid_w + [IMAGE_NEW_LINE]) * grid_h + [IMAGE_END]`.
pub fn num_image_tokens(grid_h: u32, grid_w: u32) -> usize {
    (grid_h as usize) * (grid_w as usize + 1) + 2
}

/// Exact port of `deepseek_v41_image_processing.py::plan_image_grid`.
pub fn plan_deepseek_v41_grid(
    width: u32,
    height: u32,
    cfg: &VisionConfig,
) -> Result<ImageGrid, RenderError> {
    if width == 0 || height == 0 {
        return Err(RenderError::BadRequest(
            "image_metadata width and height must be positive".into(),
        ));
    }
    cfg.validate()?;

    let p = u64::from(cfg.patch_size);
    let d = u64::from(cfg.downsample_ratio);
    let max_n_token = u64::from(cfg.max_n_token);

    let mut w = u64::from(width);
    let mut h = u64::from(height);
    if let Some(max_wh_ratio) = cfg.max_wh_ratio {
        let limit = h.saturating_mul(u64::from(max_wh_ratio));
        if w > limit {
            w = limit;
        }
    }
    let area = w.saturating_mul(h);
    if area > 0 && area < cfg.min_pixels {
        let ratio = (cfg.min_pixels as f64 / area as f64).sqrt();
        w = ((w as f64) * ratio) as u64;
        h = ((h as f64) * ratio) as u64;
    }

    let best_w = w.div_ceil(p) * p;
    let best_h = h.div_ceil(p) * p;
    let (grid_h, grid_w, final_h, final_w) = safe_resize(h, w, best_h, best_w, p, d, max_n_token);

    let vit_h = u32::try_from(final_h / p)
        .map_err(|_| RenderError::BadRequest("image vit_h overflow".into()))?;
    let vit_w = u32::try_from(final_w / p)
        .map_err(|_| RenderError::BadRequest("image vit_w overflow".into()))?;
    let grid_h = u32::try_from(grid_h)
        .map_err(|_| RenderError::BadRequest("image grid_h overflow".into()))?;
    let grid_w = u32::try_from(grid_w)
        .map_err(|_| RenderError::BadRequest("image grid_w overflow".into()))?;
    let num_tokens = num_image_tokens(grid_h, grid_w);
    debug_assert!(num_tokens <= cfg.max_n_token as usize);

    Ok(ImageGrid {
        vit_h,
        vit_w,
        grid_h,
        grid_w,
        num_tokens,
    })
}

/// Resolve an `image_metadata` entry into its final ViT/LLM grid and token count.
pub fn resolve_image_grid(
    meta: &ImageMetadataInput,
    cfg: &VisionConfig,
) -> Result<ImageGrid, RenderError> {
    if meta.content_hash.trim().is_empty() {
        return Err(RenderError::BadRequest(
            "image_metadata.content_hash must be non-empty".into(),
        ));
    }
    match (meta.grid_h, meta.grid_w) {
        (None, None) => plan_deepseek_v41_grid(meta.width, meta.height, cfg),
        (Some(grid_h), Some(grid_w)) => {
            if grid_h == 0 || grid_w == 0 {
                return Err(RenderError::BadRequest(
                    "image_metadata grid_h and grid_w must be positive".into(),
                ));
            }
            if meta.vit_h == Some(0) || meta.vit_w == Some(0) {
                return Err(RenderError::BadRequest(
                    "image_metadata vit_h and vit_w must be positive when set".into(),
                ));
            }
            if meta.width > 0 && meta.height > 0 {
                let planned = plan_deepseek_v41_grid(meta.width, meta.height, cfg)?;
                if planned.grid_h == grid_h
                    && planned.grid_w == grid_w
                    && meta.vit_h.is_none()
                    && meta.vit_w.is_none()
                {
                    return Ok(planned);
                }
            }
            let vit_h = meta
                .vit_h
                .unwrap_or_else(|| grid_h.saturating_mul(cfg.downsample_ratio));
            let vit_w = meta
                .vit_w
                .unwrap_or_else(|| grid_w.saturating_mul(cfg.downsample_ratio));
            Ok(ImageGrid {
                vit_h,
                vit_w,
                grid_h,
                grid_w,
                num_tokens: num_image_tokens(grid_h, grid_w),
            })
        }
        _ => Err(RenderError::BadRequest(
            "image_metadata grid_h and grid_w must both be set or both omitted".into(),
        )),
    }
}

fn llm_grid(best_h: u64, best_w: u64, patch_size: u64, downsample_ratio: u64) -> (u64, u64) {
    let vit_h = best_h / patch_size;
    let vit_w = best_w / patch_size;
    (
        vit_h.div_ceil(downsample_ratio),
        vit_w.div_ceil(downsample_ratio),
    )
}

fn solve_resize_ratio(
    height: u64,
    width: u64,
    patch_size: u64,
    downsample_ratio: u64,
    max_n_token: u64,
) -> (u64, u64) {
    let r = (height as f64) / (width as f64);
    let max_w_float = (((max_n_token - 2) as f64) / r + 0.25).sqrt() - 0.5;
    let max_h_float = max_w_float * r;
    let cell = patch_size * downsample_ratio;
    if max_w_float < 1.0 {
        return (((max_n_token - 2) / 2) * cell, cell);
    }
    if max_h_float < 1.0 {
        return (cell, (max_n_token - 3) * cell);
    }
    let beta = (max_w_float.floor() * (cell as f64) / (width as f64))
        .min(max_h_float.floor() * (cell as f64) / (height as f64));
    let best_h = (((height as f64) * beta / (patch_size as f64)).floor() as u64) * patch_size;
    let best_w = (((width as f64) * beta / (patch_size as f64)).floor() as u64) * patch_size;
    (best_h, best_w)
}

fn safe_resize(
    height: u64,
    width: u64,
    mut best_h: u64,
    mut best_w: u64,
    patch_size: u64,
    downsample_ratio: u64,
    max_n_token: u64,
) -> (u64, u64, u64, u64) {
    let (mut n_llm_h, mut n_llm_w) = llm_grid(best_h, best_w, patch_size, downsample_ratio);
    if n_llm_h * (n_llm_w + 1) + 2 > max_n_token {
        (best_h, best_w) =
            solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token);
        (n_llm_h, n_llm_w) = llm_grid(best_h, best_w, patch_size, downsample_ratio);
    }
    (n_llm_h, n_llm_w, best_h, best_w)
}

fn lookup_u32(value: Option<&Value>, key: &str) -> Option<u32> {
    value?
        .get(key)?
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())
}

fn lookup_u64(value: Option<&Value>, key: &str) -> Option<u64> {
    value?.get(key)?.as_u64()
}

fn first_some<T, const N: usize>(candidates: [Option<T>; N]) -> Option<T> {
    candidates.into_iter().flatten().next()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn config_precedence_matches_normalize_deepseek_v41_config() {
        let config = json!({
            "vision_patch_size": 16,
            "vision_config": {
                "patch_size": 14,
                "downsample_ratio": 2,
                "max_image_tokens": 512,
                "min_pixels": 10000,
                "max_wh_ratio": 12
            },
            "text_config": {
                "image_token_id": 99999
            }
        });
        let preprocessor = json!({
            "patch_size": 32,
            "downsample_ratio": 4,
            "max_image_tokens": 256,
            "min_pixels": 4096
        });
        let loaded = VisionConfig::from_model_files(Some(&config), Some(&preprocessor)).unwrap();
        assert_eq!(loaded.patch_size, 16);
        assert_eq!(loaded.downsample_ratio, 2);
        assert_eq!(loaded.max_n_token, 512);
        assert_eq!(loaded.min_pixels, 10_000);
        assert_eq!(loaded.max_wh_ratio, Some(12));
        assert_eq!(loaded.image_token_id, Some(99_999));
    }

    #[test]
    fn explicit_grid_override_preserves_planned_vit_when_matching() {
        let cfg = VisionConfig::default();
        let planned = plan_deepseek_v41_grid(1000, 700, &cfg).unwrap();
        let meta = ImageMetadataInput {
            width: 1000,
            height: 700,
            content_hash: "deadbeef".into(),
            grid_h: Some(planned.grid_h),
            grid_w: Some(planned.grid_w),
            vit_h: None,
            vit_w: None,
        };
        assert_eq!(resolve_image_grid(&meta, &cfg).unwrap(), planned);

        let override_meta = ImageMetadataInput {
            width: 1000,
            height: 700,
            content_hash: "deadbeef".into(),
            grid_h: Some(8),
            grid_w: Some(10),
            vit_h: None,
            vit_w: None,
        };
        let resolved = resolve_image_grid(&override_meta, &cfg).unwrap();
        assert_eq!(resolved.grid_h, 8);
        assert_eq!(resolved.grid_w, 10);
        assert_eq!(resolved.vit_h, 24);
        assert_eq!(resolved.vit_w, 30);
        assert_eq!(resolved.num_tokens, 8 * 11 + 2);
    }

    #[test]
    fn rejects_invalid_dimensions_and_partial_grid_override() {
        let cfg = VisionConfig::default();
        for bad in [
            ImageMetadataInput {
                width: 0,
                height: 512,
                content_hash: "abc".into(),
                grid_h: None,
                grid_w: None,
                vit_h: None,
                vit_w: None,
            },
            ImageMetadataInput {
                width: 512,
                height: 512,
                content_hash: "  ".into(),
                grid_h: None,
                grid_w: None,
                vit_h: None,
                vit_w: None,
            },
            ImageMetadataInput {
                width: 512,
                height: 512,
                content_hash: "abc".into(),
                grid_h: Some(4),
                grid_w: None,
                vit_h: None,
                vit_w: None,
            },
            ImageMetadataInput {
                width: 512,
                height: 512,
                content_hash: "abc".into(),
                grid_h: Some(0),
                grid_w: Some(4),
                vit_h: None,
                vit_w: None,
            },
        ] {
            assert!(resolve_image_grid(&bad, &cfg).is_err(), "{bad:?}");
        }
    }
}
