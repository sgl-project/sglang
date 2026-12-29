//! GLM-5-Next (`Glm5NextForConditionalGeneration`) vision preprocessing.
//!
//! Bit-exact Rust/Rayon equivalent of HuggingFace's `Glm5NextVideoProcessor` and
//! `Glm5NextImageProcessor` CPU post-processing:
//!   `smart_resize` -> `AtenU8` antialias bicubic resize -> zero-pad (fused) ->
//!   fused `rescale_and_normalize` LUT (`f32` or direct `bf16` u16 bits) ->
//!   `(grid_t, grid_h/m, grid_w/m, m, m, C, tps, ps, ps)` patchify.
//!
//! All parallelism flows through [`crate::common::par`], preserving the
//! single-threaded `rlib` invariant under `--no-default-features`.
//!
//! Memory safety: PyO3 bindings never read Python-owned buffers across
//! `py.detach`; video frames and multi-image batches are copied in `<= 16 MiB`
//! GIL-bounded slices (yielding the GIL between slices) into exclusively owned
//! Rust buffers before releasing the GIL to Rayon, and all large allocations
//! use fallible `Vec::try_reserve_exact` with explicit byte caps.

use half::bf16;

use crate::common::par;
use crate::common::resize::{PreparedRgbResize, Resample};

pub const DEFAULT_PATCH_SIZE: usize = 14;
pub const DEFAULT_MERGE_SIZE: usize = 2;
pub const DEFAULT_TEMPORAL_PATCH_SIZE: usize = 2;
pub const DEFAULT_PATCH_EXPAND_FACTOR: usize = 1;
pub const DEFAULT_MIN_IMAGE_TOKENS: usize = 16;
pub const DEFAULT_MAX_VIDEO_TOKENS: usize = 240_000;
pub const DEFAULT_MAX_IMAGE_TOKENS: usize = 8_000;
pub const DEFAULT_RESCALE_FACTOR: f64 = 1.0 / 255.0;
pub const DEFAULT_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];
pub const DEFAULT_STD: [f64; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Upper bound on any single image/canvas spatial dimension so resize kernel
/// coordinate arithmetic (`i32`/`i64`) and `f64` scaling remain exact.
pub const MAX_RESIZE_DIM: usize = (i32::MAX / 2) as usize;

/// Upper bound on any single allocated output or batch buffer (4 GiB on 64-bit
/// targets: covers 60s 1080p f32 ~2.83 GiB and >160s 1080p bf16 while blocking
/// DoS allocations).
#[cfg(target_pointer_width = "64")]
pub const MAX_OUTPUT_BYTES: usize = 4 * 1024 * 1024 * 1024;
#[cfg(not(target_pointer_width = "64"))]
pub const MAX_OUTPUT_BYTES: usize = 1024 * 1024 * 1024;

/// Upper bound on any single resize filter-coefficient table or per-frame
/// intermediate resize scratch buffer (256 MiB: ~2.7x an 8K RGB frame while
/// blocking multi-GiB extreme-aspect DoS allocations).
pub const MAX_RESIZE_PLAN_BYTES: usize = 256 * 1024 * 1024;

/// Target input-copy batch size for GIL-bounded chunked PyO3 video copies
/// (400 MiB target -> 33 temporal groups = 66 1080p frames = 391.55 MiB,
/// fitting a 15s clip in 1 batch and a 60s 120-frame clip (711.91 MiB raw)
/// in 2 reused batches while saturating up to 33 Rayon threads per batch).
#[cfg(feature = "python")]
const VIDEO_COPY_BATCH_BYTES: usize = 400 * 1024 * 1024;

/// Maximum contiguous bytes copied while holding the Python GIL before
/// releasing the GIL so the asyncio event loop and other Python threads make
/// progress (16 MiB ~ 2.6 frames of 1080p RGB).
#[cfg(any(feature = "python", test))]
const MAX_GIL_COPY_BYTES: usize = 16 * 1024 * 1024;

/// Tracks bytes copied since the last GIL yield so neither a single large
/// video/image buffer nor a multi-image batch can exceed `MAX_GIL_COPY_BYTES`
/// of continuous GIL-held copying.
#[cfg(any(feature = "python", test))]
struct GilCopyBudget {
    max_bytes: usize,
    used: usize,
}

#[cfg(any(feature = "python", test))]
impl GilCopyBudget {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes: max_bytes.max(1),
            used: 0,
        }
    }

    fn copy_into<E>(
        &mut self,
        dst: &mut [u8],
        has_more_after: bool,
        mut copy_chunk: impl FnMut(usize, &mut [u8]) -> Result<(), E>,
        mut yield_fn: impl FnMut(),
    ) -> Result<(), E> {
        let total = dst.len();
        let mut offset = 0usize;
        while offset < total {
            let room = self.max_bytes.saturating_sub(self.used).max(1);
            let len = (total - offset).min(room);
            copy_chunk(offset, &mut dst[offset..offset + len])?;
            offset += len;
            self.used += len;
            if self.used >= self.max_bytes && (offset < total || has_more_after) {
                yield_fn();
                self.used = 0;
            }
        }
        Ok(())
    }
}

/// How content is mapped onto the aligned `(canvas_h, canvas_w)` grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResizeMode {
    /// Aspect-preserving resize to `(content_h, content_w)` + bottom/right zero-padding
    /// (matches HF `Glm5NextVideoProcessor` / `Glm5NextImageProcessor`).
    #[default]
    Pad,
    /// Stretch directly to `(canvas_h, canvas_w)` without zero-padding
    /// (Rust extension mode beyond HF `Glm5Next*`'s default padding behavior).
    Resize,
}

impl ResizeMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "pad" => Ok(Self::Pad),
            "resize" => Ok(Self::Resize),
            other => Err(format!(
                "glm5_next: unsupported resize_mode {other:?} (expected \"pad\" or \"resize\")"
            )),
        }
    }
}

/// Parameters controlling GLM-5-Next vision preprocessing.
#[derive(Clone, Debug)]
pub struct Glm5NextParams {
    pub patch_size: usize,
    pub merge_size: usize,
    pub temporal_patch_size: usize,
    pub patch_expand_factor: usize,
    pub min_image_tokens: usize,
    pub max_image_tokens: usize,
    pub resize_mode: ResizeMode,
    pub do_resize: bool,
    pub do_rescale: bool,
    pub rescale_factor: f64,
    pub do_normalize: bool,
    pub image_mean: [f64; 3],
    pub image_std: [f64; 3],
}

impl Glm5NextParams {
    pub fn validate(&self) -> Result<(), String> {
        if self.patch_size == 0
            || self.merge_size == 0
            || self.temporal_patch_size == 0
            || self.patch_expand_factor == 0
        {
            return Err(
                "glm5_next: patch_size, merge_size, temporal_patch_size, and patch_expand_factor must be positive".into(),
            );
        }
        let factor = self.checked_factor()?;
        if factor > MAX_RESIZE_DIM {
            return Err(format!(
                "glm5_next: spatial factor {factor} exceeds maximum supported dimension {MAX_RESIZE_DIM}"
            ));
        }
        self.checked_patch_dim()?;
        if self.do_rescale && (!self.rescale_factor.is_finite() || self.rescale_factor <= 0.0) {
            return Err(format!(
                "glm5_next: rescale_factor must be positive and finite, got {}",
                self.rescale_factor
            ));
        }
        if self.do_normalize {
            for c in 0..3 {
                if !self.image_mean[c].is_finite()
                    || !self.image_std[c].is_finite()
                    || self.image_std[c] == 0.0
                {
                    return Err(format!(
                        "glm5_next: invalid image_mean/image_std at channel {c}: ({}, {})",
                        self.image_mean[c], self.image_std[c]
                    ));
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub fn checked_factor(&self) -> Result<usize, String> {
        self.patch_size
            .checked_mul(self.merge_size)
            .and_then(|v| v.checked_mul(self.patch_expand_factor))
            .ok_or_else(|| "glm5_next: spatial factor overflow".to_string())
    }

    #[inline]
    pub fn checked_patch_dim(&self) -> Result<usize, String> {
        3usize
            .checked_mul(self.temporal_patch_size)
            .and_then(|v| v.checked_mul(self.patch_size))
            .and_then(|v| v.checked_mul(self.patch_size))
            .ok_or_else(|| "glm5_next: patch_dim overflow".to_string())
    }

    #[inline]
    pub fn factor(&self) -> usize {
        self.patch_size
            .saturating_mul(self.merge_size)
            .saturating_mul(self.patch_expand_factor)
    }
}

/// Resolved target canvas and resized content dimensions for one video or image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Glm5NextGeometry {
    pub canvas_h: usize,
    pub canvas_w: usize,
    pub content_h: usize,
    pub content_w: usize,
    pub grid_t: usize,
    pub grid_h: usize,
    pub grid_w: usize,
}

fn try_vec_with_cap<T>(cap: usize, label: &str) -> Result<Vec<T>, String> {
    let bytes = cap
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| format!("glm5_next: {label} metadata byte size overflow ({cap} items)"))?;
    if bytes > MAX_OUTPUT_BYTES {
        return Err(format!(
            "glm5_next: {label} metadata size {bytes} bytes exceeds maximum allowed {MAX_OUTPUT_BYTES} bytes"
        ));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(cap)
        .map_err(|e| format!("glm5_next: failed to reserve {label} ({bytes} bytes): {e}"))?;
    Ok(out)
}

/// Fallible bounded zeroed allocation that retains its fallibly reserved
/// buffer and returns `Err` instead of triggering `handle_alloc_error`
/// (`SIGABRT`) on excessive or unavailable sizes.
fn try_alloc_zeroed<T: Copy + Default>(len: usize, label: &str) -> Result<Vec<T>, String> {
    let mut out = try_vec_with_cap::<T>(len, label)?;
    out.resize(len, T::default());
    Ok(out)
}

/// Python-`round()` (round-half-to-even), matching `round(num_frames / temporal_factor)`.
#[inline]
fn round_half_even(x: f64) -> f64 {
    if (x - x.trunc()).abs() == 0.5 {
        (x / 2.0).round() * 2.0
    } else {
        x.round()
    }
}

#[inline]
fn align_ceil_u128(value: u128, factor: u128) -> Result<u128, String> {
    if factor == 0 {
        return Err("glm5_next: factor must be positive".into());
    }
    value.div_ceil(factor).checked_mul(factor).ok_or_else(|| {
        format!("glm5_next: align_ceil overflow for value={value}, factor={factor}")
    })
}

#[inline]
fn mul_u128_3(a: u128, b: u128, c: u128) -> Option<u128> {
    a.checked_mul(b).and_then(|v| v.checked_mul(c))
}

/// Exact replica of Python IEEE-754 binary64 true division `a / b` on exact
/// `u128` integers (`b > 0`). Since `a, b < 2^128`, the unbiased exponent lies
/// in `[-128, 127]`, strictly inside binary64's normal range `[-1022, 1023]`.
#[inline]
fn py_truediv_u128(a: u128, b: u128) -> f64 {
    debug_assert!(b > 0);
    if a == 0 {
        return 0.0;
    }
    let ea = 127 - a.leading_zeros();
    let eb = 127 - b.leading_zeros();
    let a_norm = a << (127 - ea);
    let b_norm = b << (127 - eb);

    let (mut exp, mut rem) = if a_norm >= b_norm {
        ((ea as i32) - (eb as i32), a_norm - b_norm)
    } else {
        // 2 * a_norm - b_norm without 129-bit overflow (a_norm >= 2^127 > b_norm - a_norm)
        ((ea as i32) - (eb as i32) - 1, a_norm - (b_norm - a_norm))
    };

    let mut sig: u64 = 1;
    for _ in 0..52 {
        let carry = (rem >> 127) != 0;
        let rem2 = rem << 1;
        if carry || rem2 >= b_norm {
            rem = rem2.wrapping_sub(b_norm);
            sig = (sig << 1) | 1;
        } else {
            rem = rem2;
            sig <<= 1;
        }
    }

    // IEEE-754 round-to-nearest-even from the exact remainder `rem / b_norm`.
    let carry = (rem >> 127) != 0;
    let rem2 = rem << 1;
    let round_up = carry || rem2 > b_norm || (rem2 == b_norm && (sig & 1) == 1);
    if round_up {
        sig += 1;
        if sig == (1u64 << 53) {
            sig >>= 1;
            exp += 1;
        }
    }

    let exp_bits = ((exp + 1023) as u64) << 52;
    let frac_bits = sig & ((1u64 << 52) - 1);
    f64::from_bits(exp_bits | frac_bits)
}

/// Exact replica of Python `math.floor(a / b)` where `a / b` uses IEEE-754
/// binary64 true division of exact integers (`q = a / b <= MAX_RESIZE_DIM < 2^30`).
#[inline]
fn floor_py_truediv_u128(a: u128, b: u128) -> u128 {
    let q = a / b;
    let r = a % b;
    if r == 0 {
        return q;
    }
    let next = q + 1;
    let e = 127 - next.leading_zeros();
    if e >= 53 {
        return q;
    }
    let k = 53 - e + u32::from(next.is_power_of_two());
    let lhs = (b - r) << k;
    if lhs < b || (lhs == b && ((next as f64).to_bits() & 1) == 0) {
        next
    } else {
        q
    }
}

/// Exact replica of HF `transformers.models.glm5_next.video_processing_glm5_next.smart_resize`.
pub fn smart_resize(
    num_frames: usize,
    height: usize,
    width: usize,
    temporal_factor: usize,
    factor: usize,
    min_image_tokens: usize,
    max_image_tokens: usize,
) -> Result<(usize, usize), String> {
    if num_frames == 0 || height == 0 || width == 0 {
        return Err(format!(
            "glm5_next smart_resize: invalid dimensions ({num_frames}, {height}, {width})"
        ));
    }
    if temporal_factor == 0 || factor == 0 {
        return Err("glm5_next smart_resize: temporal_factor and factor must be positive".into());
    }
    if height > MAX_RESIZE_DIM || width > MAX_RESIZE_DIM || factor > MAX_RESIZE_DIM {
        return Err(format!(
            "glm5_next smart_resize: dimensions ({height}, {width}) or factor ({factor}) exceed maximum {MAX_RESIZE_DIM}"
        ));
    }

    let pixels_per_token: u128 = mul_u128_3(temporal_factor as u128, factor as u128, factor as u128)
        .ok_or_else(|| "glm5_next smart_resize: pixels_per_token overflow".to_string())?;
    let min_pixels: u128 = (min_image_tokens as u128)
        .checked_mul(pixels_per_token)
        .ok_or_else(|| "glm5_next smart_resize: min_pixels overflow".to_string())?;
    let max_pixels: u128 = (max_image_tokens as u128)
        .checked_mul(pixels_per_token)
        .ok_or_else(|| "glm5_next smart_resize: max_pixels overflow".to_string())?;

    let rounded_groups = round_half_even(py_truediv_u128(
        num_frames as u128,
        temporal_factor as u128,
    ));
    if !rounded_groups.is_finite() || rounded_groups > (usize::MAX as f64) {
        return Err("glm5_next smart_resize: aligned_frames overflow".into());
    }
    let aligned_frames: u128 = (rounded_groups.max(1.0) as u128)
        .checked_mul(temporal_factor as u128)
        .ok_or_else(|| "glm5_next smart_resize: aligned_frames overflow".to_string())?;

    let fit_within_budget = || -> Result<(u128, u128), String> {
        let minimum_pixels = mul_u128_3(aligned_frames, factor as u128, factor as u128)
            .ok_or_else(|| "glm5_next smart_resize: minimum_pixels overflow".to_string())?;
        if max_pixels < minimum_pixels {
            return Err(format!(
                "max_pixels={max_pixels} is too small. At least {minimum_pixels} pixels are required for one aligned patch."
            ));
        }

        let mut low: usize = 1;
        let mut high: usize = height;
        let mut best_height: u128 = factor as u128;
        let mut best_width: u128 = factor as u128;

        while low <= high {
            let content_height = low + (high - low) / 2;
            // Match Python `max(1, math.floor(width * content_height / height))`
            // using exact binary64 true-division rounding on `u128` integers.
            let content_width =
                floor_py_truediv_u128(width as u128 * content_height as u128, height as u128)
                    .max(1);
            // Optimize purely by HF's pixel-budget predicate (`<= max_pixels`)
            // without discarding `> MAX_RESIZE_DIM` candidates inside the search;
            // the final dimension bound check below rejects oversized results cleanly.
            let candidate_opt = align_ceil_u128(content_height as u128, factor as u128)
                .ok()
                .zip(align_ceil_u128(content_width, factor as u128).ok())
                .and_then(|(ch, cw)| {
                    let budget = mul_u128_3(aligned_frames, ch, cw)?;
                    Some((ch, cw, budget))
                });
            match candidate_opt {
                Some((ch, cw, pixel_budget)) if pixel_budget <= max_pixels => {
                    best_height = ch;
                    best_width = cw;
                    low = match content_height.checked_add(1) {
                        Some(next) => next,
                        None => break,
                    };
                }
                _ => {
                    if content_height == 0 {
                        break;
                    }
                    high = content_height - 1;
                }
            }
        }
        Ok((best_height, best_width))
    };

    let mut aligned_height = align_ceil_u128(height as u128, factor as u128)?;
    let mut aligned_width = align_ceil_u128(width as u128, factor as u128)?;
    let mut aligned_pixel_budget = mul_u128_3(aligned_frames, aligned_height, aligned_width);

    if matches!(aligned_pixel_budget, Some(b) if b < min_pixels) {
        let raw_pixels = mul_u128_3(num_frames as u128, height as u128, width as u128)
            .ok_or_else(|| "glm5_next smart_resize: raw_pixels overflow".to_string())?;
        let scale = py_truediv_u128(min_pixels, raw_pixels).sqrt();
        if !scale.is_finite() {
            return Err("glm5_next smart_resize: non-finite upscale factor".into());
        }
        let scaled_h_f = (height as f64 * scale).ceil();
        let scaled_w_f = (width as f64 * scale).ceil();
        if !scaled_h_f.is_finite()
            || !scaled_w_f.is_finite()
            || scaled_h_f > (MAX_RESIZE_DIM as f64)
            || scaled_w_f > (MAX_RESIZE_DIM as f64)
        {
            return Err(format!(
                "glm5_next smart_resize: upscaled target ({scaled_h_f}, {scaled_w_f}) exceeds maximum {MAX_RESIZE_DIM}"
            ));
        }
        let up_h = align_ceil_u128((scaled_h_f as u128).max(1), factor as u128)?;
        let up_w = align_ceil_u128((scaled_w_f as u128).max(1), factor as u128)?;
        if up_h > MAX_RESIZE_DIM as u128 || up_w > MAX_RESIZE_DIM as u128 {
            return Err(format!(
                "glm5_next smart_resize: upscaled canvas ({up_h}, {up_w}) exceeds maximum {MAX_RESIZE_DIM}"
            ));
        }
        aligned_height = up_h;
        aligned_width = up_w;
        aligned_pixel_budget = mul_u128_3(aligned_frames, aligned_height, aligned_width);
    }

    if aligned_pixel_budget.is_some_and(|b| b <= max_pixels)
        && (aligned_height > MAX_RESIZE_DIM as u128 || aligned_width > MAX_RESIZE_DIM as u128)
    {
        return Err(format!(
            "glm5_next smart_resize: aligned canvas ({aligned_height}, {aligned_width}) exceeds maximum {MAX_RESIZE_DIM}"
        ));
    }

    if aligned_pixel_budget.is_none_or(|b| b > max_pixels) {
        (aligned_height, aligned_width) = fit_within_budget()?;
    }

    if aligned_height > MAX_RESIZE_DIM as u128 || aligned_width > MAX_RESIZE_DIM as u128 {
        return Err(format!(
            "glm5_next smart_resize: resulting canvas ({aligned_height}, {aligned_width}) exceeds maximum {MAX_RESIZE_DIM}"
        ));
    }

    Ok((aligned_height as usize, aligned_width as usize))
}

/// Compute `(content_h, content_w)` inside `(canvas_h, canvas_w)` matching HF
/// `Glm5NextVideoProcessor.resize` and `Glm5NextImageProcessor.resize`.
#[allow(clippy::too_many_arguments)]
pub fn compute_content_dims(
    num_frames: usize,
    height: usize,
    width: usize,
    canvas_h: usize,
    canvas_w: usize,
    temporal_factor: usize,
    factor: usize,
    min_image_tokens: usize,
    resize_mode: ResizeMode,
) -> (usize, usize) {
    if resize_mode == ResizeMode::Resize {
        return (canvas_h, canvas_w);
    }
    let pixels_per_token: u128 = (temporal_factor as u128)
        .saturating_mul(factor as u128)
        .saturating_mul(factor as u128);
    let mut scale = (canvas_h as f64 / height as f64).min(canvas_w as f64 / width as f64);
    let raw_pixels = (num_frames as u128)
        .saturating_mul(height as u128)
        .saturating_mul(width as u128);
    if raw_pixels >= pixels_per_token.saturating_mul(min_image_tokens as u128) {
        scale = scale.min(1.0);
    }
    let content_h = ((height as f64 * scale).floor() as usize)
        .min(canvas_h)
        .max(1);
    let content_w = ((width as f64 * scale).floor() as usize)
        .min(canvas_w)
        .max(1);
    (content_h, content_w)
}

/// Resolve full geometry (canvas, content, and `(grid_t, grid_h, grid_w)`) for
/// either a video (`is_still == false`, `num_frames = N`) or a single image
/// (`is_still == true`, `num_frames = temporal_patch_size`).
pub fn resolve_geometry(
    num_frames: usize,
    height: usize,
    width: usize,
    params: &Glm5NextParams,
    is_still: bool,
) -> Result<Glm5NextGeometry, String> {
    params.validate()?;
    if num_frames == 0 || height == 0 || width == 0 {
        return Err(format!(
            "glm5_next: empty input shape ({num_frames}, {height}, {width})"
        ));
    }
    if height > MAX_RESIZE_DIM || width > MAX_RESIZE_DIM {
        return Err(format!(
            "glm5_next: input dimensions ({height}, {width}) exceed maximum {MAX_RESIZE_DIM}"
        ));
    }

    let tps = params.temporal_patch_size;
    let ps = params.patch_size;
    let m = params.merge_size;
    let factor = params.checked_factor()?;
    let budget_frames = if is_still { tps } else { num_frames };

    let (canvas_h, canvas_w, content_h, content_w) = if params.do_resize {
        let (ch, cw) = smart_resize(
            budget_frames,
            height,
            width,
            tps,
            factor,
            params.min_image_tokens,
            params.max_image_tokens,
        )?;
        let (rh, rw) = compute_content_dims(
            budget_frames,
            height,
            width,
            ch,
            cw,
            tps,
            factor,
            params.min_image_tokens,
            params.resize_mode,
        );
        (ch, cw, rh, rw)
    } else {
        (height, width, height, width)
    };

    if canvas_h > MAX_RESIZE_DIM
        || canvas_w > MAX_RESIZE_DIM
        || content_h > MAX_RESIZE_DIM
        || content_w > MAX_RESIZE_DIM
    {
        return Err(format!(
            "glm5_next: resolved dimensions canvas=({canvas_h}, {canvas_w}) content=({content_h}, {content_w}) exceed maximum {MAX_RESIZE_DIM}"
        ));
    }

    let ps_m = ps
        .checked_mul(m)
        .ok_or_else(|| "glm5_next: patch_size * merge_size overflow".to_string())?;
    if !canvas_h.is_multiple_of(ps_m) || !canvas_w.is_multiple_of(ps_m) {
        return Err(format!(
            "glm5_next: canvas {canvas_h}x{canvas_w} is not divisible by patch_size*merge_size={ps_m}"
        ));
    }

    let grid_t = if is_still { 1 } else { num_frames.div_ceil(tps) };
    let grid_h = canvas_h / ps;
    let grid_w = canvas_w / ps;
    if grid_t == 0 || grid_h == 0 || grid_w == 0 {
        return Err(format!(
            "glm5_next: degenerate grid ({grid_t}, {grid_h}, {grid_w})"
        ));
    }

    Ok(Glm5NextGeometry {
        canvas_h,
        canvas_w,
        content_h,
        content_w,
        grid_t,
        grid_h,
        grid_w,
    })
}

/// Bit-exact fused `TorchvisionBackend.rescale_and_normalize` lookup table in `f32`.
///
/// Mirrors HF's `_fuse_mean_std_and_rescale_factor`:
/// `fused_mean = f32(mean) * f32(1.0 / rescale_factor)`,
/// `fused_std  = f32(std)  * f32(1.0 / rescale_factor)`,
/// `out = (f32(v) - fused_mean) / fused_std`.
/// Precompute 256-entry per-channel `f32` LUT matching HF fused rescale +
/// normalize (`torch.get_default_dtype() == torch.float32`).
pub fn build_lut_f32(params: &Glm5NextParams) -> [[f32; 256]; 3] {
    if params.do_rescale && params.do_normalize {
        let inv_rescale = (1.0f64 / params.rescale_factor) as f32;
        core::array::from_fn(|c| {
            let fm = (params.image_mean[c] as f32) * inv_rescale;
            let fs = (params.image_std[c] as f32) * inv_rescale;
            core::array::from_fn(|v| ((v as f32) - fm) / fs)
        })
    } else if params.do_normalize {
        core::array::from_fn(|c| {
            let m = params.image_mean[c] as f32;
            let s = params.image_std[c] as f32;
            core::array::from_fn(|v| ((v as f32) - m) / s)
        })
    } else if params.do_rescale {
        let rf = params.rescale_factor as f32;
        core::array::from_fn(|_| core::array::from_fn(|v| (v as f32) * rf))
    } else {
        core::array::from_fn(|_| core::array::from_fn(|v| v as f32))
    }
}

/// Bit-exact `bf16` (IEEE 754 round-to-nearest-even `u16` bits) lookup table.
pub fn build_lut_bf16(lut_f32: &[[f32; 256]; 3]) -> [[u16; 256]; 3] {
    core::array::from_fn(|c| core::array::from_fn(|v| bf16::from_f32(lut_f32[c][v]).to_bits()))
}

/// Write one merged-block row (`bh`) for one temporal group (`frames_in_group`,
/// length `tps` or `1` when `is_still` duplicates the single frame across `tps`).
///
/// Output layout per merged-block row:
///   `(gw/m, m, m, C=3, tps, ps, ps)` flattened into `row_out`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn patchify_block_row<T: Copy>(
    frames_in_group: &[&[u8]],
    content_h: usize,
    content_w: usize,
    grid_w: usize,
    ps: usize,
    m: usize,
    tps: usize,
    bh: usize,
    is_still: bool,
    lut: &[[T; 256]; 3],
    row_out: &mut [T],
) {
    let [t0, t1, t2] = lut;
    let (pad0, pad1, pad2) = (t0[0], t1[0], t2[0]);
    let tp_stride = ps * ps;
    let ch_stride = tps * tp_stride;
    let patch_dim = 3 * ch_stride;
    let blocks_w = grid_w / m;

    let mut patch_idx = 0usize;
    for bw in 0..blocks_w {
        for mh in 0..m {
            let y0 = (bh * m + mh) * ps;
            let full_y = y0 + ps <= content_h;
            for mw in 0..m {
                let x0 = (bw * m + mw) * ps;
                let full_x = x0 + ps <= content_w;
                let patch = &mut row_out[patch_idx * patch_dim..(patch_idx + 1) * patch_dim];
                let (ch0, rest) = patch.split_at_mut(ch_stride);
                let (ch1, ch2) = rest.split_at_mut(ch_stride);

                let unique_tp = if is_still {
                    1
                } else {
                    frames_in_group.len().min(tps)
                };
                debug_assert!(unique_tp >= 1);
                for tp in 0..unique_tp {
                    let rgb = frames_in_group[tp];
                    let d0 = &mut ch0[tp * tp_stride..(tp + 1) * tp_stride];
                    let d1 = &mut ch1[tp * tp_stride..(tp + 1) * tp_stride];
                    let d2 = &mut ch2[tp * tp_stride..(tp + 1) * tp_stride];

                    if full_y && full_x {
                        if ps == 14 {
                            // Unrolled interior fast path for GLM-5-Next's 14x14 patches.
                            for py in 0..14 {
                                let src_base = ((y0 + py) * content_w + x0) * 3;
                                let src_px = &rgb[src_base..src_base + 14 * 3];
                                let dst_off = py * 14;
                                let o0 = &mut d0[dst_off..dst_off + 14];
                                let o1 = &mut d1[dst_off..dst_off + 14];
                                let o2 = &mut d2[dst_off..dst_off + 14];
                                for px in 0..14 {
                                    let s = px * 3;
                                    o0[px] = t0[usize::from(src_px[s])];
                                    o1[px] = t1[usize::from(src_px[s + 1])];
                                    o2[px] = t2[usize::from(src_px[s + 2])];
                                }
                            }
                        } else {
                            for py in 0..ps {
                                let src_base = ((y0 + py) * content_w + x0) * 3;
                                let src_px = &rgb[src_base..src_base + ps * 3];
                                let dst_off = py * ps;
                                let o0 = &mut d0[dst_off..dst_off + ps];
                                let o1 = &mut d1[dst_off..dst_off + ps];
                                let o2 = &mut d2[dst_off..dst_off + ps];
                                for px in 0..ps {
                                    let s = px * 3;
                                    o0[px] = t0[usize::from(src_px[s])];
                                    o1[px] = t1[usize::from(src_px[s + 1])];
                                    o2[px] = t2[usize::from(src_px[s + 2])];
                                }
                            }
                        }
                    } else {
                        let inside_x = content_w.saturating_sub(x0).min(ps);
                        for py in 0..ps {
                            let y = y0 + py;
                            let dst_off = py * ps;
                            let o0 = &mut d0[dst_off..dst_off + ps];
                            let o1 = &mut d1[dst_off..dst_off + ps];
                            let o2 = &mut d2[dst_off..dst_off + ps];
                            if y < content_h && inside_x > 0 {
                                let src_base = (y * content_w + x0) * 3;
                                let src_px = &rgb[src_base..src_base + inside_x * 3];
                                for px in 0..inside_x {
                                    let s = px * 3;
                                    o0[px] = t0[usize::from(src_px[s])];
                                    o1[px] = t1[usize::from(src_px[s + 1])];
                                    o2[px] = t2[usize::from(src_px[s + 2])];
                                }
                                if inside_x < ps {
                                    o0[inside_x..].fill(pad0);
                                    o1[inside_x..].fill(pad1);
                                    o2[inside_x..].fill(pad2);
                                }
                            } else {
                                o0.fill(pad0);
                                o1.fill(pad1);
                                o2.fill(pad2);
                            }
                        }
                    }
                }

                if unique_tp < tps {
                    let last_src_start = (unique_tp - 1) * tp_stride;
                    for ch in [ch0, ch1, ch2] {
                        let (head, tail) = ch.split_at_mut(unique_tp * tp_stride);
                        let last_src = &head[last_src_start..unique_tp * tp_stride];
                        for dst_slot in tail.chunks_exact_mut(tp_stride) {
                            dst_slot.copy_from_slice(last_src);
                        }
                    }
                }

                patch_idx += 1;
            }
        }
    }
}

/// Checked layout strides for a resolved `Glm5NextGeometry`.
struct VideoLayout {
    frame_bytes: usize,
    block_row_elems: usize,
    group_elems: usize,
    total_elems: usize,
}

fn compute_video_layout(
    num_frames: usize,
    height: usize,
    width: usize,
    geom: &Glm5NextGeometry,
    params: &Glm5NextParams,
) -> Result<VideoLayout, String> {
    let frame_bytes = height
        .checked_mul(width)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| "glm5_next: frame byte size overflow".to_string())?;
    let _expected_bytes = num_frames
        .checked_mul(frame_bytes)
        .ok_or_else(|| "glm5_next: video byte size overflow".to_string())?;
    let patch_dim = params.checked_patch_dim()?;
    let block_row_elems = geom
        .grid_w
        .checked_mul(params.merge_size)
        .and_then(|v| v.checked_mul(patch_dim))
        .ok_or_else(|| "glm5_next: block_row_elems overflow".to_string())?;
    let group_elems = geom
        .grid_h
        .checked_mul(geom.grid_w)
        .and_then(|v| v.checked_mul(patch_dim))
        .ok_or_else(|| "glm5_next: group_elems overflow".to_string())?;
    let total_elems = geom
        .grid_t
        .checked_mul(group_elems)
        .ok_or_else(|| "glm5_next: output element count overflow".to_string())?;
    if block_row_elems == 0 || group_elems == 0 || total_elems == 0 {
        return Err("glm5_next: degenerate zero-sized output layout".into());
    }
    Ok(VideoLayout {
        frame_bytes,
        block_row_elems,
        group_elems,
        total_elems,
    })
}

/// Process a contiguous chunk of `batch_frames` (covering `batch_groups = out.len() / group_elems`
/// temporal groups) from an exclusively owned `&[u8]` slice into `out`.
#[allow(clippy::too_many_arguments)]
fn preprocess_video_chunk_into<T: Copy + Default + Send + Sync>(
    frames: &[u8],
    batch_frames: usize,
    frame_bytes: usize,
    block_row_elems: usize,
    group_elems: usize,
    geom: &Glm5NextGeometry,
    plan: &PreparedRgbResize,
    params: &Glm5NextParams,
    lut: &[[T; 256]; 3],
    out: &mut [T],
) -> Result<(), String> {
    let expected_bytes = batch_frames
        .checked_mul(frame_bytes)
        .ok_or_else(|| "glm5_next: chunk byte size overflow".to_string())?;
    if frames.len() != expected_bytes {
        return Err(format!(
            "glm5_next: expected {expected_bytes} chunk bytes for {batch_frames} frames, got {}",
            frames.len()
        ));
    }
    if batch_frames == 0 || out.is_empty() || !out.len().is_multiple_of(group_elems) {
        return Err("glm5_next: invalid chunk output slice length".into());
    }
    let batch_groups = out.len() / group_elems;
    let ps = params.patch_size;
    let m = params.merge_size;
    let tps = params.temporal_patch_size;
    // Cap per-batch and per-group slice/resize metadata so huge `batch_frames`
    // or `temporal_patch_size` cannot allocate unbounded auxiliary vectors.
    let slice_meta_bytes = batch_frames
        .checked_mul(std::mem::size_of::<Vec<u8>>().max(std::mem::size_of::<&[u8]>()))
        .ok_or_else(|| "glm5_next: temporal metadata size overflow".to_string())?;
    if slice_meta_bytes > MAX_OUTPUT_BYTES {
        return Err(format!(
            "glm5_next: temporal metadata size {slice_meta_bytes} exceeds maximum allowed {MAX_OUTPUT_BYTES}"
        ));
    }

    if batch_groups >= 4 {
        // Outer Rayon parallelism over temporal groups with per-task reusable
        // scratch/frame buffers and fallible allocation propagation.
        par::try_for_chunks_mut_init(
            out,
            group_elems,
            || (Vec::<u8>::new(), Vec::<Vec<u8>>::new()),
            |(scratch, resized), gt, group_out| -> Result<(), String> {
                let base_frame = (gt * tps).min(batch_frames - 1);
                let unique_count = (batch_frames - base_frame).min(tps).max(1);
                if plan.is_noop() {
                    let mut group_slices = Vec::<&[u8]>::new();
                    group_slices.try_reserve_exact(unique_count).map_err(|e| {
                        format!("glm5_next: failed to reserve group slice metadata: {e}")
                    })?;
                    for tp in 0..unique_count {
                        let start = (base_frame + tp) * frame_bytes;
                        group_slices.push(&frames[start..start + frame_bytes]);
                    }
                    for (bh, row_out) in group_out.chunks_mut(block_row_elems).enumerate() {
                        patchify_block_row(
                            &group_slices,
                            geom.content_h,
                            geom.content_w,
                            geom.grid_w,
                            ps,
                            m,
                            tps,
                            bh,
                            false,
                            lut,
                            row_out,
                        );
                    }
                } else {
                    if resized.len() < unique_count {
                        let extra = unique_count - resized.len();
                        resized.try_reserve_exact(extra).map_err(|e| {
                            format!("glm5_next: failed to reserve per-group resize slots: {e}")
                        })?;
                        resized.resize_with(unique_count, Vec::new);
                    }
                    for (tp, resized_slot) in resized.iter_mut().enumerate().take(unique_count) {
                        let start = (base_frame + tp) * frame_bytes;
                        let src = &frames[start..start + frame_bytes];
                        plan.try_resize_frame_into(src, scratch, resized_slot)?;
                    }
                    let mut resized_slices = Vec::<&[u8]>::new();
                    resized_slices.try_reserve_exact(unique_count).map_err(|e| {
                        format!("glm5_next: failed to reserve resized group slices: {e}")
                    })?;
                    for slot in resized.iter().take(unique_count) {
                        resized_slices.push(slot.as_slice());
                    }
                    for (bh, row_out) in group_out.chunks_mut(block_row_elems).enumerate() {
                        patchify_block_row(
                            &resized_slices,
                            geom.content_h,
                            geom.content_w,
                            geom.grid_w,
                            ps,
                            m,
                            tps,
                            bh,
                            false,
                            lut,
                            row_out,
                        );
                    }
                }
                Ok(())
            },
        )?;
    } else {
        // Short clip or small remainder batch (1..3 temporal groups): parallelize
        // inside each frame/group across rows so all worker threads stay busy.
        if plan.is_noop() {
            let mut group_slices = Vec::<&[u8]>::new();
            for (gt, group_out) in out.chunks_mut(group_elems).enumerate() {
                let base_frame = (gt * tps).min(batch_frames - 1);
                let unique_count = (batch_frames - base_frame).min(tps).max(1);
                group_slices.clear();
                if group_slices.capacity() < unique_count {
                    group_slices.try_reserve_exact(unique_count).map_err(|e| {
                        format!("glm5_next: failed to reserve group slice metadata: {e}")
                    })?;
                }
                for tp in 0..unique_count {
                    let start = (base_frame + tp) * frame_bytes;
                    group_slices.push(&frames[start..start + frame_bytes]);
                }
                debug_assert_eq!(group_out.len(), (geom.grid_h / m) * block_row_elems);
                par::for_chunks_mut(group_out, block_row_elems, |bh, row_out| {
                    patchify_block_row(
                        &group_slices,
                        geom.content_h,
                        geom.content_w,
                        geom.grid_w,
                        ps,
                        m,
                        tps,
                        bh,
                        false,
                        lut,
                        row_out,
                    );
                });
            }
        } else {
            let mut resized_frames = Vec::<Vec<u8>>::new();
            resized_frames.try_reserve_exact(batch_frames).map_err(|e| {
                format!("glm5_next: failed to reserve resized frame vector: {e}")
            })?;
            for f_idx in 0..batch_frames {
                let start = f_idx * frame_bytes;
                resized_frames.push(plan.try_resize_frame_par(&frames[start..start + frame_bytes])?);
            }
            let mut group_slices = Vec::<&[u8]>::new();
            for (gt, group_out) in out.chunks_mut(group_elems).enumerate() {
                let base_frame = (gt * tps).min(batch_frames - 1);
                let unique_count = (batch_frames - base_frame).min(tps).max(1);
                group_slices.clear();
                if group_slices.capacity() < unique_count {
                    group_slices.try_reserve_exact(unique_count).map_err(|e| {
                        format!("glm5_next: failed to reserve resized group slices: {e}")
                    })?;
                }
                for tp in 0..unique_count {
                    group_slices.push(resized_frames[base_frame + tp].as_slice());
                }
                par::for_chunks_mut(group_out, block_row_elems, |bh, row_out| {
                    patchify_block_row(
                        &group_slices,
                        geom.content_h,
                        geom.content_w,
                        geom.grid_w,
                        ps,
                        m,
                        tps,
                        bh,
                        false,
                        lut,
                        row_out,
                    );
                });
            }
        }
    }

    Ok(())
}

/// Core generic video preprocessor for both `f32` and `bf16` (`u16`) outputs.
fn preprocess_video_generic<T: Copy + Default + Send + Sync>(
    frames: &[u8],
    num_frames: usize,
    height: usize,
    width: usize,
    params: &Glm5NextParams,
    lut: &[[T; 256]; 3],
) -> Result<(Vec<T>, Glm5NextGeometry), String> {
    let geom = resolve_geometry(num_frames, height, width, params, false)?;
    let layout = compute_video_layout(num_frames, height, width, &geom, params)?;
    let expected_bytes = num_frames
        .checked_mul(layout.frame_bytes)
        .ok_or_else(|| "glm5_next: video byte size overflow".to_string())?;
    if frames.len() != expected_bytes {
        return Err(format!(
            "glm5_next: expected {expected_bytes} bytes for ({num_frames}, {height}, {width}, 3), got {}",
            frames.len()
        ));
    }

    let mut out = try_alloc_zeroed::<T>(layout.total_elems, "video output")?;
    let plan = PreparedRgbResize::try_new(
        height,
        width,
        geom.content_h,
        geom.content_w,
        Resample::AtenU8,
        MAX_RESIZE_PLAN_BYTES,
    )?;
    preprocess_video_chunk_into(
        frames,
        num_frames,
        layout.frame_bytes,
        layout.block_row_elems,
        layout.group_elems,
        &geom,
        &plan,
        params,
        lut,
        &mut out,
    )?;

    Ok((out, geom))
}

fn preprocess_images_generic<T: Copy + Default + Send + Sync>(
    images: &[(&[u8], usize, usize)],
    params: &Glm5NextParams,
    lut: &[[T; 256]; 3],
) -> Result<(Vec<T>, Vec<[usize; 3]>), String> {
    params.validate()?;
    if images.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }

    let ps = params.patch_size;
    let m = params.merge_size;
    let tps = params.temporal_patch_size;
    let patch_dim = params.checked_patch_dim()?;

    let mut geoms = try_vec_with_cap::<Glm5NextGeometry>(images.len(), "image geoms")?;
    let mut lengths = try_vec_with_cap::<usize>(images.len(), "image lengths")?;
    let mut total_elems = 0usize;
    for &(rgb, h, w) in images {
        let expected = h
            .checked_mul(w)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| "glm5_next: image byte size overflow".to_string())?;
        if rgb.len() != expected {
            return Err(format!(
                "glm5_next: expected {expected} bytes for ({h}, {w}, 3), got {}",
                rgb.len()
            ));
        }
        let geom = resolve_geometry(1, h, w, params, true)?;
        let _block_row_elems = geom
            .grid_w
            .checked_mul(m)
            .and_then(|v| v.checked_mul(patch_dim))
            .ok_or_else(|| "glm5_next: image block_row_elems overflow".to_string())?;
        let elems = geom
            .grid_h
            .checked_mul(geom.grid_w)
            .and_then(|v| v.checked_mul(patch_dim))
            .ok_or_else(|| "glm5_next: image output element overflow".to_string())?;
        if elems == 0 {
            return Err("glm5_next: degenerate zero-sized image output".into());
        }
        lengths.push(elems);
        total_elems = total_elems
            .checked_add(elems)
            .ok_or_else(|| "glm5_next: batch output overflow".to_string())?;
        geoms.push(geom);
    }

    let mut out = try_alloc_zeroed::<T>(total_elems, "image batch output")?;

    if images.len() == 1 {
        let (rgb, h, w) = images[0];
        let geom = geoms[0];
        let plan = PreparedRgbResize::try_new(
            h,
            w,
            geom.content_h,
            geom.content_w,
            Resample::AtenU8,
            MAX_RESIZE_PLAN_BYTES,
        )?;
        let block_row_elems = geom.grid_w * m * patch_dim;
        if plan.is_noop() {
            let slices = [rgb];
            par::for_chunks_mut(&mut out, block_row_elems, |bh, row_out| {
                patchify_block_row(
                    &slices,
                    geom.content_h,
                    geom.content_w,
                    geom.grid_w,
                    ps,
                    m,
                    tps,
                    bh,
                    true,
                    lut,
                    row_out,
                );
            });
        } else {
            let resized = plan.try_resize_frame_par(rgb)?;
            let slices = [resized.as_slice()];
            par::for_chunks_mut(&mut out, block_row_elems, |bh, row_out| {
                patchify_block_row(
                    &slices,
                    geom.content_h,
                    geom.content_w,
                    geom.grid_w,
                    ps,
                    m,
                    tps,
                    bh,
                    true,
                    lut,
                    row_out,
                );
            });
        }
    } else {
        // Multi-image batch: pre-split `out` into disjoint mutable slices and
        // populate each image in parallel with zero duplicate full-batch copy.
        struct ImageTask<'a, T> {
            rgb: &'a [u8],
            h: usize,
            w: usize,
            geom: Glm5NextGeometry,
            dst: &'a mut [T],
        }

        let mut tasks: Vec<ImageTask<'_, T>> =
            try_vec_with_cap(images.len(), "image tasks")?;
        let mut rest = out.as_mut_slice();
        for ((&(rgb, h, w), &geom), &len) in images.iter().zip(geoms.iter()).zip(lengths.iter()) {
            let (head, tail) = rest.split_at_mut(len);
            rest = tail;
            tasks.push(ImageTask {
                rgb,
                h,
                w,
                geom,
                dst: head,
            });
        }

        par::try_for_each_mut(&mut tasks, |task| -> Result<(), String> {
            let rgb = task.rgb;
            let h = task.h;
            let w = task.w;
            let geom = task.geom;
            let dst: &mut [T] = task.dst;
            let plan = PreparedRgbResize::try_new(
                h,
                w,
                geom.content_h,
                geom.content_w,
                Resample::AtenU8,
                MAX_RESIZE_PLAN_BYTES,
            )?;
            let block_row_elems = geom.grid_w * m * patch_dim;
            if plan.is_noop() {
                let slices = [rgb];
                for (bh, row_out) in dst.chunks_mut(block_row_elems).enumerate() {
                    patchify_block_row(
                        &slices,
                        geom.content_h,
                        geom.content_w,
                        geom.grid_w,
                        ps,
                        m,
                        tps,
                        bh,
                        true,
                        lut,
                        row_out,
                    );
                }
            } else {
                let mut scratch = Vec::new();
                let mut resized = Vec::new();
                plan.try_resize_frame_into(rgb, &mut scratch, &mut resized)?;
                let slices = [resized.as_slice()];
                for (bh, row_out) in dst.chunks_mut(block_row_elems).enumerate() {
                    patchify_block_row(
                        &slices,
                        geom.content_h,
                        geom.content_w,
                        geom.grid_w,
                        ps,
                        m,
                        tps,
                        bh,
                        true,
                        lut,
                        row_out,
                    );
                }
            }
            Ok(())
        })?;
    }

    let mut grids = try_vec_with_cap::<[usize; 3]>(geoms.len(), "image grids")?;
    for g in geoms {
        grids.push([g.grid_t, g.grid_h, g.grid_w]);
    }
    Ok((out, grids))
}

pub fn preprocess_video_f32(
    frames: &[u8],
    num_frames: usize,
    height: usize,
    width: usize,
    params: &Glm5NextParams,
) -> Result<(Vec<f32>, Glm5NextGeometry), String> {
    params.validate()?;
    let lut = build_lut_f32(params);
    preprocess_video_generic(frames, num_frames, height, width, params, &lut)
}

pub fn preprocess_video_bf16(
    frames: &[u8],
    num_frames: usize,
    height: usize,
    width: usize,
    params: &Glm5NextParams,
) -> Result<(Vec<u16>, Glm5NextGeometry), String> {
    params.validate()?;
    let lut_f32 = build_lut_f32(params);
    let lut_bf16 = build_lut_bf16(&lut_f32);
    preprocess_video_generic(frames, num_frames, height, width, params, &lut_bf16)
}

pub fn preprocess_images_f32(
    images: &[(&[u8], usize, usize)],
    params: &Glm5NextParams,
) -> Result<(Vec<f32>, Vec<[usize; 3]>), String> {
    params.validate()?;
    let lut = build_lut_f32(params);
    preprocess_images_generic(images, params, &lut)
}

pub fn preprocess_images_bf16(
    images: &[(&[u8], usize, usize)],
    params: &Glm5NextParams,
) -> Result<(Vec<u16>, Vec<[usize; 3]>), String> {
    params.validate()?;
    let lut_f32 = build_lut_f32(params);
    let lut_bf16 = build_lut_bf16(&lut_f32);
    preprocess_images_generic(images, params, &lut_bf16)
}

// --- Python bindings (feature-gated: absent from the pure-Rust rlib) ---

#[cfg(feature = "python")]
mod python {
    use numpy::{
        IntoPyArray, PyArray1, PyReadonlyArray3, PyReadonlyArray4, PyUntypedArrayMethods,
    };
    use pyo3::buffer::PyBuffer;
    use pyo3::exceptions::{PyOverflowError, PyRuntimeError, PyTypeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::{PyMemoryView, PySlice};

    use super::*;

    /// Hard upper bound on image count per `preprocess_images_*` call so
    /// unmaterialized sequences such as `range(sys.maxsize)` fail in O(1)
    /// without pre-allocating an unbounded `Vec`.
    const MAX_IMAGES_PER_BATCH: usize = 65_536;

    fn is_exact_numpy_ndarray(py: Python<'_>, obj: &Bound<'_, PyAny>) -> bool {
        py.import("numpy")
            .and_then(|np| np.getattr("ndarray"))
            .is_ok_and(|nd_ty| obj.get_type().as_any().is(&nd_ty))
    }

    type PyVideoBf16Out<'py> = (Bound<'py, PyArray1<u16>>, (usize, usize, usize));
    type PyVideoF32Out<'py> = (Bound<'py, PyArray1<f32>>, (usize, usize, usize));
    type PyImagesBf16Out<'py> = (Bound<'py, PyArray1<u16>>, Vec<(usize, usize, usize)>);
    type PyImagesF32Out<'py> = (Bound<'py, PyArray1<f32>>, Vec<(usize, usize, usize)>);

    /// Run a fallible Rust computation with the GIL released, catching any
    /// unwinding Rust/Rayon panic and translating it into `PyRuntimeError`
    /// (a subclass of `Exception`, so Python callers can safely fall back
    /// without catching `BaseException`).
    fn run_detached_fallible<T: Send>(
        py: Python<'_>,
        f: impl FnOnce() -> Result<T, String> + Send,
    ) -> PyResult<T> {
        match py.detach(|| std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))) {
            Ok(Ok(val)) => Ok(val),
            Ok(Err(msg)) => Err(PyValueError::new_err(msg)),
            Err(payload) => {
                let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_string()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "unknown Rust panic".to_string()
                };
                Err(PyRuntimeError::new_err(format!(
                    "glm5_next native panic: {msg}"
                )))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_params(
        patch_size: usize,
        merge_size: usize,
        temporal_patch_size: usize,
        patch_expand_factor: usize,
        min_image_tokens: usize,
        max_image_tokens: usize,
        resize_mode: &str,
        do_resize: bool,
        do_rescale: bool,
        rescale_factor: f64,
        do_normalize: bool,
        image_mean: [f64; 3],
        image_std: [f64; 3],
    ) -> PyResult<Glm5NextParams> {
        let mode = ResizeMode::parse(resize_mode).map_err(PyValueError::new_err)?;
        let params = Glm5NextParams {
            patch_size,
            merge_size,
            temporal_patch_size,
            patch_expand_factor,
            min_image_tokens,
            max_image_tokens,
            resize_mode: mode,
            do_resize,
            do_rescale,
            rescale_factor,
            do_normalize,
            image_mean,
            image_std,
        };
        params.validate().map_err(PyValueError::new_err)?;
        Ok(params)
    }

    fn validate_video_buffer(
        frames: &Bound<'_, PyAny>,
    ) -> PyResult<(PyBuffer<u8>, usize, usize, usize)> {
        let buf = PyBuffer::<u8>::get(frames).map_err(|e| {
            PyValueError::new_err(format!("frames must expose a uint8 buffer: {e}"))
        })?;
        if buf.dimensions() != 4 {
            return Err(PyValueError::new_err(format!(
                "frames must be 4D (N, H, W, 3), got {}D",
                buf.dimensions()
            )));
        }
        if !buf.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "frames buffer must be C-contiguous (N, H, W, 3)",
            ));
        }
        let shape = buf.shape();
        let (n, h, w, c) = (shape[0], shape[1], shape[2], shape[3]);
        if c != 3 {
            return Err(PyValueError::new_err(format!(
                "frames must have 3 RGB channels (N, H, W, 3), got {c}"
            )));
        }
        if n == 0 || h == 0 || w == 0 {
            return Err(PyValueError::new_err(format!(
                "frames shape must be non-empty, got ({n}, {h}, {w}, {c})"
            )));
        }
        let expected_bytes = n
            .checked_mul(h)
            .and_then(|v| v.checked_mul(w))
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| PyValueError::new_err("frames byte size overflow"))?;
        if buf.len_bytes() != expected_bytes {
            return Err(PyValueError::new_err(format!(
                "frames buffer length {} does not match shape ({n}, {h}, {w}, 3) = {expected_bytes}",
                buf.len_bytes()
            )));
        }
        Ok((buf, n, h, w))
    }

    /// RAII guard that drops `T` with the Python GIL released on both normal
    /// scope exit and early `?` error returns, preventing large Rust buffer
    /// deallocations (`munmap`) from stalling Python threads.
    struct DetachedDrop<'py, T: Send> {
        py: Python<'py>,
        value: Option<T>,
    }

    impl<'py, T: Send> DetachedDrop<'py, T> {
        fn new(py: Python<'py>, value: T) -> Self {
            Self {
                py,
                value: Some(value),
            }
        }

        fn as_ref(&self) -> &T {
            self.value.as_ref().expect("DetachedDrop already taken")
        }

        fn as_mut(&mut self) -> &mut T {
            self.value.as_mut().expect("DetachedDrop already taken")
        }

        fn into_inner(mut self) -> T {
            self.value.take().expect("DetachedDrop already taken")
        }
    }

    impl<T: Send> Drop for DetachedDrop<'_, T> {
        fn drop(&mut self) {
            if let Some(v) = self.value.take() {
                self.py.detach(move || drop(v));
            }
        }
    }

    /// Process a 4D `(N, H, W, 3)` uint8 video buffer using strictly `<= 16 MiB`
    /// GIL-bounded copies into a reused `Vec<u8>` batch buffer (400 MiB target),
    /// releasing the GIL between copy slices and per Rayon batch. Supports
    /// exact C-contiguous NumPy arrays (validated and copied directly via
    /// `PyReadonlyArray4`) and C-contiguous PEP 3118 exporters including NumPy
    /// subclasses (via single-export `PyMemoryView` + 1D `cast("B")`),
    /// rejecting exporters that cannot support bounded byte slicing. All large
    /// Rust allocations are allocated and dropped off-GIL on both success and
    /// error paths.
    fn preprocess_video_py<T: Copy + Default + Send + Sync>(
        py: Python<'_>,
        frames: &Bound<'_, PyAny>,
        params: &Glm5NextParams,
        lut: &[[T; 256]; 3],
    ) -> PyResult<(Vec<T>, Glm5NextGeometry)> {
        let is_contiguous_numpy = is_exact_numpy_ndarray(py, frames)
            && frames
                .extract::<PyReadonlyArray4<'_, u8>>()
                .is_ok_and(|a| a.is_c_contiguous() && a.as_slice().is_ok());

        let (n, h, w, expected_bytes, flat_mv) = if is_contiguous_numpy {
            let arr = frames.extract::<PyReadonlyArray4<'_, u8>>()?;
            if !arr.is_c_contiguous() {
                return Err(PyValueError::new_err(
                    "frames buffer must be C-contiguous (N, H, W, 3)",
                ));
            }
            let src = arr.as_slice().map_err(|_| {
                PyValueError::new_err("frames buffer must be C-contiguous (N, H, W, 3)")
            })?;
            let shape = arr.shape();
            let (n, h, w, c) = (shape[0], shape[1], shape[2], shape[3]);
            if c != 3 {
                return Err(PyValueError::new_err(format!(
                    "frames must have 3 RGB channels (N, H, W, 3), got {c}"
                )));
            }
            if n == 0 || h == 0 || w == 0 {
                return Err(PyValueError::new_err(format!(
                    "frames shape must be non-empty, got ({n}, {h}, {w}, {c})"
                )));
            }
            let expected_bytes = n
                .checked_mul(h)
                .and_then(|v| v.checked_mul(w))
                .and_then(|v| v.checked_mul(3))
                .ok_or_else(|| PyValueError::new_err("frames byte size overflow"))?;
            if src.len() != expected_bytes {
                return Err(PyValueError::new_err(format!(
                    "frames array length {} does not match shape ({n}, {h}, {w}, 3) = {expected_bytes}",
                    src.len()
                )));
            }
            (n, h, w, expected_bytes, None)
        } else {
            // Retain a single PyMemoryView export and validate shape/contiguity
            // directly on it before casting to 1D bytes so a stateful exporter
            // cannot mutate shape/length between validation and copy.
            let mv = PyMemoryView::from(frames).map_err(|e| {
                PyValueError::new_err(format!(
                    "frames exporter must support memoryview for bounded GIL copies: {e}"
                ))
            })?;
            let (buf, n, h, w) = validate_video_buffer(mv.as_any())?;
            let expected_bytes = buf.len_bytes();
            drop(buf);
            let flat = mv.call_method1("cast", ("B",)).map_err(|e| {
                PyValueError::new_err(format!(
                    "frames memoryview must support 1D byte cast('B') for bounded GIL copies: {e}"
                ))
            })?;
            (n, h, w, expected_bytes, Some(flat))
        };

        let geom = resolve_geometry(n, h, w, params, false).map_err(PyValueError::new_err)?;
        let layout =
            compute_video_layout(n, h, w, &geom, params).map_err(PyValueError::new_err)?;

        let tps = params.temporal_patch_size;
        let group_input_bytes = layout.frame_bytes.saturating_mul(tps).max(1);
        let batch_groups = (VIDEO_COPY_BATCH_BYTES / group_input_bytes).clamp(1, geom.grid_t);
        let max_batch_frames = batch_groups.saturating_mul(tps).min(n);
        let max_batch_bytes = max_batch_frames
            .checked_mul(layout.frame_bytes)
            .ok_or_else(|| PyValueError::new_err("video copy batch byte size overflow"))?;

        // Allocate output buffer, reused batch buffer, and bounded resize plan
        // off-GIL, and wrap all three in `DetachedDrop` so early `?` errors also
        // release large buffers off-GIL.
        let (out_raw, plan_raw, batch_buf_raw) = run_detached_fallible(py, || {
            let out = try_alloc_zeroed::<T>(layout.total_elems, "video output")?;
            let plan = PreparedRgbResize::try_new(
                h,
                w,
                geom.content_h,
                geom.content_w,
                Resample::AtenU8,
                MAX_RESIZE_PLAN_BYTES,
            )?;
            let batch_buf = try_alloc_zeroed::<u8>(max_batch_bytes, "video copy batch")?;
            Ok((out, plan, batch_buf))
        })?;
        let mut out = DetachedDrop::new(py, out_raw);
        let plan = DetachedDrop::new(py, plan_raw);
        let mut batch_buf = DetachedDrop::new(py, batch_buf_raw);

        for gt_start in (0..geom.grid_t).step_by(batch_groups) {
            let gt_end = (gt_start + batch_groups).min(geom.grid_t);
            let f_start = gt_start * tps;
            let f_end = (gt_end * tps).min(n);
            let batch_frames = f_end - f_start;
            let byte_start = f_start * layout.frame_bytes;
            let byte_end = f_end * layout.frame_bytes;
            let batch_bytes = byte_end - byte_start;
            let mut budget = GilCopyBudget::new(MAX_GIL_COPY_BYTES);
            if is_contiguous_numpy {
                budget.copy_into(
                    &mut batch_buf.as_mut()[..batch_bytes],
                    false,
                    |rel_off, dst_chunk| {
                        let arr = frames.extract::<PyReadonlyArray4<'_, u8>>()?;
                        if !arr.is_c_contiguous() {
                            return Err(PyValueError::new_err(
                                "frames array became non-contiguous",
                            ));
                        }
                        let src = arr.as_slice().map_err(|_| {
                            PyValueError::new_err("frames array became non-contiguous")
                        })?;
                        if arr.shape() != [n, h, w, 3] || src.len() != expected_bytes {
                            return Err(PyValueError::new_err(
                                "frames array shape or length changed during preprocessing",
                            ));
                        }
                        let abs_start = byte_start + rel_off;
                        dst_chunk.copy_from_slice(&src[abs_start..abs_start + dst_chunk.len()]);
                        Ok(())
                    },
                    || py.detach(std::thread::yield_now),
                )?;
            } else {
                let flat = flat_mv.as_ref().expect("flat_mv present for non-NumPy path");
                budget.copy_into(
                    &mut batch_buf.as_mut()[..batch_bytes],
                    false,
                    |rel_off, dst_chunk| {
                        let abs_start = byte_start + rel_off;
                        let abs_end = abs_start + dst_chunk.len();
                        let slice = PySlice::new(py, abs_start as isize, abs_end as isize, 1);
                        let sub = flat.get_item(slice)?;
                        let sub_buf = PyBuffer::<u8>::get(&sub).map_err(|e| {
                            PyValueError::new_err(format!("frames byte slice buffer error: {e}"))
                        })?;
                        if sub_buf.len_bytes() != dst_chunk.len() || !sub_buf.is_c_contiguous() {
                            return Err(PyValueError::new_err(
                                "frames byte slice buffer changed size or contiguity",
                            ));
                        }
                        sub_buf.copy_to_slice(py, dst_chunk)?;
                        Ok(())
                    },
                    || py.detach(std::thread::yield_now),
                )?;
            }

            let out_slice =
                &mut out.as_mut()[gt_start * layout.group_elems..gt_end * layout.group_elems];
            let in_slice = &batch_buf.as_ref()[..batch_bytes];
            let plan_ref = plan.as_ref();
            run_detached_fallible(py, || {
                preprocess_video_chunk_into(
                    in_slice,
                    batch_frames,
                    layout.frame_bytes,
                    layout.block_row_elems,
                    layout.group_elems,
                    &geom,
                    plan_ref,
                    params,
                    lut,
                    out_slice,
                )
            })?;
        }

        // `plan` and `batch_buf` drop off-GIL automatically via `DetachedDrop`.
        Ok((out.into_inner(), geom))
    }

    /// Copy 3D `(H, W, 3)` image buffers into exclusively owned `Vec<u8>`
    /// storage in strictly `<= 16 MiB` GIL-bounded slices (yielding the GIL
    /// across both large single images and multi-image batches) via exact
    /// NumPy `PyReadonlyArray3` fast path or retained 1D byte-cast
    /// `memoryview.cast("B")`. Validates sequence length before iteration so
    /// unmaterialized sequences such as `range(sys.maxsize)` fail in O(1),
    /// rejects generic exporters that cannot support bounded byte slicing, and
    /// drops partially copied buffers off-GIL on any error.
    fn copy_image_buffers(
        py: Python<'_>,
        images: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<(Vec<u8>, usize, usize)>> {
        let known_len = match images.len() {
            Ok(n) => {
                if n > MAX_IMAGES_PER_BATCH {
                    return Err(PyValueError::new_err(format!(
                        "image batch length {n} exceeds maximum {MAX_IMAGES_PER_BATCH}"
                    )));
                }
                Some(n)
            }
            Err(e) if e.is_instance_of::<PyOverflowError>(py) => {
                return Err(PyValueError::new_err(format!(
                    "image batch length exceeds maximum {MAX_IMAGES_PER_BATCH}: {e}"
                )));
            }
            Err(e) if e.is_instance_of::<PyTypeError>(py) => None,
            Err(e) => return Err(e),
        };
        let init_cap = known_len.unwrap_or(0).min(4096);
        let owned_vec =
            try_vec_with_cap::<(Vec<u8>, usize, usize)>(init_cap, "owned image buffers")
                .map_err(PyValueError::new_err)?;
        let mut owned = DetachedDrop::new(py, owned_vec);
        let mut total_input_bytes = 0usize;
        let mut budget = GilCopyBudget::new(MAX_GIL_COPY_BYTES);

        for (idx, item_res) in images.try_iter()?.enumerate() {
            if idx >= MAX_IMAGES_PER_BATCH {
                return Err(PyValueError::new_err(format!(
                    "image batch length exceeds maximum {MAX_IMAGES_PER_BATCH}"
                )));
            }
            let img = item_res?;
            let is_contiguous_numpy = is_exact_numpy_ndarray(py, &img)
                && img
                    .extract::<PyReadonlyArray3<'_, u8>>()
                    .is_ok_and(|a| a.is_c_contiguous() && a.as_slice().is_ok());
            let (h, w, expected, flat_mv) = if is_contiguous_numpy {
                let arr = img.extract::<PyReadonlyArray3<'_, u8>>()?;
                if !arr.is_c_contiguous() {
                    return Err(PyValueError::new_err(format!(
                        "images[{idx}] buffer must be C-contiguous (H, W, 3)"
                    )));
                }
                let src = arr.as_slice().map_err(|_| {
                    PyValueError::new_err(format!(
                        "images[{idx}] buffer must be C-contiguous (H, W, 3)"
                    ))
                })?;
                let shape = arr.shape();
                let (h, w, c) = (shape[0], shape[1], shape[2]);
                if c != 3 || h == 0 || w == 0 {
                    return Err(PyValueError::new_err(format!(
                        "images[{idx}] must have shape (H>0, W>0, 3), got ({h}, {w}, {c})"
                    )));
                }
                let expected = h
                    .checked_mul(w)
                    .and_then(|v| v.checked_mul(3))
                    .ok_or_else(|| {
                        PyValueError::new_err(format!("images[{idx}] byte size overflow"))
                    })?;
                if src.len() != expected {
                    return Err(PyValueError::new_err(format!(
                        "images[{idx}] array length {} does not match shape ({h}, {w}, 3)",
                        src.len()
                    )));
                }
                (h, w, expected, None)
            } else {
                // Retain a single PyMemoryView export and validate shape/contiguity
                // directly on it before byte casting.
                let mv = PyMemoryView::from(&img).map_err(|e| {
                    PyValueError::new_err(format!(
                        "images[{idx}] exporter must support memoryview for bounded GIL copies: {e}"
                    ))
                })?;
                let (h, w, expected) = {
                    let buf = PyBuffer::<u8>::get(mv.as_any()).map_err(|e| {
                        PyValueError::new_err(format!(
                            "images[{idx}] must expose a uint8 buffer: {e}"
                        ))
                    })?;
                    if buf.dimensions() != 3 {
                        return Err(PyValueError::new_err(format!(
                            "images[{idx}] must be 3D (H, W, 3), got {}D",
                            buf.dimensions()
                        )));
                    }
                    if !buf.is_c_contiguous() {
                        return Err(PyValueError::new_err(format!(
                            "images[{idx}] buffer must be C-contiguous (H, W, 3)"
                        )));
                    }
                    let shape = buf.shape();
                    let (h, w, c) = (shape[0], shape[1], shape[2]);
                    if c != 3 || h == 0 || w == 0 {
                        return Err(PyValueError::new_err(format!(
                            "images[{idx}] must have shape (H>0, W>0, 3), got ({h}, {w}, {c})"
                        )));
                    }
                    let expected = h
                        .checked_mul(w)
                        .and_then(|v| v.checked_mul(3))
                        .ok_or_else(|| {
                            PyValueError::new_err(format!("images[{idx}] byte size overflow"))
                        })?;
                    if buf.len_bytes() != expected {
                        return Err(PyValueError::new_err(format!(
                            "images[{idx}] buffer length {} does not match shape ({h}, {w}, 3)",
                            buf.len_bytes()
                        )));
                    }
                    (h, w, expected)
                };
                let flat = mv.call_method1("cast", ("B",)).map_err(|e| {
                    PyValueError::new_err(format!(
                        "images[{idx}] memoryview must support 1D byte cast('B') for bounded GIL copies: {e}"
                    ))
                })?;
                (h, w, expected, Some(flat))
            };

            total_input_bytes = total_input_bytes
                .checked_add(expected)
                .ok_or_else(|| PyValueError::new_err("image batch input byte size overflow"))?;
            if total_input_bytes > MAX_OUTPUT_BYTES {
                return Err(PyValueError::new_err(format!(
                    "image batch input size {total_input_bytes} exceeds maximum {MAX_OUTPUT_BYTES}"
                )));
            }

            let mut bytes = DetachedDrop::new(
                py,
                run_detached_fallible(py, || {
                    try_alloc_zeroed::<u8>(expected, "image input copy")
                })?,
            );
            let has_more_images = known_len.is_none_or(|n| idx + 1 < n);
            if is_contiguous_numpy {
                budget.copy_into(
                    bytes.as_mut(),
                    has_more_images,
                    |off, dst_chunk| {
                        let arr = img.extract::<PyReadonlyArray3<'_, u8>>()?;
                        if !arr.is_c_contiguous() {
                            return Err(PyValueError::new_err(format!(
                                "images[{idx}] array became non-contiguous"
                            )));
                        }
                        let src = arr.as_slice().map_err(|_| {
                            PyValueError::new_err(format!(
                                "images[{idx}] array became non-contiguous"
                            ))
                        })?;
                        if arr.shape() != [h, w, 3] || src.len() != expected {
                            return Err(PyValueError::new_err(format!(
                                "images[{idx}] array shape or length changed during preprocessing"
                            )));
                        }
                        dst_chunk.copy_from_slice(&src[off..off + dst_chunk.len()]);
                        Ok(())
                    },
                    || py.detach(std::thread::yield_now),
                )?;
            } else {
                let flat = flat_mv.as_ref().expect("flat_mv present for non-NumPy path");
                budget.copy_into(
                    bytes.as_mut(),
                    has_more_images,
                    |off, dst_chunk| {
                        let slice = PySlice::new(py, off as isize, (off + dst_chunk.len()) as isize, 1);
                        let sub = flat.get_item(slice)?;
                        let sub_buf = PyBuffer::<u8>::get(&sub).map_err(|e| {
                            PyValueError::new_err(format!(
                                "images[{idx}] byte slice buffer error: {e}"
                            ))
                        })?;
                        if sub_buf.len_bytes() != dst_chunk.len() || !sub_buf.is_c_contiguous() {
                            return Err(PyValueError::new_err(format!(
                                "images[{idx}] byte slice buffer changed size or contiguity"
                            )));
                        }
                        sub_buf.copy_to_slice(py, dst_chunk)?;
                        Ok(())
                    },
                    || py.detach(std::thread::yield_now),
                )?;
            }
            owned
                .as_mut()
                .try_reserve(1)
                .map_err(|e| PyValueError::new_err(format!("failed to grow image batch: {e}")))?;
            owned.as_mut().push((bytes.into_inner(), h, w));
        }
        Ok(owned.into_inner())
    }

    /// Return `(canvas_h, canvas_w, content_h, content_w)` matching HF
    /// `Glm5NextVideoProcessor` / `Glm5NextImageProcessor`.
    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        num_frames,
        height,
        width,
        temporal_factor=DEFAULT_TEMPORAL_PATCH_SIZE,
        factor=DEFAULT_PATCH_SIZE * DEFAULT_MERGE_SIZE * DEFAULT_PATCH_EXPAND_FACTOR,
        min_image_tokens=DEFAULT_MIN_IMAGE_TOKENS,
        max_image_tokens=DEFAULT_MAX_VIDEO_TOKENS,
        resize_mode="pad"
    ))]
    fn smart_resize_py(
        num_frames: usize,
        height: usize,
        width: usize,
        temporal_factor: usize,
        factor: usize,
        min_image_tokens: usize,
        max_image_tokens: usize,
        resize_mode: &str,
    ) -> PyResult<(usize, usize, usize, usize)> {
        let mode = ResizeMode::parse(resize_mode).map_err(PyValueError::new_err)?;
        let (canvas_h, canvas_w) = smart_resize(
            num_frames,
            height,
            width,
            temporal_factor,
            factor,
            min_image_tokens,
            max_image_tokens,
        )
        .map_err(PyValueError::new_err)?;
        let (content_h, content_w) = compute_content_dims(
            num_frames,
            height,
            width,
            canvas_h,
            canvas_w,
            temporal_factor,
            factor,
            min_image_tokens,
            mode,
        );
        Ok((canvas_h, canvas_w, content_h, content_w))
    }

    /// Preprocess a C-contiguous 4D NHWC `(N, H, W, 3)` uint8 video tensor in
    /// Rust with bounded chunked GIL copy and GIL-released Rayon fan-out,
    /// outputting flat `u16` IEEE-754 `bfloat16` bits
    /// (`torch.from_numpy(bits).view(torch.bfloat16)`).
    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        frames,
        patch_size=DEFAULT_PATCH_SIZE,
        merge_size=DEFAULT_MERGE_SIZE,
        temporal_patch_size=DEFAULT_TEMPORAL_PATCH_SIZE,
        patch_expand_factor=DEFAULT_PATCH_EXPAND_FACTOR,
        min_image_tokens=DEFAULT_MIN_IMAGE_TOKENS,
        max_image_tokens=DEFAULT_MAX_VIDEO_TOKENS,
        resize_mode="pad",
        do_resize=true,
        do_rescale=true,
        rescale_factor=DEFAULT_RESCALE_FACTOR,
        do_normalize=true,
        image_mean=DEFAULT_MEAN,
        image_std=DEFAULT_STD
    ))]
    fn preprocess_video_frames_bf16<'py>(
        py: Python<'py>,
        frames: &Bound<'py, PyAny>,
        patch_size: usize,
        merge_size: usize,
        temporal_patch_size: usize,
        patch_expand_factor: usize,
        min_image_tokens: usize,
        max_image_tokens: usize,
        resize_mode: &str,
        do_resize: bool,
        do_rescale: bool,
        rescale_factor: f64,
        do_normalize: bool,
        image_mean: [f64; 3],
        image_std: [f64; 3],
    ) -> PyResult<PyVideoBf16Out<'py>> {
        let params = build_params(
            patch_size,
            merge_size,
            temporal_patch_size,
            patch_expand_factor,
            min_image_tokens,
            max_image_tokens,
            resize_mode,
            do_resize,
            do_rescale,
            rescale_factor,
            do_normalize,
            image_mean,
            image_std,
        )?;
        let lut_f32 = build_lut_f32(&params);
        let lut_bf16 = build_lut_bf16(&lut_f32);
        let (bits, geom) = preprocess_video_py(py, frames, &params, &lut_bf16)?;
        Ok((bits.into_pyarray(py), (geom.grid_t, geom.grid_h, geom.grid_w)))
    }

    /// Same as [`preprocess_video_frames_bf16`], outputting flat `f32` values.
    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        frames,
        patch_size=DEFAULT_PATCH_SIZE,
        merge_size=DEFAULT_MERGE_SIZE,
        temporal_patch_size=DEFAULT_TEMPORAL_PATCH_SIZE,
        patch_expand_factor=DEFAULT_PATCH_EXPAND_FACTOR,
        min_image_tokens=DEFAULT_MIN_IMAGE_TOKENS,
        max_image_tokens=DEFAULT_MAX_VIDEO_TOKENS,
        resize_mode="pad",
        do_resize=true,
        do_rescale=true,
        rescale_factor=DEFAULT_RESCALE_FACTOR,
        do_normalize=true,
        image_mean=DEFAULT_MEAN,
        image_std=DEFAULT_STD
    ))]
    fn preprocess_video_frames_f32<'py>(
        py: Python<'py>,
        frames: &Bound<'py, PyAny>,
        patch_size: usize,
        merge_size: usize,
        temporal_patch_size: usize,
        patch_expand_factor: usize,
        min_image_tokens: usize,
        max_image_tokens: usize,
        resize_mode: &str,
        do_resize: bool,
        do_rescale: bool,
        rescale_factor: f64,
        do_normalize: bool,
        image_mean: [f64; 3],
        image_std: [f64; 3],
    ) -> PyResult<PyVideoF32Out<'py>> {
        let params = build_params(
            patch_size,
            merge_size,
            temporal_patch_size,
            patch_expand_factor,
            min_image_tokens,
            max_image_tokens,
            resize_mode,
            do_resize,
            do_rescale,
            rescale_factor,
            do_normalize,
            image_mean,
            image_std,
        )?;
        let lut = build_lut_f32(&params);
        let (vals, geom) = preprocess_video_py(py, frames, &params, &lut)?;
        Ok((vals.into_pyarray(py), (geom.grid_t, geom.grid_h, geom.grid_w)))
    }

    /// Preprocess a batch of C-contiguous 3D HWC `(H, W, 3)` uint8 images in
    /// Rust with the GIL released, outputting concatenated flat `u16` `bf16` bits
    /// and per-image `(1, grid_h, grid_w)` tuples.
    #[pyfunction(name = "preprocess_images_bf16")]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        images,
        patch_size=DEFAULT_PATCH_SIZE,
        merge_size=DEFAULT_MERGE_SIZE,
        temporal_patch_size=DEFAULT_TEMPORAL_PATCH_SIZE,
        patch_expand_factor=DEFAULT_PATCH_EXPAND_FACTOR,
        min_image_tokens=DEFAULT_MIN_IMAGE_TOKENS,
        max_image_tokens=DEFAULT_MAX_IMAGE_TOKENS,
        resize_mode="pad",
        do_resize=true,
        do_rescale=true,
        rescale_factor=DEFAULT_RESCALE_FACTOR,
        do_normalize=true,
        image_mean=DEFAULT_MEAN,
        image_std=DEFAULT_STD
    ))]
    fn preprocess_images_bf16_py<'py>(
        py: Python<'py>,
        images: &Bound<'py, PyAny>,
        patch_size: usize,
        merge_size: usize,
        temporal_patch_size: usize,
        patch_expand_factor: usize,
        min_image_tokens: usize,
        max_image_tokens: usize,
        resize_mode: &str,
        do_resize: bool,
        do_rescale: bool,
        rescale_factor: f64,
        do_normalize: bool,
        image_mean: [f64; 3],
        image_std: [f64; 3],
    ) -> PyResult<PyImagesBf16Out<'py>> {
        let params = build_params(
            patch_size,
            merge_size,
            temporal_patch_size,
            patch_expand_factor,
            min_image_tokens,
            max_image_tokens,
            resize_mode,
            do_resize,
            do_rescale,
            rescale_factor,
            do_normalize,
            image_mean,
            image_std,
        )?;
        let owned = copy_image_buffers(py, images)?;
        let (bits, grids) = run_detached_fallible(py, move || {
            let mut slices =
                try_vec_with_cap::<(&[u8], usize, usize)>(owned.len(), "image slices")?;
            for (buf, h, w) in &owned {
                slices.push((buf.as_slice(), *h, *w));
            }
            preprocess_images_bf16(&slices, &params)
        })?;
        let mut py_grids =
            try_vec_with_cap::<(usize, usize, usize)>(grids.len(), "python image grids")
                .map_err(PyValueError::new_err)?;
        for [t, h, w] in grids {
            py_grids.push((t, h, w));
        }
        Ok((bits.into_pyarray(py), py_grids))
    }

    /// Same as [`preprocess_images_bf16_py`], outputting flat `f32` values.
    #[pyfunction(name = "preprocess_images_f32")]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        images,
        patch_size=DEFAULT_PATCH_SIZE,
        merge_size=DEFAULT_MERGE_SIZE,
        temporal_patch_size=DEFAULT_TEMPORAL_PATCH_SIZE,
        patch_expand_factor=DEFAULT_PATCH_EXPAND_FACTOR,
        min_image_tokens=DEFAULT_MIN_IMAGE_TOKENS,
        max_image_tokens=DEFAULT_MAX_IMAGE_TOKENS,
        resize_mode="pad",
        do_resize=true,
        do_rescale=true,
        rescale_factor=DEFAULT_RESCALE_FACTOR,
        do_normalize=true,
        image_mean=DEFAULT_MEAN,
        image_std=DEFAULT_STD
    ))]
    fn preprocess_images_f32_py<'py>(
        py: Python<'py>,
        images: &Bound<'py, PyAny>,
        patch_size: usize,
        merge_size: usize,
        temporal_patch_size: usize,
        patch_expand_factor: usize,
        min_image_tokens: usize,
        max_image_tokens: usize,
        resize_mode: &str,
        do_resize: bool,
        do_rescale: bool,
        rescale_factor: f64,
        do_normalize: bool,
        image_mean: [f64; 3],
        image_std: [f64; 3],
    ) -> PyResult<PyImagesF32Out<'py>> {
        let params = build_params(
            patch_size,
            merge_size,
            temporal_patch_size,
            patch_expand_factor,
            min_image_tokens,
            max_image_tokens,
            resize_mode,
            do_resize,
            do_rescale,
            rescale_factor,
            do_normalize,
            image_mean,
            image_std,
        )?;
        let owned = copy_image_buffers(py, images)?;
        let (vals, grids) = run_detached_fallible(py, move || {
            let mut slices =
                try_vec_with_cap::<(&[u8], usize, usize)>(owned.len(), "image slices")?;
            for (buf, h, w) in &owned {
                slices.push((buf.as_slice(), *h, *w));
            }
            preprocess_images_f32(&slices, &params)
        })?;
        let mut py_grids =
            try_vec_with_cap::<(usize, usize, usize)>(grids.len(), "python image grids")
                .map_err(PyValueError::new_err)?;
        for [t, h, w] in grids {
            py_grids.push((t, h, w));
        }
        Ok((vals.into_pyarray(py), py_grids))
    }

    pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
        let m = PyModule::new(parent.py(), "glm5_next")?;
        m.add_function(wrap_pyfunction!(smart_resize_py, &m)?)?;
        m.add_function(wrap_pyfunction!(preprocess_video_frames_bf16, &m)?)?;
        m.add_function(wrap_pyfunction!(preprocess_video_frames_f32, &m)?)?;
        m.add_function(wrap_pyfunction!(preprocess_images_bf16_py, &m)?)?;
        m.add_function(wrap_pyfunction!(preprocess_images_f32_py, &m)?)?;
        parent.add_submodule(&m)?;
        Ok(())
    }
}

#[cfg(feature = "python")]
pub use python::register;

#[cfg(test)]
mod tests {
    use super::*;

    fn default_video_params() -> Glm5NextParams {
        Glm5NextParams {
            patch_size: DEFAULT_PATCH_SIZE,
            merge_size: DEFAULT_MERGE_SIZE,
            temporal_patch_size: DEFAULT_TEMPORAL_PATCH_SIZE,
            patch_expand_factor: DEFAULT_PATCH_EXPAND_FACTOR,
            min_image_tokens: DEFAULT_MIN_IMAGE_TOKENS,
            max_image_tokens: DEFAULT_MAX_VIDEO_TOKENS,
            resize_mode: ResizeMode::Pad,
            do_resize: true,
            do_rescale: true,
            rescale_factor: DEFAULT_RESCALE_FACTOR,
            do_normalize: true,
            image_mean: DEFAULT_MEAN,
            image_std: DEFAULT_STD,
        }
    }

    #[test]
    fn smart_resize_matches_glm5_next_reference_cases() {
        // 60s 1080p video (120 frames, max_image_tokens=240_000): pad-only to 1092x1932
        assert_eq!(
            smart_resize(120, 1080, 1920, 2, 28, 16, 240_000).unwrap(),
            (1092, 1932)
        );
        // 60s 1080p split across 2 videos (budget 120_000): downscaled to 924x1652 (content 924x1642)
        let (ch, cw) = smart_resize(120, 1080, 1920, 2, 28, 16, 120_000).unwrap();
        assert_eq!((ch, cw), (924, 1652));
        assert_eq!(
            compute_content_dims(120, 1080, 1920, ch, cw, 2, 28, 16, ResizeMode::Pad),
            (924, 1642)
        );
        // Single 1080p image (num_frames=2, max_image_tokens=8000): pad-only to 1092x1932
        assert_eq!(
            smart_resize(2, 1080, 1920, 2, 28, 16, 8_000).unwrap(),
            (1092, 1932)
        );
        // Tiny image upscaled to min_image_tokens=16
        let (uh, uw) = smart_resize(2, 16, 16, 2, 28, 16, 8_000).unwrap();
        assert_eq!((uh, uw), (112, 112));
        assert_eq!(
            compute_content_dims(2, 16, 16, uh, uw, 2, 28, 16, ResizeMode::Pad),
            (112, 112)
        );
        // Odd frame count: round_half_even(3 / 2) = 2 -> aligned_frames = 4
        assert_eq!(
            smart_resize(3, 1080, 1920, 2, 28, 16, 240_000).unwrap(),
            (1092, 1932)
        );
        // Odd frame count: round_half_even(5 / 2) = 2 -> aligned_frames = 4
        assert_eq!(round_half_even(2.5), 2.0);
        assert_eq!(round_half_even(3.5), 4.0);
    }

    #[test]
    fn patchify_layout_pad_and_odd_frame_repeat() {
        let params = Glm5NextParams {
            patch_size: 2,
            merge_size: 2,
            temporal_patch_size: 2,
            patch_expand_factor: 1,
            min_image_tokens: 1,
            max_image_tokens: 1000,
            resize_mode: ResizeMode::Pad,
            do_resize: true,
            do_rescale: false,
            rescale_factor: 1.0,
            do_normalize: false,
            image_mean: [0.0; 3],
            image_std: [1.0; 3],
        };
        let (n, h, w) = (3usize, 3usize, 7usize);
        let mut frames = vec![0u8; n * h * w * 3];
        for f in 0..n {
            for y in 0..h {
                for x in 0..w {
                    for c in 0..3 {
                        frames[((f * h + y) * w + x) * 3 + c] =
                            ((f + 1) * 40 + y * 10 + x + c) as u8;
                    }
                }
            }
        }

        let (pv_f32, geom) = preprocess_video_f32(&frames, n, h, w, &params).unwrap();
        assert_eq!((geom.canvas_h, geom.canvas_w), (4, 8));
        assert_eq!((geom.content_h, geom.content_w), (3, 7));
        assert_eq!((geom.grid_t, geom.grid_h, geom.grid_w), (2, 2, 4));

        let dim = 3 * 2 * 2 * 2; // 24
        assert_eq!(pv_f32.len(), 2 * 2 * 4 * dim);

        // Group 0 (frames 0 & 1), patch 0 = block(0,0) offset (0,0), c=0:
        // tp=0 -> frame 0 (y=0,x=0) = 40; tp=1 -> frame 1 (y=0,x=0) = 80.
        assert_eq!(pv_f32[0], 40.0);
        assert_eq!(pv_f32[4], 80.0);

        // Group 1 (frames 2 & repeated frame 2), patch 0 = block(0,0) offset (0,0), c=0:
        // tp=0 and tp=1 both read frame 2 (y=0,x=0) = 120.
        let g1 = 2 * 4 * dim;
        assert_eq!(pv_f32[g1], 120.0);
        assert_eq!(pv_f32[g1 + 4], 120.0);

        // Right/bottom padded pixels must equal lut[c][0] = 0.0:
        // Patch 7 in group 0 is block(0,1) offset (mh=1, mw=1) -> y0=2, x0=6.
        // Pixel (py=1, px=1) is (y=3, x=7) which is padded -> 0.0.
        let p7 = 7 * dim;
        assert_eq!(pv_f32[p7 + 3], 0.0); // tp=0, (py=1, px=1)
        assert_eq!(pv_f32[p7 + 4 + 3], 0.0); // tp=1, (py=1, px=1)
        // Pixel (py=0, px=0) is (y=2, x=6) which is valid -> frame 0: 40 + 20 + 6 = 66.
        assert_eq!(pv_f32[p7], 66.0);

        // Verify bf16 bits equal bf16::from_f32 of f32 output.
        let (pv_bf16, geom_bf16) = preprocess_video_bf16(&frames, n, h, w, &params).unwrap();
        assert_eq!(geom_bf16, geom);
        for (&f, &b) in pv_f32.iter().zip(pv_bf16.iter()) {
            assert_eq!(b, bf16::from_f32(f).to_bits());
        }
    }

    #[test]
    fn image_still_matches_two_identical_video_frames() {
        let mut params = default_video_params();
        params.max_image_tokens = DEFAULT_MAX_IMAGE_TOKENS;
        let (h, w) = (64usize, 96usize);
        let img: Vec<u8> = (0..h * w * 3).map(|i| ((i * 37 + 13) % 256) as u8).collect();
        let mut vid2 = Vec::with_capacity(img.len() * 2);
        vid2.extend_from_slice(&img);
        vid2.extend_from_slice(&img);

        let (img_bf16, img_grids) = preprocess_images_bf16(&[(&img, h, w)], &params).unwrap();
        let (vid_bf16, vid_geom) = preprocess_video_bf16(&vid2, 2, h, w, &params).unwrap();
        assert_eq!(img_grids, vec![[vid_geom.grid_t, vid_geom.grid_h, vid_geom.grid_w]]);
        assert_eq!(img_bf16, vid_bf16);
    }

    #[test]
    fn video_long_fanout_matches_short_path_with_real_downscale() {
        // 8 frames -> grid_t=4 (outer temporal-group Rayon path) vs 2 frames (inner row path).
        let mut params = default_video_params();
        params.min_image_tokens = 1;
        params.max_image_tokens = 8; // 2x90x150 aligns to 24 tokens > 8 -> forces downscale + pad!
        let (h, w) = (90usize, 150usize);
        let single_pair: Vec<u8> = (0..2 * h * w * 3)
            .map(|i| ((i * 53 + 7) % 256) as u8)
            .collect();
        let mut eight_frames = Vec::with_capacity(single_pair.len() * 4);
        for _ in 0..4 {
            eight_frames.extend_from_slice(&single_pair);
        }
        // Keep identical canvas across 2-frame and 8-frame by scaling max_image_tokens 4x.
        let mut params8 = params.clone();
        params8.max_image_tokens = 32;
        params8.min_image_tokens = 4;

        let (v2, g2) = preprocess_video_bf16(&single_pair, 2, h, w, &params).unwrap();
        let (v8, g8) = preprocess_video_bf16(&eight_frames, 8, h, w, &params8).unwrap();
        assert!(g2.content_h < h && g2.content_w < w, "must exercise downscale");
        assert_eq!((g8.canvas_h, g8.canvas_w), (g2.canvas_h, g2.canvas_w));
        assert_eq!((g8.content_h, g8.content_w), (g2.content_h, g2.content_w));
        assert_eq!(g8.grid_t, 4);
        let group_len = v2.len();
        assert_eq!(v8.len(), 4 * group_len);
        for gt in 0..4 {
            assert_eq!(&v8[gt * group_len..(gt + 1) * group_len], v2.as_slice());
        }
    }

    #[test]
    fn chunked_video_matches_full_video_including_odd_frames() {
        let mut params = default_video_params();
        params.min_image_tokens = 1;
        params.max_image_tokens = 32;
        let (h, w) = (90usize, 150usize);
        let lut_f32 = build_lut_f32(&params);
        let lut_bf16 = build_lut_bf16(&lut_f32);

        for n in [1usize, 5, 11, 12] {
            let raw: Vec<u8> = (0..n * h * w * 3)
                .map(|i| ((i * 29 + 11) % 256) as u8)
                .collect();
            let (full, geom) = preprocess_video_bf16(&raw, n, h, w, &params).unwrap();
            let layout = compute_video_layout(n, h, w, &geom, &params).unwrap();
            let plan =
                PreparedRgbResize::new(h, w, geom.content_h, geom.content_w, Resample::AtenU8);
            let mut chunked = vec![0u16; layout.total_elems];
            let tps = params.temporal_patch_size;
            let batch_groups = 2usize;
            for gt_start in (0..geom.grid_t).step_by(batch_groups) {
                let gt_end = (gt_start + batch_groups).min(geom.grid_t);
                let f_start = gt_start * tps;
                let f_end = (gt_end * tps).min(n);
                let in_slice = &raw[f_start * layout.frame_bytes..f_end * layout.frame_bytes];
                let out_slice =
                    &mut chunked[gt_start * layout.group_elems..gt_end * layout.group_elems];
                preprocess_video_chunk_into(
                    in_slice,
                    f_end - f_start,
                    layout.frame_bytes,
                    layout.block_row_elems,
                    layout.group_elems,
                    &geom,
                    &plan,
                    &params,
                    &lut_bf16,
                    out_slice,
                )
                .unwrap();
            }
            assert_eq!(chunked, full, "chunked mismatch for n={n}");
        }
    }

    #[test]
    fn rejects_overflow_and_excessive_output_allocations() {
        // Huge height must error cleanly (never infinite-loop binary search).
        assert!(smart_resize(1, usize::MAX, 1, 1, 1, 0, 1).is_err());

        // Factor overflow must error cleanly (never wrap to 0 and divide by 0).
        let mut p_overflow = default_video_params();
        p_overflow.patch_size = usize::MAX / 2;
        p_overflow.merge_size = 4;
        assert!(p_overflow.validate().is_err());

        // Extreme patch_size requesting >MAX_OUTPUT_BYTES must return Err, not abort.
        let mut p_oom = default_video_params();
        p_oom.patch_size = 65536;
        p_oom.merge_size = 2;
        p_oom.temporal_patch_size = 2;
        p_oom.min_image_tokens = 0;
        p_oom.max_image_tokens = 1;
        let (tn, th, tw) = (2usize, 1usize, 1usize);
        let tiny = vec![0u8; tn * th * tw * 3];
        let err = preprocess_video_bf16(&tiny, tn, th, tw, &p_oom).unwrap_err();
        assert!(
            err.contains("exceeds maximum allowed") || err.contains("overflow"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn chunked_gil_copy_splits_single_video_buffer_bit_exact() {
        assert_eq!(MAX_GIL_COPY_BYTES, 16 * 1024 * 1024);

        for (total, chunk) in [
            (0usize, 7usize),
            (5, 7),
            (7, 7),
            (14, 7),
            (17, 7),
            (100, 13),
        ] {
            let src: Vec<u8> = (0..total).map(|i| ((i * 37 + 11) % 251) as u8).collect();
            let mut dst = vec![0u8; total];
            let mut chunks_seen: Vec<(usize, usize)> = Vec::new();
            let mut yields = 0usize;
            let mut budget = GilCopyBudget::new(chunk);

            budget
                .copy_into::<&str>(
                    &mut dst,
                    false,
                    |off, out| {
                        assert!(out.len() <= chunk);
                        chunks_seen.push((off, out.len()));
                        out.copy_from_slice(&src[off..off + out.len()]);
                        Ok(())
                    },
                    || yields += 1,
                )
                .unwrap();

            assert_eq!(dst, src, "mismatch for total={total}, chunk={chunk}");
            let expected_chunks = total.div_ceil(chunk);
            assert_eq!(chunks_seen.len(), expected_chunks);
            assert_eq!(yields, expected_chunks.saturating_sub(1));
        }

        // Error inside a sub-chunk must short-circuit immediately without yielding again.
        let mut dst = vec![0u8; 25];
        let mut yields = 0usize;
        let mut budget = GilCopyBudget::new(8);
        let err = budget
            .copy_into(
                &mut dst,
                false,
                |off, out| {
                    if off == 8 {
                        return Err("boom at chunk 2");
                    }
                    out.fill(0xAA);
                    Ok(())
                },
                || yields += 1,
            )
            .unwrap_err();
        assert_eq!(err, "boom at chunk 2");
        assert_eq!(yields, 1);
    }

    #[test]
    fn chunked_gil_copy_bounds_multi_image_batch_across_boundaries() {
        // Simulate a heterogeneous multi-image batch (small images + oversized >budget images):
        // cumulative bytes copied between any two yields must never exceed `max_bytes`.
        let max_bytes = 16usize;
        let sizes = [5usize, 6, 7, 25, 4, 16, 3];
        let sources: Vec<Vec<u8>> = sizes
            .iter()
            .enumerate()
            .map(|(img_i, &sz)| {
                (0..sz)
                    .map(|j| ((img_i * 53 + j * 19 + 3) % 251) as u8)
                    .collect()
            })
            .collect();

        let mut budget = GilCopyBudget::new(max_bytes);
        let bytes_since_yield = std::cell::Cell::new(0usize);
        let mut max_continuous_bytes = 0usize;
        let mut yields = 0usize;
        let last_idx = sources.len() - 1;

        for (idx, src) in sources.iter().enumerate() {
            let mut dst = vec![0u8; src.len()];
            budget
                .copy_into::<&str>(
                    &mut dst,
                    idx < last_idx,
                    |off, out| {
                        out.copy_from_slice(&src[off..off + out.len()]);
                        let next = bytes_since_yield.get() + out.len();
                        bytes_since_yield.set(next);
                        max_continuous_bytes = max_continuous_bytes.max(next);
                        Ok(())
                    },
                    || {
                        yields += 1;
                        bytes_since_yield.set(0);
                    },
                )
                .unwrap();
            assert_eq!(dst, *src, "image {idx} copy mismatch");
        }

        let total_bytes: usize = sizes.iter().sum(); // 66 bytes -> ceil(66/16) - 1 = 4 yields
        assert!(max_continuous_bytes <= max_bytes);
        assert_eq!(yields, total_bytes.div_ceil(max_bytes) - 1);

        // Oversized upscale target must return Err rather than falling back to (28, 28):
        // (1, 10_000_000) with min_image_tokens=1e9 scales w to 2.8e9 > MAX_RESIZE_DIM (32-bit safe).
        let up_err = smart_resize(1, 1, 10_000_000, 1, 28, 1_000_000_000, usize::MAX);
        assert!(up_err.is_err(), "expected oversized upscale Err, got {up_err:?}");

        // Budget-valid aligned canvas exceeding MAX_RESIZE_DIM must also return Err
        // rather than silently downscaling to (28, 28).
        let aligned_err = smart_resize(2, 1, MAX_RESIZE_DIM, 2, 28, 1, 50_000_000);
        assert!(
            aligned_err.is_err(),
            "expected budget-valid >MAX_RESIZE_DIM Err, got {aligned_err:?}"
        );

        // Binary-search result exceeding MAX_RESIZE_DIM must return Err rather than
        // silently shrinking to a smaller canvas (HF returns (600M, 1200M)).
        let bsearch_err = smart_resize(2, 900_000_000, 1_000_000_000, 2, 600_000_000, 1, 2);
        assert!(
            bsearch_err.is_err(),
            "expected binary-search >MAX_RESIZE_DIM Err, got {bsearch_err:?}"
        );

        // Exact binary64 true-division rounding in binary search avoids f64
        // numerator precision loss on large products (> 2^53) AND matches
        // Python's `int / int` round-to-nearest-even semantics on both square
        // and rectangular extreme aspect-ratio cases.
        assert_eq!(
            smart_resize(2, 200_000_002, 200_000_002, 2, 100_000_000, 1, 2).unwrap(),
            (100_000_000, 100_000_000)
        );
        assert_eq!(
            smart_resize(2, 200_000_001, 400_000_000, 2, 100_000_000, 1, 4).unwrap(),
            (100_000_000, 200_000_000)
        );

        // Exact binary64 true division for upscale `min_pixels / raw_pixels`
        // (both large numerator and large denominator > 2^53) and temporal rounding.
        assert_eq!(
            smart_resize(2, 39, 39, 2, 100_000_001, 16, 8_000).unwrap(),
            (500_000_005, 500_000_005)
        );
        assert_eq!(
            smart_resize(2, 100_000_007, 100_000_007, 2, 200_000_000, 4, 9).unwrap(),
            (400_000_000, 400_000_000)
        );
        assert_eq!(
            py_truediv_u128(13_510_798_882_111_492u128, 9_007_199_254_740_995u128),
            1.5_f64
        );
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            smart_resize(
                13_510_798_882_111_492,
                56,
                56,
                9_007_199_254_740_995,
                28,
                1,
                4,
            )
            .unwrap(),
            (28, 28)
        );

        // Huge temporal_patch_size on a 1-frame clip repeats tail frames in O(1)
        // slice metadata without allocating `O(tps)` slice vectors.
        let mut p_tps = default_video_params();
        p_tps.patch_size = 1;
        p_tps.merge_size = 1;
        p_tps.temporal_patch_size = 1024;
        p_tps.do_resize = false;
        let single_px = vec![10u8, 20, 30];
        let (out_tps, geom_tps) = preprocess_video_bf16(&single_px, 1, 1, 1, &p_tps).unwrap();
        assert_eq!((geom_tps.grid_t, geom_tps.grid_h, geom_tps.grid_w), (1, 1, 1));
        assert_eq!(out_tps.len(), 3 * 1024);
        assert!(out_tps[..1024].iter().all(|&v| v == out_tps[0]));
    }
}
