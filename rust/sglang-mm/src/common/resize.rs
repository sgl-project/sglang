use super::par;

/// PIL's `PRECISION_BITS` for 8-bit images: weights quantized to i32.
const PIL_PRECISION_BITS: u32 = 32 - 8 - 2;

/// Resampling filters, bit-exact clones of PIL's kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    /// support 3.0 — PIL `LANCZOS`.
    Lanczos,
    /// support 2.0, a = -0.5 — PIL `BICUBIC`.
    Bicubic,
}

/// A resampler reproduced bit-exactly. Both share PIL's geometry, kernels and
/// per-pass u8 rounding, and differ only in how the weights are quantized.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resample {
    /// PIL `Image.resize`, i32 weights.
    Pil(Filter),
    /// ATen's uint8 antialias bicubic — torchvision `resize(antialias=True)` on
    /// a uint8 tensor. i16 weights, so it rounds unlike `Pil(Bicubic)`.
    AtenU8,
}

impl Resample {
    fn filter(self) -> Filter {
        match self {
            Resample::Pil(filter) => filter,
            Resample::AtenU8 => Filter::Bicubic,
        }
    }

    /// Fixed-point precision for one axis's already-normalized weights. ATen
    /// (`_compute_weights_precision`) takes the widest that stays inside i16.
    fn precision(self, weights: &[f64]) -> u32 {
        match self {
            Resample::Pil(_) => PIL_PRECISION_BITS,
            Resample::AtenU8 => {
                let wmax = weights.iter().fold(0.0f64, |m, w| m.max(w.abs()));
                (1..=PIL_PRECISION_BITS)
                    .take_while(|&p| (0.5 + wmax * (1u64 << p) as f64) < (1 << 15) as f64)
                    .last()
                    .unwrap_or(1)
            }
        }
    }
}

impl Filter {
    fn support(self) -> f64 {
        match self {
            Filter::Lanczos => 3.0,
            Filter::Bicubic => 2.0,
        }
    }

    fn eval(self, x: f64) -> f64 {
        match self {
            Filter::Lanczos => lanczos(x),
            Filter::Bicubic => bicubic(x),
        }
    }
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let x = x * std::f64::consts::PI;
    x.sin() / x
}

fn lanczos(x: f64) -> f64 {
    if (-3.0..3.0).contains(&x) {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

struct Coeffs {
    bounds: Vec<(usize, usize)>,
    kk: Vec<i32>,
    ksize: usize,
    prec: u32,
}

fn try_precompute_coeffs(
    in_size: usize,
    out_size: usize,
    resample: Resample,
    max_bytes: usize,
) -> Result<Coeffs, String> {
    if in_size == 0 || out_size == 0 {
        return Err(format!(
            "resize: dimensions must be positive, got ({in_size} -> {out_size})"
        ));
    }
    let filter = resample.filter();
    let scale = in_size as f64 / out_size as f64;
    let filterscale = if scale < 1.0 { 1.0 } else { scale };
    let support = filter.support() * filterscale;
    if !support.is_finite() || support > (usize::MAX as f64 / 4.0) {
        return Err(format!(
            "resize: filter support overflow for ({in_size} -> {out_size})"
        ));
    }
    let ksize = (support.ceil() as usize)
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| format!("resize: kernel size overflow for ({in_size} -> {out_size})"))?;
    let table_elems = out_size
        .checked_mul(ksize)
        .ok_or_else(|| format!("resize: coefficient table overflow ({out_size} x {ksize})"))?;
    let kkf_bytes = table_elems
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| "resize: coefficient f64 table byte overflow".to_string())?;
    let kk_bytes = table_elems
        .checked_mul(std::mem::size_of::<i32>())
        .ok_or_else(|| "resize: coefficient i32 table byte overflow".to_string())?;
    let bounds_bytes = out_size
        .checked_mul(std::mem::size_of::<(usize, usize)>())
        .ok_or_else(|| "resize: bounds byte overflow".to_string())?;
    let peak_bytes = kkf_bytes
        .checked_add(kk_bytes)
        .and_then(|v| v.checked_add(bounds_bytes))
        .ok_or_else(|| "resize: coefficient peak byte overflow".to_string())?;
    if peak_bytes > max_bytes {
        return Err(format!(
            "resize: coefficient table ({peak_bytes} bytes for {in_size}->{out_size}) exceeds maximum allowed {max_bytes} bytes"
        ));
    }

    let ss = 1.0 / filterscale;
    let mut kkf = Vec::<f64>::new();
    kkf.try_reserve_exact(table_elems)
        .map_err(|e| format!("resize: failed to allocate kkf ({kkf_bytes} bytes): {e}"))?;
    kkf.resize(table_elems, 0.0);

    let mut bounds = Vec::<(usize, usize)>::new();
    bounds
        .try_reserve_exact(out_size)
        .map_err(|e| format!("resize: failed to allocate bounds ({bounds_bytes} bytes): {e}"))?;
    bounds.resize(out_size, (0usize, 0usize));

    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let mut xmin = (center - support + 0.5) as i64;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as i64;
        if xmax > in_size as i64 {
            xmax = in_size as i64;
        }
        let count = (xmax - xmin).max(0) as usize;
        let k = &mut kkf[xx * ksize..(xx + 1) * ksize];
        let mut ww = 0.0f64;
        for (x, kv) in k[..count].iter_mut().enumerate() {
            let w = filter.eval((x as f64 + xmin as f64 - center + 0.5) * ss);
            *kv = w;
            ww += w;
        }
        if ww != 0.0 {
            for kv in k[..count].iter_mut() {
                *kv /= ww;
            }
        }
        bounds[xx] = (xmin as usize, count);
    }

    let prec = resample.precision(&kkf);
    let factor = (1i64 << prec) as f64;
    let mut kk = Vec::<i32>::new();
    kk.try_reserve_exact(table_elems)
        .map_err(|e| format!("resize: failed to allocate kk ({kk_bytes} bytes): {e}"))?;
    kk.extend(kkf.iter().map(|&v| {
        if v < 0.0 {
            (-0.5 + v * factor) as i32
        } else {
            (0.5 + v * factor) as i32
        }
    }));
    Ok(Coeffs {
        bounds,
        kk,
        ksize,
        prec,
    })
}

fn precompute_coeffs(in_size: usize, out_size: usize, resample: Resample) -> Coeffs {
    try_precompute_coeffs(in_size, out_size, resample, usize::MAX)
        .expect("precompute_coeffs invalid dimensions")
}

#[inline]
fn clip8(v: i32, prec: u32) -> u8 {
    if v >= 1 << (prec + 8) {
        255
    } else if v <= 0 {
        0
    } else {
        (v >> prec) as u8
    }
}

#[inline]
fn resample_horizontal_row(src_row: &[u8], out_w: usize, c: &Coeffs, row: &mut [u8]) {
    for xx in 0..out_w {
        let (xmin, count) = c.bounds[xx];
        let k = &c.kk[xx * c.ksize..xx * c.ksize + count];
        let mut s = [1i32 << (c.prec - 1); 3];
        for (x, &coef) in k.iter().enumerate() {
            let p = (xmin + x) * 3;
            s[0] += src_row[p] as i32 * coef;
            s[1] += src_row[p + 1] as i32 * coef;
            s[2] += src_row[p + 2] as i32 * coef;
        }
        let o = xx * 3;
        row[o] = clip8(s[0], c.prec);
        row[o + 1] = clip8(s[1], c.prec);
        row[o + 2] = clip8(s[2], c.prec);
    }
}

#[inline]
fn resample_vertical_row(src: &[u8], w: usize, yy: usize, c: &Coeffs, row: &mut [u8]) {
    let (ymin, count) = c.bounds[yy];
    let k = &c.kk[yy * c.ksize..yy * c.ksize + count];
    for x in 0..w {
        let mut s = [1i32 << (c.prec - 1); 3];
        for (y, &coef) in k.iter().enumerate() {
            let p = ((ymin + y) * w + x) * 3;
            s[0] += src[p] as i32 * coef;
            s[1] += src[p + 1] as i32 * coef;
            s[2] += src[p + 2] as i32 * coef;
        }
        let o = x * 3;
        row[o] = clip8(s[0], c.prec);
        row[o + 1] = clip8(s[1], c.prec);
        row[o + 2] = clip8(s[2], c.prec);
    }
}

fn try_alloc_zeroed_u8(len: usize, what: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|e| format!("resize: failed to allocate {len} bytes for {what}: {e}"))?;
    out.resize(len, 0);
    Ok(out)
}

fn try_resize_u8_buf(buf: &mut Vec<u8>, len: usize, what: &str) -> Result<(), String> {
    buf.clear();
    if buf.capacity() < len {
        buf.try_reserve_exact(len)
            .map_err(|e| format!("resize: failed to reserve {len} bytes for {what}: {e}"))?;
    }
    buf.resize(len, 0);
    Ok(())
}

fn try_resample_horizontal(
    src: &[u8],
    h: usize,
    w: usize,
    out_w: usize,
    c: &Coeffs,
) -> Result<Vec<u8>, String> {
    let out_bytes = h
        .checked_mul(out_w)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| "resize: horizontal output byte size overflow".to_string())?;
    let mut out = try_alloc_zeroed_u8(out_bytes, "horizontal resize buffer")?;
    par::for_chunks_mut(&mut out, out_w * 3, |y, row| {
        let src_row = &src[y * w * 3..(y + 1) * w * 3];
        resample_horizontal_row(src_row, out_w, c, row);
    });
    Ok(out)
}

fn resample_horizontal(src: &[u8], h: usize, w: usize, out_w: usize, c: &Coeffs) -> Vec<u8> {
    try_resample_horizontal(src, h, w, out_w, c).expect("resize: horizontal allocation failed")
}

fn try_resample_horizontal_seq(
    src: &[u8],
    h: usize,
    w: usize,
    out_w: usize,
    c: &Coeffs,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let out_bytes = h
        .checked_mul(out_w)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| "resize: horizontal output byte size overflow".to_string())?;
    try_resize_u8_buf(out, out_bytes, "horizontal resize buffer")?;
    for (y, row) in out.chunks_mut(out_w * 3).enumerate() {
        let src_row = &src[y * w * 3..(y + 1) * w * 3];
        resample_horizontal_row(src_row, out_w, c, row);
    }
    Ok(())
}

fn try_resample_vertical(
    src: &[u8],
    w: usize,
    out_h: usize,
    c: &Coeffs,
) -> Result<Vec<u8>, String> {
    let out_bytes = out_h
        .checked_mul(w)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| "resize: vertical output byte size overflow".to_string())?;
    let mut out = try_alloc_zeroed_u8(out_bytes, "vertical resize buffer")?;
    par::for_chunks_mut(&mut out, w * 3, |yy, row| {
        resample_vertical_row(src, w, yy, c, row);
    });
    Ok(out)
}

fn resample_vertical(src: &[u8], w: usize, out_h: usize, c: &Coeffs) -> Vec<u8> {
    try_resample_vertical(src, w, out_h, c).expect("resize: vertical allocation failed")
}

fn try_resample_vertical_seq(
    src: &[u8],
    w: usize,
    out_h: usize,
    c: &Coeffs,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let out_bytes = out_h
        .checked_mul(w)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| "resize: vertical output byte size overflow".to_string())?;
    try_resize_u8_buf(out, out_bytes, "vertical resize buffer")?;
    for (yy, row) in out.chunks_mut(w * 3).enumerate() {
        resample_vertical_row(src, w, yy, c, row);
    }
    Ok(())
}

/// Precomputed separable resize plan for resizing many same-shaped HWC RGB
/// frames (e.g. a decoded video batch) without recomputing filter coefficients
/// per frame or spawning nested Rayon tasks inside an outer per-frame fan-out.
pub struct PreparedRgbResize {
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    h_coeffs: Option<Coeffs>,
    v_coeffs: Option<Coeffs>,
}

impl PreparedRgbResize {
    pub fn new(in_h: usize, in_w: usize, out_h: usize, out_w: usize, resample: Resample) -> Self {
        Self::try_new(in_h, in_w, out_h, out_w, resample, usize::MAX)
            .expect("PreparedRgbResize::new: invalid dimensions or allocation failed")
    }

    /// Fallible, memory-bounded constructor rejecting extreme aspect-ratio
    /// filter tables or intermediate frame scratch buffers exceeding `max_bytes`.
    pub fn try_new(
        in_h: usize,
        in_w: usize,
        out_h: usize,
        out_w: usize,
        resample: Resample,
        max_bytes: usize,
    ) -> Result<Self, String> {
        if in_h == 0 || in_w == 0 || out_h == 0 || out_w == 0 {
            return Err(format!(
                "resize: dimensions must be positive, got ({in_h}x{in_w} -> {out_h}x{out_w})"
            ));
        }
        if out_w != in_w && out_h != in_h {
            let tmp_bytes = in_h
                .checked_mul(out_w)
                .and_then(|v| v.checked_mul(3))
                .ok_or_else(|| "resize: intermediate buffer size overflow".to_string())?;
            if tmp_bytes > max_bytes {
                return Err(format!(
                    "resize: intermediate buffer ({tmp_bytes} bytes for {in_h}x{out_w}) exceeds maximum allowed {max_bytes} bytes"
                ));
            }
        }
        let dst_bytes = out_h
            .checked_mul(out_w)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| "resize: destination buffer size overflow".to_string())?;
        if dst_bytes > max_bytes {
            return Err(format!(
                "resize: destination buffer ({dst_bytes} bytes for {out_h}x{out_w}) exceeds maximum allowed {max_bytes} bytes"
            ));
        }
        let h_coeffs = if out_w != in_w {
            Some(try_precompute_coeffs(in_w, out_w, resample, max_bytes)?)
        } else {
            None
        };
        let v_coeffs = if out_h != in_h {
            Some(try_precompute_coeffs(in_h, out_h, resample, max_bytes)?)
        } else {
            None
        };
        Ok(Self {
            in_h,
            in_w,
            out_h,
            out_w,
            h_coeffs,
            v_coeffs,
        })
    }

    #[inline]
    pub fn is_noop(&self) -> bool {
        self.h_coeffs.is_none() && self.v_coeffs.is_none()
    }

    /// Fallible sequential resize of one HWC RGB frame into `dst`, reusing
    /// `scratch` and `dst` capacity across frames without infallible allocation.
    pub fn try_resize_frame_into(
        &self,
        src: &[u8],
        scratch: &mut Vec<u8>,
        dst: &mut Vec<u8>,
    ) -> Result<(), String> {
        let expected_in = self
            .in_h
            .checked_mul(self.in_w)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| "try_resize_frame_into: input byte size overflow".to_string())?;
        if src.len() != expected_in {
            return Err(format!(
                "try_resize_frame_into: expected {expected_in} bytes for {}x{} RGB frame, got {}",
                self.in_h,
                self.in_w,
                src.len()
            ));
        }
        match (&self.h_coeffs, &self.v_coeffs) {
            (Some(hc), Some(vc)) => {
                try_resample_horizontal_seq(src, self.in_h, self.in_w, self.out_w, hc, scratch)?;
                try_resample_vertical_seq(scratch, self.out_w, self.out_h, vc, dst)?;
            }
            (Some(hc), None) => {
                try_resample_horizontal_seq(src, self.in_h, self.in_w, self.out_w, hc, dst)?;
            }
            (None, Some(vc)) => {
                try_resample_vertical_seq(src, self.in_w, self.out_h, vc, dst)?;
            }
            (None, None) => {
                try_resize_u8_buf(dst, src.len(), "noop frame copy")?;
                dst.copy_from_slice(src);
            }
        }
        Ok(())
    }

    /// Resize one HWC RGB frame sequentially into `dst`, reusing `scratch`
    /// across frames on the same worker thread. Bit-exact with [`resize_rgb`].
    pub fn resize_frame_into(&self, src: &[u8], scratch: &mut Vec<u8>, dst: &mut Vec<u8>) {
        self.try_resize_frame_into(src, scratch, dst)
            .expect("resize_frame_into failed");
    }

    /// Fallible row-parallel resize of one HWC RGB frame across the crate pool
    /// (avoids infallible `Vec` allocation on scratch/output buffers).
    pub fn try_resize_frame_par(&self, src: &[u8]) -> Result<Vec<u8>, String> {
        let expected_in = self
            .in_h
            .checked_mul(self.in_w)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| "try_resize_frame_par: input byte size overflow".to_string())?;
        if src.len() != expected_in {
            return Err(format!(
                "try_resize_frame_par: expected {expected_in} bytes for {}x{} RGB frame, got {}",
                self.in_h,
                self.in_w,
                src.len()
            ));
        }
        par::in_pool(move || match (&self.h_coeffs, &self.v_coeffs) {
            (Some(hc), Some(vc)) => {
                let tmp = try_resample_horizontal(src, self.in_h, self.in_w, self.out_w, hc)?;
                try_resample_vertical(&tmp, self.out_w, self.out_h, vc)
            }
            (Some(hc), None) => try_resample_horizontal(src, self.in_h, self.in_w, self.out_w, hc),
            (None, Some(vc)) => try_resample_vertical(src, self.in_w, self.out_h, vc),
            (None, None) => {
                let mut out = try_alloc_zeroed_u8(src.len(), "noop frame copy")?;
                out.copy_from_slice(src);
                Ok(out)
            }
        })
    }

    /// Resize one HWC RGB frame with row-level parallelism across the crate
    /// pool (useful for single-image or very short clips where outer frame
    /// parallelism has fewer tasks than worker threads).
    pub fn resize_frame_par(&self, src: &[u8]) -> Vec<u8> {
        self.try_resize_frame_par(src)
            .expect("resize_frame_par failed")
    }
}

/// Separable resize of a flat HWC RGB buffer, bit-exact against `resample`.
///
/// Enters the fan-out pool once for both passes; the per-row `for_chunks_mut`
/// calls inside then reuse that entry rather than injecting a job per pass.
pub fn resize_rgb(
    src: &[u8],
    h: usize,
    w: usize,
    out_h: usize,
    out_w: usize,
    resample: Resample,
) -> Vec<u8> {
    par::in_pool(move || resize_passes(src, h, w, out_h, out_w, resample))
}

fn resize_passes(
    src: &[u8],
    h: usize,
    w: usize,
    out_h: usize,
    out_w: usize,
    resample: Resample,
) -> Vec<u8> {
    if out_h == 0 || out_w == 0 {
        return Vec::new();
    }
    if h == 0 || w == 0 {
        let out_bytes = out_h
            .checked_mul(out_w)
            .and_then(|v| v.checked_mul(3))
            .expect("resize_rgb: output byte size overflow");
        return try_alloc_zeroed_u8(out_bytes, "zero-input resize output")
            .expect("resize_rgb: zero-input output allocation failed");
    }
    // Per-axis coefficients — and, under `AtenU8`, a per-axis precision.
    let coeffs = |in_size, out_size| precompute_coeffs(in_size, out_size, resample);
    match (out_w != w, out_h != h) {
        (true, true) => {
            let tmp = resample_horizontal(src, h, w, out_w, &coeffs(w, out_w));
            resample_vertical(&tmp, out_w, out_h, &coeffs(h, out_h))
        }
        (true, false) => resample_horizontal(src, h, w, out_w, &coeffs(w, out_w)),
        (false, true) => resample_vertical(src, w, out_h, &coeffs(h, out_h)),
        (false, false) => src.to_vec(),
    }
}

pub fn resize_lanczos_rgb(src: &[u8], h: usize, w: usize, out_h: usize, out_w: usize) -> Vec<u8> {
    resize_rgb(src, h, w, out_h, out_w, Resample::Pil(Filter::Lanczos))
}

pub fn scaled_dims(w: usize, h: usize, frac: Option<f64>, cap: Option<i64>) -> (usize, usize) {
    let Some(frac) = frac else {
        return (w, h);
    };
    let long_edge = w.max(h);
    if long_edge == 0 {
        return (w, h);
    }
    let mut target = long_edge as f64 * frac;
    if let Some(cap) = cap {
        let effective_cap = cap.max(long_edge as i64);
        target = target.min(effective_cap as f64);
    }
    let ratio = target / long_edge as f64;
    if ratio == 1.0 {
        return (w, h);
    }
    let scale = |v: usize| ((v as f64 * ratio + 0.5).floor() as i64).max(1) as usize;
    (scale(w), scale(h))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_resize_matches_resize_rgb_and_par_helpers() {
        let (h, w, out_h, out_w) = (45usize, 73usize, 29usize, 51usize);
        let src: Vec<u8> = (0..h * w * 3)
            .map(|i| ((i * 37 + 13) % 256) as u8)
            .collect();

        for resample in [
            Resample::AtenU8,
            Resample::Pil(Filter::Bicubic),
            Resample::Pil(Filter::Lanczos),
        ] {
            let expected = resize_rgb(&src, h, w, out_h, out_w, resample);
            let plan = PreparedRgbResize::new(h, w, out_h, out_w, resample);
            assert!(!plan.is_noop());

            let mut scratch = Vec::new();
            let mut dst = Vec::new();
            plan.resize_frame_into(&src, &mut scratch, &mut dst);
            assert_eq!(dst, expected);

            let par_dst = plan.resize_frame_par(&src);
            assert_eq!(par_dst, expected);
        }

        let noop = PreparedRgbResize::new(h, w, h, w, Resample::AtenU8);
        assert!(noop.is_noop());
        let mut scratch = Vec::new();
        let mut dst = Vec::new();
        noop.resize_frame_into(&src, &mut scratch, &mut dst);
        assert_eq!(dst, src);
        assert_eq!(noop.resize_frame_par(&src), src);

        let mut buf = vec![0usize; 32];
        par::for_chunks_mut_init(
            &mut buf,
            4,
            || 10usize,
            |state, idx, chunk| {
                for (j, slot) in chunk.iter_mut().enumerate() {
                    *slot = *state + idx * 4 + j;
                }
            },
        );
        assert_eq!(buf, (10..42).collect::<Vec<_>>());

        let mut try_buf = vec![0usize; 32];
        par::try_for_chunks_mut_init(
            &mut try_buf,
            4,
            || 10usize,
            |state, idx, chunk| -> Result<(), &'static str> {
                for (j, slot) in chunk.iter_mut().enumerate() {
                    *slot = *state + idx * 4 + j;
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(try_buf, (10..42).collect::<Vec<_>>());
        assert_eq!(
            par::try_for_chunks_mut_init(
                &mut try_buf,
                4,
                || (),
                |_, idx, _| if idx == 2 { Err("chunk boom") } else { Ok(()) }
            ),
            Err("chunk boom")
        );

        let mut items: Vec<usize> = vec![1, 2, 3, 4];
        par::try_for_each_mut(&mut items, |x| -> Result<(), &'static str> {
            *x *= 2;
            Ok(())
        })
        .unwrap();
        assert_eq!(items, vec![2, 4, 6, 8]);

        let err = par::try_for_each_mut(&mut items, |x| -> Result<(), &'static str> {
            if *x == 6 {
                return Err("boom");
            }
            Ok(())
        });
        assert_eq!(err, Err("boom"));
    }

    #[test]
    fn prepared_resize_single_axis_matches_resize_rgb() {
        let (h, w) = (45usize, 73usize);
        let src: Vec<u8> = (0..h * w * 3)
            .map(|i| ((i * 29 + 17) % 256) as u8)
            .collect();

        for resample in [
            Resample::AtenU8,
            Resample::Pil(Filter::Bicubic),
            Resample::Pil(Filter::Lanczos),
        ] {
            // Width-only resize: (Some(hc), None)
            let expected_w = resize_rgb(&src, h, w, h, 51, resample);
            let plan_w = PreparedRgbResize::new(h, w, h, 51, resample);
            assert!(!plan_w.is_noop());
            let mut scratch = Vec::new();
            let mut dst = Vec::new();
            plan_w.resize_frame_into(&src, &mut scratch, &mut dst);
            assert_eq!(dst, expected_w);
            assert_eq!(plan_w.resize_frame_par(&src), expected_w);

            // Height-only resize: (None, Some(vc))
            let expected_h = resize_rgb(&src, h, w, 29, w, resample);
            let plan_h = PreparedRgbResize::new(h, w, 29, w, resample);
            assert!(!plan_h.is_noop());
            plan_h.resize_frame_into(&src, &mut scratch, &mut dst);
            assert_eq!(dst, expected_h);
            assert_eq!(plan_h.resize_frame_par(&src), expected_h);
        }

        // Preserve base resize_rgb zero-dimension non-panicking behavior while try_new rejects 0 dims.
        assert_eq!(
            resize_rgb(&[], 0, 8, 0, 4, Resample::AtenU8),
            Vec::<u8>::new()
        );
        assert_eq!(
            resize_rgb(&[], 0, 8, 4, 8, Resample::AtenU8),
            vec![0u8; 4 * 8 * 3]
        );
        assert!(PreparedRgbResize::try_new(0, 8, 4, 8, Resample::AtenU8, 1024 * 1024).is_err());
    }

    #[test]
    fn prepared_resize_try_new_rejects_excessive_coeff_and_scratch_allocations() {
        let cap = 256 * 1024 * 1024;
        // Extreme aspect-ratio horizontal downscale (30M -> 28 needs ~1,373.29 MiB coeffs,
        // exceeding 256 MiB while fitting in 32-bit usize without wrapping).
        let err = PreparedRgbResize::try_new(1, 30_000_000, 28, 28, Resample::AtenU8, cap)
            .err()
            .expect("expected excessive coeff table rejection");
        assert!(
            err.contains("exceeds maximum allowed") || err.contains("overflow"),
            "unexpected: {err}"
        );

        // Intermediate-only over-budget case: 200x1 -> 10x100 with 16 KiB cap.
        // dst = 3,000 B (<=16 KiB), h_coeffs = 7,600 B (<=16 KiB), v_coeffs = 9,880 B (<=16 KiB),
        // while intermediate tmp = 200 * 100 * 3 = 60,000 B (>16 KiB).
        let err2 = PreparedRgbResize::try_new(200, 1, 10, 100, Resample::AtenU8, 16 * 1024)
            .err()
            .expect("expected excessive intermediate scratch rejection");
        assert!(
            err2.contains("intermediate buffer") && err2.contains("exceeds maximum allowed"),
            "unexpected: {err2}"
        );
        assert!(
            PreparedRgbResize::try_new(200, 1, 10, 100, Resample::AtenU8, 64 * 1024).is_ok(),
            "relaxed budget control should succeed"
        );

        // Same-size (noop) frame exceeding max_bytes must also be rejected (100x100x3 = 30,000 B).
        let err3 = PreparedRgbResize::try_new(100, 100, 100, 100, Resample::AtenU8, 16 * 1024)
            .err()
            .expect("expected noop over-budget rejection");
        assert!(
            err3.contains("destination buffer") && err3.contains("exceeds maximum allowed"),
            "unexpected: {err3}"
        );
        assert!(
            PreparedRgbResize::try_new(100, 100, 100, 100, Resample::AtenU8, 30_000).is_ok(),
            "exact-budget noop control should succeed"
        );
    }

    #[test]
    fn aten_u8_precision_allows_22_bits_matching_aten() {
        // 28x4200 -> 1x28 with img[:, :1125] = 1: ATen selects precision=22
        // (horizontal sum 2_097_157 -> 1 at x=7), whereas capping at 21 yields 0.
        let (h, w) = (28usize, 4200usize);
        let mut src = vec![0u8; h * w * 3];
        for y in 0..h {
            for x in 0..1125 {
                let off = (y * w + x) * 3;
                src[off] = 1;
                src[off + 1] = 1;
                src[off + 2] = 1;
            }
        }
        let out = resize_rgb(&src, h, w, 1, 28, Resample::AtenU8);
        assert_eq!(&out[7 * 3..7 * 3 + 3], &[1, 1, 1]);

        let plan =
            PreparedRgbResize::try_new(h, w, 1, 28, Resample::AtenU8, 64 * 1024 * 1024).unwrap();
        let mut scratch = Vec::new();
        let mut dst = Vec::new();
        plan.try_resize_frame_into(&src, &mut scratch, &mut dst)
            .unwrap();
        assert_eq!(dst, out);
        assert_eq!(plan.try_resize_frame_par(&src).unwrap(), out);
    }
}
