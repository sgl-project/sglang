pub mod fetch;
pub mod par;
pub mod resize;
pub mod token_layout;
pub mod transforms;

#[cfg(feature = "parallel")]
use std::sync::OnceLock;

/// CPU pool: decode, resize, patchify, hash. Sized to cores (capped at 8)
/// because the work is compute-bound — never run blocking I/O on it, or one
/// request's remote fetches stall every other request's preprocessing.
///
/// Only exists under the `parallel` feature; reach it through [`par`], never
/// directly, so the rayon-less build stays compiling.
#[cfg(feature = "parallel")]
pub fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = pool_threads_override(|key| std::env::var(key).ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(8, |c| c.get().min(8)));
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("sgl-mm-{i}"))
            .build()
            .expect("failed to build rayon pool")
    })
}

/// `SGLANG_MM_RS_THREADS`; anything but a positive integer leaves the default.
#[cfg(feature = "parallel")]
fn pool_threads_override(var: impl Fn(&str) -> Option<String>) -> Option<usize> {
    var("SGLANG_MM_RS_THREADS")
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
}

/// Content hash for cache/dedup identity: blake3 truncated to its first 8
/// bytes, big-endian. Deliberately *not* Python's `mm_utils.data_hash` (which
/// is SHA-256 truncated the same way) — hashes are consistent within a path,
/// never comparable across the Rust and Python paths.
pub fn content_hash_u64(data: &[u8]) -> u64 {
    let digest = blake3::hash(data);
    u64::from_be_bytes(digest.as_bytes()[..8].try_into().unwrap())
}

pub fn decode_rgb(data: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
    use image::ColorType;

    let img = image::load_from_memory(data).map_err(|e| format!("image decode: {e}"))?;
    // >8-bit samples: PIL clips to 255 where `to_rgb8` would rescale. Refuse
    // rather than silently diverge from the Python (PIL) pipeline.
    if !matches!(
        img.color(),
        ColorType::L8 | ColorType::La8 | ColorType::Rgb8 | ColorType::Rgba8
    ) {
        return Err(format!("image decode: unsupported color {:?}", img.color()));
    }
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    Ok((rgb.into_raw(), h as usize, w as usize))
}

pub fn decode_rescale(
    data: &[u8],
    rescale_frac: Option<f64>,
    rescale_cap: Option<i64>,
) -> Result<(Vec<u8>, usize, usize), String> {
    resize::validate_rescale(rescale_frac, rescale_cap)?;
    let (rgb, h, w) = decode_rgb(data)?;
    let (tw, th) = resize::scaled_dims(w, h, rescale_frac, rescale_cap);
    if (tw, th) == (w, h) {
        return Ok((rgb, h, w));
    }
    Ok((resize::resize_lanczos_rgb(&rgb, h, w, th, tw), th, tw))
}

// --- Python bindings (feature-gated: absent from the pure-Rust rlib) ---

#[cfg(feature = "python")]
mod python {
    use numpy::{IntoPyArray, PyArray1, PyReadonlyArray3, PyUntypedArrayMethods};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::PyBytes;

    use super::{decode_rgb, resize};

    /// `resample` names the implementation to reproduce: `"pil_lanczos"` (the
    /// inkling default), `"pil_bicubic"`, or `"aten_u8"` (torchvision's uint8
    /// antialias bicubic). Exposed so the bit-exactness tests can cover each.
    #[pyfunction]
    #[pyo3(signature = (arr, out_w, out_h, resample="pil_lanczos"))]
    pub fn resize_rgb<'py>(
        py: Python<'py>,
        arr: PyReadonlyArray3<'py, u8>,
        out_w: usize,
        out_h: usize,
        resample: &str,
    ) -> PyResult<Bound<'py, PyArray1<u8>>> {
        if out_w == 0 || out_h == 0 {
            return Err(PyValueError::new_err("output size must be positive"));
        }
        let resample = match resample {
            "pil_lanczos" => resize::Resample::Pil(resize::Filter::Lanczos),
            "pil_bicubic" => resize::Resample::Pil(resize::Filter::Bicubic),
            "aten_u8" => resize::Resample::AtenU8,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown resample {other:?}; expected \"pil_lanczos\", \
                     \"pil_bicubic\" or \"aten_u8\""
                )));
            }
        };
        let shape = arr.shape();
        let (h, w, c) = (shape[0], shape[1], shape[2]);
        if c != 3 {
            return Err(PyValueError::new_err(format!(
                "expected HWC RGB array with 3 channels, got {c}"
            )));
        }
        let data = arr
            .as_slice()
            .map_err(|_| PyValueError::new_err("array must be C-contiguous"))?
            .to_vec();
        let out = py.detach(move || resize::resize_rgb(&data, h, w, out_h, out_w, resample));
        Ok(out.into_pyarray(py))
    }

    #[pyfunction]
    #[pyo3(signature = (w, h, rescale_frac=None, rescale_cap=None))]
    pub fn scaled_dims(
        w: usize,
        h: usize,
        rescale_frac: Option<f64>,
        rescale_cap: Option<i64>,
    ) -> (usize, usize) {
        resize::scaled_dims(w, h, rescale_frac, rescale_cap)
    }

    #[pyfunction]
    pub fn image_decode_rgb<'py>(
        py: Python<'py>,
        data: Vec<u8>,
    ) -> PyResult<(usize, usize, Bound<'py, PyArray1<u8>>)> {
        let (rgb, h, w) = py
            .detach(move || decode_rgb(&data))
            .map_err(PyValueError::new_err)?;
        Ok((h, w, rgb.into_pyarray(py)))
    }

    /// Named `content_hash`, not `data_hash`, so it is not mistaken for
    /// `sglang.srt.managers.mm_utils.data_hash` (SHA-256); this is blake3.
    #[pyfunction]
    pub fn content_hash(py: Python<'_>, data: Vec<u8>) -> u64 {
        py.detach(move || super::content_hash_u64(&data))
    }

    #[pyfunction]
    pub fn fetch_bytes<'py>(py: Python<'py>, source: String) -> PyResult<Bound<'py, PyBytes>> {
        let policy = super::fetch::python_media_policy(py)?;
        let data = py
            .detach(move || {
                super::fetch::fetch_with_policy(
                    &source,
                    &super::fetch::ByteBudget::new(crate::driver::DEFAULT_MAX_REQUEST_BYTES),
                    &policy,
                )
            })
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(PyBytes::new(py, &data))
    }

    #[pyfunction]
    pub fn base64_decode<'py>(
        py: Python<'py>,
        encoded: &str,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        use base64::Engine;
        let decoded = py
            .detach(|| {
                base64::engine::general_purpose::STANDARD
                    .decode(encoded)
                    .map_err(|e| format!("base64 decode error: {e}"))
            })
            .map_err(PyValueError::new_err)?;
        Ok(pyo3::types::PyBytes::new(py, &decoded))
    }

    pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
        let m = PyModule::new(parent.py(), "common")?;
        m.add_function(wrap_pyfunction!(resize_rgb, &m)?)?;
        m.add_function(wrap_pyfunction!(scaled_dims, &m)?)?;
        m.add_function(wrap_pyfunction!(image_decode_rgb, &m)?)?;
        m.add_function(wrap_pyfunction!(content_hash, &m)?)?;
        m.add_function(wrap_pyfunction!(fetch_bytes, &m)?)?;
        m.add_function(wrap_pyfunction!(base64_decode, &m)?)?;
        parent.add_submodule(&m)?;
        Ok(())
    }
}

#[cfg(feature = "python")]
pub use python::register;

#[cfg(test)]
mod tests {
    use super::{decode_rescale, decode_rgb, resize};
    use image::ImageFormat;

    fn encode(img: &image::DynamicImage, fmt: ImageFormat) -> Vec<u8> {
        let mut buf = std::io::Cursor::new(Vec::new());
        img.write_to(&mut buf, fmt).unwrap();
        buf.into_inner()
    }

    /// Formats the Python (PIL) path accepts must decode, not reject.
    #[test]
    fn decodes_webp_gif_bmp() {
        let img = image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(6, 4, |x, y| {
            image::Rgb([x as u8 * 40, y as u8 * 60, 7])
        }));
        for fmt in [ImageFormat::WebP, ImageFormat::Gif, ImageFormat::Bmp] {
            let (rgb, h, w) = decode_rgb(&encode(&img, fmt)).unwrap();
            assert_eq!((h, w), (4, 6), "{fmt:?}");
            assert_eq!(rgb.len(), 4 * 6 * 3, "{fmt:?}");
        }
    }

    /// Samples deeper than 8 bits stay rejected (PIL clips; we refuse).
    #[test]
    fn deep_png_rejected() {
        let img = image::DynamicImage::ImageRgb16(image::ImageBuffer::from_pixel(
            2,
            2,
            image::Rgb([65535u16, 0, 0]),
        ));
        let err = decode_rgb(&encode(&img, ImageFormat::Png)).err().unwrap();
        assert!(err.contains("unsupported color"), "{err}");
    }

    /// `_validate_image_rescale`: the Python Inkling processor raises on these settings.
    #[test]
    fn rescale_settings_are_validated_like_python() {
        for (frac, cap) in [
            (None, None),
            (Some(0.5), None),
            (Some(1.5), Some(1)),
            (Some(2.0), Some(2048)),
        ] {
            assert_eq!(
                resize::validate_rescale(frac, cap),
                Ok(()),
                "{frac:?} {cap:?}"
            );
        }
        for (frac, cap, want) in [
            (
                Some(0.0),
                None,
                "rescale_image_frac must be positive and finite or None, got 0.0",
            ),
            (
                Some(-1.5),
                None,
                "rescale_image_frac must be positive and finite or None, got -1.5",
            ),
            (
                Some(f64::NAN),
                None,
                "rescale_image_frac must be positive and finite or None, got nan",
            ),
            (
                Some(f64::INFINITY),
                None,
                "rescale_image_frac must be positive and finite or None, got inf",
            ),
            (
                Some(2.5),
                Some(0),
                "rescale_image_max_upscaled_long_edge must be positive or None, got 0",
            ),
            (
                Some(2.5),
                Some(-4),
                "rescale_image_max_upscaled_long_edge must be positive or None, got -4",
            ),
            (
                None,
                Some(2048),
                "rescale_image_max_upscaled_long_edge requires rescale_image_frac > 1, got None",
            ),
            (
                Some(1.0),
                Some(2048),
                "rescale_image_max_upscaled_long_edge requires rescale_image_frac > 1, got 1.0",
            ),
            (
                Some(0.5),
                Some(2048),
                "rescale_image_max_upscaled_long_edge requires rescale_image_frac > 1, got 0.5",
            ),
        ] {
            assert_eq!(
                resize::validate_rescale(frac, cap),
                Err(want.to_owned()),
                "{frac:?} {cap:?}"
            );
        }
    }

    /// Settings are checked before the image decodes, as `_encode_image_bytes` orders them.
    #[test]
    fn decode_rescale_validates_before_decoding() {
        for (frac, cap, want) in [
            (Some(0.0), None, "rescale_image_frac"),
            (None, Some(2048), "rescale_image_max_upscaled_long_edge"),
        ] {
            let err = decode_rescale(b"not an image", frac, cap).unwrap_err();
            assert!(err.contains(want), "{frac:?} {cap:?}: {err}");
        }
        let err = decode_rescale(b"not an image", Some(2.0), Some(2048)).unwrap_err();
        assert!(err.contains("image decode"), "{err}");
    }
}

#[cfg(all(test, feature = "parallel"))]
mod pool_tests {
    use super::pool_threads_override;

    fn read(vars: &[(&str, &str)]) -> Option<usize> {
        pool_threads_override(|key| {
            vars.iter()
                .find(|(name, _)| *name == key)
                .map(|(_, value)| value.to_string())
        })
    }

    #[test]
    fn sglang_name_sizes_the_pool() {
        assert_eq!(read(&[("SGLANG_MM_RS_THREADS", "3")]), Some(3));
        assert_eq!(read(&[]), None);
    }
}
