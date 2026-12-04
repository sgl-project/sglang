//! sglang-mm: Rust-accelerated image preprocessing for SGLang's Python
//! processors, as the PyO3 extension `sglang.srt.rust_extensions._multimodal`
//! (feature `python`). The default build has no pyo3, for the native tests.

pub mod common;
pub mod dsv41;
pub mod inkling;

#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
#[pymodule]
fn _multimodal(m: &Bound<'_, PyModule>) -> PyResult<()> {
    common::register(m)?;
    inkling::register(m)?;
    dsv41::register(m)?;
    Ok(())
}
