# sglang-mm

Rust-accelerated image preprocessing for SGLang's Python processors. Fused
image decode, resize, patchify, and content hash — all parallel and
GIL-released.

The PyO3 extension `sglang.srt.rust_extensions._multimodal` (features
`python,parallel`, requested by the wheel build) is built via setuptools-rust
when installing sglang. The default build enables neither feature, so
`cargo test` runs the pure-Rust core without pyo3 or rayon.

## Architecture

```
src/
├── lib.rs                    # module root; PyO3 module (_multimodal) feature-gated
├── common/
│   ├── mod.rs                # thread pool, image decode, content hash, base64
│   ├── par.rs                # the only fan-out seam (rayon, or inline)
│   └── resize.rs             # PIL-exact Lanczos + Bicubic resize
└── <model>/
    └── mod.rs                # model-specific processor (inkling, dsv41)
```

Media fetch lives in the `sglang-media-fetch` crate, shared with
`sglang-server`.

## Python API

```python
from sglang.srt.rust_extensions._multimodal import common, inkling

# Common (model-agnostic)
common.resize_rgb(arr, out_w, out_h)
common.scaled_dims(w, h, rescale_frac, rescale_cap)
common.image_decode_rgb(bytes)          # -> (h, w, ndarray)
common.content_hash(bytes)              # -> u64 (blake3, truncated)
common.fetch_bytes(source)              # -> bytes (data:/base64/file/http)
common.base64_decode(str)               # -> bytes

# Model-specific
inkling.preprocess_images(list[bytes], ps, frac, cap)  # -> [(h, w, bits, hash), ...]
inkling.decode_patchify(bytes, ps, frac, cap)
inkling.decode_patchify_batch(list[bytes], ps, frac, cap)
inkling.patchify_rgb(arr, patch_size)
```

## Adding a new model

1. Create `src/<model_name>/mod.rs` with the model's preprocessing and its
   PyO3 bindings in a `register()` function. Fan out through `common::par`,
   never rayon directly (see Design notes).

2. Wire up in `src/lib.rs`: `pub mod my_model;` and `my_model::register(m)?;`.

3. Add Python processor class that calls
   `from sglang.srt.rust_extensions._multimodal import my_model`.

## Design notes

- All fan-out goes through `common::par`, so whether this crate owns threads is
  decided by the `parallel` feature alone. With it on: CPU pool capped at
  `min(8, cores)` (override `SGLANG_MM_RS_THREADS`). With it off: no rayon, no threads,
  everything inline. Output is bit-identical either way — the fan-outs
  are order-preserving maps and writes into disjoint slices, never reductions.
  Note that sizing a pool to 1 is *not* the same as off: `install` blocks the
  caller and would serialize every concurrent request in the process.
- PNG decode is bit-exact vs PIL; JPEG may differ by ±1 LSB. WebP/GIF/BMP also
  decode (GIF: first frame); their parity is not bit-audited. Samples deeper
  than 8 bits are rejected rather than rescaled (PIL clips instead).
- Lanczos and Bicubic resize are bit-exact clones of PIL's fixed-point
  implementations.
- `common::content_hash_u64` is blake3, *not* Python's SHA-256
  `mm_utils.data_hash`. Hashes are consistent within one path only.

## Build

Automatically built when installing sglang:
```bash
pip install -e "python"
```

Or standalone for development (the PyO3 bindings are behind a non-default
feature — see `[features]` in `Cargo.toml` for why):
```bash
cd rust/sglang-mm
pip install maturin
maturin develop --release --features python
```

## Test

```bash
cd rust/sglang-mm
cargo test -p sglang-mm -p sglang-media-fetch  # pure-Rust unit tests (CI: pr-test-rust-exts)
python tests/generate_golden.py   # regenerate fixtures
pytest tests/test_golden.py       # regression tests
python bench/bench_parity.py      # parity + benchmark
```
