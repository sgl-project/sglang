# sgl-kernel Metal kernels

Custom Apple Metal kernels for the MLX backend on Apple Silicon. Shader sources (`*.metal`) and C++ host / nanobind sources (`*.cpp`) in this directory are compiled by [`sgl-kernel/setup_metal.py`](../../setup_metal.py) into the native Metal extension and the `_metal.metallib` archive, then exposed through public Python wrappers in [`python/sgl_kernel/metal.py`](../../python/sgl_kernel/metal.py).

## Kernels

| Kernel | Description | Tested on |
| --- | --- | --- |
| `rope_pool_fused` | Fused NeoX RoPE for Q/K plus K/V scatter into the MLX KV pool. | Apple Silicon / MLX |
| `paged_decode_attn` | 1-pass and 2-pass Split-KV paged GQA decode attention over `MlxAttentionKVPool` (`head_dim` 64/128/256, fp16/bf16/fp32, optional `sinks`), plus `paged_decode_attn_write_kv` with fused K/V pool scatter. | Apple M5 Pro (48 GB) / macOS 27.2.1 / MLX 0.32.4 |
| `paged_decode_attn_quant` | 1-pass and 2-pass Split-KV paged GQA decode attention with in-register 8-bit/4-bit (`group_size=64`) affine dequantization compatible with `mx.dequantize` / `mx.quantized_matmul` (`head_dim` 64/128/256, fp16/bf16/fp32, optional `sinks`), plus `paged_decode_attn_quant_write_kv` with SIMD-group fused quantized K/V pool scatter. | Apple M5 Pro (48 GB) / macOS 27.2.1 / MLX 0.32.4 |

## Adding a new Metal kernel

1. Add the shader under `csrc/metal/<kernel>.metal`.
2. Add the C++ host / nanobind binding under `csrc/metal/<kernel>.cpp`, exporting the native entry point for the wrapper in [`python/sgl_kernel/metal.py`](../../python/sgl_kernel/metal.py).
3. Append both files to `metal_shader_sources` and `cxx_sources` in [`sgl-kernel/setup_metal.py`](../../setup_metal.py).
4. Add a Python wrapper in [`python/sgl_kernel/metal.py`](../../python/sgl_kernel/metal.py) that validates input shapes/dtypes and invokes the native AOT entry point without forcing MLX evaluation.
5. Add a test under [`sgl-kernel/tests/`](../../tests) and update the **Kernels** table above with a short description and the hardware / OS / MLX version the kernel was validated on.
