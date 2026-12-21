# attention / minimax_m31 / fp8 / draft_prefix_gqa16_d128

FlyDSL `gfx950` Stage 1 sliding-window prefix attention kernel for MiniMax-M3.1 DSpark draft verification (`attention.minimax_m31.fp8.draft_prefix_gqa16_d128`).

- **Shape / Dtypes**: `Q` `[bs * l_ext, 16, 128]` `bf16` (`l_ext` in `{3, 7}`, `l_pad` in `{4, 8}`), `K`/`V` paged cache `float8_e4m3fn` (`D=128`, 1 KV head, GQA16), `sliding_window_size=4095`.
- **Schedule**: 4 waves/CTA (2 query rows per wave, 256 threads), double-buffered 16 KiB K/V LDS with swizzled K bank layout, `mfma_f32_16x16x32_bf16`, exact binary-tree softmax reduction and split-KV `att_out`/`att_lse` outputs compatible with SGLang's Stage 2 combine.
- **Reference**: `reference.py` (`reference_draft_prefix_stage1`).
- **Unit tests**: `pytest test/unit/test_ops.py`.
