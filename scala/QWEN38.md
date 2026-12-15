# Qwen3.8-27B SCALA

The audited checkpoint uses native Qwen3.5 computation: 48 GDN layers and 16 GQA
layers. SCALA uses the same shared engine, membership ledger, paged allocator,
Radix/COW/checkpoint hooks and READY/CONSUMED protocol as Qwen3 and Kimi.
Full attention uses main's quantization-aware arena allocator, including any
state-associated scale buffers. Kimi selective residency is unchanged.

Qwen3.8 alone uses six GDN arenas and two GQA arenas. With M native Mamba slots,
each GDN arena includes M+1 rows (active, cached and ping-pong checkpoint rows):
61,440 BF16 convolution bytes plus 3,145,728 FP32 temporal bytes per row.
Compared with two GDN arenas, the extra allocation is
`4 * (M+1) * 3,207,168 + 16` bytes including four extra control words.
At M=20 this is 269,402,128 bytes (0.250900 GiB); at M=25, 333,545,488 bytes
(0.310638 GiB). Canonical DRAM still holds every streamed logical layer.
Qwen3/Kimi arena counts are unchanged. SCALA sets CUDA_DEVICE_MAX_CONNECTIONS=32
before CUDA initialization; native SGLang retains 8. This is queue capacity,
not a claim about physical copy engines.
