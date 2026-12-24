# 交接文档：7th Gen Xeon `MXFP4_W4A8_FP8` Fast Path

## 1. 背景与目标

当前分支已实现 `MXFP4_W4A8_INT8`（基于 AMX-INT8 `tdpbusd` + AVX-512 VNNI `vpdpbusd`），在 4th/5th/6th/7th Gen Xeon 上通用，相比 `MXFP4_W4A16`（AMX-BF16）已取得 **1.55x–4.20x** 加速。

面向 **7th Gen Xeon（具备 `amx_fp8` / `amx_avx512` / `avx10.2`）**，新增 `MXFP4_W4A8_FP8` fast path 可进一步解决 `W4A8_INT8` 的两个固有妥协：

1. **权重指数折叠 100% 无损（消除 tail re-rounding）**：
   - `W4A8_INT8` 受限于 int8 范围（最大 E2M1×2 为 `12`，`12 << 3 = 96 <= 127`），每通道仅能无损折叠 4 个指数档 `[e_max - 3, e_max]`，真实模型（如 `gpt-oss-20b`）有约 `0.0895%` 的尾部分组需要离线 re-rounding。
   - **FP8 E4M3** 具有 4-bit 指数（15 档正规指数 + 次正规数）和 3-bit 尾数（完全包含 E2M1 的 1-bit 尾数），可**精确无损**表示每通道跨度达 14 档的所有 MXFP4 分组，无需任何尾数重舍入。
2. **消除 `u8 × s8` 零点补偿 + 更高激活精度**：
   - FP8 是对称有符号浮点，无需像 INT8 那样为 `uint8` 激活追加 `128 * sum_q` 的 `int32` compensation，每行 packed 权重省去 4 字节（`packed_K = K >> 1`），且减少一次 `comp` 减法与访存。
   - 动态 per-token FP8 E4M3 激活量化对离群值/小值更友好，预期 `rel_l2` 误差显著低于 `W4A8_INT8`（当前 ~`0.022`）。
3. **保持 K 维不断裂的 AMX 2x 吞吐**：
   - AMX-FP8（`tdpfp8ps` / `TDPBF8PS` / `TDPHF8PS`）每 tile K 维 64 字节（VNNI4 布局，与 INT8 一致），直接 FP32 累加，理论算力为 AMX-BF16 的 **2x**，且不打断 K 维累加。

> 注：当前开发机 CPUID 已包含 `amx_fp8`、`amx_avx512`、`avx10.2`，可直接在本机开发与实测。

---

## 2. 技术设计要点

### 2.1 枚举与自动派发

- **C++ / Python 枚举**：
  - `python/sglang/kernels/aot/csrc/cpu/gemm.h`：`CPUQuantMethod::MXFP4_W4A8_FP8 = 6`
  - `python/sglang/srt/layers/amx_utils.py`：`CPUQuantMethod.MXFP4_W4A8_FP8 = 6`
  - `get_row_size(MXFP4_W4A8_FP8, K)` 返回 `K >> 1`（无 `int32_t` comp）
  - `get_act_elem_size(MXFP4_W4A8_FP8)` 返回 `1`
- **运行时 ISA 检测与回退**：
  - 编译选项：不能对整个 `.so` 无条件加 `-mamx-fp8`（否则在 4th/5th/6th Gen Xeon 上可能生成非法指令）；应将 AMX-FP8 kernel 放在独立编译单元（或 `__attribute__((target("amx-fp8,avx512vbmi")))`）并配合运行时 CPUID 检测（`__builtin_cpu_supports` / `cpu_has_amx_fp8_support()`）。
  - 派发优先级（在 `python/sglang/srt/layers/quantization/mxfp4.py` 的 `_get_cpu_mxfp4_quant_method()` 中）：
    1. `SGLANG_ENABLE_CPU_MXFP4_W4A8=0` → `MXFP4_W4A16`
    2. 检测到 `amx_fp8` 且支持 FP8 BRGEMM → `MXFP4_W4A8_FP8`（可预留环境变量控制强制 INT8 / FP8 以便 A/B 测试）
    3. 否则 → `MXFP4_W4A8_INT8`

### 2.2 离线权重 Prepack（`convert_mxfp4_weight_packed`）

复用统一入口 `torch.ops.sgl_kernel.convert_mxfp4_weight_packed(weight, scale, quant_method)`：

- **Per-channel 指数对齐**：
  - 对每个输出通道 `n`，扫描所有非零 group 的 E8M0 scale，取 `e_max`；设 `e_floor = max(0, e_max - 11)`（留出 E4M3 指数余量防止 E2M1=6.0 即 $1.5 \times 2^2$ 上溢到 E4M3 NaN `0x7F` / max `448`）。
  - 通道 scale：`ch_scale[n] = ldexpf(1.0f, e_floor - 127)`（按 E4M3 bias=7 调整后精确折算）。
  - 每组 32 元素存 1 字节 `exp_offset = (e_g - e_floor) << 3`（对齐到 E4M3 的 `[6:3]` 指数位，范围 `0..11 << 3`）。
- **权重打包格式**：
  - 与 `MXFP4_W4A8_INT8` 相同的 VNNI4 64 字节块 `[K/4, 16, 4]`（低 4-bit 放 `n=0..15`，高 4-bit 放 `n=16..31`），**去掉末尾 32 个 `int32` compensation**。

### 2.3 运行时解压（MXFP4 → FP8 E4M3 VNNI4）

利用 AVX-512 VBMI `vpermb`（与 `gemm_fp4.cpp` 中 `cvt_mxfp4_e2m1_int8_vnni4` 同构）：

1. 16 项常量 LUT `kMxfp4ToFp8E4M3Base`：将 4-bit E2M1 nibble 映射到基准 E4M3 字节（保留符号位和 1-bit 尾数，基准指数设为 `1..3`；`0` / `-0` 映射为 `0x00`）。
2. `vpermb` 查表得到 64 个 FP8 基准字节，同时用 `_mm512_test_epi8_mask(v, 0x7F)` 得到非零 mask。
3. `_mm512_mask_add_epi8(v, nz_mask, v, exp_offset_vec)`：仅对非零元素直接把 `(e_g - e_floor) << 3` 加到 E4M3 指数位，**单条指令完成反量化到 FP8 E4M3**（零元素保持 `0x00`）。
4. 写入 per-thread `B_tmp`（`uint8_t` / `at::Float8_e4m3fn`）。

> 边界检查：确保 `base_exp(E2M1=6.0) + max(e_g - e_floor) <= 15` 且不产生 `0x7F`/`0xFF`（E4M3 的唯一 NaN 编码，指数=15 且尾数=7；由于 E2M1 尾数仅有 `0b000` 和 `0b100`，即使指数=15 尾数最高也只是 `0b100` 即 `448`，永远不会碰到 `0b111` NaN！）。

### 2.4 激活量化与 GEMM / MoE 计算

- **激活量化（BF16 → FP8 E4M3）**：
  - Per-token 动态量化：`amax = max(|x[m, :]|)`，`As[m] = amax / 448.0f`，`Aq[m, k] = fp8_e4m3(x[m, k] / As[m])`。
  - 调研当前编译环境与 PyTorch 是否支持 AVX10.2 FP8 转换指令（如 `vcvtbf162fp8` / `vcvtne2ps2bf8`），否则用 AVX-512 FP32 位操作向量化实现。
- **Large-M（BRGEMM 路径）**：
  - 先检查当前 PyTorch (`2.15.0+cpu`) 的 `at::native::cpublas::brgemm` / oneDNN 是否已支持 `at::Float8_e4m3fn` 输入 + `float` 累加。
  - 若 `cpublas::brgemm` 尚未暴露 FP8 重载，可选：
    - 直接调用 oneDNN `brgemm_t`（带 `f8_e4m3`），或
    - 直接写 AMX-FP8 tile 微内核（`_tile_dpfp8ps` / `_tile_dpbf8ps`）。
- **Small-M（Decode 路径，`M <= 4`）**：
  - 需实测 AMX-FP8 tile 在 `M=1..4` 下的延迟 vs AVX-512 streaming（若无 FP8 向量点积指令，可评估 AMX-FP8 直接跑 `M=1..4` 或在 `M <= 4` 走 FP8→FP32/BF16 FMA 或回退 `W4A8_INT8` VNNI）。
- **与 `Workspace` 协同**：
  - 参考 `HANDOFF_CPU_WORKSPACE.md`，`B_tmp` 应直接接入复用 `Workspace`，避免 40+ 核下触发 glibc 32 MB `mmap` 阈值导致小 M 回归。

---

## 3. 涉及修改文件清单

- `python/sglang/kernels/aot/csrc/cpu/gemm.h`（枚举、`get_row_size`、`get_act_elem_size`、函数声明）
- `python/sglang/kernels/aot/csrc/cpu/gemm_fp4.cpp`（或独立 `gemm_fp4_fp8.cpp` 以隔离 `-mamx-fp8` 编译选项）
- `python/sglang/kernels/aot/csrc/cpu/moe.cpp`、`python/sglang/kernels/aot/csrc/cpu/moe_fp4.cpp`（MoE 缓冲与融合 Stage 1 + Stage 2）
- `python/sglang/kernels/aot/csrc/cpu/torch_extension_cpu.cpp`（导出 `mxfp4_w4a8_fp8_scaled_mm_cpu` 如需单独 GEMM 入口）
- `python/sglang/kernels/aot/csrc/cpu/CMakeLists.txt`（按编译器支持条件开启 `-mamx-fp8`）
- `python/sglang/srt/layers/amx_utils.py`、`python/sglang/srt/layers/quantization/mxfp4.py`（枚举与运行时派发）
- `test/registered/cpu/test_moe.py`、`test/registered/cpu/test_gemm.py`（单测与非 AMX-FP8 机器跳过/回退测试）

---

## 4. Benchmark 方式与基线数据

### 4.1 环境与构建

- 权重目录：`/home/mingfeima/models/gpt-oss-20b`（Layer 20 为 worst-case `span > 3`）
- Python 环境：`/home/mingfeima/.venv-cpu`（PyTorch `2.15.0+cpu`）
- 编译目录：`/home/mingfeima/.build-cpu`

```bash
# 重新编译
/home/mingfeima/.venv-cpu/bin/ninja -C /home/mingfeima/.build-cpu -j "$(nproc)"

# 单测
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
  PYTHONPATH="$PWD/python:$PWD/python/sglang/kernels/aot/python:/home/mingfeima/.build-cpu" \
  /home/mingfeima/.venv-cpu/bin/python -m pytest -q test/registered/cpu/test_moe.py test/registered/cpu/test_gemm.py
```

### 4.2 MoE Benchmark 脚本（40 线程，`gpt-oss-20b` Layer 20）

接入 `MXFP4_W4A8_FP8` 后，在下述脚本中新增 `run8_fp8` 与 `W4A16` / `W4A8_INT8` 同台对比延迟和 `rel_l2`：

```bash
OMP_NUM_THREADS=40 MKL_NUM_THREADS=40 taskset -c 0-39 \
  env PYTHONPATH="$PWD/python:$PWD/python/sglang/kernels/aot/python:/home/mingfeima/.build-cpu" \
  /home/mingfeima/.venv-cpu/bin/python - <<'EOF'
import json, struct, os, glob, time
import torch
import common_ops
from sglang.srt.layers.amx_utils import CPUQuantMethod

torch.set_num_threads(40)
torch.set_num_interop_threads(1)
ops = torch.ops.sgl_kernel

model_dir = "/home/mingfeima/models/gpt-oss-20b"
shards = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
tensors = {}
for s in shards:
    with open(s, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen
        for k, v in hdr.items():
            if k != "__metadata__":
                tensors[k] = (s, v, base)

def load_t(name):
    p, m, base = tensors[name]
    dt_map = {"U8": torch.uint8, "BF16": torch.bfloat16, "F32": torch.float32}
    with open(p, "rb") as f:
        f.seek(base + m["data_offsets"][0])
        buf = bytearray(f.read(m["data_offsets"][1] - m["data_offsets"][0]))
    return torch.frombuffer(buf, dtype=dt_map[m["dtype"]]).reshape(m["shape"]).contiguous()

lid = 20
w1_raw = load_t(f"model.layers.{lid}.mlp.experts.gate_up_proj_blocks").reshape(32, 5760, 1440).contiguous()
w1_sc  = load_t(f"model.layers.{lid}.mlp.experts.gate_up_proj_scales")
w1_b   = load_t(f"model.layers.{lid}.mlp.experts.gate_up_proj_bias").float()
w2_raw = load_t(f"model.layers.{lid}.mlp.experts.down_proj_blocks").reshape(32, 2880, 1440).contiguous()
w2_sc  = load_t(f"model.layers.{lid}.mlp.experts.down_proj_scales")
w2_b   = load_t(f"model.layers.{lid}.mlp.experts.down_proj_bias").float()

w1_p16, w1_s16, _ = ops.convert_mxfp4_weight_packed(w1_raw, w1_sc, CPUQuantMethod.MXFP4_W4A16)
w2_p16, w2_s16, _ = ops.convert_mxfp4_weight_packed(w2_raw, w2_sc, CPUQuantMethod.MXFP4_W4A16)
w1_p8, w1_cs, w1_sh = ops.convert_mxfp4_weight_packed(w1_raw, w1_sc, CPUQuantMethod.MXFP4_W4A8_INT8)
w2_p8, w2_cs, w2_sh = ops.convert_mxfp4_weight_packed(w2_raw, w2_sc, CPUQuantMethod.MXFP4_W4A8_INT8)

print(f"{'M':>5} | {'W4A16 (ms)':>10} | {'W4A8_INT8 (ms)':>14} | {'Speedup':>8} | {'rel_l2':>8}")
print("-" * 60)

torch.manual_seed(0)
for M in (1, 4, 16, 64, 256, 512, 1024, 2048, 4096):
    x = torch.randn(M, 2880, dtype=torch.bfloat16) * 0.2
    logits = torch.randn(M, 32)
    topk_w, topk_i = torch.topk(torch.softmax(logits, dim=-1), 4, dim=-1)
    topk_i = topk_i.to(torch.int32)

    def run16():
        return ops.fused_experts_cpu(
            x, w1_p16, w2_p16, topk_w, topk_i, False, CPUQuantMethod.MXFP4_W4A16,
            w1_s16, w2_s16, None, None, None, w1_b, w2_b, 1.702, 7.0, True, "swiglu"
        )
    def run8():
        return ops.fused_experts_cpu(
            x, w1_p8, w2_p8, topk_w, topk_i, False, CPUQuantMethod.MXFP4_W4A8_INT8,
            w1_cs, w2_cs, w1_sh, w2_sh, None, w1_b, w2_b, 1.702, 7.0, True, "swiglu"
        )

    out16 = run16()
    out8 = run8()
    rel_l2 = (out8.float() - out16.float()).norm() / out16.float().norm()

    iters = 20 if M <= 16 else (10 if M <= 256 else (6 if M <= 1024 else 4))
    for _ in range(2):
        run16(); run8()
    t0 = time.perf_counter()
    for _ in range(iters):
        run16()
    t16 = (time.perf_counter() - t0) * 1000 / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        run8()
    t8 = (time.perf_counter() - t0) * 1000 / iters
    print(f"{M:5d} | {t16:10.3f} | {t8:14.3f} | {t16/t8:7.2f}x | {rel_l2:8.5f}")
EOF
```

### 4.3 现有基线对照（40 线程，`gpt-oss-20b` Layer 20 MoE）

| M | `W4A16` (ms)<br>*(未接 Workspace)* | `W4A8_INT8` 无 mmap (ms) | `W4A8_INT8` 当前 (ms)<br>*(未接 Workspace)* | `W4A8_INT8` `rel_l2` vs `W4A16` |
|---:|---:|---:|---:|---:|
| 1 | 0.528 | 0.119 | 0.396 | 0.02463 |
| 4 | 0.925 | 0.306 | 0.687 | 0.02121 |
| 16 | 2.093 | 1.145 | 1.900 | 0.01902 |
| 64 | 9.705 | 4.069 | 4.764 | 0.02327 |
| 256 | 14.527 | 6.463 | 7.370 | 0.02114 |
| 512 | 16.385 | 9.392 | 9.358 | 0.02212 |
| 1024 | 21.048 | 11.902 | 12.434 | 0.02229 |
| 2048 | 30.615 | 19.734 | 19.733 | 0.02246 |
| 4096 | 48.643 | 31.254 | 31.455 | 0.02219 |

---

## 5. 验收标准

1. **精度**：
   - `gpt-oss-20b` Layer 20（worst-case `span > 3`）单层 MoE `rel_l2` vs `W4A16` 显著优于 `W4A8_INT8`（目标 `< 0.015`，且无 tail re-rounding 引起的离群误差）。
   - 端到端精度使用 `sgl-eval`（`gsm8k`）与 `W4A16` / `W4A8_INT8` 同配置对比。
2. **性能**：
   - `M >= 64`（prefill / 大 batch）：持平或优于 `W4A8_INT8`（同为 2x AMX 算力且无 `comp` 减法开销）。
   - `M = 1..16`（decode）：接入 `Workspace` 后保持低延迟（若 `M <= 4` AMX-FP8 不如 INT8 VNNI，记录实测数据并决定是否小 M 走对应最优路径）。
3. **兼容性与测试**：
   - 二进制在无 `amx_fp8` 的老 Xeon 上正常加载且自动回退 `MXFP4_W4A8_INT8`，无 `SIGILL`。
   - `test_moe.py` / `test_gemm.py` 新增 `MXFP4_W4A8_FP8` 单测并通过。
