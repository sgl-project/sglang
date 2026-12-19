# `sglang.kernels` — unified kernel namespace

This package is the public in-tree import surface for callable kernels, per
[RFC #29630](https://github.com/sgl-project/sglang/issues/29630).

```python
from sglang.kernels.ops.activation import silu_and_mul
from sglang.kernels.ops.gemm import fp8_scaled_mm
from sglang.kernels.ops.kvcache import reshape_and_cache_flash
```

## Layout

```
sglang/kernels/
  spec.py        # KernelSpec, KernelBackend, CapabilityRequirement,
                 # PlatformInfo
  registry.py    # process-wide KernelRegistry + register_kernel()
  selector.py    # heuristic select_kernel() and cached get_kernel()
  fused_op.py    # BaseFusedOp: per-operator multi-backend contract
  kernel_api_logging.py  # kernel API crash-debugging decorator
  numerics.py    # shared numerics helpers for bit-exact Triton kernels
  arch/          # current_arch(): cached facts about the local GPU (CUDA,
                 # HIP or a base DeviceArch), shared by kernels and srt
  ops/
    <group>/     # one subpackage per operator group (see list below)
  jit/           # shared JIT build/runtime infra: utils/ (incl. the Helion and
                 # TLX runtime helpers), csrc/, include/, __main__ (KERNEL_PATH)
  aot/           # source tree of the AOT `sgl_kernel` wheel (own API and
                 # packaging; not shipped in the sglang wheel)
  kda_kernels/   # agent-generated kernel backend (Kernel Design Agents)
  cake_kernels/  # agent-generated kernel backend (Cake, shipped by FlashInfer)
  plugin_kernels/  # plugin kernel backend: contracts of external kernel
                   # libraries, as <hardware>/<model>/
```

Operator groups (all populated): `activation`, `attention`, `communication`,
`diffusion`, `elementwise`, `embeddings`, `gemm`, `grammar`, `kv_canary`,
`kvcache`, `layernorm`, `lora`, `lplb`, `mamba`, `memory`, `mm`, `moe`,
`quantization`, `sampling`, `speculative`.

Place model-specific implementations and tuning data inside the corresponding
logical operator group, rather than creating a model-specific top-level group
under `ops/` (a model-named file or subpackage inside a group is fine).

`lora` is its own group because it has a distinct responsibility: the adapter
kernels that only the LoRA runtime in `srt/lora` calls (`dense/` SGMV GEMMs and
their tuning data, `moe/` fused MoE-LoRA, `common/` the routing and A/B kernels
both share). It also keeps the experimental
TRT-LLM LoRA path whole as `dense/trtllm_lora_temp/` and
`moe/trtllm_lora_temp/`; the latter includes the FlashInfer overlay and the
flag-gated routing kernels that `srt/layers/moe/topk.py` reaches.

As of the RFC #29630 finale (#32072) the legacy `sglang.jit_kernel` package has
been **removed**: its shared build/runtime infra moved to `sglang.kernels.jit`
and each JIT-backed operator into its group as
`sglang.kernels.ops.<group>.<op>` (the old `_jit_` filename prefix was removed
in #32148). Tests and benchmarks live under
`test/registered/kernels/` (`ops/<group>/` for tests, `benchmark/<group>/` for
benchmarks); shared test helpers are in `sglang.test.kernels`. Standalone scripts
that are not CI-registered belong in `test/manual/kernels/`, outside the shipped
operator package. Keep vendored upstream trees under their existing maintenance
policy.

Classify an operator by its complete public computation, not by the model
that first used it, and keep a fused operation intact:

- **Collectives win.** Anything that performs a cross-rank collective or
  reads/writes peer memory (all-reduce, all-gather, reduce-scatter, all-to-all,
  multicast/NVLS) belongs in `communication`, whatever compute it fuses (GEMM,
  norm, MoE finalize).
- **Producer + quantization stays with the producer.** Norm + quant is
  `layernorm`, activation + quant is `activation`, a GEMM with a quantizing
  epilogue is `gemm`, MoE dispatch/permute + quant is `moe`. `quantization`
  holds only pure format conversion: quant, dequant, scale-layout conversion,
  repack. A quantized GEMM is still a GEMM.
- **RoPE stays in `attention`**: standalone RoPE, position ids, and QK-norm +
  RoPE fusions.
- **`kvcache` owns KV-cache contents**: ops that read or write the cache
  (store, gather, page copy/move, host transfer, quantize-into-cache, layout
  conversion, clearing cache/state rows). **`attention` owns the metadata**:
  page tables, `cu_seqlens`, `kv_indices`, split/schedule tables, and attention
  index selection. A fused compute + store (e.g. norm + RoPE + quant + store)
  stays with its compute group.
- Otherwise: expert routing is `moe`, matrix multiplication (and its tuning
  data) is `gemm`, normalization is `layernorm`.

Runtime integration that owns process groups, symmetric buffers, workspace
classes, or model dispatch stays in `srt`: the K3, Muse Spark and SP
collective-GEMM communication adapters and workspaces live in
`srt/layers/communication/`, while their callable kernels live in
`kernels/ops/communication/` and take that state as arguments. Likewise the
integration of kernel plugins lives in `srt/kernel_plugins/`, and their
contracts in `kernels/plugin_kernels/` (see below). Reference/test oracles belong in
`sglang.test.kernels`, not in an operator module. Tests of runtime state belong
with the runtime subsystem, even when they need a GPU. Kernel inventory/dispatch
tests belong in `test/registered/unit/kernels/`.

When moving an operator, update its callers, lazy `KernelSpec` targets and op
ids, tests, benchmark imports, and tuning-data paths together. Preserve CI
stage/runner registrations and test cases when splitting files. See the
[kernel organization skill](../../../.claude/skills/kernel-organization/SKILL.md)
for the review checklist.

## Agent-generated kernel backends: `kda_kernels/` and `cake_kernels/`

These two directories hold implementations produced by kernel-generating agents
and will keep growing; they are implementation homes, not operator groups.

- `kda_kernels/` — kernels produced or extended by the Kernel Design Agents
  (Humanize2) workflow, in CUDA, Triton, or CuTe DSL, with their JIT sources in
  `kda_kernels/csrc/`. `KernelBackend.KDA` records that provenance.
- `cake_kernels/` — thin adapters to Cake-generated kernels that FlashInfer
  distributes (generated sources and caches stay in FlashInfer).
  `KernelBackend.CAKE` records that provenance.

Their public ops are registered into the logical groups with
`KernelSpec(op="<group>.<name>", backend=..., target="sglang.kernels.kda_kernels.<mod>:<fn>")`
(or a `cake_kernels` target), and runtime code imports the `ops.<group>`
facade, never these packages. Put a new agent-generated kernel in the matching
directory and register it with that directory's backend (`KDA` or `CAKE`),
whatever language it is written in (see `kda_kernels/README.md`);
`test_kernels_namespace.py` enforces the pairing. List them from the registry
by backend:

```python
import sglang.kernels.ops  # populate the registry
from sglang.kernels import KernelBackend, registry

agent_kernels = [
    spec
    for spec in registry.all_specs()
    if spec.backend in (KernelBackend.KDA, KernelBackend.CAKE)
]
```

## Plugin kernel backend: `plugin_kernels/`

This directory holds the contracts of external kernel libraries that load as
SGLang plugins (the `sglang.srt.plugins` entry point) and replace a model's step
with kernels specialized for one model, configuration and platform: today the
small-batch decode and verify steps, possibly prefill or high-throughput steps
later. `KernelBackend.PLUGIN` records them. These are kernel plugins, not the
platform plugins that add a device. The kernels stay in the libraries, and the
code is split at the kernel/runtime boundary:

- `kernels/plugin_kernels/<hardware>/` holds what a plugin implements and
  registers: its spec (registration, API version, requirements, capability and
  width declarations, the build and forward contract) and any thin wrappers
  around its kernels, under `<hardware>/<model>/`. It imports nothing from
  `srt`.
- `srt/kernel_plugins/<hardware>/binding.py` holds SGLang's integration: it
  reads the server configuration at argument resolution, observes weight
  loading, coordinates TP ranks, plans CUDA graph coverage, installs the
  model-forward dispatch with its fallback, and hands a plugin the runtime
  state it may use.

| Hardware | Server flag | Library |
| --- | --- | --- |
| `nvidia/` | `--enable-nvidia-megakernel` | [sgl-nvidia-mega](https://github.com/sgl-project/sgl-nvidia-mega) |
| `amd/` | `--enable-amd-monokernel` | [sgl-amd-mono](https://github.com/sgl-project/sgl-amd-mono) |

An operator exposed from here registers into its logical group with
`KernelSpec(op="<group>.<name>", backend=KernelBackend.PLUGIN, target="sglang.kernels.plugin_kernels.<hardware>.<model>.<mod>:<fn>")`;
`test_kernels_namespace.py` enforces the pairing. See `plugin_kernels/README.md`.

## TLX kernel backend

`KernelBackend.TLX` records kernels written in TLX (Triton Low-Level
Extensions), which extends Triton with explicit control over GPU execution
(warp groups, asynchronous memory movement, barriers) while keeping Triton's
Python programming model. TLX ships in
[facebookexperimental/triton](https://github.com/facebookexperimental/triton);
on stock Triton, the uTLX plugin
([triton-ext](https://github.com/triton-lang/triton-ext)) provides it, and
`jit/utils/tlx_runtime.py` fills the remaining gaps. Register a TLX kernel,
and an SGLang wrapper whose work runs in TLX kernels, with
`backend=KernelBackend.TLX`, not `TRITON`: a TLX implementation of a contract
then sits beside the Triton one under the same op (as
`gemm.unpool_gemm_norm_residual` does) instead of taking the op's `TRITON`
slot. The TLX backend is not in `DEFAULT_PRIORITY`, because whether TLX is
installed is not a capability; callers opt in.
`test_kernels_namespace.py` checks that every spec whose target is a TLX
kernel is registered as `TLX`.

TLX code lives in the operator groups as `ops/<group>/tlx_<op>.py` (kernels) and
`ops/<group>/tlx.py` (SGLang wrappers). The kernel files below target gfx950
(MI350X/MI355X) and are copied from the `tlx.ops` kernel library
(`third_party/tlx/ops/` in facebookexperimental/triton, MIT license); each
starts with a line naming its upstream path and commit, and the pre-commit
config excludes them so their formatting stays upstream's. To re-sync one, copy the upstream file, re-apply
the header and the import edits listed here, and update its commit.

| File | Upstream (`third_party/tlx/ops/`) | Commit | Local edits |
|---|---|---|---|
| `gemm/tlx_mm.py` | `kernels/mm/gfx950.py` | `2e8256a9b` | `InvalidInput` from `jit/utils/tlx_runtime.py`; `gemm_fixed_split_k` from `gemm/tlx_mm_invariance.py` |
| `gemm/tlx_mm_invariance.py` | `_invariance.py` | `2e8256a9b` | `InvalidInput` from `jit/utils/tlx_runtime.py` |
| `gemm/tlx_router_gemm.py` | `kernels/router_gemm/gfx950.py` | `87abb3f5a` | none |
| `layernorm/tlx_rmsnorm.py` | `kernels/norm/gfx950.py` | `87abb3f5a` | `UnsupportedOp` from `jit/utils/tlx_runtime.py` |
| `layernorm/tlx_norm_residual_norm.py` | `kernels/fused/norm_residual_norm/gfx950.py` | `87abb3f5a` | none |
| `attention/tlx_qk_norm_rope_kv_cache.py` | `kernels/fused/qk_norm_rope_kv_cache/gfx950.py` | `87abb3f5a` | none |
| `moe/tlx_moe.py` | `kernels/moe/gfx950.py` | `2e8256a9b` | `_register_matmul_core` from `gemm/tlx_mm.py` |

`InvalidInput` and `UnsupportedOp` are the two exception classes of upstream's
`_catalog.py`, whose op table SGLang does not use. Upstream's
`kernels/moe/routing_gfx950.py` (`tlx.ops.moe_routing`) is not vendored: with
triton-utlx 3.9.0.post4 and post5, its `tl.where` on a `tlx.require_layout`
tensor and a plain one fails `arith.select` verification on stock Triton.

For gfx1250 diffusion, `SGLANG_USE_TLX_GEMM=1` routes the ten measured FLUX.2
BF16 linear shapes through `gemm.tlx_linear` to SGLang's own
`gemm/tlx_mm_gfx1250.py` implementation. It includes the persistent 256×256 and
128×256 schedules, round-gated row tails, Stream-K, and graph-safe metadata
preparation from facebookexperimental/triton revision `d353549fbf65`.
It imports `utlx_plugin` directly and does not require `triton.tlx.ops`.

The full kernel source is copied into SGLang and compiled through uTLX; an
fbtriton installation or source checkout is not required at runtime. Like the
copied gfx950 kernels, its upstream formatting is retained. Local adaptations
use uTLX's TDM API names, explicit AMD LDS allocation layouts, and a standalone
dense wrapper with the original shape/schedule selection.

The ROCm Dockerfile builds this configuration with Triton 3.9.0 and uTLX
`c3bfc0538e64`, which includes the merged
[triton-ext #220](https://github.com/triton-lang/triton-ext/pull/220),
[#221](https://github.com/triton-lang/triton-ext/pull/221), and
[#222](https://github.com/triton-lang/triton-ext/pull/222). These fix descriptor
construction, update result types, and descriptor/LDS layout consistency.
No uTLX cherry-picks are needed. The kernel uses standard descriptor APIs
and does not disable the descriptor pass or add frontend compatibility patches.

SGLang handles eligibility and a Torch custom operation with fake output shape.
Other shapes, bias, dtypes and unsupported layouts retain native dispatch.
Targeted operands require 16-byte-aligned bases, validated by the vendored operation.
The flag defaults to off, and the existing vendored gfx950 LLM path is preserved.
Set the flag before starting SGLang; changing it requires a new process and fresh
compilation caches for the selected policy. Kernel checks and request/image
comparisons are separate: passing GEMM numerics does not establish identical
diffusion outputs for every prompt and seed.

The installed bridge can be used directly for supported operands:

```python
from sglang.kernels.ops.gemm import tlx

out = tlx.linear(x, weight, use_gfx1250=True)
```

### Reproduce the gfx1250 comparison

Use one idle **256-WGP gfx1250 MI450**, an authorized local FLUX.2-dev checkpoint,
and sufficient disk space for a source build (the validated image is about
54 GB unpacked). The measurements use batch 1, 1280×720, 50 steps, seed 42,
AITER attention, Torch compile and no CPU offload. Other GPU configurations
or resolutions can select different schedules or fall outside the TLX shape list.

Clone this PR and build from the **repository root**. `SGL_BRANCH` below pins
the image's SGLang source to the checked-out commit. uTLX is pinned by the
Dockerfile to `c3bfc0538e64`, including all three merged descriptor fixes.

```bash
git clone --branch gfx1250-tlx-mm-integration https://github.com/suryajasper/sglang.git
cd sglang
docker build --network=host -f docker/rocm.Dockerfile \
  --build-arg BASE_IMAGE_ROCM1000=ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391 \
  --build-arg GPU_ARCH=gfx1250-rocm1010 --build-arg BUILD_UTLX=1 \
  --build-arg SGL_REPO=https://github.com/suryajasper/sglang.git \
  --build-arg SGL_BRANCH="$(git rev-parse HEAD)" \
  --build-arg AITER_COMMIT=6114346367b0c467cb70c9580fa1d4194321c962 \
  --build-arg MOONCAKE_GODEBUG=http2client=0 --build-arg MAX_JOBS=16 \
  -t sglang-flux2-utlx .
```

The Go HTTP setting works around module downloads stalling on the validation
host; it is scoped to the Mooncake build and can be omitted on unaffected hosts.
The Dockerfile also aligns Mooncake's Go version, supplies the SDK dependency
and header paths to the profiler build, and bounds source-build concurrency.
No custom base image, uTLX cherry-picks or fbtriton installation is required.
AITER's pinned requirements select FlyDSL 0.5.5.

Before starting the container, check host utilization and processes with
`amd-smi`, and respect the machine's shared GPU lock. Set `GPU` to an unused
physical GPU and `GPU_BDF` to its PCI address from `amd-smi list`; set
`MODEL_DIR` and `RESULTS_DIR` to absolute host paths.

```bash
: "${GPU:?Set an idle physical GPU index}"
: "${GPU_BDF:?Set its PCI address from amd-smi list}"
: "${MODEL_DIR:?Set the absolute checkpoint directory}"
: "${RESULTS_DIR:?Set a fresh absolute results directory}"
mkdir -p "$RESULTS_DIR"
docker run --rm -it --init --network host \
  --device /dev/kfd --device /dev/dri --group-add video \
  --shm-size 16g --cap-add SYS_NICE \
  --workdir /sgl-workspace/sglang \
  -e ROCR_VISIBLE_DEVICES="$GPU" -e EXPECTED_BDF="$GPU_BDF" \
  -e HIP_FORCE_DEV_KERNARG=1 -e SGLANG_USE_AITER=1 -e ENABLE_CK=0 \
  -e SGLANG_DIFFUSION_PLATFORM_OVERRIDE=rocm \
  -e RCCL_DDA_ENABLE=1 -e NCCL_CUMEM_ENABLE=1 -e SGLANG_DIFFUSION_IPC_KV_GATHER=1 \
  -v "$MODEL_DIR:/models/FLUX.2-dev:ro" -v "$RESULTS_DIR:/results" \
  sglang-flux2-utlx bash
```

Run the following commands **inside that container**. First verify the selected
device, then run the CPU and GPU integration checks:

```bash
python - <<'PY'
import os, torch
p = torch.cuda.get_device_properties(0)
bdf = f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
assert bdf.lower() == os.environ["EXPECTED_BDF"].lower()
assert p.gcnArchName.split(":")[0] == "gfx1250" and p.multi_processor_count == 256
print(p.name, bdf, p.multi_processor_count)
PY
ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= GPU_ARCHS=gfx1250 \
  SGLANG_DIFFUSION_PLATFORM_OVERRIDE=cpu \
  python -m pytest -q test/registered/unit/multimodal_gen/test_tlx_linear_dispatch.py
python -m pytest -q test/manual/kernels/test_tlx_diffusion_linear_gfx1250.py
```

For all ten GEMMs, the existing manual test also provides a benchmark mode.
It verifies FP32 references, CPU FP64 spots, poisoned outputs and changed-input
HIP graph replay. Each process alternates AITER/TLX over 21 samples of five
fresh-output calls per graph, including every metadata/main/partial/reduction/
tail kernel. Odd trials reverse provider and shape order. A failed correctness
check prevents the JSON report from being marked `passed`.

```bash
set -e
for trial in 0 1 2; do
  SGLANG_USE_TLX_GEMM=0 python test/manual/kernels/test_tlx_diffusion_linear_gfx1250.py \
    --benchmark --trial "$trial" --expected-bdf "$EXPECTED_BDF" \
    --output "/results/gemms-$trial.json"
done
```

Each trial writes JSON with raw samples and CSV with the name, M×N×K shape,
calls per forward, both timings and speedup. Aggregate the three process
medians as used in the reported table:

```bash
python - <<'PY'
import csv, json, statistics
from pathlib import Path
runs = [json.loads(Path(f"/results/gemms-{i}.json").read_text()) for i in range(3)]
assert all(r["status"] == "passed" for r in runs)
rows = []
for first in runs[0]["rows"]:
    matches = [next(r for r in run["rows"] if r["name"] == first["name"]) for run in runs]
    a = statistics.median(r["aiter_us"] for r in matches)
    t = statistics.median(r["tlx_us"] for r in matches)
    rows.append(dict(name=first["name"], shape=first["shape"],
                     calls_per_forward=first["calls_per_forward"], tlx_us=t,
                     aiter_us=a, speedup=a/t))
with open("/results/gemms.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("Weighted milliseconds:", {p: sum(r[p+"_us"]*r["calls_per_forward"]/1000 for r in rows)
                                 for p in ("aiter", "tlx")})
PY
```

For full-model inference, invoke SGLang's standard CLI entry point, importing
uTLX in both processes to match the measured compiler setup. The loop runs two
paired trials in independent processes, with separate provider caches. Before the
first TLX run it copies the native cache to retain unchanged tuning choices
where graph keys match. Use a fresh results directory for a new campaign.

```bash
set -e
for trial in 0 1; do
  for policy in native tlx_hybrid; do
    flag=0
    if [ "$policy" = tlx_hybrid ]; then flag=1; fi
    if [ "$trial:$policy" = 0:tlx_hybrid ]; then
      mkdir -p /results/cache/tlx_hybrid
      cp -a /results/cache/native/. /results/cache/tlx_hybrid/
    fi
    out="/results/$policy-model-$trial"
    mkdir -p "$out"
    SGLANG_USE_TLX_GEMM="$flag" \
    SGLANG_DIFFUSION_CACHE_ROOT="/results/cache/$policy" \
    TORCHINDUCTOR_CACHE_DIR="/results/cache/$policy/inductor" \
    TRITON_CACHE_DIR="/results/cache/$policy/triton" \
    python -c 'import utlx_plugin; from sglang.cli.main import main; main()' generate \
      --model-path /models/FLUX.2-dev \
      --prompt 'A cat and a dog baking a cake together in a kitchen. The cat is carefully measuring flour, while the dog is stirring the batter with a wooden spoon. The kitchen is cozy, with sunlight streaming through the window.' \
      --720p --num-inference-steps 50 --seed 42 --num-gpus 1 \
      --attention-backend aiter --enable-torch-compile true --warmup-mode request \
      --dit-layerwise-offload false --dit-cpu-offload false \
      --vae-cpu-offload false --text-encoder-cpu-offload false \
      --offload-during-compile false --save-output \
      --output-path "$out" --perf-dump-path "$out/perf.json"
  done
done
python - <<'PY'
import json
from pathlib import Path
for trial in range(2):
    values = {p: json.loads(Path(f"/results/{p}-model-{trial}/perf.json").read_text())["total_duration_ms"]
              for p in ("native", "tlx_hybrid")}
    print(trial, values, "speedup", values["native"]/values["tlx_hybrid"])
PY
```

Compare `total_duration_ms` or the CLI's **“Warmed-up request processed”** line.
Model loading, compilation and warmup can take minutes and are excluded from
those request times. This workload defaults to `max-autotune-no-cudagraphs`.
Passing GEMM correctness and one prompt/seed does not establish identical
images or general model-quality equivalence.

## How it works

Each `ops.<group>` function is a thin wrapper that forwards to a chosen
backend, and every backend is described by a `KernelSpec` in the registry so
alternatives can be inventoried and compared:

- `register_kernel(KernelSpec(...))` records metadata only — an operator id
  (`"<group>.<name>"`), a backend, and an import path (`"module:attr"`). Registration
  does not resolve the target or trigger a JIT build.
- Import `register_op` from `sglang.kernels.registry` for group-local
  functions. Calling `register_op("group.name", backend)`
  constructs the target `sglang.kernels.ops.group.name:name`. Pass
  `module="submodule"` when the file and function names differ. Pass
  `target="package.module:attr"` for aliases, bound methods and external targets.
  Import `spec` from `sglang.kernels` for shared capability sets, e.g.
  `register_op("group.name", KernelBackend.JIT, spec.CUDA_ONLY)`.
- For a fused class or instance with a native reference and CUDA variants,
  `register_cuda_fused_op` in `sglang.kernels.fused_op` takes the op id, the
  class or instance target, and the CUDA backends in registration order.
- `select_kernel(op, backend=None)` resolves an op to its fixed call path.
  There is **no** priority ranking or heuristic auto-selection: an op with a
  single backend resolves to it; an op with several backends must be resolved
  by naming one (`backend=...`). The extra backends are inventory only.
- `get_kernel(op, backend)` resolves and caches the callable; the public
  wrappers use it, pinned to the backend whose signature they document.

The public wrappers currently default to the AOT `sgl_kernel` implementation
(the stable wheel boundary, broadest shape support). The JIT CUDA backend is
registered alongside for inventory; where its signature differs, select it
explicitly, e.g.:

```python
from sglang.kernels import select_kernel, KernelBackend
jit_moe_align = select_kernel("moe.moe_align_block_size", backend=KernelBackend.JIT).load()
```

## `BaseFusedOp` — the unified operator contract

`BaseFusedOp` is a standard `torch.nn.Module` (it replaced the former
`sglang.srt.layers.utils.MultiPlatformOp`) that carries one logical operator
with interchangeable implementations along **two independent dimensions**:

- **Kernel backends (provenance)** — one `forward_<backend>` method per
  implementation source, all sharing one signature behind a single
  `forward()`:
  - `forward_native` — **required**; the pure-`torch` correctness reference
    every other implementation is checked against.
  - `forward_torch_compile` — inherited for free as
    `torch.compile(forward_native)`.
  - `forward_triton` / `forward_jit` / `forward_aot` / `forward_cute_dsl` /
    `forward_helion` / `forward_tlx` / `forward_kda` / `forward_cake` / `forward_plugin` /
    `forward_flashinfer` / `forward_deepgemm` / `forward_aiter` / `forward_halops` /
    `forward_torch_npu` — opt-in overrides. A backend is *available* iff its
    method is overridden; it joins **auto-selection** only when also declared
    in `capabilities` (device support is metadata, not guesswork).
- **Platforms / devices** — optional composite per-device paths:
  `forward_cuda`, `forward_hip` (falls back to `forward_cuda`),
  `forward_npu`, `forward_xpu`, `forward_musa` (no implicit CUDA fallback —
  MUSA ops opt into the CUDA path with an explicit `forward_musa`),
  `forward_cpu` (AMX CPUs), plus `forward_<key>` /
  `register_oot_forward()` for out-of-tree platform plugins. CUDA / HIP are
  **not** kernel backends.

Dispatch priority, highest first: explicit `forward(..., backend=...)` →
global forced backend (`SGLANG_FORCE_FUSED_OP_BACKEND`) → OOT platform
override → declared optimized kernel backends by `priority` (filtered by
`backend_eligible()`, a `CapabilityRequirement`-vs-`PlatformInfo` check
extensible with per-call applicability gates) → platform-specific forward →
`forward_native`. A gate only answers whether the kernel covers these operands,
so that falling through is a correct way to compute the same result; operands
that violate the op's contract (mismatched shapes or devices) are a caller bug
that the backend's launcher must raise, not a reason to fall back. The static part of the decision is resolved once and cached
on the instance, so the hot path stays a single indirect call.

`BaseFusedOp` also owns the torch.compile mode protocol
(`enter_torch_compile(num_tokens)` / `leave_torch_compile()`, both
idempotent): while an outer model is compiled, ops switch to their
compile-safe native path by default (TopK and Fused MoE override
`_torch_compile_forward()` to keep their bs>1 behavior).

OOT platforms can separately opt an exact operator class into outer compilation:

```python
BaseFusedOp.register_oot_forward(Op, eager_forward, platform_key)
BaseFusedOp.register_oot_compile_forward(Op, compile_forward, platform_key)
```

Both functions receive the op instance as their first argument and must have
the same signature and behavior. They may be the same function. If no compile
function is registered, `_torch_compile_forward()` selects the implementation.
A registered compile function takes precedence over that method on the active
OOT platform.

Register functions before their first use. `BaseFusedOp` stores each selected
function on the instance. Its `_forward_oot()` and `_forward_oot_compile()`
methods call that function, passing the op instance as `self`. Compiler guard
serialization can look up these methods by name on the instance, even when
the registered function has no `forward_<platform_key>` attribute on the class.

SGLang calls `enter_torch_compile()` before compiling the model and
`leave_torch_compile()` to restore the eager implementation. Registering a
function alone does not change dispatch for an external `torch.compile` call.

Dynamo traces the registered function's body as part of the model compilation.
Unsupported operations fail with `fullgraph=True`; with `fullgraph=False`,
PyTorch may introduce graph breaks. Plugins must provide functions that the
compiler can trace and lower, verify the results against eager execution, and
support device-graph capture when that is required.

The public `ops.<group>` functions stay thin wrappers over
module-level instances, so the import surface is unchanged; each instance also
registers all of its backends as `KernelSpec`s so the registry inventory and
`select_kernel(..., backend=...)` keep working.

An op that is built per layer around the model's own modules (e.g. the Muse
Spark norms) has no module-level instance; its group registers each backend
method as `module:Class.forward_<backend>` for the inventory.

What this buys (see the
[RFC discussion](https://github.com/sgl-project/sglang/issues/29630#issuecomment-4920387930)):

- **Unified correctness testing** — a generic harness enumerates
  `available_backends()` and asserts each one matches `forward_native`
  (`test/registered/kernels/ops/activation/test_fused_op_gpu_parity.py`); new
  backends are picked up automatically.
- **One-switch debugging** — `SGLANG_FORCE_FUSED_OP_BACKEND=torch` (or
  `set_fused_op_backend(KernelBackend.TORCH)`) flips *every* fused op to its
  reference implementation for numerical-bug bisection.
- **Safe fallbacks** — a missing / ineligible optimized kernel degrades to
  `native` instead of scattering `if`/`else` at call sites.
- **Incremental optimization** — land `forward_native` first, add `triton` /
  `cuda_jit` / `cuda_aot` later without touching call sites; alternative
  implementations of the same op live side by side for A/B.
- **Tracing** — `enable_fused_op_trace()` records every call's op, backend,
  and tensor shapes/dtypes, giving an accurate inventory of what a model
  actually exercises.

## Review rule (RFC #29630)

> SGLang runtime code and tests should import callable kernels from
> `sglang.kernels.ops.*`.

Implementation work can still happen in `sglang.kernels.jit` or `sgl_kernel`.
When a PR adds a new callable kernel, add a `sglang.kernels.ops.*` entry point
for it, and avoid growing `sglang.kernels.jit` as a long-term public operator
namespace.
