# SGLang-AMD-Mono

AMD monokernels for [SGLang](https://github.com/sgl-project/sglang). For each
model it covers, this package runs the small-batch decode and verify steps as
persistent kernels that run most of a decoder layer (its attention, its
mixture-of-experts block and both tensor-parallel all-reduces) in one or two
launches, instead of op by op.

The package is an SGLang
[general plugin](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/plugin.mdx).
Start SGLang with `--enable-amd-monokernel` and it checks the setup at startup,
builds the kernels after the model loads, and runs the covered steps with them;
every other step runs SGLang's own code. Without the flag, SGLang runs untouched.
Where a model has another implementation of its kernels,
`--enable-amd-monokernel <name>` (e.g. `gluon`) runs that one instead of the
model's default; this needs an SGLang whose `--enable-amd-monokernel` takes a
value.

> **Experimental:** the kernels, the models and setups they cover, and the switch
> may change.

## Supported models

| Model | GPU | Tensor parallel | Covered steps | Details |
| --- | --- | --- | --- | --- |
| Amazon Ergo (MXFP4) | MI355X | 4; 8 | DSpark target verify, 7, 9 or 14 rows | [ergo](sgl_amd_mono/ergo/README.md) |
| DeepSeek-V4.1-Flash | MI350X, MI355X | 2; 4 | Decode, DSpark target verify and draft | [deepseek_v41](sgl_amd_mono/deepseek_v41/spec.py) |
| GLM-5.3-Flash | MI355X | 2; 4; 8 | Decode and MTP target verify | [glm53_flash](sgl_amd_mono/glm53_flash/spec.py) |
| GLM-5.3, GLM-5.2 (bf16 or MXFP4) | MI355X | 4; 8; 2 (MXFP4 only) | Decode, MTP target verify and NextN draft | [glm53](sgl_amd_mono/glm53/README.md) |
| Kimi-K3.1 | MI350X, MI355X | 8 | DSpark and DFLASH target verify | [kimi_k31](sgl_amd_mono/kimi_k31/spec.py) |
| MiniMax-M3.1-Flash | MI350X | 4 | Decode and DSpark target verify (o_proj and the FFN of the sparse layers) | [minimax_m31](sgl_amd_mono/minimax_m31/spec.py) |
| Qwen3.5-397B-A17B-FP8 | MI355X | 4; 8 (MTP verify: 4) | Decode and MTP target verify | [qwen35_a17b](sgl_amd_mono/qwen35_a17b/README.md) |
| Qwen3.8-2.4T-A95B (MXFP4) | MI355X | 8 | Decode and NEXTN target verify | [qwen38_a95b_mxfp4](sgl_amd_mono/qwen38_a95b_mxfp4/README.md) |
| Qwen3.8-Flash-Next (MXFP4 or block FP8) | MI355X | 1 | NEXTN target verify and MTP draft | [qwen38_flash_next](sgl_amd_mono/qwen38_flash_next/README.md) |
| Qwen4-35B-A3B (BF16) | MI355X | 1 | EAGLE target verify of up to 6 requests | [qwen4_35b_a3b](sgl_amd_mono/qwen4_35b_a3b/README.md) |
| Muse Spark (MXFP4) | gfx950, gfx1250 | 8 | DFlash2 target verify and draft; no serving recipe yet | [muse_spark](sgl_amd_mono/muse_spark/spec.py) |
| Muse Spark (MXFP4), opt-in TLX implementation (`--enable-amd-monokernel tlx`) | MI350X, MI355X | 8 | Decode of 1-16 requests; needs a Triton with TLX | [muse_tlx](sgl_amd_mono/muse_spark/muse_tlx/README.md) |

MI350X and MI355X are gfx950. The details give the exact row widths, the launches
and what each was validated on. DeepSeek-V4-Pro and Kimi-K3 are still in the
tree but deprecated: their successors above replaced them, and CI runs them only
on request.

## Installation

Use SGLang's ROCm image, which provides SGLang, FlyDSL and AITER. The package
needs an SGLang with the monokernel plugin interface
(`sglang.kernels.plugin_kernels.amd`); the DeepSeek-V4.1-Flash step glue also
builds HIP C++ at first use, so it needs `hipcc` and `ninja`. Then:

```bash
git clone https://github.com/sgl-project/sgl-amd-mono.git
cd sgl-amd-mono
pip install -e .
```

## Quick start

DeepSeek-V4.1-Flash on 4 x MI355X:

```bash
SGLANG_USE_AITER=1 AITER_BF16_FP8_MOE_BOUND=0 \
python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V4.1-Flash \
  --tp 4 \
  --speculative-algorithm DSPARK \
  --speculative-dspark-block-size 5 \
  --fp8-gemm-backend aiter \
  --enforce-shared-experts-fusion \
  --enable-amd-monokernel
```

Each model's launch flags are its recipe under `test/e2e/` (`<model>_server.py`),
the server its serving tests and CI run. An unsupported setup stops the server
at startup and names every reason. For PD disaggregation, enable the monokernels
on the decode server only.

## Repository structure

```text
sgl-amd-mono/
├── sgl_amd_mono/
│   ├── __init__.py    # registers each model's spec with SGLang
│   ├── common/        # HIP device runtime: guarded waits, epochs, peer memory
│   └── <model>/       # one package per model: spec, forward, check, <isa>/ kernels
├── scripts/ci/        # the AMD PR test and nightly
└── test/
    ├── unit/          # CPU tests: the specs and the SGLang interface contract
    ├── kernels/       # GPU tests: each launch against SGLang's reference ops
    └── e2e/           # GPU tests and the serving recipes
```

## Contributing

Read [AGENTS.md](AGENTS.md): the dev guide (what belongs in this repository and
how to write it), the contribution guide (the flow with SGLang and the PR) and
the CI test guide (unit, kernel and serving tests and the comparison protocol).
[scripts/ci/README.md](scripts/ci/README.md) describes the AMD PR test and the
nightly.

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.
