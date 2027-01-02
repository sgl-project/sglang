# SGLang NPU (`sglang-npu`)

`sglang-npu` is the Huawei Ascend NPU distribution of [SGLang](https://github.com/sgl-project/sglang), providing the `sglang` Python package (`import sglang`) and `sglang` CLI for Ascend NPU inference.

> **Important:** Do not install `sglang-npu` and CUDA `sglang` in the same Python environment—both distributions provide the `sglang` import namespace.

## Prerequisites

- **Hardware:** Huawei Ascend NPU (e.g., Atlas A2 / A3 / 950 series)
- **System stack:** Ascend HDK/driver and CANN (for example, the official CANN container image `quay.io/ascend/cann:9.2.0-a3-ubuntu22.04-py3.12`), with the CANN environment sourced (`set_env.sh`)
- **Python:** `>= 3.11`

## Installation

`sglang-npu` depends on CPU `torch` together with Ascend runtime packages (`torch-npu`, `triton-ascend`, and `sgl-kernel-npu`). Because Ascend wheels are distributed outside default PyPI—and default PyPI would otherwise install CUDA `torch`—choose the flow matching your environment. See the [Ascend NPU Installation Guide](https://docs.sglang.io/hardware-platforms/ascend-npus/getting-started/installation) for the matched CANN / PyTorch / `torch-npu` / `triton-ascend` / `sgl-kernel-npu` version matrix.

### Option 1: Into an existing Ascend PyTorch environment

If `torch-npu`, `triton-ascend`, and `sgl-kernel-npu` are already installed, install the matched CPU `torch`, `torchvision`, and `torchaudio` wheels from PyTorch first, then install `sglang-npu` from PyPI alone:

```bash
pip install torch==<PYTORCH_VERSION> torchvision==<TORCHVISION_VERSION> torchaudio==<TORCHAUDIO_VERSION> \
  --index-url https://download.pytorch.org/whl/cpu
pip install sglang-npu
```

### Option 2: From a bare CANN environment

1. Download the matched `sgl-kernel-npu` (and `triton-ascend`, if using a pre-release build) wheels into a local directory (for example `/tmp/npu-wheels`):
   - `sgl-kernel-npu`: [sgl-kernel-npu releases](https://github.com/sgl-project/sgl-kernel-npu/releases) (unzip the `.whl` files into `/tmp/npu-wheels`)
   - `torch-npu`: available from PyPI or `https://ascend.devcloud.huaweicloud.com/pypi/simple/` (or [Ascend/pytorch releases](https://gitcode.com/Ascend/pytorch/releases))
   - `triton-ascend`: available from PyPI or the [Ascend NPU Installation Guide](https://docs.sglang.io/hardware-platforms/ascend-npus/getting-started/installation)
2. Install the matched CPU `torch`, `torchvision`, and `torchaudio` wheels from PyTorch first, create `torch-constraints.txt` pinning `torch`, `torchvision`, `torchaudio`, and `torch-npu` to your matched versions, then install `sglang-npu` with `uv` (resolving from PyPI first, with Ascend devcloud as fallback only):

```bash
uv pip install torch==<PYTORCH_VERSION> torchvision==<TORCHVISION_VERSION> torchaudio==<TORCHAUDIO_VERSION> \
  --default-index https://download.pytorch.org/whl/cpu
uv pip install sglang-npu \
  -c torch-constraints.txt \
  --find-links /tmp/npu-wheels \
  --index https://pypi.org/simple/ \
  --default-index https://ascend.devcloud.huaweicloud.com/pypi/simple/
```

## Quickstart

Launch an OpenAI-compatible serving endpoint on Ascend NPU:

```bash
python3 -m sglang.launch_server \
  --model-path <MODEL_PATH> \
  --attention-backend ascend \
  --device npu
```

## Links

- Repository: https://github.com/sgl-project/sglang
- Ascend NPU Installation Guide: https://docs.sglang.io/hardware-platforms/ascend-npus/getting-started/installation
- `sgl-kernel-npu` Releases: https://github.com/sgl-project/sgl-kernel-npu/releases
- Documentation: https://docs.sglang.io
- Issue Tracker: https://github.com/sgl-project/sglang/issues
