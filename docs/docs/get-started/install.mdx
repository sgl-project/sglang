---
title: Installation
description: Install SGLang with pip/uv, source, Docker, Kubernetes, and cloud deployment options.
keywords:
  - installation
  - sglang
  - pip
  - docker
---
Choose one installation method below. These instructions target Linux with NVIDIA GPUs; for other devices, see [Hardware platforms](/docs/hardware-platforms/overview).

## Prerequisites

For Docker, install a compatible NVIDIA driver, Docker Engine, and NVIDIA Container Toolkit as described below. You do not need a host CUDA Toolkit or Python development environment.

For **pip / uv and source installs**, install these before launching a server, even when installing prebuilt SGLang wheels. Some kernels compile at runtime:

- A CUDA 13-compatible NVIDIA driver. Check that `nvidia-smi` can see your GPU.
- The **CUDA 13 Toolkit**, including `nvcc` and development headers. The CUDA version shown by `nvidia-smi` describes driver compatibility; it does not mean the Toolkit is installed. CUDA runtime libraries installed by pip are not a substitute for a complete build toolchain.
- A C/C++ compiler and Python development headers (`Python.h`) matching the interpreter in your environment.

### Ubuntu setup for pip and source installs

Install the host build tools:

```bash
sudo apt-get update
sudo apt-get install -y build-essential curl ca-certificates
```

Install a CUDA 13 Toolkit using [NVIDIA's Linux installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/). Select your Ubuntu release and architecture, and use a versioned `cuda-toolkit-X-Y` package from NVIDIA's repository. For example, `cuda-toolkit-13-0` installs CUDA 13.0 without replacing your driver. Ubuntu's `nvidia-cuda-toolkit` package may be too old for your SGLang release or GPU.

Set the path to the Toolkit you installed and check both compilers. Adjust the example path if you installed a different version:

```bash
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
c++ --version
```

The uv steps below use a managed Python installation that includes its development headers. If you use Ubuntu's Python instead, install the matching development package: for example, `sudo apt-get install python3.12-dev` for Ubuntu 24.04's Python 3.12. A virtual environment alone does not provide missing headers from its base interpreter.

## Install SGLang

<Tabs>
<Tab title="Docker" id="method-3-using-docker">

Docker includes Python, SGLang, and its dependencies; no separate host Python installation is required.

The docker images are published under the [lmsysorg](https://hub.docker.com/u/lmsysorg) Docker Hub organization, one repository per image family (see [Docker image repositories](#docker-image-repositories)), built from [Dockerfile](https://github.com/sgl-project/sglang/tree/main/docker).
Use Linux with a supported NVIDIA GPU, a CUDA 13-compatible driver, [Docker Engine](https://docs.docker.com/engine/install/), and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Complete the Toolkit guide's Docker runtime configuration before starting a GPU container.

SGLang images ship a CUDA 13 environment. CUDA 12 images (`-cu12` / `-cu129`) are no longer published; `lmsysorg/sglang:v0.5.19-cu129` is the last CUDA 12 tag.

**Pull the image**

`latest` contains the newest stable release:


```bash
docker pull lmsysorg/sglang:latest
```

**Image options**

The examples use `latest`. To use another image, replace the tag in the pull and run commands:

- Nightly: Built daily from the latest `main`, including changes not yet in a stable release. Use `lmsysorg/sglang-nightly:dev`, or choose a dated tag from the [nightly image list](https://hub.docker.com/r/lmsysorg/sglang-nightly/tags).
- Runtime: A smaller image of the same stable release, with inference dependencies and fewer development utilities. Use `lmsysorg/sglang-runtime:latest`.
- AWS EFA: The CUDA 13 images above include the AWS EFA userspace for EFA-enabled EC2 instances. See [AWS EFA](/docs/advanced_features/pd_disaggregation#aws-efa) for the settings that enable it.

For reproducible deployments, use a specific release or dated nightly tag from [Docker Hub](https://hub.docker.com/r/lmsysorg/sglang/tags).

<a id="docker-image-repositories"></a>
**Docker image repositories**

Each image family has its own repository under `lmsysorg`:

| Repository | Contents | Example tags |
|---|---|---|
| [`lmsysorg/sglang`](https://hub.docker.com/r/lmsysorg/sglang/tags) | Stable CUDA releases (amd64 + arm64) and day-0 model images | `latest`, `vX.Y.Z`, `<model>` |
| [`lmsysorg/sglang-nightly`](https://hub.docker.com/r/lmsysorg/sglang-nightly/tags) | Nightly CUDA builds of `main` | `dev`, `nightly-dev-<date>-<sha>` |
| [`lmsysorg/sglang-runtime`](https://hub.docker.com/r/lmsysorg/sglang-runtime/tags) | Stable runtime images | `latest`, `vX.Y.Z` |
| [`lmsysorg/sglang-rocm`](https://hub.docker.com/r/lmsysorg/sglang-rocm/tags) | Stable AMD ROCm releases | `vX.Y.Z-rocm720-mi35x` |
| [`lmsysorg/sglang-rocm-nightly`](https://hub.docker.com/r/lmsysorg/sglang-rocm-nightly/tags) | Nightly AMD ROCm builds | `vX.Y.Z-rocm10-mi35x-<date>` |
| [`lmsysorg/sglang-xpu`](https://hub.docker.com/r/lmsysorg/sglang-xpu/tags) | Stable Intel XPU releases | `vX.Y.Z` |
| [`lmsysorg/sglang-npu`](https://hub.docker.com/r/lmsysorg/sglang-npu/tags) | Stable Ascend NPU releases | `vX.Y.Z-cann9.2.0-a3` |
| [`lmsysorg/sglang-npu-nightly`](https://hub.docker.com/r/lmsysorg/sglang-npu-nightly/tags) | Nightly Ascend NPU builds | `main-cann9.2.0-a3` |
| [`lmsysorg/sglang-cpu`](https://hub.docker.com/r/lmsysorg/sglang-cpu/tags) | Stable CPU releases (Intel Xeon, Arm64) | `vX.Y.Z-xeon`, `vX.Y.Z-arm64` |

<Note>
This layout starts with **v1.0.1**. Images for versions **earlier than v1.0.1** keep their original paths: every platform's releases stay in `lmsysorg/sglang` with a platform suffix (for example `lmsysorg/sglang:v1.0.0-rocm720-mi35x`, `lmsysorg/sglang:v1.0.0-runtime`, `lmsysorg/sglang:v1.0.0-xpu`, `lmsysorg/sglang:v1.0.0-xeon`, `lmsysorg/sglang:v1.0.0-arm64-cpu`, `lmsysorg/sglang:v1.0.0-cann9.1.0-a3`), and nightly images published before the split stay in `lmsysorg/sglang` (CUDA, NPU) or `lmsysorg/sglang-rocm` (ROCm). Pinned tags in these docs that predate v1.0.1 use those old paths on purpose.
</Note>

**Start a container**

Set `HF_CACHE_DIR` to an absolute directory path on the host for downloaded model weights, replacing the placeholder below.

For gated or private models, export your [Hugging Face token](https://huggingface.co/docs/hub/en/security-tokens) as `HF_TOKEN` on the host and add `--env HF_TOKEN` before the image name in this command.


```bash
HF_CACHE_DIR="/path/to/huggingface-cache"
docker run -it --gpus all \
  --shm-size 32g \
  -p 30000:30000 \
  -v "$HF_CACHE_DIR:/root/.cache/huggingface" \
  --ipc=host \
  lmsysorg/sglang:latest bash
```

The container shell is ready for `sglang serve`.

</Tab>
<Tab title="pip / uv" id="method-1-with-pip-or-uv">

Use Python 3.11 or higher and a compatible CUDA 13 environment.

<Accordion title="CUDA version compatibility">

SGLang requires CUDA 13. CUDA 12 (`cu129`) wheels and images were retired with the upgrade to PyTorch 2.14, which publishes no CUDA 12.9 builds. SGLang 0.5.19 is the last release with a CUDA 12 lane (PyTorch 2.13).

SGLang is built and tested against PyTorch 2.15 for CUDA 13.4 (`cu134`); see the CUDA 13.2 / 13.4 warning under **Install SGLang** below.

A source checkout installed with uv (`uv pip install -e "python"`) takes the `cu134` build automatically through `[tool.uv.sources]` in `python/pyproject.toml`; pip ignores that table and needs the same `--extra-index-url`.

</Accordion>

**Prepare the environment**

Complete the [prerequisites](#prerequisites) first. Install uv with its [standalone installer](https://docs.astral.sh/uv/getting-started/installation/), which does not require pip or modify Ubuntu's system Python:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
```

Create and activate a virtual environment using uv's Python, rather than a system interpreter that may lack development headers:

```bash Command
uv venv --python 3.12 --managed-python
source .venv/bin/activate
```

**Install SGLang**

```bash
uv pip install --prerelease=allow sglang
```

<Warning>
**PyPI's PyTorch 2.15 is built for CUDA 13.2, but SGLang is built and tested with CUDA 13.4.** The command above takes PyTorch from PyPI, so you get its CUDA 13.2 build next to SGLang's compiled kernel packages (`sglang-kernel`, `sgl-deep-gemm`, `sgl-deep-ep`, `sgl-flash-mla`, `sgl-fa3`), which are built with CUDA 13.4. CI does not test that combination. PyTorch's CUDA 13.4 build is only on the PyTorch index, so add it to install the stack CI tests:

```bash Command
uv pip install --prerelease=allow --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu134 sglang
```

To check which build you have, run `python -c "import torch; print(torch.__version__, torch.version.cuda)"`. The tested stack prints `2.15.0+cu134 13.4`; PyPI's build prints `2.15.0 13.2`.
</Warning>

<Accordion title="Why --prerelease=allow?">

Some of SGLang's dependencies only publish pre-releases on PyPI, so without `--prerelease=allow` uv older than 0.12.0 silently installs SGLang 0.5.9. On [uv 0.12.0](https://github.com/astral-sh/uv/releases/tag/0.12.0) and newer the flag is a harmless no-op.
</Accordion>

<Accordion title="Nightly builds" id="nightly-builds">

To pick up the latest features and fixes before the next stable release, install a nightly build. Nightly wheels are built from the latest `main` and published to the SGLang wheel index. Add that index with `--extra-index-url`, and combine `--prerelease=allow` with `--index-strategy unsafe-best-match` so uv considers the nightly (pre-release) version alongside PyPI:

```bash Command
uv pip install --prerelease=allow --index-strategy unsafe-best-match --extra-index-url https://docs.sglang.io/whl/cu130/ sglang
```

</Accordion>

<Accordion title="Optional GEMM backends" id="optional-gemm-backends">

Some GEMM backends ship as optional packages because they are published outside PyPI or target a single GPU generation. The official Docker image installs them when a compatible wheel exists; outside Docker, install the package into the same environment as SGLang.

For example, the HALOps MXFP8 dense GEMM backend (`--fp8-gemm-backend halops`, Blackwell SM100), which also serves the DSA prefill top-k under `SGLANG_OPT_USE_PREFILL_LITE_TOPK=1` where the in-repo kernel does not (FlashIndexer's 8 heads, MXFP4 index keys), is published on PaddlePaddle's CUDA 13.2 package page:

```bash Command
uv pip install halops==0.2.0 \
  -f https://www.paddlepaddle.org.cn/packages/stable/cu132/halops/
```

The `halops` wheel is cp312 Linux only (x86_64 and aarch64). When no wheel matches the build platform, the Docker build skips the package instead of failing, and the backend reports that `halops` is missing when selected.

</Accordion>

For `CUDA_HOME` errors, see [Troubleshooting](#cuda_home).

</Tab>
<Tab title="From source" id="method-2-from-source">

Complete the [prerequisites](#prerequisites) and create an activated Python environment as in the pip / uv tab. Use Python 3.11 or higher, with CUDA dependencies appropriate for the version you build.

**Get the source**

Clone a release tag (the example below pins one); choose another from [GitHub releases](https://github.com/sgl-project/sglang/releases) as needed:

```bash
git clone -b v1.0.0 https://github.com/sgl-project/sglang.git
cd sglang
```

**Install Rust**

A source build compiles SGLang's Rust extensions, so it needs `cargo`. Without it, installation fails with `cargo is required to discover the Rust extension modules`. Install a minimal Rust toolchain and make `cargo` available in the current shell:

```bash
curl --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
source "$HOME/.cargo/env"
```

**Install SGLang**

Install the Python package in editable mode so local source changes are reflected in your environment:

```bash
uv pip install --prerelease=allow -e "python"
```

<Accordion title="Development environment">

For contributing to SGLang, follow the [development environment guide](/docs/developer_guide/development_guide_using_docker#setup-docker-container), which covers a container with development tools and dependencies installed.

</Accordion>

For `CUDA_HOME` errors, see [Troubleshooting](#cuda_home).

</Tab>
</Tabs>

## Start a model server

For a pip / source install, verify the active interpreter's headers before loading a model:

```bash
python - <<'PY'
import sysconfig
from pathlib import Path

header = Path(sysconfig.get_path("include")) / "Python.h"
assert header.is_file(), f"Missing {header}: install development headers for this Python"
print(f"Python headers: {header}")
PY
```

Start a model server inside your Docker container or activated Python environment. Replace `MODEL_PATH` with a Hugging Face model ID or a local model directory:

```bash
sglang serve MODEL_PATH --host 0.0.0.0 --port 30000
```

Additional launch arguments depend on the model and your hardware.

The first launch can spend several minutes downloading weights, compiling kernels, and capturing CUDA graphs. Cached kernels can reduce subsequent startup time, but CUDA graph capture still runs when the server starts. Wait for `The server is fired up and ready to roll!` before sending requests; a missing compiler or header is an error, not a warmup stage.

- [Quickstart](/docs/get-started/quickstart): Launch a model and send a request to verify the server.
- [Cookbook](/cookbook/intro): Find model-specific launch arguments for your hardware.

## Deployment options

Choose how to run SGLang as a service. Expand an option for setup instructions.

<AccordionGroup>

<a id="method-4-using-kubernetes" />

<Accordion title="Kubernetes" id="kubernetes" description="Serve models on a Kubernetes cluster, on one node or across multiple nodes.">

Please check out [OME](https://github.com/sgl-project/ome), a Kubernetes operator for enterprise-grade management and serving of large language models (LLMs).

1. Option 1: For single node serving (typically when the model size fits into GPUs on one node)

   Execute command `kubectl apply -f docker/k8s-sglang-service.yaml`, to create k8s deployment and service, with llama-31-8b as example.

2. Option 2: For multi-node serving (usually when a large model requires more than one GPU node, such as `DeepSeek-R1`)

   Modify the LLM model path and arguments as necessary, then execute command `kubectl apply -f docker/k8s-sglang-distributed-sts.yaml`, to create two nodes k8s statefulset and serving service.

</Accordion>

<a id="method-5-using-docker-compose" />

<Accordion title="Docker Compose" id="docker-compose" description="Run a model service on a single Docker host with a Compose configuration.">

> This method is recommended if you plan to serve it as a service.
> A better approach is to use the [k8s-sglang-service.yaml](https://github.com/sgl-project/sglang/blob/main/docker/k8s-sglang-service.yaml).

1. Copy the [compose.yml](https://github.com/sgl-project/sglang/blob/main/docker/compose.yaml) to your local machine
2. Execute the command `docker compose up -d` in your terminal.

</Accordion>

<a id="method-6-run-on-kubernetes-or-clouds-with-skypilot" />

<Accordion title="SkyPilot" id="skypilot" description="Deploy on Kubernetes or across cloud providers from one YAML configuration.">

To deploy on Kubernetes or 12+ clouds, you can use [SkyPilot](https://github.com/skypilot-org/skypilot).

1. Install SkyPilot and set up Kubernetes cluster or cloud access: see [SkyPilot's documentation](https://skypilot.readthedocs.io/en/latest/getting-started/installation.html).
2. Deploy on your own infra with a single command and get the HTTP API endpoint:

<Accordion title="SkyPilot YAML: sglang.yaml">

```yaml Config
# sglang.yaml
envs:
  HF_TOKEN: null

resources:
  image_id: docker:lmsysorg/sglang:latest
  accelerators: A100
  ports: 30000

run: |
  conda deactivate
  python3 -m sglang.launch_server \
    --model-path meta-llama/Llama-3.1-8B-Instruct \
    --host 0.0.0.0 \
    --port 30000
```

</Accordion>

```bash Command
# Deploy on any cloud or Kubernetes cluster. Use --cloud <cloud> to select a specific cloud provider.
HF_TOKEN=<secret> sky launch -c sglang --env HF_TOKEN sglang.yaml

# Get the HTTP API endpoint
sky status --endpoint 30000 sglang
```

3. To further scale up your deployment with autoscaling and failure recovery, check out the [SkyServe + SGLang guide](https://github.com/skypilot-org/skypilot/tree/master/llm/sglang#serving-llama-2-with-sglang-for-more-traffic-using-skyserve).

</Accordion>

<a id="method-7-run-on-aws-sagemaker" />

<Accordion title="AWS SageMaker" id="aws-sagemaker" description="Deploy on SageMaker with a pre-built SGLang image or your own container.">

To deploy on SGLang on AWS SageMaker, check out [AWS SageMaker Inference](https://aws.amazon.com/sagemaker/ai/deploy)

Amazon Web Services provide supports for SGLang containers along with routine security patching. For available SGLang containers, check out [AWS SGLang DLCs](https://aws.github.io/deep-learning-containers/reference/available_images/#sglang).

To deploy a pre-built SGLang Deep Learning Container without building your own image, see [Amazon SageMaker AI](/docs/basic_usage/aws_sagemaker).

To host a model with your own container, follow the following steps:

1. Build a docker container with [sagemaker.Dockerfile](https://github.com/sgl-project/sglang/blob/main/docker/sagemaker.Dockerfile) alongside the [serve](https://github.com/sgl-project/sglang/blob/main/docker/serve) script.
2. Push your container onto AWS ECR.

<Accordion title="Build script: build-and-push.sh">

```bash Command
#!/bin/bash
AWS_ACCOUNT="<YOUR_AWS_ACCOUNT>"
AWS_REGION="<YOUR_AWS_REGION>"
REPOSITORY_NAME="<YOUR_REPOSITORY_NAME>"
IMAGE_TAG="<YOUR_IMAGE_TAG>"

ECR_REGISTRY="${AWS_ACCOUNT}.dkr.ecr.${AWS_REGION}.amazonaws.com"
IMAGE_URI="${ECR_REGISTRY}/${REPOSITORY_NAME}:${IMAGE_TAG}"

echo "Starting build and push process..."

# Login to ECR
echo "Logging into ECR..."
aws ecr get-login-password --region ${AWS_REGION} | docker login --username AWS --password-stdin ${ECR_REGISTRY}

# Build the image
echo "Building Docker image..."
docker build -t ${IMAGE_URI} -f sagemaker.Dockerfile .

echo "Pushing ${IMAGE_URI}"
docker push ${IMAGE_URI}

echo "Build and push completed successfully!"
```

</Accordion>

3. Deploy a model for serving on AWS Sagemaker, refer to [deploy_and_serve_endpoint.py](https://github.com/sgl-project/sglang/blob/main/examples/sagemaker/deploy_and_serve_endpoint.py). For more information, check out [sagemaker-python-sdk](https://github.com/aws/sagemaker-python-sdk).
   1. By default, the model server on SageMaker will run with the following command: `python3 -m sglang.launch_server --model-path /opt/ml/model --host 0.0.0.0 --port 8080`. This is optimal for hosting your own model with SageMaker.
   2. To modify your model serving parameters, the [serve](https://github.com/sgl-project/sglang/blob/main/docker/serve) script allows for all available options within `python3 -m sglang.launch_server --help` cli by specifying environment variables with prefix `SM_SGLANG_`.
   3. The serve script will automatically convert all environment variables with prefix `SM_SGLANG_` from `SM_SGLANG_INPUT_ARGUMENT` into `--input-argument` to be parsed into `python3 -m sglang.launch_server` cli.
   4. For example, to run [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) with reasoning parser, simply add additional environment variables `SM_SGLANG_MODEL_PATH=Qwen/Qwen3-0.6B` and `SM_SGLANG_REASONING_PARSER=qwen3`.

</Accordion>

</AccordionGroup>

<a id="common-notes" />

## Troubleshooting

### CUDA_HOME

If installation or startup fails with `OSError: CUDA_HOME environment variable is not set` or cannot find `nvcc`, first check that the CUDA Toolkit is installed. Setting `CUDA_HOME` does not install it. Follow the [prerequisites](#prerequisites), then point `CUDA_HOME` at the real Toolkit directory:

```bash
export CUDA_HOME="/path/to/cuda"
export PATH="$CUDA_HOME/bin:$PATH"
"$CUDA_HOME/bin/nvcc" --version
```

For a versioned installation, this is typically `/usr/local/cuda-VERSION`. Installing FlashInfer alone does not provide all the system build dependencies needed by SGLang's other JIT kernels.

### Missing compiler or Python.h

For `Failed to find C compiler` or a missing `gcc` / `g++`, install `build-essential` on Ubuntu. For `fatal error: Python.h: No such file or directory`, install development headers for the **active Python interpreter**, not just the system default. Use the header check above to see which path is missing. If you do not need a system Python, create a fresh environment with `uv venv --python 3.12 --managed-python` and reinstall SGLang there.

### FlashInfer

- [FlashInfer](https://github.com/flashinfer-ai/flashinfer) is the default attention kernel backend. It only supports sm75 and above. If you encounter any FlashInfer-related issues on sm75+ devices (e.g., T4, A10, A100, L4, L40S, H100), please switch to other kernels by adding `--attention-backend triton --sampling-backend pytorch` and open an issue on GitHub.
- To reinstall flashinfer locally, use the following command: `pip3 install --upgrade flashinfer-python --force-reinstall --no-deps` and then delete the cache with `rm -rf ~/.cache/flashinfer`.
