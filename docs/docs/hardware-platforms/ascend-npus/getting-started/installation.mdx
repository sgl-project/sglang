---
title: Installation
description: "Complete installation guide for SGLang on Ascend NPUs, including component version mapping, environment setup, and launching inference services."
---
You can install SGLang using any of the methods below. Please go through [System Settings](#system-settings) section to ensure the clusters are operating at optimal performance. Feel free to leave an issue [here at SGLang](https://github.com/sgl-project/sglang/issues) if you encounter any issues or have any problems.

## Component Version Mapping For SGLang

The table describes the published B060 images. Each CANN version requires its own matched set of component versions — do not mix versions across sets.

<Tabs>
  <Tab title="A3 Series">

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "34%"}} />
    <col style={{width: "33%"}} />
    <col style={{width: "33%"}} />
  </colgroup>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.02)"}}>Component</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.05)"}}>Version</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.02)"}}>Obtain Method</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>HDK</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>26.2.0</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}><a href="https://www.hiascend.com/hardware/firmware-drivers?ids=d803%2Cbcc87fc38cd74df28cf5c415cf2aea75%2C31%2CAArch64%2Coffline_run_file">HDK driver download</a></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>CANN</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>9.2.0</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}><a href="#obtain-cann-image">Obtain Images</a></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>TorchNPU</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>2.13.0</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}><a href="https://gitcode.com/Ascend/pytorch/releases">TorchNPU releases</a></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>MemFabric-Hybrid</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>1.5.0.dev20261127</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>`pip install memfabric-hybrid==1.5.0.dev20261127 --index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/`</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>Triton</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>3.6.0+dev20261105160244</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>[triton_ascend-3.6.0+dev20261105160244](https://ascend-triton-open.obs.cn-north-4.myhuaweicloud.com/triton-ascend/20261105160244/triton_ascend-3.6.0%2Bdev20261105160244-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_34_aarch64.whl)<br/>(x86_64 host: replace aarch64 with x86_64)</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>SGLang NPU Kernel</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>2026.11.0.post17</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}><a href="https://github.com/sgl-project/sgl-kernel-npu/releases/tag/2026.11.0.post17">sgl-kernel-npu releases</a></td>
    </tr>
  </tbody>
</table>

  </Tab>
  <Tab title="950PR/DT Series">

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "34%"}} />
    <col style={{width: "33%"}} />
    <col style={{width: "33%"}} />
  </colgroup>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.02)"}}>Component</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.05)"}}>Version</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.02)"}}>Obtain Method</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>HDK</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>26.2.0</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}><a href="https://www.hiascend.com/hardware/firmware-drivers?ids=d803%2Cbcc87fc38cd74df28cf5c415cf2aea75%2C31%2CAArch64%2Coffline_run_file">HDK driver download</a></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>CANN</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>9.2.0</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}><a href="#obtain-cann-image">Obtain Images</a></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>TorchNPU</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>2.13.0</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}><a href="https://gitcode.com/Ascend/pytorch/releases">TorchNPU releases</a></td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>MemFabric-Hybrid</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>1.5.0.dev20261127</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>`pip install memfabric-hybrid==1.5.0.dev20261127 --index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/`</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>Triton</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>3.6.0+dev20261105160244</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>[triton_ascend-3.6.0+dev20261105160244](https://ascend-triton-open.obs.cn-north-4.myhuaweicloud.com/triton-ascend/20261105160244/triton_ascend-3.6.0%2Bdev20261105160244-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_34_aarch64.whl)<br/>(x86_64 host: replace aarch64 with x86_64)</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>SGLang NPU Kernel</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>2026.11.0.post17</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}><a href="https://github.com/sgl-project/sgl-kernel-npu/releases/tag/2026.11.0.post17">sgl-kernel-npu releases</a></td>
    </tr>
  </tbody>
</table>

  </Tab>
</Tabs>

### DeepSeek-V4.1 on Ascend910

On Ascend910 (`ascend910_93`, architecture `2201`), the low-ratio attention
backend needs five `sgl-kernel-npu` operators:
`sparse_flash_mla`, `sparse_flash_mla_metadata`, `lightning_indexer_v2` (including
candidate selection), `sparse_lightning_indexer`, and `compressor_v2`. A wheel
with only the Python wrappers is not sufficient. This requirement is specific
to DeepSeek-V4.1 on this target; it does not change the general installation matrix above.

To build the [CANN 9.2.0 operator bundle](https://github.com/sgl-project/sgl-kernel-npu/blob/9503fb118bf919bc35be1756b2f713587fc2f272/third_party/profiles/cann-9.2.0/ops_transformer.json),
start from a fresh checkout of that kernel revision on Ascend910 with CANN 9.2.0 and
its environment loaded. The [CompressorV2 component tests](https://github.com/sgl-project/sgl-kernel-npu/pull/958)
used Python 3.12.15 and torch/torch-npu 2.13.0. From the kernel repository root, run:

```bash
python3 setup.py --arch-version 2201 --ops all --artifact wheel --third-party ops_transformer -j8
python3 -m pip install --no-deps --force-reinstall output/sgl_kernel_npu-*.whl
```

Some torch/torch-npu 2.13.0 builds register conflicting Dynamo rules for seed functions after
`transfer_to_npu`. Before serving, check the **runtime image** in a fresh process:

```bash
python3 -c 'import torch, torch_npu; from torch_npu.contrib import transfer_to_npu; from torch._dynamo import trace_rules as r; r.clear_lru_cache(); r.get_torch_obj_rule_map()'
```

If this raises `Duplicate torch object` for `manual_seed` or `manual_seed_all`, use a matching
TorchNPU build with consistent rules for the aliased CUDA/NPU functions. Rebuilding the operator wheel does not fix it.

If imports succeed but a native operator is missing or has the wrong signature,
test the installed wheel on the target device before starting the server:

```bash
python3 -m pytest -rs --enable-perf=false tests/python/operators/attention/test_sparse_flash_mla.py \
  tests/python/operators/indexer/test_lightning_indexer_v2.py \
  tests/python/operators/attention/test_compressor_v2.py
```

### Obtain CANN Image

<Warning>
Ensure sufficient disk space before pulling images. Each Docker image requires at least **30GB** of free space.
</Warning>

You can obtain the dependency of a specified version of CANN through an image.

<Tabs>
  <Tab title="A3 Series">

```bash Command
docker pull quay.io/ascend/cann:9.2.0-a3-ubuntu22.04-py3.12
```

  </Tab>
  <Tab title="950PR/DT Series">

```bash Command
docker pull quay.io/ascend/cann:9.2.0-950-ubuntu22.04-py3.12
```

  </Tab>
</Tabs>

## Preparing the Running Environment

Pick one of the two methods below based on your situation:

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "38%"}} />
    <col style={{width: "62%"}} />
  </colgroup>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.02)"}}>Method</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.05)"}}>Recommended scenarios</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}><a href="#method-2-using-docker-image">Using Docker Image</a></td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>New to SGLang on NPU, or deploying a serving environment</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}><a href="#method-1-installing-from-source-with-prerequisites">Installing from source with prerequisites</a></td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>Developing or debugging SGLang, or pinning/customizing component versions</td>
    </tr>
  </tbody>
</table>

**For most users, the Docker image is the recommended path.** It is the most convenient option: the matched component
set from the [version mapping table](#component-version-mapping-for-sglang) comes pre-installed, and validated image
builds are tested as a whole. Installing from source is the more flexible option: you choose every component version
and control the build yourself, with no prebuilt binaries you cannot inspect. Whichever path you take, strictly follow
the version mapping table and do not mix versions across CANN sets.

### Method 1: Installing from source with prerequisites

These commands follow the component versions of the published B060 images in the [version mapping table](#component-version-mapping-for-sglang). The source build uses MemFabric-Hybrid `1.5.0.dev20261127` with Mooncake Transfer Engine for MemFabric `0.3.14`. Follow the [NPU Dockerfile](https://github.com/sgl-project/sglang/blob/main/docker/npu.Dockerfile) for the torch_npu Dynamo patch, runtime libraries, and libmmpa loader setup.

#### Python Version

**The CANN 9.2.0 set requires `python==3.12`.** If you don't want to break
system pre-installed Python, try installing with [conda](https://github.com/conda/conda).

```bash Command
conda create --name sglang_npu python=3.12
conda activate sglang_npu
```

**Note on Anaconda repository restrictions**

If you encounter an error like "Terms of Service have not been accepted" during the conda create step, the default Anaconda repository is blocking package downloads. To resolve this, configure a mirror (e.g., Tsinghua Open Source Mirror):

```bash Command
# Add Tsinghua mirrors
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/
conda config --set show_channel_urls yes
conda config --remove channels defaults
```

Edit the system-level conda config to remove any hardcoded defaults, e.g., `vi ~/miniconda3/.condarc`.
Then remove the failed environment and recreate it:

```bash Command
conda clean -i
conda env remove -n sglang_npu
conda create --name sglang_npu python=3.12
conda activate sglang_npu
```

#### CANN

Prior to starting work with SGLang on Ascend, you need to install CANN Toolkit, Kernels operator package and NNAL version 9.2.0. Check the [installation guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920/softwareinst/instg/instg_0008.html?OS=openEuler&InstallType=local).

#### MemFabric-Hybrid

If you want to use PD disaggregation mode, you need to install MemFabric-Hybrid. MemFabric-Hybrid is a drop-in replacement of Mooncake Transfer Engine that enables KV cache transfer on Ascend NPU clusters.

```bash Command
pip install memfabric-hybrid==1.5.0.dev20261127 --index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/
pip install --no-deps "https://github.com/kvcache-ai/Mooncake/releases/download/v0.3.14/mooncake_transfer_engine_memfabric-0.3.14-cp312-cp312-manylinux_2_35_$(uname -m).whl"

# Install the device-specific MemFabric kernels:
SOC_VERSION=A3  # Use A5 for 950PR/DT Series.
mfcli kernel install --soc-version "$SOC_VERSION"
```

#### PyTorch and PyTorch Framework Adapter on Ascend

```bash Command
pip install torch==2.13.0 torchvision==0.28.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
pip install "https://gitcode.com/Ascend/pytorch/releases/download/v26.2.0-pytorch2.13.0/torch_npu-2.13.0-cp312-cp312-manylinux_2_28_$(uname -m).whl"
```

If you are using other versions of `torch` and install `torch_npu`, check [installation guide](https://github.com/Ascend/pytorch/blob/master/README.md).

After the installation, verify that PyTorch can compute on the NPUs — it should print `True`, then a small tensor
computed on the device:

```bash Command
python3 -c "import torch; print(torch.npu.is_available()); x = torch.arange(1, 5, dtype=torch.float32).npu(); print(x * x)"
```

The expected second line is `tensor([1., 4., 9., 16.], device='npu:0')` — the squares of `1, 2, 3, 4`, computed on the
device. You may also see some compatibility warnings caused by device differences; they are safe to ignore.

#### Triton on Ascend

We provide our own implementation of Triton for Ascend.

```bash Command
ARCH=$(uname -m)
pip install "https://ascend-triton-open.obs.cn-north-4.myhuaweicloud.com/triton-ascend/20261105160244/triton_ascend-3.6.0%2Bdev20261105160244-cp312-cp312-manylinux_2_27_${ARCH}.manylinux_2_34_${ARCH}.whl"
```

For installation of Triton on Ascend nightly builds or from sources, follow [installation guide](https://github.com/triton-lang/triton-ascend/blob/main/docs/en/installation_guide.md).

#### SGLang NPU Kernel

Download the [2026.11.0.post17 release](https://github.com/sgl-project/sgl-kernel-npu/releases/tag/2026.11.0.post17) for PyTorch 2.13.0, Python 3.12, CANN 9.2.0, your host architecture, and your device. Follow the [installation guide](https://github.com/sgl-project/sgl-kernel-npu/blob/main/python/sgl_kernel_npu/README.md).

<Note>
Gemma-family models (including Qwen3.5) call `sgl_kernel_npu.norm.gemma_rmsnorm`,
whose implementation is chosen when the wheel is built: the native `torch_npu`
operator for A2/A3 Series, and ACLNN RMSNorm for 950PR/DT Series, which does not
register that operator. **950PR/DT Series must install the `950` release
package** (`950` appears in the asset name), or build from source with
`bash build.sh -a kernels Ascend950PR_9599`, the target that package is built
with. On 950PR/DT, an `a2` or `a3` package fails on the first Gemma forward,
and so does a package from a release that predates this module; check with
`python -c "import sgl_kernel_npu.norm.gemma_rmsnorm"`.
</Note>

#### DeepEP-compatible Library

We provide a DeepEP-compatible Library as a drop-in replacement of deepseek-ai's DeepEP library. Check
the [installation guide](https://github.com/sgl-project/sgl-kernel-npu/blob/main/python/deep_ep/README.md).
It is optional and needed only when serving MoE models with expert parallelism through
`--moe-a2a-backend deepep`; plain TP deployments can skip it.

#### Additional dependencies

```bash Command
# libGL
apt update
apt install libgl1 libglib2.0-0

# ensure setuptools contains pkg_resources module
pip install "setuptools<80"
```

#### Installing SGLang from source

```bash Command
# Use the last release branch
git clone https://github.com/sgl-project/sglang.git
cd sglang
mv python/pyproject_npu.toml python/pyproject.toml
pip install -e python[all_npu]
```

### Method 2: Using Docker Image

#### Install Ascend Docker Runtime

The container commands in this documentation rely on
[Ascend Docker Runtime](https://www.hiascend.com/document/detail/en/mindcluster/latest/clustersched/schedulingug/docs/en/scheduling/01_introduction/01_component_description.md#ascend-docker-runtime) on the host.
It is a container runtime plugin (an OCI prestart hook) that reads the `ASCEND_VISIBLE_DEVICES` environment variable
passed to `docker run`: it binds the selected NPU device nodes (including `/dev/davinci_manager` and `/dev/hisi_hdc`)
into the container and mounts the host driver dependencies the NPU stack needs. Without the runtime,
`ASCEND_VISIBLE_DEVICES` is ignored and none of this is mounted automatically.

Install it once per host as `root` (skip this step if the host already has it). Download the `.run` package
from the [MindCluster releases page](https://gitcode.com/Ascend/mind-cluster/releases), then:

```bash Command
# ============================================================
# Before running, replace the following placeholders:
#   <version>: Ascend Docker Runtime package version you downloaded
#   <arch>: host architecture, e.g. aarch64 or x86_64
# ============================================================

chmod u+x Ascend-docker-runtime_<version>_linux-<arch>.run
./Ascend-docker-runtime_<version>_linux-<arch>.run --install
systemctl daemon-reload && systemctl restart docker
```

Verify that the runtime is registered as Docker's default runtime:

```bash Command
docker info --format 'default={{.DefaultRuntime}}'
```

The output must be `default=ascend`. If it prints `default=runc`:

1. If the `Runtimes:` line of `docker info` lists `ascend`, either pass `--runtime ascend` to every `docker run`,
or set `"default-runtime": "ascend"` in `/etc/docker/daemon.json` and restart Docker.
2. If `ascend` is missing from `Runtimes:`, rerun the installation above and restart Docker.

<Note>
Use a **release** package from the releases page, not a pre-release or beta build. If `docker run` fails with
`ascend-docker-cli: /usr/lib64/libc.so.6: version 'GLIBC_2.38' not found`, the installed package was built against a
newer glibc than the host provides. See
[Container fails to start with a GLIBC version error](#container-fails-to-start-with-a-glibc-version-error).
</Note>

**What the runtime handles and what stays in the command:**

| Handled automatically by the runtime | Still set by the `docker run` command |
|---|---|
| NPU device nodes (`/dev/davinci*`, `/dev/davinci_manager`, `/dev/hisi_hdc`) for the ids in `ASCEND_VISIBLE_DEVICES` | The image tag |
| Driver libraries (`/usr/local/Ascend/driver/lib64`, `/usr/local/Ascend/driver/include`) | The device ids in `ASCEND_VISIBLE_DEVICES`: `0-15` for a full A3 Series node (ids identify dies, see the [glossary](/docs/hardware-platforms/ascend-npus/reference/glossary#hardware)), `0-7` for a full 950PR/DT Series node |
| `/usr/local/dcmi`, `/usr/local/bin/npu-smi`, `/var/queue_schedule` | Extra mounts such as `/usr/local/Ascend/driver`, `/usr/local/Ascend/firmware`, `/etc/ascend_install.info`, `/usr/local/sbin`, model weights, and the HF cache |

`ASCEND_VISIBLE_DEVICES` accepts a single ID (`0`), a comma-separated list (`0,1`), an inclusive range (`0-15`),
a mixed form (`0-3,7`), and `void` for a container without any NPU.

If the runtime cannot be installed on the host (for example, no `root` access), containers can still be started
with explicit `--device` and `--volume` flags — see
[Running containers without Ascend Docker Runtime](/docs/hardware-platforms/ascend-npus/faq#9-running-containers-without-ascend-docker-runtime) in the FAQ.

#### Obtain Image

You can download the SGLang image or build an image based on Dockerfile to obtain the Ascend NPU image.

<Warning>
Ensure sufficient disk space before pulling images. Each Docker image requires at least **30GB** of free space. If you need to download model weights, check the model size at [ModelScope](https://www.modelscope.cn/models) to reserve enough space.
</Warning>

1. Download SGLang image

<Tip>
We publish both **stable releases** and **daily builds**. Choose a stable release tag if you prefer a validated version, or a daily build tag if you need the latest development changes. Daily builds can be found at [quay.io/ascend/sglang](https://quay.io/ascend/sglang), e.g., `quay.io/ascend/sglang:main-cann9.2.0-a3` (A3 Series) and `quay.io/ascend/sglang:main-cann9.2.0-950` (950PR/DT Series).

CANN 9.2.0 has no stable release yet, so use a validated build for now. The `cann9.2.0-<device>-B<NN>` tags (e.g., `cann9.2.0-a3-B060`, `cann9.2.0-950-B060`) are validated builds rather than stable releases; they stand in until a stable release is published. The exact component versions inside each build are listed in the [image dependency manifest](https://ascend.github.io/sglang/) — see for example the `cann9.2.0-950-B060` entry for the 950PR/DT Series.

Starting with v1.0.1, SGLang's own NPU images are published to [`lmsysorg/sglang-npu`](https://hub.docker.com/r/lmsysorg/sglang-npu/tags) (stable) and [`lmsysorg/sglang-npu-nightly`](https://hub.docker.com/r/lmsysorg/sglang-npu-nightly/tags) (daily `main-cann<ver>-<device>`); earlier images, including the validated builds below, stay in `lmsysorg/sglang`. See [Docker image repositories](/docs/get-started/install#docker-image-repositories).

{/* TODO: Interim explanation (CANN 9.2.0 has no stable release yet). Remove it and switch the tags below to the stable release once it is published. */}
</Tip>

<Tabs>
  <Tab title="A3 Series">

```bash Command
docker pull swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B060
```

  </Tab>
  <Tab title="950PR/DT Series">

```bash Command
docker pull swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-950-B060
```

  </Tab>
</Tabs>

2. Build an image based on Dockerfile

The Dockerfile clones SGLang from GitHub during the build and does not use the local checkout, which only provides
`npu.Dockerfile`. Pass `SGLANG_TAG` to build a specific branch or tag.

```bash Command
# Clone the SGLang repository to obtain the Dockerfile
git clone https://github.com/sgl-project/sglang.git
cd sglang/docker

# Build the docker image
# Required arguments:
#   TARGETARCH: target architecture, e.g., amd64, arm64
#   DEVICE_TYPE: target hardware, a3 or 950. The Dockerfile defaults to 950, so A3 Series builds must set a3.
# Optional arguments:
#   SGLANG_TAG: SGLang branch or tag to clone, e.g., main (default)
#   CANN_VERSION: CANN version, e.g., 9.2.0 (default)
#   SGLANG_KERNEL_NPU_TAG: sgl-kernel-npu release tag (default 2026.11.0.post17)
# If there are network errors, please modify the Dockerfile to add ARG HTTP_PROXY/HTTPS_PROXY and set them as ENV.
docker build \
    --build-arg TARGETARCH=<arch_tag> \
    --build-arg DEVICE_TYPE=<a3|950> \
    --build-arg SGLANG_TAG=<branch_or_tag> \
    -t <image_name> -f npu.Dockerfile .
```

#### Create Docker Container

**Notice:** `--privileged` and `--network=host` are required by RDMA, which is typically needed by Ascend NPU clusters.

The `drun` aliases below require [Ascend Docker Runtime](#install-ascend-docker-runtime) on the host and select
all NPUs of the node with `ASCEND_VISIBLE_DEVICES`.

Model weights: set `HF_TOKEN` to download automatically, or replace the model ID in `--model-path` with a local
weights path — see [How do I provide model weights?](#how-do-i-provide-model-weights) in the FAQ.

<Tabs>
  <Tab title="A3 Series">

```bash Command
# ============================================================
# Before running, replace the following placeholders:
#   <secret>: your Hugging Face access token
#   <image_name>: SGLang container image
# ============================================================

# Create a shortcut 'drun' to launch a privileged Docker container
# ASCEND_VISIBLE_DEVICES=0-15 selects all 16 dies of a full A3 Series node
alias drun='docker run -it --rm --privileged --network=host --ipc=host --shm-size=16g \
    --env ASCEND_VISIBLE_DEVICES=0-15 \
    --volume /usr/local/sbin:/usr/local/sbin --volume /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    --volume /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
    --volume /etc/ascend_install.info:/etc/ascend_install.info \
    --volume ~/.cache/:/root/.cache/'

# The container runs with the '--rm' flag, so it will be automatically removed after the command finishes (including Ctrl+C)
drun --env "HF_TOKEN=<secret>" \
    <image_name> \
    python3 -m sglang.launch_server --model-path meta-llama/Llama-3.1-8B-Instruct --attention-backend ascend
```

  </Tab>
  <Tab title="950PR/DT Series">

```bash Command
# ============================================================
# Before running, replace the following placeholders:
#   <secret>: your Hugging Face access token
#   <image_name>: SGLang container image
# ============================================================

# Create a shortcut 'drun' to launch a privileged Docker container
# ASCEND_VISIBLE_DEVICES=0-7 selects all 8 dies of a full 950PR/DT Series node
# ASCEND_USE_FIA=1 is required on the 950PR/DT Series
alias drun='docker run -it --rm --privileged --network=host --ipc=host --shm-size=16g \
    --env ASCEND_USE_FIA=1 \
    --env ASCEND_VISIBLE_DEVICES=0-7 \
    --volume /usr/local/sbin:/usr/local/sbin --volume /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    --volume /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
    --volume /etc/ascend_install.info:/etc/ascend_install.info \
    --volume ~/.cache/:/root/.cache/'

# The container runs with the '--rm' flag, so it will be automatically removed after the command finishes (including Ctrl+C)
drun --env "HF_TOKEN=<secret>" \
    <image_name> \
    python3 -m sglang.launch_server --model-path meta-llama/Llama-3.1-8B-Instruct --attention-backend ascend
```

  </Tab>
</Tabs>

<Tip>
SGLang will serve on `http://127.0.0.1:30000` by default. You can change the host and port by `--host` and `--port` parameters.
</Tip>

## System Settings

### CPU performance power scheme

The default power scheme on Ascend hardware is `ondemand` which could affect performance. Changing it to `performance` is recommended.

```bash Command
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor

# Make sure changes are applied successfully
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor # shows performance
```

### Disable NUMA balancing

The kernel's background NUMA page migration adds memory-bandwidth overhead and latency jitter to SGLang's large resident
working set (weights and KV cache); disabling it keeps serving latency stable.

```bash Command
sudo sysctl -w kernel.numa_balancing=0
# Check
cat /proc/sys/kernel/numa_balancing # shows 0
```

### Prevent swapping out system memory

```bash Command
sudo sysctl -w vm.swappiness=10

# Check
cat /proc/sys/vm/swappiness # shows 10
```

## Running SGLang Service

### Running Service For Large Language Models

Pick a deployment mode based on your workload:

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "18%"}} />
    <col style={{width: "50%"}} />
    <col style={{width: "32%"}} />
  </colgroup>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.02)"}}>Mode</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.05)"}}>Characteristics</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.02)"}}>Recommended scenarios</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>PD mixed</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>Prefill and decode in one server: single process, no router, requests go straight to the server; heavy prefill batches share hardware with decode and can raise inter-token latency</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>Getting started, small to medium scale, no strict inter-token-latency requirement</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>PD disaggregation</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>Dedicated prefill and decode pools behind a router, KV cache transferred over the network (requires <a href="#memfabric-hybrid">MemFabric-Hybrid</a>); each phase scales and tunes independently, at the cost of more components and nodes</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>Large scale, long prompts, high concurrency, where stable inter-token latency matters</td>
    </tr>
  </tbody>
</table>

#### PD Mixed Scene

Model weights: set `HF_TOKEN` to download automatically, or replace the model ID in `--model-path` with a local
weights path — see [How do I provide model weights?](#how-do-i-provide-model-weights) in the FAQ.

<Tabs>
  <Tab title="A3 Series">

```bash Command
# Enabling CPU Affinity
export SGLANG_SET_CPU_AFFINITY=1
python3 -m sglang.launch_server \
  --model-path meta-llama/Llama-3.1-8B-Instruct \
  --attention-backend ascend \
  --host 127.0.0.1 \
  --port 30000
```

  </Tab>
  <Tab title="950PR/DT Series">

```bash Command
# Enabling CPU Affinity
export SGLANG_SET_CPU_AFFINITY=1
# ASCEND_USE_FIA=1 is required on the 950PR/DT Series
export ASCEND_USE_FIA=1
python3 -m sglang.launch_server \
  --model-path meta-llama/Llama-3.1-8B-Instruct \
  --attention-backend ascend \
  --host 127.0.0.1 \
  --port 30000
```

  </Tab>
</Tabs>

The example above uses `meta-llama/Llama-3.1-8B-Instruct`. To run another model, change the `--model-path` value and
make sure it is listed in [Supported Models](/docs/hardware-platforms/ascend-npus/reference/support_models).

#### PD Disaggregation Scene

PD disaggregation requires the prefill server, the decode server, and the router to communicate with one another.
Make sure the hosts can reach one another over the network and that the `PREFILL_IP:FREE_PORT` store address is
accessible from every node. The example below runs all three on a single machine, each using its own port and NPU
(via `--base-gpu-id`); the same steps apply to a multi-node cluster, provided the hosts can reach one another.

1. Launch Prefill Server

Model weights: set `HF_TOKEN` to download automatically, or replace the model ID in `--model-path` with a local
weights path — see [How do I provide model weights?](#how-do-i-provide-model-weights) in the FAQ.

<Tabs>
  <Tab title="A3 Series">

```bash Command
# Enabling CPU Affinity
export SGLANG_SET_CPU_AFFINITY=1

# PREFILL_IP: IP address of the first Prefill Server
# FREE_PORT: any available port
# all SGLang servers need to be configured with the same PREFILL_IP and FREE_PORT
export ASCEND_MF_STORE_URL="tcp://PREFILL_IP:FREE_PORT"
python3 -m sglang.launch_server \
    --model-path meta-llama/Llama-3.1-8B-Instruct \
    --disaggregation-mode prefill \
    --disaggregation-transfer-backend ascend \
    --disaggregation-bootstrap-port 8995 \
    --attention-backend ascend \
    --device npu \
    --base-gpu-id 0 \
    --tp-size 1 \
    --host 127.0.0.1 \
    --port 30001
```

  </Tab>
  <Tab title="950PR/DT Series">

```bash Command
# Enabling CPU Affinity
export SGLANG_SET_CPU_AFFINITY=1
# ASCEND_USE_FIA=1 is required on the 950PR/DT Series
export ASCEND_USE_FIA=1
# PD disaggregation transfer protocol on the 950PR/DT Series
export ASCEND_MF_TRANSFER_PROTOCOL="device_urma"

# PREFILL_IP: IP address of the first Prefill Server
# FREE_PORT: any available port
# all SGLang servers need to be configured with the same PREFILL_IP and FREE_PORT
export ASCEND_MF_STORE_URL="tcp://PREFILL_IP:FREE_PORT"
python3 -m sglang.launch_server \
    --model-path meta-llama/Llama-3.1-8B-Instruct \
    --disaggregation-mode prefill \
    --disaggregation-transfer-backend ascend \
    --disaggregation-bootstrap-port 8995 \
    --attention-backend ascend \
    --device npu \
    --base-gpu-id 0 \
    --tp-size 1 \
    --host 127.0.0.1 \
    --port 30001
```

  </Tab>
</Tabs>

2. Launch Decode Server

Model weights: set `HF_TOKEN` to download automatically, or replace the model ID in `--model-path` with a local
weights path — see [How do I provide model weights?](#how-do-i-provide-model-weights) in the FAQ.

<Tabs>
  <Tab title="A3 Series">

```bash Command
# PREFILL_IP: IP address of the first Prefill Server
# FREE_PORT: any available port
# all SGLang servers need to be configured with the same PREFILL_IP and FREE_PORT
export ASCEND_MF_STORE_URL="tcp://PREFILL_IP:FREE_PORT"
python3 -m sglang.launch_server \
    --model-path meta-llama/Llama-3.1-8B-Instruct \
    --disaggregation-mode decode \
    --disaggregation-transfer-backend ascend \
    --attention-backend ascend \
    --device npu \
    --base-gpu-id 1 \
    --tp-size 1 \
    --host 127.0.0.1 \
    --port 30002
```

  </Tab>
  <Tab title="950PR/DT Series">

```bash Command
# ASCEND_USE_FIA=1 is required on the 950PR/DT Series
export ASCEND_USE_FIA=1
# PD disaggregation transfer protocol on the 950PR/DT Series
export ASCEND_MF_TRANSFER_PROTOCOL="device_urma"

# PREFILL_IP: IP address of the first Prefill Server
# FREE_PORT: any available port
# all SGLang servers need to be configured with the same PREFILL_IP and FREE_PORT
export ASCEND_MF_STORE_URL="tcp://PREFILL_IP:FREE_PORT"
python3 -m sglang.launch_server \
    --model-path meta-llama/Llama-3.1-8B-Instruct \
    --disaggregation-mode decode \
    --disaggregation-transfer-backend ascend \
    --attention-backend ascend \
    --device npu \
    --base-gpu-id 1 \
    --tp-size 1 \
    --host 127.0.0.1 \
    --port 30002
```

  </Tab>
</Tabs>

3. Launch Router

The router is the `sgl-router` binary. It is pre-installed in the Docker image at `/usr/local/bin/sgl-router`; otherwise
install it with `pip install sgl-router`, or see
[installing sgl-router](/docs/advanced_features/dp_dpa_router_guide#quick-start-for-sgl-router) for the container image
and building from source.

```bash Command
sgl-router \
    --model-id meta-llama/Llama-3.1-8B-Instruct \
    --no-tokenizer \
    --worker-urls http://127.0.0.1:30001 http://127.0.0.1:30002 \
    --host 127.0.0.1 \
    --port 30000
```

<Note>
`--worker-urls` lists the prefill and decode servers together: the router reads each server's role and the prefill
bootstrap port from the server itself. `--model-id` must match the servers' model name, which is their
`--served-model-name`, or their `--model-path` when that flag is not set. `--no-tokenizer` leaves tokenization to the
servers. Wait for `curl http://127.0.0.1:30000/readiness` to return HTTP 200, which means both servers are registered.
</Note>

### Running Service For Multimodal Language Models

#### PD Mixed Scene

Model weights: set `HF_TOKEN` to download automatically, or replace the model ID in `--model-path` with a local
weights path — see [How do I provide model weights?](#how-do-i-provide-model-weights) in the FAQ.

<Tabs>
  <Tab title="A3 Series">

```bash Command
python3 -m sglang.launch_server \
    --model-path Qwen/Qwen3-VL-30B-A3B-Instruct \
    --host 127.0.0.1 \
    --port 30000 \
    --tp-size 4 \
    --device npu \
    --attention-backend ascend \
    --mm-attention-backend ascend_attn \
    --disable-radix-cache \
    --trust-remote-code \
    --enable-multimodal \
    --sampling-backend ascend
```

  </Tab>
  <Tab title="950PR/DT Series">

```bash Command
# ASCEND_USE_FIA=1 is required on the 950PR/DT Series
export ASCEND_USE_FIA=1
python3 -m sglang.launch_server \
    --model-path Qwen/Qwen3-VL-30B-A3B-Instruct \
    --host 127.0.0.1 \
    --port 30000 \
    --tp-size 4 \
    --device npu \
    --attention-backend ascend \
    --mm-attention-backend ascend_attn \
    --disable-radix-cache \
    --trust-remote-code \
    --enable-multimodal \
    --sampling-backend ascend
```

  </Tab>
</Tabs>

The example above uses `Qwen/Qwen3-VL-30B-A3B-Instruct`. For other multimodal models, see the multimodal section of
[Supported Models](/docs/hardware-platforms/ascend-npus/reference/support_models#multimodal-language-models).

## Testing the Service

Once the server prints `The server is fired up and ready to roll!` in the logs, it is ready to accept requests.

### Which port to send requests to

The port you use depends on your deployment mode:

| Scenario | Where to send requests |
|---|---|
| Non-PD (single server) | The server's `--port` (e.g., `30000` in the examples above) |
| Non-PD (multi-node) | The primary node's (`--node-rank 0`) `--port`; do **not** send requests to worker nodes |
| PD disaggregation | The router's `--port` (e.g., `30000` in the examples above); do **not** send requests directly to prefill or decode servers |

<Tip>
SGLang defaults to port `30000` when `--port` is not specified. The examples in this guide use explicit ports for clarity.
</Tip>

### Health Check

```bash Command
curl http://127.0.0.1:30000/health
```

A successful response returns HTTP 200 with an empty body. On the PD router, `/health` only shows that the router is
up; use `/readiness` to check that the prefill and decode servers are registered.

### Generate (Native Endpoint)

```bash Command
curl http://127.0.0.1:30000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "text": "What is the capital of France?",
    "sampling_params": {"temperature": 0, "max_new_tokens": 128}
  }'
```

The expected output should contain "Paris".

### Chat Completions (OpenAI-Compatible)

```bash Command
curl http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "messages": [{"role": "user", "content": "What is the capital of France?"}]
  }'
```

Some models return responses accompanied by thinking process content. To disable this output, configure parameters as follows:

```bash Command
curl http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Eco-Tech/Qwen3.5-27B-w8a8-mtp",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

The expected output should contain "Paris".

### Multimodal Chat Completions

<Note>
The image URL in the example below references an external resource (`raw.githubusercontent.com`). Make sure the server has internet access so the image can be downloaded at inference time. Alternatively, you can use a locally accessible URL or base64-encoded image data.
</Note>

```bash Command
curl http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-VL-30B-A3B-Instruct",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "https://raw.githubusercontent.com/sgl-project/sglang/main/examples/assets/example_image.png"}},
        {"type": "text", "text": "Describe this image."}
      ]
    }]
  }'
```

## FAQ

### How do I provide model weights?

The launch commands in this guide pass a Hugging Face model ID (e.g., `meta-llama/Llama-3.1-8B-Instruct`) to
`--model-path`. Pick one way to provide the weights:

- **Automatic download**: export `HF_TOKEN` (required for gated models such as Llama) and let SGLang download the
  weights from Hugging Face on first launch; they are cached under `~/.cache/huggingface` and reused afterwards.
- **Pre-downloaded weights**: download the weights to the machine yourself, then replace the model ID in the commands
  with the local weights path, e.g., `--model-path /path/to/Llama-3.1-8B-Instruct`.

When running in Docker, the `drun` alias mounts `~/.cache/` from the host, so weights already in the host's Hugging
Face cache are visible inside the container.

### Container fails to start with a GLIBC version error

After installing Ascend Docker Runtime, `docker run` fails in the prestart hook:

```text
docker: Error response from daemon: OCI runtime create failed: runc create failed: unable to start container process:
error during container init: error running hook 0:/usr/local/Ascend/Ascend-Docker-Runtime/ascend-docker-hook, ...:
/usr/local/Ascend/Ascend-Docker-Runtime/ascend-docker-cli: /usr/lib64/libc.so.6: version `GLIBC_2.38' not found
(required by /usr/local/Ascend/Ascend-Docker-Runtime/ascend-docker-cli)
```

The `ascend-docker-cli` binary in the installed package was built against a newer glibc than the host provides, so the
hook cannot run. Replace the package with a compatible one:

1. Check which package you downloaded from the [MindCluster releases page](https://gitcode.com/Ascend/mind-cluster/releases):
   - If it is a pre-release or beta build (tagged pre-release, or with `beta` in the package name), install the latest
     release instead. It is marked with a green **Latest version** tag.
   - If it is already the latest release, it may target a newer OS than the host. Install a slightly older release
     instead.
2. Rerun the [installation commands](#install-ascend-docker-runtime) with the replacement package, restart Docker, and
   start the container again.

## Next Steps

For mainstream models, we provide step-by-step deployment tutorials and tuned, best-practice launch scripts — see
[Model Tutorials](/docs/hardware-platforms/ascend-npus/model-deployment/tutorials) and
[Best Practices](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices).
