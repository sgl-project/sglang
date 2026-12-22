---
title: "Quickstart"
metatags:
  description: "Quickstart for running SGLang on Ascend NPUs with the official container image, including server launch and test request examples."
---

<Note>
This page covers only the simplest deployment flow using the official container image. For the complete installation guide
across all scenarios (source install, Docker build, system settings, version mapping, etc.),
see [SGLang installation with NPUs support](/docs/hardware-platforms/ascend-npus/getting-started/installation).
</Note>

## Prerequisites

### Supported Devices

- **A3 Series Products** — run `npu-smi info -l`; each NPU reports `Chip Count: 2`.
- **950PR/DT Series Products** — run `npu-smi info -m`; the `Chip Name` column reports `Ascend950PR` or `Ascend950DT`.

For hardware details, see the [Ascend NPU Reference](/docs/hardware-platforms/ascend-npus/reference/glossary#hardware).

<Tip>
If `npu-smi` is reported as `command not found`, the NPU driver is not installed on the host. Start from
[installing the NPU HDK](https://www.hiascend.com/hardware/firmware-drivers?ids=d803%2Cbcc87fc38cd74df28cf5c415cf2aea75%2C31%2CAArch64%2Coffline_run_file).
</Tip>

### Docker

Ensure Docker is installed and the Docker daemon is running on your host machine. Verify with:

```shell Command
docker --version && docker info
```

If Docker is not installed, follow the [official Docker installation guide](https://docs.docker.com/engine/install/) for
your operating system.

## Setup environment using container

<Warning>
Ensure sufficient disk space before proceeding. Run `df -h` to check the available disk space. The Docker image requires
at least **30GB** of free space. If you need to download model weights, check the model size at
[ModelScope](https://www.modelscope.cn/models) to reserve enough space.
</Warning>

<Tip>
We publish both **stable releases** and **daily builds**. Choose a stable release tag if you prefer a validated version,
or a daily build tag if you need the latest development changes. Daily builds can be found at
[quay.io/ascend/sglang](https://quay.io/ascend/sglang), e.g.,
`quay.io/ascend/sglang:main-cann9.2.0-a3` (A3 Series) and `quay.io/ascend/sglang:main-cann9.2.0-950` (950PR/DT Series).
</Tip>

Downloading model weights in advance is optional — SGLang downloads them automatically when the server starts. Weights
downloaded inside the container are cached on the host under `~/.cache/huggingface` via the `~/.cache/` mount in the
`docker run` command below, so they are reused in later containers. If the weights are already available at a local
path (e.g., `/path/to/model`), mount that path into the container by adding
`--volume /path/to/model:/path/to/model` to the `docker run` command below.

The command requires [Ascend Docker Runtime](/docs/hardware-platforms/ascend-npus/getting-started/installation#install-ascend-docker-runtime)
on the host; it selects all NPUs of the node with `ASCEND_VISIBLE_DEVICES`.

<Tabs>
  <Tab title="A3 Series">

```shell Command
export IMAGE=swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B060

docker run -it --rm --privileged --network=host --ipc=host --shm-size=16g \
    --env ASCEND_VISIBLE_DEVICES=0-15 \
    --volume /usr/local/sbin:/usr/local/sbin \
    --volume /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    --volume /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
    --volume /etc/ascend_install.info:/etc/ascend_install.info \
    --volume ~/.cache/:/root/.cache/ \
    --entrypoint=bash \
    $IMAGE
```

  </Tab>
  <Tab title="950PR/DT Series">

```shell Command
export IMAGE=swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-950-B060

# ASCEND_USE_FIA=1 is required on the 950PR/DT Series
docker run -it --rm --privileged --network=host --ipc=host --shm-size=16g \
    --env ASCEND_USE_FIA=1 \
    --env ASCEND_VISIBLE_DEVICES=0-7 \
    --volume /usr/local/sbin:/usr/local/sbin \
    --volume /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    --volume /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
    --volume /etc/ascend_install.info:/etc/ascend_install.info \
    --volume ~/.cache/:/root/.cache/ \
    --entrypoint=bash \
    $IMAGE
```

  </Tab>
</Tabs>

## Usage

The SGLang server is installed in the container by default. You can use `pip show sglang` to check the version.

### Start SGLang server

SGLang will automatically download the model weights from Hugging Face. If the weights were pre-downloaded and mounted
into the container as described above, pass the container-side mount path (the second field of
`--volume <host-path>:<container-path>`) to `--model-path`, e.g., `--model-path /path/to/model`.

```shell Command
# Set HF_ENDPOINT to a mirror site if network is not available
export HF_ENDPOINT=https://hf-mirror.com

# Set your own HF_TOKEN to download restricted models
export HF_TOKEN=<secret>

# Start SGLang server
# It may take several minutes to download the model weights on the first run
sglang serve --model-path Qwen/Qwen2.5-7B-Instruct --attention-backend ascend &
```

Server startup may take several minutes. Once you see output like the following, the server is running.

```log Output
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:30000 (Press CTRL+C to quit)
The server is fired up and ready to roll!
```

### Send a test request

You can do inference using the server:

```shell Command
curl -X POST http://localhost:30000/generate \
    -H "Content-Type: application/json" \
    -d '{
        "text": "The capital of France is",
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": 16
        }
    }'
```

If the "text" field in the response contains "Paris", the server is working as expected.

### Stop server and exit container

The SGLang server is running as a background process. You can send a `SIGINT` signal to stop it.

```shell Command
SGLANG_PID=$(pgrep -f "sglang serve")
kill -SIGINT $SGLANG_PID
```

Wait a few seconds for the server to shut down gracefully. The output should be like the following:

```log Output
INFO:     Shutting down
INFO:     Waiting for application shutdown.
INFO:     Application shutdown complete.
INFO:     Finished server process [<SGLANG_PID>]
```

The server has now stopped. You can verify it with `ps -ef | grep sglang` — the expected output is nothing (no matching process),
then exit the container by pressing `Ctrl+D`.

## Next Steps

- [SGLang installation with NPUs support](/docs/hardware-platforms/ascend-npus/getting-started/installation)
  — Complete installation guide covering source install, Docker build, version mapping, and system settings
- [Model Tutorials](/docs/hardware-platforms/ascend-npus/model-deployment/tutorials)
  — Step-by-step deployment tutorials for mainstream models
- [Best Practices](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices)
  — Tuned, benchmark-proven launch configurations for mainstream models
- [Parameter Tuning](/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning)
  — Performance optimization parameters for SGLang on NPUs
- [Supported Models](/docs/hardware-platforms/ascend-npus/reference/support_models)
  — LLM, multimodal, and embedding models supported on NPUs
