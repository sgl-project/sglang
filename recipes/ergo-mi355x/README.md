# Amazon Ergo on MI355X (TP 4, EP 4)

This recipe reproduces the measured AgentX results of this stack with the runtime PR on top (branch
`ergo-mi355x/pr6-runtime`): Amazon Ergo on one MI355X node, using 4 GPUs. It
uses the checkpoint's MXFP4 experts, an FP8 KV cache and the DSpark draft head at block 6.

## Pins

| part | pin |
|---|---|
| image | `lmsysorg/sglang:v1.0.0-rocm720-mi35x@sha256:3b5ee7aef3414f08e61256047b5090df2f9c55a039c975e69effb77e8b4ea827` (Python 3.10, torch 2.9.1+rocm7.2.0, its aiter) |
| SGLang | branch `ergo-mi355x/pr6-runtime` (this PR plus the runtime PR; `serve.sh` uses its `--draft-window-band-tokens` and `--speculative-dspark-draft-window`) |
| sgl-amd-mono | [`MarloweAI/sgl-amd-mono-upstream`](https://github.com/MarloweAI/sgl-amd-mono-upstream) at `e8e49008fc27ce43ac3718fcc0efc0490669814e`: the low-batch layer launches |
| extra packages | `xgrammar==0.2.9 apache-tvm-ffi==0.1.11 sgl-deepseek-recipe==0.2.2` |
| checkpoint | `Amazon-FMR/Ergo` at `5700ec7df58ec686f71aff5705e640c03aa530f9` (626 GB) |
| draft | `Amazon-FMR/Ergo-dspark` at `dd6ea892381880c614a3b6167efb37ebd6dc781f` |
| client | `agentx-harness==1.0.14` (InferenceX `ed72e66277`), dataset `semianalysisai/cc-traces-weka-062126` at `23f152f6f0f9` |

## Setup

```bash
# weights
hf download Amazon-FMR/Ergo --revision 5700ec7df58ec686f71aff5705e640c03aa530f9 --local-dir /models/ergo
hf download Amazon-FMR/Ergo-dspark --revision dd6ea892381880c614a3b6167efb37ebd6dc781f --local-dir /models/ergo-dspark

# code
git clone -b ergo-mi355x/pr6-runtime https://github.com/MarloweAI/sglang-upstream.git /work/sglang
git clone https://github.com/MarloweAI/sgl-amd-mono-upstream.git /work/sgl-amd-mono
git -C /work/sgl-amd-mono checkout e8e49008fc27ce43ac3718fcc0efc0490669814e

# container
docker run -it --rm --device /dev/kfd --device /dev/dri --group-add video --ipc host --shm-size 64g \
  --security-opt seccomp=unconfined --network host -v /models:/models -v /work:/work \
  lmsysorg/sglang:v1.0.0-rocm720-mi35x@sha256:3b5ee7aef3414f08e61256047b5090df2f9c55a039c975e69effb77e8b4ea827

# inside the container: the extra packages, beside the image's
pip install --no-deps --target /work/pydeps xgrammar==0.2.9 apache-tvm-ffi==0.1.11 sgl-deepseek-recipe==0.2.2
```

The measured servers had both checkouts and `/work/pydeps` on `PYTHONPATH`, in that order, ahead of the image's
packages. `serve.sh` does this. Instead of the sgl-amd-mono checkout you can install the package:
`pip install --no-deps "git+https://github.com/MarloweAI/sgl-amd-mono-upstream.git@e8e49008fc27ce43ac3718fcc0efc0490669814e"`.
Then leave `SGL_AMD_MONO_DIR` unset.

**Python.** The image runs Python 3.10, while SGLang `main` declares Python >= 3.11. On this stack the only
3.11-only import the server reaches is `typing.Self` in `python/sglang/srt/sampling/verify_accept.py`; the measured
runs took it from `typing_extensions` (a one-line change of that file, not part of these PRs).

The measured runs used this image, these flags and this environment under a different container runtime. The
`docker`, `pip` and client commands in this README have not been run end to end as written.

## Serve

Use one fresh server per concurrency, on 4 GPUs:

```bash
export HIP_VISIBLE_DEVICES=0,1,2,3 MODEL=/models/ergo DRAFT=/models/ergo-dspark
export SGL_AMD_MONO_DIR=/work/sgl-amd-mono PYDEPS=/work/pydeps
bash /work/sglang/recipes/ergo-mi355x/serve.sh 8        # C = 1, 2, 4, 8, 16, 32 or 64
```

All setups share the base flags in `serve.sh`. On top of them, each concurrency adds:

| C | flags |
|---|---|
| 1, 2, 4, 8, 16 | `--max-running-requests 64 --mem-fraction-static 0.92 --swa-full-tokens-ratio 0.04 --chunked-prefill-size 8192 --max-prefill-tokens 16384 --prefill-decode-interval 96 --prefill-decode-interval-min-bs 1` |
| 16 (`serve.sh 16 chunk16k`), 32 | as above with `--chunked-prefill-size 16384 --prefill-decode-interval 64` |
| 64 | `--max-running-requests 48 --mem-fraction-static 0.935 --swa-full-tokens-ratio 0.03 --chunked-prefill-size 16384 --max-prefill-tokens 16384 --prefill-decode-interval 32 --prefill-decode-interval-min-bs 1` |

Acceptance is simulated at length 3.96 (`SGLANG_SIMULATE_ACC_LEN=3.96 SGLANG_SIMULATE_ACC_METHOD=match-expected
SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`). That is InferenceX's golden acceptance length for Ergo with DSpark
at block 6, thinking on (`inferencex-e2e/infx/golden_al_distribution/ergo-mxfp8__dspark__ergo-dspark__probabilistic-block.yaml`,
key `ergo-mxfp8.thinking_on[6]`, InferenceX `13b95ef563`). The draft still runs, but its tokens are accepted to
that length.

**Lossy prefill MoE, opt-in.** `serve.sh` sets `SGLANG_ERGO_MOE_W4A8=1`: prefill's large-M experts run on
MXFP8 activations (1x32 groups, as NVIDIA's DSpark path does) instead of the lossless BF16 default. Every number here
was measured with it on, GSM8K included (96.74%).

The server builds its Triton and FlyDSL kernels before it reports ready, so nothing compiles during the run. With
warm kernel caches the measured servers were ready in 105 to 463 s. A first start with empty caches takes longer.

## Client

The client is the published InferenceX AgentX client, run as InferenceX's
[standalone guide](https://github.com/SemiAnalysisAI/InferenceX/blob/ed72e66277183aeb2d782c158af2420fbcc00756/inferencex-e2e/docs/agentx-standalone.md)
describes. It needs Python 3.11 to 3.13, so run it outside the server's container (another host works):

```bash
python3 -m venv .venv-agentx && source .venv-agentx/bin/activate
python -m pip install 'agentx-harness==1.0.14' sentencepiece huggingface_hub
bash /work/sglang/recipes/ergo-mi355x/client-tokenizer/make.sh /work/ergo-client-tokenizer
TOKENIZER=/work/ergo-client-tokenizer bash /work/sglang/recipes/ergo-mi355x/client.sh 8 http://SERVER:30000
```

The `agentx` preset sets a 3600 s profile, 10 warm-up requests a lane, seed 42, 393 traces in sequential order, and
trajectory starts between 25% and 75%. At C64 the warm-up alone took 31 min.

**Tokenizer.** The checkpoint's `tokenizer.json` maps literal control text in a prompt (such as `<ctrl0>`) to control
ids, so the client would count prompts differently from the server. `client-tokenizer/make.sh` builds a directory
that loads the checkpoint's SentencePiece model through `tokenization_ergo.py`, with the same encode and decode as
SGLang's `ErgoTokenizer`. The script checks each file's SHA-256.

**Metrics.** `client.sh` prints them from the client's `profile_export_aiperf.json`. They match InferenceX's AgentX
definitions:
- interactivity = 1 / p90 of the per-request full-response inter-token latency;
- tok/s/GPU = all tokens over the run, cached input included, per second and per GPU (4). InferenceX divides by
  the requests' span (first start to last end) where the client's summary uses its benchmark duration; on the
  measured runs the two differ by under 0.5%;
- TTFT p50 / p90.

## Accuracy

```bash
bash /work/sglang/recipes/ergo-mi355x/serve.sh gsm8k     # real acceptance
pip install sgl-eval==0.1.3
sgl-eval run gsm8k --num-examples 1319 --num-threads 64 --base-url http://127.0.0.1:30000/v1 --model ergo \
  --temperature 1.0 --top-p 0.99 --out-dir gsm8k-out
```
