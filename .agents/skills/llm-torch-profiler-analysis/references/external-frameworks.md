# External Framework Live Capture (vLLM, TensorRT-LLM, TokenSpeed)

Use this reference when running live `torch.profiler` capture against `vllm`,
`TensorRT-LLM`, or `TokenSpeed` servers with
`scripts/analyze_llm_torch_profile.py`. Always pass `--no-profile-by-stage` for
these three frameworks.

## vLLM

Launch vLLM with torch profiler enabled (current vLLM defaults
`torch_profiler_with_stack=true`, so only `torch_profiler_dir` is required):

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"/path/to/vllm_profile"}'
```

Run live capture with `--output-dir` matching the server's `torch_profiler_dir`:

```bash
python3 scripts/analyze_llm_torch_profile.py \
  --framework vllm \
  --url http://127.0.0.1:8000 \
  --output-dir /path/to/vllm_profile \
  --num-steps 5 \
  --warmup-steps 10 \
  --no-profile-by-stage \
  --profile-workload both
```

For containerized vLLM runs, mount both the Hugging Face cache and the shared
trace directory into the container (see `scripts/run_vllm_torch_profile_host.sh`).

## TensorRT-LLM

Live capture requires the server to expose `POST /start_profile` and
`POST /stop_profile` with a shared trace path and env vars:

- `TLLM_PROFILE_START_STOP=<start>-<stop>` (e.g. `10-20`)
- `TLLM_TORCH_PROFILE_TRACE=/shared/path/trace.json` (or `.json.gz`)

```bash
python3 scripts/analyze_llm_torch_profile.py \
  --framework trtllm \
  --url http://127.0.0.1:8000 \
  --output-dir /shared/path \
  --num-steps 5 \
  --no-profile-by-stage \
  --profile-workload both
```

Notes:

- If the deployment does not expose profiler control endpoints, run
  `trtllm-serve` (`--backend pytorch`) with `TLLM_PROFILE_START_STOP` and
  `TLLM_TORCH_PROFILE_TRACE`, send requests, and analyze the emitted trace with
  `--input /shared/path/trace.json`.
- If `TLLM_TORCH_PROFILE_TRACE` points to a single fixed file, run
  `scripts/run_trtllm_pytorch_profile_host.sh --stage prefill` and
  `--stage decode` separately so each stage gets its own trace file.
- Upstream TensorRT-LLM `py_executor.py` enables `record_shapes=True` and
  `with_modules=True` without `with_stack=True`. To recover Python locations
  for table-quality triage, generate and mount the override:

```bash
python3 scripts/make_trtllm_py_executor_override.py \
  --source /path/to/original/py_executor.py \
  --output /path/to/py_executor_with_stack.py
```

## TokenSpeed

For servers exposing `POST /start_profile` and `POST /stop_profile`, drive
workload-separated capture with the unified helper:

```bash
python3 scripts/analyze_llm_torch_profile.py \
  --framework tokenspeed \
  --url http://127.0.0.1:8000 \
  --output-dir /path/to/tokenspeed_profile \
  --num-steps 5 \
  --warmup-steps 10 \
  --no-profile-by-stage \
  --profile-workload both \
  --profile-prefix ts-triage
```

The helper sends `output_dir`, `activities: ["CPU", "GPU"]`, `with_stack: true`,
`record_shapes: false`, and `profile_id` (`<prefix>-prefill` / `<prefix>-decode`),
writes per-TP-rank traces such as `ts-triage-prefill-TP-0.trace.json.gz`, and
stops profiling after the probe requests.

Existing traces can be analyzed directly:

```bash
python3 scripts/analyze_llm_torch_profile.py \
  --framework tokenspeed \
  --input /path/to/tokenspeed_profile_dir_or_trace.json.gz
```

Manual HTTP capture and benchmark-driver capture:

```bash
curl -X POST http://127.0.0.1:8000/start_profile \
  -H 'Content-Type: application/json' \
  -d '{"output_dir":"/path/to/profiles","activities":["CPU","GPU"],"with_stack":true,"record_shapes":false,"profile_id":"ts-manual"}'
# send representative workload, then stop (or pass num_steps / profile_by_stage: true)
curl -X POST http://127.0.0.1:8000/stop_profile

tokenspeed bench serve \
  --base-url http://127.0.0.1:8000 \
  --model <model> \
  --dataset-name random \
  --random-input-len 4090 \
  --random-output-len 1 \
  --num-prompts 64 \
  --profile \
  --profile-num-steps 5 \
  --extra-body '{"output_dir":"/path/to/profiles","activities":["CPU","GPU"],"with_stack":true,"profile_id":"ts-bench"}'
```

If `output_dir` is omitted, TokenSpeed falls back to `TOKENSPEED_PROFILER_DIR`
and then `/tmp`. For a quick OpenAI-compatible endpoint probe, run:

```bash
python3 scripts/probe_llm_server.py \
  --framework tokenspeed \
  --url http://127.0.0.1:8000 \
  --requests 6 \
  --max-tokens 48
```

## Two-Trace Triage (Mapping + Formal)

For `vllm`, `trtllm`, or `tokenspeed`, pass `--mapping-input` / `--formal-input`
for existing traces, or `--mapping-url` / `--formal-url` with
`--mapping-output-dir`, `--formal-output-dir`, and `--no-profile-by-stage` for
live servers.
