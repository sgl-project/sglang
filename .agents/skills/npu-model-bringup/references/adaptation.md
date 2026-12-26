# Adaptation and service workers

Only the assigned task, files and trial. Do not delegate, change acceptance criteria or control another worker's service. Read the model cookbook under `docs/cookbook/`, record any deviations and follow required component rules before editing. Use the pinned serving revision. Keep raw output under your trial and send only the outcome and evidence paths to PM.

## S2 CPU adaptation

Start with the S1 gap, source location and smallest discriminating test. Reuse prior scans and KB findings. Check the actual model registration, config, tensor keys and per-projection precision required by this gap. For missing loader, quantization, operator or configuration support, reproduce the failure, implement the smallest compatible text path and rerun the failed check. Preserve packing, activation math, cache semantics and required weights. Explain every exclusion.

Save the probe **before** running it. Capture stderr, the real producer exit code (`pipefail` when using pipelines), logs, patch and SHA256. If a mock or test harness fails, distinguish that from a runtime defect. A zero shell exit or successful meta-model build is not proof of real loading. Give PM the exact next device check, not a speculative pass. Related repository guides include `@speculative-naming`, `@large-class-style`, `@env-var-conventions`, `@kernel-organization` and `@write-sglang-test` where applicable.

## S3 service and evidence

1. Use the [real serve and P/D examples](../assets/README.md#adapt-the-scripts) as syntax, not defaults. Save copies under `scripts/<full-model-name>/serve/mix/` and `bench/` inside the trial. Use `bash -n`, sync through strict SSH and verify hashes. Never execute them in static-only mode. Keep remote code disabled unless reviewed and explicitly authorized.
2. With an explicit PM assignment and `direct` authorization, check container and image IDs, mounts, code, memory fit, every required device and ports. Start with all authorized logical devices on a compatible topology. No optional graphs, speculation, overlap or fusions on first launch. Keep required operators. Never take over a running task.
3. Use the foreground `exec` script via native Docker. Persist PID, process group, port, command line and startup log in the trial before waiting; notify PM of the job identity. Verify `/health`, `/server_info` and a basic text request. Report actual service exit when stopped. A detached launch or broken SSH connection is not a terminal result.
4. Check assigned [G1–G4 evidence](gates.md#g1-loader--config), including actual load, independent reference, state and concurrent serving. For accuracy use `sgl-eval` with the registered settings. On failure preserve the log, identify the first failing rank or operation and use [triage](gates.md#failure-triage-matrix). Return a minimal reproducer to the code owner. `@sglang-prod-incident-triage` and `@debug-distributed-hang` are optional.
5. Match `tools/config.py` to the actual service. Use only official AISBench. Freeze input and request order, verify the dataset hash, exclude D warmup and report only unprofiled formal results. Apply [per-request checks](gates.md#tuning-checks-s3s5). Keep P and D separate. Do not relaunch or benchmark without ownership. Drain and verify cleanup or explicitly hand the live service to PM before closing.
