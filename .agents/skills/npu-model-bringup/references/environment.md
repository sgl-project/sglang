# E0 environment worker

This is one standalone assignment. Do not delegate, read the PM skill, inspect installer code, enumerate tools or probe the host before bootstrap. Work only with the PM's target, run ID and authorized scope. Never load a model, run NPU compute, start a service or enter S1.

## Prepare

1. Locate `$SKILL` as the parent of this guide's `references/` directory. In the assigned private coordinator directory, use `assets/config/e0.example.json` to fill `e0.json`. Keep credentials out. Use the supplied SSH alias, platform and `target.npu_mode` (default `static-only`), dedicated container work root and exact read-only model directory. Codex auto-detects its client; otherwise provide `mindie.client` (e.g. `cc`).
2. For an approved existing container, set `container.name` instead of `image` and `privileged`. For creation require the explicitly approved trusted image, privileged mode, host network and IPC. Never mount a home, parent weights folder or host workspace. Do not invent a container name, replace an existing one or change other tasks. If a required input or permission is missing, report it to PM.
3. Run the command below directly once for setup. Keep the existing sandbox and SSH route. If the authorized installer cannot write its coordinator data or selected client config, report the conflicting scope to the PM before retrying; do not bypass restrictions or add a second sandbox. For inspection **omit `--apply`** and do not write on target. For a requested plan use `--dry-run` **instead of** `--apply`; this is not execution. Optional inputs: [bootstrap options](../assets/README.md#bootstrap).

```bash
python3 -I "$SKILL/scripts/e0/e0_bootstrap.py" --config e0.json --apply --json
```

## Handoff

- The bootstrap owns local MindIE-Agent installation and verification, strict SSH inventory, native Docker, repositories, AISBench, both coordinator KBs and [EvalScope and GPQA-Diamond](../assets/README.md#accuracy). Check the verified image first. Reuse its client when compatible; do not preinstall a duplicate. Record the selected runtime and the offline load of all 198 questions. Never run inference during setup. After installation use MindIE only for knowledge lookup. Do not dump environments. On failure consult only the failing [recovery row](e0-recovery.md). Reconcile attempts before retrying with the same config and `E0_CONTAINER.json`. Keep earlier receipts under distinct names. Never retry unknown work blindly.
- Only a fresh complete `E0_RESULT.json` with `phase=all`, `status=ok` and process exit 0 permits initialization. For a continuing setup, use the verified container ID via SSH and `docker exec` to create a new private `$RUN=<work_root>/<run_id>` and its `scripts`, `reports`, `trials` directories. Do not overwrite an existing run. Write only the initial `CONTEXT.md` using [environment evidence](gates.md#e0-environment-evidence-before-s1). Link the coordinator receipt by path and SHA256; distinguish coordinator KB paths from target paths. Record version, runtime import paths, pinned commits and drift. Leave state transitions, gates and workload decisions to PM.
- Keep the bootstrap receipt and its digest unchanged, including on [handoff failure](e0-recovery.md). Return only: status/exit, receipt path and SHA256 (`sha256sum E0_RESULT.json`), run path and context SHA256 if initialized, blocker or next action. For plans, return `planned` without a receipt. For E0-only/inspection, stop without creating a model run. No installer logs, large inventories or credentials in the response.
