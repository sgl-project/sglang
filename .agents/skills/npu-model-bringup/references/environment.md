# E0 environment worker

Use only the assigned scope and private coordinator directory. No delegation, installer survey, preliminary host probes, inference, service or NPU compute. Do not advance to S1.

## Prepare

Set `$SKILL` to the parent of this guide's `references/` directory. Copy [the example](../assets/config/e0.example.json) to `e0.json` beside the run receipts. Set the authorized SSH alias and route, platform, `target.npu_mode` (default `static-only`), exact model directory and fresh absolute container-local work root. Set `target.alias` to the alias or hostname alone, with `target.user` and `target.port` separate. `target.host` overrides the SSH destination, so omit it when using an alias unless the override and its route are authorized. No credentials in JSON. See [optional settings](../assets/README.md#bootstrap).

For an approved existing container replace `image` and `privileged` with `name`. For creation require the trusted image and explicit approval for privileged mode, host networking and IPC. Never invent a name, replace a container or mount a parent directory. Check missing inputs with PM.

Use the Python entry point first. Choose exactly one mode. For authorized setup run

```bash
python3 -I "$SKILL/scripts/e0/e0_bootstrap.py" --config e0.json --apply --json
```

- For inspection omit `--apply`. Checks may use temporary files and save a coordinator receipt. Do not install, provision or initialize a run. If all target writes including scratch space are forbidden, limit work to a plan or existing evidence and report the constraint.
- For planning replace `--apply` with `--dry-run`. Only exit 0 means `planned`. Configuration errors return `blocked`. Neither writes a receipt or contacts the target.
- For failures use the matching [recovery row](e0-recovery.md). Preserve the original receipt before retry, since the same phase writes the same filename. Keep the existing sandbox, verified SSH route and creation binding. Report permission conflicts without bypassing them.

## Handoff

Use the actual exit and printed status. Only a full `--apply` with exit 0, `phase=all, status=ok` permits run initialization when continuing beyond E0. Verify [environment evidence](gates.md#e0-environment-evidence-before-s1) using the saved receipt, including MindIE doctor and offline EvalScope loading. Do not install a second client or run the dataset against a model.

For a continuing run, use strict SSH and native Docker by verified ID. Create `$RUN=<work_root>/<run_id>` exclusively with `scripts`, `reports` and `trials` subdirectories. Seed [CONTEXT.md](gates.md#contextmd) with the receipt path and digest, coordinator vs container paths, versions, imports, pins and drift. Leave later-stage fields pending for PM. Never overwrite a run.

Return status, exit, receipt path and `sha256sum E0_RESULT.json` when produced, run path and context digest if initialized, and any blocker or next action. Keep installer logs and inventories private. PM verifies the handoff separately.
