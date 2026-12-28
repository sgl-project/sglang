# E0 environment setup and recovery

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
- On failure, keep the existing sandbox and SSH route. Follow only the matching [recovery step](#recovery). Report permission conflicts without bypassing them.

## Handoff

Check the actual exit and printed status. For a full setup or inspection, verify these fields against the saved receipt and the approved assignment. Record missing context separately and preserve the receipt.

- MindIE-Agent version, CLI path, healthy client integration and successful doctor result. Record any privacy remediation. A CLI fallback for KB queries still requires a healthy integration.
- Verified SSH destination, host fingerprint and authentication method without secrets. Check `npu-smi` health, occupancy, physical packages and logical IDs. E0 checks the full host device mapping. Later jobs may use only authorized IDs.
- Container and image IDs, mounts, read-only weights, Python, `torch_npu`, CANN, device count, repository pins, AISBench verification and both coordinator KBs.
- `evidence.accuracy` with EvalScope runtime, container ID if applicable, version, executable, dataset revision, directory, digest and offline load of all 198 samples. Do not install a second client or run inference.

Only a full `--apply` with exit 0, `phase=all, status=ok` permits initialization when continuing beyond E0. Use strict SSH and native Docker by verified ID. Create `$RUN=<work_root>/<run_id>` exclusively with `scripts`, `reports` and `trials` subdirectories. Seed [CONTEXT.md](state-templates.md#contextmd) with the receipt path and digest, supplementary evidence and any import drift. Leave later-stage fields pending for PM. Never overwrite a run.

Return status, exit, receipt path and `sha256sum E0_RESULT.json` when produced, run path and context digest if initialized, and any blocker or next action. Keep installer logs and inventories private. PM verifies the handoff separately.

## Recovery

For bootstrap failures, use `blockers[].step` from the printed result. The numbered rows match script diagnostics. Configuration errors have no new receipt. Preserve the original error, exit and evidence on the coordinator before retrying. The same phase writes the same filename. Keep the target, image, weights and work root bound to this run. Changes require a fresh authorized setup in a separate directory. A phase check cannot replace the full receipt.

| Step | Failure | Recovery |
| --- | --- | --- |
| E0.1 `local` | Missing Python, installer or client | Use a real Python 3.11+ with Git, Bash, tar, curl and SSH. Codex is auto-detected; `mindie.client` is an integration ID, not a hostname. For offline install set `mindie.bundle_dir` to a trusted release containing `install.py`. Never install other clients to fix one missing integration. |
| E0.1 `local` | Doctor reports a misconfigured integration or privacy failure | Inspect only the failed doctor check. Repair the selected client with permission. A new installation handles `consent_schema_invalid` as local-only. Do not change existing consent or share data. If MCP needs a restart, use the CLI after doctor passes. |
| E0.2 `host` | SSH or native inventory fails | Check the approved SSH alias, fingerprint, user and proxy route (`target.ssh_config`). Compare `npu-smi info -l`, health and process rows in `npu-smi info`, and `/dev/davinci*` nodes. If output differs, fix parsing before compute. Never disable host-key checks, log credentials, modify host Python or assume unknown devices are idle. |
| E0.3 `container` | Missing image, weights or permissions | New: confirm a trusted image and privileged host networking/IPC. Existing: use the approved running name. Missing weights require an approved destination plus source and revision, free-space and manifest checks. Mount only the exact model directory read-only. Never broaden a mount. |
| E0.3 `container` | Platform mismatch or Docker disk full | Confirm A3 vs A5/950 and the exact image; do not substitute an image. Check available space on DockerRootDir and the real weight mount separately. Never consume reserved blocks, prune shared resources or change mounts to make the check pass. |
| E0.3 `container` | Creation reply lost or identity conflict | Retain `E0_CONTAINER.json` and retry in place; reconcile label, ID and image. Native Docker only. Never remove, rename, replace or restart another container. A different host Toolkit alone is not a creation failure. |
| E0.3 `container` | Device count mismatch, `-8020` or Alarm | Compare host, mapped and runtime counts. Check `hal_library` in the receipt: `devlib/device` can shadow the mounted driver. Test library order per process, preserving CANN paths. Never dump the environment, write host debug files, patch system libraries or add symlinks. Preserve the first error. No reset or NPU jobs while blocked. |
| E0.4 `repos` | Missing ref, dirty checkout or network failure | Preserve dirty work and pins. Use an approved mirror and explicit ref. Match CANN inside the container. Offline checkouts can omit LFS diagrams. |
| E0.5 `benchmark` | Missing dependencies or CLI flags | Check the private launcher, GSM8K and stream client imports, both CLIs and `config.py`. Use compatible wheels only under the private benchmark directory. Preserve changed templates. See [AISBench instructions](../assets/README.md#aisbench). |
| E0.6 `kb` | Missing KB or checkout failure | Check both coordinator repositories and pins. Preserve dirty work and use an approved mirror and explicit ref if needed. |
| E0.7 `accuracy` | Missing EvalScope or wrong GPQA data | Follow [runtime selection](../assets/README.md#accuracy). Distinguish an absent client, missing data, conflicting files and SSH failures. With authorization, retry the affected step in the verified container and rerun the full command. Never substitute a dataset, change inference dependencies or score during E0. |

### Handoff failure

For a failed **handoff** after a successful bootstrap, keep the original config, binding, receipt bytes and SHA256. Check the command, file paths and producer/verifier versions. Fix a verifier defect in a separate revision and replay the original receipt read-only. Never edit, rename fields or substitute a new digest to pass. Do not reinstall or provision again for a verifier failure.
