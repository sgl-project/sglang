# E0 environment setup and recovery

The environment worker prepares inputs and receipts in the assigned private coordinator directory. Use the bootstrap entry point without a separate installer survey or preliminary host probes. Do not load the model, serve or run NPU compute.

## Prepare

Use Python 3.11+ on the coordinator. An active virtual environment is not required. Set `$SKILL` to the absolute path of the local `npu-model-bringup` directory. Copy `$SKILL/assets/config/e0.example.json` to `$RUN/e0.json`. Set `target.machine_type` to `A3` or `A5` and specify the exact model directory and a fresh absolute container-local work root. Use `target.alias` for the SSH alias or hostname alone. See [configuration options](#configuration-options). Never put credentials in JSON.

For an approved existing container replace `image` and `privileged` with `name`. For creation require the trusted image and explicit approval for privileged mode, host networking and IPC. Never invent a name, replace a container or mount a parent directory. Check missing inputs with PM.

On Windows use Git Bash paths for local files. Keep `weights_path` and `work_root` absolute Linux container paths. Verify hostname, port and the approved proxy with `-G` on the same SSH client. Stop on an unresolved alias; do not switch to a direct route. Preserve file bytes in transit and use LF for target scripts.

Set `target.npu_mode` from the user's existing authorization, without asking them to choose a mode. Use `direct` for authorized NPU execution. Otherwise retain `static-only`. This field records permission, never grants it.

Use Bash (Git Bash from Git for Windows on Windows, not the WSL launcher). The entry point probes `python` and `python3`, plus `py -3` on Windows, then launches once with a working 3.11+ interpreter. You may also use a known interpreter directly, e.g. `python -I -B "$SKILL/scripts/e0/e0_bootstrap.py"` with the same arguments. Choose setup, inspection or planning. For authorized setup run:

```bash
bash "$SKILL/scripts/e0/bootstrap.sh" --config "$RUN/e0.json" --apply --json
```

- For inspection omit `--apply`. Checks may use temporary files and save a coordinator receipt. Do not install, provision or initialize a run. If all target writes including scratch space are forbidden, limit work to a plan or existing evidence and report the constraint.
- For planning replace `--apply` with `--dry-run`. Only exit 0 means `planned`. Configuration errors return `blocked`. Neither writes a receipt or contacts the target.
- On failure, keep the existing sandbox and SSH route. Follow only the matching [recovery step](#recovery). Report permission conflicts without bypassing them.

## Environment worker handoff

Check the exit and printed status. A full setup or inspection writes `E0_RESULT.json`. For troubleshooting, `--phase <step>` runs the named [recovery step](#recovery) with its prerequisites and writes `E0_RESULT.<step>.json`. A failed step exits 1. Configuration errors exit 2 without a new receipt.

Verify these fields against the full receipt and approved assignment. Record missing context separately and preserve the receipt.

- Pass `evidence.local.python` as the `E0_PYTHON` executable path for subsequent coordinator commands, not a shell command string or a target setting.
- MindIE-Agent version, CLI path, healthy client integration and successful doctor result. Record any privacy remediation. A CLI fallback for KB queries still requires a healthy integration.
- Verified SSH destination, host fingerprint and authentication method without secrets. Check `npu-smi` health, occupancy, physical packages and logical IDs. E0 checks the full host device mapping. Later jobs may use only authorized IDs.
- Container and image IDs, mounts, read-only weights, Python, `torch_npu`, CANN, device count, repository pins, AISBench verification and both coordinator KBs.
- Require `evidence.accuracy.runtime=container`. Verify the target container ID, EvalScope version and executable, dataset revision, directory, digest and offline load of all 198 samples. Do not install EvalScope on the coordinator or run inference in E0.

Only after a full `--apply` with exit 0, `phase=all, status=ok` and work beyond E0, initialize `trials/`, `reports/` and `CONTEXT.md` beside `e0.json` in the coordinator's `$RUN`. Record the receipt path and digest, both roots and any import drift. Using strict SSH and native Docker by verified ID, create only the execution directory `$REMOTE_RUN=<work_root>/<run_id>` in the target container. Never reuse an existing directory for a new run.

Return status, exit, receipt path and `sha256sum E0_RESULT.json` when produced, both labeled paths and the local context digest if initialized, and any blocker or next action. Keep installer logs and inventories private.

## PM receipt verification

After a successful full setup or inspection, PM verifies the original receipt on the coordinator. Set `RECEIPT_SHA256` to the digest returned by the worker, not a replacement computed from the file being checked.

```bash
bash "$SKILL/scripts/e0/bootstrap.sh" --config "$RUN/e0.json" --handoff "$RECEIPT_SHA256" --json
```

Require exit 0 and `phase=all, status=ok`. Match the action, actual SSH destination including overrides, scope, image, container, weights and paths to the assignment. A matching digest proves neither freshness nor authorization. On mismatch preserve the originals and return the failing check to the environment worker for [handoff recovery](#handoff-failure).

## Configuration options

- Set `target.user`, `target.port`, `target.ssh_config` and `target.identity_file` separately as needed. `target.host` overrides the alias as the SSH destination. Verify the effective endpoint and route.
- Codex can auto-detect the client. Otherwise set `mindie.client` to the integration ID, e.g. `cc`. Use `mindie.bin`, a trusted offline `mindie.bundle_dir` containing `install.py`, or `mindie.auto_install=false` as needed.
- For an existing container, optional `container.image` checks its image ID. List only reviewed extra mounts in `container.approved_mounts` as `source:destination:ro|rw`. Keep `work_root` separate from all mounts.
- Set `model.served_model_name` and `aisbench.host_ip`, `aisbench.host_port`, `aisbench.pod_info` to configure the benchmark client. The `work_root/aisbench/bin/ais_bench` launcher uses the image Python and private wheels under `aisbench/lib`. E0 checks GSM8K and streaming imports and the model-level stream setting.
- Set `kb.root` on the coordinator. Use `{ "url": "...", "ref": "..." }` overrides for `repos.sglang`, `repos.sgl-kernel-npu`, `repos.ops-transformer`, `aisbench.benchmark`, `aisbench.tools`, `kb.repos.sglang-kb` or `kb.repos.cannbot-knowledge`. Use absolute `file:///...` mirrors on the cloning machine. Preserve clean pins. `ops-transformer` prefers the matching CANN branch and falls back to `master` if unavailable. Retain the original repository receipt for offline checks or specify the verified ref explicitly.

### Accuracy preparation

E0 checks only the verified target container's EvalScope client, rule judge, report API and offline adapter. `--phase accuracy` rechecks the host and existing container. With `--apply`, E0 can stage the pinned [GPQA-Diamond train.jsonl](https://www.modelscope.cn/datasets/AI-ModelScope/gpqa_diamond) from the coordinator. For offline setup pre-stage it under `accuracy/gpqa_diamond/` beside `e0.json`. Never overwrite conflicting data.

Reuse a compatible preinstall. Only `--apply` with a missing package installs `evalscope==1.16.0` via the target container's `python3 -m pip` in its default location, constraining installed package versions. For offline setup configure a trusted pip source or wheelhouse in the container. Inspection neither installs nor transfers data. Report incompatible clients, missing entry points and dependency conflicts. Never replace inference dependencies or fall back to local evaluation.

## Recovery

For bootstrap failures, use `blockers[].step` from the printed result. The numbered rows match script diagnostics. Configuration errors have no new receipt. Preserve the original error, exit and evidence on the coordinator before retrying. The same phase writes the same filename. Keep the target, image, weights and work root bound to this run. Changes require a fresh authorized setup in a separate directory. A phase check cannot replace the full receipt.

| Step | Failure | Recovery |
| --- | --- | --- |
| E0.1 `local` | Missing Python, installer or client | Verify Python 3.11+, Git, Bash, tar, curl and SSH. On Windows exclude Store stubs, ensure Git for Windows is on PATH and prefer the shell launcher without `.cmd` for `mindie.bin`. Check the [client and installer settings](#configuration-options). Never install other clients to fix one missing integration. |
| E0.1 `local` | Doctor reports a misconfigured integration or privacy failure | Inspect only the failed doctor check. Repair the selected client with permission. A new installation handles `consent_schema_invalid` as local-only. Do not change existing consent or share data. If MCP needs a restart, use the CLI after doctor passes. |
| E0.2 `host` | Windows terminal connects but the worker cannot authenticate | `ssh -G` checks configuration, not authentication. Verify the same SSH executable, route and read-only command in both contexts. `Load key: Permission denied` points to local key access; `ssh_fetch_identitylist: communication with agent failed` points to the agent connection. An SSH agent is optional. If using an approved destination-restricted agent, select its public key with `IdentityFile` when `IdentitiesOnly yes` is set. If the worker still cannot authenticate, report the boundary to the user. Never copy private keys, relax ACLs or change the sandbox yourself. |
| E0.2 `host` | SSH or native inventory fails | Check the approved SSH alias, fingerprint, user and proxy route (`target.ssh_config`). Compare `npu-smi info -l`, health and process rows in `npu-smi info`, and `/dev/davinci*` nodes. If output differs, fix parsing before compute. Never disable host-key checks, log credentials, modify host Python or assume unknown devices are idle. |
| E0.3 `container` | Missing image, weights or permissions | New: confirm a trusted image and privileged host networking/IPC. Existing: use the approved running name. Missing weights require an approved destination plus source and revision, free-space and manifest checks. Mount only the exact model directory read-only. Never broaden a mount. |
| E0.3 `container` | Platform mismatch or Docker disk full | Confirm A3 vs A5/950 and the exact image; do not substitute an image. Check available space on DockerRootDir and the real weight mount separately. Never consume reserved blocks, prune shared resources or change mounts to make the check pass. |
| E0.3 `container` | Creation reply lost or identity conflict | Retain `E0_CONTAINER.json` and retry in place; reconcile label, ID and image. Native Docker only. Never remove, rename, replace or restart another container. A different host Toolkit alone is not a creation failure. |
| E0.3 `container` | Device count mismatch, `-8020` or Alarm | Compare host, mapped and runtime counts. Check `hal_library` in the receipt: `devlib/device` can shadow the mounted driver. Test library order per process, preserving CANN paths. Never dump the environment, write host debug files, patch system libraries or add symlinks. Preserve the first error. No reset or NPU jobs while blocked. |
| E0.4 `repos` / E0.6 `kb` | Git reports `missing config value GIT_CONFIG_VALUE_n` on Windows | Windows PowerShell 5.1 removes a variable assigned `''`. Check that every index below `GIT_CONFIG_COUNT` has both a key and a value without logging either. Omit unnecessary overrides. For an intentionally empty value, use a per-command Git option or a private config file that preserves the required policy. Do not edit global settings or disable TLS verification. |
| E0.4 `repos` | Missing ref, dirty checkout or network failure | Preserve dirty work and pins. Use an approved mirror and explicit ref. Match CANN inside the container. Offline checkouts can omit LFS diagrams. |
| E0.5 `benchmark` | Missing dependencies or CLI flags | Check the private launcher, GSM8K and stream client imports, both CLIs and `config.py`. Use compatible wheels only under the private benchmark directory. Preserve changed templates. |
| E0.6 `kb` | Missing KB or checkout failure | Check both coordinator repositories and pins. Preserve dirty work and use an approved mirror and explicit ref if needed. |
| E0.7 `accuracy` | Missing EvalScope or wrong GPQA data | Follow [accuracy preparation](#accuracy-preparation). Distinguish an absent client, missing data, conflicting files and SSH failures. With authorization, retry the affected step in the verified container and rerun the full command. Never substitute a dataset, change inference dependencies or score during E0. |

### Handoff failure

For a failed **handoff** after a successful bootstrap, keep the original config, binding, receipt bytes and SHA256. Check the command, file paths and producer/verifier versions. Fix a verifier defect in a separate revision and replay the original receipt read-only. Never edit, rename fields or substitute a new digest to pass. Do not reinstall or provision again for a verifier failure.
