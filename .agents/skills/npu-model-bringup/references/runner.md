# Remote Runner

Run a trusted command in the Linux container bound to this private run. Use local tools on the coordinator. The command runs with the container's permissions, not in a sandbox. Never put secrets in arguments, files or logs.

```bash
runner() { "$E0_PYTHON" -I -B "$SKILL/scripts/runner.py" --run "$RUN" "$@"; }
runner exec -- python3 --version
runner exec --script drafts/check.py --file data/example.json -- data/example.json
runner exec --background --devices all --script drafts/start.sh
```

`exec` streams the original stdout and stderr separately and returns the program exit code (128 + signal for a signal exit). No JSON wrapper, implicit shell, terminal or interactive stdin. Put a pipeline in a script or explicitly invoke `bash -c`. Use `--background` to get a JSON job handle instead. `running` means the process started, not that it is ready. Keep the script in the foreground, preferably using `exec` for its final program.

- `--` ends Runner options. If your shell rewrites Linux paths or quotes, replace the entire `-- ...` tail with `--argv-file drafts/args.json`, a local JSON string array. For `--script`, supply only its arguments. In PowerShell use `& $E0_PYTHON -I -B "$SKILL/scripts/runner.py" --run $RUN` followed by the subcommand.
- A plain command starts in `$REMOTE_RUN`. `--script` and repeatable `--file` stage named files from `$RUN` into `$REMOTE_RUN/jobs/<id>/work/` and run there. Keep relative paths. `.sh` uses Bash and `.py` uses container Python. For another interpreter use `--file drafts/task.js -- node drafts/task.js`. Use `upload` instead for files over 16 MiB.
- Request `--devices` only for work that owns devices. Use the assigned original logical IDs, e.g. `0,2-3`, or `all` for the authorized set in `CONTEXT.md` (`npu_devices: ... authorized=0,2-3 ...`). The remote process holds the per-ID locks. Do not lock twice. Check external occupancy and effective visibility. The caller owns traffic coordination, drain and service checks.

## Follow an existing job

```bash
runner status "$JOB"
runner logs "$JOB"
runner wait "$JOB"
runner stop "$JOB"
```

Use the returned `job_id`, not a PID. `status` checks the original container and reports process status, signed exit code when known and resource state. `logs` reads both streams so far, including after failure. `wait` replays both streams from the start, follows them through exit and returns the command's exit status. `stop` requests TERM for the owned process group only. Drain first, then confirm exit and resource release separately. A command can exit while descendants remain live.

Each `exec` creates a new job. On a lost reply, use the original ID from the diagnostic or `$RUN/jobs/<id>.json`. Reconnect using `status`, `logs` or `wait`, never by repeating `exec`. If identity or outcome is uncertain, reconcile before starting conflicting work. Exit 125 signals a Runner failure when accompanied by a Runner diagnostic. A lock conflict refuses launch with 75. A program can itself return those codes; check the job status to distinguish them.

## Transfer files

```bash
runner upload drafts/input.bin data/input.bin
runner download data/result.bin results/result.bin
runner download "jobs/$JOB/work/output.bin" results/output.bin
```

Use paths relative to `$RUN` locally and `$REMOTE_RUN` remotely, with forward slashes. Transfer only approved regular files. Both directions check the digest and refuse to overwrite a destination. Keep outputs and decisions in the originating trial. Do not expose private logs in a public report.
