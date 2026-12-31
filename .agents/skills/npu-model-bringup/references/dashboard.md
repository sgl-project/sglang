# Optional local dashboard

Only PM enables this view, only when the user explicitly asks for it. A quoted example, a question about the feature or a negative instruction does not enable it. Without opt-in, skip the server and all event recording. Never start or alter a model job for the dashboard.

## Start and stop

After creating the private coordinator `$RUN`, choose a local Python 3.11+ interpreter. Use the known `E0_PYTHON` executable when available. Run the viewer directly in a dedicated agent-managed terminal with a short initial yield. Keep that command running and retain its handle.

```bash
python3 -I -B "$SKILL/scripts/dashboard.py" --run "$RUN"
```

In PowerShell use the call operator and pass each path as a separate argument. Set `$Python` to a verified interpreter path, for example the result of `python -I -B -c "import sys; print(sys.executable)"` or `py -3` with the same options. A Windows Store alias alone does not confirm Python works. Avoid `Start-Process -ArgumentList` arrays, which can split arguments containing spaces, and detached processes that the agent terminal may reap.

```powershell
$Dashboard = Join-Path $SKILL 'scripts/dashboard.py'
& $Python -I -B $Dashboard --run $RUN
```

If the user supplied a display-safe model alias, add `--title "Example-32B W4A8"` with that alias. Otherwise omit the title. Never derive it from a path or private run ID.

After validating the initial snapshot and binding the port, the server prints `http://127.0.0.1:<port>/` and requests one browser tab on a graphical desktop. Always share the URL. Use `--no-browser` for a link-only request or unattended operation. Recording, refreshing and reusing a running viewer never open additional tabs. If the sandbox denies loopback or opening the browser, report that access is unverified and keep the running viewer. Never start a duplicate or change permissions. Stop the viewer with Ctrl+C in the owning terminal on cancellation, handoff or completion unless the user wants it left open.

For a headless container, host networking can make the port reachable but does not provide a desktop. If a desktop launcher started the task with authorized host networking, have that launcher run `python3 -I -B "$SKILL/scripts/dashboard.py" --open-port <port>` once on the host with the port printed by this viewer. This checks the loopback snapshot before opening the browser and exits. If no desktop launcher is available, share the URL and explain the limitation. Never change Docker settings, run Docker per refresh, widen the bind address or open tunnels. Other local processes can read loopback. A dashboard failure must not block the workflow.

## Team activity

Use the Team tab for current work. It opens by default before the first formal measurement. During replay, the team, workflow stage and gates stay current. S1 counts four handoffs (import, architecture, knowledge and operator inventory). A returned worker has sent a reply. PM must still verify its evidence. Later stages show known assignments only.

When authorized to show local Codex activity, start the viewer from the dedicated PM thread with `--codex`. Keep the inherited `CODEX_THREAD_ID` and `CODEX_HOME`. Use scoped task names such as `s1_architecture`, `s1_knowledge`, `s1_operator`, `s3_5_analysis` and `s5_service_decode`. This optional adapter reads the local Codex `state_5.sqlite` index and the bound PM and direct worker event streams. It projects only public aliases, roles, stages, lifecycle, last signal times, last input/window and compaction counts. No text from the sessions is displayed. Unsupported formats or unavailable data fall back to explicit reports. Never search another session or use cumulative token counts. Without this flag the viewer does not open Codex files.

## Record milestones

`STATE.md` supplies the current stage, status, update time and G1–G4 verdicts. PM records the first assignment, transitions, verified formal results, rollbacks and decisions. PM records the verified S1 import as `role=scan, result=completed`. The viewer also recognizes the collector's successful import marker. Keep the checkpoint current. Do not repeat worker updates, poll the target, reissue work or replay earlier events on resume. The view refreshes every three seconds.

## Worker updates

Only when PM enabled the dashboard, use the assigned coordinator `$RUN`, public alias and role. Run `--record` yourself when starting, waiting for a dependency, obtaining a material result, encountering a blocker or handing off. Each call appends one public event to `$RUN/dashboard.jsonl` under a short writer lock. Do not edit the file directly. A report failure must not delay the real handoff. Never start a second viewer or modify shared state, gates or formal scores.

Use `started` when an assignment opens or reopens, `waiting` for a dependency, `progress` on new evidence, `blocked` for a blocker and `completed` when the work is handed off. Keep one alias per worker. During long jobs report counts only from normal progress receipts. Do not write heartbeats or invent context statistics. A worker can report a handoff with this command.

```bash
python3 -I -B "$SKILL/scripts/dashboard.py" --run "$RUN" --record '{"stage":"S1","role":"architecture","agent":"River","result":"completed","title":"Submitted the loader review"}'
```

In PowerShell pipe UTF-8 JSON to `--record -`. Windows PowerShell 5.1 may strip quotes from inline JSON arguments. Use this form for every event, including nested `formal` objects.

```powershell
& {
    $OutputEncoding = [System.Text.UTF8Encoding]::new($false)
    $event = @{stage='E0'; role='environment'; result='started'; title='Checking the environment'}
    $event | ConvertTo-Json -Depth 5 -Compress | & $Python -I -B $Dashboard --run $RUN --record -
    if ($LASTEXITCODE -ne 0) { throw 'Dashboard event rejected' }
}
```

Write public titles and notes in English regardless of the request language. Describe only sanitized, observable work. Never copy prompts, private reasoning, tool input, log lines, paths, addresses, credentials, questions or answers. The helper validates structure and adds the UTC timestamp. Review the text yourself before recording it.

| Field | Meaning |
| --- | --- |
| `stage`, `role` | Assigned stage `E0` through `S6`, including `S3.5`. Role is `pm`, `environment`, `scan`, `architecture`, `knowledge`, `operator`, `service`, `analysis` or `delivery`. |
| `agent` | Stable public worker alias, up to 24 ASCII letters, digits, underscores or hyphens, starting with a letter. Use the native nickname when available. Never include session IDs. |
| `context` | Optional object with `input` (latest input tokens), `window` (effective window) and optional `compactions`. Omit when unavailable or provided by `--codex`. |
| `title`, optional `note` | One public action (up to 90 characters) and evidence or next step (up to 240). |
| `result` | Worker lifecycle values above, or PM verdicts `verified`, `retained`, `reverted` and `invalid`. A lifecycle update cannot set a gate. |
| `phase` | `P` or `D` for phase-specific events. Required with `formal` or `completed`. |
| `formal` | Only after PM checks a valid formal window. Supply `c` (concurrency), `n` (request count), `tps` (P input or D output tokens/s) and `avg_ms` (mean TTFT for P or mean TPOT for D, in milliseconds). Record invalid windows and diagnostic work without numbers. |
| `formal.group` | Optional positive integer for a matched comparison. Use the same number on the verified S3 baseline and subsequent points only after checking the device set, precision, ordered inputs, request rate, lengths, reuse policy and sampling. Omit it when uncertain. |
| `completed` | S6 only, count of unique completed predictions for the current path and attempt, 0–198. Never infer accuracy or G2 from this count. |

Examples of payloads for `--record` with **illustrative values only**. Use actual evidence for a real run.

```json
{"stage":"S5","phase":"P","role":"service","result":"reverted","title":"Tested a larger chunk","note":"Latency increased at the same load. Restored the control.","formal":{"c":16,"n":64,"tps":12340,"avg_ms":6120}}
```

```json
{"stage":"S6","phase":"D","role":"service","result":"progress","title":"Evaluating the decode path","completed":76}
```

Select **Present** for a larger overview without the log. Press Escape to return. The current stage and gates stay visible during replay. The chart compares the selected measurement to the first earlier verified S3 baseline with the same phase, explicit group, concurrency and request count. The percentage is the relative change in that metric, not a gate verdict. Original receipts and gate evidence remain authoritative. For a standalone UI preview use `--demo` instead of `--run` only when requested. The demo uses bundled synthetic data.
