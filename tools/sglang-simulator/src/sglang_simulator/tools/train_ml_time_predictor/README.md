# Train an ML time predictor

Install the simulator package (`pip install ./tools/sglang-simulator` from a
source checkout, or install its wheel). The command and example data are included
in the package, so this works from any directory:

```bash
example=$(python -c "from importlib.resources import files; print(files('sglang_simulator.tools.train_ml_time_predictor') / 'example_steps.jsonl')")
sglang-simulator-train --data-root "$example" --out-dir /tmp/example-predictor
```

`example_steps.jsonl` contains collected EXTEND steps from a tiny, two-layer Qwen3
model with dummy weights on one A100, using repeated synthetic token sequences.
Only numeric feature inputs and measured latencies are retained. It demonstrates
the file format and training flow; it cannot produce a useful production predictor
or demonstrate prediction accuracy.

For real data, replace `--data-root` with a [collection](../collect_baseline/README.md)
directory. The trainer reads TP0 and the scheduler files tagged `-ADP<rank>`
and joins records by collection directory and native forward step ID. One complete
step contributes one label (the longest synchronized rank duration). Incomplete
groups are counted and skipped. Native steps with IDs use the [attention DP](#attention-dp)
model. Files without step IDs use rank-local batch training. Repeat `--data-root` for more cases, or
pass explicit files for a different rank selection. Use data collected for the
same target model, hardware and serving configuration.

The trainer keeps nonempty steps with finite latencies in `(0, 30]` seconds.
DP training includes EXTEND and DECODE by default. Rank-local training defaults
to EXTEND. Use `--forward-modes 1 2` to select both,
or `--forward-modes 1 2 3` to include EXTEND, DECODE, and MIXED batches, and
`--max-latency` to change the upper bound. Malformed records fail with their
file and line; skipped row counts are included in the summary.

### Independent Prefill and Decode calibration

Use `sglang-simulator-calibrate` to fit one role per invocation from continuous
collector data. The equivalent module is
`python -m sglang_simulator.tools.train_ml_time_predictor.calibrate`.
Both roles can write to the same directory. Rerunning a role replaces its files.

```bash
sglang-simulator-calibrate --phase prefill \
  --data-root data/prefill/fit --test-data-root data/prefill/test \
  --out-dir calibration

sglang-simulator-calibrate --phase decode \
  --data-root data/decode/fit --test-data-root data/decode/test \
  --out-dir calibration
```

Use separate runs for each role and serving configuration. Repeat `--data-root`
or `--test-data-root` for multiple collections. A directory is searched recursively
for TP0 and ADP-tagged schedule files. Each parent directory represents one run.
To select files explicitly, repeat the option once per representative file.
Keep all ranks of each run together. Provide only one PP stage at a time.

- **Prefill** accepts EXTEND steps, including one-token chunks. The trainer fits
  its attention-DP work trend and residual trees using actual new tokens and
  cached prefix lengths. Include varied chunk sizes and cache hits.
- **Decode** accepts DECODE, TARGET_VERIFY and DRAFT_EXTEND_V2 steps. A Huber
  gradient boosting regressor fits synchronized step latency. Cover the
  deployment's request counts, KV lengths and rank imbalance.
- Both use the same step features as the simulator, even for a single rank.
  Multi-rank inputs must have one file per attention rank with matching,
  increasing step IDs in lockstep. Keep idle ranks. The label is the maximum
  rank latency. Entirely idle steps are ignored. Use `sglang-simulator-train`
  for mixed-phase collections.
- For [CUDA Graph padding](#cuda-graph-buckets), pass the role's actual
  `--cuda-graph-bs-prefill` (tokens) or `--cuda-graph-bs-decode` (requests).
  Omit when disabled. Repeat `--window START END` to select open intervals
  in seconds from each training run's first nonempty synchronized step on
  rank zero. Independent evaluation uses its entire run.

For speculative Decode, add `--verify-width N` with the actual verification
width including the bonus token. Widths above one require stable request IDs,
the one-based scheduler counter `decode_batch_idx` and consecutive prefix
lengths. Only uninterrupted request prefixes with both observations selected
contribute. Retractions and gaps invalidate subsequent counts for that request.
The tool estimates separate initial and steady histograms when the mean changes
significantly, otherwise one shared histogram. Omit this option for timing only.

| Output | Contents |
|---|---|
| `<phase>.pkl` | Final model, step features and graph buckets |
| `<phase>_summary.json` | Split, sample counts, fit options, Step MAE in ms and MAPE in percent |
| `<phase>.json` | Simulation configuration fragment with absolute model path |

Merge the two **nested** `predictor` objects. Keep `prefill_database_path` from
Prefill and `database_path` from Decode. Copy `spec_correct_drafts_histogram`
from Decode to the top level when present. Update paths if models move.

An independent test collection never contributes to the fit or draft counts.
Without it, the trainer evaluates a deterministic within-run 50/50 split
(`--seed`, default 0), then exports a model fitted on all selected rows.
Adjacent steps may be correlated, so prefer separate runs. When no rows can
be held out, the summary reports `split: "none"` and `metrics: null`.

### Rank-local batches

Training shares the simulator's feature extractor. The default fit uses
HistGradientBoosting regressors with monotonic constraints. Choose the batch feature schema with
`--feature-schema`:

- `v1` (default, 18 features): pooled batch totals (`batch_size`, `sum_extend`,
  `sum_past`, attention FLOPs, `is_decode`, `is_prefill`). Sufficient for pure prefill or pure
  decode deployments.
- `v2` (24 features): extends `v1` with 6 prefill/decode decomposition features
  (`num_decode_reqs`, `num_prefill_reqs`, `sum_decode_past`,
  `sum_prefill_extend`, `sum_prefill_past`, `is_mixed`) using recorded
  `prefill_count` and `forward_mode`. Recommended for combined prefill+decode
  (mixed-batch) serving and high-cache-hit multi-turn workloads where a pure
  `EXTEND` step can have 1-token uncached tails.

With the default fit, the new or empty output directory receives:

- `latency_model_hgbmono_l2.pkl`: squared-error model.
- `latency_model_hgbmono_p50.pkl`: median-quantile model.
- `summary.json`: seed, split sizes, skipped counts and held-out MAE (ms)/MAPE (%). <!-- codespell:ignore mape -->

Both models predict seconds. `l2` names the squared-error loss, not an L2 cache;
`p50` estimates the median. Compare them on independent data for your workload.

By default, each collection directory is split 50/50 with seed 42 (single-row
cases stay in training). Metrics evaluate this split; saved models are then
refitted on all input rows. This measures interpolation within collected cases.
Use repeatable `--test-data-root` arguments for independent evaluation cases;
those rows never enter fitting or the saved models. Same-directory overlaps are
rejected. Copied data is not detected: keep independent collections separate.
Choose one loss with `--loss l2` or `--loss p50` if needed.

Use `--fit pooled-log` to fit log latency and recover positive predictions in
seconds. Use `--forward-modes 1 2 --fit phase-log` to fit separate log-latency
models for decode and prefill. A verify step uses the decode model even when it
checks multiple tokens per request. A mixed prefill/decode step uses prefill.
Training and inference use the same `is_decode` feature to select the model.
`phase-log` requires training samples of both kinds.

```bash
sglang-simulator-train \
  --data-root /path/to/train-collection \
  --test-data-root /path/to/test-collection --out-dir /tmp/predictor
```

Point the simulator configuration at the selected bundle:

```json
{"predictor": {"name": "ml", "database_path": "/tmp/example-predictor/latency_model_hgbmono_l2.pkl"}}
```

### Training per-stage predictors for pipeline parallelism (`--pp-size > 1`)

When a collection directory contains multiple pipeline stages
(`TP0-PP0*.schedule_batch.jsonl`, `TP0-PP1*.schedule_batch.jsonl`, ...), pass
`--pp-rank <rank>` to train one bundle per stage (omitting `--pp-rank` on a
multi-stage directory fails fast to prevent mixing stages):

```bash
for rank in 0 1; do
  sglang-simulator-train \
    --data-root /tmp/baseline-pp2 \
    --pp-rank "$rank" \
    --forward-modes 1 2 3 \
    --feature-schema v2 \
    --loss l2 \
    --out-dir "/tmp/predictor-pp${rank}"
done
```

Then wire the per-stage bundles and measured inter-stage P2P handoff latency
into the simulator configuration:

```json
{
  "predictor": {
    "name": "ml",
    "stage_database_paths": [
      "/tmp/predictor-pp0/latency_model_hgbmono_l2.pkl",
      "/tmp/predictor-pp1/latency_model_hgbmono_l2.pkl"
    ],
    "pp_comm_ms": 7.5,
    "decode_pp_comm_ms": 2.4
  }
}
```

Use the same scikit-learn version for training and inference, and load only
trusted joblib files. Before production use, validate the selected model on
independent step data and complete simulator workloads.

### Attention DP

The trainer detects native DP records by `step_id` and groups all ranks,
including idle ones. It trains one regressor per available phase and writes
`latency_model_dp.pkl`. Retrain from the original JSONL when replacing an older
DP model. The batch flags `--loss` and `--fit` do not apply to DP.

```bash
sglang-simulator-train --data-root /data/train --test-data-root /data/validation \
  --out-dir /data/dp-model
```

Point the ML predictor's `database_path` at the resulting file. For disaggregated
serving, train separately on each role's collection. Set `prefill_database_path`
for prefill and `database_path` for decode. Use a single-phase model only for
that phase.

- Prefill and mixed steps use a nonnegative robust fit to token and attention
  work, using both the total and the peak across ranks. Absolute-error trees
  correct its residuals.
- Decode uses total and peak per-rank request counts, mean KV length per
  request, and the largest total KV length on any rank. Each request counts
  once during speculative verification. Collect traces with the target
  speculative settings and vary KV lengths across ranks at each batch size.

### CUDA Graph buckets

For attention DP, configure padding independently for Prefill and Decode.
The collector omits buckets from JSONL. Query each GPU server before shutdown.

```bash
curl -fsS http://127.0.0.1:30000/server_info \
  -H "Authorization: Bearer ${SGLANG_ADMIN_API_KEY}" | \
  python -c '
import json, sys
info = json.load(sys.stdin)
print("Prefill", info["cuda_graph_config"]["prefill"])
print("Decode padding disabled", info["disable_cuda_graph_padding"])
for worker in info["internal_states"]:
    print("Decode", worker["decode_cuda_graph_bs"])'
```

- **Prefill** uses new tokens per rank. Check the configured `bs` against
  the capture log for capacity limits and TP/CP alignment.
- **Decode** uses requests per rank. Use the captured sizes if workers
  agree and padding is enabled.

Pass only the applicable flags. Omit a flag to use the actual peak for
that phase, including when capture is disabled or sizes are unknown.

```bash
sglang-simulator-train --data-root /data/train --out-dir /data/dp-model \
  --cuda-graph-bs-prefill 16 32 64 128 --cuda-graph-bs-decode 1 2 4
```

The trainer saves the buckets in `latency_model_dp.pkl` and `summary.json`.
Simulation uses the saved buckets regardless of launch flags. Only the
peak count rounds up on eligible steps. Totals and KV lengths stay unchanged.
Collect examples across the full range of per-rank batch sizes.

Include balanced loads, idle ranks, uneven final chunks and concentrated
decode batches. Match the target hardware, model, parallel sizes, chunk limits
and graph settings. Prefer independent request groups for `--test-data-root`.
Without those data, the 50/50 split runs within each case and phase, keeping
at least one training step per phase.
