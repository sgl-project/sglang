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
groups are counted and skipped. Older files without step IDs retain their original
rank-local semantics. Repeat `--data-root` for more cases, or
pass explicit files for a different rank selection. Use data collected for the
same target model, hardware and serving configuration.

The default filter keeps EXTEND (`forward_mode=1`) steps with nonempty batches and
finite latencies in `(0, 30]` seconds. Use `--forward-modes 1 2` to include DECODE,
or `--forward-modes 1 2 3` to include EXTEND, DECODE, and MIXED batches, and
`--max-latency` to change the upper bound. Malformed records fail with their
file and line; skipped row counts are included in the summary.

Training shares the simulator's feature extractor and uses monotonic
HistGradientBoosting regressors. Choose the batch feature schema with
`--feature-schema`:

- `v1` (default, 18 features): pooled batch totals (`batch_size`, `sum_extend`,
  `sum_past`, attention FLOPs, `is_decode`, `is_prefill`; grouped attention-DP
  collections add 6 rank/work features). Sufficient for pure prefill or pure
  decode deployments.
- `v2` (24 features): extends `v1` with 6 prefill/decode decomposition features
  (`num_decode_reqs`, `num_prefill_reqs`, `sum_decode_past`,
  `sum_prefill_extend`, `sum_prefill_past`, `is_mixed`) using recorded
  `prefill_count` and `forward_mode`. Recommended for combined prefill+decode
  (mixed-batch) serving and high-cache-hit multi-turn workloads where a pure
  `EXTEND` step can have 1-token uncached tails.

The new or empty output directory receives:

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
Phase fitting requires training samples of both kinds.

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
