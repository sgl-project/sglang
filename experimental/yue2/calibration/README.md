# YuE2 INT8 calibration record

Date: 2026-12-05.

Script: `experimental/yue2/calibrate_int8_layers.py`

Ranking: `int8_layer_sensitivity.json` (196 AR linears).

## What was measured

The script captures real AR activations for three YuE examples:

- `song.json`
- `melody.abc`
- `score.abc`

with 256 codec tokens per example, then simulates the H128/block128 INT8
quantization of every AR linear output and reports the linear-output relative
L2 error.  This is a **local sensitivity ranking**, not a full-model quality
result.

## Top local errors (mean relative L2)

| module | error |
|---|---:|
| L1 v_proj | 1.352% |
| L3 v_proj | 1.072% |
| L8 v_proj | 1.066% |
| L10 v_proj | 1.019% |
| L4 v_proj | 1.016% |
| L19 v_proj | 1.015% |
| L22 v_proj | 1.010% |
| L13 v_proj | 1.001% |
| L17 v_proj | 1.000% |

`v_proj` is consistently the most sensitive module.  The released keep-list is
not simply the top-16 of this table: it was chosen with the full-model quality
gate and is recorded as:

```text
*.v,17.down,9.down,16.down
```

`lm_head` stays bf16, prefill stays bf16, and NAR/VAE are unchanged.

## Files

```text
int8_layer_sensitivity.json   # full 196-row ranking
README.md                     # this record
```

The calibration script and exporter live in the SGLang experimental tree, not
in the model repository:

```text
experimental/yue2/calibrate_int8_layers.py
experimental/yue2/export_int8_h128.py
```

Raw activation captures and temporary codec caches are not included: they are
large, machine-specific, and can be regenerated from the examples.

## Caveat

The calibration ranking is advisory.  The long-song EOS/quality gate is still
open; do not treat this checkpoint as a production-quality replacement for the
bf16 model.
