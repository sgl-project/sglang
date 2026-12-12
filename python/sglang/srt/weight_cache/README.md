# Weight cache daemon developer guide

A weight cache daemon loads a model once per GPU and shares its device tensors
with the engines that start on that GPU. This file lists the rules that keep the
cache correct, for anyone who adds a model, a launch flag or a load-time step.

Each part of the cache has its own section with the same layout: the contract
that part keeps, the rules that follow from it, examples of breaking them, and
the tests that check them. Rule numbers are local to their section. Add a new
part as a new section in the same shape.

## Identifying the weights (`LoadSpec`)

### Contract

An engine attaches only when it and the daemon compute an equal `LoadSpec`
(`schema.py`), built by `build_load_spec` (`config.py`). `LoadSpec` holds
everything that decides the weights one rank loads. Equal specs must mean equal
weights, and the engine and the daemon must compute the spec from the same
state. When either fails:

| What went wrong | Result |
|---|---|
| The two sides compute the spec from different configs | Specs differ: every engine misses the cache |
| An input that shapes the weights is missing from the spec | Specs are equal but the weights differ: wrong results, no error |
| The model keeps state the cache does not carry | The engine attaches with incomplete weights |

A miss only costs startup time. The other two are silent correctness bugs, so
when in doubt, put the input in the spec.

### Rules

1. **Change the model config the same way on both sides.** If you write to
   `model_config`, `hf_config` or `hf_text_config` before the model is built
   (launch settings the model reads at construction, for example), do it in
   `prepare_model_config_for_construction` (`load_model_utils.py`). The engine
   and the daemon both call it before `build_load_spec`. Never change the
   config inline in `load_model_with_memory_saver` or in the daemon alone.

2. **Every input that shapes the weights goes in the spec.** The checkpoint ID,
   the HF config and the fields of `LoadSpec` are all the cache compares. If
   construction or loading reads anything else (a tokenizer, a side file, an
   environment variable, a server arg), record it: add a `LoadSpec` field, or
   write the value into the HF config in rule 1's helper so `hf_config_hash`
   covers it. Normalize local paths with `os.path.realpath`, as
   `path_checkpoint_id` does.

3. **The cache carries device tensors only.** If the model keeps load-time
   state outside its parameters and buffers (host or pinned memory, a file on
   disk), the daemon must refuse that configuration at startup with an error
   that names the flag to change. See `_builds_host_ple_table` in `daemon.py`.

4. **Compute the spec before the model is built.** Construction and
   `process_weights_after_loading` rewrite the HF and quantization configs.
   Both sides call `build_load_spec` after the parallel groups, the GEMM
   backends and the expert placement are set up, and before loading. Keep it
   there.

### Examples

- Qwen4-Exp PLE offload (rule 1): the engine wrote `--ple-offload-*` into
  `hf_text_config` before building the model and the daemon did not, so their
  `hf_config_hash` never matched.
- Engram tokenizer (rule 2): an Engram layer builds its token map from the
  tokenizer, which neither the checkpoint ID nor the HF config names. The
  tokenizer is now written into the HF config as `engram_tokenizer`.
- Host-memory PLE table (rule 3): with `--ple-offload-embedding` (the default
  for BF16 Qwen4-Exp on CUDA), the PLE table lives in host memory. The daemon
  refuses; launch it with `--no-ple-offload-embedding`.

### Tests

CPU unit tests live in
`test/registered/unit/model_loader/test_weight_cache_protocol.py`.
`TestTheEngineAndTheDaemonComputeOneSpec` starts a daemon and an engine from
the same server args and fetches over a real socket; it fails when the two
specs differ. Add a case there when you add a config step under rule 1, and a
case that changes the new input under rule 2 and expects a different spec.
