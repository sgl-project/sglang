# Post-load rules for new models

Use `TwoPhaseWeightLoading` on the top-level model when loading creates
derived weights or runtime state. Models with no post-load work need no hooks.
Existing models keep their current loading paths until each one opts in.

**Every tensor that a numerical transform produces for inference must be a
registered parameter or buffer.** A serving process must be able to start
from its configuration and installed tensors even if it never saw the raw
checkpoint.

## Where to put the work

1. Declare the final slots in the constructor. Use a nonpersistent buffer for a
   derived tensor that is absent from the original checkpoint. Reserve it with
   `None` when its final layout is unknown at construction.
2. In `load_weights`, consume checkpoint inputs and track completeness. Leave
   the numerical tail to the loader. For a full checkpoint, the loader calls
   `transform_weights()` once after any `validate_loaded_weights()` checks
   and before per-layer quantization and final padding.
3. In `bind_runtime()`, refresh cheap views and build private scratch or
   handles. This runs in the serving process after placement and before
   precompilation, including on cache hits. Use installed tensor geometry
   and local configuration. Never rewrite weights, run collectives, or repeat
   checkpoint transforms. Rebinding must be safe after storage replacement.

For example, MLA may need the readable KV projection before an irreversible
kernel repack. Here is a simplified unquantized branch. A quantized model
must also preserve any required scale tensors.

```python
from torch import nn

from sglang.srt.model_loader.post_load import TwoPhaseWeightLoading


class ExampleModel(nn.Module, TwoPhaseWeightLoading):
    # Constructor, checkpoint ingestion and forward omitted.
    # In __init__, register w_kc and w_vc with
    # self.register_buffer(name, None, persistent=False).

    def transform_weights(self):
        w = self.kv_b_proj.weight
        k, v = w.unflatten(0, (-1, self.k_dim + self.v_dim)).split(
            (self.k_dim, self.v_dim), dim=1
        )
        self.w_kc = k.transpose(1, 2).contiguous().transpose(1, 2)
        self.w_vc = v.contiguous().transpose(1, 2)

    def bind_runtime(self):
        if self.w_kc is None or self.w_vc is None:
            raise RuntimeError("Missing derived MLA weights")
        self.kernel.bind(self.w_kc, self.w_vc)
```

A parameter-only transfer or `state_dict()` alone would omit both outputs.
A compatible reader installs them directly and calls only the binding phase.
Check required slots explicitly because `named_buffers()` skips `None` values.
Keep value-dependent decisions in registered tensors when configuration and
layout alone cannot reproduce them. Keep local views and scratch out of the
published state.

## Adopting the hooks

- Only the root opts in. It delegates to its children in dependency order.
  Remove calls to the old numerical tail from the migrated ingestion path.
  Check subclasses, wrapper entry points and direct calls to parent loaders.
- Low-level loaders can produce weights for a publisher. The model runner
  and the public `model_loader.get_model()` helper own runtime binding.
  Other serving entry points must call `model.bind_runtime()` after
  final placement. Do not bind during export or preflight.
- Opting in does not enable new checkpoint formats, snapshot transports,
  startup overlap, offload or live updates. Qualify those paths separately.
  The default loader rejects filtered loads of opted-in models. Check any
  direct update APIs and preserve existing refit guards before migration.
- Test a raw load and a fresh reader with numerical hooks disabled. Compare
  outputs, strides and ties. Replace storage to expose stale references.
  Check missing inputs, aliases, private scratch and legacy invocation counts.

See [Weight Loader v2](https://github.com/sgl-project/sglang/issues/31051)
for checkpoint mapping and verification and the
[weight cache](../weight_cache/README.md) for the existing snapshot format.
