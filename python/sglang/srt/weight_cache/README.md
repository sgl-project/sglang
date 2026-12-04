# `weight_cache/`

Weight caching and unified weight snapshot loading
([#50943](https://github.com/sgl-project/sglang/issues/50943)).

An owner (the weight cache daemon today, and snapshot stores / R-Fork seeds under
`#50943`) loads a checkpoint once, runs quantization and weight post-processing,
and shares or publishes the resulting per-rank state. A reader constructs the
model skeleton under `torch.device("meta")`, **skips `load_weights()` and weight
post-processing**, and installs the owner's tensors (parameters and buffers,
including non-persistent buffers, on the current IPC loader; full tensor and
plain-attribute replay via `load_diff` under `#50943`).

## Package layout

| Module | Responsibility |
| --- | --- |
| `daemon.py` | Weight cache daemon process: loads one TP rank's weights and serves them over a Unix socket |
| `ipc_loader.py` | Client loader attaching to a local cache daemon (builds on `meta`, installs parameters and buffers) |
| `transport.py`, `vmm_layout.py` | `torch_ipc` (PyTorch tensor IPC, supporting CUDA and NPU) and `vmm_fd` (CUDA VMM allocations passed as POSIX FDs) |
| `protocol.py` | Framed Unix-socket wire protocol and cache configuration fingerprint |
| `load_diff_format.py` | Data-only snapshot format (`walk_model`, `structure_digest`, `encode_value`, `process_local_fields`) for `#50943` |

---

## Model authoring rules: what belongs in `load_weights` (and what does not)

SGLang splits loading into three hooks:
- **`load_weights()`**: ingest checkpoint tensors into parameters and buffers
  (note: online weight updates may call `load_weights()` incrementally across
  buckets).
- **`post_load_weights()`**: model-specific post-load derivations once weights
  are in place.
- **`process_weights_after_loading()`**: quantization-method packing,
  re-layout, and scale preparation.

Because weight-cache and snapshot readers **bypass all three hooks**, any state
retained on the model after loading must be representable as **data on the model
object tree** (`load_diff_format.py`), and anything structural, executable, or
independent of weight bytes belongs in `__init__` or on the class.

### Quick reference

| What | Put in loading hooks? | Where it belongs instead |
| --- | --- | --- |
| Ingesting checkpoint tensors into parameters / buffers | **Yes** (`load_weights`) | — |
| Derived weight tensors attached to modules or quant objects (e.g., MLA `w_kc` / `w_vc`, packed weights) | **Yes** (`post_load_weights` / `process_weights_after_loading`; replayed generically under `#50943`, requires explicit reader support on legacy IPC) | — |
| Plain Python data attributes derived from weights (e.g., FP8 scale-format flags, `int` / `float` / `bool` / `str` / plain containers) | **Yes** (replayed generically under `#50943`; not carried by legacy IPC alone) | — |
| Load-time weight transforms (scale folding, packing, layout conversion) | **Yes** (`post_load_weights` / `process_weights_after_loading`) — do not defer to first `forward()` | — |
| Cleaning up temporary staging dicts / holders once all paired weights are complete | **Yes** (preserve pending halves across bucket calls; drop once complete or at update-session end) | — |
| Leaving a newly created callable, lambda, closure, or `LazyValue` attached to the model (e.g., `routed_experts_weights_of_layer`) | **No** (local helper functions that are not stored on the model are fine) | `__init__` or a `@property` on the class |
| Adding, replacing, re-classing, or renaming `nn.Module` instances | **No** | `__init__` (deterministic skeleton) |
| Adding, removing, or reordering PyTorch forward/backward hooks | **No** | `__init__` |
| Writing post-load state to module globals, class variables, or C++ singletons | **No** | Attributes on the owning module or quant object |
| Storing raw device pointers / addresses to weight storages in Python `int` or 64-bit integer tensors | **No** | Derive at runtime or mark per-process scratch |
| Mutating weights in place on the first `forward()` pass | **No** (silently corrupts shared weights today; faults under `#50943` read-only `vmm_fd`) | `post_load_weights()` / `process_weights_after_loading()` |
| Hardcoding `device="cuda"` / `current_device()` in `__init__` | **No** (breaks `meta`-device skeleton build) | Respect `torch.get_default_device()` during construction; allocate private scratch on the execution device before first kernel use |

---

### Rule 1 — Do not leave newly created callables, closures, or `LazyValue` wrappers on the model

Local helper functions inside `load_weights()` that are discarded before
returning are fine. What breaks weight caching and snapshots is **attaching a
newly created callable or `LazyValue` onto a module during loading**:

- On today's `ipc_loader.py`, unregistered attributes created only inside
  `load_weights()` are **missing on readers** because `load_weights()` never
  runs (breaking callers such as EPLB when they access the attribute).
- Under `#50943` load-diff, snapshot payloads carry **data only**:
  `load_diff_format.encode_value()` rejects functions, lambdas, and arbitrary
  newly constructed objects so a reader never executes non-data objects during
  install.

**Example (EPLB `routed_experts_weights_of_layer`):**
- **Bad:** assigning `self.routed_experts_weights_of_layer = LazyValue(lambda: ...)`
  only at the end of `load_weights()`. A weight-cache reader skips
  `load_weights()`, leaving the attribute absent when EPLB runs, and `#50943`
  load-diff export rejects the newly created lambda even when EPLB is off.
- **Good:** construct the `LazyValue` in `__init__` (as
  `Qwen3MoeForCausalLM.__init__`, `DeepseekV2ForCausalLM.__init__`, and
  `GptOssForCausalLM.__init__` do: it remains lazy and does not read weights
  early), or expose a `@property` backed by a plain
  `_routed_experts_weights_of_layer = None` cache field that `load_weights()`
  resets to `None` on reload (refreshing after a weight update without attaching
  a callable during loading).

### Rule 2 — Keep `__init__` compatible with `with torch.device("meta"):`

Weight-cache and snapshot readers construct the model skeleton under
`torch.device("meta")` before mapping or installing weights.

- **Follow the active default device in `__init__`.** Never hardcode
  `device="cuda"`, `current_platform.device_type`, or
  `torch.cuda.current_device()` for parameters, buffers, rotary caches, or
  workspaces during `__init__`. Leave `device=None` or read
  `torch.get_default_device()` so a `meta` build allocates zero accelerator
  memory.
- **Move or allocate unregistered private scratch on the execution device before
  first kernel use.** Following `torch.get_default_device()` during `__init__`
  leaves an unregistered workspace tensor on `meta` (or on `cpu` outside a
  device context) after IPC attachment unless it is either recreated on the
  execution device via `_process_local_fields` (`#50943` load-diff) or allocated
  lazily on the execution device before the kernel reads it.
- **Keep construction deterministic.** Owner and reader must build the same
  module tree (`structure_digest()` in `load_diff_format.py`).

### Rule 3 — Keep post-load state on the model tree, finish weight mutations during loading, and clean up staging state

- **Stay on the model object tree.** `load_diff_format.walk_model()` traverses
  parameters, registered buffers, module `__dict__` attributes, plain
  containers, and quantization-method objects reachable from modules. State
  stashed in module-level globals, class attributes, or opaque C++ singletons is
  invisible to snapshot export and is lost on readers.
- **Do not mutate module-level shared objects during loading.**
- **Treat shared weights as immutable during `forward()`.** Today `vmm_fd` and
  `torch_ipc` map shared weights read-write, so an in-place write on the first
  `forward()` pass (such as folding a router scale into a norm weight) silently
  mutates another co-attached engine's weights; under `#50943`, read-only
  `vmm_fd` mappings and write guards reject it outright. Complete weight folds
  and layout transforms in `post_load_weights()` or
  `process_weights_after_loading()`.
- **Clean up temporary staging containers once loading completes.** When
  `load_weights()` pairs split weights across incremental calls (such as online
  weight-update buckets), keep pending halves across calls and drop the staging
  holder once all pairs are resolved (or at update-session end) so a completed
  load leaves no empty or unserializable scaffolding attached to modules.

### Rule 4 — Do not mutate the module tree or hook registries during loading

- Do not add, replace, re-class, or rename `nn.Module` instances inside
  `load_weights()`, `post_load_weights()`, or `process_weights_after_loading()`.
- Do not register, remove, or reorder PyTorch forward/backward hooks during
  loading.
- Build fused or auxiliary submodules deterministically in `__init__` so owner
  and reader start from the same module structure.

### Rule 5 — Declare per-process scratch buffers with `_process_local_fields`

Some layers or quantization methods keep unregistered scratch tensors that
kernels overwrite on every forward call (for example CUTLASS problem-size /
pointer tables, Marlin locks, or cuDNN workspaces). Sharing those tensors
across engines causes concurrent requests to overwrite each other's scratch.

Declare them on the owning module or quantization-method class as a
`frozenset[str]` (`load_diff_format.process_local_fields()`):

```python
class MyQuantMethod:
    _process_local_fields: ClassVar[frozenset[str]] = frozenset(
        {"workspace", "problem_sizes"}
    )
```

Requirements for `_process_local_fields`:
- Must be a **plain (unregistered) tensor attribute** — `walk_model()` rejects
  declared names that are `nn.Parameter` or registered buffers.
- Declarations accumulate across the class MRO (`process_local_fields()`).
- Must **not** alias or overlap any published weight storage (enforced by
  `#50943` load-diff export).
- Must be safe for each reader process to allocate privately on its execution
  device and initialize to zeros with the same dtype and shape.
- Do not store raw device addresses pointing into published weight storages in
  Python `int` attributes (rejected by `encode_value()`) or in 64-bit integer
  tensors (scanned and rejected by `#50943` load-diff export), because addresses
  differ in every reader process.

---

## PR review checklist for new or modified models

When adding a model or modifying `load_weights` / post-load hooks:

1. Does `__init__` run cleanly inside `with torch.device("meta"):` with no GPU
   allocations, and does any unregistered private workspace reach the execution
   device before first kernel use?
2. Does `load_weights` avoid attaching newly created functions, lambdas,
   closures, or `LazyValue` wrappers to the model (putting them in `__init__` or
   `@property` instead)?
3. Do loading hooks leave the module tree and hook registries unchanged and
   avoid mutating module globals?
4. Are all in-place weight transforms finished in `post_load_weights()` /
   `process_weights_after_loading()` rather than deferred to the first
   `forward()` call, with temporary staging holders dropped once loading
   completes?
5. Are any unregistered per-process kernel scratch tensors declared via
   `_process_local_fields`?
