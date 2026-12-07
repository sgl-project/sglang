# NPU megakernel providers

An external provider declares a general plugin entry point. SGLang calls it
at startup to register paths for the supported model architectures.

```toml
[project.entry-points."sglang.srt.plugins"]
my_npu_megakernel = "my_provider.plugin:register"
```

```python
def register():
    from sglang.kernels.plugin_kernels.npu.spec import register as register_spec

    register_spec(architecture="GlmMoeDsaForCausalLM", path="my_provider.glm:TARGET")
    register_spec(architecture="GlmMoeDsaForCausalLMNextN", path="my_provider.glm:NEXTN")
```

The registration callback should leave model and runtime imports to the spec
lookup. Include the entry point name in `SGLANG_PLUGINS` if using an allowlist.
Enable an installed provider with `--enable-npu-megakernel`. On NPU, SGLang
imports the spec for the matching architecture after loading weights, allocating
KV and initializing attention.

Each path points to a `MegakernelSpec` with role `target` or `nextn`. Its
`prepare` inspects the processed model, allocated KV pool and resolved
configuration. It returns a binding or a `Decline` describing a refusal.
SGLang compares the prepare results across TP ranks before calling `build`.
Preparation must complete without TP collectives.

A binding can supply a backend for the existing NPU decode graph runner.
The Ascend provider reads the target capture batch through `capture_head_hooks`
and the EAGLE draft capture batch through `capture_tail_hooks`.
The provider can capture an independent BlockRT session alongside the native
fallback graph. Replay uses an existing matching session and takes a TP-wide
route decision before model execution begins. Execution failures propagate to
the caller.

A `nextn` binding supplies an `EagleDraftRuntime` for draft decode. The NPU
worker calls `replay_draft_graph(*, runner, batch, forward_batch, can_run_graph)`
before native draft execution. `can_run_graph` carries the host's graph
eligibility decision for this rank. The provider uses the runner and batch to
select a matching session. The worker also calls the method when
`can_run_graph` is false so the provider can participate in TP admission.

The default implementation returns `None`, which lets SGLang run native draft.
A successful replay returns the seed and recurrent token IDs in a tensor of
shape `[batch_size, speculative_num_steps]` for the standard EAGLE verify path.
Prefill and draft extend use native execution. The Ascend provider enables
fused draft decode when `SGLANG_NPU_FUSE_DRAFT_DECODE=1`. Its default is `0`.
