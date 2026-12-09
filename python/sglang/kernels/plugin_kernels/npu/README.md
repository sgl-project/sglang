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

A `nextn` binding can install its draft runtime when it creates the draft
graph backend. The Ascend provider uses the existing EAGLE round lifecycle
for admission and returns the standard draft outputs from the backend's
fused replay. In stepwise mode, the provider selects a single-step session
once per round and supplies logits to the stock draft loop and sampler.
If the provider declines, SGLang uses its native graph or eager path.
Prefill and draft extend use native execution. The Ascend provider enables
fused draft decode when `SGLANG_NPU_FUSE_DRAFT_DECODE=1`. Its default is `0`.
