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
The target runner exposes its capture batch through `capture_head_hooks`.
The EAGLE draft runner passes its capture batch to backends that declare
`uses_capture_batch`.
The provider can capture an independent BlockRT session alongside the native
fallback graph. Replay uses an existing matching session and takes a TP-wide
route decision before model execution begins. Execution failures propagate to
the caller.

A `nextn` binding supplies an EAGLE draft runtime for draft decode. Before
native draft execution the runtime receives the current batch and exact graph
key, or a missing key for a rank ineligible for graph replay. A successful
replay returns the seed and recurrent tokens in an owned tensor. The worker
uses the standard EAGLE proposal and verify path. Prefill and draft extend use
native execution. The Ascend provider enables fused draft decode when
`SGLANG_NPU_FUSE_DRAFT_DECODE=1`. Its default is `0`.
