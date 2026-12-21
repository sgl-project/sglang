# Qwen4-Exp family spec

Qwen3.8-Flash-Next (`sgl_amd_mono/qwen38_flash_next/`) and Qwen4-35B-A3B
(`sgl_amd_mono/qwen4_35b_a3b/`) share SGLang's architecture
`Qwen4ExpForConditionalGeneration`, and SGLang registers one spec an architecture.
`spec.py` is that spec: at startup it selects the checkpoint's own spec by its shape
(`model_spec`) and runs that spec's requirements, refusal reasons and build.

- `requires` states only what both models need; each model's own requirements are
  checked in `config_disable_reasons`, as SGLang checks a spec's.
- SGLang logs the routed steps under this spec's name (`qwen4_exp_family`); the build
  logs which model's spec serves the checkpoint.
- The MTP draft (`Qwen4ExpForCausalLMMTP`) is registered to Flash-Next's draft spec,
  whose required shape keeps another checkpoint's draft on SGLang's forward.
