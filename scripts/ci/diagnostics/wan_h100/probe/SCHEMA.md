# Wan720 worker trace v1

Set `PYTHONPATH=<this directory>:...`, `WAN_ARM=B|A|D`, and
`WAN_ROOT=<existing owner-only absolute directory>`. Use a fresh root per
experiment, fresh workers per arm; run B and A before D. Do not reuse arm
outputs. A and B have no dependency on historical hashes. The host verifies
both native H100 MP4 controls before D and owns the recovery verdict.

Read `WAN_ROOT/arms/{arm}/r{rank}.json` for **both** ranks 0 and 1. Absence,
invalid JSON, wrong identity, or `complete != true` is not a measurement.
The worker atomically checkpoints status at stage boundaries and during
denoising. A killed worker may leave the previous incomplete checkpoint. A
caught failure includes the last `pending` call, if any. Probe checks include a
fixed `reason` string; arbitrary application exception text is not persisted.

| Field | Contents |
| --- | --- |
| `schema,case,arm,rank,world_size` | `"wan720.worker.v1","wan2_1_i2v_14b_720P_2gpu","B"/"A"/"D",0/1,2` |
| `complete,status,stage,stages` | Boolean; `running/failed/complete`; current stage; ordered **finished** stage class names. Failure includes `error` (exception class; no request text). |
| `request` | Effective `seed,seeds,generator_seeds,generator_device,width,height,num_frames,fps,num_inference_steps,guidance_scale,num_outputs_per_prompt,do_classifier_free_guidance,prompt_sha256,negative_prompt_sha256,image_sha256`. Same object on both ranks and across all arms. Image hash is of the resized condition image's RGB pixels. |
| `config` | Effective model and topology (`model_path,pipeline_config,num_gpus,sp_degree,ulysses_degree,tp_size,ring_degree,enable_cfg_parallel,enable_torch_compile,flow_shift`). Same across arms. |
| `runtime` | Actual worker `torch,cuda,cudnn,device_name`. D must equal same-rank A. |
| `clip` | `{native:T,effective:T,cast:T}`; original postprocess return, returned value, BF16 effective input expectation. |
| `operations` | Exact counts of instrumented return operations: `{"clip":1,"adapter":100}` in every complete worker. |
| `calls` | 100 records in order, each `{index,args,args_sha256,adapter,prediction}`. `args={pos:[...],kw:{...}}` from the actual DiT pre-hook. Tensor leaves are T, lists are arrays, tuple leaves tagged `{"tuple":[...]}`, null/bool/numeric scalars preserved. No repr fallbacks. Digest is SHA-256 of sorted compact ASCII JSON of `args`. |
| `calls[i].adapter` | `{input:T,native:T,effective:T}` for the one real WanImageEmbedding within this model call. `prediction:T` is the native model return (before CFG). |
| `adapter_weights_sha256,old_on_b` | Digest of named adapter parameters. `old_on_b=null` on A/B; D object has `verified_calls` and `h200_reference_applicable`. Validation described below. |
| `final_latent,decoder_input` | T at denoising return and the actual DecodingStage.decode argument. Both required, exactly equal. |
| `chunks,assembled` | Ordered list of T at the pre-codec callback (empty if not streaming); T of native assembled output when returned, else null. Each rank requires decoded evidence. Do not compare unlike representations. |

T is exactly `{sha256,shape,dtype,strides}`; lowercase hexadecimal SHA-256
over logical row-major tensor bytes, PyTorch dtype spelling including
`torch.`, strides in elements. Compare whole records for exact equality.
SHA-256 does not include dtype or shape; the other fields matter.

The two replacement sites are the native pipeline config's
`postprocess_image(outputs)` return and the real WanImageEmbedding return.
A/B return an identity copy at both sites; D returns the corresponding
same-rank B data. Only B writes raw donor bytes (`r{rank}.clip.bin`,
`r{rank}.adapter.bin` under its arm). All 100 B adapter results must agree
before that single retained buffer can be used across calls. D verifies the
old runtime and adapter parameters against A, the native CLIP against A,
the actual BF16 adapter input against B, and the native adapter result
before replacing it. When the input matches the registered H200 old-on-B
operand, D also checks the registered raw old result. A/B never require
the H200 outcome. No media, prompt text, paths to request assets, model
predictions, or latents are serialized as raw data.
