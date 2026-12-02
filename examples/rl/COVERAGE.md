# Reference coverage (work in progress)

Reference: vLLM commit `be920925dbc4f1c7583f5bf653c6c7a4e601d67b`,
https://github.com/vllm-project/vllm/tree/be920925dbc4f1c7583f5bf653c6c7a4e601d67b/examples/rl

This inventory includes every Python file at that revision. Missing backends are
not represented by wrappers around a different transport.

| vLLM reference | SGLang counterpart | Status |
| --- | --- | --- |
| rlhf_http_ipc.py | same name | GPU smoke passed previously |
| rlhf_http_nccl.py | same name | GPU smoke passed previously, including TP2 |
| rlhf_http_ipc_no_vllm.py | rlhf_http_ipc_no_sglang.py | GPU smoke passed with standalone import guard |
| rlhf_http_nccl_no_vllm.py | rlhf_http_nccl_no_sglang.py | GPU smoke passed with standalone import guard |
| rlhf_async_new_apis.py | same name | HTTP/threaded producer instead of Ray; GPU smoke passed; does not yet verify mixed-weight stream suffix equivalence |
| skip_loading_weights_in_engine_init.py | same name | deterministic repeat-reload GPU check passed |
| batch_invariance/reproducibility_offline.py | same path | greedy and fixed-seed top-p singleton/batch/reversed-order GPU checks passed |
| pause_resume/pause_resume_offline.py | same path | in-place pause/resume GPU check passed |
| pause_resume/data_parallel_pause_resume.py | same path | offline Engine DP2 counterpart; both ranks pinned and checked, GPU passed; not external HTTP mode |
| routed_experts_e2e.py | same name | DeepSeek-V2-Lite-Chat TP2/EP2 deterministic capture/range/repeat GPU checks passed |
| rlhf_ipc_fsdp_ep.py | same name | dense and DeepSeek-V2-Lite-Chat TP2/EP2 GPU smoke passed (2 FSDP ranks) |
| rlhf_nccl_fsdp_ep.py | same name | dense and DeepSeek-V2-Lite-Chat TP2/EP2 GPU smoke passed (2 FSDP ranks) |
| rlhf_nccl_multi_source.py | same name | two disjoint trainer processes, one update session, separate NCCL groups; GPU passed |
| rlhf_m2n.py | pending | no SGLang M2N transfer backend found in current source |
| rlhf_sparse_nccl.py | pending | no checkpoint-coordinate sparse patch API found in current source |
| rlhf_sharded_rdt_small_ep.py | pending | no SGLang sharded-RDT backend found in current source |
| rdt_vllm_serve.py | pending with RDT backend | helper, not a standalone demo |
| rdt_weight_source.py | pending with RDT backend | FSDP checkpoint-name source helper |

Runtime scripts accept `--model /models/Qwen2.5-7B-Instruct --report result.json`.
Routed-expert validation requires an existing MoE checkpoint and refuses dense
models; no example should download a replacement model for this environment.
The runtime scripts are collected in `runtime_examples.py`; the standalone
trainers share `standalone_trainer.py`, which actively rejects SGLang imports.
The training process does not load SGLang; the inference server still must.

All observations refer to the pinned community runtime documented in the setup
README, not an editable install of the source checkout. Current scripts are
single-node examples. The batch-invariance check now also covers fixed-seed top-p sampling.
