# Using the four Ascend skills

Open the SGLang checkout that contains these skills. Describe the goal in plain
language. In a client supporting explicit skill selection, use one of the prompts
below. If discovery is unavailable, ask the agent to read the linked `SKILL.md`
directly under `.agents/skills/`. Keep the directories together in the checkout
so links to source, tests and other skills work.

## Example requests

- [Review](../SKILL.md) — “$ascend-develop-guides Review my diff for an Ascend
  change in ModelRunner. Identify the owner, non-NPU risks and smallest relevant
  tests. Leave the files unchanged.”
- [Model](../../ascend-model-develop/SKILL.md) — “$ascend-model-develop Plan
  Qwen3-0.6B BF16 bring-up on a 910C from my local checkpoint. I only have
  source access today. Give the launch, first request and accuracy check.”
- [Feature](../../ascend-feature-development/SKILL.md) — “$ascend-feature-development
  On 910C prefill logprobs drift only on a prefix hit. Compare eager and
  breakable prefill, keep decode fixed and show how to verify a real hit.”
- [Operator](../../ascend-kernel-develop/SKILL.md) — “$ascend-kernel-develop
  Explain why fused_split_qk_norm runs in MLA but not DSA at 65535 local rows.
  Identify branch prerequisites and an independent numerical reference.”

Share the smallest relevant log, command or diff. Include the exact chip variant,
model revision and goal if known. For performance work specify the traffic and
acceptance metric. For example, compare two prefill chunk sizes on the same AgentX
sessions at fixed concurrency while holding the TTFT limit constant.

## Optional read-only snapshot

Run the [probe](../scripts/probe.py) from the repository root using the Python
environment you want to inspect. Both switches are optional and independent.

```bash
python3 .agents/skills/ascend-develop-guides/scripts/probe.py \
  --model-dir "${MODEL:?local checkpoint directory}" \
  --server "${BASE:?HTTP origin such as http://127.0.0.1:30000}"
```

| JSON section | How to use it |
| --- | --- |
| `local` | Check Git revision, dirty state and installed distributions. If `sglang_from_checkout` is false, verify which tree the real launcher imports. Missing packages or tools on the client say nothing about a remote host. |
| `checkpoint` | Read local `config.json` metadata. Compare architecture, layout and quantization with the intended recipe. Weight loading still needs a separate test. |
| `server_info` | Compare resolved startup settings such as TP, attention DP, cache and graph backends with the command. |
| `model_info` | Check the model type and architectures currently served, including after a weight update. Confirm exact checkpoint identity separately. |

The script emits JSON even when one requested input fails. Exit 1 means inspect
the section with `error`. Missing metadata remains unknown. The two optional
HTTP GETs use the server origin without a path, credentials or redirects.
For protected deployments use an existing authenticated client and extract
the same fields locally. Avoid sharing raw server responses or credentials.
The script never launches a server, downloads weights, sends inference traffic
or proves numerical correctness, graph replay or device support.
