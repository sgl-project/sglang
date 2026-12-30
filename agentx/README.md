# GLM-5.3-Flash on GB300

Use branch `agentx/glm53-flash-unified-20261230` of both forks. The two checkouts contain all four source configurations, including the CUDA and Python changes. The default package sources are the C61 configuration. Select the other configurations **before installing or building**. No branch switch, alternate Git ref, network access or pre-existing build cache is required to select a profile.

| Profile | Serving topology | GB300 GPUs |
| --- | --- | ---: |
| `c61` | Two TP2 prefill workers and four TP4 decode workers | 20 |
| `tp4-c1` | One TP4 worker | 4 |
| `tp8-c1` | One TP8 worker | 8 |
| `tp16-c1` | One TP16 worker | 16 |

## Prepare a matched pair

Run from the directory containing both repositories with Python 3.10+ and Git 2.31+ on Linux.

```bash
branch=agentx/glm53-flash-unified-20261230
git clone --depth 1 --branch "$branch" https://github.com/nv-samcheng/sglang.git
git clone --depth 1 --branch "$branch" https://github.com/nv-samcheng/sgl-nvidia-mega.git
python3 sglang/agentx/prepare.py --mega sgl-nvidia-mega --verify
python3 sglang/agentx/prepare.py --mega sgl-nvidia-mega tp16-c1 --output ./ready/tp16-c1
```

Use the exported `ready/tp16-c1/sglang` and `ready/tp16-c1/sgl-nvidia-mega` together. The output includes `profile.json` for provenance. Use a fresh output directory and a separate build cache for each profile. Export uses committed package sources from HEAD. Local edits to the package files are ignored. Make downstream edits in the exported copy.

## How the merge works

The four source trees have incompatible versions of the same modules. The differences cover draft sampling, the MoE execution path, graph staging and reductions. Combining them by taking a single side of a merge conflict would change at least one measured build.

The `agentx` directories hold the source differences in sequence from C61 to TP4, TP8 and TP16. The helper checks the matching manifests, verifies each patch digest and compares each complete Git tree with the measured snapshot using a temporary index. It publishes the output directory only after both trees match. You can use a shallow clone because the deltas travel with the branch.

Use the matching server settings and the original model revision. Timing and accuracy use different launch settings. For native quality checks, remove all simulated speculative acceptance settings. The source check does not run the benchmark or establish an accuracy score.
