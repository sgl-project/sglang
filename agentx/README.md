# GLM-5.3-Flash on GB300

Install the matching SGLang and SGL NVIDIA MegaKernel runtime revisions together in one image. Set `SGLANG_GLM53_FLASH_PROFILE` in each worker **before the first import**. Use a fresh process when changing profiles. The profile selects the implementation. The preset supplies defaults and explicit optimization settings take precedence. Use the full recipe for capacity, precision, numeric settings, topology and launch flags.

| Profile | Role | TP | Workers | SGLANG_GLM53_FLASH_PRESET |
|---|---|---:|---:|---|
| `tp4-c1` | Aggregate | 4 | 1 | `gb300-tp4-c1` |
| `tp8-c1` | Aggregate | 8 | 1 | `gb300-tp8-c1` |
| `tp16-c1` | Aggregate | 16 | 1 | `gb300-tp8-c1` |
| `c61` | Prefill | 2 | 2 | Unset |
| `c61` | Decode | 4 | 4 | `gb300-tp4-c48` |

The TP16 recipe inherits the TP8 preset and overrides individual switches. C61 uses both roles in one deployment. Leaving the profile unset keeps the default implementation for existing launches. Set it explicitly for these four configurations so the worker can check its resolved role, TP and preset.

Keep writable JIT and extension caches separate by image, job, profile and role. For native quality runs, start clean workers without any inherited `SGLANG_SIMULATE_ACC_*` variables. Check the worker configuration and dispatch records after warmup. The timed recipe uses MTP5, match-expected at 3.6 and real draft tokens.

## Historical references

The patch files and `profiles.json` preserve the original source comparisons. The export tool checks complete trees and only applies to the original SGLang `ba0ee9717e453548e227e18bad66a081f6663afc` and Mega `698bfc46129d0aac724572ea14ffaba2276363c6` reference pair. Do not run it on the integrated branch or at launch. The Docker pins from `ba2a26ba92ff795c2e13b927a02294acabf5c7d5` describe the base image. The private candidate build takes both integrated source archives listed in the paired release manifest.
