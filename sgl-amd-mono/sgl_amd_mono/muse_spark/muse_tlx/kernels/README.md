# TLX Muse Spark layer kernels

The TLX kernels the runner (`../runner.py`) launches: one persistent launch runs a whole Muse Spark
decoder layer (layers 1-60, MXFP4 experts) of one TP8 rank, for up to 16 one-token decode requests or
one verify of 8 rows. They are a TLX implementation based on TokenSpeed's Gluon monokernel for Muse
Spark (tokenspeed-kernel-amd), a derived work under its MIT licence (below and `LICENSE-tokenspeed`).

| file | contents |
| --- | --- |
| `plan.py`, `schedule.py` | the static work plan of a launch (stages, task placement, mailbox regions) and its device-side view |
| `mailbox.py` | the tagged-pair mailboxes the CTAs and ranks hand values through |
| `code_warm.py` | the stage that warms the launch's own code into every XCD's L2 |
| `bf16.py`, `mx.py`, `fp8.py`, `weights.py` | the GEMV building blocks, FP8 e4m3 conversion in integer ops, and the host-side weight layouts |
| `_tlx.py`, `glayouts.py`, `_scheduling.py`, `sched_barrier.ll` | TLX helpers: pinned layouts, barriers, wave-uniform values |
| `muse_spark/layer.py` | the layer kernel, its plan (`layer_plan`) and its launcher (`launch_layer`) |
| `muse_spark/*.py` | the layer's stages: qkvg, attention, attn_tail, moe_route, moe_pool, moe_experts, moe_tail |

The runner imports `muse_spark.layer` (`launch_layer`, `layer_plan`, `served_multi_req`) and
`mailbox` (`MAX_RETRIES`, the polls' retries before a trap, keyed by Triton from the runner's
deadline before it compiles; it is not in Triton's cache key, so clear the cache when the deadline
changes). The code is TLX (fbtriton or uTLX) and imports only on a GPU image.

pre-commit skips this directory: the kernels keep their own formatting.

## Licence

The kernels in this directory are derived from tokenspeed-kernel-amd and are distributed under its
MIT licence (`LICENSE-tokenspeed`):

```text
MIT License

Copyright (c) 2026 LightSeek Foundation <contact@lightseek.org>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
