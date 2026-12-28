"""Opt-in CUDA graph reuse on a drained rank, not a serving RPC.

Enable SGLANG_LIVE_UPDATE_CUDA_GRAPH before initial capture. Use one GraphStep
per complete registry. Trusted providers must prewarm and canary all relevant
specializations on scratch data, declare communication, and keep active builds
alive. KernelSwap preserves argument bytes. OpSwap requires a recorded local
launcher with explicit writes to existing buffers and no hidden side effects.

Wrap step.decide in rank.agree_graph_plans. A RECAPTURE vote returns control
to the stage manager. Otherwise wrap step.rebuild in rank.agree_apply_results;
never perform collective forwards in a local apply or verification callback.
Undo newest first. Retire displaced generations before releasing independently
owned builds, supplying a kernel handle from each module in the library.
"""
