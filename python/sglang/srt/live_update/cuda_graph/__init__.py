"""Opt-in CUDA graph reuse on a drained rank, not a serving RPC.

Enable SGLANG_LIVE_UPDATE_CUDA_GRAPH before initial capture. Use one GraphStep
per complete registry. Trusted providers must prewarm and canary all relevant
specializations on scratch data, declare communication, and keep active builds
alive. KernelSwap preserves argument bytes. OpSwap requires a recorded local
launcher with explicit writes to existing buffers and no hidden side effects.

Call step.run(plan=plan, swaps=swaps, gather=gather) on every participating rank.
Use rank.control_gather for scheduler RPCs or bind rank.gather to the adapter group.
Return RECAPTURE plans to the stage manager; other actions return a rollback receipt.
Touched graphs get new executables, even for same-ABI swaps, so that replay
and undo never depend on an in-place driver update. Graphs using torch RNG
require recapture because direct launches bypass torch's RNG offset handling.
Never perform collective forwards in a local apply or verification callback.
Undo newest first. Retire displaced generations before releasing independently
owned builds, supplying a kernel handle from each module in the library.
"""
