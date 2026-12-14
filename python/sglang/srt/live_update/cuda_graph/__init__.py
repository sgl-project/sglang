"""CUDA graphs in a live update: reuse the captured graphs when an edit allows it, recapture when it does not.

A captured graph replays the kernels, launch configurations and arguments of the code that ran during capture.
Part 3.3 makes a Model Forward edit correct by releasing every graph and capturing again, which costs seconds to
tens of seconds per update. Many edits need less. This package decides, per rank, what the graphs need and does
the lighter work in place:

    KEEP            no captured graph launches the changed code (it ran only on eager paths)
    PATCH           same nodes and edges: a kernel build swapped for one with the same arguments, or a new launch
                    configuration; edit the template copies and push each into its executable
    REINSTANTIATE   nodes or edges change (a PDL edge made a full dependency, a node added): edit a clone of each
                    template, instantiate it, and install the executable under SGLang's graph object
    RECAPTURE       a changed Python function ran while graphs were captured, backends are rebuilt, or the
                    templates cannot be trusted: release and capture again (stages.rebuild)

Modules:

    spec.py      the types exchanged: GraphAction, KernelRef, Launch, KernelSwap, OpSwap, RegionSwap, GraphPlan
    planner.py   plan_graph_update(): the rule from a live-update Plan and the rank's inventory to a GraphPlan
    cost.py      GraphCosts: optional rank-local paired timings for choosing recapture over a safe update
    registry.py  GraphRegistry: template copies made at capture end, executable installs, the capture decorator
    driver.py    the CUDA driver calls on templates and executables
    updater.py   CudaGraphUpdater: apply, verify, compact and undo a GraphPlan on the registered graphs
    probe.py     what an op launches, from one call captured into a throwaway graph
    rank.py      GraphStep: what RankUpdater calls in SWAP_AND_FLUSH, REBUILD_AND_VERIFY and UNDO
    rpc.py       the development entry through Engine.collective_rpc until the /live_update route lands

Where it meets SGLang:

- ``cuda_graph_setup.py`` decorates the capture functions with ``registry.registered(tag)``. With
  ``SGLANG_LIVE_UPDATE_CUDA_GRAPH=1`` the first capture arms a torch capture-end hook; from then on every captured
  graph of the process keeps a template copy, including graphs captured again later.
- ``RankUpdater`` calls ``GraphStep.decide`` before the code swap; ``GraphPlan.release_graphs`` is the
  ``release_graphs`` argument of ``stages.teardown_before_swap``. After the swap and kernel activation it calls
  ``stages.rebuild`` with ``GraphStep.stage_rerun(plan)`` and then ``GraphStep.rebuild``. A failure before any graph
  was released is undone in place with ``GraphStep.undo``, so it needs no warm restart.
- A ``KernelAdapter`` that also implements ``graph_swaps`` (rank.GraphAwareKernelAdapter) lets kernel builds be
  patched into graphs; without it a kernel edit recaptures.
- Any graph change marks a saved graph archive stale (``RankScheduler.invalidate_cuda_graph_archive``, Part 2.4).

Optional cost policy (off by default):

- Use one ``costs = GraphCosts()`` per engine and rank. Pass it only when the caller can release and
  recapture the same change from the new code. Start a new profile after changing the model, engine
  configuration or hardware. ``gp = step.decide(plan=plan, swaps=swaps, costs=costs)`` sets
  ``key = costs.current`` (None if ineligible). As usual, agree on all ranks' votes before teardown.
- In calibration runs only, time both successful alternatives on equivalent pools. For a non-None key,
  call ``costs.record(key, apply_ms=hot_ms, recapture_ms=cold_ms)``. Measure the entire synchronized
  ``step.rebuild`` vs release, warmup and recapture with recording enabled. Exclude shared work,
  canary and decide; do not use just the receipt's apply_ms. No calibration runs on live requests.
- With at least three pairs for this graph layout and target mix, recapture if the median of the
  last seven cold/hot ratios is below 0.9. Otherwise keep the safety planner's action. The policy
  never enables a swap, changes a mandatory recapture, or discards a graph-only topology edit.

Replacing a static region (e.g. two ReLUs followed by RoPE):

- Before capture, put ``@recorded_region("relu_rope")`` on the function enclosing the launches.
  It must return *all* externally visible outputs. Use positional, disjoint contiguous CUDA tensors
  on one device. No RNG, aliasing, hidden side effects, communication, or nested recorded sites.
- Supply a preloaded launcher ``fused(*inputs, out=outputs)`` writing the original buffers, with no
  allocations or return value. Keep the build alive through replay and rollback. Run
  ``verify_region_swap(RegionSwap(region="relu_rope"), original, fused, samples)`` on scratch inputs
  covering each layout. Only declare covered functions and source paths entirely owned by the region.
- By default the verifier requires unchanged inputs and byte-identical outputs in order. Declare
  in-place state by positional index with ``mutable_inputs=(0, 1)`` to compare its final bytes too.
  Use ``unordered_rows=(i, k, v)`` only if downstream consumers allow a common permutation of
  unique indices and their associated K/V rows. Padding must be a suffix of -1 indices. Different
  selected indices, including at ties, fail verification. See ``test_cuda_graph_qsa.py``.
- Set ``RegionSwap(..., preserve_internal_pdl=True)`` only for a trusted launcher with matching
  producer/consumer synchronization. This reproduces its verified internal kernel dependencies,
  never promotes an external edge, and does not prove the kernels synchronize correctly.
- A newly consumed dynamic value (e.g. route IDs) must already be live at the **region** boundary.
  Record its producer's output as an input when capturing the original graph. Never bind samples
  or assume a dead intermediate is still available. For temporary storage, ``scratch_bytes=N``
  gives each site its own ``scratch=`` uint8 vector of N bytes (multiple of 256). Use views only:
  no allocations, escapes or cross-replay state. The canary tries two different initial fills and
  binds offsets and remaining argument bytes. It does not prove arbitrary kernels stay in bounds.
  Budget N times the site count per live generation, including rollback generations. See
  ``test_cuda_graph_marlin.py``. With zero bytes the original out-only API is unchanged.
- Pass the verified swap to ``GraphStep.decide(region_swaps=[swap], plan=plan)``. If REINSTANTIATE,
  ``step.rebuild(op_impls={"relu_rope": fused})`` replaces the chains on cloned templates, with full
  dependencies at both boundaries. The old graph pool stays live. Use normal undo/retire semantics.
  Missing or unsafe sites force RECAPTURE; a stale plan at apply time raises GraphUpdateRefused.
  See ``test/manual/live_update/test_cuda_graph_region.py`` for a complete example.

Removing redundant stream waits (single rank only):

- Use ``registry.record_schedule("route", old_fn, *inputs)`` for the entire fork/join sequence,
  including repeated uses of the same side stream. Return the variable intermediates too.
  This is only for trusted host scheduling changes: no kernel or launch attribute edits, input
  mutation, communication, RNG, or hidden state changes. The kernels must already have a unique
  order. Actual parallel branches and dependencies into or out of the interior are refused.
- ``verify_schedule_swap(RegionSwap(region="route"), old_fn, new_fn, samples)`` checks the
  captured launches, argument bytes and CUDA dependency ports, then replays the new, original
  and pruned scratch graphs. The new graph must be exactly the original consecutive chain.
  Pass this swap to ``decide`` as above but omit it from ``op_impls``: rebuild removes only
  the verified extra edges on a clone. See ``test/manual/live_update/test_cuda_graph_mega.py``.
"""
