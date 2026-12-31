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

    spec.py          types exchanged by the planner, independent of torch and the CUDA driver
    planner.py       plan_graph_update(): the rule from a live-update Plan and the rank's inventory to a GraphPlan
    recording.py     rank-local call sites, frozen arguments and non-owning tensor views
    region_record.py region recording, memory bindings, boundary checks and schedule signatures
    registry.py      graph lifetime, capture hooks, inventory and executable installs; adapter import path
    driver.py        the CUDA driver calls on templates and executables
    arguments.py     kernel ABI checks, owned argument buffers and per-site pointer rebinding
    topology.py      node ordering, dependency edits and replacement of linear node chains
    updater.py       CudaGraphUpdater: apply, verify and undo a GraphPlan on the registered graphs
    step.py          GraphStep: local plans, adapter coverage, rollback history and build release
    rank.py          cross-rank preflight, collective synchronization, plan votes and apply rollback
    rpc.py           the development entry through Engine.collective_rpc until the /live_update route lands

Probing and verification:

    probe.py        stable adapter entry point for the helpers below
    capture.py      shared launch probes, operator recapture, captured node chains and ReplayCheck
    kernel_swap.py  KernelSwap construction, activation, stateful and collective canaries
    op_swap.py      OpSwap canaries for whole operators, individual stages and collectives
    region_swap.py  RegionSwap verification, dispatch templates, pointer rebinding and schedule checks
    local_mapping.py    local canary coverage per CUfunction and launch configuration
    triton_capture.py   compiled kernel lifetimes and frozen MoE launch records per graph
    triton_moe.py       fused MoE and sum-reduce swap policy
    route_warp.py       local CUDA JIT softmax routing policy

Where it meets SGLang:

- ``cuda_graph_setup.py`` decorates the capture functions with ``registry.registered(tag)``. With
  ``SGLANG_LIVE_UPDATE_CUDA_GRAPH=1`` the first capture arms a torch capture-end hook; from then on every captured
  graph of the process keeps a template copy, including graphs captured again later.
- Before the code swap, run ``GraphStep.decide`` inside ``rank.agree_graph_plans``. Pass the agreed
  ``GraphPlan.release_graphs`` to ``stages.teardown_before_swap``. After activation, ``stages.rebuild``
  runs ``GraphStep.stage_rerun(plan)``. For in-place updates, ``rank.agree_apply_results`` wraps
  ``GraphStep.rebuild`` and undoes successful peers if any rank failed. Both votes need the same gather:
  ``rank.control_gather`` for scheduler requests, ``rank.gather`` bound to the participating group otherwise.
  The development RPC reports RECAPTURE without running the stage rebuild itself.
- Pass ``swaps=`` to ``GraphStep.decide`` for all three GraphSwap strategies. KernelSwap reuses arguments,
  OpSwap relaunches recorded calls, and RegionSwap replaces isolated subgraphs. Stages and regions still
  require isolated plans. Supply local launchers by name in ``rebuild(op_impls=...)``, not in the plan.
- Before probing, the adapter declares ``graph_communication(build)`` for every old and new
  build without running it. Use ``KernelCommunication.LOCAL`` only if all launch paths are local;
  ``COLLECTIVE`` requires coordinated probes and canaries on the same group of at least two ranks.
  Unknown or mixed communication within an adapter requires recapture. Kernel names can veto a
  declaration but cannot establish locality. A false declaration can hang peers at the first warmup.
- All ranks call ``rank.graph_swaps`` together. The adapter receives ``communication`` and ``group``
  as keywords in ``graph_swaps``. Pass the mode to probes and swaps. For collectives use
  ``probe_collective`` on each rank in the same order, pass its results to ``swap_from_probes``,
  then call ``verify_collective_swap`` (or ``verify_collective_op_swap`` for an OpSwap).
  Only one collective adapter can participate per transaction. ``graph_kernels`` identifies old
  modules without launching. Only verified op/region sites owned by the adapter can cover an old launch.
  Unknown coverage (None) requires recapture for a kernel edit; an explicit empty list means no swaps.
- Local JIT adapter policies in ``probe`` consume an already verified, staged build and the active
  registry entries on the current rank. ``build_triton_moe_swaps`` requires a single module edit
  with no changed host dispatch, device helper or external callers. The adapter must retain the
  returned target objects by build digest until ``GraphStep.release_builds`` permits release.
  Graph entries hold the original compiled kernels independently of cache eviction and undo.
  For CUDA JIT, check ``is_local_route_warp`` on both manifests before probing, record calls as
  ``cuda_jit/{spec_id}/run``, and pass the original CUmodules to ``build_route_warp_swaps``.
  A refused or incomplete mapping requires recapture of the transaction, never a partial swap.
- Any graph change marks a saved graph archive stale (``RankScheduler.invalidate_cuda_graph_archive``, Part 2.4).

Replacing a static region (e.g. two ReLUs followed by RoPE):

- Before capture, put ``@recorded_region("relu_rope")`` on the function enclosing the launches.
  It must return *all* externally visible outputs. Use positional, disjoint contiguous CUDA tensors
  on one device. No RNG, aliasing, hidden side effects, communication, or nested recorded sites.
- Supply a preloaded launcher ``fused(*inputs, out=outputs)`` writing the original buffers, with no
  allocations or return value. Keep the build alive through replay and rollback. Run
  ``verify_region_swap(RegionSwap(region="relu_rope", communication=KernelCommunication.LOCAL),
  original, fused, samples)`` on scratch inputs
  covering each layout. Only declare covered functions and source paths entirely owned by the region.
- For ``template_args`` or ``template_chain``, apply the same ``registry.RegionDispatch(key)``
  to the original function (below ``@recorded_region``) and the out launcher before capture
  and verification. The key identifies the frozen specialization, e.g. activation kind and
  quantization mode. By default, relaunch every site and compare its kernel chain, launch
  configuration, tensor bindings and literal bytes with the canary before editing any graph.
  Use ``static=True`` only if the key and I/O layout fully determine that launch; this reuses
  one template per layout. Neither a matching shape nor one passing sample proves this.
  Leave dispatch undeclared if it depends on state the adapter cannot reproduce: recapture.
- A missing or inconsistent template contract at planning time requests RECAPTURE. A dispatch
  mismatch discovered during rebuild raises ``GraphDispatchRefused`` and changes the local
  plan to RECAPTURE. Undo successful peers and agree again before collectively recapturing.
- By default the verifier requires unchanged inputs and byte-identical outputs in order. Declare
  in-place state by positional index with ``mutable_inputs=(0, 1)`` to compare its final bytes too.
  Use ``unordered_rows=(i, k, v)`` only if downstream consumers allow a common permutation of
  unique indices and their associated K/V rows. Padding must be a suffix of -1 indices. Different
  selected indices, including at ties, fail verification.
- Set ``RegionSwap(..., preserve_internal_pdl=True)`` only for a trusted launcher with matching
  producer/consumer synchronization. This reproduces its verified internal kernel dependencies,
  never promotes an external edge, and does not prove the kernels synchronize correctly.
- A newly consumed dynamic value (e.g. route IDs) must already be live at the **region** boundary.
  Record its producer's output as an input when capturing the original graph. Never bind samples
  or assume a dead intermediate is still available. For temporary storage, ``scratch_bytes=N``
  gives each site its own ``scratch=`` uint8 vector of N bytes (multiple of 256). Use views only:
  no allocations, escapes or cross-replay state. The canary tries two different initial fills and
  binds offsets and remaining argument bytes. It does not prove arbitrary kernels stay in bounds.
  Budget N times the site count per live generation, including rollback generations.
  With zero bytes the original out-only API is unchanged.
- Pass the verified swap to ``GraphStep.decide(swaps=[swap], plan=plan)``. If REINSTANTIATE,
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
- ``verify_schedule_swap(RegionSwap(region="route", communication=KernelCommunication.LOCAL),
  old_fn, new_fn, samples)`` checks the
  captured launches, argument bytes and CUDA dependency ports, then replays the new, original
  and pruned scratch graphs. The new graph must be exactly the original consecutive chain.
  Pass this swap to ``decide`` as above but omit it from ``op_impls``: rebuild removes only
  the verified extra edges on a clone. See ``test/manual/live_update/test_cuda_graph_region.py``.
"""
