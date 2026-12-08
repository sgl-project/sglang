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

    spec.py      the types exchanged: GraphAction, KernelRef, Launch, KernelSwap, TopologyEdit, GraphPlan
    planner.py   plan_graph_update(): the rule from a live-update Plan and the rank's inventory to a GraphPlan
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
"""
