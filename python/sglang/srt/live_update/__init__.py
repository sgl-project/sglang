"""Live code update: swap edits into a running engine.

Development only, behind ``--enable-live-update``. An edit gets one of two
answers: a live update swaps function bodies in the rank processes and rebuilds
the state built from them; a warm restart starts the rank and detokenizer
processes again from the edited tree while the HTTP process keeps the port.

    recorder.py     which startup stages each function ran in, per process
    stage_checks.py static CI checks for stage markers and startup boundaries
    source_tree.py  the engine-owned copy of the source tree and digests
    differ.py       diff by definition: changed/added bodies, imports, refusals
    plan.py         the level and artifact invalidation flags of an edit
    manager.py      parent coordinator and rank-side lockstep steps
    scheduler.py    what the rank updater calls on a rank's Scheduler
    swap.py         replace code objects in place, keep an undo list
    stages.py       release the CUDA graphs, reset memos, re-run capture
    kernels.py      build kernels aside at prepare, switch them in at commit
    cuda_graph/     patch or reinstantiate captured CUDA graphs, or request recapture
"""
