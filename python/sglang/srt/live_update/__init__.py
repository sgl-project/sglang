"""Live code update: swap edits into a running engine (sgl-project/sglang#55337).

Development only, behind ``--enable-live-update``. An edit gets one of two
answers: a live update swaps function bodies in the rank processes and rebuilds
the state built from them; a warm restart starts the rank processes again from
the edited tree while the HTTP process keeps the port. Each module below is an
interface that the roadmap part next to it implements:

    recorder.py     1.3  which startup stages each function ran in, per process
    source_tree.py  1.2  the engine-owned copy of the source tree
    differ.py       1.4  diff by definition: changed bodies and refusals
    plan.py         1.4  the level of an edit, over every process
    manager.py      1.6  the transaction on a rank: check, prepare, commit, rollback
    scheduler.py    1.6  what the transaction calls on a rank's Scheduler
    swap.py         3.1  replace code objects in place, keep an undo list
    stages.py       3.3  release the CUDA graphs, re-run backend init and capture
    kernels.py      4    build kernels aside at prepare, switch them in at commit
"""
