"""L0, the platform: facts about the node atrium runs on, read from the node itself, and
its host memory prepared for a host arena. `topology`: the NIC rails of the GPUs and NUMA nodes, and the NVLink fabric
the node belongs to; `hostmem`: the NUMA node's free memory and watermarks, the page-cache reclaim, the reserve below
an arena; `cgroup`: the room under the process's memory cgroup limit; `unboost`: the watermark-boost clear. Imports
nothing from atrium outside this package, or from an engine."""
