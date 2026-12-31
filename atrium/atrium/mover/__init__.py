"""Engine-independent movers of KV slots: ``slots`` (memory laid out in slots, byte extents), ``copier`` (copy-engine
copies of slot extents between any two mapped stores, cudaMemcpyBatchAsync), ``names`` (a variable name other units
import without the mover's dependencies), ``nic`` (one-sided RDMA over the NICs with NIXL / UCX rc, GPUDirect for GPU
memory), ``nicloop`` (the NIC transfers driven by a native thread, not the interpreter), ``pacer`` (bulk copies to
host memory in slices, one in flight, so the executor's own small copies are not queued behind them), ``pagegather``
(pool pages of many small buffers gathered on the GPU, copied to host memory as one block and scattered into a host
arena by native threads; opt-in, through the pacer), ``streams`` (the CUDA streams atrium makes for its own copies,
``TRTLLM_ATRIUM_OWN_STREAMS``)."""
