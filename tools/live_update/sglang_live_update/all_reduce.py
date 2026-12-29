"""Optional two-slot input registration for CUDA Graph rollback on TP workers."""

from contextlib import contextmanager

from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as ar


class LiveUpdateAllReduce(ar.CustomAllReduceV2):
    """Reuse the existing pointer allocation, keeping the old graph's rows pinned."""

    _saved_inputs = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.disabled:
            self._all_graph_rows = self._peer_ptr_table

    def _init_graph_inputs(self):
        self._ipc_manager = ar.IPCManager()
        self._vmm_graph_input_manager = ar.VmmGraphInputManager(
            obj=self, group=self.group, rank=self.rank, world_size=self.world_size
        )
        self._pending_graph_inputs = []
        self._num_registered_rows = 0

    def _allocate_graph_row(self, input, nbytes):
        # The parent bounds against the whole allocation. Check our view first.
        if self._num_registered_rows + len(
            self._pending_graph_inputs
        ) >= self._peer_ptr_table.size(0):
            raise RuntimeError("Graph input table overflow")
        return super()._allocate_graph_row(input, nbytes)

    @contextmanager
    def capture(self):
        with super().capture():
            try:
                yield
            except Exception:
                if not self.disabled:
                    self._pending_graph_inputs.clear()
                raise

    def can_stash_graph_inputs(self) -> bool:
        if self.disabled or not self._supports_graph_inputs:
            return True
        return (
            not self._in_capture
            and not self._pending_graph_inputs
            and self._num_registered_rows <= self._all_graph_rows.size(0) // 2
        )

    def _close_graph_inputs(self) -> None:
        if self._ipc_manager is not None:
            self._ipc_manager.destroy()
        self._vmm_graph_input_manager.close()

    def reset_graph_inputs(self) -> None:
        if self.disabled or not self._supports_graph_inputs:
            return
        self._close_graph_inputs()
        if self._saved_inputs is None:
            self._peer_ptr_table = self._all_graph_rows
        self._init_graph_inputs()

    def evict_stashed_graph_inputs(self) -> None:
        if self._saved_inputs is not None:
            _, _, ipc, vmm = self._saved_inputs
            ipc.destroy()
            vmm.close()
            self._saved_inputs = None

    def stash_graph_inputs(self) -> None:
        if self.disabled or not self._supports_graph_inputs:
            return
        if not self.can_stash_graph_inputs():
            raise RuntimeError("Graph inputs not ready for a half-table")
        self.evict_stashed_graph_inputs()
        # Views preserve captured row addresses. A new graph only sees the other half.
        left, right = self._all_graph_rows.chunk(2)
        if self._peer_ptr_table.storage_offset() != left.storage_offset():
            left, right = right, left
        self._saved_inputs = (
            left,
            self._num_registered_rows,
            self._ipc_manager,
            self._vmm_graph_input_manager,
        )
        self._peer_ptr_table = right
        self._init_graph_inputs()

    def restore_stashed_graph_inputs(self) -> None:
        if self.disabled or not self._supports_graph_inputs:
            return
        if self._saved_inputs is None:
            raise RuntimeError("Missing all-reduce graph input slot")
        self._close_graph_inputs()
        (
            self._peer_ptr_table,
            self._num_registered_rows,
            self._ipc_manager,
            self._vmm_graph_input_manager,
        ) = self._saved_inputs
        self._saved_inputs = None
        self._pending_graph_inputs.clear()

    def close(self):
        self.evict_stashed_graph_inputs()
        # A reset can create a fresh IPC manager before the first capture.
        if getattr(self, "_ipc_manager", None) is not None and "obj" not in vars(self):
            self._ipc_manager.destroy()
        super().close()
        self._ipc_manager = None
        if hasattr(self, "_vmm_graph_input_manager"):
            del self._vmm_graph_input_manager
