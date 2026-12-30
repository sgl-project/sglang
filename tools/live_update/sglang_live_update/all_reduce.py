"""Reset graph input registration on recapture."""

from contextlib import contextmanager

from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as ar


class LiveUpdateAllReduce(ar.CustomAllReduceV2):
    """Reuse the existing pointer allocation after graph teardown."""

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

    def _close_graph_inputs(self) -> None:
        if self._ipc_manager is not None:
            self._ipc_manager.destroy()
        self._vmm_graph_input_manager.close()

    def reset_graph_inputs(self) -> None:
        if self.disabled or not self._supports_graph_inputs:
            return
        self._close_graph_inputs()
        self._init_graph_inputs()

    def close(self):
        # A reset can create a fresh IPC manager before the first capture.
        if getattr(self, "_ipc_manager", None) is not None and "obj" not in vars(self):
            self._ipc_manager.destroy()
        super().close()
        self._ipc_manager = None
        if hasattr(self, "_vmm_graph_input_manager"):
            del self._vmm_graph_input_manager
