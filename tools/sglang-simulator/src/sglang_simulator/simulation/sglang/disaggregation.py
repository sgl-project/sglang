"""PD disaggregation hooks: run SGLang's disaggregated path without a network.

`FAKE_BOOTSTRAP_HOST` selects SGLang's fake KV sender and receiver. It is only
applied after `Req.__init__`, which would otherwise keep the request out of the
radix cache as it does for warmup requests. The PD runner models transfer time;
decode holds each fake transfer until its modelled completion.
"""

from sglang_simulator.hook import BaseHook
from sglang_simulator.simulation.manager.state import StateManager


class _SimulationBootstrapServer:
    """Keeps the bootstrap server lifecycle in simulation without binding a port."""

    def __init__(self, **kwargs):
        pass

    def shutdown(self):
        pass


_TRANSPORT_HOOKS_INSTALLED = False


def install_transport_hooks():
    """Called only by the simulator entry point, before the scheduler is imported."""
    global _TRANSPORT_HOOKS_INSTALLED
    if _TRANSPORT_HOOKS_INSTALLED:
        return

    from sglang.srt.disaggregation import utils
    from sglang.srt.distributed.device_communicators import mooncake_transfer_engine

    original_get_kv_class = utils.get_kv_class
    original_init = mooncake_transfer_engine.maybe_init_shared_mooncake_transfer_engine
    fake_manager = original_get_kv_class(
        utils.TransferBackend.FAKE, utils.KVClassType.MANAGER
    )

    class SimulationKVManager(fake_manager):
        # The default early allocation has no deferred bootstrap state or room waiters.
        deferred_bootstrap = None

        def __init__(
            self, args, disaggregation_mode, server_args, is_mla_backend=False
        ):
            if server_args.disaggregation_decode_allocation_policy != "early":
                raise ValueError(
                    "PD simulation requires decode allocation policy 'early'"
                )
            super().__init__(args, disaggregation_mode, server_args, is_mla_backend)

    def simulated_kv_class(transfer_backend, class_type):
        if class_type == utils.KVClassType.BOOTSTRAP_SERVER:
            return _SimulationBootstrapServer
        if class_type == utils.KVClassType.MANAGER:
            return SimulationKVManager
        return original_get_kv_class(utils.TransferBackend.FAKE, class_type)

    def maybe_init_engine(*, gpu_id):
        from sglang.srt.runtime_context import get_disagg

        if get_disagg().disaggregation_mode in ("prefill", "decode"):
            return
        return original_init(gpu_id=gpu_id)

    utils.get_kv_class = simulated_kv_class
    mooncake_transfer_engine.maybe_init_shared_mooncake_transfer_engine = (
        maybe_init_engine
    )
    _TRANSPORT_HOOKS_INSTALLED = True


class C_PrefillBootstrapQueueHook(BaseHook):
    """Select FakeKVSender on a prefill instance."""

    HOOK_CLASS_NAME = "PrefillBootstrapQueue"
    HOOK_MODULE_NAME = "sglang.srt.disaggregation.prefill"
    REQUIRED = True

    @classmethod
    def hook(cls, target) -> None:
        original_create_sender = target.create_sender

        def wrapped_create_sender(self, req, *args, **kwargs):
            from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST

            # Scoped to sender selection: the request keeps being scheduled.
            original_host = req.bootstrap_host
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
            try:
                created = original_create_sender(self, req, *args, **kwargs)
            finally:
                req.bootstrap_host = original_host
            if req.disagg_kv_sender is not None:
                # Simulated queueing is not paced by the fake sender's wall clock.
                req.disagg_kv_sender.waiting_timeout = float("inf")
            return created

        target.create_sender = wrapped_create_sender


class C_DecodeReceiverHook(BaseHook):
    """Select FakeKVReceiver on a decode instance."""

    HOOK_CLASS_NAME = "DecodePreallocQueue"
    HOOK_MODULE_NAME = "sglang.srt.disaggregation.decode"
    REQUIRED = True

    @classmethod
    def hook(cls, target) -> None:
        original_add = target.add

        def wrapped_add(self, req, *args, **kwargs):
            from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST

            # A router hands decode the prefill's real host; nothing is sent here.
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
            return original_add(self, req, *args, **kwargs)

        target.add = wrapped_add


class C_DecodeTransferQueueHook(BaseHook):
    """Gate fake KV completion on the simulator clock."""

    HOOK_CLASS_NAME = "DecodeTransferQueue"
    HOOK_MODULE_NAME = "sglang.srt.disaggregation.decode"
    REQUIRED = True

    @classmethod
    def hook(cls, target) -> None:
        from sglang_simulator.simulation.manager.env import Envs

        if Envs.simulation_mode() == "BLOCKING":
            # Standalone decode receives immediately through SGLang's fake backend.
            return
        original_poll_with_metadata_gate = target._poll_with_metadata_gate
        original_poll_with_staging = target._poll_with_staging

        def _gate_polls(polls, decode_reqs):
            from sglang.srt.disaggregation.base.conn import KVPoll

            now = StateManager.get_global_clock()
            for index, (poll, decode_req) in enumerate(zip(polls, decode_reqs)):
                rid = decode_req.req.rid
                done = StateManager.get_pending_transfer_completion(rid)
                if done is None:
                    # ReqList moves requests in directly; register the completion time on first poll.
                    custom = decode_req.req.sampling_params.custom_params or {}
                    simulation = custom.get("simulation") or {}
                    done = max(
                        now,
                        float(simulation.get("created_time", now))
                        + float(simulation.get("kv_xfer_visible_s", 0.0)),
                    )
                    StateManager.set_pending_transfer_completion(rid, done)
                if poll == KVPoll.Success and done is not None and now < done:
                    polls[index] = KVPoll.Transferring
                elif poll in (KVPoll.Success, KVPoll.Failed):
                    StateManager.clear_pending_transfer_completion(rid)
            return polls

        # The polls follow the queue's DecodeRequests; iterating the queue
        # itself yields their Reqs.
        def wrapped_poll_with_metadata_gate(self):
            return _gate_polls(
                original_poll_with_metadata_gate(self), list(self.queue.items())
            )

        def wrapped_poll_with_staging(self):
            return _gate_polls(
                original_poll_with_staging(self), list(self.queue.items())
            )

        target._poll_with_metadata_gate = wrapped_poll_with_metadata_gate
        target._poll_with_staging = wrapped_poll_with_staging
