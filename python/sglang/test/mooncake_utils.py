import os
import signal
import socket
import subprocess
import tempfile
import time
from types import SimpleNamespace

import requests

from sglang.srt.disaggregation.common.peer import PeerLayout
from sglang.srt.disaggregation.mooncake.buffers import (
    PEER_STAGING_KEY,
    BufferKeys,
    BufferKind,
    MooncakeBufferDesc,
    MooncakeBufferKey,
)
from sglang.srt.disaggregation.mooncake.peer import MooncakePeer
from sglang.srt.disaggregation.mooncake.transport import (
    MooncakeTransport,
    Registration,
)
from sglang.test.server_fixtures.disaggregation_fixture import (
    get_rdma_devices_args,
)
from sglang.test.test_utils import find_available_port


class MooncakeTestServices:
    """Lifecycle for a local Mooncake master and external storage client.

    With ``p2p_handshake``, servers exchange engine metadata by P2P handshake
    and provide the store segments themselves, as when no metadata service is
    deployed. Only the master runs then.
    """

    def __init__(
        self,
        *,
        protocol: str = "rdma",
        store_segment_size: int = 4 * 1024**3,
        device: str | None = None,
        local_hostname: str | None = None,
        p2p_handshake: bool = False,
    ):
        self.protocol = protocol
        self.p2p_handshake = p2p_handshake
        self.store_segment_size = store_segment_size
        self.device = device if device is not None else self._default_device(protocol)
        self.local_hostname = local_hostname or "127.0.0.1"

        # The bases overlap (50051/50052, 8080/8081) and nothing binds until
        # start(), so draws must exclude each other or two services can share one.
        taken: set[int] = set()

        def pick_port(base_port: int) -> int:
            port = find_available_port(base_port)
            while port in taken:
                port = find_available_port(base_port)
            taken.add(port)
            return port

        self.master_port = pick_port(50051)
        self.master_metrics_port = pick_port(9003)
        self.metadata_port = pick_port(8080)
        self.store_port = pick_port(50052)
        self.store_http_port = pick_port(8081)

        self.metadata_process = None
        self.master_process = None
        self.store_process = None
        self._log_paths: dict[str, str] = {}

    @staticmethod
    def _default_device(protocol: str) -> str:
        configured = os.environ.get("SGLANG_TEST_MOONCAKE_DEVICE")
        if configured is not None:
            return configured
        if protocol == "rdma":
            return get_rdma_devices_args().split(",")[0]
        return ""

    def start(self):
        if not self.p2p_handshake:
            self.metadata_process = self._launch(
                "metadata service",
                [
                    "python3",
                    "-m",
                    "mooncake.http_metadata_server",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self.metadata_port),
                ],
            )
        try:
            self.master_process = self._launch(
                "master service",
                [
                    "mooncake_master",
                    "--port",
                    str(self.master_port),
                    "--metrics_port",
                    str(self.master_metrics_port),
                ],
            )
            self._wait_for_core_services()
            if self.p2p_handshake:
                return
            self.store_process = self._launch(
                "store service",
                [
                    "mooncake_client",
                    f"--host={self.local_hostname}",
                    f"--port={self.store_port}",
                    f"--master_server_address=127.0.0.1:{self.master_port}",
                    f"--metadata_server=http://127.0.0.1:{self.metadata_port}/metadata",
                    f"--protocol={self.protocol}",
                    f"--device_names={self.device}",
                    f"--global_segment_size={self.store_segment_size}",
                    "--enable_http_server=true",
                    f"--http_port={self.store_http_port}",
                ],
                env={**os.environ, "MC_MS_AUTO_DISC": "0"},
            )
            self._wait_for_store()
        except Exception:
            self.stop()
            raise

    def stop(self):
        for name in ("store_process", "master_process", "metadata_process"):
            process = getattr(self, name)
            if process is None:
                continue
            self._stop_process_group(process)
            setattr(self, name, None)

    def server_env(self) -> dict[str, str]:
        if self.p2p_handshake:
            metadata_server = "P2PHANDSHAKE"
            global_segment_size = str(self.store_segment_size)
        else:
            metadata_server = f"http://127.0.0.1:{self.metadata_port}/metadata"
            global_segment_size = "0"
        return {
            "MOONCAKE_MASTER": f"127.0.0.1:{self.master_port}",
            "MOONCAKE_PROTOCOL": self.protocol,
            "MC_MS_AUTO_DISC": "0",
            "MOONCAKE_DEVICE": self.device,
            "MOONCAKE_LOCAL_HOSTNAME": self.local_hostname,
            "MOONCAKE_TE_META_DATA_SERVER": metadata_server,
            "MOONCAKE_GLOBAL_SEGMENT_SIZE": global_segment_size,
        }

    def master_metric(self, name: str) -> float:
        response = requests.get(
            f"http://127.0.0.1:{self.master_metrics_port}/metrics",
            timeout=5,
        )
        response.raise_for_status()
        prefix = f"{name} "
        for line in response.text.splitlines():
            if line.startswith(prefix):
                return float(line.split()[1])
        raise AssertionError(f"{name} is missing from Mooncake master metrics")

    def _launch(self, name: str, command, env=None):
        log = tempfile.NamedTemporaryFile(
            prefix=f"mooncake-{name.split()[0]}-", suffix=".log", delete=False
        )
        self._log_paths[name] = log.name
        with log:
            return subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                preexec_fn=os.setsid,
                env=env,
            )

    def _wait_for_core_services(self, timeout: int = 30):
        deadline = time.monotonic() + timeout
        master_ready_at = time.monotonic() + 3
        while time.monotonic() < deadline:
            if self.metadata_process is not None:
                self._raise_if_exited(self.metadata_process, "metadata service")
            self._raise_if_exited(self.master_process, "master service")
            try:
                if self.metadata_process is not None:
                    requests.get(
                        f"http://127.0.0.1:{self.metadata_port}/metadata",
                        timeout=2,
                    )
                if time.monotonic() >= master_ready_at:
                    return
            except requests.RequestException:
                pass
            time.sleep(1)
        raise TimeoutError("Timed out waiting for Mooncake metadata and master")

    def _wait_for_store(self, timeout: int = 90):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._raise_if_exited(self.store_process, "store service")
            try:
                with socket.create_connection(
                    (self.local_hostname, self.store_port), timeout=2
                ):
                    return
            except OSError:
                time.sleep(1)
        raise TimeoutError("Timed out waiting for Mooncake store")

    def _raise_if_exited(self, process, name: str):
        returncode = process.poll()
        if returncode is None:
            return
        with open(self._log_paths[name], errors="replace") as f:
            tail = "".join(f.readlines()[-30:])
        raise RuntimeError(
            f"Mooncake {name} exited with code {returncode}; log tail:\n{tail}"
        )

    @staticmethod
    def _stop_process_group(process):
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
            process.wait(timeout=10)
        except ProcessLookupError:
            return
        except (subprocess.TimeoutExpired, OSError):
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                process.wait(timeout=5)
            except (ProcessLookupError, subprocess.TimeoutExpired, OSError):
                pass


def engine_writes(fn):
    """A Mooncake engine stand-in whose batch_transfer_sync hands `fn`
    (session, [(src, dst, length), ...]) and returns what `fn` returns."""
    return SimpleNamespace(
        batch_register=lambda ptrs, lengths: 0,
        batch_transfer_sync=lambda session, srcs, dsts, lengths, intent=None: fn(
            session, list(zip(srcs, dsts, lengths))
        ),
    )


def peer_layout(**fields) -> PeerLayout:
    """A decode's PeerLayout: an empty TP1 layout with `fields` overriding it."""
    empty = dict(
        tp_rank=0,
        attn_tp_size=1,
        kv_item_len=0,
        state_item_lens=[],
        state_dim_per_tensor=[],
        kv_layer_ids=[],
        state_layer_ids=[],
    )
    return PeerLayout(**{**empty, **fields})


def mooncake_peer(
    transport,
    session_id,
    *,
    addr=("127.0.0.1", 1234),
    kv=(),
    aux=(),
    state=(),
    staging=0,
    layout=None,
    dcp_token_item_lens=None,
) -> MooncakePeer:
    """A not yet layout-checked MooncakePeer whose buffers `transport` imported
    at the given base addresses."""
    ptrs = (list(kv), list(aux), [list(s) for s in state])
    keys = BufferKeys.for_buffers(*ptrs)
    export_keys = keys.flat()
    bases = [ptr for _, ptr in keys.pair(*ptrs)]
    if staging:
        export_keys.append(PEER_STAGING_KEY)
        bases.append(staging)
    if layout is None:
        layout = peer_layout()
    return MooncakePeer(
        addr=addr,
        session_id=session_id,
        remote=transport.import_buffers(
            MooncakeBufferDesc(session_id=session_id, bases=bases), export_keys
        ),
        layout_rejection=None,
        layout=layout,
        has_elided_kv=0 in layout.kv_item_lens,
        dcp_token_item_lens=dcp_token_item_lens,
        keys=keys,
        state_strides_validated=False,
    )


def attach_mooncake_transport(
    manager,
    engine,
    *,
    kv=(),
    aux=(),
    state=(),
    staging=(),
    peer_kv=(),
    peer_aux=(),
    peer_state=(),
    peer_staging=0,
    sessions=("session",),
    layout=None,
    dcp_token_item_lens=None,
):
    """Give `manager` a real MooncakeTransport over `engine`: this side's buffers
    registered, and a MooncakePeer in manager._peers for every session in
    `sessions`, importing the peer's buffers. Returns manager._peers."""
    transport = MooncakeTransport(engine=engine)
    staging_keys = {
        ptr: MooncakeBufferKey(BufferKind.STAGING, i) for i, ptr in enumerate(staging)
    }
    local = (list(kv), list(aux), [list(s) for s in state])
    local_keys = BufferKeys.for_buffers(*local)
    local_buffers = local_keys.pair(*local)
    local_buffers += [(key, ptr) for ptr, key in staging_keys.items()]
    transport.register_all(
        [
            Registration(key=key, ptr=ptr, length=1, device=0)
            for key, ptr in local_buffers
        ]
    )
    manager.transport = transport
    manager._staging_keys = staging_keys
    manager._local_keys = local_keys
    manager._peers = {
        session: mooncake_peer(
            transport,
            session,
            kv=peer_kv,
            aux=peer_aux,
            state=peer_state,
            staging=peer_staging,
            layout=layout,
            dcp_token_item_lens=dcp_token_item_lens,
        )
        for session in sessions
    }
    return manager._peers
