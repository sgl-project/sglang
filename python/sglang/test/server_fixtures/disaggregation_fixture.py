import ctypes
import io
import logging
import os
import shlex
import shutil
import subprocess
import time
import warnings
from typing import ClassVar, Optional
from urllib.parse import urlparse

import requests

from sglang.srt.environ import envs
from sglang.srt.utils import kill_process_tree
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    get_gpu_count,
    is_in_ci,
    popen_launch_pd_server,
    popen_with_error_check,
    start_subprocess_fail_fast_watcher,
    terminate_and_kill_process_tree,
    try_cached_model,
)
from sglang.utils import wait_for_http_ready

logger = logging.getLogger(__name__)

# sgl-router fails a request that runs longer than this upstream timeout.
SGL_ROUTER_REQUEST_TIMEOUT_SECS = 1800


def configure_nixl_pd_backend(test_cls):
    test_cls.transfer_backend = ["--disaggregation-transfer-backend", "nixl"]
    # Keep these tests on the configured NIXL/UCX device selection rather than
    # inheriting the Mooncake fixture's per-side RDMA device lists.
    test_cls.rdma_devices = []


def assert_process_healthy(test_case, name, process, url, health_path="/health"):
    test_case.assertIsNotNone(process, f"{name} process was not started")
    test_case.assertIsNone(
        process.poll(),
        f"{name} exited unexpectedly with code {process.returncode}",
    )
    try:
        response = requests.get(f"{url}{health_path}", timeout=10)
    except requests.RequestException as e:
        test_case.fail(f"Failed to connect to {name} health endpoint: {e}")
    test_case.assertEqual(response.status_code, 200, response.text)


class PDDisaggregationServerBase(CustomTestCase):
    launch_module: ClassVar[str] = "sglang.launch_server"
    capture_per_side_logs: ClassVar[bool] = False
    extra_prefill_env: ClassVar[dict[str, str]] = {}
    extra_decode_env: ClassVar[dict[str, str]] = {}
    prefill_tp_size: ClassVar[int] = 1
    decode_tp_size: ClassVar[int] = 1
    decode_base_gpu_id: ClassVar[int] = 1
    # False for runners without RDMA NICs (e.g. Intel XPU): CI mode then skips the
    # NIC lookup, --disaggregation-ib-device, and the MC_GID_INDEX/UCX_NET_DEVICES env.
    use_rdma: ClassVar[bool] = True
    _prefill_stdout_buf: ClassVar[Optional[io.StringIO]] = None
    _prefill_stderr_buf: ClassVar[Optional[io.StringIO]] = None
    _decode_stdout_buf: ClassVar[Optional[io.StringIO]] = None
    _decode_stderr_buf: ClassVar[Optional[io.StringIO]] = None
    lb_request_timeout_secs: ClassVar[int] = SGL_ROUTER_REQUEST_TIMEOUT_SECS

    @classmethod
    def setUpClass(cls):
        os.environ["MC_TCP_ENABLE_CONNECTION_POOL"] = "true"
        # Mooncake binds its handshake RPC port at random from [15000, 17000]
        # by default, which overlaps the fixed test ports below on some runners
        # (base port 15000 on GPU 2), so it could grab prefill's HTTP port first.
        # Keep it above both the test ports and the ephemeral range.
        os.environ["MC_MIN_RPC_PORT"] = "61000"
        os.environ["MC_MAX_RPC_PORT"] = "65000"
        os.environ["SGLANG_ENABLE_RANK_CONSENSUS_CHECKER"] = "1"
        parsed_url = urlparse(DEFAULT_URL_FOR_TEST)
        cls.base_host = parsed_url.hostname
        base_port = str(parsed_url.port)
        cls.lb_port = base_port
        cls.prefill_port = f"{int(base_port) + 100}"
        cls.decode_port = f"{int(base_port) + 200}"
        cls.bootstrap_port = f"{int(base_port) + 500}"
        # Pin distinct nccl (torch.distributed rendezvous) ports below the
        # ephemeral range; otherwise both sides derive them from get_free_port()
        # and can race onto the same port, failing at init_process_group with
        # EADDRINUSE.
        cls.prefill_nccl_port = f"{int(base_port) + 300}"
        cls.decode_nccl_port = f"{int(base_port) + 400}"
        cls.prefill_url = f"http://{cls.base_host}:{cls.prefill_port}"
        cls.decode_url = f"http://{cls.base_host}:{cls.decode_port}"
        cls.lb_url = f"http://{cls.base_host}:{cls.lb_port}"
        cls.base_url = cls.lb_url
        print(
            f"{cls.base_host=} {cls.lb_port=} {cls.prefill_port=} {cls.decode_port=} "
            f"{cls.bootstrap_port=} {cls.prefill_nccl_port=} {cls.decode_nccl_port=}"
        )
        cls.process_lb, cls.process_decode, cls.process_prefill = None, None, None
        if cls.capture_per_side_logs:
            cls._prefill_stdout_buf = io.StringIO()
            cls._prefill_stderr_buf = io.StringIO()
            cls._decode_stdout_buf = io.StringIO()
            cls._decode_stderr_buf = io.StringIO()
        cls._fail_fast_stop = None

        # config transfer backend and rdma devices
        cls._mc_gid_index_set = False
        cls._ucx_net_devices_set = False
        if is_in_ci():
            cls.transfer_backend = ["--disaggregation-transfer-backend", "mooncake"]
            cls.rdma_devices = []
            if cls.use_rdma:
                _warn_if_rdma_unopenable()
                ib_devices = get_rdma_devices_args()
                cls.rdma_devices = ["--disaggregation-ib-device", ib_devices]
                cls._mc_gid_index_set = _maybe_set_roce_gid_index(ib_devices)
                cls._ucx_net_devices_set = _maybe_set_ucx_net_devices(ib_devices)
        else:
            cls.transfer_backend = [
                "--disaggregation-transfer-backend",
                envs.SGLANG_TEST_PD_DISAGG_BACKEND.get(),
            ]
            cls.rdma_devices = [
                "--disaggregation-ib-device",
                envs.SGLANG_TEST_PD_DISAGG_DEVICES.get(),
            ]
            if cls.rdma_devices[1] is None:
                cls.rdma_devices = []
                msg = "No RDMA devices specified for disaggregation test, using default settings."
                warnings.warn(msg)

    @classmethod
    def rdma_devices_for(cls, gpu_indices) -> list:
        """`--disaggregation-ib-device` args for a server pinned to these GPUs."""
        if not is_in_ci() or not cls.rdma_devices:
            return cls.rdma_devices
        return ["--disaggregation-ib-device", get_rdma_devices_args(gpu_indices)]

    # Subclasses can set these to customize server args
    extra_prefill_args = []
    extra_decode_args = []

    @classmethod
    def start_prefill(cls):
        prefill_args = [
            "--trust-remote-code",
            "--disaggregation-mode",
            "prefill",
            "--disaggregation-bootstrap-port",
            cls.bootstrap_port,
            "--nccl-port",
            cls.prefill_nccl_port,
            "--tp",
            str(cls.prefill_tp_size),
        ] + list(cls.extra_prefill_args)
        prefill_args += cls.transfer_backend + cls.rdma_devices_for(
            range(cls.prefill_tp_size)
        )
        cls.process_prefill = popen_launch_pd_server(
            cls.model,
            cls.prefill_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=prefill_args,
            env=dict(cls.extra_prefill_env),
            launch_module=cls.launch_module,
            return_stdout_stderr=(
                (cls._prefill_stdout_buf, cls._prefill_stderr_buf)
                if cls.capture_per_side_logs
                else None
            ),
        )

    @classmethod
    def start_decode(cls):
        decode_args = [
            "--trust-remote-code",
            "--disaggregation-mode",
            "decode",
            "--disaggregation-bootstrap-port",
            cls.bootstrap_port,
            "--nccl-port",
            cls.decode_nccl_port,
            "--tp",
            str(cls.decode_tp_size),
            "--base-gpu-id",
            str(cls.decode_base_gpu_id),
        ] + list(cls.extra_decode_args)
        decode_args += cls.transfer_backend + cls.rdma_devices_for(
            range(cls.decode_base_gpu_id, cls.decode_base_gpu_id + cls.decode_tp_size)
        )
        cls.process_decode = popen_launch_pd_server(
            cls.model,
            cls.decode_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=decode_args,
            env=dict(cls.extra_decode_env),
            launch_module=cls.launch_module,
            return_stdout_stderr=(
                (cls._decode_stdout_buf, cls._decode_stderr_buf)
                if cls.capture_per_side_logs
                else None
            ),
        )

    def assert_prefill_uses_copy_engine(self):
        log = self._prefill_stdout_buf.getvalue() + self._prefill_stderr_buf.getvalue()
        # On a fallback this line carries the reason.
        lines = [line for line in log.splitlines() if "PP transport: " in line]
        engaged = [line for line in lines if "PP transport: copy_engine" in line]
        self.assertTrue(lines and engaged == lines, lines)

    @classmethod
    def launch_all(cls):
        """Start prefill, decode, wait for health, and launch LB."""
        cls.start_prefill()
        cls.start_decode()
        cls.wait_server_ready(cls.prefill_url + "/health", process=cls.process_prefill)
        cls.wait_server_ready(cls.decode_url + "/health", process=cls.process_decode)
        cls.launch_lb()
        cls._fail_fast_stop = start_subprocess_fail_fast_watcher(
            [
                ("prefill", cls.process_prefill),
                ("decode", cls.process_decode),
                ("lb", cls.process_lb),
            ]
        )

    @classmethod
    def launch_lb(cls):
        cls.process_lb = popen_launch_sgl_router(
            cls.model,
            [cls.prefill_url, cls.decode_url],
            host=cls.base_host,
            port=cls.lb_port,
            request_timeout_secs=cls.lb_request_timeout_secs,
        )

    @classmethod
    def wait_server_ready(
        cls, url, timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH, process=None
    ):
        wait_for_http_ready(url=url, timeout=timeout, process=process)
        print(f"Server {url} is ready")

    @classmethod
    def tearDownClass(cls):
        # Stop the watcher BEFORE killing processes: kill_process_tree
        # below makes them exit with a negative signal rc, which would
        # otherwise trip the watcher and os._exit out of pytest mid-teardown.
        if cls._fail_fast_stop is not None:
            cls._fail_fast_stop.set()
        os.environ.pop("MC_TCP_ENABLE_CONNECTION_POOL")
        os.environ.pop("MC_MIN_RPC_PORT", None)
        os.environ.pop("MC_MAX_RPC_PORT", None)
        os.environ.pop("SGLANG_ENABLE_RANK_CONSENSUS_CHECKER")
        if getattr(cls, "_mc_gid_index_set", False):
            os.environ.pop("MC_GID_INDEX", None)
        if getattr(cls, "_ucx_net_devices_set", False):
            os.environ.pop("UCX_NET_DEVICES", None)
        # The LB holds no device state, and popen_with_error_check only stays
        # quiet for a SIGKILL rc, so hard-kill it rather than SIGTERM first.
        if cls.process_lb:
            try:
                kill_process_tree(cls.process_lb.pid, wait_timeout=60)
            except Exception as e:
                print(f"Error killing process {cls.process_lb.pid}: {e}")
        for process in [cls.process_decode, cls.process_prefill]:
            if process:
                try:
                    terminate_and_kill_process_tree(process, wait_timeout=60)
                except Exception as e:
                    print(f"Error killing process {process.pid}: {e}")

        if cls.capture_per_side_logs:
            for buf in (
                cls._prefill_stdout_buf,
                cls._prefill_stderr_buf,
                cls._decode_stdout_buf,
                cls._decode_stderr_buf,
            ):
                if buf is not None:
                    buf.close()
            cls._prefill_stdout_buf = None
            cls._prefill_stderr_buf = None
            cls._decode_stdout_buf = None
            cls._decode_stderr_buf = None

        # wait for 5 seconds
        time.sleep(5)


class HeterogeneousTPServerBase(PDDisaggregationServerBase):
    """Prefill and decode on disjoint four-GPU groups with different TP sizes."""

    model_path: ClassVar[str]
    staging_env: ClassVar[Optional[dict[str, str]]] = None
    decode_base_gpu_id = 4

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        envs.SGLANG_ENABLE_JIT_DEEPGEMM.set(False)
        cls.model = try_cached_model(cls.model_path)
        cls.start_prefill()
        cls.start_decode()
        cls.wait_server_ready(cls.prefill_url + "/health", process=cls.process_prefill)
        cls.wait_server_ready(cls.decode_url + "/health", process=cls.process_decode)
        cls.launch_lb()

    @classmethod
    def _launch_worker(cls, mode, url, tp_size, gpu_ids, extra_args):
        args = [
            "--trust-remote-code",
            "--disaggregation-mode",
            mode,
            "--disaggregation-bootstrap-port",
            cls.bootstrap_port,
            "--tp",
            str(tp_size),
            *extra_args,
            "--enable-metrics",
            "--enable-request-time-stats-logging",
        ]
        args += cls.transfer_backend + cls.rdma_devices_for(gpu_ids)
        kwargs = {}
        if cls.staging_env is not None:
            kwargs["env"] = {**os.environ, **cls.staging_env}
        return popen_launch_pd_server(
            cls.model,
            url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=args,
            **kwargs,
        )

    @classmethod
    def start_prefill(cls):
        cls.process_prefill = cls._launch_worker(
            "prefill",
            cls.prefill_url,
            cls.prefill_tp_size,
            range(cls.prefill_tp_size),
            cls.extra_prefill_args,
        )

    @classmethod
    def start_decode(cls):
        start = cls.decode_base_gpu_id
        cls.process_decode = cls._launch_worker(
            "decode",
            cls.decode_url,
            cls.decode_tp_size,
            range(start, start + cls.decode_tp_size),
            ["--base-gpu-id", str(start), *cls.extra_decode_args],
        )


def find_sgl_router_binary() -> str:
    name = envs.SGLANG_TEST_PD_ROUTER_BINARY.get()
    binary = shutil.which(name)
    if binary is None:
        raise FileNotFoundError(
            f"sgl-router binary {name!r} not found: build it with "
            "`cargo build --release --bin sgl-router` in sgl-router/, then put it "
            "on PATH or set SGLANG_TEST_PD_ROUTER_BINARY to its path."
        )
    return binary


def sgl_router_command(
    binary: str,
    model: str,
    worker_urls: list[str],
    *,
    host: str,
    port: str,
    request_timeout_secs: int,
    extra_args: list[str],
) -> list[str]:
    """Build the sgl-router command line for `worker_urls`.

    The router reads each worker's PD role and bootstrap port from its
    `/server_info`, so prefill and decode URLs go in one list.
    """
    return [
        binary,
        "--model-id",
        model,
        "--worker-urls",
        *worker_urls,
        "--host",
        host,
        "--port",
        str(port),
        # Workers tokenize and render chat themselves, so the router needs no
        # tokenizer for the model under test.
        "--no-tokenizer",
        "--request-timeout-secs",
        str(request_timeout_secs),
        # The stale-request reaper (600s by default) would cut a request the
        # request timeout still allows.
        "--stale-request-timeout-secs",
        str(request_timeout_secs),
        *extra_args,
    ]


def popen_launch_sgl_router(
    model: str,
    worker_urls: list[str],
    *,
    host: str,
    port: str,
    request_timeout_secs: int = SGL_ROUTER_REQUEST_TIMEOUT_SECS,
) -> subprocess.Popen:
    """Launch sgl-router in front of `worker_urls` and wait until it is ready."""
    command = sgl_router_command(
        find_sgl_router_binary(),
        model,
        worker_urls,
        host=host,
        port=port,
        request_timeout_secs=request_timeout_secs,
        # Tests inject transfer failures on purpose; with one worker per role an
        # open breaker would turn the requests after them into 503s.
        extra_args=["--disable-circuit-breaker"],
    )
    print("Starting sgl-router:", shlex.join(command))
    process = popen_with_error_check(command)
    # /health answers 200 as soon as the process listens; /readiness waits for
    # the prefill and decode workers to be registered.
    wait_for_http_ready(
        url=f"http://{host}:{port}/readiness",
        timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        process=process,
    )
    return process


def _get_available_ib_devices():
    """Auto-detect available high-speed RDMA devices from sysfs.

    Filters for devices that are:
    1. Not Ethernet NICs (excludes devices with 'eth' in the name like mlx5_eth0)
    2. Active (port state)
    3. High-speed (rate >= 100 Gbps to exclude regular Ethernet NICs)
    """
    ib_sysfs_path = "/sys/class/infiniband"
    if not os.path.isdir(ib_sysfs_path):
        logger.warning("IB sysfs path %s does not exist", ib_sysfs_path)
        return None

    all_devices = sorted(os.listdir(ib_sysfs_path))
    logger.warning("All IB devices in sysfs: %s", all_devices)

    devices = []
    for dev in all_devices:
        # Check port 1 state and rate (most devices have single port)
        port_path = os.path.join(ib_sysfs_path, dev, "ports", "1")
        if not os.path.isdir(port_path):
            logger.warning("Device %s: SKIPPED (no port 1)", dev)
            continue

        # Read state and rate for logging
        state = "unknown"
        rate = -1
        state_file = os.path.join(port_path, "state")
        rate_file = os.path.join(port_path, "rate")

        try:
            with open(state_file) as f:
                state = f.read().strip()
        except (OSError, IOError):
            pass

        try:
            with open(rate_file) as f:
                rate_str = f.read().strip()
                rate = int(rate_str.split()[0])
        except (OSError, IOError, ValueError, IndexError):
            pass

        # Log device properties for debugging
        logger.warning(
            "Device %s: state=%s, rate=%d Gbps, has_eth_in_name=%s",
            dev,
            state,
            rate,
            "eth" in dev.lower(),
        )

        # Skip devices with "eth" in the name - these are typically Ethernet NICs
        # that don't work properly with RDMA (e.g., mlx5_eth0)
        if "eth" in dev.lower():
            logger.warning("Device %s: SKIPPED (contains 'eth' in name)", dev)
            continue

        # Check if port is active
        # State format is like "4: ACTIVE" or just "ACTIVE"
        if "ACTIVE" not in state.upper():
            logger.warning("Device %s: SKIPPED (state=%s)", dev, state)
            continue

        # Check rate (filter out low-speed NICs like 10/25 Gbps Ethernet)
        if rate >= 0 and rate < 100:  # Skip devices slower than 100 Gbps
            logger.warning("Device %s: SKIPPED (rate=%d Gbps)", dev, rate)
            continue

        devices.append(dev)
        logger.warning("Device %s: INCLUDED", dev)

    logger.warning("Filtered IB devices: %s (count=%d)", devices, len(devices))
    return devices if devices else None


def get_rdma_devices_args(gpu_indices=None) -> str:
    """RDMA devices for a server pinned to `gpu_indices`, as absolute node ids.

    Ids relative to a group base would map a decode server pinned with
    `--base-gpu-id 4` onto the first NICs, across the socket boundary.
    """

    def _parse_list_env(var_name: str):
        val = os.getenv(var_name)
        items = [x.strip() for x in (val or "").split(",") if x.strip()]
        return items or None

    rdma_all_devices = (
        _parse_list_env("SGLANG_CI_RDMA_ALL_DEVICES")
        or _get_available_ib_devices()
        or [f"mlx5_roce{i}" for i in range(8)]
    )
    n_rdma = len(rdma_all_devices)

    if gpu_indices is None:
        gpu_indices = _parse_list_env("CUDA_VISIBLE_DEVICES") or []
    try:
        gpu_indices = sorted({int(g) for g in gpu_indices})
    except ValueError:
        warnings.warn(f"Invalid GPU indices: {gpu_indices}")
        gpu_indices = []
    if not gpu_indices:
        return ",".join([rdma_all_devices[0], rdma_all_devices[n_rdma // 2]])

    try:
        total_gpus = get_gpu_count()
    except Exception:
        total_gpus = 0
    total_gpus = total_gpus or max(8, gpu_indices[-1] + 1)

    gpus_per_rdma = max(1, total_gpus // n_rdma)
    devices = [
        rdma_all_devices[min(gpu // gpus_per_rdma, n_rdma - 1)] for gpu in gpu_indices
    ]
    resolved = ",".join(dict.fromkeys(devices))
    logger.warning(
        "RDMA for gpus=%s: total_gpus=%d n_rdma=%d -> %s",
        gpu_indices,
        total_gpus,
        n_rdma,
        resolved,
    )
    return resolved


_IB_SYSFS = "/sys/class/infiniband"


# None means libibverbs is not loadable, not that no device is openable.
def _ibverbs_device_names() -> Optional[set]:
    try:
        lib = ctypes.CDLL("libibverbs.so.1")
    except OSError:
        return None
    lib.ibv_get_device_list.restype = ctypes.POINTER(ctypes.c_void_p)
    lib.ibv_get_device_list.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.ibv_get_device_name.restype = ctypes.c_char_p
    lib.ibv_get_device_name.argtypes = [ctypes.c_void_p]
    lib.ibv_free_device_list.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    num = ctypes.c_int(0)
    devices = lib.ibv_get_device_list(ctypes.byref(num))
    if not devices:
        return set()
    try:
        return {lib.ibv_get_device_name(devices[i]).decode() for i in range(num.value)}
    finally:
        lib.ibv_free_device_list(devices)


# Without an openable device the PD transfer backend silently falls back to TCP,
# and transfers may then fail under load; warn so such failures are traceable.
def _warn_if_rdma_unopenable() -> None:
    if not _get_available_ib_devices():
        return
    if _ibverbs_device_names() == set():
        logger.warning(
            "Active RDMA devices are listed in %s but ibverbs can open none; "
            "the PD transfer backend will fall back to TCP. "
            "Check /dev/infiniband in the container.",
            _IB_SYSFS,
        )


def _roce_v2_gid_index(device: str):
    """Return a RoCEv2 GID index for a device, preferring a global (routable)
    GID over a link-local (fe80::) one, or None if the device has no RoCEv2 GID.
    """
    port = os.path.join(_IB_SYSFS, device, "ports", "1")
    types_dir = os.path.join(port, "gid_attrs", "types")
    try:
        indices = sorted(int(x) for x in os.listdir(types_dir) if x.isdigit())
    except OSError:
        return None
    fallback = None
    for i in indices:
        try:
            with open(os.path.join(types_dir, str(i))) as f:
                if f.read().strip() != "RoCE v2":
                    continue
        except OSError:
            continue
        if fallback is None:
            fallback = i
        try:
            with open(os.path.join(port, "gids", str(i))) as f:
                gid = f.read().strip()
        except OSError:
            gid = ""
        # Prefer a global GID; link-local (fe80::) entries don't route between
        # NICs on some fabrics.
        if gid and not gid.lower().startswith("fe80"):
            return i
    return fallback


def _detect_roce_gid_index(devices):
    """Return a single RoCEv2 GID index shared by all `devices`, or None.

    None when any device is InfiniBand (mooncake selects the GID automatically
    there), when a device has no RoCEv2 GID, or when devices disagree on the
    index — MC_GID_INDEX is a single global value, so a divergent set can't be
    satisfied and is left to mooncake's own selection.
    """
    picked = None
    for device in [d.strip() for d in devices if d.strip()]:
        try:
            with open(os.path.join(_IB_SYSFS, device, "ports", "1", "link_layer")) as f:
                if f.read().strip() != "Ethernet":
                    return None
        except OSError:
            return None
        idx = _roce_v2_gid_index(device)
        if idx is None:
            return None
        if picked is None:
            picked = idx
        elif picked != idx:
            return None
    return picked


def _maybe_set_roce_gid_index(ib_devices) -> bool:
    """Export MC_GID_INDEX for a RoCE fabric; return True if this call set it.

    On RoCE-only hosts mooncake's automatic GID selection can come up empty
    ("GID is NULL, please check your GID index by specifying MC_GID_INDEX"),
    leaving the KV-transfer RDMA endpoint with no GID so every prefill->decode
    transfer fails and PD accuracy collapses to 0. InfiniBand hosts don't need
    this (auto GID works), and a user-provided MC_GID_INDEX is left untouched.
    """
    if not ib_devices or os.environ.get("MC_GID_INDEX"):
        return False
    gid_index = _detect_roce_gid_index(ib_devices.split(","))
    if gid_index is None:
        return False
    os.environ["MC_GID_INDEX"] = str(gid_index)
    logger.warning("RoCE fabric detected; set MC_GID_INDEX=%d for mooncake", gid_index)
    return True


def _maybe_set_ucx_net_devices(ib_devices) -> bool:
    if not ib_devices or os.environ.get("UCX_NET_DEVICES"):
        return False
    if ib_devices.lstrip().startswith("{"):
        # Per-GPU JSON mapping; UCX_NET_DEVICES cannot express it.
        return False
    devices = [d.strip() for d in ib_devices.split(",") if d.strip()]
    if not devices:
        return False
    # UCX applies this list to every network device, not just the RDMA ones, so
    # an RDMA-only list also drops tcp. NIXL opens an endpoint to itself during
    # createBackend and tcp is the only transport left that can serve it, so
    # keep loopback here.
    net_devices = ",".join([*(f"{d}:1" for d in devices), "lo"])
    # Limit default UCX device discovery; opening every RDMA device on the host
    # can stall inside the driver.
    os.environ["UCX_NET_DEVICES"] = net_devices
    logger.warning("Set UCX_NET_DEVICES=%s for NIXL/UCX", net_devices)
    return True
