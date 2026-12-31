"""The node's short name (``host_name``), its identities (``host_addrs``: the names and interface addresses by which
another process may address it, and ``host_key`` / ``host_index``, how an address is matched against them) and NIC
rails: which RDMA device (and port) each GPU's transfers use, the second rail a GPU stripes large reads over, and the
rails next to a NUMA node (a host daemon's). Read from the node (sysfs), or from a system profile where the node cannot
say it (a site's device naming), or from the operator's template first. The movers ask this module; they never compute
a rail from a GPU index themselves.

Resolution (``rails``), the first that applies:
1. **override**: ``TRTLLM_ATRIUM_NIC_DEVICES``, a template where ``{gpu}`` / ``{gpu1}`` is replaced by the rail / the
   rail + 1, or a list ``a:1|b:1|...`` (rail r: item r modulo its length) (UCX device names; a rail may name its plane
   ports, ``a:1,b:1``); GPU g uses rail g modulo the node's GPUs (sysfs; four when sysfs shows none);
2. **rail-named** (a system profile): the node's RDMA devices are named by rail, ``rdma_vf_rail<r>`` (RoCE virtual
   functions named by the site, as on the GB300 NVL72 trays atrium was built on): rail r is ``rdma_vf_rail<r>:1``, GPU
   g uses rail g modulo the rail count, the second rail of r is r xor 1;
3. **probe**: on a node whose sysfs shows NVIDIA GPUs and RDMA devices. The rails come from one NIC family (vendor,
   device id, physical or virtual function): the family that is local to the most GPUs, then the fastest port, then
   physical functions before virtual ones. A front-end or storage NIC serves only part of the GPUs, so it loses to the
   rail family even when its port is as fast. Each GPU uses the family's member nearest to it, on its first active port:
   - under the GPU's own PCI root complex, fewest bridges first;
   - else on the GPU's NUMA node. This is how a Grace node attaches GPUs and NICs: each sits under a root complex of
     its own, so a bridge count says nothing there;
   - else any member.
   Equally near members are shared out in turn. The rails are the members some GPU uses, in PCI order. A rail's second
   rail is the nearest other rail on its NUMA node, if any;
4. **default**: nothing readable: rule 2's names with four rails, what atrium always assumed.

A NUMA node's rails are those whose device sysfs places on it; without that information the GB300 tray's layout
(NUMA node n: rails 2n and 2n + 1), or every rail under the probe. Imports nothing from atrium or an engine.
"""

import collections
import ctypes
import ipaddress
import os
import re
import socket
from dataclasses import dataclass
from typing import List, Optional, Tuple

#: the operator's UCX device template ({gpu}: the rail, {gpu1}: the rail + 1) or per-rail list (a|b|...)
NIC_DEVICES_ENV = "TRTLLM_ATRIUM_NIC_DEVICES"
#: the operator's UCX_IB_GID_INDEX for the shared movers ("" leaves it to UCX); unset: read from the port (gid_index)
NIC_GID_INDEX_ENV = "TRTLLM_ATRIUM_NIC_GID_INDEX"
#: the RDMA devices' sysfs class directory
IB_ROOT = "/sys/class/infiniband"
#: the GID index used when the port cannot be read: the RoCE v2 global GID's on the trays atrium was built on
DEFAULT_GID_INDEX = "3"
#: the rail-named system profile: its device names and its UCX template
RAIL_NAME = re.compile(r"rdma_vf_rail(\d+)")
RAIL_TEMPLATE = "rdma_vf_rail{gpu}:1"
DEFAULT_RAILS = 4


def short_host(name: str) -> str:
    """A node name without its DNS suffix; IP literals keep their complete address."""
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return name.split(".")[0]
    return name


def host_name() -> str:
    """The node identity every participant reports: a short DNS name or an IP literal."""
    return short_host(socket.gethostname())


def host_key(addr) -> Optional[str]:
    """How a host an address names is compared: an IP literal (an IPv6 one with or without its brackets, its zone
    dropped) in its canonical text, an IPv4-mapped IPv6 address as its IPv4 address; a name in lower case without its
    DNS suffix (a trailing dot dropped), so a node's short and fully qualified names compare equal. None for nothing."""
    s = str(addr or "").strip()
    if s.startswith("[") and "]" in s:
        s = s[1:s.index("]")]
    s = s.split("%", 1)[0]
    if not s:
        return None
    try:
        ip = ipaddress.ip_address(s)
    except ValueError:
        return s.rstrip(".").lower().split(".")[0] or None
    mapped = getattr(ip, "ipv4_mapped", None)
    return str(mapped if mapped is not None else ip)


def _names_none(key: str) -> bool:
    """An address no other node reaches this one by: loopback, link-local, unspecified, multicast."""
    try:
        ip = ipaddress.ip_address(key)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_multicast


def _ipv4_local(proc_root: str) -> set:
    """The kernel's local IPv4 addresses: the /32 host LOCAL entries of /proc/net/fib_trie."""
    out, prev = set(), None
    try:
        with open(os.path.join(proc_root, "net", "fib_trie")) as f:
            for line in f:
                t = line.strip()
                if t.startswith("|--"):
                    prev = t.split()[1]
                elif t.startswith("/32 host LOCAL") and prev:
                    out.add(prev)
    except OSError:
        pass
    return out


def _ipv6_local(proc_root: str) -> set:
    """The interfaces' IPv6 addresses: /proc/net/if_inet6 (32 hex digits first on each line)."""
    out = set()
    try:
        with open(os.path.join(proc_root, "net", "if_inet6")) as f:
            for line in f:
                h = (line.split() or [""])[0]
                if len(h) == 32:
                    out.add(":".join(h[i:i + 4] for i in range(0, 32, 4)))
    except OSError:
        pass
    return out


def host_addrs(proc_root: str = "/proc", hosts_file: str = "/etc/hosts", hostname: Optional[str] = None) -> List[str]:
    """The node's identities a hello declares (its platform's ``host_addrs``), as ``host_key`` gives them, sorted: its
    host name (the kernel's, ``hostname`` in a test), every IPv4 and IPv6 address of its interfaces (the kernel's local
    routes, /proc/net/fib_trie; /proc/net/if_inet6) and the names ``hosts_file`` gives those addresses. Read without
    root and with no DNS lookup (a resolver may block). Loopback, link-local, unspecified and multicast addresses are
    left out: no other node reaches this one by them."""
    ips = {k for k in map(host_key, _ipv4_local(proc_root) | _ipv6_local(proc_root)) if k and not _names_none(k)}
    names = {host_key(socket.gethostname() if hostname is None else hostname)}
    try:
        with open(hosts_file) as f:
            for line in f:
                fields = line.split("#", 1)[0].split()
                if len(fields) > 1 and host_key(fields[0]) in ips:
                    names.update(host_key(x) for x in fields[1:])
    except OSError:
        pass
    return sorted(x for x in names | ips if x)


def host_index(hosts) -> dict:
    """{identity: host} of ``hosts`` ({host: its declared identities, a hello's ``host_addrs``}), each host also known
    by its own name, every identity as ``host_key`` gives it; None for an identity two hosts share: an address that
    names two nodes names neither. An address's host is ``index.get(host_key(address))``."""
    out = {}
    for host, ids in hosts.items():
        for k in {host_key(host), *map(host_key, ids or ())}:
            if k is not None:
                out[k] = host if out.get(k, host) == host else None
    return out


@dataclass(frozen=True)
class Rdma:
    """An RDMA device of the node: its name, its PCI function's sysfs path ("" unknown), NUMA node (-1 unknown), the
    port to use, whether it is an SR-IOV virtual function, whether a port is up (False: all its ports are known and
    none is active), the port's rate in Gb/s (0 unknown) and its PCI "vendor:device" ("" unknown)."""
    name: str
    path: str = ""
    numa: int = -1
    port: int = 1
    virtual: bool = False
    up: bool = True
    gbps: float = 0.0
    pci_id: str = ""

    @property
    def family(self) -> Tuple[str, bool]:
        """Devices of one family are the same NIC model in the same role (physical or virtual function)."""
        return self.pci_id, self.virtual


@dataclass(frozen=True)
class Rails:
    """A node's NIC rails. ``devices[r]``: rail r's UCX device (``name:port``); ``gpu_rail[g % len]``: GPU g's rail;
    ``second[r]``: the other rail r stripes over (None: none); ``numa[r]``: its NUMA node (-1 unknown); ``source``:
    which rule of the resolution gave them."""
    devices: Tuple[str, ...]
    gpu_rail: Tuple[int, ...]
    second: Tuple[Optional[int], ...]
    numa: Tuple[int, ...]
    source: str

    def of_gpu(self, gpu: int) -> int:
        return self.gpu_rail[int(gpu) % len(self.gpu_rail)]

    def device(self, rail: int) -> str:
        return self.devices[int(rail) % len(self.devices)]

    def second_of_gpu(self, gpu: int) -> Optional[int]:
        return self.second[self.of_gpu(gpu)]

    def on_numa(self, numa: int) -> List[int]:
        out = [r for r, n in enumerate(self.numa) if n == int(numa)]
        if out:
            return out
        return list(range(len(self.devices))) if self.source == "probe" else [2 * int(numa), 2 * int(numa) + 1]


def _read(path: str) -> Optional[str]:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _int(text: Optional[str], default: int = -1) -> int:
    try:
        return int(text) if text is not None else default
    except ValueError:
        return default


def rdma_devices(sys_root: str = "/sys") -> List[Rdma]:
    """The node's RDMA devices by sysfs (``class/infiniband``), by name."""
    base = os.path.join(sys_root, "class", "infiniband")
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return []
    out = []
    for name in names:
        dev = os.path.join(base, name, "device")
        try:
            ports = sorted(int(p) for p in os.listdir(os.path.join(base, name, "ports")) if p.isdigit())
        except OSError:
            ports = []
        states = {p: _read(os.path.join(base, name, "ports", str(p), "state")) for p in ports}
        active = [p for p, s in states.items() if s is not None and "ACTIVE" in s]
        up = bool(active) or not ports or any(s is None for s in states.values())
        port = active[0] if active else (ports[0] if ports else 1)
        pci_id = ":".join(x for x in (_read(os.path.join(dev, "vendor")), _read(os.path.join(dev, "device"))) if x)
        out.append(Rdma(name, os.path.realpath(dev) if os.path.exists(dev) else "",
                        _int(_read(os.path.join(dev, "numa_node"))), port, os.path.exists(os.path.join(dev, "physfn")),
                        up, _gbps(_read(os.path.join(base, name, "ports", str(port), "rate"))), pci_id))
    return out


def _gbps(text: Optional[str]) -> float:
    """A port's rate from sysfs ("800 Gb/sec (4X XDR)"), in Gb/s; 0 when unreadable."""
    m = re.match(r"\s*([0-9.]+)\s*Gb", text or "")
    return float(m.group(1)) if m else 0.0


def gpu_paths(sys_root: str = "/sys") -> List[str]:
    """The sysfs paths of the node's NVIDIA GPUs (PCI display and 3D controllers), in PCI bus order: the node's GPU
    index order."""
    base = os.path.join(sys_root, "bus", "pci", "devices")
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return []
    out = []
    for bdf in names:
        d = os.path.join(base, bdf)
        if ((_read(os.path.join(d, "vendor")) or "").lower() == "0x10de"
                and (_read(os.path.join(d, "class")) or "").lower()[:6] in ("0x0300", "0x0302")):
            out.append(os.path.realpath(d))
    return out


def _distance(a: str, b: str) -> int:
    """Bridges between two PCI functions: path components after their common prefix, on both sides."""
    pa, pb = a.split(os.sep), b.split(os.sep)
    c = 0
    while c < min(len(pa), len(pb)) and pa[c] == pb[c]:
        c += 1
    return (len(pa) - c) + (len(pb) - c)


def _root(path: str) -> str:
    """A PCI function's root complex: the ``pci<domain>:<bus>`` component of its sysfs path ("" unknown)."""
    return next((p for p in path.split(os.sep) if p.startswith("pci")), "")


def _numa_of_path(path: str) -> int:
    return _int(_read(os.path.join(path, "numa_node")))


def _nearness(gpu: str, gpu_numa: int, d: Rdma) -> Tuple[int, int]:
    """How near RDMA device ``d`` is to the GPU at ``gpu`` (smaller is nearer): (0, bridges) under the same root
    complex; (1, 0) on the same NUMA node; (2, 0) otherwise."""
    if _root(gpu) and _root(gpu) == _root(d.path):
        return 0, _distance(gpu, d.path)
    return (1, 0) if gpu_numa >= 0 and gpu_numa == d.numa else (2, 0)


def _named(nics: List[Rdma]) -> Optional[Rails]:
    idx = {}
    for d in nics:
        m = RAIL_NAME.fullmatch(d.name)
        if m:
            idx[int(m.group(1))] = d
    n = 0
    while n in idx:
        n += 1
    if n == 0:
        return None
    return Rails(tuple(RAIL_TEMPLATE.replace("{gpu}", str(r)) for r in range(n)), tuple(range(n)),
                 tuple((r ^ 1) if (r ^ 1) < n else None for r in range(n)), tuple(idx[r].numa for r in range(n)),
                 "rail-named")


def _probe(gpus: List[str], nics: List[Rdma]) -> Optional[Rails]:
    usable = [d for d in nics if d.path and d.up]
    if not gpus or not usable:
        return None
    numa = [_numa_of_path(g) for g in gpus]
    near = {(g, d.name): _nearness(g, n, d) for g, n in zip(gpus, numa) for d in usable}
    families = collections.defaultdict(list)
    for d in usable:
        families[d.family].append(d)

    def score(members):  # (GPUs local to a member, the fastest port, physical first): larger is better
        local = sum(1 for g in gpus if min(near[g, d.name][0] for d in members) < 2)
        return local, max(d.gbps for d in members), not members[0].virtual

    cands = max(families.values(), key=score)
    load = collections.Counter()
    chosen = []
    for g in gpus:
        d = min(cands, key=lambda x: (near[g, x.name], load[x.name], x.path))
        load[d.name] += 1
        chosen.append(d)
    rails = sorted({d.name: d for d in chosen}.values(), key=lambda d: d.path)
    idx = {d.name: r for r, d in enumerate(rails)}
    second = []
    for d in rails:
        near = [x for x in rails if x is not d and d.numa >= 0 and x.numa == d.numa]
        second.append(idx[min(near, key=lambda x: (_distance(d.path, x.path), x.path)).name] if near else None)
    return Rails(tuple(f"{d.name}:{d.port}" for d in rails), tuple(idx[d.name] for d in chosen), tuple(second),
                 tuple(d.numa for d in rails), "probe")


def port_facts(dev: str, ib_root: str = IB_ROOT) -> dict:
    """A device ``name:port`` as sysfs shows it: present, state, link layer, NUMA node, GIDs {index: (gid, type)}."""
    name, _, port = dev.partition(":")
    d = os.path.join(ib_root, name)
    p = os.path.join(d, "ports", port or "1")
    gids = {}
    for i in range(16):
        g = _read(os.path.join(p, "gids", str(i))) or ""
        if g.strip("0:"):
            gids[i] = (g, _read(os.path.join(p, "gid_attrs", "types", str(i))) or "")
    return {"dev": dev, "present": os.path.isdir(p), "state": _read(os.path.join(p, "state")) or "",
            "link": _read(os.path.join(p, "link_layer")) or "", "numa": _int(_read(os.path.join(d, "device", "numa_node"))),
            "gids": gids}


def _gid_scope(gid: str) -> int:
    """0: an IPv4 address (IPv4-mapped); 1: a global IPv6 address; 2: link-local."""
    g = gid.lower()
    return 0 if g.startswith("0000:0000:0000:0000:0000:ffff:") else 2 if g.startswith("fe80:") else 1


def gid_index(dev: str, ib_root: str = IB_ROOT) -> str:
    """UCX_IB_GID_INDEX for a device ``name:port``, read from its port.
    - InfiniBand: "", which leaves the choice to UCX.
    - RoCE: the RoCE v2 GID with the most routable address. An IPv4 one comes first, then a global IPv6 one, then a
      link-local one; a link-local GID does not route beyond its subnet.
    - ``DEFAULT_GID_INDEX`` when sysfs does not say."""
    port = port_facts(dev, ib_root)
    if port["link"] == "InfiniBand":
        return ""
    v2 = [(_gid_scope(g), i) for i, (g, t) in port["gids"].items() if "v2" in t]
    return str(min(v2)[1]) if v2 else DEFAULT_GID_INDEX


def ucx_gid_index(net_devices: str, environ=None, ib_root: str = IB_ROOT) -> str:
    """The shared movers' UCX_IB_GID_INDEX for an agent on ``net_devices``: ``NIC_GID_INDEX_ENV`` when set, else
    ``gid_index`` of the agent's first device."""
    environ = os.environ if environ is None else environ
    v = environ.get(NIC_GID_INDEX_ENV)
    return v if v is not None else gid_index(net_devices.split(",")[0].strip(), ib_root)


class _FabricInfo(ctypes.Structure):
    """NVML's ``nvmlGpuFabricInfo_t`` (nvml.h): the GPU's fabric registration, as the driver lays it out. Read
    through NVML's C entry points, not a Python binding: bindings differ in their call (one argument, or an output
    struct of their own) and one binding's struct does not match the driver's layout."""
    _fields_ = [("clusterUuid", ctypes.c_ubyte * 16), ("status", ctypes.c_uint), ("cliqueId", ctypes.c_uint),
                ("state", ctypes.c_ubyte)]


#: NVML return codes the probe tells apart (nvml.h)
NVML_SUCCESS, NVML_ERROR_NOT_SUPPORTED = 0, 3
#: NVML_GPU_FABRIC_STATE_NOT_SUPPORTED, _COMPLETED
FABRIC_NOT_SUPPORTED, FABRIC_COMPLETED = 0, 3


def _nvml_fabric(gpu: int, lib) -> Tuple[int, Optional[_FabricInfo]]:
    """(NVML's return code, the fabric information when it succeeded) of the GPU of NVML index ``gpu``."""
    if lib.nvmlInit_v2() != NVML_SUCCESS:
        return -1, None
    try:
        handle = ctypes.c_void_p()
        rc = lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(int(gpu)), ctypes.byref(handle))
        if rc != NVML_SUCCESS:
            return rc, None
        info = _FabricInfo()
        rc = lib.nvmlDeviceGetGpuFabricInfo(handle, ctypes.byref(info))
        return rc, (info if rc == NVML_SUCCESS else None)
    finally:
        lib.nvmlShutdown()


def fabric_domain(gpu: int, host: str, nvml=None) -> Optional[str]:
    """The NVLink fabric domain of the node of GPU ``gpu`` (its NVML index), by NVML's GPU fabric information:
    "<cluster uuid>:<clique id>" once the GPU's fabric registration completed (the GPUs of one NVLink domain, e.g. an
    NVL72 rack, share it); "node:<host>" where NVML says the GPU has no multi-node fabric (its NVLink ends at its
    node); None when NVML cannot tell (no NVML library, a driver without the call, a registration not complete).
    ``nvml``: the NVML library (``libnvidia-ml.so.1`` through ctypes; a fake in tests)."""
    try:
        lib = ctypes.CDLL("libnvidia-ml.so.1") if nvml is None else nvml
        rc, info = _nvml_fabric(gpu, lib)
    except Exception:  # noqa: BLE001 - no NVML library, no such entry point or GPU: unknown
        return None
    if rc == NVML_ERROR_NOT_SUPPORTED:
        return f"node:{host}"
    if info is None:
        return None
    if int(info.state) == FABRIC_NOT_SUPPORTED:
        return f"node:{host}"
    if int(info.state) != FABRIC_COMPLETED or int(info.status) != NVML_SUCCESS:
        return None
    return f"{bytes(info.clusterUuid).hex()}:{int(info.cliqueId)}"


def host_fabric(device: int, cu=None) -> Optional[bool]:
    """Whether GPUs of other nodes can map this node's host memory over the NVLink fabric. The answer is CUDA's
    HOST_NUMA_MULTINODE_IPC_SUPPORTED for CUDA device ``device``.
    - False on a node whose extended GPU memory (EGM) is off: another node's import of its host memory fails
      (CUDA_ERROR_INVALID_HANDLE). Its own GPUs still map it, and it still maps other nodes' host memory.
    - None when CUDA cannot tell (no cuda-python, a driver without the attribute).
    ``cu``: the driver module (tests)."""
    try:
        if cu is None:
            from cuda.bindings import driver as cu
        attr = cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HOST_NUMA_MULTINODE_IPC_SUPPORTED
        ok = cu.CUresult.CUDA_SUCCESS
        if cu.cuInit(0)[0] != ok:
            return None
        err, dev = cu.cuDeviceGet(int(device))
        if err != ok:
            return None
        err, value = cu.cuDeviceGetAttribute(attr, dev)
    except Exception:  # noqa: BLE001 - no cuda-python, or no such attribute: unknown
        return None
    return bool(value) if err == ok else None


def hello_facts_line(msg: dict) -> str:
    """What a hello says of its node, as one log line (a rank and a host daemon log it once at start-up, from the hello
    as sent): its NVLink fabric domain (the platform's "fabric": "<cluster uuid>:<clique id>" or "node:<host>";
    unknown without one), "host_fabric" when present, its NUMA node (a host daemon's "numa", a rank's arena's), its NIC
    rails (a rank's "nic": the device of its GPU's rail, the second rail's, the GID index; a host daemon's arena "nic":
    each rail's device and GID index) and "host_addrs" when present."""
    plat, arena = msg.get("platform") or {}, msg.get("arena") or {}
    out = [f"fabric {plat.get('fabric', 'unknown (no domain declared)')}"]
    if "host_fabric" in plat:
        out.append(f"host_fabric {plat['host_fabric']}")
    numa = msg.get("numa", arena.get("numa"))
    out.append(f"numa {'-' if numa is None else numa}")

    def gid(d):
        return f" (gid {d['gid'] or 'UCX'})" if "gid" in d else ""

    nic = msg.get("nic")
    if isinstance(nic, dict):
        second = f", second rail {nic['devices2']}" if nic.get("devices2") else ""
        out.append(f"nic {nic.get('devices')}{gid(nic)}{second}")
    elif isinstance(arena.get("nic"), list) and arena["nic"]:
        out.append("nic " + ", ".join(f"rail {r.get('rail')} {r.get('devices')}{gid(r)}" for r in arena["nic"]))
    else:
        out.append("nic none")
    if plat.get("host_addrs"):
        out.append(f"host_addrs {','.join(str(a) for a in plat['host_addrs'])}")
    return ", ".join(out)


def hello_facts(gpu: int, host: str, nvml=None, device: Optional[int] = None, cu=None) -> Optional[dict]:
    """What a participant's hello says of its node (its "platform").
    - "fabric": ``fabric_domain``, where NVML tells it; without it the directory keeps one fabric domain for every
      location (service/domains.py).
    - With a CUDA ``device`` (a GPU rank's), "host_fabric": False where ``host_fabric`` says other nodes cannot map the
      node's host memory, whether or not the domain is known. The key is absent where they can, or where CUDA cannot
      tell.
    None when it knows neither."""
    f = fabric_domain(gpu, host, nvml)
    out = {} if f is None else {"fabric": f}
    if device is not None and host_fabric(device, cu) is False:
        out["host_fabric"] = False  # (said whether or not the domain is known: the safe default needs it)
    return out or None


def _numa_of(sys_root: str, device: str) -> int:
    return _int(_read(os.path.join(sys_root, "class", "infiniband", device.split(":")[0], "device", "numa_node")))


def rails(environ=None, sys_root: str = "/sys") -> Rails:
    """The node's NIC rails, by the resolution in the module's docstring."""
    environ = os.environ if environ is None else environ
    tmpl = environ.get(NIC_DEVICES_ENV, "")
    if tmpl:
        n = len(gpu_paths(sys_root)) or DEFAULT_RAILS
        items = [x for x in tmpl.split("|") if x]
        devs = tuple(items[r % len(items)] if "|" in tmpl else
                     tmpl.replace("{gpu1}", str(r + 1)).replace("{gpu}", str(r)) for r in range(n))
        return Rails(devs, tuple(range(n)), tuple((r ^ 1) if (r ^ 1) < n else None for r in range(n)),
                     tuple(_numa_of(sys_root, d) for d in devs), "override")
    nics = rdma_devices(sys_root)
    got = _named(nics) or _probe(gpu_paths(sys_root), nics)
    if got is not None:
        return got
    devs = tuple(RAIL_TEMPLATE.replace("{gpu}", str(r)) for r in range(DEFAULT_RAILS))
    return Rails(devs, tuple(range(DEFAULT_RAILS)), tuple(r ^ 1 for r in range(DEFAULT_RAILS)),
                 (-1,) * DEFAULT_RAILS, "default")
