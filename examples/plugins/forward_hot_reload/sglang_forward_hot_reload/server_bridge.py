"""Local-only admin socket for the Python launch_server entry point."""

import asyncio
import errno
import fcntl
import inspect
import os
import socket
import stat
import struct
import sys
from contextlib import asynccontextmanager, closing, contextmanager, suppress
from pathlib import Path

import msgspec

from . import RPC_METHOD_TO_HANDLER, SOCKET_ENV, logger


class _Request(msgspec.Struct):
    method: str
    parameters: dict[str, bool | int | float | str | None]


class _Clients:
    def __init__(self, manager):
        self._manager = manager
        self._closing = False
        # A writer marks an idle connection. Once dispatched, drain the RPC
        # even if the peer has gone away or the listener shuts down.
        self._tasks: dict[asyncio.Task, asyncio.StreamWriter | None] = {}

    def accept(self, reader, writer):
        if self._closing:
            writer.close()
            return
        task = asyncio.create_task(self._handle(reader, writer))
        self._tasks[task] = writer
        task.add_done_callback(self._tasks.pop)

    async def _handle(self, reader, writer):
        from sglang.srt.managers.io_struct import RpcReqInput

        with closing(writer):
            try:
                if sys.platform == "linux":
                    sock = writer.get_extra_info("socket")
                    creds = struct.Struct("iII")
                    peer = sock.getsockopt(
                        socket.SOL_SOCKET, socket.SO_PEERCRED, creds.size
                    )
                    if creds.unpack(peer)[1] != os.geteuid():
                        raise PermissionError("UID mismatch")
                line = await asyncio.wait_for(reader.readuntil(), timeout=10)
                request = msgspec.json.decode(line, type=_Request)
                if request.method not in RPC_METHOD_TO_HANDLER:
                    raise ValueError("Not a forward hot reload method")
                if self._closing:
                    return
                self._tasks[asyncio.current_task()] = None
                out = await self._manager.collective_rpc(
                    RpcReqInput(method=request.method, parameters=request.parameters)
                )
                response = {"success": out.success, "message": out.message}
            except asyncio.IncompleteReadError:
                return
            except Exception as exc:
                response = {"success": False, "message": f"{type(exc).__name__}: {exc}"}
            with suppress(ConnectionError):
                if not writer.is_closing():
                    writer.write(msgspec.json.encode(response) + b"\n")
                    await writer.drain()

    async def shutdown(self, server):
        self._closing = True
        server.close()
        for task, writer in self._tasks.items():
            if writer is not None:
                writer.close()
                task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await server.wait_closed()


@contextmanager
def _locked_directory(path):
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        info = os.fstat(directory)
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise PermissionError("Use a private socket directory (mode 0700)")
        yield
    finally:
        os.close(directory)


def _bind(sock, path):
    # Serialize stale-socket recovery through listen() across server launches.
    with _locked_directory(path):
        with suppress(FileNotFoundError):
            existing = path.lstat()
            if not stat.S_ISSOCK(existing.st_mode) or existing.st_uid != os.geteuid():
                raise FileExistsError(path)
            with socket.socket(socket.AF_UNIX) as probe:
                probe.setblocking(False)
                if probe.connect_ex(str(path)) == errno.ECONNREFUSED:
                    path.unlink()
        sock.bind(str(path))
        os.chmod(path, 0o600)
        sock.listen()
        return path.lstat()


@asynccontextmanager
async def _bridge(manager, path):
    # asyncio's path= form can unlink another server's socket before binding.
    with socket.socket(socket.AF_UNIX) as sock:
        bound = _bind(sock, path)
        clients = _Clients(manager)
        try:
            # Python 3.13+ otherwise unlinks on close outside our directory lock.
            create = asyncio.get_running_loop().create_unix_server
            options = {}
            if "cleanup_socket" in inspect.signature(create).parameters:
                options["cleanup_socket"] = False
            server = await asyncio.start_unix_server(
                clients.accept, sock=sock, **options
            )
            try:
                yield
            finally:
                await clients.shutdown(server)
        finally:
            with suppress(FileNotFoundError), _locked_directory(path):
                if os.path.samestat(bound, path.lstat()):
                    path.unlink()


def _on_global_state(result, global_state):
    from sglang.srt.entrypoints.http_server import app
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    manager = global_state.tokenizer_manager
    if not isinstance(manager, TokenizerManager):
        return
    if manager.tokenizer_ipc_name is not None:
        # init_multi_tokenizer loads plugins inside the already entered lifespan,
        # too late to wrap its shutdown and drain outstanding RPCs.
        logger.warning(
            "Forward hot reload socket disabled: use --tokenizer-worker-num 1"
        )
        return

    path = Path(os.environ[SOCKET_ENV])
    original = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(app):
        async with original(app) as state, _bridge(manager, path):
            yield state

    app.router.lifespan_context = lifespan
