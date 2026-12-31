"""Verify the binding layout in a fresh interpreter, using only its own agent and transfer."""
import contextlib
import ctypes
import hashlib
import importlib
import json
import logging
import os
import platform
import socket
import subprocess
import sys
import time


PREFIX = 'atrium-notify-abi '
log = logging.getLogger(__name__)
#: the probe's check of the native poster (ATRIUM_SGL_P_NATIVE_POST): '' passed, else why not
POST_WHY = 'the startup probe did not check the native poster'
#: the last receipt ``validate`` accepted ("post": a prepared post-read check completed correctly)
RECEIPT = {}


def binding_key(agent):
    binding_type = type(agent.agent)
    module = importlib.import_module(binding_type.__module__)
    with open(module.__file__, 'rb') as source:
        digest = hashlib.sha256(source.read()).hexdigest()
    return dict(binding=binding_type.__module__ + '.' + binding_type.__qualname__,
                size=binding_type.__basicsize__, binary=digest, python=platform.python_version(),
                pointer_bytes=ctypes.sizeof(ctypes.c_void_p))


def stop_reason(pid, directory='/tmp'):
    """The reason a stopped probe (``fatal_exit``, exit 70) left in its private file, read once and removed."""
    path = os.path.join(directory, f'exit70-{socket.gethostname()}-{pid}.txt')
    try:
        with open(path, encoding='utf-8', errors='replace') as reason:
            text = reason.read(4096).strip()
        os.unlink(path)
        return text or 'no reason written'
    except OSError as error:
        return f'no reason file ({error.strerror})'


def validate(agent, timeout_s):
    global POST_WHY
    try:
        expected = binding_key(agent)
        environment = os.environ.copy()
        package_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        environment['PYTHONPATH'] = os.pathsep.join(filter(None, [package_root, environment.get('PYTHONPATH', '')]))
        process = subprocess.Popen([sys.executable, '-m', __name__], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, env=environment)
        try:
            stdout, stderr = process.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            raise
        if process.returncode == 70:  # (a stop: its reason is in its private file, not on stderr)
            why = f'ABI probe exit 70: {stop_reason(process.pid)} {stderr[-400:]}'.strip()
            log.error('ATRIUM_SGL native notify startup probe stopped: %s', why)
            return why
        if process.returncode:
            return f'ABI probe exit {process.returncode}: {stderr[-400:]}'
        lines = [line[len(PREFIX):] for line in stdout.splitlines() if line.startswith(PREFIX)]
        if len(lines) != 1:
            return 'ABI probe did not validate this binding layout'
        receipt = json.loads(lines[0])
        if receipt['binding'] != expected:
            return 'ABI probe did not validate this binding layout'
        POST_WHY = receipt.get('native_post', POST_WHY)
        RECEIPT.clear()
        RECEIPT.update(receipt)
        log.info('ATRIUM_SGL native notify ABI probe lock_wait_s=%.6f probe_s=%.6f wall_s=%.6f tries=%d',
                 receipt['lock_wait_s'], receipt['probe_s'], receipt['wall_s'], receipt['tries'])
        return ''
    except Exception as error:
        return f'ABI probe unavailable: {error!r}'


def main():
    os.environ['UCX_TLS'] = 'tcp,self,cuda_copy'
    # same-process loopback read: where RoCE netdevs each sit in their own VRF, tcp cannot bind them, and with every
    # netdev in use the UCX worker is not made
    os.environ['UCX_NET_DEVICES'] = 'lo'
    from .nicagent import NixlAgent
    from .notify import agent_ptr, handle_ptr, libnixl_path, native_lib
    from .settings import ConnectorSettings, PrefillSettings

    name = f'atrium-notify-abi-{os.getpid()}'
    begin = time.monotonic()
    factory = NixlAgent(name, '', tls='tcp,self,cuda_copy')
    agent = factory.agent
    source = ctypes.create_string_buffer(b'ABIcheck', 8)
    target, posted = ctypes.create_string_buffer(8), ctypes.create_string_buffer(8)
    registration = agent.register_memory([(ctypes.addressof(source), 8, 0, ''),
                                          (ctypes.addressof(target), 8, 0, ''),
                                          (ctypes.addressof(posted), 8, 0, '')], 'DRAM')
    origin = agent.get_xfer_descs([(ctypes.addressof(source), 8, 0)], 'DRAM')
    destination = agent.get_xfer_descs([(ctypes.addressof(target), 8, 0)], 'DRAM')
    handle = agent.initialize_xfer('READ', destination, origin, name)
    agent.transfer(handle)
    deadline = time.monotonic() + 5.0
    while agent.check_xfer_state(handle) == 'PROC' and time.monotonic() < deadline:
        time.sleep(.001)
    library = native_lib()
    if library is None or library.an_start(libnixl_path().encode()) != 0:
        raise RuntimeError('native status entry unavailable')
    if agent.check_xfer_state(handle) != 'DONE' or target.raw != source.raw:
        raise RuntimeError('isolated binding READ did not complete correctly')
    if library.an_status_of(agent_ptr(agent), handle_ptr(handle)) != 0:
        raise RuntimeError('native status disagrees with the isolated binding')
    post = pending = False
    # (the post entry of post-read checks, a prepared READ posted natively: probed only under export epochs, and its
    # failure only says so, the rest of the probe stands; a READ still in flight keeps its memory until the exit)
    if ConnectorSettings.read('export_epoch') and library.an_can_post():
        second = None
        try:
            second = agent.initialize_xfer('READ', agent.get_xfer_descs([(ctypes.addressof(posted), 8, 0)], 'DRAM'),
                                           origin, name)
            if library.an_post_of(agent_ptr(agent), handle_ptr(second)) >= 0:
                deadline = time.monotonic() + 5.0
                while library.an_status_of(agent_ptr(agent), handle_ptr(second)) == 1 and time.monotonic() < deadline:
                    time.sleep(.001)
                status = library.an_status_of(agent_ptr(agent), handle_ptr(second))
                pending, post = status == 1, status == 0 and posted.raw == source.raw
        except Exception as error:
            log.warning('ATRIUM_SGL native notify post probe failed: %r', error)
        if second is not None and not pending:
            with contextlib.suppress(Exception):
                agent.release_xfer_handle(second)
    native = {}
    if PrefillSettings.read('native_post'):
        from .nativepost import probe

        ctypes.memset(target, 0, 8)
        why = probe(agent, name, ctypes.addressof(source), ctypes.addressof(target), 8)
        native = dict(native_post=why or ('' if target.raw == source.raw else 'its bytes differ'))
    wall_s = time.monotonic() - begin
    wait_s = factory.init['lock_wait_total_s']
    receipt = dict(binding=binding_key(agent), lock_wait_s=wait_s, probe_s=wall_s - wait_s,
                   wall_s=wall_s, tries=factory.init['tries'], post=post, **native)
    agent.release_xfer_handle(handle)
    if not pending:
        agent.deregister_memory(registration)
    print(PREFIX + json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
