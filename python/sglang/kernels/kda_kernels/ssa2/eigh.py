# SPDX-License-Identifier: Apache-2.0
"""Device-only batched cuSOLVER path for the symmetric 8 x 8 Ritz matrices."""

import ctypes

import torch


class BatchedEigh:
    def __init__(self):
        self._CS = None
        self._CS_SIZE = {}

    def available(self):
        if self._CS is not None:
            return self._CS
        lib = None
        for _name in ("libcusolver.so.12", "libcusolver.so.11", "libcusolver.so"):
            try:
                lib = ctypes.CDLL(_name)
                break
            except OSError:
                lib = None
        if lib is None:
            import glob as _g
            import os as _o

            for _pat in (
                _o.path.join(_o.path.dirname(torch.__file__), "lib", "libcusolver.so*"),
                "/venv/lib/python3*/site-packages/nvidia/*/lib/libcusolver.so*",
                "/usr/local/cuda*/targets/*/lib/libcusolver.so*",
            ):
                for _fpath in sorted(_g.glob(_pat)):
                    try:
                        lib = ctypes.CDLL(_fpath)
                        break
                    except OSError:
                        lib = None
                if lib is not None:
                    break
        if lib is None:
            self._CS = False
            return self._CS
        try:
            cp, ci, c64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
            csz = ctypes.c_size_t
            pcsz = ctypes.POINTER(csz)
            head = [cp, cp, ci, ci, c64, ci, cp, c64, ci, cp, ci]
            for _nm, _tail in (
                ("cusolverDnXsyevBatched_bufferSize", [pcsz, pcsz, c64]),
                ("cusolverDnXsyevBatched", [cp, csz, cp, csz, cp, c64]),
            ):
                _fn = getattr(lib, _nm)
                _fn.restype = ci
                _fn.argtypes = head + _tail
            lib.cusolverDnSetStream.restype = ci
            lib.cusolverDnSetStream.argtypes = [cp, cp]
            hd = cp()
            if lib.cusolverDnCreate(ctypes.byref(hd)) != 0:
                raise OSError("cusolverDnCreate")
            pr = cp()
            if lib.cusolverDnCreateParams(ctypes.byref(pr)) != 0:
                raise OSError("cusolverDnCreateParams")
            self._CS = (lib, hd, pr, cp, csz)
        except (OSError, AttributeError):
            self._CS = False
        return self._CS

    def workspace_bytes(self, h, ptr):
        """Device workspace bytes for the batched 8x8 eigensolve."""
        got = self._CS_SIZE.get(h)
        if got is not None:
            return got
        lib, hd, pr, cp, csz = self._CS
        dw, hw = csz(), csz()
        a = cp(ptr)
        st = lib.cusolverDnXsyevBatched_bufferSize(
            hd, pr, 1, 0, 8, 0, a, 8, 0, a, 0, ctypes.byref(dw), ctypes.byref(hw), h
        )
        got = int(dw.value) if st == 0 and not hw.value else None
        self._CS_SIZE[h] = got
        return got

    def set_stream(self, stream):
        lib, hd, pr, cp, csz = self._CS
        if lib.cusolverDnSetStream(hd, cp(stream)) != 0:
            raise RuntimeError("SSA2 could not set the cuSOLVER stream")

    def solve(self, h, aptr, wptr, iptr, wsptr, wsbytes):
        lib, hd, pr, cp, csz = self._CS
        status = lib.cusolverDnXsyevBatched(
            hd,
            pr,
            1,
            0,
            8,
            0,
            cp(aptr),
            8,
            0,
            cp(wptr),
            0,
            cp(wsptr),
            wsbytes,
            None,
            0,
            cp(iptr),
            h,
        )
        if status != 0:
            raise RuntimeError(f"SSA2 batched eigensolve failed with status {status}")

    def eigenvectors(self, gram, *, out=None):
        h = gram.shape[0]
        if not torch.cuda.is_current_stream_capturing():
            if h == 8 and h not in self._CS_SIZE and self.available():
                self.workspace_bytes(h, gram.data_ptr())
            if out is None:
                return torch.linalg.eigh(gram).eigenvectors
            return torch.linalg.eigh(gram, out=out).eigenvectors

        # torch.linalg.eigh synchronizes to check solver status. Keep the
        # column-major input copy, output and workspace in the graph pool.
        nbytes = self._CS_SIZE.get(h)
        if nbytes is None:
            raise RuntimeError("Warm up SSA2 with batched cuSOLVER before capture")
        if out is None:
            values = gram.new_empty((h, 8))
            vectors = torch.empty_like(gram, memory_format=torch.contiguous_format).mT
        else:
            values, vectors = out
        vectors.copy_(gram)
        info = gram.new_empty(h, dtype=torch.int32)
        work = gram.new_empty(nbytes, dtype=torch.uint8)
        self.set_stream(torch.cuda.current_stream().cuda_stream)
        self.solve(
            h,
            vectors.data_ptr(),
            values.data_ptr(),
            info.data_ptr(),
            work.data_ptr(),
            nbytes,
        )
        return vectors
