"""Shared support for the ported gfx950 Gluon kernels.

``extern`` declares AMD intrinsics Gluon does not expose (LLVM IR in ``_intrinsics``) and
``triton_compat`` shims upstream Triton. The kernels themselves live in
``sglang.kernels.ops.<group>``; each file's header records its upstream source and license.
"""
