# SPDX-License-Identifier: Apache-2.0
"""An opt-in alternative implementation of Muse Spark's target on gfx950, the TLX decode
monokernel (``--enable-amd-monokernel tlx``; the default stays FlyDSL): the spec and
its forward (``spec``), the host runner (``runner``), check mode's ULP counts
(``check``), the dense packing (``pack``), the experts' TP8 slices in the kernels'
MXFP4 layout (``experts``) and the vendored kernels (``kernels``, see its README).

It serves the contract the FlyDSL spec serves (``muse_spark/spec.py``), with its own copy
of the forward (``spec._TlxBuilt``), check mode and stage 0
(``SGLANG_AMD_MONO_MUSE_KERNELS=0``): one persistent launch a layer for layers 1-60 on the
rows of up to 16 one-token decode requests, its mailboxes in the peer memory of
``common/peer.py``. Layers 0 and 61 (bf16 experts) run SGLang's own layer. The KV cache
is the server's (FP8 e4m3 in 16-key pages, the cookbook's, or BF16 in 64-key pages) with
SGLang's sliding window, compiled in at the build. How to serve it: ``README.md``.
"""

# A mailbox poll retry on MI350X takes at least 0.12 us, so this allows about 8 s.
DEFAULT_RETRIES = 1 << 26
