"""Upstream FlashAttention-4 kernels, a verbatim snapshot shared by SGLang features.

A snapshot of Dao-AILab/flash-attention ``flash_attn/cute`` at cee70605: the
modules the SM100 forward (``interface._flash_attn_fwd``) imports, copied
verbatim. Only import statements differ from upstream: ``flash_attn.cute`` is
renamed to this package, and ``interface.py`` drops the imports of modules
that are not copied (SM80/SM90/SM120 forward, MLA forward, all backward).
SGLang code stays outside this package; an SGLang edit inside it, if ever
needed, is marked with an ``SGLang:`` comment so a resync finds it.

Users: ``flash_attention_v4.flash_attn_varlen_func`` routes SM100/SM110
head_dim 256 calls the vendored dedicated hd256 kernel cannot serve (paged KV
with seqused_k, sliding window, softcap, mask_mod, FP8 with descales) here.
The rest of the vendored tree stays as it is; moving more of it onto this
snapshot is the incremental resync.
"""
