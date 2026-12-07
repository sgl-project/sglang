"""Upstream FlashAttention-4 SM100 forward, for head_dim 256 on SM100/SM110.

A snapshot of Dao-AILab/flash-attention ``flash_attn/cute`` at cee70605: the
modules the SM100 forward (``interface._flash_attn_fwd``) imports, copied
verbatim. Only import statements differ from upstream: ``flash_attn.cute`` is
renamed to this package, and ``interface.py`` drops the imports of modules
that are not copied (SM80/SM90/SM120 forward, MLA forward, all backward).

The rest of the vendored tree cannot serve head_dim 256 paged KV: its dedicated
hd256 kernel takes no seqused_q/seqused_k, sliding window or softcap.
``flash_attention_v4.flash_attn_varlen_func`` routes those calls here.
"""
