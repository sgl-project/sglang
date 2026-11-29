# SPDX-License-Identifier: Apache-2.0
"""Vendored copy of sgl-nvidia-mega's ``kimi_k31`` package (the Kimi K3.1 megakernel) inside SGLang.

Why: ARIA's campaign binds framework source as a Python-only SGLang overlay on a fixed image (image v2, which installs
sgl-nvidia-mega 4a94929). The megakernel stack needs a newer sgl-nvidia-mega ``kimi_k31`` (UPSTREAM_COMMIT); vendoring that
package here lets the overlay carry it as ordinary ``.py`` files. The installed ``sgl_nvidia_mega`` is left untouched: its
plugin entry point still registers every spec, and SGLang's spec registry (``sglang.kernels.plugin_kernels.nvidia.spec``)
resolves a path under ``sgl_nvidia_mega.kimi_k31`` to this copy (``REDIRECTS``) and also registers the kimi_k31 rows the
installed plugin predates (``EXTRA_SPECS``). SGLang's own lazy imports of ``sgl_nvidia_mega.kimi_k31`` (the kimi_k31
binding modules) import this copy directly.

What changed against the upstream files (and nothing else):
- every ``sgl_nvidia_mega.kimi_k31`` module path became ``sglang.srt._vendor.sgl_nvidia_mega.kimi_k31``;
- the nine JIT headers ``sm103/dsa/{index_front,index_front_s,index_q,index_score,index_score_tc,split_merge,topk_exchange}.cuh``,
  ``sm103/draft/topp_accept.cuh`` and ``sm103/k3/gemm/cpasync_splitk.cuh`` are
  Python string constants (``*_cuh.py`` beside their loaders), written to a content-addressed file by
  ``sm103/dsa/_cuh.py`` for ``load_jit``.
Tests, docs and the other models' packages are not vendored. The per-file map to upstream commits and PRs is in
the stack's VENDOR_MAP.md; ``UPSTREAM_SHA256`` below pins every vendored file to its upstream blob.

Upstream NOTICE, kept verbatim:

sgl-nvidia-mega
Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES and SGLang contributors.
Licensed under the Apache License 2.0.

Portions are adapted from SGLang (https://github.com/sgl-project/sglang): the stock
decode step of DeepSeek-V4.1 (the layer loop, the mHC boundaries, the attention, the
MoE, Engram and the head) follows SGLang's own model code (Apache License 2.0,
Copyright SGLang Team), and the router GEMM in
sgl_nvidia_mega/deepseek_v41/sm103/moe/src/router_mma.cu is SGLang's tiny_mma kernel
(python/sglang/kernels/jit/csrc/gemm/tiny_gemm/mma.cuh) rebuilt for one schedule with an
earlier dependent release. Each adapted file names its origin in its header.

The stock verify step of GLM-5.3 (the layer loop, the residual steps, the attention,
the MoE and the logits) is adapted from SGLang's own model code in the same way
(Apache License 2.0, Copyright SGLang Team).

Portions are adapted from SGLang (https://github.com/sgl-project/sglang): the stock
verify step of Qwen3.5 (the layer loop, the GatedDeltaNet, the attention and the MoE)
follows SGLang's own model code (Apache License 2.0, Copyright SGLang Team). Qwen3.5's
GatedDeltaNet verify slots follow SGLang's linear-attention backend; its causal conv
update (Apache License 2.0, Copyright contributors to the vLLM project, Copyright (c)
2024 Tri Dao); its gated RMSNorm Triton kernel, which SGLang adapted from
flash-linear-attention (MIT License, Copyright (c) 2024 Tri Dao); and its ReplaySSM
verify kernel, which SGLang ported from the vLLM ReplaySSM reference implementation
(Apache License 2.0, Copyright contributors to the vLLM project). Each adapted file
names its origin in its header.

Portions are adapted from DeepGEMM (https://github.com/deepseek-ai/DeepGEMM): the
K-split body of sgl_nvidia_mega/deepseek_v41/sm103/src/hc_coeff.cu follows its
sm100_tf32_hc_prenorm_gemm kernel, and sgl_nvidia_mega/deepseek_v41/sm103/attention/src/
paged_logits_q6.cu follows its legacy sm100_paged_mqa_logits kernel and scheduler (MIT
License, Copyright (c) 2025 DeepSeek; the full notice is kept in each file).

Portions are adapted from muLLM (NVIDIA Corporation, Apache-2.0): the DeepSeek-V4.1
routed-expert GEMM2 pipeline build in sgl_nvidia_mega/deepseek_v41/sm103/moe/src/
gemm2_pipe.cu, the query-projection cluster kernel in
sgl_nvidia_mega/deepseek_v41/sm103/attention/src/q_cluster.cu, the FP8 wo_a weight
widening in sm103/attention/src/wo_a_fused.cu, the sparse attention core in
sm103/attention/src/core_lean.cu, the split-K wo_b projection that publishes into the
all-reduce mailbox in sm103/attention/src/wo_b_split.cu, the Engram projection's
tagged-mailbox exchange (publish and collect) in sgl_nvidia_mega/deepseek_v41/engram/
exchange.cu and its later-layer schedule, and the scheduling switch behind slot
attn_compressor_priority. The
in-kernel phase stamps of the DSpark Markov chain in sgl_nvidia_mega/deepseek_v41/sm103/
markov.cu follow muLLM's chain-stamp method, and its acquire load of the exchange records
(slot markov_lowlat) matches muLLM's idiom; slot markov_shard_logits keeps the draft
step logits sharded per rank as muLLM keeps its draft distribution. The draft stages'
shared expert on the low-latency GEMM (slot draft_shared_ll) follows muLLM's draft MoE
design; the dealing rule of slot moe_balanced (a step's distinct experts dealt to the
two expert-parallel groups in turn) follows muLLM's balanced expert groups; slot
gemm2_reg_pool builds the routed GEMM2 under a register cap as muLLM's register pool
does. No muLLM source is copied for these four. (Apache License 2.0, Copyright (c) 2026
NVIDIA CORPORATION & AFFILIATES.) Each adapted file names its origin in its header.

Portions are derived from TensorRT-LLM (https://github.com/NVIDIA/TensorRT-LLM): the
DSpark draft's stage-0 token table in sgl_nvidia_mega/deepseek_v41/draft_stage0.py (the
per-token table of the first draft stage's query and K/V rows, its fill by the live
kernels, the one-launch gather and the bitwise self-check) follows TensorRT-LLM's DSpark
stage-0 token table (Apache License 2.0, Copyright (c) 2026 NVIDIA CORPORATION &
AFFILIATES). The file names its origin in its header.

Portions are adapted from FlashInfer (https://github.com/flashinfer-ai/flashinfer):
the Lamport all-reduce primitives and the low-latency all-reduce (Apache License
2.0, Copyright (c) 2026 by FlashInfer team), and the epilogue of the wo_b GEMM
that publishes into the all-reduce mailbox (BSD-3-Clause, Copyright (c) 2026
NVIDIA CORPORATION & AFFILIATES; the full notice is kept in that file). Each
adapted file names its origin in its header. The Kimi K3 split-K GEMM in
sgl_nvidia_mega/kimi_k3/sm103/gemm/splitk.py is adapted from FlashInfer's
flashinfer/gemm/kernels/dense_bf16_gemm_sm100_splitk.py at v0.7.0.post1
(Apache License 2.0), and so is its copy in the Kimi K3.1 megakernel's Kimi K3 base,
sgl_nvidia_mega/kimi_k31/sm103/k3/gemm/splitk.py. FlashInfer's NOTICE file reads:

FlashInfer
Copyright 2025-2026 NVIDIA
Copyright 2023-2026 FlashInfer community (https://flashinfer.ai/)

Portions are adapted from SGLang (https://github.com/sgl-project/sglang): the Muse Spark
kernels and hooks in sgl_nvidia_mega/muse_spark/components/. The CUDA sources in csrc/
(ar_norm_residual, ar2_norm_residual, b3_norm_mx, c3_fold_norm, draft_ar_norm,
draft_candidates, moe_tail, proj_publish, norm_fp4_quant_early, pull_gather_bounded, unorm, unorm_cl,
wfc_c4_norm, wfc_c4_route, wfc_front_roles, wfc_k1s) are derived from SGLang's Muse Spark
JIT kernels and its NVLink communication header; include/sgl_kernel/warp.cuh is a copy of
SGLang's warp.cuh with the volatile redux change of SGLang PR #44137; nvfp4_kv_host.py,
nvfp4_kv_mixed.py, nvfp4_kv_pool.py, nvfp4_kv_resolution.py, nvfp4_kv_scales.py,
sgl_shims.py, spec_sample_split.py, verify_topk_sample.py,
ctx_proj_overlap.py, ops/draft_qk.py and ops/fin2_cutedsl.py contain code copied or derived
from SGLang's Python and Triton sources (Apache License 2.0, Copyright 2023-2024 SGLang
Team; the license text is kept in components/include/LICENSE.sglang). The directory components/vendor/ holds copies of two SGLang pull requests that are not in the
SGLang revision this package pins (#47174, fused all-reduce + norm; #46724, fused finalize + two-shot
push), unchanged or with a "Modified by NVIDIA" header; components/vendor/README.md lists the files
and commits. SGLang ships no NOTICE
file. Each adapted file names its origin, revision and the NVIDIA modification in its header.

Portions are adapted from FlashInfer (https://github.com/flashinfer-ai/flashinfer) 0.7.1: the
NVFP4 KV quantization in csrc/nvfp4_kv_store.cuh (Apache License 2.0, Copyright (c) 2025 by
FlashInfer team), the vocabulary-split softmax in csrc/softmax_split.cuh (Apache License 2.0,
Copyright (c) 2024 by FlashInfer team), and the CuTe-DSL grouped-GEMM kernels in
moe_x_kernels/gather_swiglu_gemm.py and moe_x_kernels/grouped_gemm_rows.py (BSD-3-Clause,
Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES; the full notice is kept in each file);
moe_x_kernels/custom_pipeline.py carries the same BSD-3-Clause notice. The TGV BF16 GEMM in opp_tgv_gemm.py is a CuTe-DSL kernel adapted from FlashInfer and SGLang (Apache License
2.0, Copyright (c) 2026 by FlashInfer team, Copyright 2026 SGLang Team; the full notice is kept in the file). FlashInfer's license
and NOTICE are kept in components/include/LICENSE.flashinfer and NOTICE.flashinfer; the
license texts that FlashInfer's NOTICE refers to (CUTLASS, FlashAttention-3, fmt, spdlog) are kept
unchanged in components/include/licenses/, copied from FlashInfer v0.7.1.

Portions are adapted from SGLang (https://github.com/sgl-project/sglang): the
exact DCP top-k merge in sgl_nvidia_mega/kimi_k31/sm103/dsa/split_merge.cuh follows
SGLang's python/sglang/kernels/jit/csrc/dsa/dcp_topk_merge.cuh (Apache License 2.0,
Copyright SGLang Team), with a signed-zero tie rule.

Portions are adapted from SGLang's Kimi K3.1 fork (https://github.com/radixark/sglang-k31,
pull request 307): the DCP top-k exchange in
sgl_nvidia_mega/kimi_k31/sm103/dsa/topk_exchange.cuh and topk_exchange.py follows its
dcp_topk_exchange kernels (Apache License 2.0, Copyright SGLang Team), whose design
follows vLLM's IndexerLocalTopk and ExchangeMerge CuTe DSL kernels in
vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/ at commit 78e9a0c28093
(Apache License 2.0, Copyright contributors to the vLLM project), with SGLang's
signed-zero tie rule and a deadline-bound peer wait.

Portions are adapted from vLLM (https://github.com/vllm-project/vllm): the pushing
DCP sparse decode in sgl_nvidia_mega/kimi_k31/sm103/dsa/tcs_decode.py is vLLM's TcsDecode and TcsDecodePair
from vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/attn_sparse.py as
shipped in vllm/vllm-openai:kimi-k31-mc-f4c9618 (vllm 0.1.dev25380+gf4c96184b) (Apache
License 2.0, Copyright contributors to the vLLM project), unchanged but for this
package's module layout and the mailboxes it pushes into.
"""

UPSTREAM_REPO = "sgl-project/sgl-nvidia-mega"
UPSTREAM_COMMIT = "10a574c8a8fb8de53b2bc1952734d788ac0ba818"
UPSTREAM_PACKAGE = "sgl_nvidia_mega.kimi_k31"
# The image's installed sgl-nvidia-mega (untouched): image v2 ships 4a94929.
IMAGE_MEGA_COMMIT = "4a94929124640780dcef06388da2e9a62bd0f2c5"

# Installed-plugin module path prefix -> vendored module path prefix.
REDIRECTS = {"sgl_nvidia_mega.kimi_k31": __name__ + ".kimi_k31"}


# HF architecture -> vendored spec path, for upstream plugin.py SPECS rows under kimi_k31 that the installed plugin
# (IMAGE_MEGA_COMMIT) does not register; SGLang's spec registry registers them beside the installed plugin's rows.
EXTRA_SPECS = (
    ("DFlash2DominoDraftModel", __name__ + ".kimi_k31.draft.domino:SPEC"),
)


def redirect(path: str) -> str:
    """Map a "module[:attribute]" path under a vendored package to its vendored copy; other paths unchanged."""
    module, sep, attr = path.partition(":")
    for source, target in REDIRECTS.items():
        if module == source or module.startswith(source + "."):
            return target + module[len(source) :] + sep + attr
    return path


# Upstream file (path in sgl-nvidia-mega at UPSTREAM_COMMIT) -> sha256 of its upstream bytes.
UPSTREAM_SHA256 = {
    "sgl_nvidia_mega/kimi_k31/__init__.py": "0539dac9e765f3ea49d1ece2dd75455c82e54ebdb553b91a5a67e05afae31e56",
    "sgl_nvidia_mega/kimi_k31/dflash/__init__.py": "0ec234a016fc183f86190ce82a77c8097f5d2a79e3ac729ff008d9205a218a52",
    "sgl_nvidia_mega/kimi_k31/dflash/aux_graphs.py": "ee67bed71fc52f860d70976f9888efddd3c0780bfa5632a6e7510d8339866500",
    "sgl_nvidia_mega/kimi_k31/dflash/commit.py": "1bc89830572f7f1a39d45439d248bbc3e444a86020fef6a4f54250dd310d3769",
    "sgl_nvidia_mega/kimi_k31/dflash/corrector.py": "a13b9bc4c7b946dabbdfbedb307802dbfd720d812a75be7e0a1ce9ca54bba7f2",
    "sgl_nvidia_mega/kimi_k31/dflash/head.py": "8c647bb525d7cb19bc037e2211a721fa348fb44bcd3505f2bc17f7d4f7c20496",
    "sgl_nvidia_mega/kimi_k31/dflash/protocol.py": "49c0c68dc4045da58339d700c3ccff49fe21e83a2c36e7c53ed785dc33c4922b",
    "sgl_nvidia_mega/kimi_k31/dflash/runtime.py": "436845faa509294ef58fec532a66245c192b1110b95a31292b8940d6a7ce0a93",
    "sgl_nvidia_mega/kimi_k31/dflash/sampler.py": "48afbd2d7a6419691b31f317412a39c637a244876ad745ced2b7b91a8e7ccb26",
    "sgl_nvidia_mega/kimi_k31/dflash/topp_accept.py": "ed6530a5400e887388b787b80990bb039af7d669d2c5f29b589f505638e8a953",
    "sgl_nvidia_mega/kimi_k31/draft/__init__.py": "1460290b2f7eedfe7019ddfe3725b96dbc0856073ce197aba0a2f1bd8dded47b",
    "sgl_nvidia_mega/kimi_k31/draft/domino.py": "af58ed6d7453abc7138c215a0bc566fba6ee8dcb84582bafca7cf118f4a1571d",
    "sgl_nvidia_mega/kimi_k31/draft/serving.py": "fb99030314903f89ea38bd2643728730964278c4199ce25f286d95930fcde99c",
    "sgl_nvidia_mega/kimi_k31/dsa/__init__.py": "dae3d2e6e3ce7c7be47c8fa6f6cb5ba629e5b7da8ed95e38589c42831f6d3cb7",
    "sgl_nvidia_mega/kimi_k31/dsa/exchange.py": "b02ffe0d6df8053980beb311f794928597981961d368a08e817e474450e7f8f2",
    "sgl_nvidia_mega/kimi_k31/dsa/indexer.py": "ef27e509bf3483dcee81c26f72403fc59b6bde1312a970e8e5ab38f75b6f4525",
    "sgl_nvidia_mega/kimi_k31/dsa/latent.py": "3bc3d7bca1203faf52b1d27534a08203da65d3dd9357e54f6bc8e6abb83d6128",
    "sgl_nvidia_mega/kimi_k31/dsa/mla.py": "fd7d588b548ff4c33c678c7a696f9beac1cefcbe3a7b3685b8a1aa4974cab6d4",
    "sgl_nvidia_mega/kimi_k31/dsa/prepared.py": "3672b9d3923e9a4bf262bf892db851ed5b269c69b9ecf308a49f618a6d414edf",
    "sgl_nvidia_mega/kimi_k31/dsa/scratch.py": "ca68a210cb33a8c0d8517aa42a92bbe6008a5f86b6389ee6e30797af71d1ef60",
    "sgl_nvidia_mega/kimi_k31/dsa/split.py": "6f1e8424729a620d790396bb42d240b3bbfb0532ead25318bd60c0d9721c0f14",
    "sgl_nvidia_mega/kimi_k31/dsa/verify.py": "8befc26efddee6fb6420ab925956bfee3235e62ba9689bf3e08802196889c990",
    "sgl_nvidia_mega/kimi_k31/dsa_binding.py": "1905cf7047947be06ccd8049507719cebc26793ffb307a6920d56a3416dc87d2",
    "sgl_nvidia_mega/kimi_k31/dsa_executor.py": "30f23442b912cc4cef94569a3ab3a6b482488b3e55d3c0afd5421bd941d90774",
    "sgl_nvidia_mega/kimi_k31/dsa_spec.py": "d94bf33b8dae9399e4197c25f81219e1a767be5e0ab7814281f614fdd1831c3d",
    "sgl_nvidia_mega/kimi_k31/indexer.py": "83805fd7de4c719396b3265f3f54042787d52b26f8222c82b221d8a54cf7b9ec",
    "sgl_nvidia_mega/kimi_k31/k3/__init__.py": "8716a4d1e7a824ea011e980f9f32a3152fbb5538559c0c05f5120d30aca93668",
    "sgl_nvidia_mega/kimi_k31/k3/_host.py": "9442763ac8eb373fdf532783c46e4c5863fc8ba15d30f41ec08b914729c866fc",
    "sgl_nvidia_mega/kimi_k31/k3/compat.py": "c332357308d903d36cbe8a4834e62b5c7616ae3bf11cf9c8e287b36482a54fc8",
    "sgl_nvidia_mega/kimi_k31/k3/executor.py": "b909db11c57ef27f7ce57e5d0225437169e040bd36a252b7e5ea6ac607ed113e",
    "sgl_nvidia_mega/kimi_k31/k3/projection_storage.py": "2aabdef45654002ea4cd798b3ea8c0f3626eb2d3181a56d23f3fc4c833e5ac24",
    "sgl_nvidia_mega/kimi_k31/k3/providers.py": "2cf86762edc4d0815b368e50db410492d5a25adac1ee605f9f84cd67dca17b20",
    "sgl_nvidia_mega/kimi_k31/k3/shape_policy.py": "62f83999299adb4633aefb8f4230aa2fe05892c178ab66c6a7c1b6e740d7df24",
    "sgl_nvidia_mega/kimi_k31/k3/spec.py": "acdb02dbe6c27aba9fd31a816089e1b4cb7bb0df160fbe82cd68f1bc2577e9f4",
    "sgl_nvidia_mega/kimi_k31/k3/tensor_adapter.py": "d248c07c4481e59b0d43570fc92cea1e767eb829152876b86378a95594691761",
    "sgl_nvidia_mega/kimi_k31/projection_storage.py": "7b6a18fa0adf366d1ea517c81ca521c79b96d5d310b4f977331e8151ada626e9",
    "sgl_nvidia_mega/kimi_k31/sm103/__init__.py": "c79fb1b948a9cbfaa007b4d85d6ccd867851b8fa10baec89792bb642b5e5082c",
    "sgl_nvidia_mega/kimi_k31/sm103/draft/__init__.py": "63267e4765f167b72f3b12f0f4f710ad4648750374da454966d5690ebe2cc666",
    "sgl_nvidia_mega/kimi_k31/sm103/draft/attention.py": "e1ad41c1abf3c57e4715654ae744f6471f367b75f6dcc1b7f9fc3f68aad335a2",
    "sgl_nvidia_mega/kimi_k31/sm103/draft/aux.py": "906a1ee382268c745d925e58db1e4ddedfebee7264f247c212a8bbafd0576129",
    "sgl_nvidia_mega/kimi_k31/sm103/draft/chain.py": "8ba73b0966b7360aa5e84b6164b0378af88888e976d384510e53283391eabb5e",
    "sgl_nvidia_mega/kimi_k31/sm103/draft/commit.py": "8e69e7cdd59068f7995ddaafe1f13e54e997042413d4628c724008828be25aec",
    "sgl_nvidia_mega/kimi_k31/sm103/draft/convgemm.py": "189e65bfff5add08d497c1704961174e6ee6ef19169338098137ce51e9bce0ad",
    "sgl_nvidia_mega/kimi_k31/sm103/draft/corrector_cluster.py": "a72b34f12011c9a98c12221047b05daa1f83c228a7192314631da85c5eaa54d8",
    "sgl_nvidia_mega/kimi_k31/sm103/draft/corrector_cluster16.py": "da09bf69b6f4efcd26bf3b6b35c3e41202ac2e2a22a57136317f701db707cdbd",
    "sgl_nvidia_mega/kimi_k31/sm103/draft/head.py": "48dc004dbeb16fb2d5bc4338d0cf29448f499a8e249d17b76e3ee4eb2e747ef2",
    "sgl_nvidia_mega/kimi_k31/sm103/draft/kernels.py": "5cf21b0296a9a8cb1d4b77293bf24cde58b660f1e1a49935c409f9c23a4f0c59",
    "sgl_nvidia_mega/kimi_k31/sm103/draft/layers.py": "b4a1fda346eed7a824a5cf2126cfaa0a40c6235a4dd091c320676043436e66bf",
    "sgl_nvidia_mega/kimi_k31/sm103/draft/mla.py": "2f301c5336f614f48f940533266bd7b3177ea3fdd0d4baacd37293eadfdba88a",
    "sgl_nvidia_mega/kimi_k31/sm103/draft/pool_head.cuh": "d065ea0da9ba9d6f630db7e80eec296e82b72d7a4ef8a2191bb26feadd2b6d89",
    "sgl_nvidia_mega/kimi_k31/sm103/draft/pool_head.py": "b9fc03c6d61df0d68e64b61cf7602c3c6b16b2fe43700f5201e13649c24a1f7d",
    "sgl_nvidia_mega/kimi_k31/sm103/draft/pool_select.py": "7098b79ed45cd69f696bff5116ff880d4884bfed43c42affa74e4772542c5aaf",
    "sgl_nvidia_mega/kimi_k31/sm103/draft/sampled.py": "8ff745d238072ec5ba7db9c5b5a9489d90b47f738d1bd49bd0498d648e1c0c67",
    "sgl_nvidia_mega/kimi_k31/sm103/draft/selector.py": "eb31743261fc6b447613ad5c03b551502287427e222d9039528a20bdbf2d5b52",
    "sgl_nvidia_mega/kimi_k31/sm103/draft/tactics.py": "327c0a834e0947356d16483c6a2ff8aed88e7235f38dc0a8efa560689ac19ca2",
    "sgl_nvidia_mega/kimi_k31/sm103/draft/topp_accept.cuh": "f820c38f3df9c96e5d5201ea5c52e66dc402b446c049938ee894ed2a7910db95",
    "sgl_nvidia_mega/kimi_k31/sm103/draft/topp_accept.py": "8cfa04fa27beddf2d30f97c733a502d10178cc3e85102e386d496f7bfcb0f63a",
    "sgl_nvidia_mega/kimi_k31/sm103/dsa/__init__.py": "e3b2c3d8481d1d2ce30e617230192092399a68b3c1261f06f7f3a4427c2e4025",
    "sgl_nvidia_mega/kimi_k31/sm103/dsa/index_front.cuh": "4ea04b225cedd5dc09db4edfc0cc5eb1ac11685fa0eb4bbbbf09e747328c8a41",
    "sgl_nvidia_mega/kimi_k31/sm103/dsa/index_front.py": "fc5576c003b0692b26a9b522341c9926880ad66e75a2aca764bb7eaf1062ea76",
    "sgl_nvidia_mega/kimi_k31/sm103/dsa/index_front_s.cuh": "48a0a1bd9081af9e4661529e20020b8825f9aca2e6f2db6bb9256094861e1633",
    "sgl_nvidia_mega/kimi_k31/sm103/dsa/index_front_s.py": "4a54285c0e918a7f4a4bdbc58dc4eaf68ef6abf028c84cea6b71c932a012f5cd",
    "sgl_nvidia_mega/kimi_k31/sm103/dsa/index_q.cuh": "5a1821cf3044c03e9a7315ee1ac878494b02a7a539c304d32cd5c24cc702f2ca",
    "sgl_nvidia_mega/kimi_k31/sm103/dsa/index_q.py": "bcc1a7db836e66d51c0e070adad42909fd95471277f376e67cac9e9597cdac48",
    "sgl_nvidia_mega/kimi_k31/sm103/dsa/index_score.cuh": "8fd5feb5582d5d43fb37cb393bb072916c351b6e057bed40d1c1fcce7b0b184f",
    "sgl_nvidia_mega/kimi_k31/sm103/dsa/index_score.py": "36f2a59fcd79fe6e457da4b44bcdd74e7e0a7a4fd290f20121bd2b2f76452a38",
    "sgl_nvidia_mega/kimi_k31/sm103/dsa/index_score_tc.cuh": "58bee005d7c8661151692cca6a31368fb926ecdf392c2739053877494973723e",
    "sgl_nvidia_mega/kimi_k31/sm103/dsa/index_score_tc.py": "2fb6ce6a706b0f1d85f70ef6b514e98cf637448ecd121a847a10a1dfd5a2fbef",
    "sgl_nvidia_mega/kimi_k31/sm103/dsa/mailbox.py": "d7a4b2b4db2f51deff41a22eb241c786d1cd3bf713e16b1ef4d58e8a9ae21d66",
    "sgl_nvidia_mega/kimi_k31/sm103/dsa/split_merge.cuh": "062ec6307a1156b65af340f7921d261808f39a0dc1f00afa43dbc0804bfc995f",
    "sgl_nvidia_mega/kimi_k31/sm103/dsa/split_merge.py": "c6c02667025beffed5d70440b397aa207ac4527eafc1d5dd66d917d55b57e487",
    "sgl_nvidia_mega/kimi_k31/sm103/dsa/tcs_decode.py": "34c9cb0a6ec8e15930f152c3647682665882303513334628195536ccb51f0622",
    "sgl_nvidia_mega/kimi_k31/sm103/dsa/topk_exchange.cuh": "abe62b83a834491c1584fd289fe3beb04e75db19874a9cfb82c76945bb07bacd",
    "sgl_nvidia_mega/kimi_k31/sm103/dsa/topk_exchange.py": "186a740af646e6f99a6b50ddf46d71d2d33a5258aefd129e38c010e71fd29009",
    "sgl_nvidia_mega/kimi_k31/sm103/folded_index.py": "33b149d1868d3b02a52f2d2c7d6b6acabea2d6f061b3ef468b1431e337ca9256",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/__init__.py": "bd3762ee4302c67a96afbd65e9ecc48714081f73e79a8a422c2d52d26f7fd7ed",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/attn_res/__init__.py": "bd3762ee4302c67a96afbd65e9ecc48714081f73e79a8a422c2d52d26f7fd7ed",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/attn_res/aux.py": "d994fcdfcd3f96eda83647d60c78535856f5dd390075a0d5aa596db34a8cea41",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/attn_res/kernel.py": "f28a2803f0ee005958a9ea4214ed113498bcf2bf949ea926336b5f497cc7388f",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/attn_res/prepared.py": "6ca07761f5621f588c567fba52c32ef8663c1c467265ca9dd5bcbe578abbdb56",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/common/__init__.py": "bd3762ee4302c67a96afbd65e9ecc48714081f73e79a8a422c2d52d26f7fd7ed",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/common/embedding.py": "237535356fb0c6a1a3f43818fa3da73c0b21c30cf2b6e50fbcb097401bbcd470",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/common/host.py": "d8b3f33d0adc26bad404ba818226f07598f786c0b63ff3b0a12cc0f93bbe2fbc",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/common/mailbox.py": "a1711b9f78e9aaedb5a16ff3bac5828d779eabae1af001101d55c3c576a1c14c",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/common/policy.py": "dc6077ecd89b576dfb03f753ce08be1544cba5ced82bd8d23ba3c8f163774720",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/common/prefetch.py": "9b97dc7f26b1f2c9f1fce96b1d7bdcfc895135cfc2e27f2e1de68841e8c11f23",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/common/primitives.py": "09bb24edef1f71c3c0cdc31c6bf6fca5d3056b91106a3f5ad96ea1a030f91324",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/common/twoshot.py": "8b13fe8703dd8ecf46dbb02870404a11a1c8c4fcc448c78ddf7844e8f115644b",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/gemm/__init__.py": "bd3762ee4302c67a96afbd65e9ecc48714081f73e79a8a422c2d52d26f7fd7ed",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/gemm/cpasync_splitk.cuh": "aef327df9fdd4faa35008d5f0b2067407561842af6b16e8dcbc3f43ac65df488",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/gemm/cpasync_splitk.py": "7c6d8f2fb43072dd2fc47df194bc3b994562339a02ad7dc6861a26d25418ddb0",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/gemm/latent_push.py": "9d9b8d3a213688305e3c2b3aa63a96ad38837d0fd1febdedd2848489c2dd782e",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/gemm/projection.py": "9970d43ae41de3833a44c8c925a3c7b72d2c6bb875f1fdf003863a66f28f41f5",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/gemm/splitk.py": "3e122ca4edc662f94b1b0db01808a70e0c07fee681ba058b2a599aa11f7e0e4e",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/gemm/ws_gemm.py": "cf3af436fee65cf55db5cf8912db46a67cb465f243a3587189aa8a26b67d2835",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/kda/__init__.py": "bd3762ee4302c67a96afbd65e9ecc48714081f73e79a8a422c2d52d26f7fd7ed",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/kda/kernel.py": "b9673e1f90c943ca6d927e8ba533339db16d3644e52698885d3934009b617dcd",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/kda/prepared.py": "58658682e7d78ebae1e49b96e82106e53f5520b5288769a5a62207c390ea9583",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/kda/verify.py": "7d06e319693f695cf0387a2b480f77bbfcdda04cc83bb04b9ec5aa686ffcda1f",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/mla/__init__.py": "bd3762ee4302c67a96afbd65e9ecc48714081f73e79a8a422c2d52d26f7fd7ed",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/mla/dcp.py": "411211644e0b44c739a331bfb9a0917951c9aadb85323488259abcbc8e987491",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/mla/prepared.py": "35d1b08d3e445588d1439f641be1ebe81394c13314868c1d488b06fee82d428c",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/mla/query.py": "5df291258271218eb413642d1786288027ee96e4643bf13eac5f72f1eede0b46",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/mla/value.py": "fa240890f13d51a885ff98e57eb6106367a6c4312ca6c996d7433a84c86b452e",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/mla/verify_overlap.py": "7a195436987561672c06f210db00397b86977589f4bc5ad769c2b9634d2d056a",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/moe/__init__.py": "bd3762ee4302c67a96afbd65e9ecc48714081f73e79a8a422c2d52d26f7fd7ed",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/moe/dense.py": "4bef62e1cc8be526120f0cdc0bcb41c3edd29be72b6dc9b0f22d89d747d8efed",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/moe/experts.py": "8ddb8d4c9231caeff2b036820ea571295c05222ded7dc15dc4337c8914b82228",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/moe/experts_runtime.py": "03c8fdaf58fe80a7408f029b5f1a0da984abb94ec59a843424fc15e7871208a5",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/moe/front.py": "e929a2baa568e939d23ffc4765dfe21ab7a081f3c2f35185c5062466a3194b57",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/moe/math.py": "295f8b6c9604bc804d8685c8536a599087d8488d877d120652b7ea5516ff3409",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/moe/prepared.py": "6ec5c105e1f86cddf9b1b59ede5a8a53ada14c9202197893c564e79bf97727a3",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/moe/projection.py": "9576a06cf36133616360f529a17b77faae26bc444b309ef783c9aafc8621a7f8",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/moe/routing.py": "2654248cb2ea72490aa1e115a93bf419eb5b2891a4fc7575e326df1872c1620c",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/moe/shared.py": "8e033ff2f709a88ae53bfd2dd0c6f2be6c723360078734ac2b0329bc58462516",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/moe/small_batch/__init__.py": "bd3762ee4302c67a96afbd65e9ecc48714081f73e79a8a422c2d52d26f7fd7ed",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/moe/small_batch/chain.py": "fca512dc20891f5e8ce8ff97e9d87fc5aa7372d96a0625722d6c072a512a7163",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/moe/small_batch/experts.py": "3aec051eeb42308b9fa9a0eb3cc7e194881e9e4add07632db96aa925bf6d29f6",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/moe/small_batch/front_tp16.py": "472e8bd32fb50898a10057d4aeb3c5f1dc1f4a1086f43dc71390612be2a8a62e",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/moe/small_batch/front_tp8.py": "92fd6ac67a4326b7dedbfc475961af3db5ff5a41d3365f9d0159bfa313f8659d",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/moe/tail.py": "a4adb16e2231626f7588a17e7be3932a809669d6c8d603278d16d35ae9b84af6",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/moe/tail_runtime.py": "154ccb2d6228781db772daa95bf08d9c43e272d2047aa89d39a3aeb81b62a3ec",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/oproj/__init__.py": "bd3762ee4302c67a96afbd65e9ecc48714081f73e79a8a422c2d52d26f7fd7ed",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/oproj/consumer.py": "098d9fbc06d8395ebbd14ed525216dd010fd0c3eac8ba37c3436757b0111faf0",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/oproj/prepared.py": "efd175eeca0ee6eef7c2737ba978a1bbece39b2e7d8558ba4eb0d2c86b89a743",
    "sgl_nvidia_mega/kimi_k31/sm103/k3/oproj/producer.py": "d83b73c406dd8339af613178f54237242110209d6099372b02f81524abd53026",
    "sgl_nvidia_mega/kimi_k31/spec.py": "9f277d71a5911c82151210225ca7db64368b899d19bab38efdb855adf1b0b74c",
    "sgl_nvidia_mega/kimi_k31/verify_binding.py": "909bb3afc009eb85a6360c2a8933465a9897c349a3b7c69b7b487b15675c7707",
    "sgl_nvidia_mega/kimi_k31/verify_contract.py": "af55fbcf035928a00d6418f5a05514bde1ce6a71dc8b1449aebec341a7461d40",
    "sgl_nvidia_mega/kimi_k31/verify_executor.py": "0f96a0c4612e780c4482597d018a43e5796c915fb6e22209c0cebfd32e754199",
    "sgl_nvidia_mega/kimi_k31/verify_indexer.py": "c9120b850fce354710d35a3463eb31ec70c9bd60cb89023a70062d6b6c600df2",
    "sgl_nvidia_mega/kimi_k31/verify_kda.py": "2e01a6d0f7febc2ec587c9390cc639d40df4cb8ee75fec8452fe593636c43cad",
    "sgl_nvidia_mega/kimi_k31/verify_spec.py": "ea1872bed1b25d9edea056db8566b2455f422f19e427724268ae07bc318851a4",
    "sgl_nvidia_mega/kimi_k31/verify_weights.py": "6a7de45da9477da43c57c413c1d54fc17fa8ec28514c87b3b5e89bdf2929a779",
}
