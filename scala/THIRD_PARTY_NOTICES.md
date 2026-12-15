# SCALA Attribution and Dependencies

SCALA is a contribution to [SGLang](https://github.com/sgl-project/sglang),
not a replacement license for SGLang or its dependencies. The repository's
[Apache 2.0 LICENSE](../LICENSE) and existing per-file notices are retained,
including SGLang Team and vLLM attribution in modified upstream source.
NVIDIA notices identify SCALA contributions, not ownership of upstream code.

## Runtime and Build Dependencies

The SCALA changes reuse the existing SGLang dependency environment. They do
not add a vendored package, a Git submodule, or a dependency-manifest entry.
This list describes the components directly used by SCALA; it is not a
complete inventory of SGLang's transitive dependencies or any container image.

| Component | SCALA use | License / terms |
|---|---|---|
| SGLang and its in-tree kernel helpers | Scheduler, cache pools, graph integration, JIT loading | [Apache-2.0](../LICENSE); retain per-file notices |
| PyTorch | Tensors, pinned allocations, streams and events | [BSD-style core license and bundled-component notices](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| NumPy | CPU membership and transfer descriptors | [BSD-3-Clause and bundled-component notices](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| msgspec | Runtime structures | [BSD-3-Clause](https://github.com/jcrist/msgspec/blob/main/LICENSE) |
| Apache TVM FFI | JIT transfer-op tensor and stream interface | [Apache-2.0](https://github.com/apache/tvm-ffi/blob/main/LICENSE) |
| DLPack | Tensor types included by the transfer-op source | [Apache-2.0](https://github.com/dmlc/dlpack/blob/main/LICENSE) |
| CUDA Toolkit, runtime and driver | Batched copies and stream memory operations | [NVIDIA CUDA terms](https://docs.nvidia.com/cuda/eula/index.html), not Apache-2.0 |
| libnuma | Host-memory placement via SGLang's dynamically loaded library | [LGPL v2.1](https://github.com/numactl/numactl/blob/master/README.md); no libnuma source is copied into SCALA |
| NIXL (disaggregated serving only) | SGLang's existing network transport | [NIXL license and component notices](https://github.com/ai-dynamo/nixl/blob/main/LICENSE); installed separately |

## Tests

The tests use SGLang's test environment, including pytest (MIT).
Separately installed tools remain subject to their own licenses and notices.

No model weights, datasets, or these dependencies' binaries are bundled by
this source contribution. Downloads, remote model code, and base images have
their own licenses. See the [external-materials notice](README.md#external-materials).
When distributing a built environment rather than this source contribution,
retain the notices and satisfy the distribution obligations of the actual
included packages and base image; this file does not replace those notices.
