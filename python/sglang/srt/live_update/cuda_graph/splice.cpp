// Batch replacement of verified, serial kernel regions on a PRIVATE clone.
// The caller owns all argument storage and source graphs for this entire call.
// On any error discard the clone; never retry a partially mutated graph.
#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace {
struct Chain {
  size_t first;
  size_t end;
  CUgraphNode entry;
  CUgraphNode exit;
};

// Capture names as well as CUDA status for failures inside the batch.
#define CHECK_CUDA(call)                                                       \
  do {                                                                         \
    *where = #call;                                                            \
    CUresult status = (call);                                                  \
    if (status != CUDA_SUCCESS)                                                \
      return status;                                                           \
  } while (false)
} // namespace

extern "C" int sgl_splice(CUgraph graph, const uintptr_t *words, size_t length,
                          CUgraphNode *result, size_t count,
                          const char **where) noexcept try {
  std::vector<Chain> chains;
  std::vector<CUgraphNode> old, sources;
  std::vector<void **> arguments;
  std::unordered_map<CUgraphNode, size_t> owner;
  size_t pos = 0;
  while (pos < length) {
    // Per region: n_old, n_new, original handles..., (source, params)... .
    if (length - pos < 2)
      return -1;
    const size_t n = words[pos++];
    const size_t m = words[pos++];
    if (!n || !m || n > length - pos || m > (length - pos - n) / 2)
      return -1;
    const size_t start = old.size();
    for (size_t i = 0; i < n; ++i) {
      CUgraphNode cloned;
      auto original = reinterpret_cast<CUgraphNode>(words[pos++]);
      CHECK_CUDA(cuGraphNodeFindInClone(&cloned, original, graph));
      if (!owner.emplace(cloned, chains.size()).second)
        return -2;
      old.push_back(cloned);
    }
    chains.push_back(
        {sources.size(), sources.size() + m, old[start], old.back()});
    for (size_t i = 0; i < m; ++i) {
      sources.push_back(reinterpret_cast<CUgraphNode>(words[pos++]));
      arguments.push_back(reinterpret_cast<void **>(words[pos++]));
      if (!sources.back() || !arguments.back())
        return -1;
    }
  }
  if (count != sources.size() || !count)
    return -1;

  size_t n_edges = 0;
  CHECK_CUDA(cuGraphGetEdges_v2(graph, nullptr, nullptr, nullptr, &n_edges));
  std::vector<CUgraphNode> from(n_edges), to(n_edges);
  std::vector<CUgraphEdgeData> data(n_edges);
  if (n_edges)
    CHECK_CUDA(cuGraphGetEdges_v2(graph, from.data(), to.data(), data.data(),
                                  &n_edges));

  // Create first, before deleting any nodes, so no original handle can be
  // recycled while resolving both ends of an edge between adjacent regions.
  for (const auto &chain : chains) {
    for (size_t i = chain.first; i < chain.end; ++i) {
      CUDA_KERNEL_NODE_PARAMS p{};
      CHECK_CUDA(cuGraphKernelNodeGetParams(sources[i], &p));
      p.kernelParams = arguments[i];
      p.extra = nullptr;
      const bool first = i == chain.first;
      CHECK_CUDA(cuGraphAddKernelNode(result + i, graph,
                                      first ? nullptr : result + i - 1,
                                      first ? 0 : 1, &p));
      CHECK_CUDA(cuGraphKernelNodeCopyAttributes(result[i], sources[i]));
    }
  }
  size_t used = 0;
  for (size_t i = 0; i < n_edges; ++i) {
    auto a = owner.find(from[i]), b = owner.find(to[i]);
    if (a == b ||
        (a != owner.end() && b != owner.end() && a->second == b->second))
      continue;
    if (a != owner.end()) {
      const auto &c = chains[a->second];
      if (c.exit != from[i])
        return -3;
      from[i] = result[c.end - 1];
    }
    if (b != owner.end()) {
      const auto &c = chains[b->second];
      if (c.entry != to[i])
        return -3;
      to[i] = result[c.first];
    }
    // Match RegionSwap's serialized exterior. Untouched edges stay intact.
    if (data[i].type != CU_GRAPH_DEPENDENCY_TYPE_DEFAULT &&
        data[i].type != CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC)
      return -4;
    data[used] = data[i].type == CU_GRAPH_DEPENDENCY_TYPE_DEFAULT
                     ? data[i]
                     : CUgraphEdgeData{};
    from[used] = from[i];
    to[used++] = to[i];
  }
  for (auto node : old)
    CHECK_CUDA(cuGraphDestroyNode(node));
  if (used)
    CHECK_CUDA(cuGraphAddDependencies_v2(graph, from.data(), to.data(),
                                         data.data(), used));
  return 0;
} catch (...) {
  return -5;
}
