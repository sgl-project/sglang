#include "trie.h"

#include <algorithm>
#include <cstring>
#include <list>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

namespace sglang {

namespace ngram {

Trie::Trie(size_t capacity, const Param& param) : param_(param) {
  nodes_.resize(capacity);
  for (auto& node : nodes_) {
    node_pool_.emplace_back(&node);
  }
  free_node_count_ = node_pool_.size();
  root_ = getNode();
}

void Trie::insert(const int32_t* tokens, size_t len) {
  for (size_t i = 0; i < len; ++i) {
    auto start = tokens + i;
    auto end = start + std::min(len - i, param_.max_trie_depth);

    if (static_cast<size_t>(end - start) > free_node_count_) {
      squeeze(end - start - free_node_count_);
    }

    TrieNode* cursor = root_;
    path_.clear();
    while (start != end) {
      auto token = *start;
      auto iter = cursor->child.find(token);
      if (iter == cursor->child.end()) {
        iter = cursor->child.insert({token, getNode()}).first;
        auto node = iter->second;

        cursor->lru.emplace_front(node);
        global_lru_.emplace_back(node);

        node->token = token;
        node->parent = cursor;
        node->parent_lru_pos = cursor->lru.begin();
        node->global_lru_pos = --global_lru_.end();
        node->freq = 1;
        cursor->sorted_children.insert(node);
      } else {
        auto node = iter->second;
        cursor->sorted_children.erase(node);
        node->freq++;
        cursor->sorted_children.insert(node);
        cursor->lru.splice(cursor->lru.begin(), cursor->lru, node->parent_lru_pos);
      }
      cursor = iter->second;
      path_.emplace_back(cursor);
      ++start;
    }

    for (auto it = path_.rbegin(); it != path_.rend(); ++it) {
      TrieNode* node = *it;
      global_lru_.splice(global_lru_.begin(), global_lru_, node->global_lru_pos);
    }
  }
}

void Trie::squeeze(size_t count) {
  if (!(node_pool_.size() >= free_node_count_ + count)) {
    throw std::runtime_error(
        "Insufficient node size to release required nodes. "
        "available to release: " +
        std::to_string(node_pool_.size() - free_node_count_) + ", required to release: " + std::to_string(count));
  }
  while (count--) {
    auto last = global_lru_.back();
    global_lru_.pop_back();

    if (!last->child.empty()) {
      throw std::runtime_error(
          "The node to be released still has child nodes and cannot be "
          "released. ");
    }

    last->parent->lru.erase(last->parent_lru_pos);
    last->parent->sorted_children.erase(last);
    last->parent->child.erase(last->token);
    retireNode(last);

    node_pool_[free_node_count_++] = last;
  }
}

void Trie::reset() {
  // Epoch bump invalidates all cached MatchState objects, so we do not need to
  // retireNode() on every node individually.
  ++trie_epoch_;
  global_lru_.clear();
  path_.clear();
  node_pool_.clear();
  for (auto& node : nodes_) {
    node_pool_.emplace_back(&node);
  }
  free_node_count_ = node_pool_.size();
  root_ = getNode();
}

const TrieNode* Trie::resolve(const MatchState& state, const NodeRef& ref) const {
  if (ref.ptr == nullptr || state.trie_epoch != trie_epoch_ || ref.ptr->version != ref.version) {
    return nullptr;
  }
  return ref.ptr;
}

bool Trie::validateMatchState_(const MatchState& state) const {
  if (state.trie_epoch != trie_epoch_) {
    return false;
  }
  for (const auto& ref : state.anchors) {
    if (ref.ptr && !resolve(state, ref)) {
      return false;
    }
  }
  return true;
}

void Trie::rebuildMatchState_(const int32_t* context, size_t len, MatchState& state, size_t total_len) const {
  const auto max_match_depth = std::min(len, param_.max_trie_depth);
  state.trie_epoch = trie_epoch_;
  state.processed_total_len = total_len;
  state.anchors.assign(max_match_depth, {});
  for (size_t match_depth = 1; match_depth <= max_match_depth; ++match_depth) {
    auto start = context + len - match_depth;
    auto end = start + match_depth;
    auto cursor = root_;
    while (start != end) {
      auto iter = cursor->child.find(*start);
      if (iter == cursor->child.end()) {
        cursor = nullptr;
        break;
      }
      ++start;
      cursor = iter->second;
    }
    if (cursor != nullptr) {
      state.anchors[match_depth - 1] = capture(cursor);
    }
  }
}

bool Trie::advanceMatchState_(MatchState& state, const int32_t* tokens, size_t len, size_t total_len) const {
  if (!validateMatchState_(state)) {
    return false;
  }

  // Reuse a single buffer across iterations to avoid per-token heap allocation.
  std::vector<NodeRef> next;
  next.reserve(param_.max_trie_depth);

  for (size_t i = 0; i < len; ++i) {
    const auto next_depth = std::min(state.anchors.size() + 1, param_.max_trie_depth);
    next.assign(next_depth, {});

    // Root is never evicted, so we access it directly; the epoch was already
    // validated above.
    if (auto iter = root_->child.find(tokens[i]); iter != root_->child.end()) {
      next[0] = capture(iter->second);
    }

    for (size_t depth = 1; depth < next_depth; ++depth) {
      const auto& prev_ref = state.anchors[depth - 1];
      if (prev_ref.ptr == nullptr) {
        continue;
      }
      const auto prev_node = resolve(state, prev_ref);
      if (prev_node == nullptr) {
        return false;
      }
      if (auto iter = prev_node->child.find(tokens[i]); iter != prev_node->child.end()) {
        next[depth] = capture(iter->second);
      }
    }

    state.anchors.swap(next);
  }

  state.processed_total_len = total_len;
  return true;
}

std::vector<std::pair<const TrieNode*, int32_t>> Trie::getExpandableAnchors_(const MatchState& state) const {
  std::vector<std::pair<const TrieNode*, int32_t>> result;
  result.reserve(state.anchors.size());
  for (size_t depth = state.anchors.size(); depth > 0; --depth) {
    const auto node = resolve(state, state.anchors[depth - 1]);
    if (node != nullptr && !node->child.empty()) {
      result.emplace_back(node, static_cast<int32_t>(depth));
    }
  }
  return result;
}

std::vector<std::pair<const TrieNode*, int32_t>>
Trie::match(const int32_t* context, size_t len, MatchState& state, size_t total_len) const {
  const bool has_forward_progress = total_len >= state.processed_total_len;
  const auto appended_len = has_forward_progress ? total_len - state.processed_total_len : 0;
  const auto expected_prev_depth = std::min(state.processed_total_len, param_.max_trie_depth);
  const bool can_advance = state.trie_epoch == trie_epoch_ && has_forward_progress && appended_len <= len &&
                           state.anchors.size() == expected_prev_depth;

  if (can_advance && advanceMatchState_(state, context + len - appended_len, appended_len, total_len)) {
    return getExpandableAnchors_(state);
  }

  rebuildMatchState_(context, len, state, total_len);
  return getExpandableAnchors_(state);
}

Result Trie::buildRecency(
    const int32_t* context,
    size_t len,
    int32_t last_token,
    size_t draft_token_num,
    const Param& param,
    MatchState& state,
    size_t total_len) const {
  auto anchors = match(context, len, state, total_len);
  const auto max_match_depth = std::max<int32_t>(1, static_cast<int32_t>(param.max_trie_depth - 1));
  double bfs_breadth_scale = double(param.max_bfs_breadth - param.min_bfs_breadth) / max_match_depth;

  std::vector<Node> tree(draft_token_num + 1);
  int root = 0;
  int cursor = 1;

  for (auto [node, depth] : anchors) {
    std::queue<std::tuple<int32_t, double, const TrieNode*>> queue;
    queue.push({root, (max_match_depth - depth) * bfs_breadth_scale + param.min_bfs_breadth, node});
    while (queue.size() && cursor <= static_cast<int>(draft_token_num)) {
      auto front = queue.front();
      queue.pop();

      auto parent = std::get<0>(front);
      auto cur_breadth = std::get<1>(front);
      auto iter = std::get<2>(front)->lru.begin();

      auto breadth = std::max(1, int32_t(cur_breadth));
      for (int i = 0;
           i < breadth && iter != std::get<2>(front)->lru.end() && cursor <= static_cast<int>(draft_token_num);
           ++i, ++iter) {
        auto token = (*iter)->token;
        auto pos = -1;
        if (auto tit = tree[parent].next.find(token); tit != tree[parent].next.end()) {
          pos = tit->second;
        } else {
          pos = tree[parent].next.insert(std::make_pair(token, cursor++)).first->second;
        }
        queue.emplace(pos, cur_breadth - bfs_breadth_scale, *iter);
      }
    }
  }

  return fillResult(last_token, draft_token_num + 1, tree, root);
}

Result Trie::buildFrequency(
    const int32_t* context,
    size_t len,
    int32_t last_token,
    size_t draft_token_num,
    const Param& param,
    MatchState& state,
    size_t total_len) const {
  auto anchors = match(context, len, state, total_len);
  struct CompareByLastDouble {
    bool operator()(
        const std::tuple<double, const TrieNode*, double>& a,
        const std::tuple<double, const TrieNode*, double>& b) const {
      return std::get<2>(a) < std::get<2>(b);
    }
  };

  std::priority_queue<
      std::tuple<double, const TrieNode*, double>,
      std::vector<std::tuple<double, const TrieNode*, double>>,
      CompareByLastDouble>
      heap;

  std::vector<Node> tree(draft_token_num + 1);

  int root = 0;
  int cursor = 1;
  int top_k = param.max_bfs_breadth;

  auto addToHeap = [&heap, &top_k](int parent, const TrieNode* trie_node, double prob) -> void {
    double sum_freq = 0.0;
    int count = 0;
    std::list<std::pair<TrieNode*, int32_t>> topk_children;
    for (auto* child : trie_node->sorted_children) {
      sum_freq += static_cast<double>(child->freq);
      topk_children.emplace_back(child, child->freq);
      if (++count >= top_k) break;
    }
    if (sum_freq <= 0) sum_freq = 1.0;
    for (const auto& [child, freq] : topk_children) {
      double norm_freq = static_cast<double>(freq) / sum_freq * prob;
      heap.emplace(parent, child, norm_freq);
    }
  };

  for (auto [node, _] : anchors) {
    addToHeap(root, node, 1.0);

    while (!heap.empty() && cursor <= static_cast<int>(draft_token_num)) {
      auto [parent, trie_node, prob] = heap.top();
      heap.pop();
      auto token = trie_node->token;
      int pos = -1;
      auto tit = tree[parent].next.find(token);
      if (tit != tree[parent].next.end()) {
        pos = tit->second;
      } else {
        pos = cursor++;
        tree[parent].next[token] = pos;
      }
      addToHeap(pos, trie_node, prob);
    }
  }

  return fillResult(last_token, draft_token_num + 1, tree, root);
}

std::vector<int32_t> Trie::getRootCandidatesRecency(
    const int32_t* context, size_t len, size_t max_candidates, const Param& param, MatchState& state, size_t total_len)
    const {
  std::vector<int32_t> candidates;
  if (max_candidates == 0) {
    return candidates;
  }

  auto anchors = match(context, len, state, total_len);
  candidates.reserve(max_candidates);
  std::unordered_set<int32_t> seen_tokens;
  std::queue<const TrieNode*> fallback_queue;

  auto add_candidate = [&candidates, &seen_tokens, max_candidates](int32_t token) -> bool {
    if (seen_tokens.insert(token).second) {
      candidates.emplace_back(token);
    }
    return candidates.size() >= max_candidates;
  };

  for (auto [node, _] : anchors) {
    for (auto iter = node->lru.begin(); iter != node->lru.end(); ++iter) {
      const auto child = *iter;
      if (add_candidate(child->token)) {
        return candidates;
      }
      fallback_queue.emplace(child);
    }
  }

  while (!fallback_queue.empty() && candidates.size() < max_candidates) {
    const auto node = fallback_queue.front();
    fallback_queue.pop();

    size_t scanned = 0;
    for (auto iter = node->lru.begin();
         iter != node->lru.end() && scanned < param.max_bfs_breadth && candidates.size() < max_candidates;
         ++iter, ++scanned) {
      const auto child = *iter;
      add_candidate(child->token);
      fallback_queue.emplace(child);
    }
  }

  return candidates;
}

std::vector<int32_t> Trie::getRootCandidatesFrequency(
    const int32_t* context, size_t len, size_t max_candidates, const Param& param, MatchState& state, size_t total_len)
    const {
  std::vector<int32_t> candidates;
  if (max_candidates == 0) {
    return candidates;
  }

  auto anchors = match(context, len, state, total_len);
  candidates.reserve(max_candidates);
  std::unordered_set<int32_t> seen_tokens;
  std::queue<const TrieNode*> fallback_queue;

  auto add_candidate = [&candidates, &seen_tokens, max_candidates](int32_t token) -> bool {
    if (seen_tokens.insert(token).second) {
      candidates.emplace_back(token);
    }
    return candidates.size() >= max_candidates;
  };

  for (auto [node, _] : anchors) {
    for (auto* child : node->sorted_children) {
      if (add_candidate(child->token)) {
        return candidates;
      }
      fallback_queue.emplace(child);
    }
  }

  while (!fallback_queue.empty() && candidates.size() < max_candidates) {
    const auto node = fallback_queue.front();
    fallback_queue.pop();

    size_t scanned = 0;
    for (auto* child : node->sorted_children) {
      if (scanned++ >= param.max_bfs_breadth || candidates.size() >= max_candidates) {
        break;
      }
      add_candidate(child->token);
      fallback_queue.emplace(child);
    }
  }

  return candidates;
}

}  // namespace ngram

}  // namespace sglang
