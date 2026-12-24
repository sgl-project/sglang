#pragma once

#include "param.h"
#include "result.h"
#include "suffix_automaton.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <tuple>
#include <utility>
#include <vector>

namespace sglang {

namespace ngram {

// Compact per-request prompt index using flat head-inserted 4-gram and 2-gram
// chained hash tables over the request's own token buffer.
//
// Memory is ~5 * N int32s (~20 bytes/token, ~4.4 MB for 221K tokens); build is
// a single linear O(N) pass (~1-2 ms for 221K tokens); head-insertion keeps
// bucket chains ordered from most recent to oldest position.
class PromptIndex {
 public:
  static constexpr size_t kMaxProbes4 = 128;
  static constexpr size_t kMaxProbes2 = 64;
  static constexpr size_t kMaxBucketShift = 20;  // 1M buckets (~4 MB cap)

  PromptIndex() = default;

  explicit PromptIndex(std::vector<int32_t> tokens) : tokens_(std::move(tokens)) {
    const size_t n = tokens_.size();
    if (n < 2) {
      return;
    }
    const size_t num_buckets = nextPow2Capped_(n);
    mask_ = num_buckets - 1;
    head2_.assign(num_buckets, -1);
    next2_.assign(n, -1);
    // Index positions i in [1, n - 2] that have at least one continuation at i + 1.
    for (size_t i = 1; i + 1 < n; ++i) {
      const size_t b = hash2_(tokens_[i - 1], tokens_[i]) & mask_;
      next2_[i] = head2_[b];
      head2_[b] = static_cast<int32_t>(i);
    }
    if (n >= 5) {
      head4_.assign(num_buckets, -1);
      next4_.assign(n, -1);
      for (size_t i = 3; i + 1 < n; ++i) {
        const size_t b = hash4_(tokens_[i - 3], tokens_[i - 2], tokens_[i - 1], tokens_[i]) & mask_;
        next4_[i] = head4_[b];
        head4_[b] = static_cast<int32_t>(i);
      }
    }
  }

  size_t tokenCount() const {
    return tokens_.size();
  }

  // Matches context[0..len-1] against this request's prompt and builds a draft
  // tree of up to draft_token_num nodes (excluding root). Returns {result, best_depth}.
  struct PromptMatchResult {
    Result result;
    int32_t best_len = 0;
    size_t filled = 0;
  };

  PromptMatchResult matchAndBuild(
      const int32_t* context,
      size_t len,
      int32_t last_token,
      size_t draft_token_num,
      const Param& param) const {
    const size_t n = tokens_.size();
    if (n < 2 || len < 2 || draft_token_num == 0) {
      return {{}, 0, 0};
    }

    struct Candidate {
      int32_t match_len;
      int32_t pos;
    };
    std::vector<Candidate> candidates;
    int32_t best_len = 0;

    // 1. Try 4-gram index first for fast, high-specificity matching.
    if (len >= 4 && !head4_.empty()) {
      const int32_t t0 = context[len - 4];
      const int32_t t1 = context[len - 3];
      const int32_t t2 = context[len - 2];
      const int32_t t3 = context[len - 1];
      const size_t b = hash4_(t0, t1, t2, t3) & mask_;
      size_t probes = 0;
      for (int32_t p = head4_[b]; p >= 3 && probes < kMaxProbes4; p = next4_[p], ++probes) {
        if (tokens_[p] != t3 || tokens_[p - 1] != t2 || tokens_[p - 2] != t1 || tokens_[p - 3] != t0) {
          continue;
        }
        size_t m = 4;
        const size_t max_m = std::min(len, static_cast<size_t>(p) + 1);
        while (m < max_m && tokens_[p - m] == context[len - 1 - m]) {
          ++m;
        }
        const int32_t ml = static_cast<int32_t>(m);
        if (ml >= best_len) {
          if (ml > best_len) {
            best_len = ml;
          }
          candidates.push_back({ml, p});
        }
      }
    }

    // 2. Fall back to 2-gram index if no 4-gram matched.
    if (candidates.empty() && !head2_.empty()) {
      const int32_t t2 = context[len - 2];
      const int32_t t3 = context[len - 1];
      const size_t b = hash2_(t2, t3) & mask_;
      size_t probes = 0;
      for (int32_t p = head2_[b]; p >= 1 && probes < kMaxProbes2; p = next2_[p], ++probes) {
        if (tokens_[p] != t3 || tokens_[p - 1] != t2) {
          continue;
        }
        int32_t ml = 2;
        if (len >= 3 && p >= 2 && tokens_[p - 2] == context[len - 3]) {
          ml = 3;
        }
        if (ml >= best_len) {
          if (ml > best_len) {
            best_len = ml;
          }
          candidates.push_back({ml, p});
        }
      }
    }

    if (candidates.empty()) {
      return {{}, 0, 0};
    }

    // Sort by (match_len DESC, pos DESC) so deepest & most-recent matches come first.
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
      return std::tie(a.match_len, a.pos) > std::tie(b.match_len, b.pos);
    });

    const int32_t max_match_depth = std::max<int32_t>(1, static_cast<int32_t>(param.max_trie_depth - 1));
    const double bfs_breadth_scale =
        static_cast<double>(param.max_bfs_breadth - param.min_bfs_breadth) / max_match_depth;
    const int32_t capped_depth = std::min(best_len, max_match_depth);
    const int32_t root_breadth = std::max<int32_t>(
        1,
        static_cast<int32_t>((max_match_depth - capped_depth) * bfs_breadth_scale + param.min_bfs_breadth));

    std::vector<Node> tree(draft_token_num + 1);
    const int root = 0;
    int cursor = 1;

    // Group active continuation streams at root (up to root_breadth distinct
    // first tokens among best-length matches), then expand level-by-level.
    // When root_breadth == 1 or only one continuation exists, this emits a
    // full linear chain of up to draft_token_num tokens from the best match.
    struct Stream {
      int parent;
      size_t next_idx;
    };
    std::vector<Stream> frontier;
    frontier.reserve(static_cast<size_t>(root_breadth));

    // Seed up to root_breadth streams from best_len candidates first, then
    // shorter candidates only if needed to fill remaining budget.
    auto seedStreams = [&](bool best_only) {
      for (const auto& c : candidates) {
        if (cursor > static_cast<int>(draft_token_num)) {
          break;
        }
        if (best_only && c.match_len < best_len) {
          break;
        }
        if (!best_only && c.match_len >= best_len) {
          continue;
        }
        const size_t nxt = static_cast<size_t>(c.pos) + 1;
        if (nxt >= n) {
          continue;
        }
        const int32_t tok = tokens_[nxt];
        if (tok == SuffixAutomaton::kSeparatorToken) {
          continue;
        }
        if (tree[root].next.find(tok) != tree[root].next.end()) {
          continue;
        }
        if (best_only && static_cast<int32_t>(frontier.size()) >= root_breadth) {
          break;
        }
        int node_id = tree[root].next.insert({tok, cursor++}).first->second;
        frontier.push_back({node_id, nxt + 1});
      }
    };

    seedStreams(true);
    // Expand frontier level-by-level (round-robin across selected continuations).
    while (!frontier.empty() && cursor <= static_cast<int>(draft_token_num)) {
      std::vector<Stream> next_frontier;
      next_frontier.reserve(frontier.size());
      for (const auto& s : frontier) {
        if (cursor > static_cast<int>(draft_token_num)) {
          break;
        }
        if (s.next_idx >= n) {
          continue;
        }
        const int32_t tok = tokens_[s.next_idx];
        if (tok == SuffixAutomaton::kSeparatorToken) {
          continue;
        }
        int child_id = -1;
        if (auto it = tree[s.parent].next.find(tok); it != tree[s.parent].next.end()) {
          child_id = it->second;
        } else {
          child_id = tree[s.parent].next.insert({tok, cursor++}).first->second;
        }
        next_frontier.push_back({child_id, s.next_idx + 1});
      }
      frontier.swap(next_frontier);
    }

    // If budget remains (e.g. best match hit end-of-prompt), fill from remaining candidates.
    if (cursor <= static_cast<int>(draft_token_num)) {
      for (const auto& c : candidates) {
        if (cursor > static_cast<int>(draft_token_num)) {
          break;
        }
        int parent = root;
        for (size_t idx = static_cast<size_t>(c.pos) + 1;
             idx < n && cursor <= static_cast<int>(draft_token_num);
             ++idx) {
          const int32_t tok = tokens_[idx];
          if (tok == SuffixAutomaton::kSeparatorToken) {
            break;
          }
          if (auto it = tree[parent].next.find(tok); it != tree[parent].next.end()) {
            parent = it->second;
          } else {
            parent = tree[parent].next.insert({tok, cursor++}).first->second;
          }
        }
      }
    }

    return {fillResult(last_token, static_cast<int>(draft_token_num + 1), tree, root), best_len, static_cast<size_t>(cursor - 1)};
  }

 private:
  static size_t nextPow2Capped_(size_t n) {
    size_t p = 1024;
    const size_t cap = size_t{1} << kMaxBucketShift;
    while (p < n && p < cap) {
      p <<= 1;
    }
    return p;
  }

  static inline uint64_t hash2_(int32_t a, int32_t b) {
    uint64_t h = static_cast<uint32_t>(a);
    h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint32_t>(b);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    return h;
  }

  static inline uint64_t hash4_(int32_t a, int32_t b, int32_t c, int32_t d) {
    uint64_t h = static_cast<uint32_t>(a);
    h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint32_t>(b);
    h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint32_t>(c);
    h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint32_t>(d);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    return h;
  }

  std::vector<int32_t> tokens_;
  size_t mask_ = 0;
  std::vector<int32_t> head2_;
  std::vector<int32_t> next2_;
  std::vector<int32_t> head4_;
  std::vector<int32_t> next4_;
};

}  // namespace ngram

}  // namespace sglang
