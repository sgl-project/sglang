#include "ngram.h"

#include "trie.h"
#include <stdexcept>
#include <string>

namespace sglang {

namespace ngram {

Ngram::Ngram(size_t capacity, const Param& param) : param_(param) {
  if (!(param_.max_trie_depth > 1)) {
    throw std::runtime_error(
        "param_.max_trie_depth must be greater than 1, current value: " + std::to_string(param_.max_trie_depth));
  }
  if (!(param_.min_bfs_breadth > 0)) {
    throw std::runtime_error(
        "min_bfs_breadth must be greater than 0, current value: " + std::to_string(param_.min_bfs_breadth));
  }
  if (!(param_.min_bfs_breadth <= param_.max_bfs_breadth)) {
    throw std::runtime_error(
        "min_bfs_breadth must be less than or equal to max_bfs_breadth, "
        "current min_bfs_breadth: " +
        std::to_string(param_.min_bfs_breadth) + ", max_bfs_breadth: " + std::to_string(param_.max_bfs_breadth));
  }
  if (!(param_.draft_token_num > 0)) {
    throw std::runtime_error(
        "draft_token_num must be greater than 0, current value: " + std::to_string(param_.draft_token_num));
  }

  trie_ = std::make_unique<Trie>(capacity, param_);

  insert_worker_ = std::thread(&Ngram::insertWorker, this);
}

Ngram::~Ngram() {
  insert_queue_.close();
  if (insert_worker_.joinable()) {
    insert_worker_.join();
  }
}

void Ngram::synchronize() const {
  std::unique_lock<std::mutex> lock(mutex_);
  sync_cv_.wait(lock, [this] { return pending_count_ == 0; });
}

void Ngram::asyncInsert(std::vector<std::vector<int32_t>>&& tokens) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_count_ += tokens.size();
  }
  for (auto&& token : tokens) {
    insert_queue_.enqueue(std::move(token));
  }
}

// NOTE: staging operations (start/append/finish) are called from a background
// thread during async corpus loading. They do NOT hold mutex_ because
// staging_sam_ is disjoint from sams_ / trie_. Only finishExternalCorpusLoad
// briefly acquires mutex_ when moving the completed SAM into sams_.
void Ngram::startExternalCorpusLoad() {
  if (staging_sam_) {
    throw std::runtime_error("startExternalCorpusLoad called while another load is in progress");
  }
  staging_sam_ = std::make_unique<SuffixAutomaton>();
}

void Ngram::appendExternalCorpusTokens(const std::vector<int32_t>& tokens) {
  if (!staging_sam_) {
    throw std::runtime_error("appendExternalCorpusTokens called without startExternalCorpusLoad");
  }
  staging_sam_->appendTokens(tokens);
}

void Ngram::finishExternalCorpusLoad(const std::string& corpus_id) {
  if (!staging_sam_) {
    throw std::runtime_error("finishExternalCorpusLoad called without startExternalCorpusLoad");
  }
  staging_sam_->finalize();
  if (staging_sam_->empty()) {
    staging_sam_.reset();
    throw std::runtime_error("External corpus is empty — no tokens were loaded.");
  }
  // Only lock briefly to install the completed SAM.
  std::unique_lock<std::mutex> lock(mutex_);
  if (sams_.find(corpus_id) != sams_.end()) {
    throw std::runtime_error(
        "External corpus '" + corpus_id + "' already exists. Remove it before adding a new corpus with the same id.");
  }
  sams_.emplace(corpus_id, std::move(staging_sam_));
}

void Ngram::removeExternalCorpus(const std::string& corpus_id) {
  std::unique_lock<std::mutex> lock(mutex_);
  sams_.erase(corpus_id);
}

void Ngram::resetStagingSam() {
  // staging_sam_ is only accessed from the loading thread — no lock needed.
  staging_sam_.reset();
}

void Ngram::clearExternalCorpus() {
  std::unique_lock<std::mutex> lock(mutex_);
  sams_.clear();
  staging_sam_.reset();
}

std::vector<std::pair<std::string, int64_t>> Ngram::listExternalCorpora() const {
  std::unique_lock<std::mutex> lock(mutex_);
  std::vector<std::pair<std::string, int64_t>> entries;
  entries.reserve(sams_.size());
  for (const auto& [id, sam] : sams_) {
    entries.emplace_back(id, sam->tokenCount());
  }
  return entries;
}

void Ngram::insertWorker() {
  for (;;) {
    std::vector<int32_t> data;
    if (!insert_queue_.dequeue(data)) {
      break;
    }
    std::unique_lock<std::mutex> lock(mutex_);
    trie_->insert(data.data(), data.size());
    --pending_count_;
    lock.unlock();
    sync_cv_.notify_all();
  }
}

Result Ngram::batchMatch(
    const std::vector<int64_t>& state_ids,
    const std::vector<std::vector<int32_t>>& tokens,
    const std::vector<size_t>& total_lens) {
  if (state_ids.size() != tokens.size() || state_ids.size() != total_lens.size()) {
    throw std::runtime_error("batchMatch expects state_ids, tokens, and total_lens to match in size");
  }

  std::unique_lock<std::mutex> lock(mutex_);

  using TrieResultBuildFn = Result (Trie::*)(
      const int32_t*, size_t, int32_t, size_t, const Param&, MatchState&, size_t, int32_t*, size_t*) const;
  using SamResultBuildFn = Result (SuffixAutomaton::*)(const int32_t*, size_t, int32_t, size_t, const Param&) const;
  TrieResultBuildFn trie_result_build_fn;
  SamResultBuildFn sam_result_build_fn;
  if (param_.match_type == "BFS") {
    trie_result_build_fn = &Trie::buildRecency;
    sam_result_build_fn = &SuffixAutomaton::buildRecency;
  } else if (param_.match_type == "PROB") {
    trie_result_build_fn = &Trie::buildFrequency;
    sam_result_build_fn = &SuffixAutomaton::buildFrequency;
  } else {
    throw std::runtime_error("Unknown match_type: '" + param_.match_type + "'. Must be 'BFS' or 'PROB'.");
  }

  // All budget values are loop-invariant (mutex_ held, sams_ won't change).
  const size_t num_sams = sams_.size();
  const size_t total_draft_token_num = param_.draft_token_num - 1;
  const size_t total_sam_budget =
      num_sams > 0 ? std::min(param_.external_sam_budget, total_draft_token_num) : size_t{0};
  const size_t per_sam_budget = num_sams > 0 ? total_sam_budget / num_sams : size_t{0};
  const size_t trie_budget = total_draft_token_num - (per_sam_budget * num_sams);

  Result merged;
  for (size_t i = 0; i < state_ids.size(); ++i) {
    const auto& suffix = tokens[i];
    if (suffix.empty()) {
      throw std::runtime_error("batchMatch received an empty token tail");
    }

    auto& state = match_state_[state_ids[i]];
    const size_t local_budget = (total_sam_budget == 0 || per_sam_budget == 0) ? total_draft_token_num : trie_budget;

    int32_t trie_depth = 0;
    size_t trie_filled = 0;
    auto combined = (trie_.get()->*trie_result_build_fn)(
        suffix.data(),
        suffix.size(),
        suffix.back(),
        local_budget,
        param_,
        state,
        total_lens[i],
        &trie_depth,
        &trie_filled);

    if (auto pit = prompt_indices_.find(state_ids[i]); pit != prompt_indices_.end() && local_budget > 0) {
      prompt_index_lru_.splice(prompt_index_lru_.begin(), prompt_index_lru_, pit->second.lru_it);
      auto pmatch = pit->second.index.matchAndBuild(
          suffix.data(), suffix.size(), suffix.back(), local_budget, param_);
      if (pmatch.best_len > trie_depth) {
        if (pmatch.filled >= local_budget || trie_filled == 0) {
          combined = std::move(pmatch.result);
        } else {
          combined = combineRootResults_(
              suffix.back(), static_cast<int>(local_budget + 1), pmatch.result, combined);
        }
      } else if (pmatch.best_len > 0 && trie_filled < local_budget) {
        combined = combineRootResults_(
            suffix.back(), static_cast<int>(local_budget + 1), combined, pmatch.result);
      }
    }

    if (total_sam_budget == 0 || per_sam_budget == 0) {
      merged.token.insert(merged.token.end(), combined.token.begin(), combined.token.end());
      merged.mask.insert(merged.mask.end(), combined.mask.begin(), combined.mask.end());
      continue;
    }

    for (const auto& [_, sam] : sams_) {
      auto sam_res =
          (sam.get()->*sam_result_build_fn)(suffix.data(), suffix.size(), suffix.back(), per_sam_budget, param_);
      combined = combineRootResults_(suffix.back(), static_cast<int>(total_draft_token_num + 1), combined, sam_res);
    }

    merged.token.insert(merged.token.end(), combined.token.begin(), combined.token.end());
    merged.mask.insert(merged.mask.end(), combined.mask.begin(), combined.mask.end());
  }
  return merged;
}

void Ngram::setPromptIndexMaxTotalTokens(size_t max_tokens) {
  std::unique_lock<std::mutex> lock(mutex_);
  prompt_index_max_total_tokens_ = max_tokens;
  while (prompt_index_total_tokens_ > prompt_index_max_total_tokens_ && !prompt_index_lru_.empty()) {
    const int64_t victim = prompt_index_lru_.back();
    prompt_index_lru_.pop_back();
    if (auto it = prompt_indices_.find(victim); it != prompt_indices_.end()) {
      prompt_index_total_tokens_ -= it->second.index.tokenCount();
      prompt_indices_.erase(it);
    }
  }
}

size_t Ngram::promptIndexTotalTokens() const {
  std::unique_lock<std::mutex> lock(mutex_);
  return prompt_index_total_tokens_;
}

void Ngram::setRequestPrompt(int64_t state_id, std::vector<int32_t> tokens) {
  std::unique_lock<std::mutex> lock(mutex_);
  if (auto it = prompt_indices_.find(state_id); it != prompt_indices_.end()) {
    prompt_index_total_tokens_ -= it->second.index.tokenCount();
    prompt_index_lru_.erase(it->second.lru_it);
    prompt_indices_.erase(it);
  }
  if (tokens.size() < 2 || prompt_index_max_total_tokens_ < 2) {
    return;
  }
  const size_t req_cap = std::min(kDefaultPromptIndexMaxReqTokens, prompt_index_max_total_tokens_);
  if (tokens.size() > req_cap) {
    // Keep both prompt head (e.g. target file at prompt start) and tail.
    const size_t head_len = req_cap / 2;
    const size_t tail_len = req_cap - head_len - 1;
    std::vector<int32_t> bounded;
    bounded.reserve(req_cap);
    bounded.insert(bounded.end(), tokens.begin(), tokens.begin() + head_len);
    bounded.push_back(SuffixAutomaton::kSeparatorToken);
    bounded.insert(bounded.end(), tokens.end() - tail_len, tokens.end());
    tokens = std::move(bounded);
  }
  const size_t tok_count = tokens.size();
  // Build index outside or inside lock? Build PromptIndex before mutating map;
  // unlock during O(N) hash build so concurrent match/insert calls aren't stalled.
  lock.unlock();
  PromptIndex idx(std::move(tokens));
  lock.lock();
  // Re-check in case another call updated the same state_id while unlocked.
  if (auto it = prompt_indices_.find(state_id); it != prompt_indices_.end()) {
    prompt_index_total_tokens_ -= it->second.index.tokenCount();
    prompt_index_lru_.erase(it->second.lru_it);
    prompt_indices_.erase(it);
  }
  if (tok_count > prompt_index_max_total_tokens_) {
    return;
  }
  while (prompt_index_total_tokens_ + tok_count > prompt_index_max_total_tokens_ && !prompt_index_lru_.empty()) {
    const int64_t victim = prompt_index_lru_.back();
    prompt_index_lru_.pop_back();
    if (auto vit = prompt_indices_.find(victim); vit != prompt_indices_.end()) {
      prompt_index_total_tokens_ -= vit->second.index.tokenCount();
      prompt_indices_.erase(vit);
    }
  }
  prompt_index_lru_.push_front(state_id);
  prompt_indices_.emplace(state_id, PromptEntry{std::move(idx), prompt_index_lru_.begin()});
  prompt_index_total_tokens_ += tok_count;
}

void Ngram::eraseMatchState(const std::vector<int64_t>& state_ids) {
  std::unique_lock<std::mutex> lock(mutex_);
  for (const auto& sid : state_ids) {
    match_state_.erase(sid);
    if (auto it = prompt_indices_.find(sid); it != prompt_indices_.end()) {
      prompt_index_total_tokens_ -= it->second.index.tokenCount();
      prompt_index_lru_.erase(it->second.lru_it);
      prompt_indices_.erase(it);
    }
  }
}

}  // namespace ngram

}  // namespace sglang
