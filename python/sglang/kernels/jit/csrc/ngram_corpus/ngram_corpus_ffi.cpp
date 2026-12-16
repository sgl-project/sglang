#pragma once

#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>

#include <tvm/ffi/reflection/registry.h>

#include "ngram.h"
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace sglang {

// Upper bound ensuring draft_token_num * draft_token_num fits within int32/size_t
// without overflow (floor(sqrt(INT32_MAX)) == 46340).
constexpr int64_t kMaxDraftTokenNum = 46340;

struct NgramCorpusObj : public tvm::ffi::Object {
 public:
  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("sgl.NgramCorpus", NgramCorpusObj, tvm::ffi::Object);
  static constexpr bool _type_mutable = true;

  NgramCorpusObj(
      int64_t capacity,
      int64_t max_trie_depth,
      int64_t min_bfs_breadth,
      int64_t max_bfs_breadth,
      int64_t draft_token_num,
      int64_t match_type,
      int64_t external_sam_budget,
      int64_t external_corpus_max_tokens) {
    if (draft_token_num <= 0 || draft_token_num > kMaxDraftTokenNum) {
      throw std::runtime_error(
          "draft_token_num must be in [1, " + std::to_string(kMaxDraftTokenNum) +
          "], current value: " + std::to_string(draft_token_num));
    }
    ngram::Param param;
    param.max_trie_depth = static_cast<size_t>(max_trie_depth);
    param.min_bfs_breadth = static_cast<size_t>(min_bfs_breadth);
    param.max_bfs_breadth = static_cast<size_t>(max_bfs_breadth);
    param.draft_token_num = static_cast<size_t>(draft_token_num);
    param.match_type = (match_type == 0) ? "BFS" : "PROB";
    param.external_sam_budget = static_cast<size_t>(external_sam_budget);
    param.external_corpus_max_tokens = static_cast<size_t>(external_corpus_max_tokens);
    ngram_ = std::make_unique<ngram::Ngram>(static_cast<size_t>(capacity), param);
  }

  void async_insert(const tvm::ffi::TensorView tokens_flat, const tvm::ffi::TensorView offsets) {
    auto* data = static_cast<const int32_t*>(tokens_flat.data_ptr());
    auto* offs = static_cast<const int64_t*>(offsets.data_ptr());
    int64_t batch_size = offsets.size(0) - 1;

    std::vector<std::vector<int32_t>> tokens(batch_size);
    for (int64_t i = 0; i < batch_size; ++i) {
      tokens[i].assign(data + offs[i], data + offs[i + 1]);
    }
    ngram_->asyncInsert(std::move(tokens));
  }

  void update_draft_token_num(int64_t draft_token_num) {
    if (draft_token_num <= 0 || draft_token_num > kMaxDraftTokenNum) {
      throw std::runtime_error(
          "draft_token_num must be in [1, " + std::to_string(kMaxDraftTokenNum) +
          "], current value: " + std::to_string(draft_token_num));
    }
    ngram_->setDraftTokenNum(static_cast<size_t>(draft_token_num));
  }

  void batch_match_stateful(
      const tvm::ffi::TensorView state_ids_tv,
      const tvm::ffi::TensorView tokens_flat,
      const tvm::ffi::TensorView offsets,
      const tvm::ffi::TensorView total_lens_tv,
      const tvm::ffi::TensorView out_tokens,
      const tvm::ffi::TensorView out_mask) {
    batch_match_stateful_impl_(state_ids_tv, tokens_flat, offsets, total_lens_tv, out_tokens, out_mask, std::nullopt);
  }

  void batch_match_stateful_with_draft_num(
      const tvm::ffi::TensorView state_ids_tv,
      const tvm::ffi::TensorView tokens_flat,
      const tvm::ffi::TensorView offsets,
      const tvm::ffi::TensorView total_lens_tv,
      const tvm::ffi::TensorView out_tokens,
      const tvm::ffi::TensorView out_mask,
      int64_t draft_token_num) {
    if (draft_token_num <= 0 || draft_token_num > kMaxDraftTokenNum) {
      throw std::runtime_error(
          "draft_token_num must be in [1, " + std::to_string(kMaxDraftTokenNum) +
          "], current value: " + std::to_string(draft_token_num));
    }
    batch_match_stateful_impl_(
        state_ids_tv,
        tokens_flat,
        offsets,
        total_lens_tv,
        out_tokens,
        out_mask,
        static_cast<size_t>(draft_token_num));
  }

  void erase_match_state(const tvm::ffi::TensorView state_ids_tv) {
    auto* sid = static_cast<const int64_t*>(state_ids_tv.data_ptr());
    int64_t n = state_ids_tv.size(0);
    std::vector<int64_t> state_ids(sid, sid + n);
    ngram_->eraseMatchState(state_ids);
  }

  void start_external_corpus_load() {
    ngram_->startExternalCorpusLoad();
  }

  void append_external_corpus_tokens(const tvm::ffi::TensorView tokens_tv) {
    auto* data = static_cast<const int32_t*>(tokens_tv.data_ptr());
    int64_t n = tokens_tv.size(0);
    std::vector<int32_t> tokens(data, data + n);
    ngram_->appendExternalCorpusTokens(tokens);
  }

  void finish_external_corpus_load(const std::string& corpus_id) {
    ngram_->finishExternalCorpusLoad(corpus_id);
  }

  void remove_external_corpus(const std::string& corpus_id) {
    ngram_->removeExternalCorpus(corpus_id);
  }

  void cancel_external_corpus_load() {
    ngram_->resetStagingSam();
  }

  void clear_external_corpus() {
    ngram_->clearExternalCorpus();
  }

  std::string list_external_corpora() {
    auto entries = ngram_->listExternalCorpora();
    std::string result;
    for (size_t i = 0; i < entries.size(); ++i) {
      if (i > 0) result += "\n";
      result += entries[i].first + "\t" + std::to_string(entries[i].second);
    }
    return result;
  }

  void synchronize() {
    ngram_->synchronize();
  }

  void reset() {
    ngram_->reset();
  }

 private:
  void batch_match_stateful_impl_(
      const tvm::ffi::TensorView& state_ids_tv,
      const tvm::ffi::TensorView& tokens_flat,
      const tvm::ffi::TensorView& offsets,
      const tvm::ffi::TensorView& total_lens_tv,
      const tvm::ffi::TensorView& out_tokens,
      const tvm::ffi::TensorView& out_mask,
      std::optional<size_t> draft_token_num) {
    if (offsets.size(0) < 1) {
      throw std::runtime_error("offsets must contain at least one element");
    }
    auto* sid = static_cast<const int64_t*>(state_ids_tv.data_ptr());
    auto* data = static_cast<const int32_t*>(tokens_flat.data_ptr());
    auto* offs = static_cast<const int64_t*>(offsets.data_ptr());
    auto* tlens = static_cast<const int64_t*>(total_lens_tv.data_ptr());
    int64_t batch_size = offsets.size(0) - 1;
    if (state_ids_tv.size(0) != batch_size || total_lens_tv.size(0) != batch_size) {
      throw std::runtime_error("batch_match_stateful expects state_ids, tokens, and total_lens to match in size");
    }

    std::vector<int64_t> state_ids(sid, sid + batch_size);
    std::vector<std::vector<int32_t>> tokens(batch_size);
    std::vector<size_t> total_lens(batch_size);
    for (int64_t i = 0; i < batch_size; ++i) {
      tokens[i].assign(data + offs[i], data + offs[i + 1]);
      total_lens[i] = static_cast<size_t>(tlens[i]);
    }

    auto result = ngram_->batchMatch(state_ids, tokens, total_lens, draft_token_num);
    write_result_(result, out_tokens, out_mask);
  }

  void write_result_(
      const ngram::Result& result, const tvm::ffi::TensorView& out_tokens, const tvm::ffi::TensorView& out_mask) {
    auto* out_tok = static_cast<int32_t*>(out_tokens.data_ptr());
    auto* out_msk = static_cast<uint8_t*>(out_mask.data_ptr());
    if (result.token.size() > static_cast<size_t>(out_tokens.size(0))) {
      throw std::runtime_error(
          "out_tokens buffer too small: " + std::to_string(out_tokens.size(0)) + " < " +
          std::to_string(result.token.size()));
    }
    if (result.mask.size() > static_cast<size_t>(out_mask.size(0))) {
      throw std::runtime_error(
          "out_mask buffer too small: " + std::to_string(out_mask.size(0)) + " < " +
          std::to_string(result.mask.size()));
    }
    if (!result.token.empty()) {
      std::memcpy(out_tok, result.token.data(), result.token.size() * sizeof(int32_t));
    }
    if (!result.mask.empty()) {
      std::memcpy(out_msk, result.mask.data(), result.mask.size() * sizeof(uint8_t));
    }
  }

  std::unique_ptr<ngram::Ngram> ngram_;
};

void register_ngram_corpus() {
  namespace refl = tvm::ffi::reflection;
  refl::ObjectDef<NgramCorpusObj>()
      .def(refl::init<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>(), "__init__")
      .def("async_insert", &NgramCorpusObj::async_insert)
      .def("update_draft_token_num", &NgramCorpusObj::update_draft_token_num)
      .def("batch_match_stateful", &NgramCorpusObj::batch_match_stateful)
      .def("batch_match_stateful_with_draft_num", &NgramCorpusObj::batch_match_stateful_with_draft_num)
      .def("erase_match_state", &NgramCorpusObj::erase_match_state)
      .def("start_external_corpus_load", &NgramCorpusObj::start_external_corpus_load)
      .def("append_external_corpus_tokens", &NgramCorpusObj::append_external_corpus_tokens)
      .def("finish_external_corpus_load", &NgramCorpusObj::finish_external_corpus_load)
      .def("remove_external_corpus", &NgramCorpusObj::remove_external_corpus)
      .def("cancel_external_corpus_load", &NgramCorpusObj::cancel_external_corpus_load)
      .def("clear_external_corpus", &NgramCorpusObj::clear_external_corpus)
      .def("list_external_corpora", &NgramCorpusObj::list_external_corpora)
      .def("synchronize", &NgramCorpusObj::synchronize)
      .def("reset", &NgramCorpusObj::reset);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(register_once, register_ngram_corpus);

}  // namespace sglang
