#include "ccmm/ccmm.h"

#include <stdexcept>
#include <utility>

#include "extension/jiang/JiangColumnPacking.h"

namespace cheddar::transform {
namespace {

StripedMatrix BuildSigma(std::size_t slots, std::size_t dimension,
                         std::size_t active_periods) {
  MatrixBuilder builder(slots);
  const std::size_t period = dimension * dimension;
  for (std::size_t lane = 0; lane < active_periods; ++lane) {
    const std::size_t base = lane * period;
    for (std::size_t row = 0; row < dimension; ++row) {
      for (std::size_t column = 0; column < dimension; ++column) {
        builder.Add(base + jiang::ColumnPackedSlot(row, column, dimension),
                    base + jiang::ColumnPackedSlot(
                               row, (row + column) % dimension, dimension));
      }
    }
  }
  return builder.Finish();
}

StripedMatrix BuildTau(std::size_t slots, std::size_t dimension,
                       std::size_t active_periods) {
  MatrixBuilder builder(slots);
  const std::size_t period = dimension * dimension;
  for (std::size_t lane = 0; lane < active_periods; ++lane) {
    const std::size_t base = lane * period;
    for (std::size_t row = 0; row < dimension; ++row) {
      for (std::size_t column = 0; column < dimension; ++column) {
        builder.Add(base + jiang::ColumnPackedSlot(row, column, dimension),
                    base + jiang::ColumnPackedSlot(
                               (row + column) % dimension, column, dimension));
      }
    }
  }
  return builder.Finish();
}

}  // namespace

class BatchCcmm::Impl {
 public:
  Impl(ConstContextPtr<Word> context, TransformerLayout layout)
      : context(std::move(context)), layout(std::move(layout)) {
    if (!this->context) throw std::invalid_argument("CCMM context is null");
    if (this->layout.shape.sequence_length != this->layout.d_head) {
      throw std::invalid_argument(
          "direct full-dimension Transformer CCMM requires S equal to d_head");
    }
    if (this->layout.hidden_cts != this->layout.score_cts ||
        this->layout.heads_per_hidden_ct !=
            this->layout.heads_per_score_ct) {
      throw std::invalid_argument(
          "Transformer CCMM hidden and score head periods do not align");
    }
  }

  void Prepare(int level) {
    if (level < 3) throw std::invalid_argument("CCMM input level is too low");
    sigma.clear();
    tau.clear();
    requests.clear();
    for (std::size_t ciphertext = 0; ciphertext < layout.score_cts;
         ++ciphertext) {
      const std::size_t active = layout.ActiveScoreHeads(ciphertext);
      sigma.push_back(std::make_unique<PreparedTransform>(
          context,
          BuildSigma(layout.slots, layout.shape.sequence_length, active),
          level));
      tau.push_back(std::make_unique<PreparedTransform>(
          context, BuildTau(layout.slots, layout.shape.sequence_length, active),
          level));
      sigma.back()->AddRequiredRotations(requests);
      tau.back()->AddRequiredRotations(requests);
    }
    core = std::make_unique<jiang::JiangColumnPackingEngine<Word>>(
        context, layout.shape.sequence_length, layout.slots, level - 1);
    core->AddRequiredRotations(requests);
    input_level = level;
    prepared = true;
  }

  std::vector<Ct> Evaluate(const std::vector<Ct>& left,
                           const std::vector<Ct>& right,
                           const EvkMap<Word>& keys) const {
    if (!prepared) throw std::logic_error("CCMM is not prepared");
    if (left.size() != sigma.size() || right.size() != tau.size()) {
      throw std::invalid_argument("CCMM ciphertext count mismatch");
    }
    std::vector<Ct> output(left.size());
    for (std::size_t index = 0; index < left.size(); ++index) {
      Ct sigma_left;
      Ct tau_right;
      sigma[index]->Evaluate(context, sigma_left, left[index], keys);
      tau[index]->Evaluate(context, tau_right, right[index], keys);
      core->Evaluate(context, output[index], sigma_left, tau_right, keys);
    }
    return output;
  }

  ConstContextPtr<Word> context;
  TransformerLayout layout;
  std::vector<std::unique_ptr<PreparedTransform>> sigma;
  std::vector<std::unique_ptr<PreparedTransform>> tau;
  std::unique_ptr<jiang::JiangColumnPackingEngine<Word>> core;
  EvkRequest requests;
  int input_level = -1;
  bool prepared = false;
};

BatchCcmm::BatchCcmm(ConstContextPtr<Word> context, TransformerLayout layout)
    : impl_(std::make_unique<Impl>(std::move(context), std::move(layout))) {}

BatchCcmm::~BatchCcmm() = default;

void BatchCcmm::Prepare(int input_level) { impl_->Prepare(input_level); }

std::vector<Ct> BatchCcmm::EvaluateQkTranspose(
    const std::vector<Ct>& query, const std::vector<Ct>& key_transpose,
    const EvkMap<Word>& keys) const {
  return impl_->Evaluate(query, key_transpose, keys);
}

std::vector<Ct> BatchCcmm::EvaluateSoftV(
    const std::vector<Ct>& probabilities, const std::vector<Ct>& value,
    const EvkMap<Word>& keys) const {
  return impl_->Evaluate(probabilities, value, keys);
}

const EvkRequest& BatchCcmm::RotationRequests() const {
  return impl_->requests;
}

int BatchCcmm::InputLevel() const { return impl_->input_level; }

int BatchCcmm::OutputLevel() const { return impl_->input_level - 3; }

}  // namespace cheddar::transform
