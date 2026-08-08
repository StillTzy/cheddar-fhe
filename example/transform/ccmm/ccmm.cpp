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

std::size_t BlockLane(std::size_t local_head, std::size_t row_block,
                      std::size_t column_block, std::size_t block_ratio) {
  return (local_head * block_ratio + row_block) * block_ratio + column_block;
}

std::size_t SourceHiddenCiphertext(const TransformerLayout& layout,
                                   std::size_t score_ciphertext) {
  const std::size_t first_head =
      score_ciphertext * layout.heads_per_score_ct;
  return first_head / layout.heads_per_hidden_ct;
}

std::size_t SourceHiddenHeadBase(const TransformerLayout& layout,
                                 std::size_t score_ciphertext) {
  const std::size_t first_head =
      score_ciphertext * layout.heads_per_score_ct;
  return first_head % layout.heads_per_hidden_ct;
}

StripedMatrix BuildRectQueryBlocks(const TransformerLayout& layout,
                                   std::size_t score_ciphertext) {
  MatrixBuilder builder(layout.slots);
  const std::size_t dimension = layout.d_head;
  const std::size_t ratio = layout.shape.sequence_length / dimension;
  const std::size_t active = layout.ActiveScoreHeads(score_ciphertext);
  const std::size_t source_head_base =
      SourceHiddenHeadBase(layout, score_ciphertext);
  const std::size_t block_slots = dimension * dimension;
  const std::size_t head_slots = layout.shape.sequence_length * dimension;
  for (std::size_t head = 0; head < active; ++head) {
    for (std::size_t row_block = 0; row_block < ratio; ++row_block) {
      for (std::size_t column_block = 0; column_block < ratio;
           ++column_block) {
        const std::size_t target_base =
            BlockLane(head, row_block, column_block, ratio) * block_slots;
        const std::size_t source_base =
            (source_head_base + head) * head_slots;
        for (std::size_t row = 0; row < dimension; ++row) {
          for (std::size_t column = 0; column < dimension; ++column) {
            const std::size_t source_column = (row + column) % dimension;
            builder.Add(
                target_base +
                    jiang::ColumnPackedSlot(row, column, dimension),
                source_base + source_column * layout.shape.sequence_length +
                    row_block * dimension + row);
          }
        }
      }
    }
  }
  return builder.Finish();
}

StripedMatrix BuildRectKeyBlocks(const TransformerLayout& layout,
                                 std::size_t score_ciphertext) {
  MatrixBuilder builder(layout.slots);
  const std::size_t dimension = layout.d_head;
  const std::size_t ratio = layout.shape.sequence_length / dimension;
  const std::size_t active = layout.ActiveScoreHeads(score_ciphertext);
  const std::size_t source_head_base =
      SourceHiddenHeadBase(layout, score_ciphertext);
  const std::size_t block_slots = dimension * dimension;
  const std::size_t head_slots = layout.shape.sequence_length * dimension;
  for (std::size_t head = 0; head < active; ++head) {
    for (std::size_t row_block = 0; row_block < ratio; ++row_block) {
      for (std::size_t column_block = 0; column_block < ratio;
           ++column_block) {
        const std::size_t target_base =
            BlockLane(head, row_block, column_block, ratio) * block_slots;
        const std::size_t source_base =
            (source_head_base + head) * head_slots;
        for (std::size_t row = 0; row < dimension; ++row) {
          for (std::size_t column = 0; column < dimension; ++column) {
            const std::size_t source_row = (row + column) % dimension;
            builder.Add(
                target_base +
                    jiang::ColumnPackedSlot(row, column, dimension),
                source_base + (column_block * dimension + column) * dimension +
                    source_row);
          }
        }
      }
    }
  }
  return builder.Finish();
}

StripedMatrix BuildRectScoreBlocks(const TransformerLayout& layout,
                                   std::size_t score_ciphertext) {
  MatrixBuilder builder(layout.slots);
  const std::size_t dimension = layout.d_head;
  const std::size_t ratio = layout.shape.sequence_length / dimension;
  const std::size_t active = layout.ActiveScoreHeads(score_ciphertext);
  const std::size_t block_slots = dimension * dimension;
  const std::size_t score_head_slots =
      layout.shape.sequence_length * layout.shape.sequence_length;
  for (std::size_t head = 0; head < active; ++head) {
    for (std::size_t row_block = 0; row_block < ratio; ++row_block) {
      for (std::size_t column_block = 0; column_block < ratio;
           ++column_block) {
        const std::size_t target_base =
            BlockLane(head, row_block, column_block, ratio) * block_slots;
        const std::size_t source_base = head * score_head_slots;
        for (std::size_t row = 0; row < dimension; ++row) {
          for (std::size_t column = 0; column < dimension; ++column) {
            const std::size_t source_column = (row + column) % dimension;
            builder.Add(
                target_base +
                    jiang::ColumnPackedSlot(row, column, dimension),
                source_base +
                    (column_block * dimension + source_column) *
                        layout.shape.sequence_length +
                    row_block * dimension + row);
          }
        }
      }
    }
  }
  return builder.Finish();
}

StripedMatrix BuildRectValueBlocks(const TransformerLayout& layout,
                                   std::size_t score_ciphertext) {
  MatrixBuilder builder(layout.slots);
  const std::size_t dimension = layout.d_head;
  const std::size_t ratio = layout.shape.sequence_length / dimension;
  const std::size_t active = layout.ActiveScoreHeads(score_ciphertext);
  const std::size_t source_head_base =
      SourceHiddenHeadBase(layout, score_ciphertext);
  const std::size_t block_slots = dimension * dimension;
  const std::size_t head_slots = layout.shape.sequence_length * dimension;
  for (std::size_t head = 0; head < active; ++head) {
    for (std::size_t row_block = 0; row_block < ratio; ++row_block) {
      for (std::size_t reduction_block = 0; reduction_block < ratio;
           ++reduction_block) {
        const std::size_t target_base =
            BlockLane(head, row_block, reduction_block, ratio) * block_slots;
        const std::size_t source_base =
            (source_head_base + head) * head_slots;
        for (std::size_t row = 0; row < dimension; ++row) {
          for (std::size_t column = 0; column < dimension; ++column) {
            const std::size_t source_row = (row + column) % dimension;
            builder.Add(
                target_base +
                    jiang::ColumnPackedSlot(row, column, dimension),
                source_base + column * layout.shape.sequence_length +
                    reduction_block * dimension + source_row);
          }
        }
      }
    }
  }
  return builder.Finish();
}

StripedMatrix BuildRectScoreOutput(const TransformerLayout& layout,
                                   std::size_t score_ciphertext) {
  MatrixBuilder builder(layout.slots);
  const std::size_t dimension = layout.d_head;
  const std::size_t ratio = layout.shape.sequence_length / dimension;
  const std::size_t active = layout.ActiveScoreHeads(score_ciphertext);
  const std::size_t block_slots = dimension * dimension;
  const std::size_t score_head_slots =
      layout.shape.sequence_length * layout.shape.sequence_length;
  for (std::size_t head = 0; head < active; ++head) {
    for (std::size_t row_block = 0; row_block < ratio; ++row_block) {
      for (std::size_t column_block = 0; column_block < ratio;
           ++column_block) {
        const std::size_t source_base =
            BlockLane(head, row_block, column_block, ratio) * block_slots;
        const std::size_t target_base = head * score_head_slots;
        for (std::size_t row = 0; row < dimension; ++row) {
          for (std::size_t column = 0; column < dimension; ++column) {
            builder.Add(
                target_base +
                    (column_block * dimension + column) *
                        layout.shape.sequence_length +
                    row_block * dimension + row,
                source_base +
                    jiang::ColumnPackedSlot(row, column, dimension));
          }
        }
      }
    }
  }
  return builder.Finish();
}

StripedMatrix BuildRectHiddenOutput(const TransformerLayout& layout,
                                    std::size_t score_ciphertext) {
  MatrixBuilder builder(layout.slots);
  const std::size_t dimension = layout.d_head;
  const std::size_t ratio = layout.shape.sequence_length / dimension;
  const std::size_t active = layout.ActiveScoreHeads(score_ciphertext);
  const std::size_t source_head_base =
      SourceHiddenHeadBase(layout, score_ciphertext);
  const std::size_t block_slots = dimension * dimension;
  const std::size_t head_slots = layout.shape.sequence_length * dimension;
  for (std::size_t head = 0; head < active; ++head) {
    const std::size_t target_head_base =
        (source_head_base + head) * head_slots;
    for (std::size_t row_block = 0; row_block < ratio; ++row_block) {
      for (std::size_t reduction_block = 0; reduction_block < ratio;
           ++reduction_block) {
        const std::size_t source_base =
            BlockLane(head, row_block, reduction_block, ratio) * block_slots;
        for (std::size_t row = 0; row < dimension; ++row) {
          for (std::size_t column = 0; column < dimension; ++column) {
            builder.Add(target_head_base + column * layout.shape.sequence_length +
                            row_block * dimension + row,
                        source_base +
                            jiang::ColumnPackedSlot(row, column, dimension));
          }
        }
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
    if (this->layout.shape.sequence_length % this->layout.d_head != 0) {
      throw std::invalid_argument(
          "Transformer CCMM requires S to be a multiple of d_head");
    }
    block_ratio = this->layout.shape.sequence_length / this->layout.d_head;
  }

  void Prepare(int level) {
    if (level < 3) throw std::invalid_argument("CCMM input level is too low");
    sigma.clear();
    tau.clear();
    requests.clear();
    rect_query.clear();
    rect_key.clear();
    rect_score.clear();
    rect_value.clear();
    rect_score_output.clear();
    rect_hidden_output.clear();
    for (std::size_t ciphertext = 0; ciphertext < layout.score_cts;
         ++ciphertext) {
      if (block_ratio == 1) {
        const std::size_t active = layout.ActiveScoreHeads(ciphertext);
        sigma.push_back(std::make_unique<PreparedTransform>(
            context,
            BuildSigma(layout.slots, layout.shape.sequence_length, active),
            level));
        tau.push_back(std::make_unique<PreparedTransform>(
            context,
            BuildTau(layout.slots, layout.shape.sequence_length, active),
            level));
        sigma.back()->AddRequiredRotations(requests);
        tau.back()->AddRequiredRotations(requests);
      } else {
        auto add_transform = [&](auto& destination, StripedMatrix matrix,
                                 int transform_level) {
          destination.push_back(std::make_unique<PreparedTransform>(
              context, std::move(matrix), transform_level));
          destination.back()->AddRequiredRotations(requests);
        };
        add_transform(rect_query, BuildRectQueryBlocks(layout, ciphertext),
                      level);
        add_transform(rect_key, BuildRectKeyBlocks(layout, ciphertext), level);
        add_transform(rect_score, BuildRectScoreBlocks(layout, ciphertext),
                      level);
        add_transform(rect_value, BuildRectValueBlocks(layout, ciphertext),
                      level);
        add_transform(rect_score_output,
                      BuildRectScoreOutput(layout, ciphertext), level - 3);
        add_transform(rect_hidden_output,
                      BuildRectHiddenOutput(layout, ciphertext), level - 3);
      }
    }
    core = std::make_unique<jiang::JiangColumnPackingEngine<Word>>(
        context, layout.d_head, layout.slots, level - 1);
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

  std::vector<Ct> EvaluateRectQk(const std::vector<Ct>& query,
                                 const std::vector<Ct>& key,
                                 const EvkMap<Word>& keys) const {
    if (query.size() != layout.hidden_cts || key.size() != layout.hidden_cts) {
      throw std::invalid_argument("rectangular QK ciphertext count mismatch");
    }
    std::vector<Ct> output(layout.score_cts);
    for (std::size_t index = 0; index < layout.score_cts; ++index) {
      const std::size_t source = SourceHiddenCiphertext(layout, index);
      Ct query_blocks;
      Ct key_blocks;
      rect_query[index]->Evaluate(context, query_blocks, query[source], keys);
      rect_key[index]->Evaluate(context, key_blocks, key[source], keys);
      Ct blocks;
      core->Evaluate(context, blocks, query_blocks, key_blocks, keys);
      rect_score_output[index]->Evaluate(context, output[index], blocks, keys);
    }
    return output;
  }

  std::vector<Ct> EvaluateRectSoftV(const std::vector<Ct>& probabilities,
                                    const std::vector<Ct>& value,
                                    const EvkMap<Word>& keys) const {
    if (probabilities.size() != layout.score_cts ||
        value.size() != layout.hidden_cts) {
      throw std::invalid_argument(
          "rectangular Softmax-V ciphertext count mismatch");
    }
    std::vector<Ct> output(layout.hidden_cts);
    std::vector<bool> initialized(layout.hidden_cts, false);
    for (std::size_t index = 0; index < layout.score_cts; ++index) {
      const std::size_t target = SourceHiddenCiphertext(layout, index);
      Ct probability_blocks;
      Ct value_blocks;
      rect_score[index]->Evaluate(context, probability_blocks,
                                  probabilities[index], keys);
      rect_value[index]->Evaluate(context, value_blocks, value[target], keys);
      Ct blocks;
      core->Evaluate(context, blocks, probability_blocks, value_blocks, keys);
      Ct contribution;
      rect_hidden_output[index]->Evaluate(context, contribution, blocks, keys);
      if (!initialized[target]) {
        output[target] = std::move(contribution);
        initialized[target] = true;
      } else {
        contribution.SetScale(output[target].GetScale());
        Ct sum;
        context->Add(sum, output[target], contribution);
        output[target] = std::move(sum);
      }
    }
    return output;
  }

  ConstContextPtr<Word> context;
  TransformerLayout layout;
  std::vector<std::unique_ptr<PreparedTransform>> sigma;
  std::vector<std::unique_ptr<PreparedTransform>> tau;
  std::unique_ptr<jiang::JiangColumnPackingEngine<Word>> core;
  std::vector<std::unique_ptr<PreparedTransform>> rect_query;
  std::vector<std::unique_ptr<PreparedTransform>> rect_key;
  std::vector<std::unique_ptr<PreparedTransform>> rect_score;
  std::vector<std::unique_ptr<PreparedTransform>> rect_value;
  std::vector<std::unique_ptr<PreparedTransform>> rect_score_output;
  std::vector<std::unique_ptr<PreparedTransform>> rect_hidden_output;
  EvkRequest requests;
  std::size_t block_ratio = 1;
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
  return impl_->block_ratio == 1
             ? impl_->Evaluate(query, key_transpose, keys)
             : impl_->EvaluateRectQk(query, key_transpose, keys);
}

std::vector<Ct> BatchCcmm::EvaluateSoftV(
    const std::vector<Ct>& probabilities, const std::vector<Ct>& value,
    const EvkMap<Word>& keys) const {
  return impl_->block_ratio == 1
             ? impl_->Evaluate(probabilities, value, keys)
             : impl_->EvaluateRectSoftV(probabilities, value, keys);
}

const EvkRequest& BatchCcmm::RotationRequests() const {
  return impl_->requests;
}

int BatchCcmm::InputLevel() const { return impl_->input_level; }

int BatchCcmm::OutputLevel() const {
  return impl_->input_level - (impl_->block_ratio == 1 ? 3 : 4);
}

}  // namespace cheddar::transform
