#include "combine_dense.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/utils.h"

namespace cheddar::moe {
namespace {

int NormalizeRotation(std::size_t slots, long long rotation) {
  const long long modulus = static_cast<long long>(slots);
  rotation %= modulus;
  if (rotation < 0) rotation += modulus;
  return static_cast<int>(rotation);
}

void ValidateSelectedScores(
    const BootContext<RoutingWord>& context, const CombineConfig& config,
    const std::vector<Ciphertext<RoutingWord>>& scores,
    int expected_level = -1) {
  if (scores.empty() || scores.size() != config.num_stage1_cts) {
    throw std::invalid_argument(
        "DenseCombine expects RoutingResult::stage1_selected_scores");
  }
  const int level = utils::Level(context, scores.front());
  if (level < 2 || (expected_level >= 0 && level != expected_level)) {
    throw std::invalid_argument("DenseCombine selected-score level mismatch");
  }
  const auto np = scores.front().GetNP();
  const double scale = scores.front().GetScale();
  for (const auto& score : scores) {
    const auto current = score.GetNP();
    if (utils::Level(context, score) != level ||
        current.num_main_ != np.num_main_ ||
        current.num_ter_ != np.num_ter_ ||
        current.num_aux_ != np.num_aux_) {
      throw std::invalid_argument(
          "DenseCombine selected scores must have identical level and NP");
    }
    const double relative =
        std::abs(score.GetScale() - scale) / std::max(1.0, std::abs(scale));
    if (relative > 1e-6) {
      throw std::invalid_argument(
          "DenseCombine selected scores must have identical scale");
    }
  }
}

}  // namespace

class DenseCombine::Impl {
 public:
  Impl(std::shared_ptr<BootContext<Word>> context,
       UserInterface<Word>& interface, CombineConfig config,
       CombineDebugHandler debug_handler)
      : context(std::move(context)),
        interface(interface),
        config(std::move(config)),
        debug_handler(std::move(debug_handler)) {
    this->config.Validate();
  }

  void Prepare(const std::vector<Ct>& stage1_selected_scores) {
    ValidateSelectedScores(*context, config, stage1_selected_scores);
    score_level = utils::Level(*context, stage1_selected_scores.front());
    expert_masks.resize(config.Stage1BlockSize());
    for (std::size_t local_expert = 0;
         local_expert < config.Stage1BlockSize();
         ++local_expert) {
      std::vector<Complex> mask(config.num_slots, Complex{0.0, 0.0});
      const std::size_t base =
          local_expert * config.Stage1BlockSize() * config.sequence_length;
      std::fill_n(mask.begin() + base, config.sequence_length,
                  Complex{1.0, 0.0});
      context->encoder_.Encode(
          expert_masks[local_expert], score_level,
          context->param_.GetRescalePrimeProd(score_level), mask);
    }

    EvkRequest request;
    for (std::size_t local = 1; local < config.stage1_blocks_per_ct; ++local) {
      request.AddRequest(static_cast<int>(local * config.Stage1BlockSlots()),
                         score_level);
    }
    const std::size_t layer_span =
        config.Stage1BlockSize() * config.sequence_length;
    for (std::size_t local_expert = 1;
         local_expert < config.Stage1BlockSize();
         ++local_expert) {
      request.AddRequest(static_cast<int>(local_expert * layer_span),
                         score_level - 1);
    }
    for (std::size_t step = 1; step < config.output_dims_per_ct; step *= 2) {
      request.AddRequest(
          NormalizeRotation(
              config.num_slots,
              -static_cast<long long>(config.sequence_length * step)),
          score_level - 1);
    }
    interface.PrepareRotationKey(request);
    rotation_requests = request;
    prepared = true;
  }

  Ct RotateOrCopy(const Ct& input, int rotation) const {
    Ct result;
    if (rotation == 0) {
      context->Copy(result, input);
    } else {
      context->HRot(result, input, interface.GetRotationKey(rotation), rotation);
    }
    return result;
  }

  std::vector<Ct> Evaluate(
      const std::vector<Ct>& stage1_selected_scores,
      const std::vector<Ct>& dense_expert_output_cts) const {
    if (!prepared) throw std::logic_error("DenseCombine is not prepared");
    ValidateSelectedScores(*context, config, stage1_selected_scores,
                           score_level);
    if (dense_expert_output_cts.size() !=
        config.num_experts * config.num_output_cts) {
      throw std::invalid_argument(
          "DenseCombine dense expert ciphertext count mismatch");
    }
    for (const auto& expert : dense_expert_output_cts) {
      if (utils::Level(*context, expert) != score_level - 1) {
        throw std::invalid_argument(
            "DenseCombine expert outputs must be at selected-score level - 1");
      }
    }

    std::vector<Ct> output(config.num_output_cts);
    std::vector<std::uint8_t> initialized(config.num_output_cts, 0);
    const std::size_t layer_span =
        config.Stage1BlockSize() * config.sequence_length;
    utils::CkksOps ops(context, interface);
    for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
      const std::size_t logical_block = expert / config.Stage1BlockSize();
      const std::size_t local_expert = expert % config.Stage1BlockSize();
      const std::size_t score_ct = logical_block / config.stage1_blocks_per_ct;
      const std::size_t local_block =
          logical_block % config.stage1_blocks_per_ct;
      Ct canonical = RotateOrCopy(
          stage1_selected_scores[score_ct],
          static_cast<int>(local_block * config.Stage1BlockSlots()));
      Ct isolated;
      context->Mult(isolated, canonical, expert_masks[local_expert]);
      Ct score_row;
      context->Rescale(score_row, isolated);
      if (local_expert != 0) {
        score_row = RotateOrCopy(
            score_row, static_cast<int>(local_expert * layer_span));
      }
      for (std::size_t step = 1; step < config.output_dims_per_ct; step *= 2) {
        Ct rotated = RotateOrCopy(
            score_row,
            NormalizeRotation(
                config.num_slots,
                -static_cast<long long>(config.sequence_length * step)));
        Ct sum;
        context->Add(sum, score_row, rotated);
        score_row = std::move(sum);
      }
      if (debug_handler && expert == 0) {
        debug_handler("CombineDense:tiled_score_e0", score_row);
      }
      for (std::size_t output_ct = 0; output_ct < config.num_output_cts;
           ++output_ct) {
        Ct product;
        context->HMult(
            product, score_row,
            dense_expert_output_cts[expert * config.num_output_cts +
                                    output_ct],
            interface.GetMultiplicationKey(), true);
        ops.Accumulate(output[output_ct], initialized[output_ct],
                       std::move(product));
      }
    }
    if (debug_handler && !output.empty()) {
      debug_handler("CombineDense:output_ct0", output.front());
    }
    return output;
  }

  std::shared_ptr<BootContext<Word>> context;
  UserInterface<Word>& interface;
  CombineConfig config;
  CombineDebugHandler debug_handler;
  std::vector<Plaintext<Word>> expert_masks;
  int score_level = -1;
  EvkRequest rotation_requests;
  bool prepared = false;
};

DenseCombine::DenseCombine(std::shared_ptr<BootContext<Word>> context,
                           UserInterface<Word>& interface,
                           CombineConfig config,
                           CombineDebugHandler debug_handler)
    : impl_(std::make_unique<Impl>(std::move(context), interface,
                                   std::move(config),
                                   std::move(debug_handler))) {}

DenseCombine::~DenseCombine() = default;

void DenseCombine::Prepare(const std::vector<Ct>& stage1_selected_scores) {
  impl_->Prepare(stage1_selected_scores);
}

std::vector<DenseCombine::Ct> DenseCombine::Evaluate(
    const std::vector<Ct>& stage1_selected_scores,
    const std::vector<Ct>& dense_expert_output_cts) const {
  return impl_->Evaluate(stage1_selected_scores, dense_expert_output_cts);
}

int DenseCombine::InputScoreLevel() const { return impl_->score_level; }
int DenseCombine::ExpertInputLevel() const { return impl_->score_level - 1; }
int DenseCombine::OutputLevel() const { return impl_->score_level - 2; }
const EvkRequest& DenseCombine::RotationRequests() const {
  return impl_->rotation_requests;
}

}  // namespace cheddar::moe
