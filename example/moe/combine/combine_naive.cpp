#include "combine_naive.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/utils.h"

namespace cheddar::moe {
namespace {

bool IsPowerOfTwo(std::size_t value) {
  return value != 0 && (value & (value - 1)) == 0;
}

int NormalizeRotation(std::size_t slots, long long rotation) {
  const long long modulus = static_cast<long long>(slots);
  rotation %= modulus;
  if (rotation < 0) rotation += modulus;
  return static_cast<int>(rotation);
}

StripedMatrix BuildPackedTranspose(const CombineConfig& config) {
  utils::MatrixBuilder builder(static_cast<int>(config.num_slots));
  const std::size_t period = config.block_size * config.block_size;
  for (std::size_t local = 0; local < config.mask_blocks_per_ct; ++local) {
    const std::size_t cube_base = local * config.CubeSlots();
    for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
      const std::size_t expert_base = cube_base + expert * period;
      for (std::size_t rank = 0; rank < config.block_size; ++rank) {
        for (std::size_t token = 0; token < config.block_size; ++token) {
          builder.Add(static_cast<int>(expert_base + token * config.block_size +
                                       rank),
                      static_cast<int>(expert_base + rank * config.block_size +
                                       token),
                      1.0);
        }
      }
    }
  }
  return builder.Finish();
}

StripedMatrix BuildSequentialExtract(const CombineConfig& config) {
  utils::MatrixBuilder builder(static_cast<int>(config.num_slots));
  const std::size_t tokens_per_ct = config.NaiveTokensPerCiphertext();
  const std::size_t hidden_stride = config.SequentialHiddenStride();
  for (std::size_t token = 0; token < tokens_per_ct; ++token) {
    builder.Add(static_cast<int>(token * hidden_stride),
                static_cast<int>(token * config.block_size), 1.0);
  }
  return builder.Finish();
}

void ValidateScores(const BootContext<RoutingWord>& context,
                    const CombineConfig& config,
                    const std::vector<Ciphertext<RoutingWord>>& scores,
                    int expected_level = -1) {
  if (scores.empty() ||
      scores.size() != config.num_mask_cts * config.num_r_blocks) {
    throw std::invalid_argument(
        "NaiveCombine expects packed RoutingResult::scored_masks");
  }
  const int level = utils::Level(context, scores.front());
  if (level < 3 || (expected_level >= 0 && level != expected_level)) {
    throw std::invalid_argument("NaiveCombine scored-mask level mismatch");
  }
  const auto np = scores.front().GetNP();
  for (const auto& score : scores) {
    const auto current = score.GetNP();
    if (utils::Level(context, score) != level ||
        current.num_main_ != np.num_main_ ||
        current.num_ter_ != np.num_ter_ ||
        current.num_aux_ != np.num_aux_) {
      throw std::invalid_argument(
          "NaiveCombine scored masks must have identical level and NP");
    }
    context.AssertSameScale(score, scores.front());
  }
}

}  // namespace

class NaiveCombine::Impl {
 public:
  Impl(std::shared_ptr<BootContext<Word>> context,
       UserInterface<Word>& interface, CombineConfig config,
       CombineDebugHandler debug_handler)
      : context(std::move(context)),
        interface(interface),
        config(std::move(config)),
        debug_handler(std::move(debug_handler)) {
    this->config.Validate();
    hidden_stride = this->config.SequentialHiddenStride();
    tokens_per_ct = this->config.NaiveTokensPerCiphertext();
    if (tokens_per_ct == 0 || !IsPowerOfTwo(tokens_per_ct) ||
        this->config.block_size % tokens_per_ct != 0) {
      throw std::invalid_argument(
          "NaiveCombine has incompatible sequential expert layout");
    }
    token_cts_per_block = this->config.block_size / tokens_per_ct;
  }

  void Prepare(const std::vector<Ct>& scored_masks) {
    ValidateScores(*context, config, scored_masks);
    score_level = utils::Level(*context, scored_masks.front());
    fused_schedule = score_level == 3;
    if (fused_schedule) {
      const double fused_scale =
          std::sqrt(context->param_.GetRescalePrimeProd(score_level));
      transpose = std::make_unique<utils::PreparedTransform>(
          context, BuildPackedTranspose(config), score_level,
          /*centered_min_key=*/true, /*rescale_output=*/false, fused_scale);
      extract = std::make_unique<utils::PreparedTransform>(
          context, BuildSequentialExtract(config), score_level,
          /*centered_min_key=*/true, /*rescale_output=*/false, fused_scale);
    } else {
      transpose = std::make_unique<utils::PreparedTransform>(
          context, BuildPackedTranspose(config), score_level,
          /*centered_min_key=*/true);
      extract = std::make_unique<utils::PreparedTransform>(
          context, BuildSequentialExtract(config), score_level - 1,
          /*centered_min_key=*/true);
    }

    EvkRequest request;
    transpose->AddRequiredRotations(request);
    extract->AddRequiredRotations(request);
    for (std::size_t local = 1; local < config.mask_blocks_per_ct; ++local) {
      request.AddRequest(static_cast<int>(local * config.CubeSlots()),
                         TransformLevel());
    }
    request.AddRequest(1, TransformLevel());
    const std::size_t period = config.block_size * config.block_size;
    const std::size_t sub_stride = tokens_per_ct * config.block_size;
    for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
      for (std::size_t sub = 0; sub < token_cts_per_block; ++sub) {
        const std::size_t giant = expert * period + sub * sub_stride;
        if (giant != 0) {
          request.AddRequest(static_cast<int>(giant), TransformLevel());
        }
      }
    }
    for (std::size_t step = 1; step < hidden_stride; step *= 2) {
      request.AddRequest(NormalizeRotation(
                             config.num_slots, -static_cast<long long>(step)),
                         ExpertLevel());
    }
    for (std::size_t step = 1; step < tokens_per_ct; step *= 2) {
      request.AddRequest(
          NormalizeRotation(
              config.num_slots,
              -static_cast<long long>(hidden_stride * step)),
          ExpertLevel());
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

  std::vector<Ct> Evaluate(const std::vector<Ct>& scored_masks,
                           const std::vector<Ct>& expert_output_cts) const {
    if (!prepared) throw std::logic_error("NaiveCombine is not prepared");
    ValidateScores(*context, config, scored_masks, score_level);
    if (expert_output_cts.size() != config.num_experts * config.top_t) {
      throw std::invalid_argument(
          "NaiveCombine expects one full embedding CT per (expert, rank)");
    }
    for (const auto& expert : expert_output_cts) {
      if (utils::Level(*context, expert) != ExpertLevel()) {
        throw std::invalid_argument(
            "NaiveCombine expert outputs have the wrong level");
      }
    }

    std::vector<Ct> transposed(scored_masks.size());
    for (std::size_t index = 0; index < scored_masks.size(); ++index) {
      transpose->Evaluate(context, transposed[index], scored_masks[index],
                          interface.GetEvkMap());
    }
    if (debug_handler && !transposed.empty()) {
      debug_handler("CombineNaive:transposed_score_ct0", transposed.front());
    }

    std::vector<Ct> canonical(config.num_c_blocks * config.num_r_blocks);
    for (std::size_t c_block = 0; c_block < config.num_c_blocks; ++c_block) {
      const std::size_t mask_ct = c_block / config.mask_blocks_per_ct;
      const std::size_t local = c_block % config.mask_blocks_per_ct;
      for (std::size_t r_block = 0; r_block < config.num_r_blocks; ++r_block) {
        canonical[c_block * config.num_r_blocks + r_block] = RotateOrCopy(
            transposed[mask_ct * config.num_r_blocks + r_block],
            static_cast<int>(local * config.CubeSlots()));
      }
    }

    const std::size_t num_outputs = config.NumNaiveOutputCiphertexts();
    std::vector<Ct> output(num_outputs);
    const std::size_t period = config.block_size * config.block_size;
    const std::size_t sub_stride = tokens_per_ct * config.block_size;
    utils::CkksOps ops(context, interface);
    for (std::size_t token_ct = 0; token_ct < num_outputs; ++token_ct) {
      const std::size_t c_block = token_ct / token_cts_per_block;
      const std::size_t sub = token_ct % token_cts_per_block;
      Ct accumulated;
      std::uint8_t initialized = 0;
      for (std::size_t r_block = 0; r_block < config.num_r_blocks;
           ++r_block) {
        Ct baby;
        context->Copy(baby,
                      canonical[c_block * config.num_r_blocks + r_block]);
        const std::size_t rank_begin = r_block * config.block_size;
        const std::size_t rank_end =
            std::min(rank_begin + config.block_size, config.top_t);
        for (std::size_t rank_local = 0;
             rank_local < rank_end - rank_begin; ++rank_local) {
          if (rank_local != 0) baby = RotateOrCopy(baby, 1);
          const std::size_t rank = rank_begin + rank_local;
          for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
            Ct source = RotateOrCopy(
                baby, static_cast<int>(expert * period + sub * sub_stride));
            Ct score;
            if (fused_schedule) {
              Ct score_unscaled;
              extract->Evaluate(context, score_unscaled, source,
                                interface.GetEvkMap());
              context->Rescale(score, score_unscaled);
            } else {
              extract->Evaluate(context, score, source,
                                interface.GetEvkMap());
            }
            for (std::size_t step = 1; step < hidden_stride; step *= 2) {
              Ct rotated = RotateOrCopy(
                  score, NormalizeRotation(config.num_slots,
                                           -static_cast<long long>(step)));
              Ct sum;
              context->Add(sum, score, rotated);
              score = std::move(sum);
            }
            if (debug_handler && token_ct == 0 && rank == 0 && expert == 0) {
              debug_handler("CombineNaive:expanded_score_ct0", score);
            }

            Ct expert_replicated;
            context->Copy(
                expert_replicated,
                expert_output_cts[expert * config.top_t + rank]);
            for (std::size_t step = 1; step < tokens_per_ct; step *= 2) {
              Ct rotated = RotateOrCopy(
                  expert_replicated,
                  NormalizeRotation(
                      config.num_slots,
                      -static_cast<long long>(hidden_stride * step)));
              Ct sum;
              context->Add(sum, expert_replicated, rotated);
              expert_replicated = std::move(sum);
            }
            Ct weighted;
            context->HMult(weighted, score, expert_replicated,
                           interface.GetMultiplicationKey(), true);
            ops.Accumulate(accumulated, initialized, std::move(weighted));
          }
        }
      }
      output[token_ct] = std::move(accumulated);
    }
    if (debug_handler && !output.empty()) {
      debug_handler("CombineNaive:output_ct0", output.front());
    }
    return output;
  }

  std::shared_ptr<BootContext<Word>> context;
  UserInterface<Word>& interface;
  CombineConfig config;
  CombineDebugHandler debug_handler;
  std::unique_ptr<utils::PreparedTransform> transpose;
  std::unique_ptr<utils::PreparedTransform> extract;
  std::size_t hidden_stride = 0;
  std::size_t tokens_per_ct = 0;
  std::size_t token_cts_per_block = 0;
  int score_level = -1;
  bool fused_schedule = false;
  EvkRequest rotation_requests;
  bool prepared = false;

  int TransformLevel() const {
    return score_level - (fused_schedule ? 0 : 1);
  }
  int ExpertLevel() const {
    return score_level - (fused_schedule ? 1 : 2);
  }
  int OutputLevel() const { return ExpertLevel() - 1; }
};

NaiveCombine::NaiveCombine(std::shared_ptr<BootContext<Word>> context,
                           UserInterface<Word>& interface,
                           CombineConfig config,
                           CombineDebugHandler debug_handler)
    : impl_(std::make_unique<Impl>(std::move(context), interface,
                                   std::move(config),
                                   std::move(debug_handler))) {}

NaiveCombine::~NaiveCombine() = default;

void NaiveCombine::Prepare(const std::vector<Ct>& scored_masks) {
  impl_->Prepare(scored_masks);
}

std::vector<NaiveCombine::Ct> NaiveCombine::Evaluate(
    const std::vector<Ct>& scored_masks,
    const std::vector<Ct>& expert_output_cts) const {
  return impl_->Evaluate(scored_masks, expert_output_cts);
}

int NaiveCombine::InputScoreLevel() const { return impl_->score_level; }
int NaiveCombine::ExpertInputLevel() const { return impl_->ExpertLevel(); }
int NaiveCombine::OutputLevel() const { return impl_->OutputLevel(); }
const EvkRequest& NaiveCombine::RotationRequests() const {
  return impl_->rotation_requests;
}

}  // namespace cheddar::moe
