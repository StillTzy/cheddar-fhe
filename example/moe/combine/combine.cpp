#include "combine.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/layout.h"
#include "common/utils.h"

namespace cheddar::moe {
namespace {

std::size_t DeriveBlockSize(std::size_t slots, std::size_t experts) {
  return FloorPowerOfTwoSqrt(slots, experts, "Combine block");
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
  for (std::size_t local_block = 0;
       local_block < config.mask_blocks_per_ct; ++local_block) {
    const std::size_t cube_base = local_block * config.CubeSlots();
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

void ValidateScoreMetadata(const BootContext<RoutingWord>& context,
                           const CombineConfig& config,
                           const std::vector<Ciphertext<RoutingWord>>& scores,
                           int expected_level = -1) {
  const std::size_t expected = config.num_mask_cts * config.num_r_blocks;
  if (scores.size() != expected || scores.empty()) {
    throw std::invalid_argument("Sparse Combine expects " +
                                std::to_string(expected) +
                                " packed scored-mask ciphertexts, got " +
                                std::to_string(scores.size()));
  }
  const int level = utils::Level(context, scores.front());
  const auto np = scores.front().GetNP();
  const double scale = scores.front().GetScale();
  if (level < 3 || (expected_level >= 0 && level != expected_level)) {
    throw std::invalid_argument("Sparse Combine scored-mask level mismatch: " +
                                std::to_string(level));
  }
  for (const auto& score : scores) {
    const auto current = score.GetNP();
    if (utils::Level(context, score) != level ||
        current.num_main_ != np.num_main_ ||
        current.num_ter_ != np.num_ter_ ||
        current.num_aux_ != np.num_aux_) {
      throw std::invalid_argument(
          "Sparse Combine scored masks must have identical level and NP");
    }
    const double relative =
        std::abs(score.GetScale() - scale) / std::max(1.0, std::abs(scale));
    if (relative > 1e-6) {
      throw std::invalid_argument(
          "Sparse Combine scored masks must have identical scale");
    }
  }
}

}  // namespace

void CombineConfig::Init() {
  if (sequence_length == 0 || num_experts == 0 || hidden_size == 0 ||
      top_k == 0 || capacity_factor_numerator == 0 ||
      capacity_factor_denominator == 0 || num_slots == 0) {
    throw std::invalid_argument("CombineConfig values must be positive");
  }
  top_t = top_t_override == 0
              ? ComputeCapacity(top_k, sequence_length, num_experts,
                                {capacity_factor_numerator,
                                 capacity_factor_denominator})
                    .quotient
              : top_t_override;
  if (top_t == 0) {
    throw std::invalid_argument("CombineConfig derived zero TopT");
  }
  block_size = DeriveBlockSize(num_slots, num_experts);
  num_c_blocks = CeilDiv(sequence_length, block_size);
  num_r_blocks = CeilDiv(top_t, block_size);
  const std::size_t cube_slots = CheckedMultiply(
      CheckedMultiply(num_experts, block_size, "Combine cube footprint"),
      block_size, "Combine cube footprint");
  if (cube_slots > num_slots) {
    throw std::invalid_argument("Combine cube footprint exceeds num_slots");
  }
  mask_blocks_per_ct = num_slots / cube_slots;
  num_mask_cts = CeilDiv(num_c_blocks, mask_blocks_per_ct);
  expert_layout = PlanSparseExpertLayout(
      num_slots, hidden_size, top_t, block_size, expert_layout_policy);
  output_dims_per_ct = num_slots / sequence_length;
  num_output_cts = CeilDiv(hidden_size, output_dims_per_ct);
  num_stage1_blocks = CeilDiv(num_experts, Stage1BlockSize());
  stage1_blocks_per_ct = num_slots / Stage1BlockSlots();
  num_stage1_cts = CeilDiv(num_stage1_blocks, stage1_blocks_per_ct);
  Validate();
}

void CombineConfig::Validate() const {
  if (!IsPowerOfTwo(sequence_length) || !IsPowerOfTwo(num_experts) ||
      !IsPowerOfTwo(top_t) || !IsPowerOfTwo(block_size) ||
      !IsPowerOfTwo(Stage1BlockSize())) {
    throw std::invalid_argument(
        "Combine physical sequence, expert, TopT, block, and Stage-1 sizes "
        "must be powers of two");
  }
  if (top_t == 0 || block_size == 0 || mask_blocks_per_ct == 0 ||
      stage1_blocks_per_ct == 0 || num_slots % sequence_length != 0 ||
      num_slots % top_t != 0 ||
      expert_layout.dims_per_ciphertext % block_size != 0 ||
      output_dims_per_ct % block_size != 0 ||
      expert_layout.dims_per_ciphertext % output_dims_per_ct != 0) {
    throw std::invalid_argument("CombineConfig has incompatible slot layout");
  }
  if (Stage1BlockSlots() > num_slots ||
      num_slots % Stage1BlockSlots() != 0) {
    throw std::invalid_argument("CombineConfig has incompatible Stage-1 layout");
  }
}

std::size_t CombineConfig::Stage1BlockSize() const {
  return stage1_rows == 0
             ? FloorPowerOfTwoSqrt(num_slots, sequence_length,
                                   "Combine Stage-1 block")
             : stage1_rows;
}

std::size_t CombineConfig::CubeSlots() const {
  return CheckedMultiply(
      CheckedMultiply(num_experts, block_size, "Combine cube footprint"),
      block_size, "Combine cube footprint");
}

std::size_t CombineConfig::MaskLogicalBlockCount(std::size_t mask_ct) const {
  const std::size_t first = mask_ct * mask_blocks_per_ct;
  return first >= num_c_blocks
             ? 0
             : std::min(mask_blocks_per_ct, num_c_blocks - first);
}

std::size_t CombineConfig::Stage1BlockSlots() const {
  return CheckedMultiply(
      CheckedMultiply(Stage1BlockSize(), Stage1BlockSize(),
                      "Combine Stage-1 footprint"),
      sequence_length, "Combine Stage-1 footprint");
}

std::size_t CombineConfig::Stage1LogicalBlockCount(
    std::size_t stage1_ct) const {
  const std::size_t first = stage1_ct * stage1_blocks_per_ct;
  return first >= num_stage1_blocks
             ? 0
             : std::min(stage1_blocks_per_ct, num_stage1_blocks - first);
}

std::size_t CombineConfig::SequentialHiddenStride() const {
  return NextPowerOfTwo(hidden_size, "Combine sequential hidden stride");
}

std::size_t CombineConfig::NaiveTokensPerCiphertext() const {
  return num_slots / SequentialHiddenStride();
}

std::size_t CombineConfig::NumNaiveOutputCiphertexts() const {
  const std::size_t tokens_per_ct = NaiveTokensPerCiphertext();
  if (tokens_per_ct == 0) {
    throw std::invalid_argument(
        "Combine sequential hidden stride exceeds num_slots");
  }
  return CeilDiv(sequence_length, tokens_per_ct);
}

class RotAccCombine::Impl {
 public:
  Impl(std::shared_ptr<BootContext<Word>> context,
       UserInterface<Word>& interface, CombineConfig config,
       CombineDebugHandler debug_handler)
      : context(std::move(context)),
        interface(interface),
        config(std::move(config)),
        debug_handler(std::move(debug_handler)) {
    this->config.Validate();
    if (this->config.expert_layout.policy !=
        SparseExpertLayoutPolicy::kLegacyDimensionMajor) {
      throw std::invalid_argument(
          "RotAcc Combine currently supports only the legacy sparse Expert "
          "layout");
    }
  }

  void Prepare(const std::vector<Ct>& scored_masks) {
    ValidateScoreMetadata(*context, config, scored_masks);
    score_level = utils::Level(*context, scored_masks.front());
    fused_schedule = score_level == 3;
    if (fused_schedule) {
      const double fused_scale =
          std::sqrt(context->param_.GetRescalePrimeProd(score_level));
      transpose = std::make_unique<utils::PreparedTransform>(
          context, BuildPackedTranspose(config), score_level,
          /*centered_min_key=*/true, /*rescale_output=*/false, fused_scale);
    } else {
      transpose = std::make_unique<utils::PreparedTransform>(
          context, BuildPackedTranspose(config), score_level,
          /*centered_min_key=*/true);
    }

    std::vector<Complex> first(config.num_slots, Complex{0.0, 0.0});
    std::fill_n(first.begin(), config.block_size, Complex{1.0, 0.0});
    const int transpose_level = TransposeOutputLevel();
    const double first_mask_scale =
        fused_schedule
            ? std::sqrt(context->param_.GetRescalePrimeProd(score_level))
            : context->param_.GetRescalePrimeProd(transpose_level);
    context->encoder_.Encode(first_block_mask, transpose_level,
                             first_mask_scale, first);

    std::vector<Complex> pos0(config.num_slots, Complex{0.0, 0.0});
    for (std::size_t dim = 0;
         dim < config.expert_layout.dims_per_ciphertext; ++dim) {
      pos0[config.expert_layout.Slot(dim, 0)] = 1.0;
    }
    context->encoder_.Encode(pos0_mask, ProductLevel(),
                             context->param_.GetRescalePrimeProd(ProductLevel()),
                             pos0);

    EvkRequest request;
    transpose->AddRequiredRotations(request);
    for (std::size_t local = 1; local < config.mask_blocks_per_ct; ++local) {
      request.AddRequest(static_cast<int>(local * config.CubeSlots()),
                         transpose_level);
    }
    for (std::size_t token = 1; token < config.block_size; ++token) {
      request.AddRequest(static_cast<int>(token * config.block_size),
                         transpose_level);
      request.AddRequest(
          NormalizeRotation(config.num_slots, -static_cast<long long>(token)),
          OutputLevel());
    }
    const std::size_t period = config.block_size * config.block_size;
    for (std::size_t expert = 1; expert < config.num_experts; ++expert) {
      request.AddRequest(static_cast<int>(expert * period), transpose_level);
    }
    for (std::size_t r_block = 1; r_block < config.num_r_blocks; ++r_block) {
      request.AddRequest(
          NormalizeRotation(
              config.num_slots,
              -static_cast<long long>(r_block * config.block_size)),
          ExpertLevel());
    }
    for (std::size_t step = 1;
         step < config.expert_layout.dims_per_ciphertext; step *= 2) {
      request.AddRequest(NormalizeRotation(
                             config.num_slots,
                             -static_cast<long long>(
                                 config.expert_layout.rank_stride * step)),
                         ExpertLevel());
    }
    for (std::size_t step = 1; step < config.top_t; step *= 2) {
      request.AddRequest(static_cast<int>(step), ProductLevel());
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
    if (!prepared) throw std::logic_error("RotAccCombine is not prepared");
    ValidateScoreMetadata(*context, config, scored_masks, score_level);
    if (expert_output_cts.size() !=
        config.num_experts * config.expert_layout.ciphertexts_per_expert) {
      throw std::invalid_argument("RotAccCombine expert ciphertext count mismatch");
    }
    for (const auto& expert : expert_output_cts) {
      if (utils::Level(*context, expert) != ExpertLevel()) {
        throw std::invalid_argument(
            "RotAccCombine expert outputs have the wrong level");
      }
    }

    std::vector<Ct> transposed(scored_masks.size());
    for (std::size_t index = 0; index < scored_masks.size(); ++index) {
      transpose->Evaluate(context, transposed[index], scored_masks[index],
                          interface.GetEvkMap());
    }
    if (debug_handler && !transposed.empty()) {
      debug_handler("CombineRotAcc:transposed_score_ct0", transposed.front());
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

    std::vector<Ct> output(
        config.num_c_blocks * config.expert_layout.num_dimension_shards);
    std::vector<std::uint8_t> initialized(output.size(), 0);
    const std::size_t period = config.block_size * config.block_size;
    utils::CkksOps ops(context, interface);
    for (std::size_t c_block = 0; c_block < config.num_c_blocks; ++c_block) {
      for (std::size_t token = 0; token < config.block_size; ++token) {
        std::vector<Ct> baby(config.num_r_blocks);
        for (std::size_t r_block = 0; r_block < config.num_r_blocks; ++r_block) {
          baby[r_block] = RotateOrCopy(
              canonical[c_block * config.num_r_blocks + r_block],
              static_cast<int>(token * config.block_size));
        }
        for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
          Ct full_score;
          std::uint8_t score_initialized = 0;
          for (std::size_t r_block = 0; r_block < config.num_r_blocks;
               ++r_block) {
            Ct aligned = RotateOrCopy(
                baby[r_block], static_cast<int>(expert * period));
            Ct selected;
            context->Mult(selected, aligned, first_block_mask);
            Ct clean;
            context->Rescale(clean, selected);
            if (r_block != 0) {
              clean = RotateOrCopy(
                  clean, NormalizeRotation(
                             config.num_slots,
                             -static_cast<long long>(r_block *
                                                     config.block_size)));
            }
            ops.Accumulate(full_score, score_initialized, std::move(clean));
          }
          for (std::size_t step = 1;
               step < config.expert_layout.dims_per_ciphertext;
               step *= 2) {
            Ct rotated = RotateOrCopy(
                full_score,
                NormalizeRotation(
                    config.num_slots,
                    -static_cast<long long>(
                        config.expert_layout.rank_stride * step)));
            Ct sum;
            context->Add(sum, full_score, rotated);
            full_score = std::move(sum);
          }
          if (debug_handler && c_block == 0 && token == 0 && expert == 0) {
            debug_handler("CombineRotAcc:tiled_score_b0_t0_e0", full_score);
          }

          for (std::size_t dimension_shard = 0;
               dimension_shard < config.expert_layout.num_dimension_shards;
               ++dimension_shard) {
            const std::size_t expert_ct =
                config.expert_layout.CiphertextIndex(0, dimension_shard);
            Ct product;
            context->HMult(
                product, full_score,
                expert_output_cts
                    [expert * config.expert_layout.ciphertexts_per_expert +
                     expert_ct],
                interface.GetMultiplicationKey(), true);
            for (std::size_t step = 1; step < config.top_t; step *= 2) {
              Ct rotated = RotateOrCopy(product, static_cast<int>(step));
              Ct sum;
              context->Add(sum, product, rotated);
              product = std::move(sum);
            }
            Ct masked;
            context->Mult(masked, product, pos0_mask);
            Ct placed;
            context->Rescale(placed, masked);
            if (token != 0) {
              placed = RotateOrCopy(
                  placed,
                  NormalizeRotation(config.num_slots,
                                    -static_cast<long long>(token)));
            }
            const std::size_t output_index =
                c_block * config.expert_layout.num_dimension_shards +
                dimension_shard;
            ops.Accumulate(output[output_index], initialized[output_index],
                           std::move(placed));
          }
        }
      }
    }
    if (debug_handler && !output.empty()) {
      debug_handler("CombineRotAcc:output_block0_ct0", output.front());
    }
    return output;
  }

  std::shared_ptr<BootContext<Word>> context;
  UserInterface<Word>& interface;
  CombineConfig config;
  CombineDebugHandler debug_handler;
  std::unique_ptr<utils::PreparedTransform> transpose;
  Plaintext<Word> first_block_mask;
  Plaintext<Word> pos0_mask;
  int score_level = -1;
  bool fused_schedule = false;
  EvkRequest rotation_requests;
  bool prepared = false;

  int TransposeOutputLevel() const {
    return score_level - (fused_schedule ? 0 : 1);
  }
  int ExpertLevel() const {
    return score_level - (fused_schedule ? 1 : 2);
  }
  int ProductLevel() const { return ExpertLevel() - 1; }
  int OutputLevel() const { return ProductLevel() - 1; }
};

RotAccCombine::RotAccCombine(std::shared_ptr<BootContext<Word>> context,
                             UserInterface<Word>& interface,
                             CombineConfig config,
                             CombineDebugHandler debug_handler)
    : impl_(std::make_unique<Impl>(std::move(context), interface,
                                   std::move(config),
                                   std::move(debug_handler))) {}

RotAccCombine::~RotAccCombine() = default;

void RotAccCombine::Prepare(const std::vector<Ct>& scored_masks) {
  impl_->Prepare(scored_masks);
}

std::vector<RotAccCombine::Ct> RotAccCombine::Evaluate(
    const std::vector<Ct>& scored_masks,
    const std::vector<Ct>& expert_output_cts) const {
  return impl_->Evaluate(scored_masks, expert_output_cts);
}

int RotAccCombine::InputScoreLevel() const { return impl_->score_level; }
int RotAccCombine::ExpertInputLevel() const { return impl_->ExpertLevel(); }
int RotAccCombine::OutputLevel() const { return impl_->OutputLevel(); }
const EvkRequest& RotAccCombine::RotationRequests() const {
  return impl_->rotation_requests;
}

}  // namespace cheddar::moe
