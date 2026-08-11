#include "dispatch.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/layout.h"
#include "common/utils.h"

namespace cheddar::moe {
namespace {

std::size_t DeriveBlockSize(std::size_t slots, std::size_t experts) {
  return FloorPowerOfTwoSqrt(slots, experts, "Dispatch block");
}

int NormalizeRotation(std::size_t slots, long long rotation) {
  const long long modulus = static_cast<long long>(slots);
  rotation %= modulus;
  if (rotation < 0) rotation += modulus;
  return static_cast<int>(rotation);
}

void ValidateMaskMetadata(const BootContext<RoutingWord>& context,
                          const std::vector<Ciphertext<RoutingWord>>& masks,
                          std::size_t expected) {
  if (masks.size() != expected || masks.empty()) {
    throw std::invalid_argument("Dispatch expects " + std::to_string(expected) +
                                " packed routing rank masks, got " +
                                std::to_string(masks.size()));
  }
  const int level = context.param_.NPToLevel(masks.front().GetNP());
  const auto np = masks.front().GetNP();
  const double scale = masks.front().GetScale();
  if (level < 4) {
    throw std::invalid_argument("Dispatch requires rank-mask level >= 4, got " +
                                std::to_string(level));
  }
  for (const auto& mask : masks) {
    const auto current = mask.GetNP();
    if (context.param_.NPToLevel(current) != level ||
        current.num_main_ != np.num_main_ || current.num_ter_ != np.num_ter_ ||
        current.num_aux_ != np.num_aux_) {
      throw std::invalid_argument(
          "Dispatch rank masks must have identical level and NP");
    }
    const double relative =
        std::abs(mask.GetScale() - scale) / std::max(1.0, std::abs(scale));
    if (relative > 1e-6) {
      throw std::invalid_argument(
          "Dispatch rank masks must have identical scale");
    }
  }
}

}  // namespace

void DispatchConfig::Init() {
  if (sequence_length == 0 || num_experts == 0 || hidden_size == 0 ||
      top_k == 0 || capacity_factor_numerator == 0 ||
      capacity_factor_denominator == 0 || num_slots == 0) {
    throw std::invalid_argument("DispatchConfig values must be positive");
  }
  top_t = top_t_override == 0
              ? ComputeCapacity(top_k, sequence_length, num_experts,
                                {capacity_factor_numerator,
                                 capacity_factor_denominator})
                    .quotient
              : top_t_override;
  if (top_t == 0) {
    throw std::invalid_argument("DispatchConfig derived zero TopT");
  }
  block_size = DeriveBlockSize(num_slots, num_experts);
  dims_per_ct = num_slots / sequence_length;
  if (dims_per_ct == 0) {
    throw std::invalid_argument(
        "DispatchConfig requires num_slots >= sequence_length");
  }
  num_token_cts = CeilDiv(hidden_size, dims_per_ct);
  num_c_blocks = CeilDiv(sequence_length, block_size);
  num_r_blocks = CeilDiv(top_t, block_size);
  const std::size_t cube_slots = CheckedMultiply(
      CheckedMultiply(num_experts, block_size, "Dispatch cube footprint"),
      block_size, "Dispatch cube footprint");
  if (cube_slots > num_slots) {
    throw std::invalid_argument("Dispatch cube footprint exceeds num_slots");
  }
  mask_blocks_per_ct = num_slots / cube_slots;
  num_mask_cts = CeilDiv(num_c_blocks, mask_blocks_per_ct);
  expert_layout = PlanSparseExpertLayout(
      num_slots, hidden_size, top_t, block_size, expert_layout_policy);
  Validate();
}

void DispatchConfig::Validate() const {
  if (!IsPowerOfTwo(sequence_length) || !IsPowerOfTwo(num_experts) ||
      !IsPowerOfTwo(block_size) || !IsPowerOfTwo(top_t)) {
    throw std::invalid_argument(
        "Dispatch physical sequence, expert, block, and TopT sizes must be "
        "powers of two");
  }
  if (top_t == 0 || top_t > sequence_length || block_size == 0 ||
      mask_blocks_per_ct == 0 || dims_per_ct == 0 ||
      num_slots % sequence_length != 0 || num_slots % top_t != 0 ||
      dims_per_ct % block_size != 0 ||
      expert_layout.dims_per_ciphertext % dims_per_ct != 0) {
    throw std::invalid_argument(
        "DispatchConfig has incompatible slot divisibility");
  }
}

std::size_t DispatchConfig::TokenCiphertextsPerDimensionShard() const {
  return expert_layout.dims_per_ciphertext / dims_per_ct;
}

std::size_t DispatchConfig::CubeSlots() const {
  return CheckedMultiply(
      CheckedMultiply(num_experts, block_size, "Dispatch cube footprint"),
      block_size, "Dispatch cube footprint");
}

std::size_t DispatchConfig::MaskLogicalBlockCount(std::size_t mask_ct) const {
  const std::size_t first = mask_ct * mask_blocks_per_ct;
  return first >= num_c_blocks
             ? 0
             : std::min(mask_blocks_per_ct, num_c_blocks - first);
}

std::size_t DispatchConfig::SequentialHiddenStride() const {
  return NextPowerOfTwo(hidden_size, "Dispatch sequential hidden stride");
}

std::size_t DispatchConfig::SequentialTokensPerCiphertext() const {
  return num_slots / SequentialHiddenStride();
}

std::size_t DispatchConfig::NumSequentialTokenCiphertexts() const {
  const std::size_t tokens_per_ct = SequentialTokensPerCiphertext();
  if (tokens_per_ct == 0) {
    throw std::invalid_argument(
        "Dispatch sequential hidden stride exceeds num_slots");
  }
  return CeilDiv(sequence_length, tokens_per_ct);
}

RankAssignment MakeSyntheticAssignment(const DispatchConfig& config,
                                       std::uint32_t seed) {
  std::mt19937 generator(seed);
  RankAssignment assignment(config.num_experts,
                            std::vector<int>(config.top_t, -1));
  const std::size_t active_experts =
      config.num_experts_model == 0 ? config.num_experts
                                    : config.num_experts_model;
  const std::size_t active_top_t =
      config.top_t_model == 0 ? config.top_t : config.top_t_model;
  for (std::size_t expert = 0; expert < active_experts; ++expert) {
    std::vector<int> tokens(config.sequence_length);
    std::iota(tokens.begin(), tokens.end(), 0);
    std::shuffle(tokens.begin(), tokens.end(), generator);
    // Leave deterministic empty ranks so zero-output behavior is exercised.
    const std::size_t used =
        active_top_t > expert % 3 ? active_top_t - (expert % 3) : 0;
    for (std::size_t rank = 0; rank < used; ++rank) {
      assignment[expert][rank] = tokens[rank];
    }
  }
  return assignment;
}

std::vector<std::vector<Complex>> PackRankMasks(
    const DispatchConfig& config, const RankAssignment& assignment) {
  if (assignment.size() != config.num_experts) {
    throw std::invalid_argument("PackRankMasks expert count mismatch");
  }
  std::vector<std::vector<Complex>> result(
      config.num_mask_cts * config.num_r_blocks,
      std::vector<Complex>(config.num_slots, Complex{0.0, 0.0}));
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    if (assignment[expert].size() != config.top_t) {
      throw std::invalid_argument("PackRankMasks rank count mismatch");
    }
    for (std::size_t rank = 0; rank < config.top_t; ++rank) {
      const int token_value = assignment[expert][rank];
      if (token_value < 0) continue;
      const auto token = static_cast<std::size_t>(token_value);
      if (token >= config.sequence_length) {
        throw std::invalid_argument("PackRankMasks token out of range");
      }
      const std::size_t c_block = token / config.block_size;
      const std::size_t mask_ct = c_block / config.mask_blocks_per_ct;
      const std::size_t local_block = c_block % config.mask_blocks_per_ct;
      const std::size_t r_block = rank / config.block_size;
      const std::size_t local_rank = rank % config.block_size;
      const std::size_t slot = local_block * config.CubeSlots() +
                               expert * config.block_size * config.block_size +
                               local_rank * config.block_size +
                               token % config.block_size;
      result[mask_ct * config.num_r_blocks + r_block][slot] = 1.0;
    }
  }
  return result;
}

std::vector<std::vector<Complex>> PackInterleavedTokens(
    const DispatchConfig& config, const Embeddings& embeddings) {
  if (embeddings.size() != config.sequence_length) {
    throw std::invalid_argument("PackInterleavedTokens token count mismatch");
  }
  std::vector<std::vector<Complex>> result(
      config.num_token_cts,
      std::vector<Complex>(config.num_slots, Complex{0.0, 0.0}));
  for (std::size_t token = 0; token < config.sequence_length; ++token) {
    if (embeddings[token].size() != config.hidden_size) {
      throw std::invalid_argument("PackInterleavedTokens hidden size mismatch");
    }
    for (std::size_t dim = 0; dim < config.hidden_size; ++dim) {
      const std::size_t ct = dim / config.dims_per_ct;
      const std::size_t local_dim = dim % config.dims_per_ct;
      result[ct][local_dim * config.sequence_length + token] =
          embeddings[token][dim];
    }
  }
  return result;
}

std::vector<std::vector<Complex>> PackSequentialTokens(
    const DispatchConfig& config, const Embeddings& embeddings) {
  if (embeddings.size() != config.sequence_length) {
    throw std::invalid_argument("PackSequentialTokens token count mismatch");
  }
  const std::size_t hidden_stride = config.SequentialHiddenStride();
  const std::size_t tokens_per_ct = config.SequentialTokensPerCiphertext();
  if (tokens_per_ct == 0) {
    throw std::invalid_argument(
        "PackSequentialTokens hidden stride exceeds num_slots");
  }
  std::vector<std::vector<Complex>> result(
      config.NumSequentialTokenCiphertexts(),
      std::vector<Complex>(config.num_slots, Complex{0.0, 0.0}));
  for (std::size_t token = 0; token < config.sequence_length; ++token) {
    if (embeddings[token].size() != config.hidden_size) {
      throw std::invalid_argument(
          "PackSequentialTokens hidden size mismatch");
    }
    for (std::size_t dim = 0; dim < config.hidden_size; ++dim) {
      result[token / tokens_per_ct]
            [(token % tokens_per_ct) * hidden_stride + dim] =
                embeddings[token][dim];
    }
  }
  return result;
}

void ValidateDispatchLayouts(const DispatchConfig& config) {
  config.Validate();
  const auto assignment = MakeSyntheticAssignment(config);
  const auto packed = PackRankMasks(config, assignment);
  if (packed.size() != config.num_mask_cts * config.num_r_blocks) {
    throw std::logic_error("Packed rank-mask ciphertext count mismatch");
  }
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t rank = 0; rank < config.top_t; ++rank) {
      const int token = assignment[expert][rank];
      if (token < 0) continue;
      const std::size_t c_block =
          static_cast<std::size_t>(token) / config.block_size;
      const std::size_t mask_ct = c_block / config.mask_blocks_per_ct;
      const std::size_t local_block = c_block % config.mask_blocks_per_ct;
      const std::size_t slot =
          local_block * config.CubeSlots() +
          expert * config.block_size * config.block_size +
          (rank % config.block_size) * config.block_size +
          static_cast<std::size_t>(token) % config.block_size;
      const std::size_t r_block = rank / config.block_size;
      if (std::abs(
              packed[mask_ct * config.num_r_blocks + r_block][slot].real() -
              1.0) >
          1e-12) {
        throw std::logic_error("Packed rank-mask slot map mismatch");
      }
    }
  }
}

class RotAccDispatch::Impl {
 public:
  Impl(std::shared_ptr<BootContext<Word>> context,
       UserInterface<Word>& interface, DispatchConfig config,
       DispatchDebugHandler debug_handler)
      : context(std::move(context)),
        interface(interface),
        config(std::move(config)),
        debug_handler(std::move(debug_handler)) {
    this->config.Validate();
    if (this->config.expert_layout.policy !=
        SparseExpertLayoutPolicy::kLegacyDimensionMajor) {
      throw std::invalid_argument(
          "RotAcc Dispatch currently supports only the legacy sparse Expert "
          "layout");
    }
  }

  void Prepare(const std::vector<Ct>& rank_masks) {
    ValidateMaskMetadata(*context, rank_masks,
                         config.num_mask_cts * config.num_r_blocks);
    mask_level = utils::Level(*context, rank_masks.front());
    mask_scale = rank_masks.front().GetScale();

    std::vector<Complex> first(config.num_slots, Complex{0.0, 0.0});
    for (std::size_t i = 0; i < config.block_size; ++i) first[i] = 1.0;
    context->encoder_.Encode(first_block_mask, mask_level,
                             context->param_.GetRescalePrimeProd(mask_level),
                             first);

    std::vector<Complex> pos0(config.num_slots, Complex{0.0, 0.0});
    for (std::size_t dim = 0; dim < config.dims_per_ct; ++dim) {
      pos0[dim * config.sequence_length] = 1.0;
    }
    context->encoder_.Encode(
        pos0_mask, mask_level - 2,
        context->param_.GetRescalePrimeProd(mask_level - 2), pos0);

    EvkRequest request;
    const std::size_t period = config.block_size * config.block_size;
    for (std::size_t mask_ct = 0; mask_ct < config.num_mask_cts; ++mask_ct) {
      for (std::size_t local = 1; local < config.MaskLogicalBlockCount(mask_ct);
           ++local) {
        request.AddRequest(static_cast<int>(local * config.CubeSlots()),
                           mask_level);
      }
    }
    for (std::size_t local_rank = 1; local_rank < config.block_size;
         ++local_rank) {
      request.AddRequest(static_cast<int>(local_rank * config.block_size),
                         mask_level);
    }
    for (std::size_t expert = 1; expert < config.num_experts; ++expert) {
      request.AddRequest(static_cast<int>(expert * period), mask_level);
    }
    for (std::size_t c_block = 1; c_block < config.num_c_blocks; ++c_block) {
      request.AddRequest(
          NormalizeRotation(config.num_slots, -static_cast<long long>(
                                                  c_block * config.block_size)),
          mask_level - 1);
    }
    for (std::size_t step = config.sequence_length; step < config.num_slots;
         step *= 2) {
      request.AddRequest(
          NormalizeRotation(config.num_slots, -static_cast<long long>(step)),
          mask_level - 1);
    }
    for (std::size_t step = 1; step < config.sequence_length; step *= 2) {
      request.AddRequest(static_cast<int>(step), mask_level - 2);
    }
    for (std::size_t rank = 1; rank < config.top_t; ++rank) {
      request.AddRequest(
          NormalizeRotation(config.num_slots, -static_cast<long long>(rank)),
          mask_level - 3);
    }
    for (std::size_t lane = 1;
         lane < config.TokenCiphertextsPerDimensionShard(); ++lane) {
      request.AddRequest(
          NormalizeRotation(config.num_slots,
                            -static_cast<long long>(
                                lane * config.expert_layout.rank_stride)),
          mask_level - 3);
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
      context->HRot(result, input, interface.GetRotationKey(rotation),
                    rotation);
    }
    return result;
  }

  std::vector<Ct> Evaluate(const std::vector<Ct>& rank_masks,
                           const std::vector<Ct>& token_cts) const {
    if (!prepared) throw std::logic_error("RotAccDispatch is not prepared");
    ValidateMaskMetadata(*context, rank_masks,
                         config.num_mask_cts * config.num_r_blocks);
    if (token_cts.size() != config.num_token_cts) {
      throw std::invalid_argument("RotAcc token ciphertext count mismatch");
    }
    for (const auto& token : token_cts) {
      if (utils::Level(*context, token) != mask_level - 1) {
        throw std::invalid_argument(
            "RotAcc token inputs must be LevelDown to rank-mask level - 1");
      }
    }

    std::vector<Ct> outputs(config.num_experts * config.num_token_cts);
    std::vector<std::uint8_t> initialized(outputs.size(), 0);
    const std::size_t period = config.block_size * config.block_size;

    // Canonicalize each logical C-block without consuming a level. Other
    // packed cubes remain outside the first block selected below.
    std::vector<Ct> canonical_masks(config.num_c_blocks * config.num_r_blocks);
    for (std::size_t c_block = 0; c_block < config.num_c_blocks; ++c_block) {
      const std::size_t mask_ct = c_block / config.mask_blocks_per_ct;
      const std::size_t local = c_block % config.mask_blocks_per_ct;
      for (std::size_t r_block = 0; r_block < config.num_r_blocks; ++r_block) {
        const std::size_t input_index =
            mask_ct * config.num_r_blocks + r_block;
        canonical_masks[c_block * config.num_r_blocks + r_block] =
            RotateOrCopy(rank_masks[input_index],
                         static_cast<int>(local * config.CubeSlots()));
      }
    }

    for (std::size_t rank = 0; rank < config.top_t; ++rank) {
      const std::size_t r_block = rank / config.block_size;
      const std::size_t local_rank = rank % config.block_size;
      std::vector<Ct> baby_masks(config.num_c_blocks);
      const int baby_rotation =
          static_cast<int>(local_rank * config.block_size);
      for (std::size_t c_block = 0; c_block < config.num_c_blocks; ++c_block) {
        baby_masks[c_block] = RotateOrCopy(
            canonical_masks[c_block * config.num_r_blocks + r_block],
            baby_rotation);
      }

      for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
        Ct stitched;
        std::uint8_t stitched_initialized = 0;
        const int giant_rotation = static_cast<int>(expert * period);
        for (std::size_t c_block = 0; c_block < config.num_c_blocks;
             ++c_block) {
          Ct aligned = RotateOrCopy(baby_masks[c_block], giant_rotation);
          Ct selected;
          context->Mult(selected, aligned, first_block_mask);
          Ct extracted;
          context->Rescale(extracted, selected);
          if (c_block != 0) {
            const int rotation = NormalizeRotation(
                config.num_slots,
                -static_cast<long long>(c_block * config.block_size));
            extracted = RotateOrCopy(extracted, rotation);
          }
          utils::CkksOps(context, interface)
              .Accumulate(stitched, stitched_initialized, std::move(extracted));
        }

        for (std::size_t step = config.sequence_length; step < config.num_slots;
             step *= 2) {
          const int rotation = NormalizeRotation(config.num_slots,
                                                 -static_cast<long long>(step));
          Ct rotated = RotateOrCopy(stitched, rotation);
          Ct sum;
          context->Add(sum, stitched, rotated);
          stitched = std::move(sum);
        }
        if (debug_handler && expert == 0 && rank == 0) {
          debug_handler("DispatchRotAcc:tiled_mask_e0_r0", stitched);
        }

        for (std::size_t token_ct = 0; token_ct < config.num_token_cts;
             ++token_ct) {
          Ct product;
          context->HMult(product, stitched, token_cts[token_ct],
                         interface.GetMultiplicationKey());
          for (std::size_t step = 1; step < config.sequence_length; step *= 2) {
            Ct rotated = RotateOrCopy(product, static_cast<int>(step));
            Ct sum;
            context->Add(sum, product, rotated);
            product = std::move(sum);
          }
          Ct masked;
          context->Mult(masked, product, pos0_mask);
          Ct placed;
          context->Rescale(placed, masked);
          if (rank != 0) {
            placed = RotateOrCopy(
                placed, NormalizeRotation(config.num_slots,
                                          -static_cast<long long>(rank)));
          }
          const std::size_t output = expert * config.num_token_cts + token_ct;
          utils::CkksOps(context, interface)
              .Accumulate(outputs[output], initialized[output],
                          std::move(placed));
        }
      }
    }
    if (debug_handler && !outputs.empty()) {
      debug_handler("DispatchRotAcc:raw_output_e0_ct0", outputs.front());
    }
    return outputs;
  }

  std::vector<Ct> Compact(const std::vector<Ct>& dispatch_cts) const {
    if (!prepared) throw std::logic_error("RotAccDispatch is not prepared");
    if (dispatch_cts.size() != config.num_experts * config.num_token_cts) {
      throw std::invalid_argument("RotAcc compact input count mismatch");
    }
    std::vector<Ct> compact(config.num_experts *
                            config.expert_layout.ciphertexts_per_expert);
    std::vector<std::uint8_t> initialized(compact.size(), 0);
    for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
      for (std::size_t token_ct = 0; token_ct < config.num_token_cts;
           ++token_ct) {
        const std::size_t lane =
            token_ct % config.TokenCiphertextsPerDimensionShard();
        const std::size_t dimension_shard =
            token_ct / config.TokenCiphertextsPerDimensionShard();
        Ct contribution;
        const auto& input =
            dispatch_cts[expert * config.num_token_cts + token_ct];
        if (lane == 0) {
          context->Copy(contribution, input);
        } else {
          const int rotation = NormalizeRotation(
              config.num_slots,
              -static_cast<long long>(lane * config.expert_layout.rank_stride));
          context->HRot(contribution, input, interface.GetRotationKey(rotation),
                        rotation);
        }
        const std::size_t expert_ct =
            config.expert_layout.CiphertextIndex(0, dimension_shard);
        const std::size_t output =
            expert * config.expert_layout.ciphertexts_per_expert + expert_ct;
        utils::CkksOps(context, interface)
            .Accumulate(compact[output], initialized[output],
                        std::move(contribution));
      }
    }
    if (debug_handler && !compact.empty()) {
      debug_handler("DispatchRotAcc:compact_output_e0_ct0", compact.front());
    }
    return compact;
  }

  std::shared_ptr<BootContext<Word>> context;
  UserInterface<Word>& interface;
  DispatchConfig config;
  DispatchDebugHandler debug_handler;
  Plaintext<Word> first_block_mask;
  Plaintext<Word> pos0_mask;
  int mask_level = -1;
  double mask_scale = 0.0;
  EvkRequest rotation_requests;
  bool prepared = false;
};

RotAccDispatch::RotAccDispatch(std::shared_ptr<BootContext<Word>> context,
                               UserInterface<Word>& interface,
                               DispatchConfig config,
                               DispatchDebugHandler debug_handler)
    : impl_(std::make_unique<Impl>(std::move(context), interface,
                                   std::move(config),
                                   std::move(debug_handler))) {}

RotAccDispatch::~RotAccDispatch() = default;

void RotAccDispatch::Prepare(const std::vector<Ct>& rank_masks) {
  impl_->Prepare(rank_masks);
}

std::vector<RotAccDispatch::Ct> RotAccDispatch::Evaluate(
    const std::vector<Ct>& rank_masks, const std::vector<Ct>& token_cts) const {
  return impl_->Evaluate(rank_masks, token_cts);
}

std::vector<RotAccDispatch::Ct> RotAccDispatch::CompactToExpertInput(
    const std::vector<Ct>& dispatch_cts) const {
  return impl_->Compact(dispatch_cts);
}

int RotAccDispatch::InputMaskLevel() const { return impl_->mask_level; }
int RotAccDispatch::OutputLevel() const { return impl_->mask_level - 3; }
const EvkRequest& RotAccDispatch::RotationRequests() const {
  return impl_->rotation_requests;
}

}  // namespace cheddar::moe
