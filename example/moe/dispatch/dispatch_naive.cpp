#include "dispatch_naive.h"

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

StripedMatrix BuildPackedTranspose(const DispatchConfig& config) {
  utils::MatrixBuilder builder(static_cast<int>(config.num_slots));
  const std::size_t period = config.block_size * config.block_size;
  for (std::size_t local_block = 0; local_block < config.mask_blocks_per_ct;
       ++local_block) {
    const std::size_t cube_base = local_block * config.CubeSlots();
    for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
      const std::size_t expert_base = cube_base + expert * period;
      for (std::size_t row = 0; row < config.block_size; ++row) {
        for (std::size_t column = 0; column < config.block_size; ++column) {
          const std::size_t source =
              expert_base + row * config.block_size + column;
          const std::size_t target =
              expert_base + column * config.block_size + row;
          builder.Add(static_cast<int>(target), static_cast<int>(source), 1.0);
        }
      }
    }
  }
  return builder.Finish();
}

StripedMatrix BuildSequentialExtract(const DispatchConfig& config,
                                     std::size_t tokens_per_ct,
                                     std::size_t hidden_stride) {
  utils::MatrixBuilder builder(static_cast<int>(config.num_slots));
  for (std::size_t token = 0; token < tokens_per_ct; ++token) {
    builder.Add(static_cast<int>(token * hidden_stride),
                static_cast<int>(token * config.block_size), 1.0);
  }
  return builder.Finish();
}

void ValidateMasks(const BootContext<RoutingWord>& context,
                   const DispatchConfig& config,
                   const std::vector<Ciphertext<RoutingWord>>& masks,
                   int expected_level = -1) {
  if (masks.size() != config.num_mask_cts * config.num_r_blocks ||
      masks.empty()) {
    throw std::invalid_argument(
        "NaiveDispatch requires packed RoutingResult::rank_masks");
  }
  const int level = context.param_.NPToLevel(masks.front().GetNP());
  if (level < 4 || (expected_level >= 0 && level != expected_level)) {
    throw std::invalid_argument("NaiveDispatch rank-mask level mismatch");
  }
  for (const auto& mask : masks) {
    if (context.param_.NPToLevel(mask.GetNP()) != level) {
      throw std::invalid_argument(
          "NaiveDispatch rank masks have inconsistent levels");
    }
  }
}

}  // namespace

class NaiveDispatch::Impl {
 public:
  Impl(std::shared_ptr<BootContext<Word>> context,
       UserInterface<Word>& interface, DispatchConfig config,
       DispatchDebugHandler debug_handler)
      : context(std::move(context)),
        interface(interface),
        config(std::move(config)),
        debug_handler(std::move(debug_handler)) {
    this->config.Validate();
    hidden_stride = this->config.SequentialHiddenStride();
    tokens_per_ct = this->config.SequentialTokensPerCiphertext();
    if (tokens_per_ct == 0 || this->config.block_size % tokens_per_ct != 0 ||
        (tokens_per_ct & (tokens_per_ct - 1)) != 0) {
      throw std::invalid_argument(
          "NaiveDispatch requires power-of-two tokens_per_ct dividing "
          "block_size");
    }
    token_cts_per_block = this->config.block_size / tokens_per_ct;
    num_token_cts = this->config.NumSequentialTokenCiphertexts();
  }

  void Prepare(const std::vector<Ct>& rank_masks) {
    ValidateMasks(*context, config, rank_masks);
    mask_level = utils::Level(*context, rank_masks.front());
    transpose = std::make_unique<utils::PreparedTransform>(
        context, BuildPackedTranspose(config), mask_level);
    extract = std::make_unique<utils::PreparedTransform>(
        context, BuildSequentialExtract(config, tokens_per_ct, hidden_stride),
        mask_level - 1);

    EvkRequest request;
    transpose->AddRequiredRotations(request);
    extract->AddRequiredRotations(request);
    const std::size_t period = config.block_size * config.block_size;
    for (std::size_t mask_ct = 0; mask_ct < config.num_mask_cts; ++mask_ct) {
      for (std::size_t local = 1; local < config.MaskLogicalBlockCount(mask_ct);
           ++local) {
        request.AddRequest(static_cast<int>(local * config.CubeSlots()),
                           mask_level - 1);
      }
    }
    for (std::size_t local_rank = 1; local_rank < config.block_size;
         ++local_rank) {
      request.AddRequest(static_cast<int>(local_rank), mask_level - 1);
    }
    for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
      for (std::size_t sub = 0; sub < token_cts_per_block; ++sub) {
        const std::size_t giant =
            expert * period + sub * tokens_per_ct * config.block_size;
        if (giant != 0) {
          request.AddRequest(static_cast<int>(giant), mask_level - 1);
        }
      }
    }
    for (std::size_t step = 1; step < hidden_stride; step *= 2) {
      request.AddRequest(
          NormalizeRotation(config.num_slots, -static_cast<long long>(step)),
          mask_level - 2);
    }
    for (std::size_t step = 1; step < tokens_per_ct; step *= 2) {
      request.AddRequest(static_cast<int>(step * hidden_stride),
                         mask_level - 3);
    }
    interface.PrepareRotationKey(request);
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
    if (!prepared) throw std::logic_error("NaiveDispatch is not prepared");
    ValidateMasks(*context, config, rank_masks, mask_level);
    if (token_cts.size() != num_token_cts) {
      throw std::invalid_argument(
          "NaiveDispatch sequential token ciphertext count mismatch");
    }
    for (const auto& token : token_cts) {
      if (utils::Level(*context, token) != mask_level - 2) {
        throw std::invalid_argument(
            "NaiveDispatch token inputs must be LevelDown to rank-mask level - "
            "2");
      }
    }

    std::vector<Ct> transposed(rank_masks.size());
    for (std::size_t index = 0; index < rank_masks.size(); ++index) {
      transpose->Evaluate(context, transposed[index], rank_masks[index],
                          interface.GetEvkMap());
    }
    if (debug_handler && !transposed.empty()) {
      debug_handler("DispatchNaive:transposed_mask_ct0", transposed.front());
    }

    // The packed transpose is identical in every cube, so local cubes can be
    // canonicalized afterwards without another plaintext transform or level.
    std::vector<Ct> canonical_masks(config.num_c_blocks * config.num_r_blocks);
    for (std::size_t c_block = 0; c_block < config.num_c_blocks; ++c_block) {
      const std::size_t mask_ct = c_block / config.mask_blocks_per_ct;
      const std::size_t local = c_block % config.mask_blocks_per_ct;
      for (std::size_t r_block = 0; r_block < config.num_r_blocks; ++r_block) {
        const std::size_t input_index =
            mask_ct * config.num_r_blocks + r_block;
        canonical_masks[c_block * config.num_r_blocks + r_block] =
            RotateOrCopy(transposed[input_index],
                         static_cast<int>(local * config.CubeSlots()));
      }
    }

    std::vector<Ct> outputs(config.num_experts * config.top_t);
    const std::size_t period = config.block_size * config.block_size;
    for (std::size_t rank = 0; rank < config.top_t; ++rank) {
      const std::size_t r_block = rank / config.block_size;
      const std::size_t local_rank = rank % config.block_size;
      std::vector<Ct> baby_masks(config.num_c_blocks);
      for (std::size_t c_block = 0; c_block < config.num_c_blocks; ++c_block) {
        baby_masks[c_block] = RotateOrCopy(
            canonical_masks[c_block * config.num_r_blocks + r_block],
            static_cast<int>(local_rank));
      }

      for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
        Ct accumulated;
        std::uint8_t initialized = 0;
        for (std::size_t token_ct = 0; token_ct < num_token_cts; ++token_ct) {
          const std::size_t c_block = token_ct / token_cts_per_block;
          const std::size_t sub = token_ct % token_cts_per_block;
          const int giant_rotation = static_cast<int>(
              expert * period + sub * tokens_per_ct * config.block_size);
          Ct source = RotateOrCopy(baby_masks[c_block], giant_rotation);
          Ct expanded;
          extract->Evaluate(context, expanded, source, interface.GetEvkMap());
          for (std::size_t step = 1; step < hidden_stride; step *= 2) {
            const int rotation = NormalizeRotation(
                config.num_slots, -static_cast<long long>(step));
            Ct rotated = RotateOrCopy(expanded, rotation);
            Ct sum;
            context->Add(sum, expanded, rotated);
            expanded = std::move(sum);
          }
          Ct product;
          context->HMult(product, expanded, token_cts[token_ct],
                         interface.GetMultiplicationKey());
          utils::CkksOps(context, interface)
              .Accumulate(accumulated, initialized, std::move(product));
        }
        for (std::size_t step = 1; step < tokens_per_ct; step *= 2) {
          Ct rotated = RotateOrCopy(
              accumulated, static_cast<int>(step * hidden_stride));
          Ct sum;
          context->Add(sum, accumulated, rotated);
          accumulated = std::move(sum);
        }
        outputs[expert * config.top_t + rank] = std::move(accumulated);
      }
    }
    if (debug_handler && !outputs.empty()) {
      debug_handler("DispatchNaive:output_e0_r0", outputs.front());
    }
    return outputs;
  }

  std::shared_ptr<BootContext<Word>> context;
  UserInterface<Word>& interface;
  DispatchConfig config;
  DispatchDebugHandler debug_handler;
  std::unique_ptr<utils::PreparedTransform> transpose;
  std::unique_ptr<utils::PreparedTransform> extract;
  std::size_t tokens_per_ct = 0;
  std::size_t hidden_stride = 0;
  std::size_t token_cts_per_block = 0;
  std::size_t num_token_cts = 0;
  int mask_level = -1;
  bool prepared = false;
};

NaiveDispatch::NaiveDispatch(std::shared_ptr<BootContext<Word>> context,
                             UserInterface<Word>& interface,
                             DispatchConfig config,
                             DispatchDebugHandler debug_handler)
    : impl_(std::make_unique<Impl>(std::move(context), interface,
                                   std::move(config),
                                   std::move(debug_handler))) {}

NaiveDispatch::~NaiveDispatch() = default;

void NaiveDispatch::Prepare(const std::vector<Ct>& rank_masks) {
  impl_->Prepare(rank_masks);
}

std::vector<NaiveDispatch::Ct> NaiveDispatch::Evaluate(
    const std::vector<Ct>& rank_masks,
    const std::vector<Ct>& sequential_token_cts) const {
  return impl_->Evaluate(rank_masks, sequential_token_cts);
}

std::size_t NaiveDispatch::TokensPerCiphertext() const {
  return impl_->tokens_per_ct;
}
std::size_t NaiveDispatch::NumTokenCiphertexts() const {
  return impl_->num_token_cts;
}
int NaiveDispatch::InputMaskLevel() const { return impl_->mask_level; }
int NaiveDispatch::OutputLevel() const { return impl_->mask_level - 3; }

}  // namespace cheddar::moe
