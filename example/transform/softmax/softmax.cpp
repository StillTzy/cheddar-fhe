#include "softmax/softmax.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "common/numerical.h"
#include "extension/EvalPoly.h"

namespace cheddar::transform {

void AttentionSoftmaxConfig::Validate() const {
  if (!(logit_range > 0.0) || exp_degree != 15 || inverse_degree != 15) {
    throw std::invalid_argument("invalid attention Softmax polynomial contract");
  }
}

class AttentionSoftmax::Impl {
 public:
  Impl(std::shared_ptr<BootContext<Word>> context,
       UserInterface<Word>& interface, TransformerLayout layout,
       AttentionSoftmaxConfig config)
      : context(std::move(context)),
        interface(interface),
        layout(std::move(layout)),
        config(std::move(config)) {
    if (!this->context) {
      throw std::invalid_argument("attention Softmax context is null");
    }
    this->config.Validate();
  }

  StripedMatrix BuildNormalizedRowSum(std::size_t ciphertext) const {
    MatrixBuilder builder(layout.slots);
    const std::size_t active_heads = layout.ActiveScoreHeads(ciphertext);
    const double exp_min = std::exp(-config.logit_range);
    const double exp_max = std::exp(config.logit_range);
    const double sum_min = layout.shape.sequence_length * exp_min;
    const double sum_max = layout.shape.sequence_length * exp_max;
    const double coefficient = 2.0 / (sum_max - sum_min);
    const std::size_t period = layout.shape.sequence_length *
                               layout.shape.sequence_length;
    for (std::size_t local_head = 0; local_head < active_heads; ++local_head) {
      const std::size_t base = local_head * period;
      for (std::size_t query = 0; query < layout.shape.sequence_length;
           ++query) {
        for (std::size_t target_key = 0;
             target_key < layout.shape.sequence_length; ++target_key) {
          const std::size_t target =
              base + target_key * layout.shape.sequence_length + query;
          for (std::size_t source_key = 0;
               source_key < layout.shape.sequence_length; ++source_key) {
            builder.Add(target,
                        base + source_key * layout.shape.sequence_length +
                            query,
                        coefficient);
          }
        }
      }
    }
    return builder.Finish();
  }

  void Prepare(int level, double scale) {
    if (level < 10 || !(scale > 1.0)) {
      throw std::invalid_argument(
          "attention Softmax input metadata is insufficient");
    }
    context->PrepareEvalMod();
    context->PrepareEvalSpecialFFT(static_cast<int>(layout.slots),
                                   BootVariant::kNormal);
    const auto exp_coefficients = ChebyshevCoefficients(
        config.exp_degree, -1.0, 1.0,
        [this](double normalized) {
          return std::exp(config.logit_range * normalized);
        });
    exp = std::make_unique<EvalPoly<Word>>(
        exp_coefficients, level, scale, scale, true,
        /*preserve_degree=*/true);
    exp->Compile(context);
    exp_output_level = level - 4;
    if (exp_output_level < 3) {
      throw std::invalid_argument(
          "attention Softmax exp leaves insufficient reduction levels");
    }

    masks.resize(layout.score_cts);
    row_sums.clear();
    row_offsets.resize(layout.score_cts);
    requests.clear();
    const double mask_scale =
        context->param_.GetRescalePrimeProd(exp_output_level);
    const double exp_min = std::exp(-config.logit_range);
    const double exp_max = std::exp(config.logit_range);
    const double sum_min = layout.shape.sequence_length * exp_min;
    const double sum_max = layout.shape.sequence_length * exp_max;
    const double offset = -(sum_max + sum_min) / (sum_max - sum_min);
    const double boot_input_scale = context->param_.GetScale(0);
    const int row_sum_input_level = exp_output_level - 1;
    const double row_sum_plaintext_scale =
        context->param_.GetRescalePrimeProd(row_sum_input_level) *
        boot_input_scale / scale;
    if (!(row_sum_plaintext_scale > 1.0)) {
      throw std::invalid_argument(
          "attention Softmax boot scale alignment is not representable");
    }
    for (std::size_t ciphertext = 0; ciphertext < layout.score_cts;
         ++ciphertext) {
      std::vector<Complex> mask(layout.slots, Complex{0.0, 0.0});
      const std::size_t active_heads = layout.ActiveScoreHeads(ciphertext);
      const std::size_t active_slots =
          active_heads * layout.shape.sequence_length *
          layout.shape.sequence_length;
      std::fill_n(mask.begin(), active_slots, Complex{1.0, 0.0});
      context->encoder_.Encode(masks[ciphertext], exp_output_level, mask_scale,
                               mask);
      row_sums.push_back(std::make_unique<PreparedTransform>(
          context, BuildNormalizedRowSum(ciphertext), row_sum_input_level,
          /*rescale_output=*/true, row_sum_plaintext_scale));
      row_sums.back()->AddRequiredRotations(requests);
      context->encoder_.EncodeConstant(row_offsets[ciphertext],
                                       exp_output_level - 2, boot_input_scale,
                                       offset);
    }

    const int fresh_level = context->boot_param_.GetEndLevel();
    const double fresh_scale = context->param_.GetScale(fresh_level);
    constexpr double kBootstrapScaleFactor = 16.0;
    const int normalized_sum_level = exp_output_level - 2;
    context->encoder_.EncodeConstant(
        before_boot_scale, normalized_sum_level,
        context->param_.GetRescalePrimeProd(normalized_sum_level),
        1.0 / kBootstrapScaleFactor);
    context->encoder_.EncodeConstant(
        after_boot_scale, fresh_level,
        context->param_.GetRescalePrimeProd(fresh_level),
        kBootstrapScaleFactor);
    const int inverse_input_level = fresh_level - 1;
    const double midpoint = 0.5 * (sum_min + sum_max);
    const double radius = 0.5 * (sum_max - sum_min);
    const auto inverse_coefficients = ChebyshevCoefficients(
        config.inverse_degree, -1.0, 1.0,
        [midpoint, radius](double normalized) {
          return 1.0 / (midpoint + radius * normalized);
        });
    // This degree-15 polynomial consumes four levels in Cheddar. Targeting
    // the final multiply's rescale prime keeps the
    // Softmax output at fresh_scale for the Softmax*V handoff.
    inverse_output_level = inverse_input_level - 4;
    const double inverse_target_scale =
        context->param_.GetRescalePrimeProd(inverse_output_level);
    inverse = std::make_unique<EvalPoly<Word>>(
        inverse_coefficients, inverse_input_level, fresh_scale,
        inverse_target_scale, true,
        /*preserve_degree=*/true);
    inverse->Compile(context);
    output_level = std::min(exp_output_level - 1, inverse_output_level) - 1;
    context->AddRequiredRotations(requests, static_cast<int>(layout.slots));
    input_level = level;
    input_scale = scale;
    prepared = true;
  }

  AttentionSoftmaxResult Evaluate(const std::vector<Ct>& scores) const {
    if (!prepared) throw std::logic_error("attention Softmax is not prepared");
    if (scores.size() != layout.score_cts) {
      throw std::invalid_argument(
          "attention Softmax ciphertext count mismatch");
    }
    AttentionSoftmaxResult result;
    result.input_level = input_level;
    result.output.resize(scores.size());
    result.masked_exp.resize(scores.size());
    result.normalized_row_sum.resize(scores.size());
    result.refreshed_row_sum.resize(scores.size());
    result.reciprocal.resize(scores.size());
    for (std::size_t index = 0; index < scores.size(); ++index) {
      if (Level(*context, scores[index]) != input_level) {
        throw std::invalid_argument("attention Softmax input level mismatch");
      }
      Ct exponentiated;
      exp->Evaluate(context, exponentiated, scores[index],
                    interface.GetMultiplicationKey());
      Ct masked_product;
      context->Mult(masked_product, exponentiated, masks[index]);
      Ct masked;
      context->Rescale(masked, masked_product);
      masked.SetScale(input_scale);
      context->Copy(result.masked_exp[index], masked);

      Ct normalized_sum;
      row_sums[index]->Evaluate(context, normalized_sum, masked,
                                interface.GetEvkMap());
      Ct shifted;
      context->Add(shifted, normalized_sum, row_offsets[index]);
      normalized_sum = std::move(shifted);
      context->Copy(result.normalized_row_sum[index], normalized_sum);
      Ct scaled_sum_product;
      context->Mult(scaled_sum_product, normalized_sum, before_boot_scale);
      Ct scaled_sum;
      context->Rescale(scaled_sum, scaled_sum_product);
      Ct refreshed_sum;
      context->Boot(refreshed_sum, scaled_sum, interface.GetEvkMap());
      ++result.internal_bootstraps;
      Ct restored_sum_product;
      context->Mult(restored_sum_product, refreshed_sum, after_boot_scale);
      Ct restored_sum;
      context->Rescale(restored_sum, restored_sum_product);
      restored_sum.SetScale(context->param_.GetScale(
          context->boot_param_.GetEndLevel()));
      context->Copy(result.refreshed_row_sum[index], restored_sum);
      Ct reciprocal;
      inverse->Evaluate(context, reciprocal, restored_sum,
                        interface.GetMultiplicationKey());
      context->Copy(result.reciprocal[index], reciprocal);
      Ct product;
      const int multiply_level =
          std::min(Level(*context, masked), Level(*context, reciprocal));
      context->MultUnsafe(product, masked, reciprocal, multiply_level);
      context->RelinearizeRescale(result.output[index], product,
                                  interface.GetMultiplicationKey());
    }
    result.output_level =
        result.output.empty() ? -1 : Level(*context, result.output.front());
    output_level = result.output_level;
    return result;
  }

  std::shared_ptr<BootContext<Word>> context;
  UserInterface<Word>& interface;
  TransformerLayout layout;
  AttentionSoftmaxConfig config;
  std::unique_ptr<EvalPoly<Word>> exp;
  std::unique_ptr<EvalPoly<Word>> inverse;
  std::vector<Plaintext<Word>> masks;
  std::vector<std::unique_ptr<PreparedTransform>> row_sums;
  std::vector<Constant<Word>> row_offsets;
  Constant<Word> before_boot_scale;
  Constant<Word> after_boot_scale;
  EvkRequest requests;
  double input_scale = 0.0;
  int input_level = -1;
  int exp_output_level = -1;
  int inverse_output_level = -1;
  mutable int output_level = -1;
  bool prepared = false;
};

AttentionSoftmax::AttentionSoftmax(
    std::shared_ptr<BootContext<Word>> context,
    UserInterface<Word>& interface, TransformerLayout layout,
    AttentionSoftmaxConfig config)
    : impl_(std::make_unique<Impl>(std::move(context), interface,
                                   std::move(layout), std::move(config))) {}

AttentionSoftmax::~AttentionSoftmax() = default;

void AttentionSoftmax::Prepare(int input_level, double input_scale) {
  impl_->Prepare(input_level, input_scale);
}

AttentionSoftmaxResult AttentionSoftmax::EvaluateNormalized(
    const std::vector<Ct>& normalized_scores) const {
  return impl_->Evaluate(normalized_scores);
}

const EvkRequest& AttentionSoftmax::RotationRequests() const {
  return impl_->requests;
}

int AttentionSoftmax::InputLevel() const { return impl_->input_level; }

int AttentionSoftmax::OutputLevel() const { return impl_->output_level; }

}  // namespace cheddar::transform
