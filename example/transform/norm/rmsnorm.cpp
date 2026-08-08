#include "norm/rmsnorm.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "common/numerical.h"
#include "extension/EvalPoly.h"

namespace cheddar::transform {

void RmsNormConfig::Validate() const {
  if (!(epsilon > 0.0) || !(squared_mean_min > 0.0) ||
      !(squared_mean_max > squared_mean_min) ||
      inverse_sqrt_degree != 15) {
    throw std::invalid_argument("invalid RMSNorm approximation contract");
  }
}

class RmsNorm::Impl {
 public:
  Impl(ConstContextPtr<Word> context, UserInterface<Word>& interface,
       TransformerLayout layout, RmsNormConfig config)
      : context(std::move(context)),
        interface(interface),
        layout(std::move(layout)),
        config(std::move(config)) {
    if (!this->context) throw std::invalid_argument("RMSNorm context is null");
    this->config.Validate();
  }

  StripedMatrix BuildMeanContribution(std::size_t source_ct) const {
    MatrixBuilder builder(layout.slots);
    const std::size_t source_columns = layout.ActiveHiddenColumns(
        source_ct, layout.shape.hidden_size);
    const std::size_t target_columns =
        std::min(layout.cols_per_ct, layout.shape.hidden_size);
    const double range_width =
        config.squared_mean_max - config.squared_mean_min;
    const double coefficient =
        2.0 / (static_cast<double>(layout.shape.hidden_size) * range_width);
    for (std::size_t target_column = 0; target_column < target_columns;
         ++target_column) {
      for (std::size_t source_column = 0; source_column < source_columns;
           ++source_column) {
        for (std::size_t token = 0;
             token < layout.shape.sequence_length; ++token) {
          builder.Add(target_column * layout.shape.sequence_length + token,
                      source_column * layout.shape.sequence_length + token,
                      coefficient);
        }
      }
    }
    return builder.Finish();
  }

  void Prepare(int level, double scale, const std::vector<double>& gamma) {
    if (level < 11 || !(scale > 1.0)) {
      throw std::invalid_argument("RMSNorm input metadata is insufficient");
    }
    if (!gamma.empty() && gamma.size() != layout.shape.hidden_size) {
      throw std::invalid_argument("RMSNorm gamma dimension mismatch");
    }
    mean_contributions.clear();
    requests.clear();
    for (std::size_t source = 0; source < layout.hidden_cts; ++source) {
      mean_contributions.push_back(std::make_unique<PreparedTransform>(
          context, BuildMeanContribution(source), level - 1));
      mean_contributions.back()->AddRequiredRotations(requests);
    }
    const int normalized_level = level - 2;
    const double squared_scale =
        scale * scale / context->param_.GetRescalePrimeProd(level);
    const double range_width =
        config.squared_mean_max - config.squared_mean_min;
    const double offset =
        2.0 * config.epsilon / range_width -
        (config.squared_mean_max + config.squared_mean_min) / range_width;
    context->encoder_.EncodeConstant(normalized_offset, normalized_level,
                                     squared_scale, offset);
    const double midpoint =
        0.5 * (config.squared_mean_min + config.squared_mean_max);
    const double radius = 0.5 * range_width;
    const auto coefficients = ChebyshevCoefficients(
        config.inverse_sqrt_degree, -1.0, 1.0,
        [midpoint, radius](double normalized) {
          return 1.0 / std::sqrt(midpoint + radius * normalized);
        });
    inverse_sqrt = std::make_unique<EvalPoly<Word>>(
        coefficients, normalized_level, squared_scale, scale, true,
        /*preserve_degree=*/true);
    inverse_sqrt->Compile(context);
    inverse_level = normalized_level - 4;
    no_gamma_output_level = inverse_level - 1;
    gamma_plaintexts.clear();
    applies_gamma = !gamma.empty();
    if (applies_gamma) {
      gamma_plaintexts.resize(layout.hidden_cts);
      for (std::size_t ciphertext = 0; ciphertext < layout.hidden_cts;
           ++ciphertext) {
        std::vector<Complex> packed(layout.slots, Complex{0.0, 0.0});
        const std::size_t active = layout.ActiveHiddenColumns(
            ciphertext, layout.shape.hidden_size);
        for (std::size_t local = 0; local < active; ++local) {
          const std::size_t global = ciphertext * layout.cols_per_ct + local;
          for (std::size_t token = 0;
               token < layout.shape.sequence_length; ++token) {
            packed[local * layout.shape.sequence_length + token] = gamma[global];
          }
        }
        context->encoder_.Encode(
            gamma_plaintexts[ciphertext], no_gamma_output_level,
            context->param_.GetRescalePrimeProd(no_gamma_output_level), packed);
      }
    }
    input_level = level;
    input_scale = scale;
    prepared = true;
  }

  RmsNormTrace Evaluate(const std::vector<Ct>& hidden) const {
    if (!prepared) throw std::logic_error("RMSNorm is not prepared");
    if (hidden.size() != layout.hidden_cts) {
      throw std::invalid_argument("RMSNorm ciphertext count mismatch");
    }
    std::vector<Ct> squared(hidden.size());
    for (std::size_t index = 0; index < hidden.size(); ++index) {
      if (Level(*context, hidden[index]) != input_level) {
        throw std::invalid_argument("RMSNorm input level mismatch");
      }
      Ct product;
      context->Mult(product, hidden[index], hidden[index]);
      context->RelinearizeRescale(squared[index], product,
                                  interface.GetMultiplicationKey());
    }

    Ct normalized_mean;
    bool initialized = false;
    for (std::size_t index = 0; index < squared.size(); ++index) {
      Ct contribution;
      mean_contributions[index]->Evaluate(
          context, contribution, squared[index], interface.GetEvkMap());
      if (!initialized) {
        normalized_mean = std::move(contribution);
        initialized = true;
      } else {
        contribution.SetScale(normalized_mean.GetScale());
        Ct sum;
        context->Add(sum, normalized_mean, contribution);
        normalized_mean = std::move(sum);
      }
    }
    Ct shifted;
    context->Add(shifted, normalized_mean, normalized_offset);
    normalized_mean = std::move(shifted);

    RmsNormTrace trace;
    context->Copy(trace.normalized_squared_mean, normalized_mean);
    Ct inverse;
    inverse_sqrt->Evaluate(context, inverse, normalized_mean,
                           interface.GetMultiplicationKey());
    inverse_level = Level(*context, inverse);
    context->Copy(trace.inverse_sqrt, inverse);
    trace.output.resize(hidden.size());
    for (std::size_t index = 0; index < hidden.size(); ++index) {
      Ct product;
      context->MultUnsafe(product, hidden[index], inverse, inverse_level);
      context->RelinearizeRescale(trace.output[index], product,
                                  interface.GetMultiplicationKey());
      if (applies_gamma) {
        Ct gamma_product;
        context->Mult(gamma_product, trace.output[index],
                      gamma_plaintexts[index]);
        Ct scaled;
        context->Rescale(scaled, gamma_product);
        trace.output[index] = std::move(scaled);
      }
    }
    no_gamma_output_level = inverse_level - 1;
    return trace;
  }

  ConstContextPtr<Word> context;
  UserInterface<Word>& interface;
  TransformerLayout layout;
  RmsNormConfig config;
  std::vector<std::unique_ptr<PreparedTransform>> mean_contributions;
  Constant<Word> normalized_offset;
  std::unique_ptr<EvalPoly<Word>> inverse_sqrt;
  std::vector<Plaintext<Word>> gamma_plaintexts;
  EvkRequest requests;
  double input_scale = 0.0;
  int input_level = -1;
  mutable int inverse_level = -1;
  mutable int no_gamma_output_level = -1;
  bool applies_gamma = false;
  bool prepared = false;
};

RmsNorm::RmsNorm(ConstContextPtr<Word> context,
                 UserInterface<Word>& interface, TransformerLayout layout,
                 RmsNormConfig config)
    : impl_(std::make_unique<Impl>(std::move(context), interface,
                                   std::move(layout), std::move(config))) {}

RmsNorm::~RmsNorm() = default;

void RmsNorm::Prepare(int input_level, double input_scale,
                      const std::vector<double>& gamma) {
  impl_->Prepare(input_level, input_scale, gamma);
}

std::vector<Ct> RmsNorm::Evaluate(const std::vector<Ct>& hidden) const {
  return impl_->Evaluate(hidden).output;
}

RmsNormTrace RmsNorm::EvaluateWithTrace(
    const std::vector<Ct>& hidden) const {
  return impl_->Evaluate(hidden);
}

const EvkRequest& RmsNorm::RotationRequests() const {
  return impl_->requests;
}

int RmsNorm::InputLevel() const { return impl_->input_level; }

int RmsNorm::OutputLevel() const {
  return impl_->no_gamma_output_level - (impl_->applies_gamma ? 1 : 0);
}

bool RmsNorm::AppliesGamma() const { return impl_->applies_gamma; }

}  // namespace cheddar::transform
