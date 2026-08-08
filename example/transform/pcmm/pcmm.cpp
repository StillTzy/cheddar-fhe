#include "pcmm/pcmm.h"

#include <stdexcept>
#include <utility>

namespace cheddar::transform {

class Pcmm::Impl {
 public:
  Impl(ConstContextPtr<Word> context, TransformerLayout layout,
       std::size_t input_dimension, std::size_t output_dimension)
      : context(std::move(context)),
        layout(std::move(layout)),
        input_dimension(input_dimension),
        output_dimension(output_dimension) {
    if (!this->context || input_dimension == 0 || output_dimension == 0) {
      throw std::invalid_argument("PCMM dimensions and context must be valid");
    }
  }

  void PrepareBlock(std::size_t output_ciphertext,
                    const std::vector<double>& weights, int level,
                    double input_scale, double target_output_scale) {
    const std::size_t output_cts =
        layout.HiddenCiphertextsFor(output_dimension);
    if (output_ciphertext >= output_cts) {
      throw std::out_of_range("PCMM output ciphertext out of range");
    }
    if (level < 1) throw std::invalid_argument("PCMM input level is too low");
    const std::size_t active_outputs =
        layout.ActiveHiddenColumns(output_ciphertext, output_dimension);
    if (weights.size() != input_dimension * active_outputs) {
      throw std::invalid_argument("PCMM prepared block weight size mismatch");
    }

    transforms.clear();
    requests.clear();
    double plaintext_scale = 0.0;
    if (target_output_scale != 0.0) {
      if (!(input_scale > 1.0) || !(target_output_scale > 1.0)) {
        throw std::invalid_argument("PCMM scale-alignment metadata is invalid");
      }
      plaintext_scale =
          context->param_.GetRescalePrimeProd(level) * target_output_scale /
          input_scale;
      if (!(plaintext_scale > 1.0)) {
        throw std::invalid_argument(
            "PCMM scale-alignment plaintext scale is invalid");
      }
    }
    transforms.reserve(layout.HiddenCiphertextsFor(input_dimension));
    for (std::size_t input_ct = 0;
         input_ct < layout.HiddenCiphertextsFor(input_dimension); ++input_ct) {
      MatrixBuilder builder(layout.slots);
      const std::size_t active_inputs =
          layout.ActiveHiddenColumns(input_ct, input_dimension);
      for (std::size_t local_output = 0; local_output < active_outputs;
           ++local_output) {
        for (std::size_t local_input = 0; local_input < active_inputs;
             ++local_input) {
          const std::size_t global_input =
              input_ct * layout.cols_per_ct + local_input;
          const double coefficient =
              weights[global_input * active_outputs + local_output];
          for (std::size_t token = 0;
               token < layout.shape.sequence_length; ++token) {
            builder.Add(local_output * layout.shape.sequence_length + token,
                        local_input * layout.shape.sequence_length + token,
                        coefficient);
          }
        }
      }
      transforms.push_back(std::make_unique<PreparedTransform>(
          context, builder.Finish(), level,
          /*rescale_output=*/true, plaintext_scale));
      transforms.back()->AddRequiredRotations(requests);
    }
    prepared_output = output_ciphertext;
    prepared_columns = active_outputs;
    input_level = level;
    prepared = true;
  }

  Ct Evaluate(const std::vector<Ct>& inputs,
              const EvkMap<Word>& keys) const {
    if (!prepared) throw std::logic_error("PCMM block is not prepared");
    if (inputs.size() != transforms.size()) {
      throw std::invalid_argument("PCMM input ciphertext count mismatch");
    }
    Ct result;
    bool initialized = false;
    for (std::size_t index = 0; index < inputs.size(); ++index) {
      Ct contribution;
      transforms[index]->Evaluate(context, contribution, inputs[index], keys);
      if (!initialized) {
        result = std::move(contribution);
        initialized = true;
      } else {
        contribution.SetScale(result.GetScale());
        Ct sum;
        context->Add(sum, result, contribution);
        result = std::move(sum);
      }
    }
    return result;
  }

  ConstContextPtr<Word> context;
  TransformerLayout layout;
  std::size_t input_dimension;
  std::size_t output_dimension;
  std::vector<std::unique_ptr<PreparedTransform>> transforms;
  EvkRequest requests;
  std::size_t prepared_output = 0;
  std::size_t prepared_columns = 0;
  int input_level = -1;
  bool prepared = false;
};

Pcmm::Pcmm(ConstContextPtr<Word> context, TransformerLayout layout,
           std::size_t input_dimension, std::size_t output_dimension)
    : impl_(std::make_unique<Impl>(std::move(context), std::move(layout),
                                   input_dimension, output_dimension)) {}

Pcmm::~Pcmm() = default;

void Pcmm::PrepareBlock(std::size_t output_ciphertext,
                        const std::vector<double>& weights, int input_level,
                        double input_scale, double target_output_scale) {
  impl_->PrepareBlock(output_ciphertext, weights, input_level, input_scale,
                      target_output_scale);
}

Ct Pcmm::EvaluatePreparedBlock(const std::vector<Ct>& inputs,
                               const EvkMap<Word>& keys) const {
  return impl_->Evaluate(inputs, keys);
}

const EvkRequest& Pcmm::RotationRequests() const { return impl_->requests; }

std::size_t Pcmm::PreparedOutputCiphertext() const {
  return impl_->prepared_output;
}

std::size_t Pcmm::PreparedOutputColumns() const {
  return impl_->prepared_columns;
}

int Pcmm::InputLevel() const { return impl_->input_level; }

int Pcmm::OutputLevel() const { return impl_->input_level - 1; }

}  // namespace cheddar::transform
