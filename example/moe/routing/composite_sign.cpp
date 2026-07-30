#include "composite_sign.h"

#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "extension/EvalPoly.h"
#include "common/utils.h"

namespace cheddar::moe {
namespace {

constexpr std::array<int, 3> kDegrees{15, 15, 27};

std::array<std::vector<double>, 3> MakeStages(double output_scale) {
  // The source coefficients are leaf coefficients for ckks-framework's
  // MinNonScalarMultFirst odd EvalTree, not a standard Chebyshev series. These
  // are the equivalent standard Chebyshev coefficients after the original
  // inter-stage scaling has been applied.
  return {{
      {0.0, 0.63712222072011104, 0.0, -0.21373050770622343, 0.0,
       0.12992088044100075, 0.0, -0.094708016108314697, 0.0,
       0.075807895252696822, 0.0, -0.064473590449679402, 0.0,
       0.057419479623709704, 0.0, -0.50337751500795336},
      {0.0, -0.017964682097208473, 0.0, -0.99114325660534297, 0.0,
       -0.53924265231637813, 0.0, -0.72798241107724904, 0.0,
       -0.44773975498456997, 0.0, -0.51004155553611397, 0.0,
       -0.28010118222491914, 0.0, -0.51430314517548836},
      {0.0, -0.27173330539907926 * output_scale, 0.0,
       -1.8751305112335988 * output_scale, 0.0,
       -1.0945169081104222 * output_scale, 0.0,
       -1.2889262704459239 * output_scale, 0.0,
       -0.82430232030671269 * output_scale, 0.0,
       -0.78462915762178631 * output_scale, 0.0,
       -0.46666191097869014 * output_scale, 0.0,
       -0.38334335943014741 * output_scale, 0.0,
       -0.19732584204806569 * output_scale, 0.0,
       -0.14111661955834576 * output_scale, 0.0,
       -0.057217784083670286 * output_scale, 0.0,
       -0.035179355271244988 * output_scale, 0.0,
       -0.008866367140959468 * output_scale, 0.0,
       -0.0045420471720562472 * output_scale},
  }};
}

}  // namespace

class CompositeSign::Impl {
 public:
  using Ct = CompositeSign::Ct;

  Impl(std::shared_ptr<BootContext<Word>> context,
       UserInterface<Word>& interface, DebugHandler debug_handler)
      : context(std::move(context)),
        interface(interface),
        debug_handler(std::move(debug_handler)) {}

  void Prepare(int input_level, double input_scale) {
    if (pipelines.count(input_level) != 0) return;
    auto pipeline = std::make_unique<Pipeline>();
    auto stages = MakeStages(0.5);

    const int stage1_level = input_level - 4;
    if (stage1_level < 4) {
      throw std::invalid_argument("Insufficient level for composite sign");
    }

    pipeline->polynomials[0] = std::make_unique<EvalPoly<Word>>(
        stages[0], input_level, input_scale, input_scale, true);
    pipeline->polynomials[0]->Compile(context);
    pipeline->polynomials[1] = std::make_unique<EvalPoly<Word>>(
        stages[1], stage1_level, input_scale, input_scale, true);
    pipeline->polynomials[1]->Compile(context);

    const int boot_level = context->boot_param_.GetEndLevel();
    const double boot_scale = context->param_.GetScale(boot_level);
    pipeline->polynomials[2] = std::make_unique<EvalPoly<Word>>(
        stages[2], boot_level, boot_scale, boot_scale, true);
    pipeline->polynomials[2]->Compile(context);

    for (const double input : {-0.75, -0.5, -0.25, 0.25, 0.5, 0.75}) {
      double output = input;
      for (const auto& polynomial : pipeline->polynomials) {
        output = polynomial->PlainEvaluate(output);
      }
      const double expected = input < 0.0 ? -0.5 : 0.5;
      if (std::abs(output - expected) > 5e-3) {
        throw std::runtime_error(
            "Composite sign plaintext pipeline validation failed");
      }
    }
    pipelines.emplace(input_level, std::move(pipeline));
  }

  void Evaluate(Ct& result, const Ct& input,
                const std::string& debug_prefix) const {
    const int input_level = utils::Level(*context, input);
    const auto it = pipelines.find(input_level);
    if (it == pipelines.end()) {
      throw std::invalid_argument("Composite sign was not prepared for level " +
                                  std::to_string(input_level));
    }

    Ct stage0;
    Ct stage1;
    it->second->polynomials[0]->Evaluate(
        context, stage0, input, interface.GetMultiplicationKey());
    Debug(debug_prefix + ":stage0", stage0);
    it->second->polynomials[1]->Evaluate(
        context, stage1, stage0, interface.GetMultiplicationKey());
    Debug(debug_prefix + ":stage1_pre_boot", stage1);

    Ct refreshed;
    context->Boot(refreshed, stage1, interface.GetEvkMap());
    Debug(debug_prefix + ":stage1_post_boot", refreshed);
    it->second->polynomials[2]->Evaluate(
        context, result, refreshed, interface.GetMultiplicationKey());
    Debug(debug_prefix + ":stage2", result);
  }

 private:
  void Debug(const std::string& label, const Ct& value) const {
    if (debug_handler) debug_handler(label, value);
  }

  struct Pipeline {
    std::array<std::unique_ptr<EvalPoly<Word>>, 3> polynomials;
  };

  std::shared_ptr<BootContext<Word>> context;
  UserInterface<Word>& interface;
  DebugHandler debug_handler;
  std::map<int, std::unique_ptr<Pipeline>> pipelines;
};

CompositeSign::CompositeSign(std::shared_ptr<BootContext<Word>> context,
                             UserInterface<Word>& interface,
                             DebugHandler debug_handler)
    : impl_(std::make_unique<Impl>(std::move(context), interface,
                                   std::move(debug_handler))) {}

CompositeSign::~CompositeSign() = default;

void CompositeSign::Prepare(int input_level, double input_scale) {
  impl_->Prepare(input_level, input_scale);
}

void CompositeSign::Evaluate(Ct& result, const Ct& input,
                             const std::string& debug_prefix) const {
  impl_->Evaluate(result, input, debug_prefix);
}

}  // namespace cheddar::moe
