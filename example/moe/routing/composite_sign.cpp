#include "composite_sign.h"

#include <algorithm>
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

std::vector<CompositeSignStage> MakeBaselineStages(double output_scale) {
  // The source coefficients are leaf coefficients for ckks-framework's
  // MinNonScalarMultFirst odd EvalTree, not a standard Chebyshev series. These
  // are the equivalent standard Chebyshev coefficients after the original
  // inter-stage scaling has been applied.
  return {
      {{0.0, 0.63712222072011104, 0.0, -0.21373050770622343, 0.0,
        0.12992088044100075, 0.0, -0.094708016108314697, 0.0,
        0.075807895252696822, 0.0, -0.064473590449679402, 0.0,
        0.057419479623709704, 0.0, -0.50337751500795336},
       4},
      {{0.0, -0.017964682097208473, 0.0, -0.99114325660534297, 0.0,
        -0.53924265231637813, 0.0, -0.72798241107724904, 0.0,
        -0.44773975498456997, 0.0, -0.51004155553611397, 0.0,
        -0.28010118222491914, 0.0, -0.51430314517548836},
       4},
      {{0.0, -0.27173330539907926 * output_scale, 0.0,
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
       5},
  };
}

}  // namespace

CompositeSignConfig CompositeSignConfig::Baseline() {
  return {MakeBaselineStages(0.5), {1}, 5e-3};
}

void CompositeSignConfig::Validate() const {
  if (stages.empty()) {
    throw std::invalid_argument("Composite sign requires at least one stage");
  }
  if (!(plain_validation_tolerance > 0.0) ||
      plain_validation_tolerance >= 0.5) {
    throw std::invalid_argument("Invalid composite sign validation tolerance");
  }
  for (const auto& stage : stages) {
    if (stage.coefficients.size() < 4 || stage.coefficients.size() % 2 != 0 ||
        stage.depth <= 0) {
      throw std::invalid_argument("Invalid composite sign polynomial stage");
    }
  }
  if (!std::is_sorted(bootstrap_after_stages.begin(),
                      bootstrap_after_stages.end()) ||
      std::adjacent_find(bootstrap_after_stages.begin(),
                         bootstrap_after_stages.end()) !=
          bootstrap_after_stages.end()) {
    throw std::invalid_argument("Composite sign bootstrap stages must be unique and sorted");
  }
  if (!bootstrap_after_stages.empty() &&
      bootstrap_after_stages.back() + 1 >= stages.size()) {
    throw std::invalid_argument("Composite sign cannot bootstrap after its final stage");
  }
}

class CompositeSign::Impl {
 public:
  using Ct = CompositeSign::Ct;

  Impl(std::shared_ptr<BootContext<Word>> context,
       UserInterface<Word>& interface, CompositeSignConfig config,
       DebugHandler debug_handler)
      : context(std::move(context)),
        interface(interface),
        config(std::move(config)),
        debug_handler(std::move(debug_handler)) {
    this->config.Validate();
  }

  void Prepare(int input_level, double input_scale) {
    if (pipelines.count(input_level) != 0) return;
    auto pipeline = std::make_unique<Pipeline>();
    int current_level = input_level;
    double current_scale = input_scale;
    const int boot_level = context->boot_param_.GetEndLevel();
    for (std::size_t index = 0; index < config.stages.size(); ++index) {
      const auto& stage = config.stages[index];
      if (current_level < stage.depth) {
        throw std::invalid_argument("Insufficient level for composite sign stage " +
                                    std::to_string(index));
      }
      const int stage_output_level = current_level - stage.depth;
      auto coefficients = stage.coefficients;
      if (BootAfter(index)) {
        const double boot_gain_correction =
            context->param_.GetScale(stage_output_level) /
            context->param_.GetScale(boot_level);
        for (double& coefficient : coefficients) {
          coefficient *= boot_gain_correction;
        }
        pipeline->bootstrap_gains.emplace(index,
                                          1.0 / boot_gain_correction);
      }
      pipeline->polynomials.push_back(std::make_unique<EvalPoly<Word>>(
          coefficients, current_level, current_scale, current_scale,
          true));
      pipeline->polynomials.back()->Compile(context);
      current_level = stage_output_level;
      if (BootAfter(index)) {
        current_level = boot_level;
        current_scale = context->param_.GetScale(boot_level);
      }
    }
    pipeline->output_level = current_level;

    for (const double input : {-0.75, -0.5, -0.25, 0.25, 0.5, 0.75}) {
      double output = input;
      for (std::size_t index = 0; index < pipeline->polynomials.size();
           ++index) {
        output = pipeline->polynomials[index]->PlainEvaluate(output);
        if (BootAfter(index)) {
          output *= pipeline->bootstrap_gains.at(index);
        }
      }
      const double expected = input < 0.0 ? -0.5 : 0.5;
      if (!std::isfinite(output) ||
          std::abs(output - expected) > config.plain_validation_tolerance) {
        throw std::runtime_error(
            "Composite sign plaintext pipeline validation failed");
      }
    }
    pipelines.emplace(input_level, std::move(pipeline));
  }

  int OutputLevel(int input_level) const {
    int current_level = input_level;
    const int boot_level = context->boot_param_.GetEndLevel();
    for (std::size_t index = 0; index < config.stages.size(); ++index) {
      current_level -= config.stages[index].depth;
      if (BootAfter(index)) current_level = boot_level;
    }
    return current_level;
  }

  void Evaluate(Ct& result, const Ct& input,
                const std::string& debug_prefix) const {
    const int input_level = utils::Level(*context, input);
    const auto it = pipelines.find(input_level);
    if (it == pipelines.end()) {
      throw std::invalid_argument("Composite sign was not prepared for level " +
                                  std::to_string(input_level));
    }

    const Ct* stage_input = &input;
    Ct current;
    for (std::size_t index = 0; index < it->second->polynomials.size(); ++index) {
      Ct stage_output;
      it->second->polynomials[index]->Evaluate(
          context, stage_output, *stage_input, interface.GetMultiplicationKey());
      Debug(debug_prefix + ":stage" + std::to_string(index) + "_pre_boot",
            stage_output);
      if (BootAfter(index)) {
        context->Boot(current, stage_output, interface.GetEvkMap());
        Debug(debug_prefix + ":stage" + std::to_string(index) + "_post_boot",
              current);
      } else {
        current = std::move(stage_output);
      }
      stage_input = &current;
    }
    result = std::move(current);
  }

 private:
  bool BootAfter(std::size_t stage) const {
    return std::binary_search(config.bootstrap_after_stages.begin(),
                              config.bootstrap_after_stages.end(), stage);
  }

  void Debug(const std::string& label, const Ct& value) const {
    if (debug_handler) debug_handler(label, value);
  }

  struct Pipeline {
    std::vector<std::unique_ptr<EvalPoly<Word>>> polynomials;
    std::map<std::size_t, double> bootstrap_gains;
    int output_level = -1;
  };

  std::shared_ptr<BootContext<Word>> context;
  UserInterface<Word>& interface;
  CompositeSignConfig config;
  DebugHandler debug_handler;
  std::map<int, std::unique_ptr<Pipeline>> pipelines;
};

CompositeSign::CompositeSign(std::shared_ptr<BootContext<Word>> context,
                             UserInterface<Word>& interface,
                             DebugHandler debug_handler)
    : CompositeSign(std::move(context), interface,
                    CompositeSignConfig::Baseline(),
                    std::move(debug_handler)) {}

CompositeSign::CompositeSign(std::shared_ptr<BootContext<Word>> context,
                             UserInterface<Word>& interface,
                             CompositeSignConfig config,
                             DebugHandler debug_handler)
    : impl_(std::make_unique<Impl>(std::move(context), interface,
                                   std::move(config),
                                   std::move(debug_handler))) {}

CompositeSign::~CompositeSign() = default;

void CompositeSign::Prepare(int input_level, double input_scale) {
  impl_->Prepare(input_level, input_scale);
}

int CompositeSign::OutputLevel(int input_level) const {
  return impl_->OutputLevel(input_level);
}

void CompositeSign::Evaluate(Ct& result, const Ct& input,
                             const std::string& debug_prefix) const {
  impl_->Evaluate(result, input, debug_prefix);
}

}  // namespace cheddar::moe
