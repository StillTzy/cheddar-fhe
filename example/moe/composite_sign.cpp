#include "composite_sign.h"

#include <array>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "extension/EvalPoly.h"
#include "utils.h"

namespace cheddar::moe {
namespace {

constexpr std::array<int, 3> kDegrees{15, 15, 27};
constexpr std::array<double, 3> kScaleFactors{1.0, 2.0, 1.7};

const std::vector<double>& Coefficients() {
  static const std::vector<double> coefficients{
      -0.3641546140033257227473483e-26,
      2.622031294178149318741415,
      -0.294294464505804284144951e-25,
      -0.9310889164412228702717724,
      -0.1544530172328624903633377e-25,
      0.7775778835627185770756487,
      0.2319452681555827494485407e-25,
      -0.6820636454440426726146996,
      0.1304666218570296524226426e-26,
      2.316741641042597404126833,
      -0.5215866273739493526490395e-25,
      -0.4875722802935523113299916,
      0.7339239556959662741363287e-26,
      4.486375957053296304953626,
      0.5839225408126119242283858e-25,
      -8.054040240127246019515179,
      -0.8245498268032537386060778e-27,
      1.320187902590630247960405,
      0.6057439363704359454615777e-27,
      -1.159129661920268143501403,
      -0.1649250745634413010009523e-27,
      -0.09928372905289601883809576,
      -0.1496049032323204716336279e-26,
      -0.9528250307151060370788953,
      -0.1545503759542704392393262e-26,
      0.226315526649123713453459,
      0.1206563253377177596548316e-26,
      -0.7817972692580585279786384,
      -0.2447951127656944564775002e-26,
      1.592573348063862722597582,
      -0.561420485745657085485901e-26,
      -6.994522774386655274495736,
      -0.1939872100289088980863646e-30,
      -0.08571578801699605035052129,
      -0.3165082165055072697044108e-30,
      -1.549585219813249516944109,
      -0.2238565537614761223272434e-30,
      -0.3625634874002511279352164,
      -0.1164830597689358794869202e-30,
      -0.4909369382694933896785904,
      -0.2489941101337190110064362e-30,
      -1.578245930070935808218402,
      -0.3773491650501173812758467e-30,
      -1.454822747076223195989722,
      -0.2501514847599945962013972e-30,
      -0.65109058284069305802726,
      -0.1249637410550122538313594e-30,
      -0.3720350347641600535355928,
      -0.6214216664170278345720928e-31,
      -0.3946516840961321739194775,
      -0.7258325725620029575777734e-31,
      -0.2822332391166878180162891,
      -0.3760094498379426317448427e-31,
      -0.1053514738232337479247634,
      -0.1544606120543108595340967e-31,
      -0.05262597626056756964693152,
      -0.6681920569233127978687107e-32,
      -0.03546546856383754528219828,
      -0.4137806498045815162905319e-32,
      -0.0181681886882269241778522};
  return coefficients;
}

std::array<std::vector<double>, 3> MakeStages(double output_scale) {
  const auto& raw = Coefficients();
  std::array<std::vector<double>, 3> stages;
  std::size_t offset = 0;
  for (std::size_t stage = 0; stage < stages.size(); ++stage) {
    const std::size_t size = static_cast<std::size_t>(kDegrees[stage] + 1);
    stages[stage].assign(raw.begin() + offset, raw.begin() + offset + size);
    offset += size;
  }
  for (double& coefficient : stages[0]) coefficient /= kScaleFactors[1];
  for (double& coefficient : stages[1]) coefficient /= kScaleFactors[2];
  for (double& coefficient : stages[2]) coefficient *= output_scale;
  return stages;
}

}  // namespace

class CompositeSign::Impl {
 public:
  using Ct = CompositeSign::Ct;

  Impl(std::shared_ptr<BootContext<Word>> context,
       UserInterface<Word>& interface)
      : context(std::move(context)), interface(interface) {}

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
    pipelines.emplace(input_level, std::move(pipeline));
  }

  void Evaluate(Ct& result, const Ct& input) const {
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
    it->second->polynomials[1]->Evaluate(
        context, stage1, stage0, interface.GetMultiplicationKey());

    Ct refreshed;
    context->Boot(refreshed, stage1, interface.GetEvkMap());
    it->second->polynomials[2]->Evaluate(
        context, result, refreshed, interface.GetMultiplicationKey());
  }

 private:
  struct Pipeline {
    std::array<std::unique_ptr<EvalPoly<Word>>, 3> polynomials;
  };

  std::shared_ptr<BootContext<Word>> context;
  UserInterface<Word>& interface;
  std::map<int, std::unique_ptr<Pipeline>> pipelines;
};

CompositeSign::CompositeSign(std::shared_ptr<BootContext<Word>> context,
                             UserInterface<Word>& interface)
    : impl_(std::make_unique<Impl>(std::move(context), interface)) {}

CompositeSign::~CompositeSign() = default;

void CompositeSign::Prepare(int input_level, double input_scale) {
  impl_->Prepare(input_level, input_scale);
}

void CompositeSign::Evaluate(Ct& result, const Ct& input) const {
  impl_->Evaluate(result, input);
}

}  // namespace cheddar::moe
