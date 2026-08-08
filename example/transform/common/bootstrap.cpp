#include "common/bootstrap.h"

#include <stdexcept>
#include <utility>

namespace cheddar::transform {

class PreparedBootstrap::Impl {
 public:
  Impl(std::shared_ptr<BootContext<Word>> context,
       UserInterface<Word>& interface, std::size_t slots)
      : context(std::move(context)), interface(interface), slots(slots) {
    if (!this->context || slots == 0) {
      throw std::invalid_argument("bootstrap context/slots are invalid");
    }
  }

  void Prepare(int level, double scale, double factor) {
    if (level < 1 || !(scale > 1.0) || !(factor >= 1.0)) {
      throw std::invalid_argument("invalid prepared bootstrap metadata");
    }
    if (!context->IsBootPrepared(static_cast<int>(slots))) {
      context->PrepareEvalMod();
      context->PrepareEvalSpecialFFT(static_cast<int>(slots),
                                     BootVariant::kNormal);
    }
    const double base_scale = context->param_.GetScale(0);
    const double alignment_scale =
        context->param_.GetRescalePrimeProd(level) * base_scale / scale;
    if (!(alignment_scale > 1.0)) {
      throw std::invalid_argument(
          "bootstrap scale alignment plaintext scale is invalid");
    }
    context->encoder_.EncodeConstant(before_boot, level, alignment_scale,
                                     1.0 / factor);
    const int fresh_level = context->boot_param_.GetEndLevel();
    if (factor > 1.0) {
      context->encoder_.EncodeConstant(
          after_boot, fresh_level,
          context->param_.GetRescalePrimeProd(fresh_level), factor);
      has_after_boot = true;
    } else {
      has_after_boot = false;
    }
    requests.clear();
    context->AddRequiredRotations(requests, static_cast<int>(slots));
    input_level = level;
    input_scale = scale;
    range_scale_factor = factor;
    output_level = fresh_level - (has_after_boot ? 1 : 0);
    prepared = true;
  }

  Ct Evaluate(const Ct& input) const {
    if (!prepared) throw std::logic_error("bootstrap is not prepared");
    if (Level(*context, input) != input_level) {
      throw std::invalid_argument("bootstrap input level mismatch");
    }
    Ct aligned_product;
    context->Mult(aligned_product, input, before_boot);
    Ct aligned;
    context->Rescale(aligned, aligned_product);
    Ct refreshed;
    context->Boot(refreshed, aligned, interface.GetEvkMap());
    if (!has_after_boot) return refreshed;
    Ct restored_product;
    context->Mult(restored_product, refreshed, after_boot);
    Ct restored;
    context->Rescale(restored, restored_product);
    return restored;
  }

  std::shared_ptr<BootContext<Word>> context;
  UserInterface<Word>& interface;
  std::size_t slots;
  Constant<Word> before_boot;
  Constant<Word> after_boot;
  EvkRequest requests;
  double input_scale = 0.0;
  double range_scale_factor = 1.0;
  int input_level = -1;
  int output_level = -1;
  bool has_after_boot = false;
  bool prepared = false;
};

PreparedBootstrap::PreparedBootstrap(
    std::shared_ptr<BootContext<Word>> context,
    UserInterface<Word>& interface, std::size_t slots)
    : impl_(std::make_unique<Impl>(std::move(context), interface, slots)) {}

PreparedBootstrap::~PreparedBootstrap() = default;

void PreparedBootstrap::Prepare(int input_level, double input_scale,
                                double range_scale_factor) {
  impl_->Prepare(input_level, input_scale, range_scale_factor);
}

Ct PreparedBootstrap::Evaluate(const Ct& input) const {
  return impl_->Evaluate(input);
}

const EvkRequest& PreparedBootstrap::RotationRequests() const {
  return impl_->requests;
}

int PreparedBootstrap::InputLevel() const { return impl_->input_level; }

int PreparedBootstrap::OutputLevel() const { return impl_->output_level; }

}  // namespace cheddar::transform
