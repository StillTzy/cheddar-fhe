#include "rope/rope.h"

#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>

namespace cheddar::transform {
namespace {

void AddRopePair(MatrixBuilder& builder, std::size_t even_target,
                 std::size_t odd_target, std::size_t even_source,
                 std::size_t odd_source, double cosine, double sine) {
  builder.Add(even_target, even_source, cosine);
  builder.Add(even_target, odd_source, -sine);
  builder.Add(odd_target, odd_source, cosine);
  builder.Add(odd_target, even_source, sine);
}

}  // namespace

class Rope::Impl {
 public:
  Impl(ConstContextPtr<Word> context, TransformerLayout layout)
      : context(std::move(context)), layout(std::move(layout)) {
    if (!this->context) throw std::invalid_argument("RoPE context is null");
  }

  void Prepare(double theta, int level, bool prepare_normal,
               bool prepare_fused) {
    if (!(theta > 0.0)) throw std::invalid_argument("RoPE theta must be positive");
    if (level < 1) throw std::invalid_argument("RoPE input level is too low");
    if (!prepare_normal && !prepare_fused) {
      throw std::invalid_argument("RoPE must prepare at least one operation");
    }
    normal.clear();
    fused.clear();
    requests.clear();
    std::map<std::size_t,
             std::pair<std::shared_ptr<PreparedTransform>,
                       std::shared_ptr<PreparedTransform>>>
        transforms_by_active_heads;
    for (std::size_t ciphertext = 0; ciphertext < layout.hidden_cts;
         ++ciphertext) {
      const std::size_t active_columns = layout.ActiveHiddenColumns(
          ciphertext, layout.shape.hidden_size);
      const std::size_t active_heads = active_columns / layout.d_head;
      auto prepared = transforms_by_active_heads.find(active_heads);
      if (prepared == transforms_by_active_heads.end()) {
        MatrixBuilder normal_builder(layout.slots);
        MatrixBuilder fused_builder(layout.slots);
        for (std::size_t local_head = 0; local_head < active_heads;
             ++local_head) {
          const std::size_t head_base =
              local_head * layout.d_head * layout.shape.sequence_length;
          for (std::size_t token = 0;
               token < layout.shape.sequence_length; ++token) {
            for (std::size_t pair = 0; pair < layout.d_head / 2; ++pair) {
              const double frequency =
                  std::pow(theta, -2.0 * static_cast<double>(pair) /
                                      static_cast<double>(layout.d_head));
              const double angle = static_cast<double>(token) * frequency;
              const double cosine = std::cos(angle);
              const double sine = std::sin(angle);
              const std::size_t even_column = 2 * pair;
              const std::size_t odd_column = even_column + 1;
              const std::size_t even_source =
                  head_base + even_column * layout.shape.sequence_length + token;
              const std::size_t odd_source =
                  head_base + odd_column * layout.shape.sequence_length + token;
              if (prepare_normal) {
                AddRopePair(normal_builder, even_source, odd_source,
                            even_source, odd_source, cosine, sine);
              }
              if (prepare_fused) {
                const std::size_t even_target =
                    head_base + token * layout.d_head + even_column;
                const std::size_t odd_target = even_target + 1;
                AddRopePair(fused_builder, even_target, odd_target, even_source,
                            odd_source, cosine, sine);
              }
            }
          }
        }
        std::shared_ptr<PreparedTransform> normal_transform;
        std::shared_ptr<PreparedTransform> fused_transform;
        if (prepare_normal) {
          normal_transform = std::make_shared<PreparedTransform>(
              context, normal_builder.Finish(), level);
          normal_transform->AddRequiredRotations(requests);
        }
        if (prepare_fused) {
          fused_transform = std::make_shared<PreparedTransform>(
              context, fused_builder.Finish(), level,
              /*rescale_output=*/true,
              /*plaintext_scale=*/0.0,
              /*min_key_switching=*/true);
          fused_transform->AddRequiredRotations(requests);
        }
        prepared = transforms_by_active_heads
                       .emplace(active_heads,
                                std::make_pair(std::move(normal_transform),
                                               std::move(fused_transform)))
                       .first;
      }
      if (prepare_normal) normal.push_back(prepared->second.first);
      if (prepare_fused) fused.push_back(prepared->second.second);
    }
    input_level = level;
    prepared = true;
  }

  Ct EvaluateCiphertext(
      std::size_t ciphertext, const Ct& value, const EvkMap<Word>& keys,
      const std::vector<std::shared_ptr<PreparedTransform>>& transforms) const {
    if (!prepared) throw std::logic_error("RoPE is not prepared");
    if (ciphertext >= transforms.size()) {
      throw std::out_of_range("RoPE ciphertext index is out of range");
    }
    Ct result;
    transforms[ciphertext]->Evaluate(context, result, value, keys);
    return result;
  }

  std::vector<Ct> Evaluate(const std::vector<Ct>& values,
                           const EvkMap<Word>& keys,
                           const std::vector<std::shared_ptr<PreparedTransform>>&
                               transforms) const {
    if (values.size() != transforms.size()) {
      throw std::invalid_argument("RoPE ciphertext count mismatch");
    }
    std::vector<Ct> result;
    result.reserve(values.size());
    for (std::size_t index = 0; index < values.size(); ++index) {
      result.push_back(EvaluateCiphertext(index, values[index], keys, transforms));
    }
    return result;
  }

  ConstContextPtr<Word> context;
  TransformerLayout layout;
  std::vector<std::shared_ptr<PreparedTransform>> normal;
  std::vector<std::shared_ptr<PreparedTransform>> fused;
  EvkRequest requests;
  int input_level = -1;
  bool prepared = false;
};

Rope::Rope(ConstContextPtr<Word> context, TransformerLayout layout)
    : impl_(std::make_unique<Impl>(std::move(context), std::move(layout))) {}

Rope::~Rope() = default;

void Rope::Prepare(double theta, int input_level) {
  impl_->Prepare(theta, input_level, true, true);
}

void Rope::PrepareNormal(double theta, int input_level) {
  impl_->Prepare(theta, input_level, true, false);
}

void Rope::PrepareFusedKeyTranspose(double theta, int input_level) {
  impl_->Prepare(theta, input_level, false, true);
}

Ct Rope::EvaluateCiphertext(std::size_t ciphertext, const Ct& hidden,
                            const EvkMap<Word>& keys) const {
  return impl_->EvaluateCiphertext(ciphertext, hidden, keys, impl_->normal);
}

Ct Rope::EvaluateFusedKeyTransposeCiphertext(
    std::size_t ciphertext, const Ct& hidden,
    const EvkMap<Word>& keys) const {
  return impl_->EvaluateCiphertext(ciphertext, hidden, keys, impl_->fused);
}

std::vector<Ct> Rope::Evaluate(const std::vector<Ct>& hidden,
                               const EvkMap<Word>& keys) const {
  return impl_->Evaluate(hidden, keys, impl_->normal);
}

std::vector<Ct> Rope::EvaluateFusedKeyTranspose(
    const std::vector<Ct>& hidden, const EvkMap<Word>& keys) const {
  return impl_->Evaluate(hidden, keys, impl_->fused);
}

const EvkRequest& Rope::RotationRequests() const { return impl_->requests; }

int Rope::InputLevel() const { return impl_->input_level; }

int Rope::OutputLevel() const { return impl_->input_level - 1; }

}  // namespace cheddar::transform
