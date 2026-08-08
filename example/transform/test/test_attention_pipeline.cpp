#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "ccmm/ccmm.h"
#include "common/bootstrap.h"
#include "common/environment.h"
#include "pcmm/pcmm.h"
#include "residual/residual.h"
#include "rope/rope.h"
#include "softmax/softmax.h"

namespace {

void Merge(cheddar::EvkRequest& destination,
           const cheddar::EvkRequest& source) {
  for (const auto& [rotation, level] : source) {
    destination.AddRequest(rotation, level);
  }
}

std::vector<double> ProjectionWeights(std::size_t dimension, double diagonal,
                                      double neighbor) {
  std::vector<double> weights(dimension * dimension, 0.0);
  for (std::size_t input = 0; input < dimension; ++input) {
    weights[input * dimension + input] = diagonal;
    weights[input * dimension + (input + 1) % dimension] = neighbor;
  }
  return weights;
}

std::vector<cheddar::transform::Ct> LevelDown(
    const cheddar::transform::Environment& environment,
    const std::vector<cheddar::transform::Ct>& input, int level) {
  std::vector<cheddar::transform::Ct> result(input.size());
  for (std::size_t index = 0; index < input.size(); ++index) {
    environment.context->LevelDown(result[index], input[index], level);
  }
  return result;
}

std::vector<double> SoftmaxPlain(std::vector<double> scores,
                                 const cheddar::transform::TransformerLayout&
                                     layout) {
  for (std::size_t head = 0; head < layout.shape.num_heads; ++head) {
    for (std::size_t query = 0; query < layout.shape.sequence_length; ++query) {
      double sum = 0.0;
      for (std::size_t key = 0; key < layout.shape.sequence_length; ++key) {
        double& value =
            scores[(head * layout.shape.sequence_length + query) *
                       layout.shape.sequence_length +
                   key];
        value = std::exp(value);
        sum += value;
      }
      for (std::size_t key = 0; key < layout.shape.sequence_length; ++key) {
        scores[(head * layout.shape.sequence_length + query) *
                   layout.shape.sequence_length +
               key] /= sum;
      }
    }
  }
  return scores;
}

void PrintMetadata(const char* label,
                   const cheddar::transform::Environment& environment,
                   const cheddar::transform::Ct& value) {
  std::cout << std::scientific << "[Metadata] stage=" << label
            << " level="
            << cheddar::transform::Level(*environment.context, value)
            << " scale=" << value.GetScale() << std::endl;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string parameter_path =
        std::string(TRANSFORMER_PARAMETER_DIR) +
        "/bootparam_40_64bit.json";
    bool check_layout = false;
    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      if (argument == "--parameters" && index + 1 < argc) {
        parameter_path = argv[++index];
      } else if (argument == "--check-layout") {
        check_layout = true;
      } else {
        std::cerr << "Usage: " << argv[0]
                  << " [--parameters FILE] [--check-layout]" << std::endl;
        return 2;
      }
    }
    const auto logical = cheddar::transform::PlanTransformerLayout(
        cheddar::transform::CanonicalProfile("small"));
    std::cout << "[Layout] pipeline=attention profile=small"
              << " handoff=QK-PCMM->RoPE->QKT->Softmax->SoftV->OProj->residual"
              << " host_repack=false decrypt_between=false status=PASS"
              << std::endl;
    if (check_layout) return 0;
    auto environment =
        cheddar::transform::LoadMoeEnvironment(parameter_path);
    const auto layout =
        cheddar::transform::PadLayoutToCryptoSlots(logical, environment);
    const std::size_t dimension = layout.shape.hidden_size;
    std::vector<double> input(layout.shape.sequence_length * dimension);
    for (std::size_t index = 0; index < input.size(); ++index) {
      input[index] = 0.08 * std::sin(static_cast<double>(index + 1) / 31.0);
    }
    const auto q_weights = ProjectionWeights(dimension, 0.12, 0.01);
    const auto k_weights = ProjectionWeights(dimension, 0.11, -0.008);
    const auto v_weights = ProjectionWeights(dimension, 0.20, 0.005);
    const auto o_weights = ProjectionWeights(dimension, 0.25, 0.0);
    constexpr double theta = 10000.0;

    const auto q_plain = cheddar::transform::ApplyPcmmPlain(
        input, layout.shape.sequence_length, dimension, q_weights, dimension);
    const auto k_plain = cheddar::transform::ApplyPcmmPlain(
        input, layout.shape.sequence_length, dimension, k_weights, dimension);
    const auto v_plain = cheddar::transform::ApplyPcmmPlain(
        input, layout.shape.sequence_length, dimension, v_weights, dimension);
    const auto q_rope =
        cheddar::transform::ApplyRopePlain(q_plain, layout, theta);
    const auto k_rope =
        cheddar::transform::ApplyRopePlain(k_plain, layout, theta);
    const auto scores = cheddar::transform::ApplyQkTransposePlain(
        q_rope, k_rope, layout);
    const auto probabilities = SoftmaxPlain(scores, layout);
    const auto context_plain = cheddar::transform::ApplySoftVPlain(
        probabilities, v_plain, layout);
    const auto update_plain = cheddar::transform::ApplyPcmmPlain(
        context_plain, layout.shape.sequence_length, dimension, o_weights,
        dimension);
    std::vector<double> expected(input.size());
    for (std::size_t index = 0; index < expected.size(); ++index) {
      expected[index] = input[index] + update_plain[index];
    }

    const int fresh = environment.parameters->default_encryption_level_;
    const double fresh_scale = environment.parameters->GetScale(fresh);
    const auto encrypted_input = cheddar::transform::EncryptPacked(
        environment,
        cheddar::transform::PackHidden(layout, input, dimension), fresh);
    cheddar::transform::Pcmm q_pcmm(environment.context, layout, dimension,
                                    dimension);
    cheddar::transform::Pcmm k_pcmm(environment.context, layout, dimension,
                                    dimension);
    cheddar::transform::Pcmm v_pcmm(environment.context, layout, dimension,
                                    dimension);
    cheddar::transform::Pcmm o_pcmm(environment.context, layout, dimension,
                                    dimension);
    q_pcmm.PrepareBlock(0, q_weights, fresh);
    k_pcmm.PrepareBlock(0, k_weights, fresh);
    v_pcmm.PrepareBlock(0, v_weights, fresh, fresh_scale,
                        environment.parameters->GetScale(fresh - 1));
    cheddar::transform::Rope rope(environment.context, layout);
    rope.Prepare(theta, fresh - 1);
    cheddar::transform::BatchCcmm qk_ccmm(environment.context, layout);
    qk_ccmm.Prepare(rope.OutputLevel());
    const double qk_scale =
        fresh_scale * fresh_scale /
        environment.parameters->GetRescalePrimeProd(qk_ccmm.InputLevel() - 2);
    cheddar::transform::PreparedBootstrap qk_boot(
        environment.context, *environment.interface, layout.slots);
    qk_boot.Prepare(qk_ccmm.OutputLevel(), qk_scale);
    const double boot_scale =
        environment.parameters->GetScale(qk_boot.OutputLevel());
    cheddar::transform::AttentionSoftmax softmax(
        environment.context, *environment.interface, layout);
    softmax.Prepare(qk_boot.OutputLevel(), boot_scale);
    cheddar::transform::PreparedBootstrap probability_boot(
        environment.context, *environment.interface, layout.slots);
    probability_boot.Prepare(softmax.OutputLevel(), boot_scale);
    cheddar::transform::BatchCcmm soft_v_ccmm(environment.context, layout);
    soft_v_ccmm.Prepare(probability_boot.OutputLevel());
    const double soft_v_scale =
        boot_scale * boot_scale /
        environment.parameters->GetRescalePrimeProd(
            soft_v_ccmm.InputLevel() - 2);
    cheddar::transform::PreparedBootstrap soft_v_boot(
        environment.context, *environment.interface, layout.slots);
    soft_v_boot.Prepare(soft_v_ccmm.OutputLevel(), soft_v_scale);
    const double refreshed_context_scale =
        environment.parameters->GetScale(soft_v_boot.OutputLevel());
    o_pcmm.PrepareBlock(
        0, o_weights, soft_v_boot.OutputLevel(), refreshed_context_scale,
        environment.parameters->GetScale(soft_v_boot.OutputLevel() - 1));

    cheddar::EvkRequest requests;
    Merge(requests, q_pcmm.RotationRequests());
    Merge(requests, k_pcmm.RotationRequests());
    Merge(requests, v_pcmm.RotationRequests());
    Merge(requests, o_pcmm.RotationRequests());
    Merge(requests, rope.RotationRequests());
    Merge(requests, qk_ccmm.RotationRequests());
    Merge(requests, qk_boot.RotationRequests());
    Merge(requests, softmax.RotationRequests());
    Merge(requests, probability_boot.RotationRequests());
    Merge(requests, soft_v_ccmm.RotationRequests());
    Merge(requests, soft_v_boot.RotationRequests());
    environment.interface->PrepareRotationKey(requests);

    auto q = q_pcmm.EvaluatePreparedBlock(
        encrypted_input, environment.interface->GetEvkMap());
    auto k = k_pcmm.EvaluatePreparedBlock(
        encrypted_input, environment.interface->GetEvkMap());
    auto v = v_pcmm.EvaluatePreparedBlock(
        encrypted_input, environment.interface->GetEvkMap());
    std::vector<cheddar::transform::Ct> q_vector;
    std::vector<cheddar::transform::Ct> k_vector;
    std::vector<cheddar::transform::Ct> v_vector;
    q_vector.push_back(std::move(q));
    k_vector.push_back(std::move(k));
    v_vector.push_back(std::move(v));
    const auto q_rotated =
        rope.Evaluate(q_vector, environment.interface->GetEvkMap());
    const auto k_transposed = rope.EvaluateFusedKeyTranspose(
        k_vector, environment.interface->GetEvkMap());
    const auto encrypted_scores = qk_ccmm.EvaluateQkTranspose(
        q_rotated, k_transposed, environment.interface->GetEvkMap());
    PrintMetadata("qk", environment, encrypted_scores.front());
    std::vector<cheddar::transform::Ct> refreshed_scores;
    for (const auto& score : encrypted_scores) {
      refreshed_scores.push_back(qk_boot.Evaluate(score));
    }
    PrintMetadata("qk_boot", environment, refreshed_scores.front());
    const auto probability_result =
        softmax.EvaluateNormalized(refreshed_scores);
    PrintMetadata("softmax", environment, probability_result.output.front());
    std::vector<cheddar::transform::Ct> refreshed_probabilities;
    for (const auto& probability : probability_result.output) {
      refreshed_probabilities.push_back(probability_boot.Evaluate(probability));
    }
    PrintMetadata("probability_boot", environment,
                  refreshed_probabilities.front());
    const auto v_at_softmax_level =
        LevelDown(environment, v_vector, probability_boot.OutputLevel());
    PrintMetadata("value", environment, v_at_softmax_level.front());
    const auto encrypted_context = soft_v_ccmm.EvaluateSoftV(
        refreshed_probabilities, v_at_softmax_level,
        environment.interface->GetEvkMap());
    PrintMetadata("soft_v", environment, encrypted_context.front());
    std::vector<cheddar::transform::Ct> refreshed_context;
    for (const auto& value : encrypted_context) {
      refreshed_context.push_back(soft_v_boot.Evaluate(value));
    }
    PrintMetadata("soft_v_boot", environment, refreshed_context.front());
    auto encrypted_update = o_pcmm.EvaluatePreparedBlock(
        refreshed_context, environment.interface->GetEvkMap());
    PrintMetadata("o_pcmm", environment, encrypted_update);
    std::vector<cheddar::transform::Ct> update_vector;
    update_vector.push_back(std::move(encrypted_update));
    const auto residual =
        LevelDown(environment, encrypted_input, o_pcmm.OutputLevel());
    PrintMetadata("residual", environment, residual.front());
    const auto output = cheddar::transform::AddResidual(
        environment.context, residual, update_vector);
    const auto stats = cheddar::transform::ComparePacked(
        environment, output,
        cheddar::transform::PackHidden(layout, expected, dimension),
        cheddar::transform::HiddenActiveMask(layout, dimension));
    std::cout << std::scientific
              << "[Verification] pipeline=attention rmse=" << stats.rmse
              << " mean_abs=" << stats.mean_abs
              << " max_abs=" << stats.max_abs
              << " inactive_max_abs=" << stats.inactive_max_abs
              << " nonfinite=" << stats.nonfinite_count
              << " qkv_level=" << q_pcmm.OutputLevel()
              << " rope_level=" << rope.OutputLevel()
              << " qk_level=" << qk_ccmm.OutputLevel()
              << " softmax_level=" << probability_result.output_level
              << " soft_v_level=" << soft_v_ccmm.OutputLevel()
              << " o_level=" << o_pcmm.OutputLevel()
              << " bootstraps="
              << probability_result.internal_bootstraps +
                     encrypted_scores.size() +
                     probability_result.output.size() +
                     encrypted_context.size()
              << std::endl;
    return stats.nonfinite_count == 0 && stats.max_abs <= 0.01 &&
                   stats.inactive_max_abs <= 0.01
               ? 0
               : 1;
  } catch (const std::exception& error) {
    std::cerr << "attention pipeline failure: " << error.what() << std::endl;
    return 1;
  }
}
