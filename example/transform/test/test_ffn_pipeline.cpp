#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "common/bootstrap.h"
#include "common/environment.h"
#include "ffn/silu.h"
#include "norm/rmsnorm.h"
#include "pcmm/pcmm.h"
#include "residual/residual.h"

namespace {

void Merge(cheddar::EvkRequest& destination,
           const cheddar::EvkRequest& source) {
  for (const auto& [rotation, level] : source) {
    destination.AddRequest(rotation, level);
  }
}

std::vector<double> MakeWeights(std::size_t input_dimension,
                                std::size_t output_dimension, double scale,
                                std::size_t phase) {
  std::vector<double> result(input_dimension * output_dimension);
  for (std::size_t input = 0; input < input_dimension; ++input) {
    for (std::size_t output = 0; output < output_dimension; ++output) {
      result[input * output_dimension + output] =
          scale * std::sin(static_cast<double>(input * 7 + output * 3 +
                                               phase) /
                           37.0);
    }
  }
  return result;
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
    std::cout << "[Layout] pipeline=ffn profile=small intermediate_dim="
              << logical.shape.ffn_size
              << " handoff=RMSNorm->up/gate->SiLU*up->down->residual"
              << " host_repack=false decrypt_between=false status=PASS"
              << std::endl;
    if (check_layout) return 0;
    auto environment =
        cheddar::transform::LoadMoeEnvironment(parameter_path);
    const auto layout =
        cheddar::transform::PadLayoutToCryptoSlots(logical, environment);
    const std::size_t hidden = layout.shape.hidden_size;
    const std::size_t intermediate = layout.shape.ffn_size;
    constexpr double epsilon = 1e-6;
    constexpr double activation_range = 4.0;
    std::vector<double> input(layout.shape.sequence_length * hidden);
    for (std::size_t index = 0; index < input.size(); ++index) {
      input[index] =
          0.11 + 0.02 * std::sin(static_cast<double>(index + 1) / 43.0);
    }
    std::vector<double> normalized(input.size());
    for (std::size_t token = 0; token < layout.shape.sequence_length; ++token) {
      double mean_square = 0.0;
      for (std::size_t column = 0; column < hidden; ++column) {
        const double value = input[token * hidden + column];
        mean_square += value * value / hidden;
      }
      const double inverse = 1.0 / std::sqrt(mean_square + epsilon);
      for (std::size_t column = 0; column < hidden; ++column) {
        normalized[token * hidden + column] =
            input[token * hidden + column] * inverse;
      }
    }
    const auto up_weights = MakeWeights(hidden, intermediate, 0.006, 1);
    const auto gate_weights = MakeWeights(hidden, intermediate, 0.008, 5);
    auto normalized_gate_weights = gate_weights;
    for (double& value : normalized_gate_weights) value /= activation_range;
    const auto down_weights = MakeWeights(intermediate, hidden, 0.001, 11);
    const auto up_plain = cheddar::transform::ApplyPcmmPlain(
        normalized, layout.shape.sequence_length, hidden, up_weights,
        intermediate);
    const auto gate_plain = cheddar::transform::ApplyPcmmPlain(
        normalized, layout.shape.sequence_length, hidden, gate_weights,
        intermediate);
    std::vector<double> gated_plain(up_plain.size());
    for (std::size_t index = 0; index < gated_plain.size(); ++index) {
      const double silu =
          gate_plain[index] / (1.0 + std::exp(-gate_plain[index]));
      gated_plain[index] = silu * up_plain[index];
    }
    const auto down_plain = cheddar::transform::ApplyPcmmPlain(
        gated_plain, layout.shape.sequence_length, intermediate, down_weights,
        hidden);
    std::vector<double> expected(input.size());
    for (std::size_t index = 0; index < input.size(); ++index) {
      expected[index] = input[index] + down_plain[index];
    }

    const int fresh = environment.parameters->default_encryption_level_;
    const double fresh_scale = environment.parameters->GetScale(fresh);
    const auto encrypted_input = cheddar::transform::EncryptPacked(
        environment,
        cheddar::transform::PackHidden(layout, input, hidden), fresh);
    cheddar::transform::RmsNormConfig norm_config;
    norm_config.epsilon = epsilon;
    norm_config.squared_mean_min = 0.005;
    norm_config.squared_mean_max = 0.025;
    cheddar::transform::RmsNorm norm(environment.context,
                                     *environment.interface, layout,
                                     norm_config);
    norm.Prepare(fresh, fresh_scale);
    const double norm_output_scale =
        fresh_scale * fresh_scale /
        environment.parameters->GetRescalePrimeProd(7);
    cheddar::transform::Pcmm up_pcmm(environment.context, layout, hidden,
                                     intermediate);
    cheddar::transform::Pcmm gate_pcmm(environment.context, layout, hidden,
                                       intermediate);
    cheddar::transform::Pcmm down_pcmm(environment.context, layout,
                                       intermediate, hidden);
    up_pcmm.PrepareBlock(0, up_weights, norm.OutputLevel());
    gate_pcmm.PrepareBlock(0, normalized_gate_weights, norm.OutputLevel());
    cheddar::transform::PreparedBootstrap up_boot(
        environment.context, *environment.interface, layout.slots);
    cheddar::transform::PreparedBootstrap gate_boot(
        environment.context, *environment.interface, layout.slots);
    up_boot.Prepare(up_pcmm.OutputLevel(), norm_output_scale);
    gate_boot.Prepare(gate_pcmm.OutputLevel(), norm_output_scale);
    const double boot_scale =
        environment.parameters->GetScale(gate_boot.OutputLevel());
    cheddar::transform::Silu silu(environment.context,
                                  *environment.interface);
    const int silu_output_level = up_boot.OutputLevel() - 4;
    const double silu_target_scale =
        environment.parameters->GetRescalePrimeProd(silu_output_level);
    silu.Prepare(activation_range, 15, gate_boot.OutputLevel(), boot_scale,
                 silu_target_scale);
    cheddar::transform::GatedMultiply gated(environment.context,
                                            *environment.interface);
    gated.Prepare(silu_output_level, up_boot.OutputLevel());
    const int down_output_level = gated.OutputLevel() - 1;
    down_pcmm.PrepareBlock(
        0, down_weights, gated.OutputLevel(), boot_scale,
        environment.parameters->GetScale(down_output_level));

    cheddar::EvkRequest requests;
    Merge(requests, norm.RotationRequests());
    Merge(requests, up_pcmm.RotationRequests());
    Merge(requests, gate_pcmm.RotationRequests());
    Merge(requests, down_pcmm.RotationRequests());
    Merge(requests, up_boot.RotationRequests());
    Merge(requests, gate_boot.RotationRequests());
    environment.interface->PrepareRotationKey(requests);

    const auto normalized_encrypted = norm.Evaluate(encrypted_input);
    PrintMetadata("rmsnorm", environment, normalized_encrypted.front());
    auto up = up_pcmm.EvaluatePreparedBlock(
        normalized_encrypted, environment.interface->GetEvkMap());
    PrintMetadata("up_pcmm", environment, up);
    auto gate = gate_pcmm.EvaluatePreparedBlock(
        normalized_encrypted, environment.interface->GetEvkMap());
    PrintMetadata("gate_pcmm", environment, gate);
    std::vector<cheddar::transform::Ct> refreshed_up;
    std::vector<cheddar::transform::Ct> refreshed_gate;
    refreshed_up.push_back(up_boot.Evaluate(up));
    PrintMetadata("up_boot", environment, refreshed_up.front());
    refreshed_gate.push_back(gate_boot.Evaluate(gate));
    PrintMetadata("gate_boot", environment, refreshed_gate.front());
    const auto activation = silu.EvaluateNormalized(refreshed_gate);
    PrintMetadata("silu", environment, activation.front());
    const auto gated_output = gated.Evaluate(activation, refreshed_up);
    PrintMetadata("gated", environment, gated_output.front());
    auto down = down_pcmm.EvaluatePreparedBlock(
        gated_output, environment.interface->GetEvkMap());
    PrintMetadata("down_pcmm", environment, down);
    std::vector<cheddar::transform::Ct> down_vector;
    down_vector.push_back(std::move(down));
    const auto residual =
        LevelDown(environment, encrypted_input, down_pcmm.OutputLevel());
    PrintMetadata("residual", environment, residual.front());
    const auto output = cheddar::transform::AddResidual(
        environment.context, residual, down_vector);
    const auto stats = cheddar::transform::ComparePacked(
        environment, output,
        cheddar::transform::PackHidden(layout, expected, hidden),
        cheddar::transform::HiddenActiveMask(layout, hidden));
    std::cout << std::scientific
              << "[Verification] pipeline=ffn rmse=" << stats.rmse
              << " mean_abs=" << stats.mean_abs
              << " max_abs=" << stats.max_abs
              << " inactive_max_abs=" << stats.inactive_max_abs
              << " nonfinite=" << stats.nonfinite_count
              << " rmsnorm_level=" << norm.OutputLevel()
              << " up_gate_level=" << up_pcmm.OutputLevel()
              << " silu_level=" << silu.OutputLevel()
              << " gated_level=" << gated.OutputLevel()
              << " down_level=" << down_pcmm.OutputLevel()
              << " bootstraps=2" << std::endl;
    return stats.nonfinite_count == 0 && stats.max_abs <= 0.01 &&
                   stats.inactive_max_abs <= 0.01
               ? 0
               : 1;
  } catch (const std::exception& error) {
    std::cerr << "FFN pipeline failure: " << error.what() << std::endl;
    return 1;
  }
}
