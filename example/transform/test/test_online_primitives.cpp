#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "common/bootstrap.h"
#include "common/environment.h"
#include "common/timing.h"
#include "residual/residual.h"

int main(int argc, char** argv) {
  try {
    std::string profile_name = "rect64";
    std::string operation = "bootstrap";
    std::string parameter_path =
        std::string(TRANSFORMER_PARAMETER_DIR) +
        "/bootparam_40_64bit.json";
    int input_level = 6;
    int output_level = 5;
    std::size_t warmup_runs = 1;
    std::size_t measured_runs = 1;
    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      if (argument == "--profile" && index + 1 < argc) {
        profile_name = argv[++index];
      } else if (argument == "--operation" && index + 1 < argc) {
        operation = argv[++index];
      } else if (argument == "--parameters" && index + 1 < argc) {
        parameter_path = argv[++index];
      } else if (argument == "--input-level" && index + 1 < argc) {
        input_level = std::stoi(argv[++index]);
      } else if (argument == "--output-level" && index + 1 < argc) {
        output_level = std::stoi(argv[++index]);
      } else if (argument == "--warmup" && index + 1 < argc) {
        warmup_runs = std::stoull(argv[++index]);
      } else if (argument == "--runs" && index + 1 < argc) {
        measured_runs = std::stoull(argv[++index]);
      } else {
        std::cerr << "Usage: " << argv[0]
                  << " --operation bootstrap|leveldown|residual"
                  << " [--profile NAME] [--input-level L]"
                  << " [--output-level L] [--warmup N] [--runs N]"
                  << " [--parameters FILE]" << std::endl;
        return 2;
      }
    }
    const auto logical = cheddar::transform::PlanTransformerLayout(
        cheddar::transform::CanonicalProfile(profile_name));
    auto environment =
        cheddar::transform::LoadMoeEnvironment(parameter_path);
    const auto layout =
        cheddar::transform::PadLayoutToCryptoSlots(logical, environment);
    std::vector<double> first(layout.slots);
    std::vector<double> second(layout.slots);
    for (std::size_t slot = 0; slot < layout.slots; ++slot) {
      first[slot] = 0.05 * std::sin(static_cast<double>(slot + 1) / 41.0);
      second[slot] = 0.03 * std::cos(static_cast<double>(slot + 2) / 47.0);
    }
    auto left =
        cheddar::transform::EncryptAtLevel(environment, first, input_level);
    cheddar::transform::Ct result;
    std::vector<double> samples;
    int actual_output_level = -1;
    if (operation == "bootstrap") {
      cheddar::transform::PreparedBootstrap bootstrap(
          environment.context, *environment.interface, layout.slots);
      bootstrap.Prepare(input_level, left.GetScale());
      environment.interface->PrepareRotationKey(bootstrap.RotationRequests());
      samples = cheddar::transform::MeasureOnlineMilliseconds(
          warmup_runs, measured_runs,
          [&] { result = bootstrap.Evaluate(left); });
      actual_output_level = bootstrap.OutputLevel();
    } else if (operation == "leveldown") {
      if (output_level < 0 || output_level >= input_level) {
        throw std::invalid_argument(
            "leveldown output level must be below input level");
      }
      samples = cheddar::transform::MeasureOnlineMilliseconds(
          warmup_runs, measured_runs, [&] {
            environment.context->LevelDown(result, left, output_level);
          });
      actual_output_level = output_level;
    } else if (operation == "residual") {
      auto right =
          cheddar::transform::EncryptAtLevel(environment, second, input_level);
      right.SetScale(left.GetScale());
      std::vector<cheddar::transform::Ct> residual(1);
      std::vector<cheddar::transform::Ct> update(1);
      environment.context->Copy(residual[0], left);
      environment.context->Copy(update[0], right);
      std::vector<cheddar::transform::Ct> output;
      samples = cheddar::transform::MeasureOnlineMilliseconds(
          warmup_runs, measured_runs, [&] {
            output = cheddar::transform::AddResidual(
                environment.context, residual, update);
          });
      result = std::move(output.front());
      actual_output_level = input_level;
    } else {
      throw std::invalid_argument("unknown online primitive operation");
    }
    cheddar::transform::PrintOnlineTiming(operation, profile_name, 1, samples);
    const auto decoded = cheddar::transform::DecryptReal(environment, result);
    std::size_t nonfinite = 0;
    for (double value : decoded) {
      if (!std::isfinite(value)) ++nonfinite;
    }
    std::cout << "[Verification] component=" << operation
              << " profile=" << profile_name
              << " input_level=" << input_level
              << " output_level=" << actual_output_level
              << " nonfinite=" << nonfinite << " status="
              << (nonfinite == 0 ? "PASS" : "FAIL") << std::endl;
    return nonfinite == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "Online primitive failure: " << error.what() << std::endl;
    return 1;
  }
}
