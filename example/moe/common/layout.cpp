#include "layout.h"

#include <algorithm>
#include <cctype>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace cheddar::moe {
namespace {

std::size_t ParseDigits(const std::string& value, const char* context) {
  if (value.empty()) {
    throw std::invalid_argument(std::string(context) + " is empty");
  }
  std::size_t result = 0;
  for (const char character : value) {
    if (!std::isdigit(static_cast<unsigned char>(character))) {
      throw std::invalid_argument(std::string(context) +
                                  " contains a non-decimal digit");
    }
    const std::size_t digit = static_cast<std::size_t>(character - '0');
    if (result > (std::numeric_limits<std::size_t>::max() - digit) / 10) {
      throw std::overflow_error(std::string(context) + " overflows size_t");
    }
    result = result * 10 + digit;
  }
  return result;
}

Rational Reduce(Rational value) {
  if (value.numerator == 0 || value.denominator == 0) {
    throw std::invalid_argument("capacity factor must be positive");
  }
  const std::size_t divisor = std::gcd(value.numerator, value.denominator);
  value.numerator /= divisor;
  value.denominator /= divisor;
  return value;
}

}  // namespace

Rational ParseCapacityFactor(const std::string& value) {
  const std::size_t slash = value.find('/');
  const std::size_t dot = value.find('.');
  if (slash != std::string::npos && dot != std::string::npos) {
    throw std::invalid_argument(
        "capacity factor cannot mix fraction and decimal syntax");
  }
  if (slash != std::string::npos) {
    if (value.find('/', slash + 1) != std::string::npos) {
      throw std::invalid_argument("capacity factor contains multiple slashes");
    }
    return Reduce({ParseDigits(value.substr(0, slash), "capacity numerator"),
                   ParseDigits(value.substr(slash + 1),
                               "capacity denominator")});
  }
  if (dot == std::string::npos) {
    return Reduce({ParseDigits(value, "capacity factor"), 1});
  }
  if (value.find('.', dot + 1) != std::string::npos) {
    throw std::invalid_argument("capacity factor contains multiple dots");
  }
  const std::string whole = value.substr(0, dot);
  const std::string fractional = value.substr(dot + 1);
  if (whole.empty() || fractional.empty()) {
    throw std::invalid_argument(
        "capacity factor decimal requires digits on both sides of the dot");
  }
  std::size_t denominator = 1;
  for (std::size_t index = 0; index < fractional.size(); ++index) {
    denominator = CheckedMultiply(denominator, 10, "capacity denominator");
  }
  const std::size_t whole_numerator =
      CheckedMultiply(ParseDigits(whole, "capacity whole part"), denominator,
                      "capacity numerator");
  const std::size_t fractional_numerator =
      ParseDigits(fractional, "capacity fractional part");
  if (fractional_numerator >
      std::numeric_limits<std::size_t>::max() - whole_numerator) {
    throw std::overflow_error("capacity numerator overflows size_t");
  }
  const std::size_t numerator = whole_numerator + fractional_numerator;
  return Reduce({numerator, denominator});
}

std::string FormatRational(const Rational& value) {
  const Rational reduced = Reduce(value);
  return reduced.denominator == 1
             ? std::to_string(reduced.numerator)
             : std::to_string(reduced.numerator) + "/" +
                   std::to_string(reduced.denominator);
}

CapacityResult ComputeCapacity(std::size_t top_k,
                               std::size_t sequence_length,
                               std::size_t num_experts,
                               const Rational& capacity_factor) {
  if (top_k == 0 || sequence_length == 0 || num_experts == 0 ||
      capacity_factor.numerator == 0 || capacity_factor.denominator == 0) {
    throw std::invalid_argument("capacity inputs must be positive");
  }
  const std::size_t numerator = CheckedMultiply(
      CheckedMultiply(top_k, sequence_length, "capacity numerator"),
      capacity_factor.numerator, "capacity numerator");
  const std::size_t divisor = CheckedMultiply(
      num_experts, capacity_factor.denominator, "capacity divisor");
  return {numerator / divisor, numerator % divisor, divisor};
}

std::size_t CeilDiv(std::size_t value, std::size_t divisor) {
  if (divisor == 0) throw std::invalid_argument("ceil division by zero");
  return value / divisor + (value % divisor != 0 ? 1 : 0);
}

std::size_t CheckedMultiply(std::size_t left, std::size_t right,
                            const char* context) {
  if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
    throw std::overflow_error(std::string(context) + " multiplication overflow");
  }
  return left * right;
}

bool IsPowerOfTwo(std::size_t value) {
  return value != 0 && (value & (value - 1)) == 0;
}

std::size_t NextPowerOfTwo(std::size_t value, const char* context) {
  if (value == 0) {
    throw std::invalid_argument(std::string(context) + " must be positive");
  }
  std::size_t result = 1;
  while (result < value) {
    if (result > std::numeric_limits<std::size_t>::max() / 2) {
      throw std::overflow_error(std::string(context) +
                                " next power of two overflows size_t");
    }
    result *= 2;
  }
  return result;
}

std::size_t FloorPowerOfTwoSqrt(std::size_t numerator,
                                std::size_t denominator,
                                const char* context) {
  if (denominator == 0 || numerator < denominator) {
    throw std::invalid_argument(std::string(context) +
                                " requires numerator / denominator >= 1");
  }
  const std::size_t quotient = numerator / denominator;
  std::size_t result = 1;
  while (result <= std::numeric_limits<std::size_t>::max() / 2) {
    const std::size_t candidate = result * 2;
    if (candidate > quotient / candidate) break;
    result = candidate;
  }
  return result;
}

std::pair<std::size_t, std::size_t> GroupedLanePlan::Locate(
    std::size_t logical_lane) const {
  if (logical_lane >= logical_lanes || lanes_per_group == 0) {
    throw std::out_of_range("grouped logical lane out of range");
  }
  return {logical_lane / lanes_per_group,
          logical_lane % lanes_per_group};
}

std::size_t GroupedLanePlan::LogicalLane(
    std::size_t group, std::size_t lane_in_group) const {
  if (group >= num_groups || lane_in_group >= GroupLaneCount(group)) {
    throw std::out_of_range("grouped physical lane out of range");
  }
  return group * lanes_per_group + lane_in_group;
}

std::size_t GroupedLanePlan::GroupLaneCount(std::size_t group) const {
  if (group >= num_groups) {
    throw std::out_of_range("lane group out of range");
  }
  const std::size_t first = group * lanes_per_group;
  if (first >= logical_lanes) return 0;
  return std::min(lanes_per_group, logical_lanes - first);
}

GroupedLanePlan PlanGroupedLanes(std::size_t logical_lanes,
                                 std::size_t physical_lanes,
                                 const char* context) {
  if (logical_lanes == 0 || physical_lanes == 0) {
    throw std::invalid_argument(std::string(context == nullptr ? "lane plan"
                                                                : context) +
                                " lane counts must be positive");
  }
  GroupedLanePlan result;
  result.logical_lanes = logical_lanes;
  result.physical_lanes = physical_lanes;
  result.lanes_per_group = std::min(logical_lanes, physical_lanes);
  result.num_groups = CeilDiv(logical_lanes, result.lanes_per_group);
  return result;
}

MoeLayoutPlan PlanMoeLayout(const SemanticMoeShape& shape,
                            MoePaddingPolicy policy) {
  if (shape.sequence_length == 0 || shape.num_experts == 0 ||
      shape.top_k == 0 || shape.top_k > shape.num_experts) {
    throw std::invalid_argument("invalid semantic MoE shape");
  }

  const std::size_t num_experts_layout =
      NextPowerOfTwo(shape.num_experts, "expert layout");
  // Capacity is derived from the expert width used by the routing layout.
  // Dummy experts participate in the physical denominator even though their
  // scores and outputs remain inactive.
  const CapacityResult capacity =
      ComputeCapacity(shape.top_k, shape.sequence_length, num_experts_layout,
                      shape.capacity_factor);
  if (capacity.quotient == 0) {
    throw std::invalid_argument("physical MoE capacity is zero");
  }

  MoeLayoutPlan result;
  result.sequence_length_model = shape.sequence_length;
  result.num_experts_model = shape.num_experts;
  result.top_k_model = shape.top_k;
  result.top_t_model = capacity.quotient;
  result.hidden_size_model = shape.hidden_size;
  result.sequence_length_layout = shape.sequence_length;
  result.num_experts_layout = num_experts_layout;
  result.top_k_layout = shape.top_k;
  result.top_t_layout = capacity.quotient;
  result.hidden_size_layout = shape.hidden_size;
  result.capacity_remainder = capacity.remainder;
  result.capacity_divisor = capacity.divisor;
  result.padded_experts = result.num_experts_layout != shape.num_experts;

  if (policy == MoePaddingPolicy::kDispatchCombine) {
    result.top_k_layout = NextPowerOfTwo(shape.top_k, "top-k layout");
    result.top_t_layout = NextPowerOfTwo(capacity.quotient, "rank layout");
    result.padded_ranks = result.top_t_layout != capacity.quotient;
  }
  return result;
}

BitonicRoutingLayoutPlan PlanBitonicRoutingLayout(
    const SemanticMoeShape& shape, std::size_t num_slots) {
  if (num_slots == 0) {
    throw std::invalid_argument("Bitonic routing requires positive slots");
  }
  if (!IsPowerOfTwo(shape.sequence_length)) {
    throw std::invalid_argument(
        "Bitonic routing requires power-of-two sequence length");
  }

  BitonicRoutingLayoutPlan result;
  result.moe = PlanMoeLayout(shape, MoePaddingPolicy::kRouting);
  result.top_k_network =
      NextPowerOfTwo(result.moe.top_k_model, "Bitonic top-k network");
  result.top_t_network =
      NextPowerOfTwo(result.moe.top_t_model, "Bitonic top-t network");
  if (result.top_k_network > result.moe.num_experts_layout) {
    throw std::invalid_argument(
        "Bitonic top-k network exceeds the physical expert layout");
  }
  if (result.top_t_network > result.moe.sequence_length_layout) {
    throw std::invalid_argument(
        "Bitonic top-t network exceeds the sequence length");
  }

  result.cube_slots = CheckedMultiply(result.moe.num_experts_layout,
                                      result.moe.sequence_length_layout,
                                      "Bitonic cube slots");
  if (result.cube_slots > num_slots) {
    throw std::invalid_argument(
        "Bitonic routing requires E_layout * G <= num_slots");
  }
  if (num_slots % result.cube_slots != 0) {
    throw std::invalid_argument(
        "Bitonic routing requires its physical cube to divide num_slots");
  }
  result.cubes_per_ciphertext = num_slots / result.cube_slots;
  result.ranks_per_ciphertext = result.cubes_per_ciphertext;
  result.num_rank_ciphertexts =
      CeilDiv(result.moe.top_t_model, result.ranks_per_ciphertext);
  return result;
}

RankingIndependentRoutingLayoutPlan PlanRankingIndependentRoutingLayout(
    const SemanticMoeShape& shape, std::size_t num_slots) {
  if (num_slots == 0) {
    throw std::invalid_argument(
        "ranking-independent routing requires positive slots");
  }
  if (!IsPowerOfTwo(shape.sequence_length)) {
    throw std::invalid_argument(
        "ranking-independent routing requires power-of-two sequence length");
  }

  RankingIndependentRoutingLayoutPlan result;
  result.moe = PlanMoeLayout(shape, MoePaddingPolicy::kRouting);
  const std::size_t expert_square = CheckedMultiply(
      result.moe.num_experts_layout, result.moe.num_experts_layout,
      "ranking-independent Stage-1 footprint");
  const std::size_t sequence_square = CheckedMultiply(
      result.moe.sequence_length_layout, result.moe.sequence_length_layout,
      "ranking-independent Stage-2 footprint");
  if (expert_square > num_slots) {
    throw std::invalid_argument(
        "ranking-independent routing cannot fit E_layout^2 slots");
  }
  if (sequence_square > num_slots) {
    throw std::invalid_argument(
        "ranking-independent routing cannot fit G^2 slots");
  }
  if (num_slots % expert_square != 0) {
    throw std::invalid_argument(
        "ranking-independent routing requires num_slots divisible by E_layout^2");
  }
  if (num_slots % sequence_square != 0) {
    throw std::invalid_argument(
        "ranking-independent routing requires num_slots divisible by G^2");
  }

  result.stage1_tokens_per_ciphertext = num_slots / expert_square;
  result.stage2_experts_per_ciphertext = num_slots / sequence_square;
  if (!IsPowerOfTwo(result.stage1_tokens_per_ciphertext) ||
      !IsPowerOfTwo(result.stage2_experts_per_ciphertext)) {
    throw std::invalid_argument(
        "ranking-independent routing requires power-of-two derived block sizes");
  }
  result.num_stage1_ciphertexts = CeilDiv(
      result.moe.sequence_length_layout,
      result.stage1_tokens_per_ciphertext);
  result.num_stage2_ciphertexts = CeilDiv(
      result.moe.num_experts_layout,
      result.stage2_experts_per_ciphertext);
  if (result.moe.top_t_model > result.moe.sequence_length_layout) {
    throw std::invalid_argument(
        "ranking-independent top-t exceeds the sequence length");
  }
  return result;
}

}  // namespace cheddar::moe
