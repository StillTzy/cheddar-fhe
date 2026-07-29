#include "Testbed.h"
#include "extension/LinearTransform.h"
#include "extension/StripedMatrix.h"
#include "extension/UnscaledLinearTransform.h"
#include "extension/jiang/JiangColumnPacking.h"

static constexpr int num_slots = 1 << 15;

static constexpr int warm_up = 5;

namespace {

StripedMatrix MakeTwoDiagonalTransform(int slots, int rotation,
                                       double identity_weight,
                                       double rotation_weight) {
  StripedMatrix matrix(slots, slots);
  matrix.try_emplace(0, slots, Complex{identity_weight, 0.0});
  matrix.try_emplace(rotation, slots, Complex{rotation_weight, 0.0});
  return matrix;
}

StripedMatrix MakeDenseRotationTransform(int slots, int first_rotation,
                                         int diagonal_count) {
  StripedMatrix matrix(slots, slots);
  const double weight = 1.0 / static_cast<double>(diagonal_count);
  for (int offset = 0; offset < diagonal_count; ++offset) {
    matrix.try_emplace(first_rotation + offset, slots, Complex{weight, 0.0});
  }
  return matrix;
}

std::vector<Complex> ApplyDenseRotations(const std::vector<Complex>& input,
                                         int first_rotation,
                                         int diagonal_count) {
  std::vector<Complex> expected(input.size(), Complex{0.0, 0.0});
  const double weight = 1.0 / static_cast<double>(diagonal_count);
  for (std::size_t slot = 0; slot < input.size(); ++slot) {
    for (int offset = 0; offset < diagonal_count; ++offset) {
      const std::size_t source =
          (slot + first_rotation + offset) % input.size();
      expected[slot] += weight * input[source];
    }
  }
  return expected;
}

}  // namespace

TEST_P(Testbed64, LinearTransformSingleBeta) {
  using word = uint64_t;
  constexpr int input_level = 5;
  const int num_q = param_->LevelToNP(input_level).GetNumQ();
  ASSERT_EQ((num_q + GetAlpha() - 1) / GetAlpha(), 1);

  StripedMatrix matrix(num_slots, num_slots);
  for (int diagonal = 0; diagonal < 4; ++diagonal) {
    matrix.try_emplace(diagonal, num_slots, Complex{0.25, 0.0});
  }
  LinearTransform<word> transform(context_, matrix, input_level,
                                  param_->GetRescalePrimeProd(input_level), 2,
                                  2);
  EvkRequest request;
  transform.AddRequiredRotations(request);
  interface_->PrepareRotationKey(request);

  std::vector<Complex> input;
  GenerateRandomMessage(input, num_slots, -0.5, 0.5, false);
  std::vector<Complex> expected(num_slots, Complex{0.0, 0.0});
  for (int slot = 0; slot < num_slots; ++slot) {
    for (int diagonal = 0; diagonal < 4; ++diagonal) {
      expected[slot] += 0.25 * input[(slot + diagonal) % num_slots];
    }
  }

  Ciphertext<word> encrypted;
  EncodeAndEncrypt(encrypted, input, input_level);
  for (int iteration = 0; iteration < 3; ++iteration) {
    Ciphertext<word> evaluated;
    transform.Evaluate(context_, evaluated, encrypted, interface_->GetEvkMap());

    std::vector<Complex> actual;
    DecryptAndDecode(actual, evaluated);
    CompareMessages(expected, actual, true);
  }
}

TEST_P(Testbed64, LinearTransformWithoutZeroGiantStep) {
  using word = uint64_t;
  constexpr int input_level = 5;

  StripedMatrix matrix(num_slots, num_slots);
  for (int diagonal = 4; diagonal < 8; ++diagonal) {
    matrix.try_emplace(diagonal, num_slots, Complex{0.25, 0.0});
  }
  LinearTransform<word> transform(context_, matrix, input_level,
                                  param_->GetRescalePrimeProd(input_level), 2,
                                  4);
  EvkRequest request;
  transform.AddRequiredRotations(request);
  interface_->PrepareRotationKey(request);

  std::vector<Complex> input;
  GenerateRandomMessage(input, num_slots, -0.5, 0.5, false);
  std::vector<Complex> expected(num_slots, Complex{0.0, 0.0});
  for (int slot = 0; slot < num_slots; ++slot) {
    for (int diagonal = 4; diagonal < 8; ++diagonal) {
      expected[slot] += 0.25 * input[(slot + diagonal) % num_slots];
    }
  }

  Ciphertext<word> encrypted;
  EncodeAndEncrypt(encrypted, input, input_level);
  for (int iteration = 0; iteration < 3; ++iteration) {
    Ciphertext<word> evaluated;
    transform.Evaluate(context_, evaluated, encrypted, interface_->GetEvkMap());

    std::vector<Complex> actual;
    DecryptAndDecode(actual, evaluated);
    CompareMessages(expected, actual, true);
  }
}

TEST_P(Testbed64, UnscaledLinearTransformComposesBeforeSingleRescale) {
  using word = uint64_t;
  constexpr int input_level = 4;
  const double stage_scale =
      std::sqrt(param_->GetRescalePrimeProd(input_level));
  UnscaledLinearTransform<word> first(
      context_, MakeTwoDiagonalTransform(num_slots, 1, 0.5, 0.25), input_level,
      stage_scale);
  UnscaledLinearTransform<word> second(
      context_, MakeTwoDiagonalTransform(num_slots, 2, 1.0, -0.5), input_level,
      stage_scale);

  EvkRequest request;
  first.AddRequiredRotations(request);
  second.AddRequiredRotations(request);
  ASSERT_EQ(request.size(), 2U);
  EXPECT_EQ(request.at(1), input_level);
  EXPECT_EQ(request.at(2), input_level);
  interface_->PrepareRotationKey(request);

  std::vector<Complex> input;
  GenerateRandomMessage(input, num_slots, -0.25, 0.25, false);
  std::vector<Complex> first_plain(num_slots, Complex{0.0, 0.0});
  std::vector<Complex> expected(num_slots, Complex{0.0, 0.0});
  for (int slot = 0; slot < num_slots; ++slot) {
    first_plain[slot] =
        0.5 * input[slot] + 0.25 * input[(slot + 1) % num_slots];
  }
  for (int slot = 0; slot < num_slots; ++slot) {
    expected[slot] =
        first_plain[slot] - 0.5 * first_plain[(slot + 2) % num_slots];
  }

  Ciphertext<word> encrypted;
  EncodeAndEncrypt(encrypted, input, input_level);
  for (int iteration = 0; iteration < 3; ++iteration) {
    Ciphertext<word> intermediate;
    Ciphertext<word> unscaled;
    Ciphertext<word> evaluated;
    first.Evaluate(context_, intermediate, encrypted, interface_->GetEvkMap());
    second.Evaluate(context_, unscaled, intermediate, interface_->GetEvkMap());
    EXPECT_EQ(param_->NPToLevel(intermediate.GetNP()), input_level);
    EXPECT_EQ(param_->NPToLevel(unscaled.GetNP()), input_level);
    context_->Rescale(evaluated, unscaled);
    EXPECT_EQ(param_->NPToLevel(evaluated.GetNP()), input_level - 1);
    EXPECT_NEAR(evaluated.GetScale() / encrypted.GetScale(), 1.0, 1e-6);

    std::vector<Complex> actual;
    DecryptAndDecode(actual, evaluated);
    CompareMessages(expected, actual, false, 2e-3);
  }
}

TEST_P(Testbed64, UnscaledLinearTransformGiantStepZeroPresentAndMissing) {
  using word = uint64_t;
  constexpr int input_level = 4;
  constexpr int diagonal_count = 513;
  const double plaintext_scale = param_->GetRescalePrimeProd(input_level);
  UnscaledLinearTransform<word> with_zero(
      context_, MakeDenseRotationTransform(num_slots, 0, diagonal_count),
      input_level, plaintext_scale);
  UnscaledLinearTransform<word> without_zero(
      context_, MakeDenseRotationTransform(num_slots, 512, diagonal_count),
      input_level, plaintext_scale);

  EvkRequest with_zero_request;
  EvkRequest without_zero_request;
  with_zero.AddRequiredRotations(with_zero_request);
  without_zero.AddRequiredRotations(without_zero_request);
  ASSERT_EQ(with_zero_request.size(), 2U);
  ASSERT_EQ(without_zero_request.size(), 3U);
  EXPECT_NE(with_zero_request.find(1), with_zero_request.end());
  EXPECT_NE(without_zero_request.find(1), without_zero_request.end());
  EXPECT_NE(without_zero_request.find(512), without_zero_request.end());
  for (const auto& [rotation, level] : with_zero_request) {
    EXPECT_GT(rotation, 0);
    EXPECT_EQ(level, input_level);
  }
  for (const auto& [rotation, level] : without_zero_request) {
    EXPECT_GT(rotation, 0);
    EXPECT_EQ(level, input_level);
  }
  EvkRequest request = with_zero_request;
  for (const auto& [rotation, level] : without_zero_request) {
    request.AddRequest(rotation, level);
  }
  interface_->PrepareRotationKey(request);

  std::vector<Complex> input(num_slots);
  for (int slot = 0; slot < num_slots; ++slot) {
    input[slot] = Complex{static_cast<double>((slot % 29) - 14) / 64.0, 0.0};
  }
  Ciphertext<word> encrypted;
  EncodeAndEncrypt(encrypted, input, input_level);

  const auto verify = [&](const UnscaledLinearTransform<word>& transform,
                          int first_rotation) {
    Ciphertext<word> unscaled;
    Ciphertext<word> evaluated;
    transform.Evaluate(context_, unscaled, encrypted, interface_->GetEvkMap());
    EXPECT_EQ(param_->NPToLevel(unscaled.GetNP()), input_level);
    context_->Rescale(evaluated, unscaled);
    EXPECT_EQ(param_->NPToLevel(evaluated.GetNP()), input_level - 1);
    const auto expected =
        ApplyDenseRotations(input, first_rotation, diagonal_count);
    std::vector<Complex> actual;
    DecryptAndDecode(actual, evaluated);
    CompareMessages(expected, actual, false, 3e-3);
  };
  verify(with_zero, 0);
  verify(without_zero, 512);
}

TEST_P(Testbed64, JiangColumnPackingMultipliesMultiplePeriodLanesRepeatedly) {
  using word = uint64_t;
  constexpr int input_level = 3;
  constexpr std::size_t dimension = 4;
  constexpr std::size_t period = dimension * dimension;
  const std::size_t lanes = num_slots / period;
  cheddar::jiang::JiangColumnPackingEngine<word> engine(context_, dimension,
                                                        num_slots, input_level);
  EXPECT_EQ(engine.Dimension(), dimension);
  EXPECT_EQ(engine.Period(), period);
  EXPECT_EQ(engine.Lanes(), lanes);
  EXPECT_EQ(engine.InputLevel(), input_level);
  EXPECT_EQ(engine.OutputLevel(), input_level - 2);

  EvkRequest request;
  engine.AddRequiredRotations(request);
  const std::set<int> expected_rotations = {
      1, static_cast<int>(dimension), num_slots - static_cast<int>(dimension),
      num_slots - 1};
  ASSERT_EQ(request.size(), expected_rotations.size());
  for (int rotation : expected_rotations) {
    EXPECT_EQ(request.at(rotation), input_level);
  }
  interface_->PrepareRotationKey(request);

  std::vector<Complex> sigma(num_slots, Complex{0.0, 0.0});
  std::vector<Complex> tau(num_slots, Complex{0.0, 0.0});
  std::vector<Complex> expected(num_slots, Complex{0.0, 0.0});
  for (std::size_t lane = 0; lane < lanes; ++lane) {
    const std::size_t base = lane * period;
    double left[dimension][dimension];
    double right[dimension][dimension];
    for (std::size_t row = 0; row < dimension; ++row) {
      for (std::size_t column = 0; column < dimension; ++column) {
        left[row][column] =
            (static_cast<double>((lane + 2 * row + column) % 11) - 5.0) / 32.0;
        right[row][column] =
            (static_cast<double>((3 * lane + row + 2 * column) % 13) - 6.0) /
            32.0;
      }
    }
    for (std::size_t row = 0; row < dimension; ++row) {
      for (std::size_t column = 0; column < dimension; ++column) {
        const std::size_t inner = (row + column) % dimension;
        const std::size_t slot =
            base + cheddar::jiang::ColumnPackedSlot(row, column, dimension);
        sigma[slot] = left[row][inner];
        tau[slot] = right[inner][column];
        double product = 0.0;
        for (std::size_t k = 0; k < dimension; ++k) {
          product += left[row][k] * right[k][column];
        }
        expected[slot] = product;
      }
    }
  }

  Ciphertext<word> encrypted_sigma;
  Ciphertext<word> encrypted_tau;
  EncodeAndEncrypt(encrypted_sigma, sigma, input_level);
  EncodeAndEncrypt(encrypted_tau, tau, input_level);
  const auto lhs_operands = engine.ComputeLhsOperands(context_, encrypted_sigma,
                                                      interface_->GetEvkMap());
  const auto rhs_operands = engine.ComputeRhsOperands(context_, encrypted_tau,
                                                      interface_->GetEvkMap());
  ASSERT_EQ(lhs_operands.powers.size(), dimension);
  ASSERT_EQ(rhs_operands.powers.size(), dimension);
  const double expected_scale = encrypted_sigma.GetScale() *
                                encrypted_tau.GetScale() /
                                param_->GetRescalePrimeProd(input_level - 1);
  for (int iteration = 0; iteration < 3; ++iteration) {
    Ciphertext<word> evaluated;
    if (iteration == 0) {
      engine.Evaluate(context_, evaluated, encrypted_sigma, encrypted_tau,
                      interface_->GetEvkMap());
    } else {
      engine.EvaluatePrepared(context_, evaluated, lhs_operands, rhs_operands,
                              interface_->GetEvkMap());
    }
    EXPECT_EQ(param_->NPToLevel(evaluated.GetNP()), engine.OutputLevel());
    EXPECT_NEAR(evaluated.GetScale() / expected_scale, 1.0, 1e-5);
    std::vector<Complex> actual;
    DecryptAndDecode(actual, evaluated);
    CompareMessages(expected, actual, false, 5e-3);
  }
}

TEST_P(Testbed64, TensorAccumMatchesRepeatedTensorProducts) {
  using word = uint64_t;
  constexpr int input_level = 3;
  constexpr std::size_t operand_count = 5;
  std::vector<Ciphertext<word>> lhs(operand_count);
  std::vector<Ciphertext<word>> rhs(operand_count);
  std::vector<const Ciphertext<word>*> lhs_ptrs;
  std::vector<const Ciphertext<word>*> rhs_ptrs;
  std::vector<Complex> expected(num_slots, Complex{0.0, 0.0});
  for (std::size_t operand = 0; operand < operand_count; ++operand) {
    std::vector<Complex> lhs_message(num_slots);
    std::vector<Complex> rhs_message(num_slots);
    for (int slot = 0; slot < num_slots; ++slot) {
      lhs_message[slot] =
          Complex{static_cast<double>((slot + 3 * operand) % 17) / 128.0, 0.0};
      rhs_message[slot] =
          Complex{static_cast<double>((2 * slot + operand) % 19) / 128.0, 0.0};
      expected[slot] += lhs_message[slot] * rhs_message[slot];
    }
    EncodeAndEncrypt(lhs[operand], lhs_message, input_level);
    EncodeAndEncrypt(rhs[operand], rhs_message, input_level);
    lhs_ptrs.push_back(&lhs[operand]);
    rhs_ptrs.push_back(&rhs[operand]);
  }

  Ciphertext<word> fused_raw;
  context_->TensorAccum(fused_raw, lhs_ptrs, rhs_ptrs);
  ASSERT_TRUE(fused_raw.HasRx());
  EXPECT_EQ(param_->NPToLevel(fused_raw.GetNP()), input_level);

  Ciphertext<word> repeated_raw;
  for (std::size_t operand = 0; operand < operand_count; ++operand) {
    Ciphertext<word> product;
    context_->Mult(product, lhs[operand], rhs[operand]);
    if (operand == 0) {
      repeated_raw = std::move(product);
    } else {
      Ciphertext<word> sum;
      context_->Add(sum, repeated_raw, product);
      repeated_raw = std::move(sum);
    }
  }

  Ciphertext<word> fused;
  Ciphertext<word> repeated;
  context_->RelinearizeRescale(fused, fused_raw,
                               interface_->GetMultiplicationKey());
  context_->RelinearizeRescale(repeated, repeated_raw,
                               interface_->GetMultiplicationKey());
  std::vector<Complex> fused_message;
  std::vector<Complex> repeated_message;
  DecryptAndDecode(fused_message, fused);
  DecryptAndDecode(repeated_message, repeated);
  CompareMessages(expected, fused_message, false, 2e-3);
  CompareMessages(repeated_message, fused_message, false, 1e-8);
}

TEST_P(Testbed32, Bootstrap) {
  using word = uint32_t;
  std::cout << "Preparing for bootstrapping (num_slots: " << num_slots << ")"
            << std::endl;
  std::shared_ptr<BootContext<word>> boot_context =
      std::dynamic_pointer_cast<BootContext<word>>(context_);
  boot_context->PrepareEvalMod();
  boot_context->PrepareEvalSpecialFFT(num_slots);
  EvkRequest req;
  boot_context->AddRequiredRotations(req, num_slots);
  interface_->PrepareRotationKey(req);

  std::vector<Complex> msg1;
  GenerateRandomMessage(msg1, num_slots);
  Ciphertext<word> ct1;

  Ciphertext<word> ct_res;
  std::vector<Complex> res;

  __ProfileStart("Boot-Basic", warm_up, EncodeAndEncrypt(ct1, msg1, 0));
  boot_context->Boot(ct_res, ct1, interface_->GetEvkMap());
  __ProfileEnd("Boot-Basic");

  // check correctness
  DecryptAndDecode(res, ct_res);
  CompareMessages(msg1, res);

  __ProfileStart("Boot-MinKS", warm_up, EncodeAndEncrypt(ct1, msg1, 0));
  boot_context->Boot(ct_res, ct1, interface_->GetEvkMap(), true);
  __ProfileEnd("Boot-MinKS");

  // check correctness
  DecryptAndDecode(res, ct_res);
  CompareMessages(msg1, res);
}

INSTANTIATE_TEST_SUITE_P(
    Cheddar, Testbed32,
    testing::Values("bootparam_30.json", "bootparam_35.json",
                    "bootparam_40.json"),
    [](const testing::TestParamInfo<Testbed32::ParamType>& info) {
      std::string param_name = info.param;
      std::replace(param_name.begin(), param_name.end(), '.', '_');
      return param_name;
    });

TEST_P(Testbed64, Bootstrap) {
  using word = uint64_t;
  std::cout << "Preparing for bootstrapping (num_slots: " << num_slots << ")"
            << std::endl;
  std::shared_ptr<BootContext<word>> boot_context =
      std::dynamic_pointer_cast<BootContext<word>>(context_);
  boot_context->PrepareEvalMod();
  boot_context->PrepareEvalSpecialFFT(num_slots);
  EvkRequest req;
  boot_context->AddRequiredRotations(req, num_slots);
  interface_->PrepareRotationKey(req);

  std::vector<Complex> msg1;
  GenerateRandomMessage(msg1, num_slots);
  Ciphertext<word> ct1;

  Ciphertext<word> ct_res;
  std::vector<Complex> res;

  __ProfileStart("Boot-Basic", warm_up, EncodeAndEncrypt(ct1, msg1, 0));
  boot_context->Boot(ct_res, ct1, interface_->GetEvkMap());
  __ProfileEnd("Boot-Basic");

  // check correctness
  DecryptAndDecode(res, ct_res);
  CompareMessages(msg1, res);

  __ProfileStart("Boot-MinKS", warm_up, EncodeAndEncrypt(ct1, msg1, 0));
  boot_context->Boot(ct_res, ct1, interface_->GetEvkMap(), true);
  __ProfileEnd("Boot-MinKS");

  // check correctness
  DecryptAndDecode(res, ct_res);
  CompareMessages(msg1, res);
}

INSTANTIATE_TEST_SUITE_P(
    Cheddar, Testbed64, testing::Values("bootparam_40_64bit.json"),
    [](const testing::TestParamInfo<Testbed64::ParamType>& info) {
      std::string param_name = info.param;
      std::replace(param_name.begin(), param_name.end(), '.', '_');
      return param_name;
    });
