#undef ENABLE_EXTENSION

#include <chrono>
#include <cstdint>

#include "Testbed.h"
#include "common/PrimeUtils.h"
#include "extension/EvalPoly.h"

static constexpr int warm_up = 5;
using word = uint32_t;

TEST(PrimeUtils, FindsPrimitiveRootForLargeNttPrime) {
  constexpr std::uint64_t prime = 576460752300015617ULL;
  constexpr int order = 1 << 17;
  const std::uint64_t root =
      cheddar::primeutil::FindPrimitiveMthRoot<std::uint64_t>(order, prime);

  EXPECT_EQ(cheddar::primeutil::PowMod<std::uint64_t>(root, order, prime), 1U);
  EXPECT_NE(
      cheddar::primeutil::PowMod<std::uint64_t>(root, order / 2, prime), 1U);
}

TEST(EvalPolyMetadata, PreservesRequestedDegreeWhenEnabled) {
  std::vector<double> coefficients(128, 0.0);
  coefficients[0] = 0.5;
  coefficients[1] = 0.25;
  coefficients[2] = 0.125;
  coefficients[127] = 1e-12;
  EvalPoly<word> default_polynomial(coefficients, 10, 1.0, 1.0, true);
  EvalPoly<word> preserved_polynomial(coefficients, 10, 1.0, 1.0, true,
                                      /*preserve_degree=*/true);
  EXPECT_EQ(default_polynomial.GetPolyDegree(), 2);
  EXPECT_EQ(preserved_polynomial.GetPolyDegree(), 127);
}

TEST_P(Testbed32, EncodeDecode) {
  std::cout << "Encode and Decode functions exist for test purposes and their "
               "performance is not a priority."
            << std::endl;
  for (int level = 0; level <= param_->max_level_; level++) {
    std::vector<Complex> msg1;
    GenerateRandomMessage(msg1);

    Plaintext<word> pt1;
    Encode(pt1, msg1, level);

    std::vector<Complex> res;
    Decode(res, pt1);
    CompareMessages(msg1, res, level == param_->max_level_);
  }
}

TEST_P(Testbed32, EncodeEncryptDecryptDecode) {
  std::cout << "Encode, Encrypt, Decrypt and Decode functions exist for test "
               "purposes and their performance is not a priority."
            << std::endl;
  for (int level = 0; level <= param_->max_level_; level++) {
    std::vector<Complex> msg1;
    GenerateRandomMessage(msg1);

    Ciphertext<word> ct1;
    EncodeAndEncrypt(ct1, msg1, level);

    std::vector<Complex> res;
    DecryptAndDecode(res, ct1);
    CompareMessages(msg1, res, level == param_->max_level_);
  }
}

TEST_P(Testbed32, CtAddCt) {
  for (int level = 0; level <= param_->max_level_; level++) {
    std::vector<Complex> msg1, msg2;
    std::vector<Complex> true_res;
    GenerateRandomMessage(msg1);
    GenerateRandomMessage(msg2);
    for (int i = 0; i < static_cast<int>(msg1.size()); i++) {
      true_res.push_back(msg1[i] + msg2[i]);
    }
    Ciphertext<word> ct1, ct2;
    Ciphertext<word> ct_res;

    std::string name = "CtAddCt at level" + std::to_string(level);
    auto prepare_cts = [&]() {
      EncodeAndEncrypt(ct1, msg1, level);
      EncodeAndEncrypt(ct2, msg2, level);
    };

    __ProfileStart(name, warm_up, prepare_cts());
    context_->Add(ct_res, ct1, ct2);
    __ProfileEnd(name);

    std::vector<Complex> res;
    DecryptAndDecode(res, ct_res);
    CompareMessages(true_res, res, level == param_->max_level_);
  }
}

TEST_P(Testbed32, CtAddPt) {
  for (int level = 0; level <= param_->max_level_; level++) {
    std::vector<Complex> msg1, msg2;
    std::vector<Complex> true_res;
    GenerateRandomMessage(msg1);
    GenerateRandomMessage(msg2);
    for (int i = 0; i < static_cast<int>(msg1.size()); i++) {
      true_res.push_back(msg1[i] + msg2[i]);
    }
    Ciphertext<word> ct1;
    Plaintext<word> pt2;
    Ciphertext<word> ct_res;

    std::string name = "CtAddPt at level" + std::to_string(level);
    auto prepare_cts = [&]() {
      EncodeAndEncrypt(ct1, msg1, level);
      Encode(pt2, msg2, level);
    };

    __ProfileStart(name, warm_up, prepare_cts());
    context_->Add(ct_res, ct1, pt2);
    __ProfileEnd(name);

    std::vector<Complex> res;
    DecryptAndDecode(res, ct_res);
    CompareMessages(true_res, res, level == param_->max_level_);
  }
}

TEST_P(Testbed32, CtAddConst) {
  for (int level = 0; level <= param_->max_level_; level++) {
    std::vector<Complex> msg1, msg2;
    std::vector<Complex> true_res;
    GenerateRandomMessage(msg1);
    GenerateRandomMessage(msg2);
    double const_value = msg2[0].real();
    for (int i = 0; i < static_cast<int>(msg1.size()); i++) {
      true_res.push_back(msg1[i] + const_value);
    }
    Ciphertext<word> ct1;
    Constant<word> const2;
    Ciphertext<word> ct_res;

    std::string name = "CtAddConst at level" + std::to_string(level);
    auto prepare_cts = [&]() {
      EncodeAndEncrypt(ct1, msg1, level);
      EncodeConstant(const2, const_value, level);
    };

    __ProfileStart(name, warm_up, prepare_cts());
    context_->Add(ct_res, ct1, const2);
    __ProfileEnd(name);

    std::vector<Complex> res;
    DecryptAndDecode(res, ct_res);
    CompareMessages(true_res, res, level == param_->max_level_);
  }
}

TEST_P(Testbed32, CtSubCt) {
  for (int level = 0; level <= param_->max_level_; level++) {
    std::vector<Complex> msg1, msg2;
    std::vector<Complex> true_res;
    GenerateRandomMessage(msg1);
    GenerateRandomMessage(msg2);
    for (int i = 0; i < static_cast<int>(msg1.size()); i++) {
      true_res.push_back(msg1[i] - msg2[i]);
    }
    Ciphertext<word> ct1, ct2;
    Ciphertext<word> ct_res;

    std::string name = "CtSubCt at level" + std::to_string(level);
    auto prepare_cts = [&]() {
      EncodeAndEncrypt(ct1, msg1, level);
      EncodeAndEncrypt(ct2, msg2, level);
    };

    __ProfileStart(name, warm_up, prepare_cts());
    context_->Sub(ct_res, ct1, ct2);
    __ProfileEnd(name);

    std::vector<Complex> res;
    DecryptAndDecode(res, ct_res);
    CompareMessages(true_res, res, level == param_->max_level_);
  }
}

TEST_P(Testbed32, CtSubPt) {
  for (int level = 0; level <= param_->max_level_; level++) {
    std::vector<Complex> msg1, msg2;
    std::vector<Complex> true_res;
    GenerateRandomMessage(msg1);
    GenerateRandomMessage(msg2);
    for (int i = 0; i < static_cast<int>(msg1.size()); i++) {
      true_res.push_back(msg1[i] - msg2[i]);
    }
    Ciphertext<word> ct1;
    Plaintext<word> pt2;
    Ciphertext<word> ct_res;

    std::string name = "CtSubPt at level" + std::to_string(level);
    auto prepare_cts = [&]() {
      EncodeAndEncrypt(ct1, msg1, level);
      Encode(pt2, msg2, level);
    };

    __ProfileStart(name, warm_up, prepare_cts());
    context_->Sub(ct_res, ct1, pt2);
    __ProfileEnd(name);

    std::vector<Complex> res;
    DecryptAndDecode(res, ct_res);
    CompareMessages(true_res, res, level == param_->max_level_);
  }
}

TEST_P(Testbed32, CtSubConst) {
  for (int level = 0; level <= param_->max_level_; level++) {
    std::vector<Complex> msg1, msg2;
    std::vector<Complex> true_res;
    GenerateRandomMessage(msg1);
    GenerateRandomMessage(msg2);
    double const_value = msg2[0].real();
    for (int i = 0; i < static_cast<int>(msg1.size()); i++) {
      true_res.push_back(msg1[i] - const_value);
    }
    Ciphertext<word> ct1;
    Constant<word> const2;
    Ciphertext<word> ct_res;

    std::string name = "CtSubConst at level" + std::to_string(level);
    auto prepare_cts = [&]() {
      EncodeAndEncrypt(ct1, msg1, level);
      EncodeConstant(const2, const_value, level);
    };

    __ProfileStart(name, warm_up, prepare_cts());
    context_->Sub(ct_res, ct1, const2);
    __ProfileEnd(name);

    std::vector<Complex> res;
    DecryptAndDecode(res, ct_res);
    CompareMessages(true_res, res, level == param_->max_level_);
  }
}

TEST_P(Testbed32, NegCt) {
  for (int level = 0; level <= param_->max_level_; level++) {
    std::vector<Complex> msg1;
    std::vector<Complex> true_res;
    GenerateRandomMessage(msg1);
    for (int i = 0; i < static_cast<int>(msg1.size()); i++) {
      true_res.push_back(-msg1[i]);
    }
    Ciphertext<word> ct1;
    Ciphertext<word> ct_res;

    std::string name = "NegCt at level" + std::to_string(level);
    auto prepare_cts = [&]() { EncodeAndEncrypt(ct1, msg1, level); };

    __ProfileStart(name, warm_up, prepare_cts());
    context_->Neg(ct_res, ct1);
    __ProfileEnd(name);

    std::vector<Complex> res;
    DecryptAndDecode(res, ct_res);
    CompareMessages(true_res, res, level == param_->max_level_);
  }
}

TEST_P(Testbed32, CtMultPt) {
  for (int level = 1; level <= param_->max_level_; level++) {
    std::vector<Complex> msg1, msg2;
    std::vector<Complex> true_res;
    GenerateRandomMessage(msg1);
    GenerateRandomMessage(msg2);
    for (int i = 0; i < static_cast<int>(msg1.size()); i++) {
      true_res.push_back(msg1[i] * msg2[i]);
    }
    Ciphertext<word> ct1;
    Plaintext<word> pt2;
    Ciphertext<word> ct_res;

    std::string name =
        "CtMultPt (w/o rescaling) at level" + std::to_string(level);
    auto prepare_cts = [&]() {
      EncodeAndEncrypt(ct1, msg1, level);
      Encode(pt2, msg2, level);
    };

    __ProfileStart(name, warm_up, prepare_cts());
    context_->Mult(ct_res, ct1, pt2);
    __ProfileEnd(name);

    std::vector<Complex> res;
    DecryptAndDecode(res, ct_res);
    CompareMessages(true_res, res, level == param_->max_level_);
  }
}

TEST_P(Testbed32, CtMultConst) {
  for (int level = 1; level <= param_->max_level_; level++) {
    std::vector<Complex> msg1, msg2;
    std::vector<Complex> true_res;
    GenerateRandomMessage(msg1);
    GenerateRandomMessage(msg2);
    double const_value = msg2[0].real();
    for (int i = 0; i < static_cast<int>(msg1.size()); i++) {
      true_res.push_back(msg1[i] * const_value);
    }
    Ciphertext<word> ct1;
    Constant<word> const2;
    Ciphertext<word> ct_res;

    std::string name =
        "CtMultConst (w/o rescaling) at level" + std::to_string(level);
    auto prepare_cts = [&]() {
      EncodeAndEncrypt(ct1, msg1, level);
      EncodeConstant(const2, const_value, level);
    };

    __ProfileStart(name, warm_up, prepare_cts());
    context_->Mult(ct_res, ct1, const2);
    __ProfileEnd(name);

    std::vector<Complex> res;
    DecryptAndDecode(res, ct_res);
    CompareMessages(true_res, res, level == param_->max_level_);
  }
}

TEST_P(Testbed32, CtMultImaginaryUnit) {
  for (int level = 0; level <= param_->max_level_; level++) {
    std::vector<Complex> msg1;
    std::vector<Complex> true_res;
    GenerateRandomMessage(msg1);
    for (int i = 0; i < static_cast<int>(msg1.size()); i++) {
      true_res.push_back(Complex(-msg1[i].imag(), msg1[i].real()));
    }
    Ciphertext<word> ct1;
    Ciphertext<word> ct_res;

    std::string name = "CtMultImaginaryUnit at level" + std::to_string(level);
    auto prepare_cts = [&]() { EncodeAndEncrypt(ct1, msg1, level); };

    __ProfileStart(name, warm_up, prepare_cts());
    context_->MultImaginaryUnit(ct_res, ct1);
    __ProfileEnd(name);

    std::vector<Complex> res;
    DecryptAndDecode(res, ct_res);
    CompareMessages(true_res, res, level == param_->max_level_);
  }
}

TEST_P(Testbed32, HMult) {
  for (int level = 1; level <= param_->max_level_; level++) {
    std::vector<Complex> msg1, msg2;
    std::vector<Complex> true_res;
    GenerateRandomMessage(msg1);
    GenerateRandomMessage(msg2);
    for (int i = 0; i < static_cast<int>(msg1.size()); i++) {
      true_res.push_back(msg1[i] * msg2[i]);
    }
    Ciphertext<word> ct1, ct2;
    Ciphertext<word> ct_res, ct_tmp;

    // Merged case;
    std::string name =
        "HMult(tensor + merged relin-rescale) at level" + std::to_string(level);
    auto prepare_cts = [&]() {
      EncodeAndEncrypt(ct1, msg1, level);
      EncodeAndEncrypt(ct2, msg2, level);
    };
    __ProfileStart(name, warm_up, prepare_cts(););
    context_->HMult(ct_res, ct1, ct2, interface_->GetMultiplicationKey(), true);
    __ProfileEnd(name);

    std::vector<Complex> res;
    DecryptAndDecode(res, ct_res);
    CompareMessages(true_res, res, level == param_->max_level_);

    // Non-merged case;
    name = "HMult(tensor + relinearize) at level" + std::to_string(level);
    __ProfileStart(name, warm_up, prepare_cts(););
    context_->HMult(ct_tmp, ct1, ct2, interface_->GetMultiplicationKey(),
                    false);
    __ProfileEnd(name);

    DecryptAndDecode(res, ct_tmp);
    CompareMessages(true_res, res, level == param_->max_level_);

    name = "Rescale at level" + std::to_string(level);
    __ProfileStart(name, warm_up,
                   context_->HMult(ct_tmp, ct1, ct2,
                                   interface_->GetMultiplicationKey(), false););
    context_->Rescale(ct_res, ct_tmp);
    __ProfileEnd(name);

    DecryptAndDecode(res, ct_res);
    CompareMessages(true_res, res, level == param_->max_level_);
  }
}

TEST_P(Testbed32, HRot) {
  int num_slots = (1 << log_degree_) / 2;
  word test_rot_dist = 1234;
  interface_->PrepareRotationKey(test_rot_dist, param_->max_level_);

  for (int level = 0; level <= param_->max_level_; level++) {
    std::vector<Complex> msg1;
    std::vector<Complex> true_res;
    GenerateRandomMessage(msg1);
    for (int i = 0; i < static_cast<int>(msg1.size()); i++) {
      true_res.push_back(msg1[(i + test_rot_dist) % num_slots]);
    }
    Ciphertext<word> ct1, ct_res;
    std::string name = "HRot at level" + std::to_string(level);
    __ProfileStart(name, warm_up, EncodeAndEncrypt(ct1, msg1, level););
    context_->HRot(ct_res, ct1, interface_->GetRotationKey(test_rot_dist),
                   test_rot_dist);
    __ProfileEnd(name);

    std::vector<Complex> res;
    DecryptAndDecode(res, ct_res);
    CompareMessages(true_res, res, level == param_->max_level_);
  }
}

TEST_P(Testbed32, HConj) {
  for (int level = 0; level <= param_->max_level_; level++) {
    std::vector<Complex> msg1;
    std::vector<Complex> true_res;
    GenerateRandomMessage(msg1);
    for (int i = 0; i < static_cast<int>(msg1.size()); i++) {
      true_res.push_back(std::conj(msg1[i]));
    }
    Ciphertext<word> ct1, ct_res;
    std::string name = "HConj at level" + std::to_string(level);
    __ProfileStart(name, warm_up, EncodeAndEncrypt(ct1, msg1, level););
    context_->HConj(ct_res, ct1, interface_->GetConjugationKey());
    __ProfileEnd(name);

    std::vector<Complex> res;
    DecryptAndDecode(res, ct_res);
    CompareMessages(true_res, res, level == param_->max_level_);
  }
}

TEST_P(Testbed32, EvalPolyHighConstantBranch) {
  const int input_level = default_encryption_level_;
  const double input_scale = DetermineScale(input_level);
  std::vector<Complex> input;
  GenerateRandomMessage(input, 128, -0.8, 0.8, false);

  std::vector<Complex> expected(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    const double x = input[i].real();
    const double t4 = 8.0 * x * x * x * x - 8.0 * x * x + 1.0;
    expected[i] = 0.25 + 0.5 * t4;
  }

  // Degree four creates a tree whose high branch is a single constant.
  EvalPoly<word> polynomial({0.25, 0.0, 0.0, 0.0, 0.5}, input_level,
                            input_scale, input_scale, true);
  polynomial.Compile(context_);

  Ciphertext<word> encrypted;
  EncodeAndEncrypt(encrypted, input, input_level);
  Ciphertext<word> evaluated;
  polynomial.Evaluate(context_, evaluated, encrypted,
                      interface_->GetMultiplicationKey());

  std::vector<Complex> actual;
  DecryptAndDecode(actual, evaluated);
  CompareMessages(expected, actual, true);
}

INSTANTIATE_TEST_SUITE_P(
    Cheddar, Testbed32,
    testing::Values("bootparam_30.json", "bootparam_35.json",
                    "bootparam_40.json"),
    [](const testing::TestParamInfo<Testbed32::ParamType> &info) {
      std::string param_name = info.param;
      std::replace(param_name.begin(), param_name.end(), '.', '_');
      return param_name;
    });
