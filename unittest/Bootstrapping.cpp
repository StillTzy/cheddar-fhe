#include "Testbed.h"
#include "extension/LinearTransform.h"
#include "extension/StripedMatrix.h"

static constexpr int num_slots = 1 << 15;

static constexpr int warm_up = 5;

TEST_P(Testbed64, LinearTransformSingleBeta) {
  using word = uint64_t;
  constexpr int input_level = 5;
  const int num_q = param_->LevelToNP(input_level).GetNumQ();
  ASSERT_EQ((num_q + GetAlpha() - 1) / GetAlpha(), 1);

  StripedMatrix matrix(num_slots, num_slots);
  for (int diagonal = 0; diagonal < 4; ++diagonal) {
    matrix.try_emplace(diagonal, num_slots, Complex{0.25, 0.0});
  }
  LinearTransform<word> transform(
      context_, matrix, input_level,
      param_->GetRescalePrimeProd(input_level), 2, 2);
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
    transform.Evaluate(context_, evaluated, encrypted,
                       interface_->GetEvkMap());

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
  LinearTransform<word> transform(
      context_, matrix, input_level,
      param_->GetRescalePrimeProd(input_level), 2, 4);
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
    transform.Evaluate(context_, evaluated, encrypted,
                       interface_->GetEvkMap());

    std::vector<Complex> actual;
    DecryptAndDecode(actual, evaluated);
    CompareMessages(expected, actual, true);
  }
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
    [](const testing::TestParamInfo<Testbed32::ParamType> &info) {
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
    [](const testing::TestParamInfo<Testbed64::ParamType> &info) {
      std::string param_name = info.param;
      std::replace(param_name.begin(), param_name.end(), '.', '_');
      return param_name;
    });
