from __future__ import annotations

import unittest

import torch

from evaluate_qwen_balanced_accuracy import BalancedRoutingProtocol


class _ScaleExpert(torch.nn.Module):
    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = scale

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values * self.scale


class _ZeroExpert(torch.nn.Module):
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(values)


class _ZeroGate(torch.nn.Module):
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.zeros((values.shape[0], 1), dtype=values.dtype)


class _Block:
    def __init__(self) -> None:
        self.gate = torch.nn.Identity()
        self.experts = torch.nn.ModuleList(
            [_ScaleExpert(float(index + 1)) for index in range(4)]
        )
        self.shared_expert = _ZeroExpert()
        self.shared_expert_gate = _ZeroGate()


class _DeepSeekGate(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.eye(4))


class _DeepSeekBlock:
    def __init__(self) -> None:
        self.gate = _DeepSeekGate()
        self.experts = torch.nn.ModuleList(
            [_ScaleExpert(float(index + 1)) for index in range(4)]
        )
        self.shared_experts = _ScaleExpert(0.5)


class _HardComparison:
    def compare(
        self, values: torch.Tensor, _diagnostics: dict[str, float]
    ) -> torch.Tensor:
        return torch.where(
            values > 0,
            torch.ones_like(values),
            torch.where(
                values < 0, torch.zeros_like(values), torch.full_like(values, 0.5)
            ),
        )


def _protocol(mode: str, candidates: dict[str, _HardComparison] | None = None):
    protocol = BalancedRoutingProtocol(
        group_size=2,
        capacity=1,
        expert_count=4,
        padded_expert_count=4,
        top_k=1,
        candidates=candidates or {},
    )
    protocol.mode = mode
    return protocol


class PerSampleGroupingTest(unittest.TestCase):
    def test_batch_matches_independent_question_routing(self) -> None:
        block = _Block()
        hidden = torch.tensor([[[10.0, 0.0, 0.0, 0.0]], [[9.0, 0.0, 0.0, 0.0]]])

        batched = _protocol("exact")
        batched.set_active_token_mask(torch.ones((2, 1), dtype=torch.bool))
        with torch.inference_mode():
            batch_output, _ = batched.forward_block(block, hidden)

        independent_outputs = []
        for sample in hidden:
            independent = _protocol("exact")
            independent.set_active_token_mask(torch.ones((1, 1), dtype=torch.bool))
            with torch.inference_mode():
                output, _ = independent.forward_block(block, sample[None, ...])
            independent_outputs.append(output[0])

        self.assertTrue(torch.allclose(batch_output, torch.stack(independent_outputs)))
        self.assertTrue(torch.all(batch_output[:, 0, 0] > 0))
        self.assertEqual(batched.diagnostics["tail_group_execution_count"], 2)

    def test_polynomial_tail_padding_cannot_reach_output(self) -> None:
        comparison = _HardComparison()
        candidates = {
            "et_pair": comparison,
            "et_topk": comparison,
            "gt_pair": comparison,
            "gt_indicator": comparison,
        }
        protocol = _protocol("polynomial", candidates)
        scores = torch.zeros((1, 2, 4), dtype=torch.float32)
        scores[0, 0] = torch.tensor([0.7, 0.2, 0.08, 0.02])
        valid = torch.tensor([[True, False]])

        masks = protocol.masks(scores, valid)

        self.assertEqual(tuple(masks.shape), (1, 4, 1, 2))
        self.assertEqual(torch.count_nonzero(masks[..., 1]).item(), 0)

    def test_deepseek_adapter_uses_linear_gate_and_shared_experts(self) -> None:
        block = _DeepSeekBlock()
        hidden = torch.tensor([[[10.0, 0.0, 0.0, 0.0], [0.0, 10.0, 0.0, 0.0]]])
        protocol = BalancedRoutingProtocol(
            group_size=2,
            capacity=2,
            expert_count=4,
            padded_expert_count=4,
            top_k=1,
            candidates={},
            model_family="deepseek",
        )
        protocol.mode = "exact"
        protocol.set_active_token_mask(torch.ones((1, 2), dtype=torch.bool))

        with torch.inference_mode():
            output, logits = protocol.forward_block(block, hidden)

        scores = torch.softmax(logits, dim=1, dtype=torch.float32)
        routed_scales = torch.stack(
            (scores[0, 0] + 0.5, 2.0 * scores[1, 1] + 0.5)
        ).reshape(1, 2, 1)
        expected = hidden * routed_scales
        self.assertTrue(torch.allclose(output, expected))


if __name__ == "__main__":
    unittest.main()
