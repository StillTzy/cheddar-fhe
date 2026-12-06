#!/usr/bin/env python3
"""Verify the ideal FHE-MoE protocol with a CPU-only plaintext simulation."""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from fractions import Fraction

Vector = list[float]
Matrix = list[Vector]


def ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def next_power_of_two(value: int) -> int:
    return 1 << (value - 1).bit_length()


def block_edge(slots: int, batch: int, extent: int) -> int:
    limit = min(math.isqrt(slots // batch), extent)
    return 1 << (limit.bit_length() - 1)


@dataclass(frozen=True)
class Case:
    name: str
    tokens: int
    experts: int
    top_k: int
    alpha: Fraction
    features: int
    intermediate: int
    slots: int
    ties: bool = False

    @property
    def capacity(self) -> int:
        return math.floor(self.alpha * self.tokens * self.top_k / self.experts)

    @property
    def physical_experts(self) -> int:
        return next_power_of_two(self.experts)

    @property
    def expert_block(self) -> int:
        return block_edge(self.slots, self.tokens, self.physical_experts)

    @property
    def token_block(self) -> int:
        return block_edge(self.slots, self.physical_experts, self.tokens)

    @property
    def dims_per_token_ct(self) -> int:
        return self.slots // self.tokens


@dataclass(frozen=True)
class Expert:
    gate: Matrix
    up: Matrix
    down: Matrix


def zeros(rows: int, columns: int) -> Matrix:
    return [[0.0] * columns for _ in range(rows)]


def transpose(matrix: Matrix) -> Matrix:
    return [list(column) for column in zip(*matrix)]


def dot(left: Vector, right: Vector) -> float:
    return math.fsum(x * y for x, y in zip(left, right))


def matmul(left: Matrix, right: Matrix) -> Matrix:
    columns = transpose(right)
    return [[dot(row, column) for column in columns] for row in left]


def softmax(logits: Vector) -> Vector:
    maximum = max(logits)
    weights = [math.exp(logit - maximum) for logit in logits]
    total = math.fsum(weights)
    return [weight / total for weight in weights]


def upper_triangle_ranks(
    vectors: Matrix, edge: int, batch_on_columns: bool
) -> list[list[int]]:
    """Compare blocked cubes and recover lower-triangle ranks by complement."""
    extent = len(vectors[0])
    batch = len(vectors)
    ranks = [[1] * extent for _ in vectors]  # Self contributes one final rank.
    block_starts = range(0, extent, edge)

    def slot(left: int, right: int, instance: int) -> int:
        if batch_on_columns:
            # ET cube [local expert, competing expert, token].
            return (left * edge + right) * batch + instance
        # GT cube [expert, competing token, local token].
        return (instance * edge + right) * edge + left

    for left_start in block_starts:
        for right_start in range(left_start, extent, edge):
            cube = [0] * (edge * edge * batch)
            for i in range(edge):
                left = left_start + i
                for j in range(edge):
                    right = right_start + j
                    if left == right:
                        continue
                    for instance, values in enumerate(vectors):
                        # A smaller public index wins a tie in this exact simulation.
                        cube[slot(i, j, instance)] = int(
                            (values[left], -left) > (values[right], -right)
                        )
            for instance in range(batch):
                for i in range(edge):
                    left = left_start + i
                    ranks[instance][left] += sum(
                        cube[slot(i, j, instance)]
                        for j in range(edge)
                        if left != right_start + j
                    )
                if right_start != left_start:
                    for j in range(edge):
                        ranks[instance][right_start + j] += sum(
                            1 - cube[slot(i, j, instance)] for i in range(edge)
                        )
    return ranks


def repack_et_to_gt(case: Case, selected: Matrix) -> Matrix:
    """Move [expert block, token] first rows into [token block, expert] rows."""
    et = [
        transpose([row[start : start + case.expert_block] for row in selected])
        for start in range(0, case.physical_experts, case.expert_block)
    ]
    gt = [
        [
            et[expert // case.expert_block][expert % case.expert_block][
                start : start + case.token_block
            ]
            for expert in range(case.physical_experts)
        ]
        for start in range(0, case.tokens, case.token_block)
    ]
    return [
        [score for block in gt for score in block[expert]]
        for expert in range(case.physical_experts)
    ]


def route(
    case: Case, scores: Matrix
) -> tuple[list[list[bool]], list[list[int | None]], Matrix]:
    padded = [
        row + [0.0] * (case.physical_experts - case.experts) for row in scores
    ]
    ranks = upper_triangle_ranks(padded, case.expert_block, batch_on_columns=True)
    top_k = [
        [rank > case.physical_experts - case.top_k for rank in row[: case.experts]]
        for row in ranks
    ]
    selected = zeros(case.tokens, case.physical_experts)
    for token, choices in enumerate(top_k):
        for expert, chosen in enumerate(choices):
            if chosen:
                selected[token][expert] = scores[token][expert]

    gt = repack_et_to_gt(case, selected)
    ranks = upper_triangle_ranks(gt, case.token_block, batch_on_columns=False)
    positions: list[list[int | None]] = [
        [None] * case.capacity for _ in range(case.experts)
    ]
    for expert in range(case.experts):
        for token, rank in enumerate(ranks[expert]):
            position = case.tokens - rank
            if top_k[token][expert] and position < case.capacity:
                if positions[expert][position] is not None:
                    raise AssertionError("two tokens occupy one expert-local position")
                positions[expert][position] = token
    return top_k, positions, gt


def pack_tokens(case: Case, tokens: Matrix) -> Matrix:
    packed = zeros(ceil_div(case.features, case.dims_per_token_ct), case.slots)
    for token, row in enumerate(tokens):
        for feature, value in enumerate(row):
            index, local = divmod(feature, case.dims_per_token_ct)
            packed[index][local * case.tokens + token] = value
    return packed


def token_tile(
    case: Case, packed: Matrix, token_start: int, feature_start: int
) -> Matrix:
    edge = case.token_block
    tile = zeros(edge, edge)
    index, local = divmod(feature_start, case.dims_per_token_ct)
    for j in range(min(edge, case.features - feature_start)):
        offset = (local + j) * case.tokens + token_start
        tile[j] = packed[index][offset : offset + edge]
    # Rows are features, columns are tokens for the transposed Dispatch product.
    return tile


@dataclass(frozen=True)
class PackedMasks:
    case: Case
    mask: Matrix
    weighted: Matrix

    @property
    def tokens_per_ct(self) -> int:
        return self.case.slots // (self.case.physical_experts * self.case.token_block**2)

    @property
    def rank_blocks(self) -> int:
        return ceil_div(self.case.capacity, self.case.token_block)

    def address(self, expert: int, token_block: int, rank_block: int) -> tuple[int, int]:
        edge = self.case.token_block
        index, local_token_block = divmod(token_block, self.tokens_per_ct)
        return (
            index * self.rank_blocks + rank_block,
            (local_token_block * self.case.physical_experts + expert) * edge**2,
        )

    def tile(self, expert: int, token_start: int, rank_start: int, weighted: bool) -> Matrix:
        edge = self.case.token_block
        index, offset = self.address(expert, token_start // edge, rank_start // edge)
        data = self.weighted if weighted else self.mask
        return [
            data[index][offset + row * edge : offset + (row + 1) * edge]
            for row in range(edge)
        ]


def pack_masks(
    case: Case, positions: list[list[int | None]], scores: Matrix
) -> PackedMasks:
    edge = case.token_block
    per_ct = case.slots // (case.physical_experts * edge**2)
    count = ceil_div(case.tokens // edge, per_ct) * ceil_div(case.capacity, edge)
    packed = PackedMasks(case, zeros(count, case.slots), zeros(count, case.slots))
    for expert, assignments in enumerate(positions):
        for rank, token in enumerate(assignments):
            if token is not None:
                index, offset = packed.address(expert, token // edge, rank // edge)
                slot = offset + (rank % edge) * edge + token % edge
                packed.mask[index][slot] = 1.0
                packed.weighted[index][slot] = scores[expert][token]
    return packed


def prepare_left(matrix: Matrix) -> list[Matrix]:
    size = len(matrix)
    aligned = [
        [matrix[i][(i + j) % size] for j in range(size)] for i in range(size)
    ]
    return [
        [[row[(j + k) % size] for j in range(size)] for row in aligned]
        for k in range(size)
    ]


def prepare_right(matrix: Matrix) -> list[Matrix]:
    size = len(matrix)
    aligned = [
        [matrix[(i + j) % size][j] for j in range(size)] for i in range(size)
    ]
    return [[aligned[(i + k) % size] for i in range(size)] for k in range(size)]


def multiply_accumulate(left: list[Matrix], right: list[Matrix]) -> Matrix:
    size = len(left)
    return [
        [math.fsum(a[i][j] * b[i][j] for a, b in zip(left, right)) for j in range(size)]
        for i in range(size)
    ]


def dispatch(case: Case, packed: PackedMasks, tokens: Matrix) -> list[Matrix]:
    edge = case.token_block
    token_starts = range(0, case.tokens, edge)
    feature_starts = range(0, case.features, edge)
    rank_starts = range(0, case.capacity, edge)
    interleaved = pack_tokens(case, tokens)
    prepared_tokens = {
        (t, f): prepare_left(token_tile(case, interleaved, t, f))
        for t in token_starts
        for f in feature_starts
    }
    output = [zeros(case.capacity, case.features) for _ in range(case.experts)]
    for expert in range(case.experts):
        for r in rank_starts:
            for t in token_starts:
                mask = prepare_right(transpose(packed.tile(expert, t, r, weighted=False)))
                for f in feature_starts:
                    block = multiply_accumulate(prepared_tokens[t, f], mask)
                    for i in range(min(edge, case.capacity - r)):
                        for j in range(min(edge, case.features - f)):
                            output[expert][r + i][f + j] += block[j][i]
    return output


def expert_tile(case: Case, output: Matrix, rank: int, feature: int) -> Matrix:
    edge = case.token_block
    return [
        [
            output[rank + i][feature + j]
            if rank + i < case.capacity and feature + j < case.features
            else 0.0
            for j in range(edge)
        ]
        for i in range(edge)
    ]


def combine(case: Case, packed: PackedMasks, expert_outputs: list[Matrix]) -> Matrix:
    edge = case.token_block
    feature_starts = range(0, case.features, edge)
    output = zeros(ceil_div(case.features, case.dims_per_token_ct), case.slots)
    for expert, values in enumerate(expert_outputs):
        for r in range(0, case.capacity, edge):
            prepared_expert = {
                f: prepare_right(expert_tile(case, values, r, f)) for f in feature_starts
            }
            for t in range(0, case.tokens, edge):
                scores = prepare_left(transpose(packed.tile(expert, t, r, weighted=True)))
                for f in feature_starts:
                    block = multiply_accumulate(scores, prepared_expert[f])
                    index, local = divmod(f, case.dims_per_token_ct)
                    for i in range(edge):
                        for j in range(min(edge, case.features - f)):
                            slot = (local + j) * case.tokens + t + i
                            output[index][slot] += block[i][j]
    return output


def swiglu(tokens: Matrix, weights: Expert) -> Matrix:
    gate = matmul(tokens, weights.gate)
    up = matmul(tokens, weights.up)
    activation = [
        [x * y / (1.0 + math.exp(-x)) for x, y in zip(g, u)]
        for g, u in zip(gate, up)
    ]
    return matmul(activation, weights.down)


def reference(
    case: Case, scores: Matrix, tokens: Matrix, weights: list[Expert]
) -> tuple[list[list[bool]], list[list[int | None]], list[Matrix], Matrix]:
    """Direct stable sorting, gather and scatter without layouts or JKLS."""
    top_k = [
        sorted(range(case.experts), key=row.__getitem__, reverse=True)[: case.top_k]
        for row in scores
    ]
    selected = [
        [expert in choices for expert in range(case.experts)] for choices in top_k
    ]
    positions = []
    dispatched = []
    output = zeros(case.tokens, case.features)
    for expert in range(case.experts):
        candidates = [token for token, row in enumerate(selected) if row[expert]]
        tokens_by_rank = sorted(
            candidates, key=lambda token: scores[token][expert], reverse=True
        )[: case.capacity]
        unused = case.capacity - len(tokens_by_rank)
        positions.append(tokens_by_rank + [None] * unused)
        dispatched.append([tokens[t] for t in tokens_by_rank] + zeros(unused, case.features))
        for t in tokens_by_rank:
            activated = []
            for gate, up in zip(transpose(weights[expert].gate), transpose(weights[expert].up)):
                g = dot(tokens[t], gate)
                activated.append((g / (1.0 + math.exp(-g))) * dot(tokens[t], up))
            for feature, channel in enumerate(transpose(weights[expert].down)):
                output[t][feature] += scores[t][expert] * dot(activated, channel)
    return selected, positions, dispatched, output


def compare_matrix(label: str, actual: Matrix, expected: Matrix) -> float:
    if len(actual) != len(expected):
        raise AssertionError(f"{label}: different row counts")
    maximum = 0.0
    for row, (observed, target) in enumerate(zip(actual, expected)):
        if len(observed) != len(target):
            raise AssertionError(f"{label}: different widths at row {row}")
        for column, (a, b) in enumerate(zip(observed, target)):
            if not math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12):
                raise AssertionError(f"{label}[{row},{column}]: {a} != {b}")
            maximum = max(maximum, abs(a - b))
    return maximum


def verify(case: Case, rng: random.Random) -> float:
    def weights(rows: int, cols: int) -> Matrix:
        return [[rng.uniform(-0.75, 0.75) for _ in range(cols)] for _ in range(rows)]

    tokens = weights(case.tokens, case.features)
    gate = weights(case.features, case.experts)
    if case.ties:
        tokens = [[1.0] + [0.0] * (case.features - 1) for _ in tokens]
        gate[0] = [3.0, 2.0, 2.0, -1.0, -2.0]

    scores = [softmax(row) for row in matmul(tokens, gate)]
    expert_weights = [
        Expert(
            weights(case.features, case.intermediate),
            weights(case.features, case.intermediate),
            weights(case.intermediate, case.features),
        )
        for _ in range(case.experts)
    ]
    expected_top_k, expected_positions, expected_inputs, expected_output = reference(
        case, scores, tokens, expert_weights
    )

    top_k, positions, gt = route(case, scores)
    if top_k != expected_top_k or positions != expected_positions:
        raise AssertionError(f"{case.name}: Top-K or exact Top-U positions differ")
    packed = pack_masks(case, positions, gt)
    expected_weights = [
        [
            scores[t][e] if expected_top_k[t][e] else 0.0
            for t in range(case.tokens)
        ]
        for e in range(case.experts)
    ] + zeros(case.physical_experts - case.experts, case.tokens)
    compare_matrix(f"{case.name}/ET-to-GT", gt, expected_weights)
    edge = case.token_block
    rank_blocks = range(0, packed.rank_blocks * edge, edge)
    tokens_per_ct = packed.tokens_per_ct * edge
    padded_tokens = ceil_div(case.tokens, tokens_per_ct) * tokens_per_ct
    ct_slots_checked = 0
    for e in range(case.physical_experts):
        for r in rank_blocks:
            for t in range(0, padded_tokens, edge):
                masks = packed.tile(e, t, r, weighted=False)
                values = packed.tile(e, t, r, weighted=True)
                for i in range(edge):
                    token = (
                        expected_positions[e][r + i]
                        if e < case.experts and r + i < case.capacity
                        else None
                    )
                    for j in range(edge):
                        kept = token == t + j
                        weight = expected_weights[e][t + j] if kept else 0.0
                        if masks[i][j] != float(kept) or values[i][j] != weight:
                            raise AssertionError(f"{case.name}: mask or score layout mismatch")
                        ct_slots_checked += 1
    if ct_slots_checked != len(packed.mask) * case.slots:
        raise AssertionError(f"{case.name}: mask validation omitted physical slots")

    dispatched = dispatch(case, packed, tokens)
    for e, (actual, expected) in enumerate(zip(dispatched, expected_inputs)):
        compare_matrix(f"{case.name}/Dispatch expert {e}", actual, expected)
    outputs = [swiglu(rows, w) for rows, w in zip(dispatched, expert_weights)]
    return compare_matrix(
        f"{case.name}/Combine",
        combine(case, packed, outputs),
        pack_tokens(case, expected_output),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--random-cases", type=int, default=12)
    args = parser.parse_args()
    if not 0 <= args.random_cases <= 1000:
        parser.error("--random-cases must be between 0 and 1000")
    rng = random.Random(args.seed)
    cases = [
        Case("single-block", 4, 4, 2, Fraction(1), 3, 5, 64),
        Case("multi-ciphertext", 8, 5, 2, Fraction(3, 2), 13, 7, 64),
        Case("partial-rank-tile", 16, 7, 2, Fraction(2), 13, 3, 128),
        Case("ties-overflow-empty-experts", 8, 5, 2, Fraction(1), 11, 5, 64, True),
    ]
    for index in range(args.random_cases):
        tokens = rng.choice((4, 8, 16))
        experts = rng.choice((3, 4, 5, 7, 8))
        alpha = rng.choice((Fraction(1), Fraction(3, 2), Fraction(2)))
        minimum_k = ceil_div(experts * alpha.denominator, tokens * alpha.numerator)
        maximum_k = min(experts, experts // alpha)
        cases.append(Case(
            f"random-{index + 1}", tokens, experts,
            rng.randint(minimum_k, maximum_k), alpha,
            rng.randint(3, 15), rng.randint(2, 7), 64,
        ))
    for case in cases:
        maximum = verify(case, rng)
        print(
            f"PASS {case.name} E={case.experts} G={case.tokens} K={case.top_k} "
            f"U={case.capacity} ET_block={case.expert_block} "
            f"GT_block={case.token_block} max_output_error={maximum:.3g}"
        )
    print(f"PASS {len(cases)} plaintext FHE-MoE protocol cases (seed={args.seed})")


if __name__ == "__main__":
    main()
