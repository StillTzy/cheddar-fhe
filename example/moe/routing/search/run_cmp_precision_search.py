#!/usr/bin/env python3

"""Reproduce and search Lee-style composite sign polynomials for MoE routing.

The coefficient generator solves the odd minimax problem on two symmetric
intervals.  It uses a deterministic discretized LP as the initial exchange
set, then enforces equioscillation at analytic extrema with Remez exchanges.
This is also an independent basis-level check of the coefficients currently
embedded in Cheddar; it does not modify either FHE implementation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy.optimize import linprog


BASELINE_EPSILON = 2.0**-9
BASELINE_ETA = 2.0**-15
BASELINE_DEGREES = (15, 15, 27)

# Standard Chebyshev coefficients used by Cheddar.  The last stage already
# includes the 0.5 sign-to-comparison output scale.
BASELINE_CHEDDAR_STAGES = (
    (
        0.0,
        0.63712222072011104,
        0.0,
        -0.21373050770622343,
        0.0,
        0.12992088044100075,
        0.0,
        -0.094708016108314697,
        0.0,
        0.075807895252696822,
        0.0,
        -0.064473590449679402,
        0.0,
        0.057419479623709704,
        0.0,
        -0.50337751500795336,
    ),
    (
        0.0,
        -0.017964682097208473,
        0.0,
        -0.99114325660534297,
        0.0,
        -0.53924265231637813,
        0.0,
        -0.72798241107724904,
        0.0,
        -0.44773975498456997,
        0.0,
        -0.51004155553611397,
        0.0,
        -0.28010118222491914,
        0.0,
        -0.51430314517548836,
    ),
    tuple(
        coefficient * 0.5
        for coefficient in (
            0.0,
            -0.27173330539907926,
            0.0,
            -1.8751305112335988,
            0.0,
            -1.0945169081104222,
            0.0,
            -1.2889262704459239,
            0.0,
            -0.82430232030671269,
            0.0,
            -0.78462915762178631,
            0.0,
            -0.46666191097869014,
            0.0,
            -0.38334335943014741,
            0.0,
            -0.19732584204806569,
            0.0,
            -0.14111661955834576,
            0.0,
            -0.057217784083670286,
            0.0,
            -0.035179355271244988,
            0.0,
            -0.008866367140959468,
            0.0,
            -0.0045420471720562472,
        )
    ),
)

# Lee et al., Table 1.  Costs are for odd BSGS with optimal level use.
DEGREE_COST = {
    3: (2, 2),
    5: (3, 3),
    7: (3, 5),
    9: (4, 5),
    11: (4, 6),
    13: (4, 7),
    15: (4, 8),
    17: (5, 8),
    19: (5, 8),
    21: (5, 9),
    23: (5, 9),
    25: (5, 10),
    27: (5, 10),
    29: (5, 11),
    31: (5, 12),
}


@dataclass(frozen=True)
class Stage:
    degree: int
    domain_min: float
    domain_max: float
    cheb_scale: float
    coefficients: tuple[float, ...]
    minimax_error: float
    alternation_spread: float

    def evaluate(self, values: np.ndarray | float) -> np.ndarray:
        return cheb.chebval(np.asarray(values) / self.cheb_scale, self.coefficients)


@dataclass
class EvaluationDiagnostics:
    stage_range_escape_count: int = 0
    nonfinite_count: int = 0
    maximum_amplitude: float = 0.0

    def observe(
        self, values: np.ndarray | float, stage_domain_max: float | None = None
    ) -> None:
        array = np.asarray(values, dtype=np.float64)
        finite = np.isfinite(array)
        self.nonfinite_count += int(array.size - np.count_nonzero(finite))
        if not np.any(finite):
            return
        finite_absolute = np.abs(array[finite])
        self.maximum_amplitude = max(
            self.maximum_amplitude, float(np.max(finite_absolute))
        )
        if stage_domain_max is not None:
            tolerance = max(1e-10, stage_domain_max * 1e-9)
            self.stage_range_escape_count += int(
                np.count_nonzero(finite_absolute > stage_domain_max + tolerance)
            )

    def merge(self, other: EvaluationDiagnostics) -> None:
        self.stage_range_escape_count += other.stage_range_escape_count
        self.nonfinite_count += other.nonfinite_count
        self.maximum_amplitude = max(
            self.maximum_amplitude, other.maximum_amplitude
        )


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    degrees: tuple[int, ...]
    stages: tuple[Stage, ...]
    epsilon: float
    eta: float
    source: str = "generated"

    @property
    def depth(self) -> int:
        return sum(DEGREE_COST[degree][0] for degree in self.degrees)

    @property
    def multiplications(self) -> int:
        return sum(DEGREE_COST[degree][1] for degree in self.degrees)

    @property
    def bootstrap_after_stages(self) -> tuple[int, ...]:
        """Greedily partition whole polynomial stages into 8-level segments."""
        placements: list[int] = []
        segment_depth = 0
        for index, degree in enumerate(self.degrees):
            stage_depth = DEGREE_COST[degree][0]
            if stage_depth > 8:
                raise ValueError(f"degree {degree} does not fit a fresh segment")
            if segment_depth and segment_depth + stage_depth > 8:
                placements.append(index - 1)
                segment_depth = 0
            segment_depth += stage_depth
        return tuple(placements)

    @property
    def bootstrap_proxy(self) -> int:
        return len(self.bootstrap_after_stages)

    @property
    def sign_error(self) -> float:
        return self.stages[-1].minimax_error

    @property
    def robust_sign_error(self) -> float:
        return self.sign_error + self.eta

    @property
    def comparison_alpha(self) -> float:
        return -math.log2(self.sign_error / 2.0)

    def sign(
        self,
        values: np.ndarray | float,
        diagnostics: EvaluationDiagnostics | None = None,
    ) -> np.ndarray:
        output = np.asarray(values, dtype=np.float64)
        for index, stage in enumerate(self.stages):
            if diagnostics is not None:
                # The first-stage guard admits the declared CKKS robustness
                # margin.  Later stage domains already include eta when they
                # are constructed by generate_candidate().
                stage_domain_max = stage.domain_max + (self.eta if index == 0 else 0.0)
                diagnostics.observe(output, stage_domain_max)
            with np.errstate(over="ignore", invalid="ignore"):
                output = stage.evaluate(output)
        if diagnostics is not None:
            diagnostics.observe(output)
        return output

    def compare(
        self,
        values: np.ndarray | float,
        diagnostics: EvaluationDiagnostics | None = None,
    ) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore"):
            output = 0.5 * (self.sign(values, diagnostics) + 1.0)
        if diagnostics is not None:
            diagnostics.observe(output)
        return output


@dataclass(frozen=True)
class RoutingCase:
    name: str
    experts: int
    top_k: int
    capacity: int
    scores: np.ndarray
    trace_path: Path
    trace_kind: str = "synthetic_mt19937_42"
    model: str = "unavailable"
    layer: str = "unavailable"
    split: str = "unavailable"

    @property
    def padded_experts(self) -> int:
        return ((self.experts + 15) // 16) * 16

    @property
    def group_size(self) -> int:
        return self.scores.shape[1]


_STAGE_CACHE: dict[tuple[int, float, float, int], Stage] = {}


def _solve_minimax_lp(points: np.ndarray, degree: int, scale: float) -> np.ndarray:
    odd_degrees = np.arange(1, degree + 1, 2)
    basis = cheb.chebvander(points / scale, degree)[:, odd_degrees]
    count = len(points)
    upper = np.vstack(
        (
            np.column_stack((basis, -np.ones(count))),
            np.column_stack((-basis, -np.ones(count))),
        )
    )
    bounds = np.concatenate((np.ones(count), -np.ones(count)))
    objective = np.zeros(len(odd_degrees) + 1)
    objective[-1] = 1.0
    result = linprog(
        objective,
        A_ub=upper,
        b_ub=bounds,
        bounds=[(None, None)] * len(odd_degrees) + [(0.0, None)],
        method="highs",
        options={"dual_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9},
    )
    if not result.success:
        raise RuntimeError(f"minimax LP failed: {result.message}")
    coefficients = np.zeros(degree + 1)
    coefficients[odd_degrees] = result.x[:-1]
    return coefficients


def _error_extrema(
    coefficients: np.ndarray, domain_min: float, domain_max: float, scale: float
) -> tuple[np.ndarray, np.ndarray]:
    derivative = cheb.chebder(coefficients)
    roots = cheb.chebroots(derivative)
    real_roots = roots[np.abs(roots.imag) < 1e-7].real * scale
    interior = real_roots[(real_roots > domain_min) & (real_roots < domain_max)]
    points = np.unique(np.concatenate(([domain_min, domain_max], interior)))
    errors = cheb.chebval(points / scale, coefficients) - 1.0
    return points, errors


def _alternating_exchange_points(
    points: np.ndarray, errors: np.ndarray, required: int
) -> tuple[np.ndarray, np.ndarray] | None:
    selected: list[int] = []
    for index, error in enumerate(errors):
        sign = math.copysign(1.0, float(error))
        if not selected:
            selected.append(index)
            continue
        previous_sign = math.copysign(1.0, float(errors[selected[-1]]))
        if sign != previous_sign:
            selected.append(index)
        elif abs(error) > abs(errors[selected[-1]]):
            selected[-1] = index
    if len(selected) < required:
        return None
    if len(selected) > required:
        windows = [selected[index : index + required] for index in range(len(selected) - required + 1)]
        selected = max(windows, key=lambda window: min(abs(errors[index]) for index in window))
    indices = np.asarray(selected, dtype=np.int64)
    return points[indices], errors[indices]


def _remez_exchange(
    coefficients: np.ndarray,
    domain_min: float,
    domain_max: float,
    scale: float,
) -> np.ndarray:
    degree = len(coefficients) - 1
    odd_degrees = np.arange(1, degree + 1, 2)
    required = len(odd_degrees) + 1
    for _ in range(12):
        points, errors = _error_extrema(coefficients, domain_min, domain_max, scale)
        exchange = _alternating_exchange_points(points, errors, required)
        if exchange is None:
            break
        selected_points, selected_errors = exchange
        signs = np.sign(selected_errors)
        basis = cheb.chebvander(selected_points / scale, degree)[:, odd_degrees]
        system = np.column_stack((basis, -signs))
        try:
            solution = np.linalg.solve(system, np.ones(required))
        except np.linalg.LinAlgError:
            break
        updated = np.zeros_like(coefficients)
        updated[odd_degrees] = solution[:-1]
        if np.max(np.abs(updated - coefficients)) <= 2e-13:
            coefficients = updated
            break
        coefficients = updated
    return coefficients


def minimax_odd_sign(
    domain_min: float, domain_max: float, degree: int, grid_size: int
) -> Stage:
    key = (degree, round(domain_min, 14), round(domain_max, 14), grid_size)
    if key in _STAGE_CACHE:
        return _STAGE_CACHE[key]
    if not (0.0 < domain_min < domain_max):
        raise ValueError(f"invalid positive minimax interval [{domain_min}, {domain_max}]")
    if degree not in DEGREE_COST:
        raise ValueError(f"unsupported odd degree {degree}")

    scale = domain_max
    angle = np.linspace(0.0, math.pi, grid_size)
    clustered = 0.5 * (domain_min + domain_max) + 0.5 * (
        domain_max - domain_min
    ) * np.cos(angle)
    points = np.unique(
        np.concatenate((np.linspace(domain_min, domain_max, grid_size), clustered))
    )

    coefficients = _solve_minimax_lp(points, degree, scale)
    coefficients = _remez_exchange(
        coefficients, domain_min, domain_max, scale
    )
    _, errors = _error_extrema(coefficients, domain_min, domain_max, scale)
    absolute = np.sort(np.abs(errors))
    alternation_count = (degree + 1) // 2 + 1
    top = absolute[-min(alternation_count, len(absolute)) :]
    spread = float(np.max(top) - np.min(top)) if len(top) else math.inf
    stage = Stage(
        degree=degree,
        domain_min=domain_min,
        domain_max=domain_max,
        cheb_scale=scale,
        coefficients=tuple(float(value) for value in coefficients),
        minimax_error=float(np.max(np.abs(errors))),
        alternation_spread=spread,
    )
    _STAGE_CACHE[key] = stage
    return stage


def generate_candidate(
    degrees: Sequence[int],
    epsilon: float = BASELINE_EPSILON,
    eta: float = BASELINE_ETA,
    grid_size: int = 4096,
    candidate_id: str | None = None,
    source: str = "generated",
) -> Candidate:
    stages: list[Stage] = []
    domain_min, domain_max = epsilon, 1.0
    for index, degree in enumerate(degrees):
        stage = minimax_odd_sign(domain_min, domain_max, degree, grid_size)
        stages.append(stage)
        if index + 1 < len(degrees):
            robust_error = stage.minimax_error + eta
            if robust_error >= 1.0:
                raise RuntimeError(
                    f"stage {index} cannot contract with eta={eta}: {robust_error}"
                )
            domain_min, domain_max = 1.0 - robust_error, 1.0 + robust_error
    identifier = candidate_id or "lee_e9_" + "x".join(str(value) for value in degrees)
    return Candidate(
        candidate_id=identifier,
        degrees=tuple(degrees),
        stages=tuple(stages),
        epsilon=epsilon,
        eta=eta,
        source=source,
    )


def discover_dp_candidates(
    grid_size: int,
    epsilon: float = BASELINE_EPSILON,
    eta: float = BASELINE_ETA,
    max_depth: int = 13,
    max_multiplications: int = 26,
    max_stages: int = 6,
) -> list[Candidate]:
    """Forward form of Lee's (depth, multiplication, error) dynamic program."""
    continuation: list[Candidate] = []
    discovered: dict[tuple[int, int], Candidate] = {}
    dp_degrees = (3, 5, 7, 9, 11, 13, 15, 19, 23, 27, 29, 31)

    for stage_count in range(1, max_stages + 1):
        expanded: list[Candidate] = []
        prefixes: Iterable[Candidate | None] = continuation if continuation else (None,)
        for prefix in prefixes:
            for degree in dp_degrees:
                depth, multiplications = DEGREE_COST[degree]
                total_depth = depth + (prefix.depth if prefix else 0)
                total_multiplications = multiplications + (
                    prefix.multiplications if prefix else 0
                )
                if total_depth > max_depth or total_multiplications > max_multiplications:
                    continue
                degrees = (prefix.degrees if prefix else ()) + (degree,)
                try:
                    candidate = generate_candidate(
                        degrees, epsilon=epsilon, eta=eta, grid_size=grid_size
                    )
                except RuntimeError:
                    continue
                expanded.append(candidate)
                cost = (candidate.depth, candidate.multiplications)
                incumbent = discovered.get(cost)
                if incumbent is None or candidate.robust_sign_error < incumbent.robust_sign_error:
                    discovered[cost] = candidate

        grouped: dict[tuple[int, int], Candidate] = {}
        for candidate in expanded:
            cost = (candidate.depth, candidate.multiplications)
            incumbent = grouped.get(cost)
            if incumbent is None or candidate.robust_sign_error < incumbent.robust_sign_error:
                grouped[cost] = candidate
        candidates = list(grouped.values())
        continuation = [
            candidate
            for candidate in candidates
            if not any(
                other is not candidate
                and other.depth <= candidate.depth
                and other.multiplications <= candidate.multiplications
                and other.robust_sign_error <= candidate.robust_sign_error
                and (
                    other.depth < candidate.depth
                    or other.multiplications < candidate.multiplications
                    or other.robust_sign_error < candidate.robust_sign_error
                )
                for other in candidates
            )
        ]
        if not continuation:
            break

    front = []
    for candidate in discovered.values():
        if any(
            other is not candidate
            and other.depth <= candidate.depth
            and other.multiplications <= candidate.multiplications
            and other.robust_sign_error <= candidate.robust_sign_error
            and (
                other.depth < candidate.depth
                or other.multiplications < candidate.multiplications
                or other.robust_sign_error < candidate.robust_sign_error
            )
            for other in discovered.values()
        ):
            continue
        front.append(candidate)
    return sorted(front, key=lambda item: (item.depth, item.multiplications, item.sign_error))


def baseline_comparison(values: np.ndarray | float) -> np.ndarray:
    output = np.asarray(values, dtype=np.float64)
    for coefficients in BASELINE_CHEDDAR_STAGES:
        output = cheb.chebval(output, coefficients)
    return output + 0.5


def _scaled_cheb_to_standard(
    coefficients: Sequence[float], input_divisor: float, output_scale: float
) -> np.ndarray:
    power = cheb.cheb2poly(coefficients)
    power /= np.power(input_divisor, np.arange(len(power)))
    return cheb.poly2cheb(power * output_scale)


def baseline_reproduction(candidate: Candidate) -> dict[str, float | list[float]]:
    stage0, stage1, stage2 = candidate.stages
    converted = (
        _scaled_cheb_to_standard(stage0.coefficients, stage0.cheb_scale, 0.5),
        _scaled_cheb_to_standard(
            stage1.coefficients, stage1.cheb_scale / 2.0, 1.0 / 1.7
        ),
        _scaled_cheb_to_standard(
            stage2.coefficients, stage2.cheb_scale / 1.7, 0.5
        ),
    )
    deltas = [
        float(np.max(np.abs(actual - np.asarray(expected))))
        for actual, expected in zip(converted, BASELINE_CHEDDAR_STAGES)
    ]
    return {"coefficient_max_abs_deltas": deltas}


def load_case(
    name: str, experts: int, top_k: int, capacity: int, path: Path
) -> RoutingCase:
    scores = np.zeros((experts, 128), dtype=np.float64)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            scores[int(row["expert"]), int(row["token"])] = float(row["score"])
    return RoutingCase(name, experts, top_k, capacity, scores, path)


def hard_routing(case: RoutingCase) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    top = np.zeros_like(case.scores, dtype=bool)
    for token in range(case.scores.shape[1]):
        order = np.argsort(-case.scores[:, token], kind="stable")
        top[order[: case.top_k], token] = True
    final = np.zeros_like(top)
    rows = np.full_like(case.scores, -1, dtype=np.int64)
    for expert in range(case.experts):
        selected = np.flatnonzero(top[expert])
        order = selected[
            np.argsort(-case.scores[expert, selected], kind="stable")
        ]
        for rank, token in enumerate(order[: case.capacity]):
            final[expert, token] = True
            rows[expert, token] = rank
    return top, final, rows


def _complementary_matrix(
    candidate: Candidate,
    differences: np.ndarray,
    diagnostics: EvaluationDiagnostics | None = None,
) -> np.ndarray:
    raw = candidate.compare(differences, diagnostics)
    transposed = np.swapaxes(raw, -2, -1)
    with np.errstate(over="ignore", invalid="ignore"):
        result = 0.5 * (raw + 1.0 - transposed)
    diagonal = np.arange(result.shape[-1])
    result[..., diagonal, diagonal] = 0.5
    if diagnostics is not None:
        diagnostics.observe(result)
    return result


def stage1_losses(
    case: RoutingCase,
    candidate: Candidate,
    diagnostics: EvaluationDiagnostics | None = None,
) -> np.ndarray:
    padded = np.zeros((case.padded_experts, case.scores.shape[1]))
    padded[: case.experts] = case.scores
    # Layout is token-major here: [token, candidate_i, candidate_j].
    values = padded.T
    differences = values[:, :, None] - values[:, None, :]
    comparisons = _complementary_matrix(candidate, differences, diagnostics)
    # losses_i = number of candidates greater than i, including the 0.5 tie.
    with np.errstate(over="ignore", invalid="ignore"):
        losses = np.sum(1.0 - comparisons, axis=2).T
    if diagnostics is not None:
        diagnostics.observe(losses)
    return losses


def stage1_masks(
    case: RoutingCase,
    losses: np.ndarray,
    threshold_candidate: Candidate,
    diagnostics: EvaluationDiagnostics | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = float(case.padded_experts)
    norm_range = 0.9
    scale = 2.0 * norm_range / (n - 1.0)
    offset = -norm_range * (1.0 + 1.0 / (n - 1.0))
    threshold = -norm_range + (case.top_k - 0.5) * 2.0 * norm_range / (n - 1.0)
    max_shift = max(abs(norm_range - threshold), abs(-norm_range - threshold))
    with np.errstate(over="ignore", invalid="ignore"):
        normalized = -(losses * scale + offset - threshold) / max_shift
    masks = threshold_candidate.compare(normalized, diagnostics)[: case.experts]
    with np.errstate(over="ignore", invalid="ignore"):
        selected_scores = case.scores * masks
    return masks, selected_scores, normalized[: case.experts]


def stage2_wins(
    selected_scores: np.ndarray,
    candidate: Candidate,
    diagnostics: EvaluationDiagnostics | None = None,
) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        differences = selected_scores[:, :, None] - selected_scores[:, None, :]
    comparisons = _complementary_matrix(candidate, differences, diagnostics)
    # The implementation adds 0.5 after summing the diagonal cmp(0)=0.5.
    with np.errstate(over="ignore", invalid="ignore"):
        wins = np.sum(comparisons, axis=2) + 0.5
    if diagnostics is not None:
        diagnostics.observe(wins)
    return wins


def rank_masks(
    case: RoutingCase,
    wins: np.ndarray,
    indicator_candidate: Candidate,
    diagnostics: EvaluationDiagnostics | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ranks = np.arange(case.capacity, dtype=np.float64)[None, :, None]
    group_size = float(case.group_size)
    with np.errstate(over="ignore", invalid="ignore"):
        shifted = wins[:, None, :] / group_size - (group_size - ranks) / group_size
    half_width = 0.5 / group_size
    lower = indicator_candidate.compare(shifted + half_width, diagnostics)
    upper = 1.0 - indicator_candidate.compare(shifted - half_width, diagnostics)
    with np.errstate(over="ignore", invalid="ignore"):
        masks = lower * upper
    if diagnostics is not None:
        diagnostics.observe(masks)
    return masks, shifted, np.maximum(np.abs(lower), np.abs(upper))


def routing_metrics(
    case: RoutingCase,
    et_pair: Candidate,
    et_topk: Candidate,
    gt_pair: Candidate,
    gt_indicator: Candidate,
    cached_losses: tuple[np.ndarray, EvaluationDiagnostics] | None = None,
) -> dict[str, float | int]:
    hard_top, hard_final, hard_rows = hard_routing(case)
    diagnostics = EvaluationDiagnostics()
    if cached_losses is not None:
        losses, cached_diagnostics = cached_losses
        diagnostics.merge(cached_diagnostics)
    else:
        losses = stage1_losses(case, et_pair, diagnostics)
    top_masks, selected_scores, top_inputs = stage1_masks(
        case, losses, et_topk, diagnostics
    )
    wins = stage2_wins(selected_scores, gt_pair, diagnostics)
    masks, shifted, indicator_amplitude = rank_masks(
        case, wins, gt_indicator, diagnostics
    )
    with np.errstate(over="ignore", invalid="ignore"):
        aggregate = np.sum(masks, axis=1)
    predicted_top = top_masks > 0.5
    predicted_final = aggregate > 0.3
    false_positive = int(np.sum(predicted_final & ~hard_final))
    false_negative = int(np.sum(~predicted_final & hard_final))

    exact_masks = np.zeros_like(masks)
    for expert, token in zip(*np.nonzero(hard_final)):
        exact_masks[expert, hard_rows[expert, token], token] = 1.0
    with np.errstate(over="ignore", invalid="ignore"):
        scored_masks = masks * case.scores[:, None, :]
    exact_scored = exact_masks * case.scores[:, None, :]
    dominant = np.argmax(masks, axis=1)
    row_mismatch = int(
        sum(
            dominant[expert, token] != hard_rows[expert, token]
            for expert, token in zip(*np.nonzero(hard_final))
        )
    )
    row_overlap = int(np.sum(np.sum(masks > 0.5, axis=1) > 1))
    hard_mass = float(np.sum(case.scores[hard_final]))
    with np.errstate(over="ignore", invalid="ignore"):
        retained_mass = float(np.sum(case.scores * aggregate))
    arrays = (losses, top_masks, top_inputs, selected_scores, wins, masks, shifted)
    protocol_nonfinite = sum(
        int(np.size(value) - np.count_nonzero(np.isfinite(value))) for value in arrays
    )
    array_maxima = []
    for value in arrays:
        finite = np.isfinite(value)
        array_maxima.append(
            float(np.max(np.abs(value[finite]))) if np.any(finite) else math.inf
        )
    max_amplitude = max(array_maxima)
    with np.errstate(over="ignore", invalid="ignore"):
        rank_mask_rmse = float(np.sqrt(np.mean((masks - exact_masks) ** 2)))
        scored_mask_rmse = float(
            np.sqrt(np.mean((scored_masks - exact_scored) ** 2))
        )
    return {
        "et_topk_support_mismatch": int(np.sum(predicted_top != hard_top)),
        "gt_topu_support_mismatch": false_positive + false_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "rank_row_mismatch": row_mismatch,
        "rank_row_overlap": row_overlap,
        "load_min": int(np.min(np.sum(predicted_final, axis=1))),
        "load_max": int(np.max(np.sum(predicted_final, axis=1))),
        "retained_routing_mass_ratio": retained_mass / hard_mass if hard_mass else 1.0,
        "rank_mask_rmse": rank_mask_rmse,
        "scored_mask_rmse": scored_mask_rmse,
        "maximum_amplitude": max(
            max_amplitude,
            float(np.max(indicator_amplitude)),
            diagnostics.maximum_amplitude,
        ),
        "stage_range_escape_count": diagnostics.stage_range_escape_count,
        "nonfinite_count": protocol_nonfinite + diagnostics.nonfinite_count,
    }


def summarize(values: Sequence[float]) -> dict[str, float | int]:
    data = np.asarray(values, dtype=np.float64)
    return {
        "count": len(data),
        "min": float(np.min(data)),
        "q01": float(np.quantile(data, 0.01)),
        "q05": float(np.quantile(data, 0.05)),
        "q10": float(np.quantile(data, 0.10)),
        "median": float(np.median(data)),
        "q90": float(np.quantile(data, 0.90)),
        "q95": float(np.quantile(data, 0.95)),
        "q99": float(np.quantile(data, 0.99)),
        "max": float(np.max(data)),
        "tie_count": int(np.sum(data == 0.0)),
    }


def margin_rows(cases: Sequence[RoutingCase]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for case in cases:
        hard_top, _, _ = hard_routing(case)
        et_gaps = []
        for token in range(case.group_size):
            ordered = np.sort(case.scores[:, token])[::-1]
            et_gaps.append(ordered[case.top_k - 1] - ordered[case.top_k])

        loads = np.sum(hard_top, axis=1)
        literal_gt_gaps = []
        effective_gt_gaps = []
        adjacent_rank_gaps = []
        for expert in range(case.experts):
            values = np.where(hard_top[expert], case.scores[expert], 0.0)
            ordered = np.sort(values)[::-1]
            literal_gt_gaps.append(ordered[case.capacity - 1] - ordered[case.capacity])
            load = int(loads[expert])
            if load > case.capacity:
                effective_gt_gaps.append(
                    ordered[case.capacity - 1] - ordered[case.capacity]
                )
            elif load:
                effective_gt_gaps.append(ordered[load - 1])
            selected = ordered[:load]
            if len(selected) > 1:
                adjacent_rank_gaps.extend((selected[:-1] - selected[1:]).tolist())

        structural_topk = 0.5 * (2.0 * 0.9 / (case.padded_experts - 1.0))
        threshold = -0.9 + (case.top_k - 0.5) * 1.8 / (
            case.padded_experts - 1.0
        )
        max_shift = max(abs(0.9 - threshold), abs(-0.9 - threshold))
        structural_topk /= max_shift
        site_values = (
            ("ET_pairwise_topk_boundary_gap", et_gaps, "score difference"),
            ("ET_topk_half_integer_structural", [structural_topk], "normalized rank"),
            ("GT_literal_U_Uplus1_gap", literal_gt_gaps, "masked score difference"),
            (
                "GT_effective_capacity_or_selected_zero_gap",
                effective_gt_gaps,
                "masked score difference",
            ),
            ("GT_adjacent_selected_rank_gap", adjacent_rank_gaps, "score difference"),
            (
                "GT_rank_interval_structural",
                [0.5 / case.group_size],
                "normalized win count",
            ),
        )
        for site, values, units in site_values:
            row: dict[str, object] = {
                "setting": case.name,
                "site": site,
                "units": units,
                "trace_kind": case.trace_kind,
                "trace_path": str(case.trace_path),
                "layer": case.layer,
                "model": case.model,
                "split": case.split,
                "load_min": int(np.min(loads)),
                "load_median": float(np.median(loads)),
                "load_max": int(np.max(loads)),
                "over_capacity_experts": int(np.sum(loads > case.capacity)),
            }
            row.update(summarize(values))
            rows.append(row)
    return rows


def primitive_metrics(candidate: Candidate, scan_size: int = 500_001) -> dict[str, object]:
    positive = np.linspace(candidate.epsilon, 1.0, scan_size)
    comparison = candidate.compare(positive)
    error = np.abs(comparison - 1.0)
    full = np.linspace(-1.0, 1.0, scan_size)
    full_output = candidate.compare(full)
    canonical_native_stage_ranges = []
    stage_value = full
    for stage in candidate.stages:
        stage_value = stage.evaluate(stage_value)
        canonical_native_stage_ranges.append(
            [float(np.min(stage_value)), float(np.max(stage_value))]
        )

    transition = {}
    transition_grid = np.linspace(0.0, min(0.1, 32 * candidate.epsilon), scan_size)
    transition_output = candidate.compare(transition_grid)
    for label, target in (
        ("x_5pct", 0.95),
        ("x_1pct", 0.99),
        ("x_0p1pct", 0.999),
        ("x_lee_alpha13", 1.0 - 2.0**-13),
    ):
        indices = np.flatnonzero(transition_output >= target)
        transition[label] = float(transition_grid[indices[0]]) if len(indices) else math.nan

    rmse = float(np.sqrt(np.mean(error**2)))
    return {
        "max_comparison_error_on_domain": float(np.max(error)),
        "rmse_comparison_error_on_domain": rmse,
        "rmse_comparison_precision_bits": -math.log2(rmse),
        "comparison_precision_bits": -math.log2(float(np.max(error))),
        "output_min": float(np.min(full_output)),
        "output_max": float(np.max(full_output)),
        "overshoot": max(
            0.0, -float(np.min(full_output)), float(np.max(full_output)) - 1.0
        ),
        "canonical_native_stage_ranges": canonical_native_stage_ranges,
        "coefficient_max_abs": max(
            abs(value) for stage in candidate.stages for value in stage.coefficients
        ),
        **transition,
    }


def write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"refusing to write empty CSV {path}")
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def candidate_rows(candidates: Sequence[Candidate]) -> list[dict[str, object]]:
    rows = []
    for candidate in candidates:
        metrics = primitive_metrics(candidate)
        current_code_stage_ranges: list[list[float]] | str = ""
        current_code_coefficients: list[list[float]] | str = ""
        if candidate.candidate_id == "baseline_current":
            values = np.linspace(-1.0, 1.0, 500_001)
            current_code_stage_ranges = []
            for coefficients in BASELINE_CHEDDAR_STAGES:
                values = cheb.chebval(values, coefficients)
                current_code_stage_ranges.append(
                    [float(np.min(values)), float(np.max(values))]
                )
            current_code_coefficients = [
                list(coefficients) for coefficients in BASELINE_CHEDDAR_STAGES
            ]
        rows.append(
            {
                "candidate_id": candidate.candidate_id,
                "source": candidate.source,
                "epsilon": candidate.epsilon,
                "eta": candidate.eta,
                "lee_comparison_alpha_empirical": candidate.comparison_alpha,
                "robust_sign_error_plus_eta": candidate.robust_sign_error,
                "degrees": "->".join(str(value) for value in candidate.degrees),
                "depth": candidate.depth,
                "ct_ct_multiplications": candidate.multiplications,
                "rescale_proxy": candidate.depth,
                "bootstrap_proxy": candidate.bootstrap_proxy,
                "bootstrap_placement": ";".join(
                    f"after_stage_{index}" for index in candidate.bootstrap_after_stages
                )
                or "none",
                "basis": "per-stage scaled Chebyshev T_j(x/w)",
                "coefficient_representation": (
                    "canonical minimax sign stages; current-code deployment "
                    "coefficients are separate"
                ),
                "approximation_domain": (
                    f"[-1,-{candidate.epsilon:.17g}]U"
                    f"[{candidate.epsilon:.17g},1]"
                ),
                "stage_domains": json.dumps(
                    [[stage.domain_min, stage.domain_max] for stage in candidate.stages],
                    separators=(",", ":"),
                ),
                "scaled_chebyshev_factors": json.dumps(
                    [stage.cheb_scale for stage in candidate.stages], separators=(",", ":")
                ),
                "stage_errors": json.dumps(
                    [stage.minimax_error for stage in candidate.stages], separators=(",", ":")
                ),
                "alternation_spread_max": max(
                    stage.alternation_spread for stage in candidate.stages
                ),
                "coefficients": json.dumps(
                    [list(stage.coefficients) for stage in candidate.stages],
                    separators=(",", ":"),
                ),
                "current_code_standard_chebyshev_coefficients": (
                    json.dumps(current_code_coefficients, separators=(",", ":"))
                    if current_code_coefficients
                    else ""
                ),
                "current_code_stage_ranges": (
                    json.dumps(current_code_stage_ranges, separators=(",", ":"))
                    if current_code_stage_ranges
                    else ""
                ),
                **{
                    key: json.dumps(value, separators=(",", ":"))
                    if isinstance(value, list)
                    else value
                    for key, value in metrics.items()
                },
            }
        )
    return rows


def _aggregate_metrics(per_case: Sequence[dict[str, float | int]]) -> dict[str, float]:
    additive = (
        "et_topk_support_mismatch",
        "gt_topu_support_mismatch",
        "false_positive",
        "false_negative",
        "rank_row_mismatch",
        "rank_row_overlap",
        "stage_range_escape_count",
        "nonfinite_count",
    )
    result = {key: float(sum(float(row[key]) for row in per_case)) for key in additive}
    for key in (
        "rank_mask_rmse",
        "scored_mask_rmse",
        "retained_routing_mass_ratio",
    ):
        result[key] = float(np.mean([float(row[key]) for row in per_case]))
    result["maximum_amplitude"] = max(float(row["maximum_amplitude"]) for row in per_case)
    return result


def _is_search_failure(row: dict[str, object]) -> bool:
    return (
        int(row["nonfinite_count"]) != 0
        or int(row["stage_range_escape_count"]) != 0
        or float(row["maximum_amplitude"]) > 256.0
    )


def _pareto(rows: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    objectives = (
        "estimated_bootstrap_ops",
        "estimated_ct_ct_multiplication_ops",
        "support_loss",
        "rank_row_mismatch",
        "scored_mask_rmse",
    )
    valid = [row for row in rows if not _is_search_failure(row)]
    front = []
    for row in valid:
        dominated = False
        for other in valid:
            if other is row:
                continue
            weak = all(float(other[key]) <= float(row[key]) for key in objectives)
            strict = any(float(other[key]) < float(row[key]) for key in objectives)
            if weak and strict:
                dominated = True
                break
        if not dominated:
            front.append(row)
    return front


def routing_packing(case: RoutingCase, num_slots: int = 1 << 15) -> dict[str, int | bool]:
    stage1_ct = case.padded_experts // 16
    stage2_size = 1
    while stage2_size * 2 <= num_slots // (stage2_size * 2 * case.experts):
        stage2_size *= 2
    stage2_blocks = (case.group_size + stage2_size - 1) // stage2_size
    stage2_cube_size = case.experts * stage2_size * stage2_size
    blocks_per_ct = num_slots // stage2_cube_size
    if blocks_per_ct == 0:
        raise ValueError(f"E={case.experts} cannot fit one Stage-2 block")
    stage2_ct = (stage2_blocks + blocks_per_ct - 1) // blocks_per_ct
    return {
        "stage1_ciphertexts": stage1_ct,
        "stage2_block_size": stage2_size,
        "stage2_blocks": stage2_blocks,
        "stage2_blocks_per_ciphertext": blocks_per_ct,
        "stage2_ciphertexts": stage2_ct,
        "capacity_fits_current_layout": case.capacity <= stage2_size,
    }


def cmp_call_counts(case: RoutingCase) -> tuple[int, int, int, int]:
    packing = routing_packing(case)
    stage1_ct = int(packing["stage1_ciphertexts"])
    et_pair = stage1_ct * (stage1_ct + 1) // 2
    et_topk = stage1_ct
    stage2_ct = int(packing["stage2_ciphertexts"])
    shifts = int(packing["stage2_blocks_per_ciphertext"])
    gt_pair = stage2_ct * (stage2_ct + 1) // 2 * shifts
    gt_indicator = 2 * stage2_ct
    return et_pair, et_topk, gt_pair, gt_indicator


def search_shared(
    cases: Sequence[RoutingCase], candidates: Sequence[Candidate]
) -> list[dict[str, object]]:
    rows = []
    for candidate in candidates:
        per_case = []
        boot_ops = 0
        multiplication_ops = 0
        for case in cases:
            metrics = routing_metrics(case, candidate, candidate, candidate, candidate)
            per_case.append(metrics)
            calls = sum(cmp_call_counts(case))
            boot_ops += calls * candidate.bootstrap_proxy
            multiplication_ops += calls * candidate.multiplications
        aggregate = _aggregate_metrics(per_case)
        rows.append(
            {
                "search_stage": "shared",
                "et_pair_candidate": candidate.candidate_id,
                "et_topk_candidate": candidate.candidate_id,
                "gt_pair_candidate": candidate.candidate_id,
                "gt_indicator_candidate": candidate.candidate_id,
                "estimated_bootstrap_ops": boot_ops,
                "estimated_ct_ct_multiplication_ops": multiplication_ops,
                "support_loss": aggregate["et_topk_support_mismatch"]
                + aggregate["gt_topu_support_mismatch"],
                **aggregate,
            }
        )
    return _pareto(rows)


def routing_shortlist(candidates: Sequence[Candidate]) -> list[Candidate]:
    baseline = next(item for item in candidates if item.candidate_id == "baseline_current")
    generated = [item for item in candidates if item.candidate_id != "baseline_current"]
    selected = [baseline]
    for target_bits in (3.0, 5.0, 7.0, 9.0):
        selected.append(
            min(
                generated,
                key=lambda item: (
                    abs(-math.log2(item.robust_sign_error) - target_bits),
                    item.multiplications,
                    item.depth,
                ),
            )
        )
    unique = {item.candidate_id: item for item in selected}
    return list(unique.values())


def search_site_specific(
    cases: Sequence[RoutingCase], candidates: Sequence[Candidate]
) -> list[dict[str, object]]:
    shortlist = routing_shortlist(candidates)
    loss_cache = {}
    for case in cases:
        for candidate in shortlist:
            diagnostics = EvaluationDiagnostics()
            losses = stage1_losses(case, candidate, diagnostics)
            loss_cache[(case.name, candidate.candidate_id)] = (
                losses,
                diagnostics,
            )
    rows = []
    for et_pair in shortlist:
        for et_topk in shortlist:
            for gt_pair in shortlist:
                for gt_indicator in shortlist:
                    per_case = []
                    boot_ops = 0
                    multiplication_ops = 0
                    for case in cases:
                        metrics = routing_metrics(
                            case,
                            et_pair,
                            et_topk,
                            gt_pair,
                            gt_indicator,
                            cached_losses=loss_cache[(case.name, et_pair.candidate_id)],
                        )
                        per_case.append(metrics)
                        calls = cmp_call_counts(case)
                        site_candidates = (et_pair, et_topk, gt_pair, gt_indicator)
                        boot_ops += sum(
                            count * candidate.bootstrap_proxy
                            for count, candidate in zip(calls, site_candidates)
                        )
                        multiplication_ops += sum(
                            count * candidate.multiplications
                            for count, candidate in zip(calls, site_candidates)
                        )
                    aggregate = _aggregate_metrics(per_case)
                    rows.append(
                        {
                            "search_stage": "site_specific",
                            "et_pair_candidate": et_pair.candidate_id,
                            "et_topk_candidate": et_topk.candidate_id,
                            "gt_pair_candidate": gt_pair.candidate_id,
                            "gt_indicator_candidate": gt_indicator.candidate_id,
                            "estimated_bootstrap_ops": boot_ops,
                            "estimated_ct_ct_multiplication_ops": multiplication_ops,
                            "support_loss": aggregate["et_topk_support_mismatch"]
                            + aggregate["gt_topu_support_mismatch"],
                            **aggregate,
                        }
                    )
    return _pareto(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo-root", type=Path, default=Path(__file__).resolve().parents[4]
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Result directory (default: <repo>/artifacts/cmp_precision_search)",
    )
    parser.add_argument("--grid-size", type=int, default=4096)
    args = parser.parse_args()
    repo = args.repo_root.resolve()
    output = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else repo / "artifacts/cmp_precision_search"
    )
    output.mkdir(parents=True, exist_ok=True)

    cases = (
        load_case(
            "E8_K2_U64",
            8,
            2,
            64,
            repo
            / "artifacts/routing_matrix_port/debug/cheddar/cheddar_e8_k2_cf2_t128_64bit_run5/gate_scores.csv",
        ),
        load_case(
            "E64_K4_U16",
            64,
            4,
            16,
            repo
            / "artifacts/routing_matrix_port/debug/cheddar/cheddar_e64_k4_cf2_t128_multict_failed2/gate_scores.csv",
        ),
    )

    print("[1/5] reproducing baseline")
    generated_baseline = generate_candidate(
        BASELINE_DEGREES,
        grid_size=max(args.grid_size, 4096),
        candidate_id="baseline_current",
        source="current_15x15x27_reproduced",
    )
    reproduction = baseline_reproduction(generated_baseline)
    print(json.dumps(reproduction, indent=2))
    legacy_15x15x21 = generate_candidate(
        (15, 15, 21),
        grid_size=args.grid_size,
        candidate_id="legacy_15x15x21",
        source="user_requested_legacy_comparison",
    )

    print("[2/5] running Lee-cost dynamic program", flush=True)
    coarse_candidates = discover_dp_candidates(min(args.grid_size, 256))
    print(
        "coarse degree fronts:",
        [item.degrees for item in coarse_candidates],
        flush=True,
    )
    candidates = [
        generate_candidate(item.degrees, grid_size=args.grid_size)
        for item in coarse_candidates
    ]
    candidates = [
        Candidate(
            candidate_id="lee_e9_" + "x".join(str(value) for value in item.degrees),
            degrees=item.degrees,
            stages=item.stages,
            epsilon=item.epsilon,
            eta=item.eta,
            source="lee_cost_dp_front",
        )
        for item in candidates
    ]
    candidates = [generated_baseline, legacy_15x15x21] + [
        item for item in candidates if item.degrees != generated_baseline.degrees
    ]
    print("candidate front:", [item.candidate_id for item in candidates], flush=True)

    print("[3/5] writing candidate and margin catalogs")
    write_csv(output / "cmp_candidate_catalog.csv", candidate_rows(candidates))
    write_csv(output / "routing_margin_analysis.csv", margin_rows(cases))

    print("[4/5] searching shared configurations")
    shared = search_shared(cases, candidates)
    print(f"shared Pareto points: {len(shared)}")

    print("[5/5] searching site-specific configurations")
    site_specific = search_site_specific(cases, candidates)
    print(f"site-specific Pareto points: {len(site_specific)}")
    write_csv(output / "cmp_search_pareto.csv", shared + site_specific)

    metadata = {
        "baseline_reproduction": reproduction,
        "legacy_15x15x21": {
            "max_comparison_error": legacy_15x15x21.sign_error / 2.0,
            "max_comparison_precision_bits": legacy_15x15x21.comparison_alpha,
        },
        "candidate_count": len(candidates),
        "shared_pareto_count": len(shared),
        "site_specific_pareto_count": len(site_specific),
        "grid_size": args.grid_size,
        "implementation_path": "example/moe/routing/search/run_cmp_precision_search.py",
        "output_directory": "artifacts/cmp_precision_search",
        "limitations": [
            "Gate scores are synthetic mt19937(42) traces, not model calibration traces.",
            "Candidate costs and bootstrap counts are cleartext proxies.",
            "Only the current baseline has existing CKKS runs.",
        ],
        "hard_failure_policy": {
            "nonfinite_count": "must be zero",
            "stage_range_escape_count": "must be zero",
            "maximum_amplitude": "must be <= 256",
        },
    }
    (output / "search_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="ascii"
    )


if __name__ == "__main__":
    main()
