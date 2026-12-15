"""Derive trial-level variables for the human-AI decision model."""

import csv
import json
from math import exp, fsum, log, log1p
from pathlib import Path
import random
from statistics import mean


INPUT_FILE = Path(__file__).resolve().parent / "merged_data.csv"
OUTPUT_FILE = Path(__file__).resolve().parent / "model_data.csv"
ESTIMATES_FILE = Path(__file__).resolve().parent / "model_estimates.json"
NA = "NA"
RANDOM_SEED = 42
CV_FOLDS = 5
BOOTSTRAP_REPLICATES = 1000
# Choice probabilities identify differences between utility coefficients.
MODEL_COLUMNS = (
    "id",
    "trial",
    "bmove1",
    "aisugg",
    "bmove2",
    "multiPV",
    "aiconf",
    "selfconf",
    "condition",
    "bmove1_qual",
    "aisugg_qual",
    "adopted",
    "rel_qual",
    "perceived_ability",
    "demonstrated_ability",
    "ai_belief",
    "ai_experience",
    "learned_ai_trust",
    "split",
)
PARAMETER_NAMES = (
    "delta_0",
    "delta_ai_confidence",
    "delta_self_confidence",
    "delta_ai_performance",
    "delta_self_performance",
    "delta_relative_quality",
)
HYBRID_PARAMETER_NAMES = (
    "delta_0",
    "delta_reported_ai_confidence",
    "delta_learned_ai_trust",
    "delta_self_confidence",
    "delta_ai_performance",
    "delta_self_performance",
    "delta_relative_quality",
)


def parse_number(value: str | None, variable: str) -> float | None:
    if value is None or value in ("", NA, "None"):
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"Invalid {variable} value: {value!r}") from exc


def utility_adopting_ai(
    beta_0: float,
    beta_1: float,
    beta_2: float,
    beta_3: float,
    beta_4: float,
    beta_5: float,
    previous_ai_confidence: float | None,
    previous_self_confidence: float | None,
    previous_ai_performance: float | None,
    previous_self_performance: float | None,
    relative_quality: float | None,
) -> float | None:
    factors = (
        previous_ai_confidence,
        previous_self_confidence,
        previous_ai_performance,
        previous_self_performance,
        relative_quality,
    )
    if any(factor is None for factor in factors):
        return None
    return beta_0 + fsum(
        coefficient * factor
        for coefficient, factor in zip(
            (beta_1, beta_2, beta_3, beta_4, beta_5), factors
        )
        if factor is not None
    )


def utility_relying_on_self(
    gamma_0: float,
    gamma_1: float,
    gamma_2: float,
    gamma_3: float,
    gamma_4: float,
    gamma_5: float,
    previous_ai_confidence: float | None,
    previous_self_confidence: float | None,
    previous_ai_performance: float | None,
    previous_self_performance: float | None,
    relative_quality: float | None,
) -> float | None:
    factors = (
        previous_ai_confidence,
        previous_self_confidence,
        previous_ai_performance,
        previous_self_performance,
        relative_quality,
    )
    if any(factor is None for factor in factors):
        return None
    return gamma_0 + fsum(
        coefficient * factor
        for coefficient, factor in zip(
            (gamma_1, gamma_2, gamma_3, gamma_4, gamma_5), factors
        )
        if factor is not None
    )


def utility_difference(
    ai_utility: float | None, self_utility: float | None
) -> float | None:
    if ai_utility is None or self_utility is None:
        return None
    return ai_utility - self_utility


def probability_using_ai(utility_diff: float | None) -> float | None:
    if utility_diff is None:
        return None
    if utility_diff >= 0:
        return 1 / (1 + exp(-utility_diff))
    exp_diff = exp(utility_diff)
    return exp_diff / (1 + exp_diff)


def split_participants(
    rows: list[dict[str, int | float | str]],
    test_fraction: float = 0.2,
    seed: int = RANDOM_SEED,
) -> tuple[
    list[dict[str, int | float | str]],
    list[dict[str, int | float | str]],
    list[dict[str, int | float | str]],
]:
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")

    groups_by_condition: dict[str, set[tuple[str, str]]] = {}
    for row in rows:
        participant_key = (str(row["id"]), str(row["condition"]))
        groups_by_condition.setdefault(str(row["condition"]), set()).add(participant_key)

    randomizer = random.Random(seed)
    test_participants = set()
    for condition, participant_keys in groups_by_condition.items():
        shuffled_keys = sorted(participant_keys)
        randomizer.shuffle(shuffled_keys)
        test_count = round(len(shuffled_keys) * test_fraction)
        if not 0 < test_count < len(shuffled_keys):
            raise ValueError(
                f"Cannot split {len(shuffled_keys)} participants in condition "
                f"{condition} with test_fraction={test_fraction}"
            )
        test_participants.update(shuffled_keys[:test_count])

    training_rows = []
    testing_rows = []
    split_rows = []
    for row in rows:
        participant_key = (str(row["id"]), str(row["condition"]))
        split_row = dict(row)
        if participant_key in test_participants:
            split_row["split"] = "test"
            testing_rows.append(split_row)
        else:
            split_row["split"] = "train"
            training_rows.append(split_row)
        split_rows.append(split_row)

    return training_rows, testing_rows, split_rows


def parse_quality(value: str | None, variable: str) -> int | None:
    number = parse_number(value, variable)
    if number is None:
        return None
    if not number.is_integer():
        raise ValueError(f"Expected an integer rank for {variable}, found {value!r}")
    return int(number)


def adoption(initial: str, suggestion: str, final: str) -> int | str:
    if NA in (initial, suggestion, final):
        return NA
    if initial == suggestion == final:
        return -1
    if initial != suggestion and final == suggestion:
        return 1
    return 0


def mean_previous_quality(
    previous_trials: list[dict[str, str]], quality_column: str
) -> float | str:
    qualities = [
        quality
        for row in previous_trials
        if (quality := parse_quality(row.get(quality_column), quality_column))
        is not None
    ]
    return mean(qualities) if qualities else NA


def choice_predictors(
    row: dict[str, int | float | str],
    ai_confidence_column: str,
) -> list[float] | None:
    values = [
        parse_number(str(row[column]), column)
        for column in (
            ai_confidence_column,
            "perceived_ability",
            "ai_experience",
            "demonstrated_ability",
            "rel_qual",
        )
    ]
    if any(value is None for value in values):
        return None
    return [1.0, *(value for value in values if value is not None)]


def prepare_observations(
    rows: list[dict[str, int | float | str]],
    ai_confidence_column: str = "ai_belief",
) -> tuple[list[tuple[list[float], int]], dict[str, int]]:
    """Build design vectors for the identifiable utility-difference equation."""
    observations = []
    excluded = {"ambiguous_adoption": 0, "missing_predictors": 0}
    for row in rows:
        outcome = str(row["adopted"])
        if outcome == "-1":
            excluded["ambiguous_adoption"] += 1
            continue
        if outcome not in ("0", "1"):
            excluded["ambiguous_adoption"] += 1
            continue

        predictors = choice_predictors(row, ai_confidence_column)
        if predictors is None:
            excluded["missing_predictors"] += 1
            continue

        observations.append((predictors, int(outcome)))
    return observations, excluded


def negative_log_likelihood(
    parameters: list[float], observations: list[tuple[list[float], int]]
) -> float:
    losses = []
    for predictors, outcome in observations:
        utility_diff = fsum(
            parameter * predictor
            for parameter, predictor in zip(parameters, predictors)
        )
        if utility_diff >= 0:
            losses.append(
                (1 - outcome) * utility_diff + log1p(exp(-utility_diff))
            )
        else:
            losses.append(-outcome * utility_diff + log1p(exp(utility_diff)))
    return fsum(losses)


def likelihood_derivatives(
    parameters: list[float], observations: list[tuple[list[float], int]]
) -> tuple[float, list[float], list[list[float]]]:
    parameter_count = len(parameters)
    gradient = [0.0] * parameter_count
    hessian = [[0.0] * parameter_count for _ in range(parameter_count)]
    losses = []

    for predictors, outcome in observations:
        utility_diff = fsum(
            parameter * predictor
            for parameter, predictor in zip(parameters, predictors)
        )
        probability = probability_using_ai(utility_diff)
        if probability is None:
            raise ArithmeticError("Could not calculate a probability for a trial")
        if utility_diff >= 0:
            losses.append(
                (1 - outcome) * utility_diff + log1p(exp(-utility_diff))
            )
        else:
            losses.append(-outcome * utility_diff + log1p(exp(utility_diff)))

        residual = probability - outcome
        weight = probability * (1 - probability)
        for row_index, predictor in enumerate(predictors):
            gradient[row_index] += residual * predictor
            for column_index, other_predictor in enumerate(predictors):
                hessian[row_index][column_index] += (
                    weight * predictor * other_predictor
                )

    return fsum(losses), gradient, hessian


def solve_linear_system(matrix: list[list[float]], vector: list[float]) -> list[float]:
    size = len(vector)
    augmented = [row[:] + [value] for row, value in zip(matrix, vector)]

    for column in range(size):
        pivot_row = max(
            range(column, size),
            key=lambda row_index: abs(augmented[row_index][column]),
        )
        if abs(augmented[pivot_row][column]) < 1e-12:
            raise ArithmeticError("Singular Hessian while estimating coefficients")
        augmented[column], augmented[pivot_row] = (
            augmented[pivot_row],
            augmented[column],
        )
        pivot = augmented[column][column]
        augmented[column] = [value / pivot for value in augmented[column]]

        for row_index in range(column + 1, size):
            factor = augmented[row_index][column]
            augmented[row_index] = [
                value - factor * pivot_value
                for value, pivot_value in zip(
                    augmented[row_index], augmented[column]
                )
            ]

    solution = [0.0] * size
    for row_index in range(size - 1, -1, -1):
        solution[row_index] = augmented[row_index][-1] - fsum(
            augmented[row_index][column] * solution[column]
            for column in range(row_index + 1, size)
        )
    return solution


def fit_maximum_likelihood(
    rows: list[dict[str, int | float | str]],
    ai_confidence_column: str = "ai_belief",
    tolerance: float = 1e-7,
    max_iterations: int = 100,
) -> dict[str, float | int]:
    observations, excluded = prepare_observations(rows, ai_confidence_column)
    outcomes = {outcome for _, outcome in observations}
    if len(outcomes) < 2:
        raise ValueError("Training data must contain both adoption outcomes")

    parameters = [0.0] * len(PARAMETER_NAMES)
    for iteration in range(1, max_iterations + 1):
        loss, gradient, hessian = likelihood_derivatives(parameters, observations)
        if max(abs(value) for value in gradient) < tolerance:
            break
        step_direction = solve_linear_system(hessian, gradient)
        directional_change = fsum(
            derivative * direction
            for derivative, direction in zip(gradient, step_direction)
        )
        if directional_change <= 0:
            raise ArithmeticError("MLE optimizer did not find a descent direction")

        step_size = 1.0
        while step_size >= 1e-10:
            candidate = [
                parameter - step_size * direction
                for parameter, direction in zip(parameters, step_direction)
            ]
            candidate_loss = negative_log_likelihood(candidate, observations)
            if candidate_loss <= loss - 1e-4 * step_size * directional_change:
                parameters = candidate
                break
            step_size *= 0.5
        else:
            raise ArithmeticError("MLE line search failed to improve the likelihood")
    else:
        raise ArithmeticError(
            f"MLE did not converge after {max_iterations} iterations"
        )

    return {
        **dict(zip(PARAMETER_NAMES, parameters)),
        "training_observations": len(observations),
        "training_excluded_ambiguous_adoption": excluded["ambiguous_adoption"],
        "training_excluded_missing_predictors": excluded["missing_predictors"],
        "training_log_likelihood": -negative_log_likelihood(parameters, observations),
        "iterations": iteration,
    }


def evaluate_model(
    rows: list[dict[str, int | float | str]],
    estimates: dict[str, float | int],
    ai_confidence_column: str = "ai_belief",
) -> dict[str, float | int]:
    observations, excluded = prepare_observations(rows, ai_confidence_column)
    parameters = [float(estimates[name]) for name in PARAMETER_NAMES]
    loss = negative_log_likelihood(parameters, observations)
    correct = 0
    for predictors, outcome in observations:
        utility_diff = fsum(
            parameter * predictor
            for parameter, predictor in zip(parameters, predictors)
        )
        probability = probability_using_ai(utility_diff)
        if probability is not None and (probability >= 0.5) == bool(outcome):
            correct += 1

    return {
        "testing_observations": len(observations),
        "testing_excluded_ambiguous_adoption": excluded["ambiguous_adoption"],
        "testing_excluded_missing_predictors": excluded["missing_predictors"],
        "testing_log_likelihood": -loss,
        "testing_log_loss": loss / len(observations),
        "testing_accuracy": correct / len(observations),
    }


def prepare_hybrid_observations(
    rows: list[dict[str, int | float | str]],
) -> tuple[list[tuple[list[float], int]], dict[str, int]]:
    # The hybrid design combines the reported and learned AI-trust predictors.
    observations = []
    excluded = {"ambiguous_adoption": 0, "missing_predictors": 0}
    predictors_by_row = (
        "ai_belief",
        "learned_ai_trust",
        "perceived_ability",
        "ai_experience",
        "demonstrated_ability",
        "rel_qual",
    )

    for row in rows:
        outcome = str(row["adopted"])
        if outcome not in ("0", "1"):
            excluded["ambiguous_adoption"] += 1
            continue
        values = [
            parse_number(str(row[column]), column)
            for column in predictors_by_row
        ]
        if any(value is None for value in values):
            excluded["missing_predictors"] += 1
            continue
        (
            reported_confidence,
            trust,
            self_confidence,
            ai_performance,
            self_performance,
            relative_quality,
        ) = values
        observations.append(
            (
                [
                    1.0,
                    reported_confidence,
                    trust,
                    self_confidence,
                    ai_performance,
                    self_performance,
                    relative_quality,
                ],
                int(outcome),
            )
        )
    return observations, excluded


def fit_hybrid_maximum_likelihood(
    rows: list[dict[str, int | float | str]],
    tolerance: float = 1e-7,
    max_iterations: int = 100,
) -> dict[str, float | int]:
    observations, excluded = prepare_hybrid_observations(rows)
    if len({outcome for _, outcome in observations}) < 2:
        raise ValueError("Training data must contain both adoption outcomes")

    parameters = [0.0] * len(HYBRID_PARAMETER_NAMES)
    for iteration in range(1, max_iterations + 1):
        loss, gradient, hessian = likelihood_derivatives(parameters, observations)
        if max(abs(value) for value in gradient) < tolerance:
            break
        step_direction = solve_linear_system(hessian, gradient)
        directional_change = fsum(
            derivative * direction
            for derivative, direction in zip(gradient, step_direction)
        )
        if directional_change <= 0:
            raise ArithmeticError("Hybrid MLE did not find a descent direction")

        step_size = 1.0
        while step_size >= 1e-10:
            candidate = [
                parameter - step_size * direction
                for parameter, direction in zip(parameters, step_direction)
            ]
            candidate_loss = negative_log_likelihood(candidate, observations)
            if candidate_loss <= loss - 1e-4 * step_size * directional_change:
                parameters = candidate
                break
            step_size *= 0.5
        else:
            raise ArithmeticError("Hybrid MLE line search failed")
    else:
        raise ArithmeticError(
            f"Hybrid MLE did not converge after {max_iterations} iterations"
        )

    return {
        **dict(zip(HYBRID_PARAMETER_NAMES, parameters)),
        "training_observations": len(observations),
        "training_excluded_ambiguous_adoption": excluded["ambiguous_adoption"],
        "training_excluded_missing_predictors": excluded["missing_predictors"],
        "training_log_likelihood": -negative_log_likelihood(parameters, observations),
        "iterations": iteration,
    }


def evaluate_hybrid_model(
    rows: list[dict[str, int | float | str]],
    estimates: dict[str, float | int],
) -> dict[str, float | int]:
    observations, excluded = prepare_hybrid_observations(rows)
    parameters = [float(estimates[name]) for name in HYBRID_PARAMETER_NAMES]
    loss = negative_log_likelihood(parameters, observations)
    correct = 0
    for predictors, outcome in observations:
        utility_diff = fsum(
            parameter * predictor
            for parameter, predictor in zip(parameters, predictors)
        )
        probability = probability_using_ai(utility_diff)
        if probability is not None and (probability >= 0.5) == bool(outcome):
            correct += 1
    return {
        "testing_observations": len(observations),
        "testing_excluded_ambiguous_adoption": excluded["ambiguous_adoption"],
        "testing_excluded_missing_predictors": excluded["missing_predictors"],
        "testing_log_likelihood": -loss,
        "testing_log_loss": loss / len(observations),
        "testing_accuracy": correct / len(observations),
    }


def hybrid_prediction_records(
    rows: list[dict[str, int | float | str]],
    estimates: dict[str, float | int],
) -> list[dict[str, int | float | str]]:
    parameters = [float(estimates[name]) for name in HYBRID_PARAMETER_NAMES]
    predictions = []
    for row in rows:
        outcome = str(row["adopted"])
        if outcome not in ("0", "1"):
            continue
        values = [
            parse_number(str(row[column]), column)
            for column in (
                "ai_belief",
                "learned_ai_trust",
                "perceived_ability",
                "ai_experience",
                "demonstrated_ability",
                "rel_qual",
            )
        ]
        if any(value is None for value in values):
            continue
        (
            reported_confidence,
            trust,
            self_confidence,
            ai_performance,
            self_performance,
            relative_quality,
        ) = values
        predictors = [
            1.0,
            reported_confidence,
            trust,
            self_confidence,
            ai_performance,
            self_performance,
            relative_quality,
        ]
        utility_diff = fsum(
            parameter * predictor
            for parameter, predictor in zip(parameters, predictors)
        )
        probability = probability_using_ai(utility_diff)
        if probability is not None:
            predictions.append(
                {
                    "id": str(row["id"]),
                    "condition": str(row["condition"]),
                    "trial": str(row["trial"]),
                    "outcome": int(outcome),
                    "probability": probability,
                }
            )
    return predictions


def prediction_records(
    rows: list[dict[str, int | float | str]],
    estimates: dict[str, float | int],
    ai_confidence_column: str,
) -> list[dict[str, int | float | str]]:
    parameters = [float(estimates[name]) for name in PARAMETER_NAMES]
    predictions = []
    for row in rows:
        outcome = str(row["adopted"])
        if outcome not in ("0", "1"):
            continue
        predictors = choice_predictors(row, ai_confidence_column)
        if predictors is None:
            continue

        utility_diff = fsum(
            parameter * predictor
            for parameter, predictor in zip(parameters, predictors)
        )
        probability = probability_using_ai(utility_diff)
        if probability is None:
            raise ArithmeticError("Could not calculate a prediction probability")
        predictions.append(
            {
                "id": str(row["id"]),
                "condition": str(row["condition"]),
                "trial": str(row["trial"]),
                "outcome": int(outcome),
                "probability": probability,
            }
        )
    return predictions


def prediction_metrics(
    predictions: list[dict[str, int | float | str]],
) -> dict[str, float | int]:
    if not predictions:
        raise ValueError("Cannot calculate metrics without predictions")
    log_losses = []
    correct = 0
    for row in predictions:
        outcome = int(row["outcome"])
        probability = float(row["probability"])
        bounded_probability = min(max(probability, 1e-15), 1 - 1e-15)
        log_losses.append(
            -log(
                bounded_probability
                if outcome == 1
                else 1 - bounded_probability
            )
        )
        correct += (probability >= 0.5) == bool(outcome)
    return {
        "observations": len(predictions),
        "log_loss": fsum(log_losses) / len(predictions),
        "accuracy": correct / len(predictions),
    }


def paired_predictions(
    baseline: list[dict[str, int | float | str]],
    extension: list[dict[str, int | float | str]],
) -> list[dict[str, int | float | str]]:
    def key(row: dict[str, int | float | str]) -> tuple[str, str, str]:
        return str(row["id"]), str(row["condition"]), str(row["trial"])

    baseline_by_trial = {key(row): row for row in baseline}
    extension_by_trial = {key(row): row for row in extension}
    if baseline_by_trial.keys() != extension_by_trial.keys():
        raise ValueError("Compared models did not predict the same held-out trials")

    paired = []
    for trial_key, baseline_row in baseline_by_trial.items():
        extension_row = extension_by_trial[trial_key]
        if baseline_row["outcome"] != extension_row["outcome"]:
            raise ValueError(f"Outcome mismatch for held-out trial {trial_key}")
        paired.append(
            {
                "id": trial_key[0],
                "condition": trial_key[1],
                "trial": trial_key[2],
                "outcome": int(baseline_row["outcome"]),
                "baseline_probability": float(baseline_row["probability"]),
                "extension_probability": float(extension_row["probability"]),
            }
        )
    return paired


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(ordered) - 1)
    fraction = position - lower_index
    return ordered[lower_index] + fraction * (
        ordered[upper_index] - ordered[lower_index]
    )


def bootstrap_paired_differences(
    predictions: list[dict[str, int | float | str]],
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = RANDOM_SEED + 1,
) -> dict[str, int | str | list[float]]:
    groups: dict[tuple[str, str], list[dict[str, int | float | str]]] = {}
    for row in predictions:
        participant_key = (str(row["id"]), str(row["condition"]))
        groups.setdefault(participant_key, []).append(row)

    keys_by_condition: dict[str, list[tuple[str, str]]] = {}
    for participant_key in groups:
        keys_by_condition.setdefault(participant_key[1], []).append(participant_key)
    group_statistics = {}
    for participant_key, rows in groups.items():
        baseline_loss = 0.0
        extension_loss = 0.0
        baseline_correct = 0
        extension_correct = 0
        for row in rows:
            outcome = int(row["outcome"])
            baseline_probability = min(
                max(float(row["baseline_probability"]), 1e-15), 1 - 1e-15
            )
            extension_probability = min(
                max(float(row["extension_probability"]), 1e-15), 1 - 1e-15
            )
            baseline_loss += -log(
                baseline_probability
                if outcome == 1
                else 1 - baseline_probability
            )
            extension_loss += -log(
                extension_probability
                if outcome == 1
                else 1 - extension_probability
            )
            baseline_correct += (
                baseline_probability >= 0.5
            ) == bool(outcome)
            extension_correct += (
                extension_probability >= 0.5
            ) == bool(outcome)
        group_statistics[participant_key] = (
            len(rows),
            baseline_loss,
            extension_loss,
            baseline_correct,
            extension_correct,
        )

    randomizer = random.Random(seed)
    log_loss_improvements = []
    accuracy_differences = []
    for _ in range(replicates):
        sampled_keys = [
            randomizer.choice(keys_by_condition[condition])
            for condition in sorted(keys_by_condition)
            for _ in keys_by_condition[condition]
        ]
        counts = [0, 0, 0, 0, 0]
        for participant_key in sampled_keys:
            statistics = group_statistics[participant_key]
            counts = [
                total + value for total, value in zip(counts, statistics)
            ]
        observation_count = counts[0]
        log_loss_improvements.append(
            (counts[1] - counts[2]) / observation_count
        )
        accuracy_differences.append(
            (counts[4] - counts[3]) / observation_count
        )

    return {
        "unit": "(id, condition) participant groups, stratified by condition",
        "replicates": replicates,
        "log_loss_improvement_95_percentile_interval": [
            percentile(log_loss_improvements, 0.025),
            percentile(log_loss_improvements, 0.975),
        ],
        "accuracy_difference_95_percentile_interval": [
            percentile(accuracy_differences, 0.025),
            percentile(accuracy_differences, 0.975),
        ],
    }


def grouped_cross_validation(
    rows: list[dict[str, int | float | str]],
    folds: int = CV_FOLDS,
    seed: int = RANDOM_SEED,
) -> dict[str, int | float | str | list | dict]:
    groups_by_condition: dict[str, set[tuple[str, str]]] = {}
    for row in rows:
        participant_key = (str(row["id"]), str(row["condition"]))
        groups_by_condition.setdefault(str(row["condition"]), set()).add(participant_key)
    if any(len(groups) < folds for groups in groups_by_condition.values()):
        raise ValueError("Each condition needs at least one group per CV fold")

    randomizer = random.Random(seed)
    fold_by_participant = {}
    for condition in sorted(groups_by_condition):
        shuffled_groups = sorted(groups_by_condition[condition])
        randomizer.shuffle(shuffled_groups)
        for index, participant_key in enumerate(shuffled_groups):
            fold_by_participant[participant_key] = index % folds

    baseline_predictions = []
    extension_predictions = []
    hybrid_predictions = []
    fold_summaries = []
    for fold in range(folds):
        testing_groups = {
            participant_key
            for participant_key, assigned_fold in fold_by_participant.items()
            if assigned_fold == fold
        }
        training_groups = set(fold_by_participant) - testing_groups
        training_rows = [
            row
            for row in rows
            if (str(row["id"]), str(row["condition"])) in training_groups
        ]
        testing_rows = [
            row
            for row in rows
            if (str(row["id"]), str(row["condition"])) in testing_groups
        ]

        baseline_estimates = fit_maximum_likelihood(
            training_rows, "ai_belief"
        )
        fold_baseline_predictions = prediction_records(
            testing_rows, baseline_estimates, "ai_belief"
        )

        alpha, extension_estimates = estimate_learning_rate(training_groups)
        extension_rows = derive_model_rows(alpha)
        extension_testing_rows = [
            row
            for row in extension_rows
            if (str(row["id"]), str(row["condition"])) in testing_groups
        ]
        fold_extension_predictions = prediction_records(
            extension_testing_rows,
            extension_estimates,
            "learned_ai_trust",
        )
        hybrid_estimates = fit_hybrid_maximum_likelihood(
            [
                row
                for row in extension_rows
                if (str(row["id"]), str(row["condition"])) in training_groups
            ]
        )
        fold_hybrid_predictions = hybrid_prediction_records(
            extension_testing_rows, hybrid_estimates
        )
        fold_paired = paired_predictions(
            fold_baseline_predictions, fold_extension_predictions
        )
        hybrid_paired = paired_predictions(
            fold_baseline_predictions, fold_hybrid_predictions
        )
        baseline_predictions.extend(fold_baseline_predictions)
        extension_predictions.extend(fold_extension_predictions)
        hybrid_predictions.extend(fold_hybrid_predictions)
        fold_summaries.append(
            {
                "fold": fold + 1,
                "training_groups": len(training_groups),
                "testing_groups": len(testing_groups),
                "learning_rate_alpha": alpha,
                "reported_confidence": prediction_metrics(
                    fold_baseline_predictions
                ),
                "learned_trust": prediction_metrics(
                    fold_extension_predictions
                ),
                "hybrid": prediction_metrics(fold_hybrid_predictions),
                "paired_trials": len(fold_paired),
                "hybrid_paired_trials": len(hybrid_paired),
            }
        )

    all_paired_predictions = paired_predictions(
        baseline_predictions, extension_predictions
    )
    baseline_metrics = prediction_metrics(baseline_predictions)
    extension_metrics = prediction_metrics(extension_predictions)
    hybrid_metrics = prediction_metrics(hybrid_predictions)
    bootstrap_intervals = bootstrap_paired_differences(all_paired_predictions)
    hybrid_paired_predictions = paired_predictions(
        baseline_predictions, hybrid_predictions
    )
    hybrid_bootstrap_intervals = bootstrap_paired_differences(
        hybrid_paired_predictions
    )
    learned_hybrid_paired_predictions = paired_predictions(
        extension_predictions, hybrid_predictions
    )
    learned_hybrid_bootstrap_intervals = bootstrap_paired_differences(
        learned_hybrid_paired_predictions
    )
    return {
        "method": "condition-stratified grouped cross-validation",
        "folds": folds,
        "participant_group": "(id, condition)",
        "out_of_fold_trials": len(all_paired_predictions),
        "fold_results": fold_summaries,
        "reported_confidence": baseline_metrics,
        "learned_trust": extension_metrics,
        "hybrid": hybrid_metrics,
        "comparison": {
            "log_loss_improvement_over_reported_confidence": (
                float(baseline_metrics["log_loss"])
                - float(extension_metrics["log_loss"])
            ),
            "accuracy_difference_vs_reported_confidence": (
                float(extension_metrics["accuracy"])
                - float(baseline_metrics["accuracy"])
            ),
            "participant_cluster_bootstrap_95_percentile_intervals": (
                bootstrap_intervals
            ),
        },
        "hybrid_comparison": {
            "log_loss_improvement_over_reported_confidence": (
                float(baseline_metrics["log_loss"])
                - float(hybrid_metrics["log_loss"])
            ),
            "accuracy_difference_vs_reported_confidence": (
                float(hybrid_metrics["accuracy"])
                - float(baseline_metrics["accuracy"])
            ),
            "participant_cluster_bootstrap_95_percentile_intervals": (
                hybrid_bootstrap_intervals
            ),
        },
        "hybrid_vs_learned_comparison": {
            "log_loss_improvement_over_learned_trust": (
                float(extension_metrics["log_loss"])
                - float(hybrid_metrics["log_loss"])
            ),
            "accuracy_difference_vs_learned_trust": (
                float(hybrid_metrics["accuracy"])
                - float(extension_metrics["accuracy"])
            ),
            "participant_cluster_bootstrap_95_percentile_intervals": (
                learned_hybrid_bootstrap_intervals
            ),
        },
    }


def ai_performance(row: dict[str, str]) -> int:
    rank = row.get("multiPV")
    if rank == "1":
        return 1
    if rank == "7":
        return 0
    raise ValueError(f"Unexpected multiPV AI performance value: {rank!r}")


def update_ai_trust(trust: float, performance: int, learning_rate: float) -> float:
    return trust + learning_rate * (performance - trust)


def derive_model_rows(
    learning_rate: float = 0.0,
) -> list[dict[str, int | float | str]]:
    if not 0 <= learning_rate <= 1:
        raise ValueError("learning_rate must be between 0 and 1")

    with INPUT_FILE.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None:
            raise ValueError(f"No header found in {INPUT_FILE}")
        required_columns = set(MODEL_COLUMNS) - {
            "adopted",
            "rel_qual",
            "perceived_ability",
            "demonstrated_ability",
            "ai_belief",
            "ai_experience",
            "learned_ai_trust",
            "split",
        }
        missing_columns = required_columns - set(reader.fieldnames)
        if missing_columns:
            raise ValueError(
                f"{INPUT_FILE.name} is missing required columns: "
                f"{', '.join(sorted(missing_columns))}"
            )
        input_rows = list(reader)

    participant_groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in input_rows:
        group_key = (row["id"], row["condition"])
        participant_groups.setdefault(group_key, []).append(row)

    model_rows = []
    for group_key, rows in participant_groups.items():
        trial_rows = sorted(
            (row for row in rows if row["trial"] != NA),
            key=lambda row: int(row["trial"]),
        )
        if [row["trial"] for row in trial_rows] != [
            str(trial) for trial in range(1, 31)
        ]:
            raise ValueError(
                f"Expected trials 1-30 for participant-condition {group_key}"
            )

        baseline_rows = [
            row
            for row in rows
            if row["trial"] == NA
            and row.get("bmove1") == NA
            and row.get("aisugg") == NA
            and row.get("aiconf") not in (None, "", NA, "None")
        ]
        if len(baseline_rows) != 1:
            raise ValueError(
                f"Expected one baseline confidence row for participant-condition "
                f"{group_key}, found {len(baseline_rows)}"
            )
        trust = parse_number(baseline_rows[0].get("aiconf"), "baseline aiconf")
        if trust is None:
            raise ValueError(f"Missing baseline AI confidence for {group_key}")

        practice_rows = [
            row
            for row in rows
            if row["trial"] == NA
            and row.get("bmove1") not in (None, "", NA, "None")
            and row.get("aisugg") not in (None, "", NA, "None")
        ]
        if len(practice_rows) != 3:
            raise ValueError(
                f"Expected three practice trials for participant-condition "
                f"{group_key}, found {len(practice_rows)}"
            )
        for practice_row in practice_rows:
            trust = update_ai_trust(
                trust, ai_performance(practice_row), learning_rate
            )

        for trial_index, row in enumerate(trial_rows):
            previous_trial = (
                trial_rows[trial_index - 1] if trial_index else practice_rows[-1]
            )
            initial_quality = parse_quality(row.get("bmove1_qual"), "bmove1_qual")
            suggestion_quality = parse_quality(row.get("aisugg_qual"), "aisugg_qual")
            relative_quality = (
                initial_quality - suggestion_quality
                if initial_quality is not None and suggestion_quality is not None
                else NA
            )
            previous_trials = trial_rows[:trial_index]

            model_rows.append(
                {
                    "id": row["id"],
                    "trial": row["trial"],
                    "bmove1": row["bmove1"],
                    "aisugg": row["aisugg"],
                    "bmove2": row["bmove2"],
                    "multiPV": row["multiPV"],
                    "aiconf": row["aiconf"],
                    "selfconf": row["selfconf"],
                    "condition": row["condition"],
                    "bmove1_qual": row["bmove1_qual"],
                    "aisugg_qual": row["aisugg_qual"],
                    "adopted": adoption(
                        row["bmove1"], row["aisugg"], row["bmove2"]
                    ),
                    "rel_qual": relative_quality,
                    "perceived_ability": parse_number(
                        previous_trial.get("selfconf"), "selfconf"
                    ),
                    "demonstrated_ability": mean_previous_quality(
                        previous_trials, "bmove1_qual"
                    ),
                    "ai_belief": parse_number(
                        previous_trial.get("aiconf"), "aiconf"
                    ),
                    "ai_experience": mean_previous_quality(
                        previous_trials, "aisugg_qual"
                    ),
                    "learned_ai_trust": trust,
                }
            )
            trust = update_ai_trust(trust, ai_performance(row), learning_rate)

    return model_rows


def estimate_learning_rate(
    training_participants: set[tuple[str, str]],
) -> tuple[float, dict[str, float | int]]:
    profile_estimates: dict[float, dict[str, float | int]] = {}

    def profile(alpha: float) -> dict[str, float | int]:
        if alpha not in profile_estimates:
            rows = derive_model_rows(alpha)
            training_rows = [
                row
                for row in rows
                if (str(row["id"]), str(row["condition"])) in training_participants
            ]
            profile_estimates[alpha] = fit_maximum_likelihood(
                training_rows, "learned_ai_trust"
            )
        return profile_estimates[alpha]

    alpha_grid = [step / 20 for step in range(21)]
    best_grid_index = max(
        range(len(alpha_grid)),
        key=lambda index: float(profile(alpha_grid[index])["training_log_likelihood"]),
    )
    left = alpha_grid[max(0, best_grid_index - 1)]
    right = alpha_grid[min(len(alpha_grid) - 1, best_grid_index + 1)]

    if right > left:
        golden_ratio = (5**0.5 - 1) / 2
        left_candidate = right - golden_ratio * (right - left)
        right_candidate = left + golden_ratio * (right - left)
        for _ in range(30):
            left_likelihood = float(
                profile(left_candidate)["training_log_likelihood"]
            )
            right_likelihood = float(
                profile(right_candidate)["training_log_likelihood"]
            )
            if left_likelihood > right_likelihood:
                right = right_candidate
                right_candidate = left_candidate
                left_candidate = right - golden_ratio * (right - left)
            else:
                left = left_candidate
                left_candidate = right_candidate
                right_candidate = left + golden_ratio * (right - left)

    candidates = {
        left,
        right,
        alpha_grid[best_grid_index],
        left_candidate if right > left else left,
        right_candidate if right > left else right,
    }
    best_alpha = max(
        candidates,
        key=lambda alpha: float(profile(alpha)["training_log_likelihood"]),
    )
    return best_alpha, profile(best_alpha)


def main() -> None:
    reported_confidence_rows = derive_model_rows()
    training_rows, testing_rows, _ = split_participants(reported_confidence_rows)
    training_participants = {
        (str(row["id"]), str(row["condition"])) for row in training_rows
    }
    reported_estimates = fit_maximum_likelihood(training_rows, "ai_belief")
    reported_test_metrics = evaluate_model(
        testing_rows, reported_estimates, "ai_belief"
    )

    learning_rate, learning_estimates = estimate_learning_rate(
        training_participants
    )
    learned_trust_rows = derive_model_rows(learning_rate)
    learned_training_rows, learned_testing_rows, split_rows = split_participants(
        learned_trust_rows
    )
    learned_test_metrics = evaluate_model(
        learned_testing_rows, learning_estimates, "learned_ai_trust"
    )
    hybrid_estimates = fit_hybrid_maximum_likelihood(
        learned_training_rows
    )
    hybrid_test_metrics = evaluate_hybrid_model(
        learned_testing_rows, hybrid_estimates
    )

    def model_summary(
        estimates: dict[str, float | int],
        test_metrics: dict[str, float | int],
    ) -> dict[str, dict[str, float | int]]:
        return {
            "coefficients": {
                name: float(estimates[name]) for name in PARAMETER_NAMES
            },
            "training": {
                name: estimates[name]
                for name in (
                    "training_observations",
                    "training_excluded_ambiguous_adoption",
                    "training_excluded_missing_predictors",
                    "training_log_likelihood",
                    "iterations",
                )
            },
            "testing": test_metrics,
        }

    testing_log_loss_improvement = float(
        reported_test_metrics["testing_log_loss"]
    ) - float(learned_test_metrics["testing_log_loss"])
    testing_accuracy_difference = float(
        learned_test_metrics["testing_accuracy"]
    ) - float(reported_test_metrics["testing_accuracy"])
    cross_validation = grouped_cross_validation(reported_confidence_rows)
    results = {
        "random_seed": RANDOM_SEED,
        "split_unit": ["id", "condition"],
        "training_participant_groups": len(training_participants),
        "testing_participant_groups": len(
            {(str(row["id"]), str(row["condition"])) for row in testing_rows}
        ),
        "training_condition_counts": {
            condition: len(
                {
                    (str(row["id"]), str(row["condition"]))
                    for row in training_rows
                    if str(row["condition"]) == condition
                }
            )
            for condition in sorted(
                {str(row["condition"]) for row in reported_confidence_rows}
            )
        },
        "testing_condition_counts": {
            condition: len(
                {
                    (str(row["id"]), str(row["condition"]))
                    for row in testing_rows
                    if str(row["condition"]) == condition
                }
            )
            for condition in sorted(
                {str(row["condition"]) for row in reported_confidence_rows}
            )
        },
        "utility_difference_equation": (
            "(beta_0-gamma_0) + (beta_1-gamma_1)*A "
            "+ (beta_2-gamma_2)*S + (beta_3-gamma_3)*P_AI "
            "+ (beta_4-gamma_4)*P_Self + (beta_5-gamma_5)*Q"
        ),
        "shared_utility_factors": {
            "A": "previous AI confidence or learned AI trust",
            "S": "previous self confidence",
            "P_AI": "mean quality of previous AI suggestions",
            "P_Self": "mean quality of previous self-selected moves",
            "Q": "current relative quality",
        },
        "coefficient_identifiability": (
            "Binary choices identify beta_j-gamma_j, not the separate "
            "utility coefficients"
        ),
        "reported_confidence_model": {
            "AI_confidence_predictor": "ai_belief",
            **model_summary(reported_estimates, reported_test_metrics),
        },
        "learned_trust_model": {
            "AI_confidence_predictor": "learned_ai_trust",
            "learning_rate_alpha": learning_rate,
            "AI_performance_encoding": {"multiPV_1": 1, "multiPV_7": 0},
            "trust_initialization": (
                "baseline aiconf, updated using the three practice trials"
            ),
            **model_summary(learning_estimates, learned_test_metrics),
        },
        "hybrid_model": {
            "AI_confidence_predictors": [
                "ai_belief",
                "learned_ai_trust",
            ],
            "learning_rate_alpha": learning_rate,
            "coefficients": {
                name: float(hybrid_estimates[name])
                for name in HYBRID_PARAMETER_NAMES
            },
            "training": {
                name: hybrid_estimates[name]
                for name in (
                    "training_observations",
                    "training_excluded_ambiguous_adoption",
                    "training_excluded_missing_predictors",
                    "training_log_likelihood",
                    "iterations",
                )
            },
            "testing": hybrid_test_metrics,
        },
        "test_comparison": {
            "log_loss_improvement_over_reported_confidence": (
                testing_log_loss_improvement
            ),
            "accuracy_difference_vs_reported_confidence": (
                testing_accuracy_difference
            ),
        },
        "cross_validation": cross_validation,
    }

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=MODEL_COLUMNS)
        writer.writeheader()
        writer.writerows(split_rows)
    with ESTIMATES_FILE.open("w", encoding="utf-8") as output_file:
        json.dump(results, output_file, indent=2)
        output_file.write("\n")
    print(f"Wrote {len(split_rows)} split-labeled rows to {OUTPUT_FILE}")
    print(f"Wrote coefficient estimates and evaluation metrics to {ESTIMATES_FILE}")


if __name__ == "__main__":
    main()