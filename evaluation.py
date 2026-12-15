"""Summarize and visualize the three AI-adoption models."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ESTIMATES_FILE = ROOT / "model_estimates.json"
MODEL_DATA_FILE = ROOT / "model_data.csv"
FIGURES_DIRECTORY = ROOT / "Figures"
TABLES_DIRECTORY = ROOT / "Tables"
NA = "NA"

MODEL_LABELS = {
    "reported_confidence_model": "Reported confidence",
    "learned_trust_model": "Learned trust",
    "hybrid_model": "Hybrid",
}


def load_estimates() -> dict:
    with ESTIMATES_FILE.open(encoding="utf-8") as input_file:
        return json.load(input_file)


def format_number(value: float, decimals: int = 4) -> str:
    return f"{value:.{decimals}f}"


def write_markdown_table(
    path: Path,
    headers: list[str],
    rows: list[list[str]],
) -> None:
    with path.open("w", encoding="utf-8") as output_file:
        output_file.write("| " + " | ".join(headers) + " |\n")
        output_file.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for row in rows:
            output_file.write("| " + " | ".join(row) + " |\n")


def write_csv_table(
    path: Path,
    headers: list[str],
    rows: list[list[str]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(headers)
        writer.writerows(rows)


def holdout_table(estimates: dict) -> tuple[list[str], list[list[str]]]:
    headers = ["Model", "Observations", "Accuracy", "Log loss", "Training log likelihood"]
    rows = []
    for key, label in MODEL_LABELS.items():
        model = estimates[key]
        testing = model["testing"]
        training = model["training"]
        rows.append(
            [
                label,
                str(testing["testing_observations"]),
                format_number(testing["testing_accuracy"]),
                format_number(testing["testing_log_loss"]),
                format_number(training["training_log_likelihood"]),
            ]
        )
    return headers, rows


def cross_validation_table(estimates: dict) -> tuple[list[str], list[list[str]]]:
    cross_validation = estimates["cross_validation"]
    headers = ["Model", "Observations", "Accuracy", "Log loss"]
    rows = []
    for key, label in MODEL_LABELS.items():
        if key == "reported_confidence_model":
            model_key = "reported_confidence"
        elif key == "learned_trust_model":
            model_key = "learned_trust"
        else:
            model_key = "hybrid"
        model = cross_validation[model_key]
        rows.append(
            [
                label,
                str(model["observations"]),
                format_number(model["accuracy"]),
                format_number(model["log_loss"]),
            ]
        )
    return headers, rows


def coefficient_table(estimates: dict) -> tuple[list[str], list[list[str]]]:
    headers = ["Model", "Parameter", "Estimate"]
    rows = []
    for key, label in MODEL_LABELS.items():
        for parameter, value in estimates[key]["coefficients"].items():
            rows.append([label, parameter, format_number(value, 6)])
    return headers, rows


def fold_table(estimates: dict) -> tuple[list[str], list[list[str]]]:
    headers = [
        "Fold",
        "Learning alpha",
        "Reported accuracy",
        "Learned accuracy",
        "Hybrid accuracy",
        "Reported log loss",
        "Learned log loss",
        "Hybrid log loss",
    ]
    rows = []
    for fold in estimates["cross_validation"]["fold_results"]:
        rows.append(
            [
                str(fold["fold"]),
                format_number(fold["learning_rate_alpha"], 4),
                format_number(fold["reported_confidence"]["accuracy"]),
                format_number(fold["learned_trust"]["accuracy"]),
                format_number(fold["hybrid"]["accuracy"]),
                format_number(fold["reported_confidence"]["log_loss"]),
                format_number(fold["learned_trust"]["log_loss"]),
                format_number(fold["hybrid"]["log_loss"]),
            ]
        )
    return headers, rows


def bootstrap_table(estimates: dict) -> tuple[list[str], list[list[str]]]:
    cross_validation = estimates["cross_validation"]
    comparison = cross_validation["comparison"]
    hybrid_comparison = cross_validation["hybrid_comparison"]
    hybrid_vs_learned = cross_validation["hybrid_vs_learned_comparison"]
    headers = [
        "Comparison",
        "Point estimate",
        "95% bootstrap interval",
    ]

    learned_log_loss = comparison["log_loss_improvement_over_reported_confidence"]
    learned_log_loss_interval = comparison[
        "participant_cluster_bootstrap_95_percentile_intervals"
    ]["log_loss_improvement_95_percentile_interval"]
    learned_accuracy = comparison["accuracy_difference_vs_reported_confidence"]
    learned_accuracy_interval = comparison[
        "participant_cluster_bootstrap_95_percentile_intervals"
    ]["accuracy_difference_95_percentile_interval"]

    hybrid_log_loss = hybrid_comparison["log_loss_improvement_over_reported_confidence"]
    hybrid_log_loss_interval = hybrid_comparison[
        "participant_cluster_bootstrap_95_percentile_intervals"
    ]["log_loss_improvement_95_percentile_interval"]
    hybrid_accuracy = hybrid_comparison[
        "accuracy_difference_vs_reported_confidence"
    ]
    hybrid_accuracy_interval = hybrid_comparison[
        "participant_cluster_bootstrap_95_percentile_intervals"
    ]["accuracy_difference_95_percentile_interval"]
    hybrid_learned_log_loss = hybrid_vs_learned[
        "log_loss_improvement_over_learned_trust"
    ]
    hybrid_learned_log_loss_interval = hybrid_vs_learned[
        "participant_cluster_bootstrap_95_percentile_intervals"
    ]["log_loss_improvement_95_percentile_interval"]
    hybrid_learned_accuracy = hybrid_vs_learned[
        "accuracy_difference_vs_learned_trust"
    ]
    hybrid_learned_accuracy_interval = hybrid_vs_learned[
        "participant_cluster_bootstrap_95_percentile_intervals"
    ]["accuracy_difference_95_percentile_interval"]

    rows = [
        [
            "Learned - reported: log loss",
            format_number(learned_log_loss),
            f"[{format_number(learned_log_loss_interval[0])}, "
            f"{format_number(learned_log_loss_interval[1])}]",
        ],
        [
            "Learned - reported: accuracy",
            format_number(learned_accuracy),
            f"[{format_number(learned_accuracy_interval[0])}, "
            f"{format_number(learned_accuracy_interval[1])}]",
        ],
        [
            "Hybrid - reported: log loss",
            format_number(hybrid_log_loss),
            f"[{format_number(hybrid_log_loss_interval[0])}, "
            f"{format_number(hybrid_log_loss_interval[1])}]",
        ],
        [
            "Hybrid - reported: accuracy",
            format_number(hybrid_accuracy),
            f"[{format_number(hybrid_accuracy_interval[0])}, "
            f"{format_number(hybrid_accuracy_interval[1])}]",
        ],
        [
            "Hybrid - learned: log loss",
            format_number(hybrid_learned_log_loss),
            f"[{format_number(hybrid_learned_log_loss_interval[0])}, "
            f"{format_number(hybrid_learned_log_loss_interval[1])}]",
        ],
        [
            "Hybrid - learned: accuracy",
            format_number(hybrid_learned_accuracy),
            f"[{format_number(hybrid_learned_accuracy_interval[0])}, "
            f"{format_number(hybrid_learned_accuracy_interval[1])}]",
        ],
    ]
    return headers, rows


def svg_escape(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def write_svg(path: Path, width: int, height: int, elements: list[str]) -> None:
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        "<defs>",
        '<pattern id="diagonalHatch" width="8" height="8" '
        'patternUnits="userSpaceOnUse">',
        '<rect width="8" height="8" fill="white"/>',
        '<path d="M-2,2 L2,-2 M0,8 L8,0 M6,10 L10,6" '
        'stroke="black" stroke-width="1.5"/>',
        "</pattern>",
        "</defs>",
        '<style>',
        "text { font-family: 'Times New Roman', Times, serif; fill: #000000; }",
        ".axis { font-size: 12px; }",
        ".label { font-size: 13px; }",
        ".legend { font-size: 12px; }",
        "</style>",
        *elements,
        "</svg>",
    ]
    path.write_text("\n".join(svg), encoding="utf-8")


def grouped_bar_figure(
    estimates: dict,
    output_path: Path,
) -> None:
    cross_validation = estimates["cross_validation"]
    model_results = [
        ("Reported confidence", cross_validation["reported_confidence"]),
        ("Learned trust", cross_validation["learned_trust"]),
        ("Hybrid", cross_validation["hybrid"]),
    ]
    width, height = 780, 430
    chart_left, chart_top = 90, 70
    chart_width, chart_height = 620, 280
    elements = []

    metrics = ("accuracy", "log_loss")
    model_colors = ["#000000", "#ffffff", "url(#diagonalHatch)"]
    metric_width = chart_width / 2
    group_width = metric_width * 0.72
    bar_width = group_width / len(model_results)

    for metric_index, metric in enumerate(metrics):
        center = chart_left + metric_index * metric_width + metric_width / 2
        elements.append(
            f'<text x="{center:.1f}" y="50" text-anchor="middle" class="label">'
            f"{'Accuracy' if metric == 'accuracy' else 'Log loss'}</text>"
        )

        if metric == "accuracy":
            minimum, maximum = 0.5, 0.7
        else:
            minimum, maximum = 0.64, 0.72

        for model_index, (label, model) in enumerate(model_results):
            value = float(model[metric])
            bar_height = (
                (value - minimum) / (maximum - minimum)
            ) * chart_height
            x = (
                chart_left
                + metric_index * metric_width
                + (metric_width - group_width) / 2
                + model_index * bar_width
            )
            y = chart_top + chart_height - bar_height
            elements.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" '
                f'width="{bar_width - 8:.1f}" height="{bar_height:.1f}" '
                f'fill="{model_colors[model_index]}" stroke="#000000" '
                'stroke-width="1"/>'
            )
            elements.append(
                f'<text x="{x + (bar_width - 8) / 2:.1f}" y="{y - 7:.1f}" '
                f'text-anchor="middle" class="axis">{value:.3f}</text>'
            )

        axis_x = chart_left + metric_index * metric_width
        for tick in range(5):
            tick_value = minimum + (maximum - minimum) * tick / 4
            y = chart_top + chart_height * (1 - tick / 4)
            elements.append(
                f'<line x1="{axis_x}" y1="{y:.1f}" '
                f'x2="{axis_x + metric_width * 0.9:.1f}" y2="{y:.1f}" '
                'stroke="#b0b0b0" stroke-width="1"/>'
            )
            elements.append(
                f'<text x="{axis_x - 7:.1f}" y="{y + 4:.1f}" '
                f'text-anchor="end" class="axis">{tick_value:.3f}</text>'
            )

    legend_y = chart_top + chart_height + 38
    for model_index, (label, _) in enumerate(model_results):
        x = chart_left + model_index * 210
        elements.append(
            f'<rect x="{x}" y="{legend_y - 12}" width="14" height="14" '
            f'fill="{model_colors[model_index]}" stroke="#000000" '
            'stroke-width="1"/>'
        )
        elements.append(
            f'<text x="{x + 22}" y="{legend_y}" class="legend">'
            f"{svg_escape(label)}</text>"
        )
    write_svg(output_path, width, height, elements)


def cv_fold_figure(estimates: dict, output_path: Path) -> None:
    folds = estimates["cross_validation"]["fold_results"]
    width, height = 780, 470
    chart_left, chart_top = 70, 70
    chart_width, chart_height = 660, 310
    elements = []

    model_specs = [
        ("reported_confidence", "Reported confidence", "#000000", ""),
        ("learned_trust", "Learned trust", "#000000", "8 5"),
        ("hybrid", "Hybrid", "#000000", "2 4"),
    ]
    for key, label, color, dash_pattern in model_specs:
        values = [float(fold[key]["accuracy"]) for fold in folds]
        minimum, maximum = 0.49, 0.66
        step = chart_width / len(values)
        points = []
        for fold_index, value in enumerate(values):
            x = chart_left + step * (fold_index + 0.5)
            y = chart_top + chart_height * (1 - (value - minimum) / (maximum - minimum))
            points.append(f"{x:.1f},{y:.1f}")
            elements.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" '
                f'fill="{color}"/>'
            )
        elements.append(
            f'<polyline points="{" ".join(points)}" fill="none" '
            f'stroke="{color}" stroke-width="2.5"'
            f'{f" stroke-dasharray=\"{dash_pattern}\"" if dash_pattern else ""}/>'
        )

    for fold_index, fold in enumerate(folds):
        x = chart_left + chart_width * (fold_index + 0.5) / len(folds)
        elements.append(
            f'<text x="{x:.1f}" y="{chart_top + chart_height + 24:.1f}" '
            f'text-anchor="middle" class="axis">Fold {fold["fold"]}</text>'
        )
    for tick in range(5):
        value = 0.49 + (0.66 - 0.49) * tick / 4
        y = chart_top + chart_height * (1 - (value - 0.49) / (0.66 - 0.49))
        elements.append(
            f'<line x1="{chart_left}" y1="{y:.1f}" '
            f'x2="{chart_left + chart_width}" y2="{y:.1f}" '
            'stroke="#b0b0b0" stroke-width="1"/>'
        )
        elements.append(
            f'<text x="{chart_left - 8}" y="{y + 4:.1f}" '
            f'text-anchor="end" class="axis">{value:.2f}</text>'
        )

    legend_y = chart_top + chart_height + 55
    for index, (_, label, color, dash_pattern) in enumerate(model_specs):
        x = chart_left + index * 220
        elements.append(
            f'<line x1="{x}" y1="{legend_y - 4}" x2="{x + 22}" '
            f'y2="{legend_y - 4}" stroke="{color}" stroke-width="3"'
            f'{f" stroke-dasharray=\"{dash_pattern}\"" if dash_pattern else ""}/>'
        )
        elements.append(
            f'<text x="{x + 30}" y="{legend_y}" class="legend">'
            f"{svg_escape(label)}</text>"
        )
    write_svg(output_path, width, height, elements)


def bootstrap_interval_figure(estimates: dict, output_path: Path) -> None:
    cross_validation = estimates["cross_validation"]
    comparisons = [
        (
            "Learned - reported",
            cross_validation["comparison"],
            "log_loss_improvement_over_reported_confidence",
            "accuracy_difference_vs_reported_confidence",
        ),
        (
            "Hybrid - reported",
            cross_validation["hybrid_comparison"],
            "log_loss_improvement_over_reported_confidence",
            "accuracy_difference_vs_reported_confidence",
        ),
        (
            "Hybrid - learned",
            cross_validation["hybrid_vs_learned_comparison"],
            "log_loss_improvement_over_learned_trust",
            "accuracy_difference_vs_learned_trust",
        ),
    ]
    width, height = 980, 500
    plot_left, plot_width = 330, 400
    interval_text_x = 755
    elements = [
        '<text x="30" y="28" class="label">'
        "95% participant-cluster bootstrap intervals "
        "(positive favors the first model)</text>",
    ]

    metrics = (
        (
            "Log loss improvement",
            "log_loss_improvement_95_percentile_interval",
            0,
            (-0.01, 0.01),
        ),
        (
            "Accuracy difference",
            "accuracy_difference_95_percentile_interval",
            1,
            (-0.025, 0.025),
        ),
    )
    for metric_index, (
        metric_label,
        interval_key,
        point_index,
        scale,
    ) in enumerate(metrics):
        section_top = 65 + metric_index * 205
        elements.append(
            f'<text x="30" y="{section_top}" class="label">'
            f"{svg_escape(metric_label)}</text>"
        )
        minimum, maximum = scale
        zero_x = plot_left + plot_width * (0 - minimum) / (maximum - minimum)
        elements.append(
            f'<line x1="{zero_x:.1f}" y1="{section_top + 15}" '
            f'x2="{zero_x:.1f}" y2="{section_top + 155}" '
            'stroke="#666666" stroke-width="1.5"/>'
        )
        for comparison_index, (
            comparison_label,
            comparison,
            log_loss_key,
            accuracy_key,
        ) in enumerate(comparisons):
            bootstrap = comparison[
                "participant_cluster_bootstrap_95_percentile_intervals"
            ]
            interval = bootstrap[interval_key]
            point = comparison[
                log_loss_key if point_index == 0 else accuracy_key
            ]
            y = section_top + 40 + comparison_index * 42
            x1 = plot_left + (interval[0] - minimum) / (maximum - minimum) * plot_width
            x2 = plot_left + (interval[1] - minimum) / (maximum - minimum) * plot_width
            point_x = plot_left + (point - minimum) / (maximum - minimum) * plot_width
            elements.append(
                f'<text x="30" y="{y + 5}" class="axis">'
                f"{svg_escape(comparison_label)}</text>"
            )
            elements.append(
                f'<line x1="{x1:.1f}" y1="{y}" x2="{x2:.1f}" y2="{y}" '
                'stroke="#000000" stroke-width="5"/>'
            )
            elements.append(
                f'<circle cx="{point_x:.1f}" cy="{y}" r="6" '
                'fill="white" stroke="#000000" stroke-width="2"/>'
            )
            elements.append(
                f'<text x="{interval_text_x}" y="{y + 5}" class="axis">'
                f"[{interval[0]:.4f}, {interval[1]:.4f}]</text>"
            )
        for tick in (minimum, 0, maximum):
            x = plot_left + (tick - minimum) / (maximum - minimum) * plot_width
            elements.append(
                f'<text x="{x:.1f}" y="{section_top + 175}" '
                'text-anchor="middle" class="axis">'
                f"{tick:.3f}</text>"
            )
    write_svg(output_path, width, height, elements)


def main() -> None:
    if not ESTIMATES_FILE.exists():
        raise FileNotFoundError(
            f"Run model.py first to create {ESTIMATES_FILE.name}"
        )
    estimates = load_estimates()
    FIGURES_DIRECTORY.mkdir(parents=True, exist_ok=True)
    TABLES_DIRECTORY.mkdir(parents=True, exist_ok=True)

    table_definitions = [
        ("holdout_metrics", *holdout_table(estimates)),
        ("cross_validation_metrics", *cross_validation_table(estimates)),
        ("coefficients", *coefficient_table(estimates)),
        ("fold_metrics", *fold_table(estimates)),
        ("bootstrap_comparisons", *bootstrap_table(estimates)),
    ]
    for name, headers, rows in table_definitions:
        write_markdown_table(
            TABLES_DIRECTORY / f"{name}.md", headers, rows
        )
        write_csv_table(
            TABLES_DIRECTORY / f"{name}.csv", headers, rows
        )

    grouped_bar_figure(estimates, FIGURES_DIRECTORY / "model_comparison.svg")
    cv_fold_figure(estimates, FIGURES_DIRECTORY / "cross_validation_accuracy.svg")
    bootstrap_interval_figure(
        estimates, FIGURES_DIRECTORY / "hybrid_bootstrap_intervals.svg"
    )
    print(f"Wrote tables to {TABLES_DIRECTORY}")
    print(f"Wrote figures to {FIGURES_DIRECTORY}")


if __name__ == "__main__":
    main()