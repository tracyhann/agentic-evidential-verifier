from __future__ import annotations

import csv
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/agentic_ev_matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agentic_ev.fusion import FUSION_METHODS
from agentic_ev.metrics import brier_score, ece_score


def emit_required_plots(
    rows: List[Dict[str, object]],
    output_dir: str | Path,
    methods: Sequence[str] = FUSION_METHODS,
    bootstrap_samples: int = 200,
    seed: int = 20260625,
) -> List[Path]:
    plot_dir = Path(output_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    written = []
    written.append(
        _line_plot(
            rows,
            plot_dir / "duplicate_count_vs_concentration",
            methods,
            filter_fn=lambda row: row["perturbation_family"]
            in {
                "clean_single",
                "duplicate_x2",
                "duplicate_x5",
                "duplicate_x10",
                "clean_trace",
                "duplicate_tool_result_x2",
                "duplicate_tool_result_x5",
                "duplicate_tool_result_x10",
            },
            x_key="duplicate_count",
            y_key="concentration",
            y_label="Dirichlet concentration",
            title="Duplicate Count vs Concentration",
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
    )
    written.append(
        _line_plot(
            rows,
            plot_dir / "duplicate_count_vs_support_probability",
            methods,
            filter_fn=lambda row: row["perturbation_family"]
            in {
                "clean_single",
                "duplicate_x2",
                "duplicate_x5",
                "duplicate_x10",
                "clean_trace",
                "duplicate_tool_result_x2",
                "duplicate_tool_result_x5",
                "duplicate_tool_result_x10",
            },
            x_key="duplicate_count",
            y_key="support_probability",
            y_label="Support probability",
            title="Duplicate Count vs Support Probability",
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
    )
    written.append(
        _line_plot(
            rows,
            plot_dir / "independent_evidence_count_vs_concentration",
            methods,
            filter_fn=lambda row: row["perturbation_family"]
            in {"clean_single", "independent_support", "clean_trace", "independent_tool_support"},
            x_key="independent_evidence_count",
            y_key="concentration",
            y_label="Dirichlet concentration",
            title="Independent Evidence Count vs Concentration",
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
    )
    written.append(
        _rare_refute_plot(
            rows,
            plot_dir / "duplicate_support_plus_rare_refute",
            methods,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
    )
    written.append(_calibration_plot(rows, plot_dir / "calibration_by_perturbation", methods))
    return [path for pair in written for path in pair]


def _line_plot(
    rows: List[Dict[str, object]],
    output_stem: Path,
    methods: Sequence[str],
    *,
    filter_fn: Callable[[Dict[str, object]], bool],
    x_key: str,
    y_key: str,
    y_label: str,
    title: str,
    bootstrap_samples: int,
    seed: int,
) -> List[Path]:
    aggregate = _aggregate_rows(
        [row for row in rows if filter_fn(row)],
        methods,
        x_key=x_key,
        y_key=y_key,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    csv_path = output_stem.with_suffix(".csv")
    _write_aggregate_csv(csv_path, aggregate)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for method in methods:
        method_rows = sorted(
            [row for row in aggregate if row["method"] == method],
            key=lambda row: float(row["x_value"]),
        )
        if not method_rows:
            continue
        xs = [float(row["x_value"]) for row in method_rows]
        means = [float(row["mean"]) for row in method_rows]
        lows = [float(row["ci_low"]) for row in method_rows]
        highs = [float(row["ci_high"]) for row in method_rows]
        ax.plot(xs, means, marker="o", label=method)
        ax.fill_between(xs, lows, highs, alpha=0.12)
    ax.set_title(title)
    ax.set_xlabel(x_key.replace("_", " "))
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    png_path = output_stem.with_suffix(".png")
    fig.savefig(png_path, dpi=160)
    plt.close(fig)
    return [png_path, csv_path]


def _rare_refute_plot(
    rows: List[Dict[str, object]],
    output_stem: Path,
    methods: Sequence[str],
    *,
    bootstrap_samples: int,
    seed: int,
) -> List[Path]:
    source_rows = [
        row
        for row in rows
        if row["perturbation_family"]
        in {"duplicate_support_plus_rare_refute", "duplicate_success_plus_validator_failure"}
    ]
    aggregate: List[Dict[str, object]] = []
    for y_key in ("refute_probability", "conflict_probability"):
        metric_rows = _aggregate_rows(
            source_rows,
            methods,
            x_key="duplicate_support_count",
            y_key=y_key,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
        for row in metric_rows:
            row["metric"] = y_key
            aggregate.append(row)
    csv_path = output_stem.with_suffix(".csv")
    _write_aggregate_csv(csv_path, aggregate)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for axis, metric in zip(axes, ("refute_probability", "conflict_probability")):
        for method in methods:
            method_rows = sorted(
                [
                    row
                    for row in aggregate
                    if row["method"] == method and row["metric"] == metric
                ],
                key=lambda row: float(row["x_value"]),
            )
            if not method_rows:
                continue
            axis.plot(
                [float(row["x_value"]) for row in method_rows],
                [float(row["mean"]) for row in method_rows],
                marker="o",
                label=method,
            )
        axis.set_title(metric.replace("_", " ").title())
        axis.set_xlabel("duplicate support count")
        axis.grid(True, alpha=0.25)
    axes[0].set_ylabel("Probability")
    axes[1].legend(fontsize=7)
    fig.suptitle("Duplicate Support Plus Rare Refute")
    fig.tight_layout()
    png_path = output_stem.with_suffix(".png")
    fig.savefig(png_path, dpi=160)
    plt.close(fig)
    return [png_path, csv_path]


def _calibration_plot(
    rows: List[Dict[str, object]], output_stem: Path, methods: Sequence[str]
) -> List[Path]:
    aggregate: List[Dict[str, object]] = []
    families = sorted({str(row["perturbation_family"]) for row in rows})
    for method in methods:
        for family in families:
            group = [
                row
                for row in rows
                if row["method"] == method and row["perturbation_family"] == family
            ]
            if not group:
                continue
            aggregate.append(
                {
                    "method": method,
                    "x_value": family,
                    "metric": "ece",
                    "mean": ece_score(group),
                    "ci_low": ece_score(group),
                    "ci_high": ece_score(group),
                    "n": len(group),
                }
            )
            aggregate.append(
                {
                    "method": method,
                    "x_value": family,
                    "metric": "brier",
                    "mean": brier_score(group),
                    "ci_low": brier_score(group),
                    "ci_high": brier_score(group),
                    "n": len(group),
                }
            )
    csv_path = output_stem.with_suffix(".csv")
    _write_aggregate_csv(csv_path, aggregate)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    x_positions = list(range(len(families)))
    width = 0.8 / max(1, len(methods))
    for axis, metric in zip(axes, ("ece", "brier")):
        for method_index, method in enumerate(methods):
            values_by_family = {
                str(row["x_value"]): float(row["mean"])
                for row in aggregate
                if row["method"] == method and row["metric"] == metric
            }
            offsets = [
                position - 0.4 + width / 2 + method_index * width
                for position in x_positions
            ]
            axis.bar(
                offsets,
                [values_by_family.get(family, 0.0) for family in families],
                width=width,
                label=method,
            )
        axis.set_ylabel(metric.upper() if metric == "ece" else "Brier")
        axis.grid(True, axis="y", alpha=0.25)
    axes[0].legend(fontsize=7, ncols=2)
    axes[1].set_xticks(x_positions)
    axes[1].set_xticklabels(families, rotation=35, ha="right", fontsize=8)
    fig.suptitle("Calibration by Perturbation")
    fig.tight_layout()
    png_path = output_stem.with_suffix(".png")
    fig.savefig(png_path, dpi=160)
    plt.close(fig)
    return [png_path, csv_path]


def _aggregate_rows(
    rows: List[Dict[str, object]],
    methods: Sequence[str],
    *,
    x_key: str,
    y_key: str,
    bootstrap_samples: int,
    seed: int,
) -> List[Dict[str, object]]:
    grouped: Dict[tuple, List[float]] = defaultdict(list)
    for row in rows:
        if row["method"] not in methods:
            continue
        grouped[(row["method"], row[x_key])].append(float(row[y_key]))

    aggregate = []
    for (method, x_value), values in sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1])):
        mean, low, high = _bootstrap_ci(values, samples=bootstrap_samples, seed=seed)
        aggregate.append(
            {
                "method": method,
                "x_value": x_value,
                "metric": y_key,
                "mean": mean,
                "ci_low": low,
                "ci_high": high,
                "n": len(values),
            }
        )
    return aggregate


def _bootstrap_ci(values: List[float], samples: int, seed: int) -> tuple:
    if not values:
        return 0.0, 0.0, 0.0
    if len(values) == 1 or samples <= 0:
        mean = sum(values) / len(values)
        return mean, mean, mean
    rng = random.Random(seed)
    means = []
    for _ in range(samples):
        draw = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(draw) / len(draw))
    means.sort()
    low = means[int(0.025 * (len(means) - 1))]
    high = means[int(0.975 * (len(means) - 1))]
    return sum(values) / len(values), low, high


def _write_aggregate_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["method", "x_value", "metric", "mean", "ci_low", "ci_high", "n"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})
