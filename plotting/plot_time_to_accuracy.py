#!/usr/bin/env python3
"""Combine simulated convergence and measured step time into TTA curves."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D


NUMBER_PATTERN = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
STEP_PATTERN = re.compile(r"\bstep\s+(\d+)\s*:", re.IGNORECASE)
METRIC_PATTERNS = {
    "perplexity": re.compile(rf"\bperplexity:\s*({NUMBER_PATTERN})", re.IGNORECASE),
    "accuracy": re.compile(rf"\bacc:\s*({NUMBER_PATTERN})", re.IGNORECASE),
    "eval_loss": re.compile(rf"\beval_loss:\s*({NUMBER_PATTERN})", re.IGNORECASE),
    "train_loss": re.compile(rf"\btrain_loss:\s*({NUMBER_PATTERN})", re.IGNORECASE),
}
SECONDS_PER_STEP_PATTERN = re.compile(
    rf"\bavg_seconds_per_step\s*[:=]?\s*({NUMBER_PATTERN})",
    re.IGNORECASE,
)
LEGACY_SECONDS_PER_STEP_PATTERN = re.compile(
    rf"\bAverage\s+time\s+per\s+step\s*=\s*({NUMBER_PATTERN})",
    re.IGNORECASE,
)
STEPS_PER_SECOND_PATTERN = re.compile(
    rf"\b(?:steps_per_second|steps/s)\s*[:=]\s*({NUMBER_PATTERN})",
    re.IGNORECASE,
)

COLOR_DICT = {
    "yellow": "#f6e205",
    "green": "#41de22",
    "purple": "#8A2BE2",
    "blue": "#007FFF",
    "orange": "#ED7014",
    "gray": "#7f7f7f",
    "red": "#eb3223",
    "black": "#000000",
    "brown": "#964b00",
}


@dataclass(frozen=True)
class MethodStyle:
    color: str
    marker: str


# These mappings preserve the series order used by plot_accuracy7.py:
# BF16, DynamiQ, MXFP8, OmniReduce, FP4, FP6, THC, and the spare red series.
METHOD_STYLES = {
    "bf16": MethodStyle(COLOR_DICT["blue"], "o"),
    "dynamiq": MethodStyle(COLOR_DICT["orange"], "^"),
    "mxfp8": MethodStyle(COLOR_DICT["green"], "s"),
    "omnireduce": MethodStyle(COLOR_DICT["black"], "v"),
    "fp4": MethodStyle(COLOR_DICT["yellow"], "X"),
    "fp6": MethodStyle(COLOR_DICT["purple"], "D"),
    "thc": MethodStyle(COLOR_DICT["brown"], "*"),
    "extra": MethodStyle(COLOR_DICT["red"], "p"),
}

TIME_UNIT_DIVISORS = {
    "seconds": 1.0,
    "minutes": 60.0,
    "hours": 3600.0,
}
TIME_UNIT_LABELS = {
    "seconds": "Time (s)",
    "minutes": "Time (min)",
    "hours": "Time (h)",
}
DEFAULT_METRIC_LABELS = {
    "perplexity": "Perplexity",
    "accuracy": "Accuracy (%)",
    "eval_loss": "Evaluation loss",
    "train_loss": "Training loss",
}


@dataclass
class MethodSeries:
    method_id: str
    label: str
    style_key: str
    style: MethodStyle
    simulation_path: Path
    testbed_path: Path
    timing_samples: list[float]
    seconds_per_round: float
    steps: np.ndarray
    metric_values: np.ndarray
    times_seconds: np.ndarray
    times_display: np.ndarray
    target_crossing: dict[str, float] | None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot time-to-accuracy curves by combining simulations_llm convergence "
            "logs with testbed_evaluation seconds-per-step measurements."
        )
    )
    parser.add_argument(
        "manifest",
        type=Path,
        help="JSON manifest describing the methods and inputs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override the manifest output_dir.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Parse and validate every input without writing plot files.",
    )
    return parser


def load_manifest(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest does not exist: {path}")
    with path.open() as input_file:
        manifest = json.load(input_file)
    if not isinstance(manifest, dict):
        raise ValueError("The manifest root must be a JSON object.")
    return manifest


def resolve_path(raw_path: object, base_dir: Path, field_name: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"{field_name} must be a non-empty path string.")
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def resolve_results_file(path: Path, field_name: str) -> Path:
    if path.is_file():
        return path
    if not path.exists():
        raise FileNotFoundError(f"{field_name} does not exist: {path}")
    if not path.is_dir():
        raise ValueError(f"{field_name} is neither a file nor directory: {path}")

    direct_candidates = (path / "output" / "results.txt", path / "results.txt")
    for candidate in direct_candidates:
        if candidate.is_file():
            return candidate

    candidates = sorted(candidate for candidate in path.rglob("results.txt") if candidate.is_file())
    if not candidates:
        raise FileNotFoundError(f"No results.txt found below {field_name}: {path}")
    if len(candidates) > 1:
        candidate_list = "\n  ".join(str(candidate) for candidate in candidates)
        raise ValueError(
            f"{field_name} is ambiguous; point to one method directory or file. "
            f"Candidates:\n  {candidate_list}"
        )
    return candidates[0]


def infer_style_key(method_id: str, label: str) -> str:
    normalized = f"{method_id} {label}".lower()
    if "bf16" in normalized:
        return "bf16"
    if "dynamiq" in normalized or "mee_downsampling" in normalized or "ours" in normalized:
        return "dynamiq"
    if "mxfp8" in normalized or "mx_fp8" in normalized:
        return "mxfp8"
    if "omnireduce" in normalized or re.search(r"\bor\b", normalized):
        return "omnireduce"
    if "mxfp4" in normalized or "fp4" in normalized:
        return "fp4"
    if "mxfp6" in normalized or "fp6" in normalized:
        return "fp6"
    if "thc" in normalized:
        return "thc"
    raise ValueError(
        f"Cannot infer a stable style for method '{method_id}'. Set style_key to one of: "
        + ", ".join(METHOD_STYLES)
    )


def resolve_style(method_config: dict[str, object]) -> tuple[str, MethodStyle]:
    method_id = method_config.get("id")
    label = method_config.get("label", method_id)
    if not isinstance(method_id, str) or not method_id:
        raise ValueError("Every method requires a non-empty string id.")
    if not isinstance(label, str) or not label:
        raise ValueError(f"Method '{method_id}' requires a non-empty label.")

    style_key = method_config.get("style_key")
    if style_key is None:
        style_key = infer_style_key(method_id, label)
    if not isinstance(style_key, str) or style_key not in METHOD_STYLES:
        raise ValueError(
            f"Method '{method_id}' has unsupported style_key '{style_key}'. "
            f"Choose one of: {', '.join(METHOD_STYLES)}"
        )
    return style_key, METHOD_STYLES[style_key]


def parse_simulation_curve(path: Path, requested_metric: str) -> tuple[str, np.ndarray, np.ndarray]:
    if requested_metric != "auto" and requested_metric not in METRIC_PATTERNS:
        raise ValueError(
            f"Unsupported metric '{requested_metric}'. Choose auto or one of: "
            + ", ".join(METRIC_PATTERNS)
        )

    metric_order = (
        list(METRIC_PATTERNS)
        if requested_metric == "auto"
        else [requested_metric]
    )
    points_by_metric: dict[str, dict[int, float]] = {
        metric: {} for metric in metric_order
    }

    with path.open(errors="replace") as input_file:
        for line in input_file:
            if line.lstrip().lower().startswith("step updates:"):
                continue
            step_match = STEP_PATTERN.search(line)
            if step_match is None:
                continue
            step = int(step_match.group(1))
            for metric in metric_order:
                value_match = METRIC_PATTERNS[metric].search(line)
                if value_match is None:
                    continue
                value = float(value_match.group(1))
                if math.isfinite(value):
                    points_by_metric[metric][step] = value
                break

    populated = [metric for metric in metric_order if points_by_metric[metric]]
    if not populated:
        raise ValueError(
            f"No '{requested_metric}' convergence points found in simulation result: {path}"
        )
    metric = populated[0]
    ordered_points = sorted(points_by_metric[metric].items())
    steps = np.asarray([point[0] for point in ordered_points], dtype=np.int64)
    values = np.asarray([point[1] for point in ordered_points], dtype=np.float64)
    return metric, steps, values


def reduce_timing_samples(samples: list[float], reduction: str) -> float:
    if not samples:
        raise ValueError("No positive finite timing samples were provided.")
    if reduction == "last":
        return samples[-1]
    if reduction == "mean":
        return float(np.mean(samples))
    if reduction == "median":
        return float(np.median(samples))
    raise ValueError("timing_reduction must be one of: last, mean, median.")


def parse_testbed_timing(path: Path, reduction: str) -> tuple[list[float], float]:
    text = path.read_text(errors="replace")
    samples = [float(match.group(1)) for match in SECONDS_PER_STEP_PATTERN.finditer(text)]
    if not samples:
        samples = [
            float(match.group(1))
            for match in LEGACY_SECONDS_PER_STEP_PATTERN.finditer(text)
        ]
    if not samples:
        throughputs = [
            float(match.group(1))
            for match in STEPS_PER_SECOND_PATTERN.finditer(text)
        ]
        samples = [1.0 / throughput for throughput in throughputs if throughput > 0.0]

    samples = [sample for sample in samples if math.isfinite(sample) and sample > 0.0]
    if not samples:
        raise ValueError(
            "No avg_seconds_per_step, legacy average-step-time, or steps-per-second "
            f"measurement found in testbed result: {path}"
        )
    return samples, reduce_timing_samples(samples, reduction)


def smooth_curve(
    steps: np.ndarray,
    values: np.ndarray,
    window: int,
) -> tuple[np.ndarray, np.ndarray]:
    if window <= 0:
        raise ValueError("smoothing_window must be positive.")
    if window == 1:
        return steps, values
    if window > values.size:
        raise ValueError(
            f"smoothing_window={window} exceeds the {values.size} convergence points."
        )
    kernel = np.full(window, 1.0 / window, dtype=np.float64)
    return steps[window - 1 :], np.convolve(values, kernel, mode="valid")


def parse_target(manifest: dict[str, object], metric: str) -> dict[str, object] | None:
    target = manifest.get("target")
    if target is None:
        return None
    if not isinstance(target, dict):
        raise ValueError("target must be a JSON object with value and direction.")
    value = target.get("value")
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError("target.value must be a finite number in plotted metric units.")
    default_direction = "at_least" if metric == "accuracy" else "at_most"
    direction = target.get("direction", default_direction)
    if direction not in {"at_least", "at_most"}:
        raise ValueError("target.direction must be at_least or at_most.")
    label = target.get("label", f"Target: {value:g}")
    if not isinstance(label, str):
        raise ValueError("target.label must be a string.")
    return {"value": float(value), "direction": direction, "label": label}


def find_target_crossing(
    steps: np.ndarray,
    values: np.ndarray,
    seconds_per_round: float,
    target: dict[str, object] | None,
) -> dict[str, float] | None:
    if target is None:
        return None
    target_value = float(target["value"])
    if target["direction"] == "at_least":
        matches = np.flatnonzero(values >= target_value)
    else:
        matches = np.flatnonzero(values <= target_value)
    if matches.size == 0:
        return None
    index = int(matches[0])
    time_seconds = float(steps[index]) * seconds_per_round
    return {
        "step": int(steps[index]),
        "metric_value": float(values[index]),
        "time_seconds": time_seconds,
        "time_minutes": time_seconds / 60.0,
        "time_hours": time_seconds / 3600.0,
    }


def get_number(config: dict[str, object], key: str, default: float) -> float:
    value = config.get(key, default)
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"plot.{key} must be a finite number.")
    return float(value)


def get_positive_int(config: dict[str, object], key: str, default: int) -> int:
    value = config.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"plot.{key} must be a positive integer.")
    return value


def configure_plotting(plot_config: dict[str, object]) -> FontProperties:
    font_family = plot_config.get("font_family", "Nimbus Roman")
    if not isinstance(font_family, str) or not font_family:
        raise ValueError("plot.font_family must be a non-empty string.")
    base_font_size = get_number(plot_config, "font_size", 75.0)
    rcParams.update(
        {
            "font.family": font_family,
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "font.size": base_font_size,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return FontProperties(
        family=font_family,
        weight="bold",
        size=get_number(plot_config, "legend_font_size", 42.0),
    )


def parse_optional_pair(config: dict[str, object], key: str) -> tuple[float, float] | None:
    value = config.get(key)
    if value is None:
        return None
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(isinstance(item, (int, float)) for item in value)
    ):
        raise ValueError(f"plot.{key} must be [minimum, maximum].")
    pair = (float(value[0]), float(value[1]))
    if not all(math.isfinite(item) for item in pair) or pair[0] >= pair[1]:
        raise ValueError(f"plot.{key} must contain increasing finite values.")
    return pair


def parse_optional_ticks(config: dict[str, object], key: str) -> list[float] | None:
    value = config.get(key)
    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(item, (int, float)) for item in value):
        raise ValueError(f"plot.{key} must be a list of numbers.")
    ticks = [float(item) for item in value]
    if not all(math.isfinite(item) for item in ticks):
        raise ValueError(f"plot.{key} must contain only finite values.")
    return ticks


def load_method_series(
    manifest: dict[str, object],
    manifest_dir: Path,
) -> tuple[str, float, str, dict[str, object] | None, list[MethodSeries]]:
    methods = manifest.get("methods")
    if not isinstance(methods, list) or not methods:
        raise ValueError("The manifest requires a non-empty methods list.")

    requested_metric = manifest.get("metric", "auto")
    if not isinstance(requested_metric, str):
        raise ValueError("metric must be a string.")
    time_unit = manifest.get("time_unit", "hours")
    if not isinstance(time_unit, str) or time_unit not in TIME_UNIT_DIVISORS:
        raise ValueError("time_unit must be seconds, minutes, or hours.")
    timing_reduction = manifest.get("timing_reduction", "last")
    if (
        not isinstance(timing_reduction, str)
        or timing_reduction not in {"last", "mean", "median"}
    ):
        raise ValueError("timing_reduction must be last, mean, or median.")
    smoothing_window = manifest.get("smoothing_window", 1)
    if not isinstance(smoothing_window, int) or isinstance(smoothing_window, bool):
        raise ValueError("smoothing_window must be an integer.")

    parsed_inputs: list[
        tuple[
            dict[str, object],
            str,
            Path,
            Path,
            np.ndarray,
            np.ndarray,
            list[float],
            float,
        ]
    ] = []
    detected_metrics: set[str] = set()
    method_ids: set[str] = set()

    for index, method_config in enumerate(methods):
        if not isinstance(method_config, dict):
            raise ValueError(f"methods[{index}] must be a JSON object.")
        method_id = method_config.get("id")
        if not isinstance(method_id, str) or not method_id:
            raise ValueError(f"methods[{index}] requires a non-empty id.")
        if method_id in method_ids:
            raise ValueError(f"Duplicate method id: {method_id}")
        method_ids.add(method_id)

        simulation_address = resolve_path(
            method_config.get("simulation_result"),
            manifest_dir,
            f"methods[{index}].simulation_result",
        )
        testbed_address = resolve_path(
            method_config.get("testbed_result"),
            manifest_dir,
            f"methods[{index}].testbed_result",
        )
        simulation_path = resolve_results_file(
            simulation_address,
            f"methods[{index}].simulation_result",
        )
        testbed_path = resolve_results_file(
            testbed_address,
            f"methods[{index}].testbed_result",
        )
        metric, steps, values = parse_simulation_curve(simulation_path, requested_metric)
        detected_metrics.add(metric)
        method_reduction = method_config.get("timing_reduction", timing_reduction)
        if (
            not isinstance(method_reduction, str)
            or method_reduction not in {"last", "mean", "median"}
        ):
            raise ValueError(
                f"Method '{method_id}' timing_reduction must be last, mean, or median."
            )
        timing_samples, seconds_per_round = parse_testbed_timing(
            testbed_path,
            method_reduction,
        )
        parsed_inputs.append(
            (
                method_config,
                metric,
                simulation_path,
                testbed_path,
                steps,
                values,
                timing_samples,
                seconds_per_round,
            )
        )

    if len(detected_metrics) != 1:
        raise ValueError(
            "Every method in one figure must use the same convergence metric; found: "
            + ", ".join(sorted(detected_metrics))
        )
    metric = next(iter(detected_metrics))
    metric_scale_config = manifest.get("metric_scale")
    if metric_scale_config is None:
        metric_scale = 100.0 if metric == "accuracy" else 1.0
    elif (
        isinstance(metric_scale_config, (int, float))
        and not isinstance(metric_scale_config, bool)
        and math.isfinite(float(metric_scale_config))
    ):
        metric_scale = float(metric_scale_config)
    else:
        raise ValueError("metric_scale must be a finite number.")
    target = parse_target(manifest, metric)
    time_divisor = TIME_UNIT_DIVISORS[time_unit]

    series: list[MethodSeries] = []
    for (
        method_config,
        _,
        simulation_path,
        testbed_path,
        raw_steps,
        raw_values,
        timing_samples,
        seconds_per_round,
    ) in parsed_inputs:
        method_id = str(method_config["id"])
        label = method_config.get("label", method_id)
        if not isinstance(label, str) or not label:
            raise ValueError(f"Method '{method_id}' requires a non-empty label.")
        style_key, style = resolve_style(method_config)
        steps, values = smooth_curve(
            raw_steps,
            raw_values * metric_scale,
            smoothing_window,
        )
        times_seconds = steps.astype(np.float64) * seconds_per_round
        series.append(
            MethodSeries(
                method_id=method_id,
                label=label,
                style_key=style_key,
                style=style,
                simulation_path=simulation_path,
                testbed_path=testbed_path,
                timing_samples=timing_samples,
                seconds_per_round=seconds_per_round,
                steps=steps,
                metric_values=values,
                times_seconds=times_seconds,
                times_display=times_seconds / time_divisor,
                target_crossing=find_target_crossing(
                    steps,
                    values,
                    seconds_per_round,
                    target,
                ),
            )
        )
    return metric, metric_scale, time_unit, target, series


def plot_series(
    series: list[MethodSeries],
    metric: str,
    time_unit: str,
    target: dict[str, object] | None,
    plot_config: dict[str, object],
    output_dir: Path,
    output_stem: str,
) -> None:
    legend_font = configure_plotting(plot_config)
    figure_size = plot_config.get("figure_size", [20, 11])
    if (
        not isinstance(figure_size, list)
        or len(figure_size) != 2
        or not all(isinstance(item, (int, float)) and item > 0 for item in figure_size)
    ):
        raise ValueError("plot.figure_size must contain two positive numbers.")
    line_width = get_number(plot_config, "line_width", 6.0)
    marker_size = get_number(plot_config, "marker_size", 24.0)
    marker_every = get_positive_int(plot_config, "marker_every", 20)
    spine_width = get_number(plot_config, "spine_width", 2.0)
    grid_width = get_number(plot_config, "grid_width", 1.2)
    dpi = get_positive_int(plot_config, "dpi", 300)
    legend_mode = plot_config.get("legend", "separate")
    if legend_mode not in {"separate", "inside", "both", "none"}:
        raise ValueError("plot.legend must be separate, inside, both, or none.")

    figure, axis = plt.subplots(figsize=(float(figure_size[0]), float(figure_size[1])))
    for method in series:
        axis.plot(
            method.times_display,
            method.metric_values,
            color=method.style.color,
            marker=method.style.marker,
            markersize=marker_size,
            markevery=marker_every,
            linewidth=line_width,
            label=method.label,
        )

    if target is not None:
        axis.axhline(
            y=float(target["value"]),
            color=COLOR_DICT["gray"],
            linestyle="--",
            linewidth=2.0,
            label=str(target["label"]),
        )

    axis.set_xlabel(TIME_UNIT_LABELS[time_unit])
    y_label = plot_config.get("y_label", DEFAULT_METRIC_LABELS[metric])
    if not isinstance(y_label, str):
        raise ValueError("plot.y_label must be a string.")
    axis.set_ylabel(y_label)
    title = plot_config.get("title")
    if title is not None:
        if not isinstance(title, str):
            raise ValueError("plot.title must be a string.")
        axis.set_title(title)

    x_limits = parse_optional_pair(plot_config, "x_limits")
    y_limits = parse_optional_pair(plot_config, "y_limits")
    if x_limits is not None:
        axis.set_xlim(*x_limits)
    if y_limits is not None:
        axis.set_ylim(*y_limits)
    x_ticks = parse_optional_ticks(plot_config, "x_ticks")
    y_ticks = parse_optional_ticks(plot_config, "y_ticks")
    if x_ticks is not None:
        axis.set_xticks(x_ticks)
    if y_ticks is not None:
        axis.set_yticks(y_ticks)

    axis.tick_params(
        axis="both",
        labelsize=get_number(plot_config, "tick_font_size", 75.0),
    )
    for tick_label in axis.get_xticklabels() + axis.get_yticklabels():
        tick_label.set_fontweight("bold")
    for spine in axis.spines.values():
        spine.set_linewidth(spine_width)
    axis.grid(linestyle=":", linewidth=grid_width)

    if legend_mode in {"inside", "both"}:
        axis.legend(
            prop=legend_font,
            ncol=get_positive_int(plot_config, "legend_columns", 4),
            frameon=False,
        )
    figure.tight_layout(pad=2)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / output_stem
    figure.savefig(output_path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)

    if legend_mode in {"separate", "both"}:
        handles = [
            Line2D(
                [0],
                [0],
                label=method.label,
                color=method.style.color,
                marker=method.style.marker,
                markersize=marker_size,
                linewidth=line_width,
            )
            for method in series
        ]
        if target is not None:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    label=str(target["label"]),
                    color=COLOR_DICT["gray"],
                    linestyle="--",
                    linewidth=2.0,
                )
            )
        legend_figure = plt.figure(figsize=(18, 4))
        legend = legend_figure.legend(
            handles=handles,
            labels=[handle.get_label() for handle in handles],
            loc="center",
            ncol=get_positive_int(plot_config, "legend_columns", 4),
            frameon=False,
            prop=legend_font,
            handlelength=2.4,
            columnspacing=1.2,
            handletextpad=0.6,
        )
        for text in legend.get_texts():
            text.set_fontproperties(legend_font)
            text.set_fontweight("bold")
        legend_path = output_dir / f"{output_stem}_legend"
        legend_figure.savefig(
            legend_path.with_suffix(".png"),
            dpi=dpi,
            bbox_inches="tight",
        )
        legend_figure.savefig(legend_path.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(legend_figure)


def write_combined_csv(
    output_path: Path,
    metric: str,
    series: list[MethodSeries],
) -> None:
    fieldnames = [
        "method_id",
        "label",
        "style_key",
        "simulation_result",
        "testbed_result",
        "seconds_per_round",
        "step",
        "time_seconds",
        "time_minutes",
        "time_hours",
        "metric",
        "metric_value",
    ]
    with output_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for method in series:
            for step, time_seconds, metric_value in zip(
                method.steps,
                method.times_seconds,
                method.metric_values,
            ):
                writer.writerow(
                    {
                        "method_id": method.method_id,
                        "label": method.label,
                        "style_key": method.style_key,
                        "simulation_result": method.simulation_path,
                        "testbed_result": method.testbed_path,
                        "seconds_per_round": method.seconds_per_round,
                        "step": int(step),
                        "time_seconds": float(time_seconds),
                        "time_minutes": float(time_seconds) / 60.0,
                        "time_hours": float(time_seconds) / 3600.0,
                        "metric": metric,
                        "metric_value": float(metric_value),
                    }
                )


def write_summary(
    output_path: Path,
    manifest_path: Path,
    metric: str,
    metric_scale: float,
    time_unit: str,
    target: dict[str, object] | None,
    series: list[MethodSeries],
) -> None:
    summary = {
        "manifest": str(manifest_path),
        "metric": metric,
        "metric_scale": metric_scale,
        "time_unit": time_unit,
        "target": target,
        "methods": [
            {
                "id": method.method_id,
                "label": method.label,
                "style_key": method.style_key,
                "color": method.style.color,
                "marker": method.style.marker,
                "simulation_result": str(method.simulation_path),
                "testbed_result": str(method.testbed_path),
                "timing_samples_seconds": method.timing_samples,
                "seconds_per_round": method.seconds_per_round,
                "point_count": int(method.steps.size),
                "target_crossing": method.target_crossing,
            }
            for method in series
        ],
    }
    with output_path.open("w") as output_file:
        json.dump(summary, output_file, indent=2, sort_keys=True)
        output_file.write("\n")


def main() -> None:
    args = build_parser().parse_args()
    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    manifest_dir = manifest_path.parent
    metric, metric_scale, time_unit, target, series = load_method_series(
        manifest,
        manifest_dir,
    )

    print(f"Metric: {metric} (scale={metric_scale:g})")
    for method in series:
        print(
            f"{method.label}: {method.steps.size} points, "
            f"{method.seconds_per_round:.6f} seconds/round, "
            f"style={method.style_key}({method.style.color},{method.style.marker})"
        )
    if args.validate_only:
        print("All manifest inputs validated.")
        return

    raw_output_dir = args.output_dir
    if raw_output_dir is None:
        raw_output_dir = resolve_path(
            manifest.get("output_dir", "time_to_accuracy_results"),
            manifest_dir,
            "output_dir",
        )
    else:
        raw_output_dir = raw_output_dir.resolve()
    output_dir = raw_output_dir
    output_stem = manifest.get("output_stem", "time_to_accuracy")
    if not isinstance(output_stem, str) or not output_stem:
        raise ValueError("output_stem must be a non-empty string.")
    if Path(output_stem).name != output_stem:
        raise ValueError("output_stem must be a filename stem, not a path.")
    if Path(output_stem).suffix:
        raise ValueError("output_stem must not include a filename extension.")
    plot_config = manifest.get("plot", {})
    if not isinstance(plot_config, dict):
        raise ValueError("plot must be a JSON object.")

    plot_series(
        series,
        metric,
        time_unit,
        target,
        plot_config,
        output_dir,
        output_stem,
    )
    write_combined_csv(output_dir / f"{output_stem}.csv", metric, series)
    write_summary(
        output_dir / f"{output_stem}_summary.json",
        manifest_path,
        metric,
        metric_scale,
        time_unit,
        target,
        series,
    )
    print(f"Wrote time-to-accuracy artifacts to {output_dir}")


if __name__ == "__main__":
    main()
