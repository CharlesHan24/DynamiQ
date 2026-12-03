#!/usr/bin/env python3
"""Calculate per-backward-pass and mean vNMSE from simulation error logs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import statistics
import sys
from pathlib import Path


EPSILON = 1e-11  # Same denominator guard as the simulation communication hook.
METRICS = ("l2_error", "l2_norm", "pred_l2_norm")


def read_log(path: Path) -> list[dict]:
    """Read legacy three-column log.txt or the hook's headered TSV.

    The hook sums squared norms across buckets and resets after each backward
    pass. Rows are not cumulative over the whole training run.
    """
    rows = []
    header = None
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            fields = line.split()
            if not rows and header is None and set(METRICS).issubset(fields):
                header = fields
                if len(set(header)) != len(header):
                    raise ValueError(f"{path}:{line_number}: duplicate header fields")
                continue
            try:
                if header is None:
                    if len(fields) != 3:
                        raise ValueError("expected three numbers: l2_error l2_norm pred_l2_norm")
                    data = dict(zip(METRICS, fields))
                else:
                    if len(fields) != len(header):
                        raise ValueError("row length differs from TSV header")
                    data = dict(zip(header, fields))
                values = {key: float(data[key]) for key in METRICS}
                if any(not math.isfinite(value) or value < 0 for value in values.values()):
                    raise ValueError("squared error and norms must be finite and nonnegative")
                vnmse = values["l2_error"] / (values["l2_norm"] + EPSILON)
                if not math.isfinite(vnmse):
                    raise ValueError("vNMSE overflowed")
                rows.append({
                    "record_index": len(rows),
                    "source_line": line_number,
                    "batch_idx": data.get("batch_idx", ""),
                    "aggregation_method": data.get("aggregation_method", ""),
                    **values,
                    "vnmse": vnmse,
                })
            except (ValueError, KeyError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    if not rows:
        raise ValueError(f"{path}: no error measurements; enable --measure_comm_error when generating logs")
    return rows


def summarize(label: str, path: Path, rows: list[dict], total: int) -> dict:
    values = [row["vnmse"] for row in rows]
    return {
        "label": label,
        "source": str(path),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows_available": total,
        "rows_used": len(rows),
        "first_record_index": rows[0]["record_index"],
        "last_record_index": rows[-1]["record_index"],
        "denominator_epsilon": EPSILON,
        "mean_vnmse": statistics.mean(values),
        "stddev_vnmse": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min_vnmse": min(values),
        "max_vnmse": max(values),
        "zero_norm_rows": sum(row["l2_norm"] == 0 for row in rows),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_series(series: list[dict], directory: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for label in dict.fromkeys(row["label"] for row in series):
        rows = [row for row in series if row["label"] == label]
        if not any(row["vnmse"] > 0 for row in rows):
            print(f"{label}: all values are zero; omitted from logarithmic plot (retained in CSV)", file=sys.stderr)
            continue
        # NaNs leave gaps at zero values instead of inventing a positive floor.
        ax.plot([row["record_index"] for row in rows],
                [row["vnmse"] if row["vnmse"] > 0 else math.nan for row in rows],
                label=label, linewidth=0.8, alpha=0.85)
    if ax.lines:
        ax.set_yscale("log")
        ax.legend()
    ax.set(xlabel="Logged backward-pass index (zero-based)", ylabel="vNMSE", title=title)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(directory / "vnmse_curve.pdf")
    fig.savefig(directory / "vnmse_curve.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path, help="log.txt or comm_error_vnmse.tsv files")
    parser.add_argument("--labels", nargs="+", help="one label per input, in the same order")
    parser.add_argument("--skip-rows", type=int, default=0, help="skip this many measurements, not physical lines; default: 0")
    parser.add_argument("--max-rows", type=int, help="maximum measurements per input after skipping; default: all")
    parser.add_argument("--output-dir", type=Path, default=Path("vnmse_results"), help="new or empty output directory")
    parser.add_argument("--plot", action="store_true", help="also generate a PDF/PNG curve (requires matplotlib)")
    parser.add_argument("--title", default="Communication error")
    args = parser.parse_args()
    if args.skip_rows < 0 or (args.max_rows is not None and args.max_rows <= 0):
        parser.error("--skip-rows must be nonnegative and --max-rows must be positive")
    paths = [path.resolve() for path in args.logs]
    labels = args.labels if args.labels is not None else [path.parent.name for path in paths]
    if len(labels) != len(paths) or len(set(labels)) != len(labels):
        parser.error("supply one unique --labels value per input")
    if len(set(paths)) != len(paths):
        parser.error("the same input file was supplied more than once")
    directory = args.output_dir.resolve()
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        parser.error(f"Output directory must be new or empty: {directory}")
    series, summaries = [], []
    try:
        for label, path in zip(labels, paths):
            all_rows = read_log(path)
            stop = args.skip_rows + args.max_rows if args.max_rows is not None else None
            rows = all_rows[args.skip_rows:stop]
            if not rows:
                raise ValueError(f"{path}: selected range contains no measurements")
            summaries.append(summarize(label, path, rows, len(all_rows)))
            series.extend({"label": label, "source": str(path), **row} for row in rows)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(directory / "vnmse_series.csv", series)
    write_csv(directory / "vnmse_summary.csv", summaries)
    for row in summaries:
        print(f"{row['label']}: mean vNMSE = {row['mean_vnmse']:.12g}; "
              f"{row['rows_used']}/{row['rows_available']} rows, "
              f"indices {row['first_record_index']}..{row['last_record_index']}")
    if args.plot:
        plot_series(series, directory, args.title)
    print(f"Outputs: {directory}")


if __name__ == "__main__":
    main()
