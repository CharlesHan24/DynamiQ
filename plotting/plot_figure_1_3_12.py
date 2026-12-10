#!/usr/bin/env python3
"""Plot DynamiQ Figures 1, 3 and 12 from trusted NumPy pickle streams.

Run 'python plotting/plot_figure_1_3_12.py {1,3,12} --help' for the file layout.
Each invocation produces one multi-panel PDF. Dependencies: numpy, matplotlib.
"""
import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODELS = ("LLaMA 1B MMLU", "Gemma 1B Chat")
HIST_DIR = Path(__file__).resolve().parent / "figure3_inputs"
PAPER_BITS = (8, 4, 2)
ERROR_GRID = {8: np.logspace(-4.5, -2.5, 1000),
              4: np.logspace(-2.4, -0.8, 1000), 2: np.logspace(-1.5, 0.3, 1000)}
THRESHOLDS = (2.095323726540716e-6, 9.419615522914984e-5)


def records(path, width):
    """Read complete records. EOF is legitimate only between records."""
    with path.open("rb") as stream:
        number = 0
        while stream.peek(1):
            number += 1
            arrays = []
            for field in range(1, width + 1):
                where = f"{path}, record {number}, array {field}"
                try:
                    arr = pickle.load(stream)
                except (EOFError, pickle.UnpicklingError, ValueError) as exc:
                    raise ValueError(f"{where}: incomplete or invalid pickle") from exc
                if not isinstance(arr, np.ndarray) or arr.ndim != 1 or arr.dtype.kind not in "fiu":
                    raise ValueError(f"{where}: expected a 1-D real numeric NumPy array")
                if not np.isfinite(arr).all():
                    raise ValueError(f"{where}: non-finite value")
                arrays.append(arr)
            yield arrays
        if not number:
            raise ValueError(f"{path}: empty file")


def cdf_counts(grid, values):
    """Counts in (-inf, x0], (x0, x1], ..., (x_last, inf)."""
    slots = np.searchsorted(grid, values, side="left")
    return np.bincount(slots, minlength=grid.size + 1)


def cdf(counts):
    return np.cumsum(counts[:-1]) / counts.sum()


def grouped_cdf(values, size, grid):
    counts = np.zeros(grid.size + 1, dtype=np.int64)
    for offset in range(0, values.size, 1024 * 1024):
        groups = values[offset:offset + 1024 * 1024].reshape(-1, size)
        norms = np.linalg.norm(groups.astype(np.float64), axis=1)
        counts += cdf_counts(grid, norms + 1e-18)
    return cdf(counts)


def plot_spatial(args):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), constrained_layout=True)
    grid = np.logspace(-10, 2, 3000)
    for column, path in enumerate((args.llama, args.gemma)):
        # Discover sizes first so the pooled shuffle requires one full vector.
        lengths = [a.size for a, in records(path, 1)]
        for row, size in enumerate((16, 256)):
            count = sum(n // size * size for n in lengths)
            if not count:
                raise ValueError(f"{path}: no complete groups of size {size}")
            # Hook writes float32; preserve other real inputs without downcasting.
            values = None
            offset = 0
            for a, in records(path, 1):
                if values is None:
                    values = np.empty(count, dtype=a.dtype)
                if a.dtype != values.dtype:
                    raise ValueError(f"{path}: mixed gradient dtypes")
                n = a.size // size * size
                values[offset:offset + n] = a[:n]
                offset += n
            if offset != count:
                raise ValueError(f"{path}: gradient stream changed while reading")
            ax = axes[row, column]
            ax.plot(grid, grouped_cdf(values, size, grid), color="red", label="Original")
            rng = np.random.default_rng([args.seed, column, size])
            rng.shuffle(values)
            ax.plot(grid, grouped_cdf(values, size, grid), color="blue", label="Shuffled")
            del values
            unit = "group" if size == 16 else "super-group"
            ax.set(xlabel=rf"$\ell_2$ norm per {unit}",
                   title=f"({chr(97 + row * 2 + column)}) {MODELS[column]}, size {size}")
    axes[0, 0].legend()
    return fig


def histogram_cdf(path):
    stream = records(path, 2)
    try:
        counts, inner = next(stream)
        if next(stream, None) is not None:
            raise ValueError(f"{path}: expected exactly one histogram pair")
    finally:
        stream.close()
    for hist in (counts, inner):
        if hist.size != 10000 or hist.dtype.kind not in "iu" or (hist < 0).any():
            raise ValueError(f"{path}: expected 10,000 nonnegative integer bin counts")
    if not counts.any():
        raise ValueError(f"{path}: no super-groups in norm histogram")
    # Producer bins sqrt(F_j) on a base-1.05 scale centered at index 5000.
    # Include mass below the display range when evaluating the CDF.
    x = np.power(1.05, 2 * (np.arange(10000) - 5000))
    return x, counts.cumsum(dtype=np.float64) / counts.sum(dtype=np.float64)


def plot_allocation(args):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), constrained_layout=True)
    for col, (ax, path) in enumerate(zip(axes, (args.llama, args.gemma))):
        x, y = histogram_cdf(path)
        ax.plot(x, y, color="#007fff")
        for threshold, label, color in zip(args.thresholds, ("2 to 4 bits", "4 to 8 bits"), ("red", "blue")):
            ax.axvline(threshold, color=color, ls="--", lw=1.2, label=label)
        ax.set(xlabel=r"Sum of squared $\ell_2$ norms per super-group",
               title=f"({chr(97 + col)}) {MODELS[col]}", xlim=(1e-20, 1e2))
    axes[0].legend(loc="upper left")
    return fig


def error_cdfs(path):
    counts = {bits: np.zeros(grid.size + 1, dtype=np.int64) for bits, grid in ERROR_GRID.items()}
    undefined = 0
    for fields in records(path, 6):
        for slot, bits in enumerate(PAPER_BITS):
            error, norm = fields[2 * slot:2 * slot + 2]
            if error.shape != norm.shape or (error < 0).any() or (norm < 0).any():
                raise ValueError(f"{path}: expected paired nonnegative squared norms in slot {slot + 1}")
            # Hierarchical hook writes 16 consecutive group energies per super-group.
            if error.size % 16:
                raise ValueError(f"{path}: incomplete super-group in slot {slot + 1}")
            error = error.reshape(-1, 16).sum(axis=1, dtype=np.float64)
            norm = norm.reshape(-1, 16).sum(axis=1, dtype=np.float64)
            valid = norm > 0
            undefined += np.count_nonzero(~valid)
            ratios = error[valid] / norm[valid]
            counts[bits] += cdf_counts(ERROR_GRID[bits], ratios)
    if undefined:
        print(f"{path}: excluded {undefined} super-groups with zero reference energy")
    for bits in PAPER_BITS:
        if counts[bits].sum() == 0:
            raise ValueError(f"{path}: no usable samples for the {bits}b paper panel")
    return {bits: cdf(counts[bits]) for bits in PAPER_BITS}


def plot_errors(args):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.8), constrained_layout=True)
    files = ((args.llama_mee, args.llama_aee), (args.gemma_mee, args.gemma_aee))
    for row, (mee, aee) in enumerate(files):
        for path, color, label in (
                (mee, "#007fff", "Non-uniform"), (aee, "#ed7014", "Uniform")):
            curves = error_cdfs(path)
            for col, bits in enumerate(PAPER_BITS):
                ax = axes[row, col]
                ax.plot(ERROR_GRID[bits], curves[bits], color=color, label=label)
                allocation = f"{bits}b" if col else "high slot"
                ax.set(xlabel="vNMSE", title=f"({chr(97 + 3 * row + col)}) {MODELS[row]}, {allocation}")
    axes[0, 0].legend(loc="lower right")
    fig.suptitle("Per-super-group vNMSE from measured energies")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subs = parser.add_subparsers(dest="figure", required=True)
    spatial = subs.add_parser("1", help="original and shuffled group norms",
        description="Supply one aggregate-gradient dump per workload (whole_agg_gradient*.dat). "
                    "Each pickle is one flat CPU NumPy bucket. Each bucket tail is trimmed before "
                    "pooling. The seeded shuffle permutes all retained coordinates for that panel.")
    spatial.add_argument("--llama", type=Path, required=True)
    spatial.add_argument("--gemma", type=Path, required=True)
    spatial.add_argument("--seed", type=int, default=0, help="nonnegative shuffle seed (default: 0)")
    allocation = subs.add_parser("3", help="super-group norm histogram and allocation thresholds",
        description="Reads the two-array hook histogram dumps (chunk_norm_scale, inner_chunk_distribution). "
                    "Defaults use the two archived histograms matched to the published panels. "
                    "Dashed lines use the recorded paper-run thresholds.")
    allocation.add_argument("--llama", type=Path, default=HIST_DIR / "statistics_gradient_distribution.dat")
    allocation.add_argument("--gemma", type=Path, default=HIST_DIR / "statistics_gradient_distribution_2.dat")
    allocation.add_argument("--thresholds", type=float, nargs=2, default=THRESHOLDS,
                            metavar=("T24", "T48"), help="override the two paper-run thresholds")
    errors = subs.add_parser("12", help="non-uniform vs. uniform error by bit allocation",
        description="Supply one hierarchical static_error_log stream per model and method. Each record "
                    "contains six pickled arrays: squared error and squared reference norm for the "
                    "high, 4-bit and 2-bit slots, in that order. Use logs from matching experiments. "
                    "Each ratio sums 16 consecutive group energies per super-group.")
    for model in ("llama", "gemma"):
        for method in ("mee", "aee"):
            errors.add_argument(f"--{model}-{method}", type=Path, required=True,
                                help="non-uniform error log" if method == "mee" else "uniform error log")
    for sub in (spatial, allocation, errors):
        sub.add_argument("--output", type=Path, help="destination PDF (default: figure<number>.pdf)")
    args = parser.parse_args()
    if getattr(args, "seed", 0) < 0:
        parser.error("--seed must be nonnegative")
    if args.figure == "3":
        lo, hi = args.thresholds
        if not (0 < lo < hi < np.inf):
            parser.error("--thresholds must be positive, finite and increasing")
    output = args.output or Path(f"figure{args.figure}.pdf")
    try:
        fig = {"1": plot_spatial, "3": plot_allocation, "12": plot_errors}[args.figure](args)
        for ax in fig.axes:
            ax.set(xscale="log", ylabel="CDF", ylim=(-0.015, 1.015))
            ax.grid(ls=":", lw=0.6)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, format="pdf")
        plt.close(fig)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Figure {args.figure}: {exc}\n")
    print(output)


if __name__ == "__main__":
    main()
