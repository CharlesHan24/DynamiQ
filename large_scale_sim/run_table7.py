#!/usr/bin/env python3
"""Run the recovered vNMSE simulator with explicit, recorded Table 7 settings."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shlex
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
BITS = (5.0, 6.0, 8.5)
METHODS = (
    ("DynamiQ-ring", "MEE", "dynamic_correlated"),
    ("DynamiQ-butterfly", "MEE", "butterfly"),
    ("MXFP8-ring", "MXFP8", "mxfp8_e4m3"),
    ("MXFP8-butterfly", "MXFP8", "mxfp8_e4m3_butterfly"),
)


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-n", type=positive_int, default=13, help="log2(worker count); default: 13 (8192 workers)")
    parser.add_argument("--num-chunks", type=positive_int, default=524288, help="groups per worker; recovered default: 524288")
    parser.add_argument("--bucket-size", type=positive_int, default=16, help="coordinates per group; recovered default: 16")
    parser.add_argument("--chunk-batch-size", type=positive_int, default=64)
    parser.add_argument("--trials", type=positive_int, default=1, help="independent trials per seed; default: 1")
    parser.add_argument("--repeats", type=positive_int, default=4, help="consecutive seeds; default: 4 completed historical runs")
    parser.add_argument("--seed-start", type=int, default=6)
    parser.add_argument("--input-distribution", choices=("double_lognormal", "lognormal", "normal"), default="double_lognormal")
    parser.add_argument("--output-dir", type=Path, help="new or empty directory for outputs")
    parser.add_argument("--python", default=sys.executable, help="Python interpreter for scale_sim.py")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running or creating outputs")
    return parser


def build_command(args: argparse.Namespace, seed: int, output: Path) -> list[str]:
    return [
        args.python, "-u", str(SCRIPT_DIR / "scale_sim.py"),
        "--min-log-n", str(args.log_n), "--max-log-n", str(args.log_n),
        "--bucket-size", str(args.bucket_size),
        "--num-chunks", str(args.num_chunks),
        "--chunk-batch-size", str(args.chunk_batch_size),
        "--trials", str(args.trials), "--seed", str(seed),
        "--dynamiq-bits", *(str(bits) for bits in BITS),
        "--dynamiq-headroom-bits", "0.625",
        "--input-distribution", args.input_distribution,
        "--dynamic-correlated-scale-rounding", "exact",
        "--butterfly-scale-rounding", "exact",
        "--quantizers", "MEE", "MXFP8",
        "--methods", *(method for _, _, method in METHODS),
        "--output", str(output),
    ]


def summarize_results(paths: list[Path]) -> list[dict]:
    """Average per-run vNMSE; MXFP8 is reported only at its fixed 8.5-bit cost.

    Also accepts the historical CSVs, which contain extra THC rows.
    """
    if not paths:
        raise ValueError("No result CSVs supplied")
    samples = {(label, bits): [] for label, quantizer, _ in METHODS
               for bits in (BITS if quantizer == "MEE" else (8.5,))}
    configuration = None
    for path in paths:
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        selected = {}
        for row in rows:
            if row["quantizer"] not in ("MEE", "MXFP8"):
                continue
            bits = float(row["bit_equiv"])
            if bits not in BITS:
                continue
            key = (row["quantizer"], bits)
            if key in selected:
                raise ValueError(f"Duplicate result {key} in {path}")
            selected[key] = row
            current = tuple(row[field] for field in (
                "n", "input_distribution", "num_chunks", "trials", "chunk_batch_size",
                "dynamiq_headroom_bits", "dynamic_correlated_scale_rounding", "butterfly_scale_rounding",
                "schedule_desc",
            ))
            if configuration is None:
                configuration = current
            elif configuration != current:
                raise ValueError(f"Cannot average different simulation configurations: {path}")
        for label, quantizer, method in METHODS:
            for bits in BITS if quantizer == "MEE" else (8.5,):
                key = (quantizer, bits)
                if key not in selected:
                    raise ValueError(f"Missing result {key} in {path}")
                value = float(selected[key][method + "_vnmse"])
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid vNMSE for {label}, {bits} bits in {path}")
                samples[(label, bits)].append(value)
    return [
        {
            "method": label,
            "bits": bits,
            "mean_vnmse": statistics.mean(values),
            "stddev_vnmse": statistics.stdev(values) if len(values) > 1 else 0.0,
            "repeats": len(values),
            "n": int(configuration[0]),
            "input_distribution": configuration[1],
            "num_chunks": int(configuration[2]),
            "trials_per_repeat": int(configuration[3]),
        }
        for (label, bits), values in samples.items()
    ]


def write_summary(rows: list[dict], directory: Path) -> None:
    with (directory / "table7_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    values = {(row["method"], row["bits"]): row["mean_vnmse"] for row in rows}
    lines = ["method,5 bits,6 bits,8.5 bits"]
    for label, _, _ in METHODS:
        entries = [format(values[(label, bits)], ".8g") if (label, bits) in values else "-" for bits in BITS]
        lines.append(",".join([label, *entries]))
    (directory / "table7_values.csv").write_text("\n".join(lines) + "\n")
    print("\nMean vNMSE (MXFP8 has a fixed 8.5-bit cost):")
    print("\n".join(lines))


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.seed_start < 0:
        parser.error("--seed-start must be nonnegative")
    if args.num_chunks % 16:
        parser.error("--num-chunks must be divisible by 16 for these bit budgets")
    if args.bucket_size & (args.bucket_size - 1):
        parser.error("--bucket-size must be a power of two for the recovered simulator")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output_dir = (args.output_dir or SCRIPT_DIR / "results" / f"table7_{stamp}").resolve()
    runs = []
    for repeat in range(args.repeats):
        seed = args.seed_start + repeat
        stem = f"{args.input_distribution}_repeat_{repeat + 1:02d}_seed_{seed}"
        output = output_dir / f"{stem}.csv"
        command = build_command(args, seed, output)
        runs.append({"seed": seed, "csv": output.name, "log": stem + ".log", "command": command})
    if args.dry_run:
        for run in runs:
            print(shlex.join(run["command"]))
        return
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    source = SCRIPT_DIR / "scale_sim.py"
    metadata = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "n": 1 << args.log_n,
        "coordinates_per_worker": args.num_chunks * args.bucket_size,
        "simulator_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "launcher_python": sys.version,
        "runs": runs,
    }
    metadata_path = output_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    (output_dir / "commands.txt").write_text("\n".join(shlex.join(run["command"]) for run in runs) + "\n")
    start = time.perf_counter()
    try:
        for index, run in enumerate(runs, 1):
            print(f"Running repeat {index}/{args.repeats}, seed={run['seed']}; log: {output_dir / run['log']}", flush=True)
            run_start = time.perf_counter()
            with (output_dir / run["log"]).open("w") as stream:
                stream.write("$ " + shlex.join(run["command"]) + "\n\n")
                stream.flush()
                result = subprocess.run(run["command"], stdout=stream, stderr=subprocess.STDOUT)
            run["elapsed_seconds"] = time.perf_counter() - run_start
            run["exit_code"] = result.returncode
            metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
            if result.returncode:
                raise RuntimeError(f"Simulation exited with status {result.returncode}; see {output_dir / run['log']}")
        write_summary(summarize_results([output_dir / run["csv"] for run in runs]), output_dir)
        metadata["status"] = "completed"
    except BaseException as error:
        metadata["status"] = "failed"
        metadata["error"] = str(error)
        raise
    finally:
        metadata["elapsed_seconds"] = time.perf_counter() - start
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Completed in {metadata['elapsed_seconds']:.2f} seconds. Results: {output_dir}")


if __name__ == "__main__":
    main()
