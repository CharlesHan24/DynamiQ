from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


EPS = 1e-12
INPUT_ABS_MAX = 128.0
DEFAULT_GRADIENT_NUMEL = 8388608
DEFAULT_BUCKET_SIZE = 32
DEFAULT_MIN_LOG_N = 13
DEFAULT_MAX_LOG_N = 13
DEFAULT_BASE_TRIALS = 1000
DEFAULT_TRIAL_DIVISOR = 40
DEFAULT_BITSWEEP_N = 8192
DEFAULT_BITSWEEP_MIN_BITS = 5.0
DEFAULT_BITSWEEP_MAX_BITS = 8.5
DEFAULT_BITSWEEP_STEP = 1.0
DEFAULT_DYNAMIQ_BITS = (4.0, 5.0, 6.0, 8.5)
DEFAULT_DYNAMIQ_HEADROOM_BITS = 0.625 # NOTE
DEFAULT_NUM_CHUNKS = DEFAULT_GRADIENT_NUMEL // DEFAULT_BUCKET_SIZE
DEFAULT_CHUNK_BATCH_SIZE = 64
DEFAULT_LOGNORMAL_CENTER = math.e ** (-5.1147)
DEFAULT_LOGNORMAL_SIGMA = 3.1389
DOUBLE_LOGNORMAL_WEIGHTS = (0.78954294, 0.21045706)
DOUBLE_LOGNORMAL_LOG_NORM_MEANS = (-3.98920132, -16.41762052)
DOUBLE_LOGNORMAL_LOG_NORM_VARIANCES = (1.2235581, 4.6355075)
THC_INPUT_VALUE_BITS = 4
INPUT_DISTRIBUTIONS = ("lognormal", "double_lognormal", "normal")
FLOAT_DTYPE = np.longdouble
MXFP8_E4M3_MAX = FLOAT_DTYPE(448.0)

MEE_MIN_BITS = 2
MEE_TARGET_MAX_BITS = 8
MEE_MAX_BITS = 16
DYNAMIQ_ALLOWED_BITS = (2, 4, 8, 16)
DYNAMIQ_T48_OVER_T816 = 257.0 / (2.0**17)
DYNAMIQ_T24_OVER_T48 = 17.0 / 512.0
DEFAULT_QUANTIZERS = ("AEE", "MEE", "MXFP8", "THC")
SCALE_ROUNDING_MODES = ("exact", "pow2")
PROGRESS_WIDTH = 36
METHOD_CHOICES = (
    "fixed_range",
    "dynamic_range",
    "dynamic_correlated",
    "butterfly",
    "mxfp8_e4m3",
    "mxfp8_e4m3_butterfly",
    "qsgd_saturated",
    "thc_saturated",
    "thc_saturated_butterfly",
)
DEFAULT_METHODS = (
    "dynamic_correlated",
    "butterfly",
    "mxfp8_e4m3_butterfly",
    "thc_saturated_butterfly",
)
QUANTIZER_METHODS = {
    "AEE": {"dynamic_range", "dynamic_correlated", "butterfly"},
    "MEE": {"dynamic_range", "dynamic_correlated", "butterfly"},
    "MXFP8": {"mxfp8_e4m3", "mxfp8_e4m3_butterfly"},
    "QSGD": {"qsgd_saturated"},
    "THC": {"thc_saturated", "thc_saturated_butterfly"},
}


def format_duration(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "--:--"

    seconds = max(0, int(round(seconds)))
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class WorkloadProgress:
    def __init__(
        self,
        total_units: int,
        *,
        min_interval: float,
        stream=sys.stderr,
    ) -> None:
        self.total_units = max(1, total_units)
        self.current_units = 0
        self.min_interval = max(0.0, min_interval)
        self.stream = stream
        self.started_at = time.monotonic()
        self.last_rendered_at = 0.0
        self.last_line_length = 0
        self.label = ""
        print(
            "Estimated workload: "
            f"{self.total_units:,} work units "
            "(chunk-batch scans, method runs, and bit-group tasks).",
            file=self.stream,
            flush=True,
        )
        self.render(force=True)

    def advance(self, units: int = 1, label: str | None = None) -> None:
        self.current_units += units
        if label is not None:
            self.label = label
        self.render()

    def render(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.last_rendered_at < self.min_interval:
            return

        shown_units = min(self.current_units, self.total_units)
        fraction = shown_units / self.total_units
        filled = round(PROGRESS_WIDTH * fraction)
        bar = "#" * filled + "-" * (PROGRESS_WIDTH - filled)

        elapsed = now - self.started_at
        rate = shown_units / elapsed if elapsed > 0.0 else 0.0
        remaining_units = max(0, self.total_units - shown_units)
        eta = remaining_units / rate if rate > 0.0 else None
        label = self.label
        if len(label) > 72:
            label = label[:69] + "..."

        line = (
            f"\r[{bar}] {shown_units:,}/{self.total_units:,} "
            f"{fraction * 100:5.1f}% elapsed={format_duration(elapsed)} "
            f"eta={format_duration(eta)} {label}"
        )
        padding = " " * max(0, self.last_line_length - len(line))
        print(line + padding, end="", file=self.stream, flush=True)
        self.last_line_length = len(line)
        self.last_rendered_at = now

    def close(self) -> None:
        self.current_units = self.total_units
        self.label = "done"
        self.render(force=True)
        print(file=self.stream, flush=True)


@dataclass(frozen=True)
class LevelSchedule:
    name: str
    description: str
    bit_equiv_fn: Callable[[int], float]

    def bit_equiv(self, n: int) -> float:
        return float(self.bit_equiv_fn(n))

    def levels(self, n: int) -> int:
        levels = int(round((2.0 ** self.bit_equiv(n)) - 1.0))
        if levels < 3:
            levels = 3
        if levels % 2 == 0:
            levels += 1
        return levels

    def levels_from_bit_equiv(self, bit_equiv: float) -> int:
        levels = int(round((2.0 ** bit_equiv) - 1.0))
        if levels < 3:
            levels = 3
        if levels % 2 == 0:
            levels += 1
        return levels


SCHEDULES = {
    "fixed4": LevelSchedule(
        name="fixed4",
        description="constant 5 bits / 15 effective levels",
        bit_equiv_fn=lambda n: 5.0,
    ),
    "loglog": LevelSchedule(
        name="loglog",
        description="1 + 2 * log2(log2(n) + 1) bits",
        bit_equiv_fn=lambda n: 2.0 + 1.7 * math.log2(math.log2(n) + 1.0),
    ),
    "logn": LevelSchedule(
        name="logn",
        description="2 + log2(n) bits",
        bit_equiv_fn=lambda n: 2.0 + math.log2(n),
    ),
}


def mee_mapping(error_rate: float, level: int | float) -> float:
    eps_sq = error_rate * error_rate
    exponent = level * math.log1p(2.0 * eps_sq)
    if exponent > 700.0:
        return math.inf
    return math.expm1(exponent) * (1.0 + eps_sq) / (2.0 * eps_sq)


def mee_mapping_ratio(error_rate: float, level: int | float) -> float:
    mapped = mee_mapping(error_rate, level)
    if math.isinf(mapped):
        return math.inf
    return mapped / level


def mee_target_ratio(bits: int) -> float:
    span = MEE_TARGET_MAX_BITS - MEE_MIN_BITS
    return min(2, 1.2 + (bits - MEE_MIN_BITS) / span)


def mee_max_representation(bits: int) -> int:
    return (1 << (bits - 1)) - 1


def solve_mee_error_rate(bits: int) -> float:
    max_val = mee_max_representation(bits)
    target_ratio = mee_target_ratio(bits)
    left = 1e-12
    right = 1.0

    while mee_mapping_ratio(right, max_val) < target_ratio:
        right *= 2.0

    for _ in range(200):
        mid = (left + right) / 2.0
        if mee_mapping_ratio(mid, max_val) < target_ratio:
            left = mid
        else:
            right = mid

    return (left + right) / 2.0



def build_tuned_mee_error_rates() -> dict[float, float]:
    return {
        float(bits): solve_mee_error_rate(bits)
        for bits in range(MEE_MIN_BITS, MEE_MAX_BITS + 1)
    }


def validate_tuned_mee_error_rates(error_rates: dict[float, float]) -> None:
    previous_ratio = 0.0
    for bits in range(MEE_MIN_BITS, MEE_MAX_BITS + 1):
        max_val = mee_max_representation(bits)
        ratio = mee_mapping_ratio(error_rates[float(bits)], max_val)
        target_ratio = mee_target_ratio(bits)

        if not (1.0 - 1e-9 <= ratio <= 2.5 + 1e-9):
            raise ValueError(f"MEE ratio out of bounds for {bits} bits: {ratio}")
        # if bits > MEE_MIN_BITS and ratio <= previous_ratio:
        #     raise ValueError(f"MEE ratio is not strictly increasing at {bits} bits: {ratio}")
        if abs(ratio - target_ratio) > 1e-8:
            raise ValueError(
                f"MEE ratio target mismatch for {bits} bits: got {ratio}, expected {target_ratio}"
            )

        previous_ratio = ratio


TUNED_MEE_ERROR_RATES = build_tuned_mee_error_rates()
validate_tuned_mee_error_rates(TUNED_MEE_ERROR_RATES)


@dataclass(frozen=True)
class LookupTable:
    quantizer: str
    levels: int
    bit_equiv: float
    values: np.ndarray
    mee_error_rate: float | None = None

    @property
    def zero_index(self) -> int:
        return self.values.size // 2

    @property
    def hard_range(self) -> int:
        return self.levels // 2

    @property
    def hard_range_max(self) -> FLOAT_DTYPE:
        return self.values[-2]

    @property
    def rounding_max(self) -> FLOAT_DTYPE:
        return self.values[-1]


@dataclass(frozen=True)
class SaturatingQuantizationConfig:
    communication_bits: float
    accumulator_levels: int
    accumulator_max: int
    value_bits: int
    value_levels: int
    value_max: int
    value_scale: FLOAT_DTYPE
    hadamard_dim: int


@dataclass(frozen=True)
class SimulationSpec:
    schedule: LevelSchedule
    quantizer: str
    bit_equiv: float
    levels: int
    lookup_table: LookupTable | None = None
    saturating_config: SaturatingQuantizationConfig | None = None

    @property
    def mee_error_rate(self) -> float | None:
        if self.lookup_table is None:
            return None
        return self.lookup_table.mee_error_rate


@dataclass(frozen=True)
class DynamiQAllocation:
    bits_by_chunk: np.ndarray
    counts_by_bit: dict[int, int]
    l816: int
    l48: int
    l24: int
    target_budget: int
    achieved_budget: int
    mode: str


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Large-scale AEE/MEE/QSGD simulation with bucket-style aggregation."
    )
    parser.add_argument(
        "--min-log-n",
        type=int,
        default=DEFAULT_MIN_LOG_N,
        help="Smallest log2(N) world size to simulate; default 7 gives N=128.",
    )
    parser.add_argument(
        "--max-log-n",
        type=int,
        default=DEFAULT_MAX_LOG_N,
        help="Largest log2(N) world size to simulate; default 13 gives N=8192.",
    )
    parser.add_argument("--bucket-size", type=int, default=DEFAULT_BUCKET_SIZE)
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--base-trials", type=int, default=DEFAULT_BASE_TRIALS)
    parser.add_argument("--trial-divisor", type=int, default=DEFAULT_TRIAL_DIVISOR)
    parser.add_argument(
        "--bit-sweep",
        action="store_true",
        help="Fix n and sweep communication bits instead of sweeping n over schedules.",
    )
    parser.add_argument(
        "--bit-sweep-n",
        type=int,
        default=DEFAULT_BITSWEEP_N,
        help="Fixed n used with --bit-sweep.",
    )
    parser.add_argument(
        "--bit-sweep-min-bits",
        type=float,
        default=DEFAULT_BITSWEEP_MIN_BITS,
        help="First communication bit value used with --bit-sweep.",
    )
    parser.add_argument(
        "--bit-sweep-max-bits",
        type=float,
        default=DEFAULT_BITSWEEP_MAX_BITS,
        help="Last communication bit value used with --bit-sweep.",
    )
    parser.add_argument(
        "--bit-sweep-step",
        type=float,
        default=DEFAULT_BITSWEEP_STEP,
        help="Communication bit increment used with --bit-sweep.",
    )
    parser.add_argument(
        "--schedules",
        nargs="+",
        choices=tuple(SCHEDULES),
        default=list(SCHEDULES),
    )
    parser.add_argument(
        "--quantizers",
        nargs="+",
        choices=tuple(QUANTIZER_METHODS),
        default=DEFAULT_QUANTIZERS,
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHOD_CHOICES,
        default=DEFAULT_METHODS,
    )
    parser.add_argument(
        "--same-bitrate",
        action="store_true",
        help="Run the legacy same-bitrate simulation instead of the DynamiQ experiment.",
    )
    parser.add_argument(
        "--dynamiq-bits",
        nargs="+",
        type=float,
        default=list(DEFAULT_DYNAMIQ_BITS),
        help="Average communication budgets to evaluate with DynamiQ.",
    )
    parser.add_argument(
        "--dynamiq-headroom-bits",
        type=float,
        default=DEFAULT_DYNAMIQ_HEADROOM_BITS,
        help="Per-coordinate DynamiQ metadata/headroom cost subtracted before bit allocation.",
    )
    parser.add_argument(
        "--num-chunks",
        type=int,
        default=DEFAULT_NUM_CHUNKS,
        help="Number of chunks m in each simulated gradient tensor.",
    )
    parser.add_argument(
        "--chunk-batch-size",
        type=int,
        default=DEFAULT_CHUNK_BATCH_SIZE,
        help="Number of chunks to stream through the simulator at once.",
    )
    parser.add_argument(
        "--lognormal-center",
        type=float,
        default=DEFAULT_LOGNORMAL_CENTER,
        help="Median/geometric center of the per-chunk log-normal scaling distribution.",
    )
    parser.add_argument(
        "--lognormal-sigma",
        type=float,
        default=DEFAULT_LOGNORMAL_SIGMA,
        help="Sigma of log(scaling). The default puts 35%% of scales inside a 10x band.",
    )
    parser.add_argument(
        "--input-distribution",
        choices=INPUT_DISTRIBUTIONS,
        default="lognormal",
        help=(
            "Per-chunk input distribution: lognormal scales chunks, "
            "double_lognormal uses the fitted two-lognormal norm mixture, "
            "normal uses scale=1 for all chunks."
        ),
    )
    parser.add_argument(
        "--dynamic-range-scale-rounding",
        choices=SCALE_ROUNDING_MODES,
        default="pow2",
        help="Scale rounding for dynamic_range.",
    )
    parser.add_argument(
        "--dynamic-correlated-scale-rounding",
        choices=SCALE_ROUNDING_MODES,
        default="exact",
        help="Scale rounding for dynamic_correlated.",
    )
    parser.add_argument(
        "--butterfly-scale-rounding",
        choices=SCALE_ROUNDING_MODES,
        default="exact",
        help="Scale rounding for butterfly.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the workload progress bar.",
    )
    parser.add_argument(
        "--progress-interval",
        type=float,
        default=0.25,
        help="Minimum seconds between progress bar refreshes.",
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser


def iter_bit_sweep_values(min_bits: float, max_bits: float, step: float) -> list[float]:
    if step <= 0.0:
        raise ValueError("--bit-sweep-step must be positive.")
    if max_bits < min_bits:
        raise ValueError("--bit-sweep-max-bits must be at least --bit-sweep-min-bits.")

    values: list[float] = []
    current = min_bits
    while current <= max_bits + (step * 1e-9):
        values.append(round(current, 10))
        current += step
    return values


def iter_world_sizes(min_log_n: int, max_log_n: int) -> list[int]:
    if min_log_n < 0:
        raise ValueError("--min-log-n must be non-negative.")
    if max_log_n < min_log_n:
        raise ValueError("--max-log-n must be at least --min-log-n.")

    return [1 << log_n for log_n in range(min_log_n, max_log_n + 1)]


def build_simulation_points(
    args: argparse.Namespace,
) -> list[tuple[int, LevelSchedule, float, int, int]]:
    if args.bit_sweep:
        n = args.bit_sweep_n
        if n <= 0:
            raise ValueError("--bit-sweep-n must be positive.")

        schedule = LevelSchedule(
            name="bitsweep",
            description=f"fixed n={n}; communication bits sweep",
            bit_equiv_fn=lambda _: args.bit_sweep_min_bits,
        )
        num_trials = trial_count_for_n(n, args.trials, args.base_trials, args.trial_divisor)
        return [
            (n, schedule, bit_equiv, bits_to_levels(bit_equiv), num_trials)
            for bit_equiv in iter_bit_sweep_values(
                args.bit_sweep_min_bits,
                args.bit_sweep_max_bits,
                args.bit_sweep_step,
            )
        ]

    points: list[tuple[int, LevelSchedule, float, int, int]] = []
    schedule_list = [SCHEDULES[name] for name in args.schedules]
    for n in iter_world_sizes(args.min_log_n, args.max_log_n):
        num_trials = trial_count_for_n(n, args.trials, args.base_trials, args.trial_divisor)
        for schedule in schedule_list:
            bit_equiv = schedule.bit_equiv(n)
            points.append((n, schedule, bit_equiv, schedule.levels(n), num_trials))
    return points


def supported_method_count(quantizer: str, requested_methods: list[str]) -> int:
    return sum(1 for method in requested_methods if method in QUANTIZER_METHODS[quantizer])


def estimate_same_bitrate_workload(args: argparse.Namespace) -> int:
    requested_methods = list(args.methods)
    requested_quantizers = list(args.quantizers)
    total_units = 0

    for _, _, _, _, num_trials in build_simulation_points(args):
        method_units = sum(
            supported_method_count(quantizer, requested_methods)
            for quantizer in requested_quantizers
        )
        # One unit samples/prepares the trial data; each supported method adds one
        # simulation unit.
        total_units += num_trials * (1 + method_units)

    return total_units


def estimate_dynamiq_workload_for_n(args: argparse.Namespace, n: int) -> int:
    requested_methods = list(args.methods)
    requested_quantizers = list(args.quantizers)
    target_bits_count = len(args.dynamiq_bits)
    num_batches = len(iter_chunk_batches(args.num_chunks, args.chunk_batch_size))
    num_trials = trial_count_for_n(
        n,
        args.trials,
        args.base_trials,
        args.trial_divisor,
    )

    dynamiq_quantizers = [
        quantizer for quantizer in requested_quantizers if quantizer in {"AEE", "MEE"}
    ]
    dynamiq_methods = [
        method
        for method in requested_methods
        if method in {"dynamic_range", "dynamic_correlated", "butterfly"}
    ]
    dynamiq_method_units = sum(
        1
        for quantizer in dynamiq_quantizers
        for method in dynamiq_methods
        if method in QUANTIZER_METHODS[quantizer]
    )
    mxfp8_method_units = (
        supported_method_count("MXFP8", requested_methods)
        if "MXFP8" in requested_quantizers
        else 0
    )
    thc_method_units = (
        supported_method_count("THC", requested_methods)
        if "THC" in requested_quantizers
        else 0
    )

    first_pass_units = 1
    second_pass_setup_units = 1
    per_batch_units = (
        first_pass_units
        + second_pass_setup_units
        + mxfp8_method_units
        + target_bits_count
        * (
            thc_method_units
            + dynamiq_method_units * len(DYNAMIQ_ALLOWED_BITS)
        )
    )
    return num_trials * num_batches * per_batch_units


def estimate_dynamiq_workload(args: argparse.Namespace) -> int:
    return sum(
        estimate_dynamiq_workload_for_n(args, n)
        for n in iter_world_sizes(args.min_log_n, args.max_log_n)
    )


def estimate_workload(args: argparse.Namespace) -> int:
    if args.same_bitrate:
        return estimate_same_bitrate_workload(args)
    return estimate_dynamiq_workload(args)


def interpolate_mee_error_rate(bit_equiv: float) -> float:
    points = sorted(TUNED_MEE_ERROR_RATES.items())
    if bit_equiv <= points[0][0]:
        return points[0][1]
    if bit_equiv >= points[-1][0]:
        return points[-1][1]

    for (left_bits, left_rate), (right_bits, right_rate) in zip(points, points[1:]):
        if bit_equiv <= right_bits:
            alpha = (bit_equiv - left_bits) / (right_bits - left_bits)
            return left_rate + alpha * (right_rate - left_rate)

    return points[-1][1]


def bits_to_levels(bit_equiv: float) -> int:
    levels = int(round((2.0**bit_equiv) - 1.0))
    if levels < 3:
        levels = 3
    if levels % 2 == 0:
        levels += 1
    return levels


def symmetric_max_from_levels(levels: int) -> int:
    return levels // 2


def symmetric_max_from_bits(bits: int) -> int:
    return (1 << (bits - 1)) - 1


def qsgd_value_bits(communication_bits: float, n: int) -> int:
    raw_bits = math.ceil(math.log2((2.0**communication_bits) / (n ** 0.5)))
    raw_bits = max(3, raw_bits)
    return raw_bits


def next_power_of_two(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


def build_saturating_quantization_config(
    bit_equiv: float,
    n: int,
    bucket_size: int,
    value_bits_override: int | None = None,
) -> SaturatingQuantizationConfig:
    accumulator_levels = bits_to_levels(bit_equiv)
    accumulator_max = symmetric_max_from_levels(accumulator_levels)
    value_bits = (
        qsgd_value_bits(bit_equiv, n)
        if value_bits_override is None
        else int(value_bits_override)
    )
    if value_bits <= 1:
        raise ValueError("value_bits must be greater than 1.")
    value_levels = bits_to_levels(float(value_bits))
    value_max = symmetric_max_from_bits(value_bits)
    value_scale = FLOAT_DTYPE(INPUT_ABS_MAX) / FLOAT_DTYPE(value_max)
    return SaturatingQuantizationConfig(
        communication_bits=bit_equiv,
        accumulator_levels=accumulator_levels,
        accumulator_max=accumulator_max,
        value_bits=value_bits,
        value_levels=value_levels,
        value_max=value_max,
        value_scale=value_scale,
        hadamard_dim=next_power_of_two(bucket_size),
    )


def build_lookup_table(quantizer: str, levels: int, bit_equiv: float) -> LookupTable:
    hard_range = levels // 2
    overflow_index = hard_range + 1

    if quantizer == "AEE":
        positive = np.arange(overflow_index + 1, dtype=FLOAT_DTYPE)
        mee_error_rate = None
    else:
        mee_error_rate = interpolate_mee_error_rate(bit_equiv)
        positive = build_mee_positive_values(hard_range, overflow_index, mee_error_rate)

    negative = -positive[1:][::-1]
    values = np.concatenate((negative, positive))
    return LookupTable(
        quantizer=quantizer,
        levels=levels,
        bit_equiv=bit_equiv,
        values=values,
        mee_error_rate=mee_error_rate,
    )


def build_mee_positive_values(
    hard_range: int,
    overflow_index: int,
    error_rate: float,
) -> np.ndarray:
    if hard_range <= 0:
        return np.arange(overflow_index + 1, dtype=FLOAT_DTYPE)

    steps = np.arange(overflow_index + 1, dtype=FLOAT_DTYPE)
    log_base = FLOAT_DTYPE(np.log1p(2.0 * error_rate * error_rate))
    eps_sq = FLOAT_DTYPE(error_rate * error_rate)
    scale = FLOAT_DTYPE((1.0 + eps_sq) / (2.0 * eps_sq))
    exponent = steps * log_base
    max_log = FLOAT_DTYPE(np.log(np.finfo(np.longdouble).max))
    log_scale = FLOAT_DTYPE(np.log(scale))
    positive = np.empty(overflow_index + 1, dtype=FLOAT_DTYPE)

    small_mask = exponent < FLOAT_DTYPE(50.0)
    positive[small_mask] = scale * np.expm1(exponent[small_mask])

    if np.any(~small_mask):
        clipped_exponent = np.minimum(exponent[~small_mask] + log_scale, max_log)
        positive[~small_mask] = np.exp(clipped_exponent)

    positive[0] = FLOAT_DTYPE(0.0)
    return positive


def trial_count_for_n(
    n: int,
    explicit_trials: int | None,
    base_trials: int,
    trial_divisor: int,
) -> int:
    if explicit_trials is not None:
        return explicit_trials

    return 1


def sample_input_data(rng: np.random.Generator, n: int, bucket_size: int) -> np.ndarray:
    # results = (np.clip(rng.normal(size=(n, bucket_size), loc=0.5, scale=0.25), 0, 1) * INPUT_ABS_MAX).astype(FLOAT_DTYPE, copy=False) - INPUT_ABS_MAX / FLOAT_DTYPE(2.0) * FLOAT_DTYPE(0.8)
    results = (np.clip(rng.normal(size=(n, bucket_size), loc=0.5, scale=0.25), 0, 1) * INPUT_ABS_MAX).astype(FLOAT_DTYPE, copy=False) - INPUT_ABS_MAX / FLOAT_DTYPE(2.0) * FLOAT_DTYPE(0.8)
    return results


def iter_chunk_batches(num_chunks: int, chunk_batch_size: int) -> list[tuple[int, int]]:
    if num_chunks <= 0:
        raise ValueError("--num-chunks must be positive.")
    if chunk_batch_size <= 0:
        raise ValueError("--chunk-batch-size must be positive.")

    return [
        (start, min(start + chunk_batch_size, num_chunks))
        for start in range(0, num_chunks, chunk_batch_size)
    ]


def sample_lognormal_scales(
    rng: np.random.Generator,
    num_chunks: int,
    center: float,
    sigma: float,
) -> np.ndarray:
    if center <= 0.0:
        raise ValueError("--lognormal-center must be positive.")
    if sigma <= 0.0:
        raise ValueError("--lognormal-sigma must be positive.")

    return rng.lognormal(
        mean=math.log(center),
        sigma=sigma,
        size=num_chunks,
    ).astype(FLOAT_DTYPE, copy=False)


def sample_double_lognormal_scales(
    rng: np.random.Generator,
    num_chunks: int,
    norm_dimension: int,
) -> np.ndarray:
    if norm_dimension <= 0:
        raise ValueError("norm_dimension must be positive.")

    weights = np.asarray(DOUBLE_LOGNORMAL_WEIGHTS, dtype=np.float64)
    weights = weights / np.sum(weights)
    log_norm_means = np.asarray(DOUBLE_LOGNORMAL_LOG_NORM_MEANS, dtype=np.float64)
    log_norm_stds = np.sqrt(
        np.asarray(DOUBLE_LOGNORMAL_LOG_NORM_VARIANCES, dtype=np.float64)
    )

    components = rng.choice(weights.size, size=num_chunks, p=weights)
    scale_log_means = log_norm_means[components] - 0.5 * math.log(norm_dimension)
    return rng.lognormal(
        mean=scale_log_means,
        sigma=log_norm_stds[components],
    ).astype(FLOAT_DTYPE, copy=False)


def sample_dynamiq_scales(
    rng: np.random.Generator,
    num_chunks: int,
    bucket_size: int,
    distribution: str,
    center: float,
    sigma: float,
) -> np.ndarray:
    if distribution == "lognormal":
        return sample_lognormal_scales(rng, num_chunks, center, sigma)
    if distribution == "double_lognormal":
        return sample_double_lognormal_scales(rng, num_chunks, bucket_size)
    if distribution == "normal":
        return np.ones(num_chunks, dtype=FLOAT_DTYPE)
    raise ValueError(f"Unsupported input distribution: {distribution}")


def sample_dynamiq_chunk_batch(
    seed: int,
    n: int,
    bucket_size: int,
    trial_idx: int,
    start: int,
    end: int,
    scales: np.ndarray,
) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([seed, n, trial_idx, start, 1729]))
    standard = rng.normal(loc=0.0, size=(end - start, n, bucket_size)) # TODO
    data = standard.astype(FLOAT_DTYPE, copy=False)
    data *= scales[start:end, None, None]
    return data


def count_descending_at_least(descending_values: np.ndarray, threshold: float) -> int:
    return int(np.searchsorted(-descending_values, -threshold, side="right"))


def dynamiq_budget(count16: int, count8: int, count4: int, num_chunks: int) -> int:
    return (
        16 * count16
        + 8 * (count8 - count16)
        + 4 * (count4 - count8)
        + 2 * (num_chunks - count4)
    )


def repair_dynamiq_counts(
    count16: int,
    count8: int,
    count4: int,
    num_chunks: int,
    target_budget: int,
    allow_16bit: bool,
) -> tuple[int, int, int]:
    diff = target_budget - dynamiq_budget(count16, count8, count4, num_chunks)

    if diff > 0:
        promote = min(diff // 2, num_chunks - count4)
        count4 += promote
        diff -= 2 * promote

        promote = min(diff // 4, count4 - count8)
        count8 += promote
        diff -= 4 * promote

        if allow_16bit:
            promote = min(diff // 8, count8 - count16)
            count16 += promote
            diff -= 8 * promote

    elif diff < 0:
        needed = -diff
        demote = min(needed // 2, count4 - count8)
        count4 -= demote
        needed -= 2 * demote

        demote = min(needed // 4, count8 - count16)
        count8 -= demote
        needed -= 4 * demote

        if allow_16bit:
            demote = min(needed // 8, count16)
            count16 -= demote
            needed -= 8 * demote

        diff = -needed

    if diff != 0:
        raise ValueError(
            "Unable to repair DynamiQ allocation to the exact target budget. "
            f"remaining_diff={diff}, target_budget={target_budget}"
        )

    return count16, count8, count4


def allocate_dynamiq_bits(chunk_energies: np.ndarray, average_bits: float) -> DynamiQAllocation:
    energies = np.asarray(chunk_energies, dtype=np.float64)
    num_chunks = energies.size
    raw_target_budget = average_bits * num_chunks
    target_budget = int(round(raw_target_budget))
    if abs(raw_target_budget - target_budget) > 1e-8:
        raise ValueError(
            f"Average bit budget {average_bits} does not produce an integer total "
            f"with num_chunks={num_chunks}."
        )
    if target_budget < 2 * num_chunks or target_budget > 16 * num_chunks:
        raise ValueError(f"DynamiQ budget {average_bits} is outside the [2, 16] range.")
    if target_budget % 2 != 0:
        raise ValueError("DynamiQ total budget must be even because all allowed bit-widths are even.")

    order = np.argsort(energies)[::-1]
    descending = energies[order]

    def counts_with_16(count16: int) -> tuple[int, int, int]:
        if count16 <= 0:
            t816 = descending[0]
        elif count16 >= num_chunks:
            return num_chunks, num_chunks, num_chunks
        else:
            t816 = descending[count16]

        count8 = max(
            count16,
            count_descending_at_least(descending, DYNAMIQ_T48_OVER_T816 * t816),
        )
        count4 = max(
            count8,
            count_descending_at_least(
                descending,
                DYNAMIQ_T24_OVER_T48 * DYNAMIQ_T48_OVER_T816 * t816,
            ),
        )
        return min(count16, num_chunks), min(count8, num_chunks), min(count4, num_chunks)

    def counts_without_16(count8: int) -> tuple[int, int, int]:
        if count8 <= 0:
            t48 = descending[0]
        elif count8 >= num_chunks:
            return 0, num_chunks, num_chunks
        else:
            t48 = descending[count8]

        count4 = max(
            count8,
            count_descending_at_least(descending, DYNAMIQ_T24_OVER_T48 * t48),
        )
        return 0, min(count8, num_chunks), min(count4, num_chunks)

    full_min_budget = dynamiq_budget(*counts_with_16(0), num_chunks)
    mode = "full"
    allow_16bit = True
    search_counts = counts_with_16

    if target_budget < full_min_budget:
        mode = "reduced_no_16"
        allow_16bit = False
        search_counts = counts_without_16

    left = 0
    right = num_chunks
    while left < right:
        mid = (left + right) // 2
        budget = dynamiq_budget(*search_counts(mid), num_chunks)
        if budget < target_budget:
            left = mid + 1
        else:
            right = mid

    candidates = sorted({max(0, min(num_chunks, left + delta)) for delta in range(-3, 4)})
    best_counts = min(
        (search_counts(candidate) for candidate in candidates),
        key=lambda counts: abs(dynamiq_budget(*counts, num_chunks) - target_budget),
    )
    count16, count8, count4 = repair_dynamiq_counts(
        *best_counts,
        num_chunks,
        target_budget,
        allow_16bit=allow_16bit,
    )

    sorted_bits = np.full(num_chunks, 2, dtype=np.int16)
    sorted_bits[:count4] = 4
    sorted_bits[:count8] = 8
    sorted_bits[:count16] = 16

    bits_by_chunk = np.empty(num_chunks, dtype=np.int16)
    bits_by_chunk[order] = sorted_bits

    counts_by_bit = {
        bit: int(np.count_nonzero(bits_by_chunk == bit))
        for bit in DYNAMIQ_ALLOWED_BITS
    }
    l816 = count16 if allow_16bit else -1
    achieved_budget = int(np.sum(bits_by_chunk, dtype=np.int64))

    return DynamiQAllocation(
        bits_by_chunk=bits_by_chunk,
        counts_by_bit=counts_by_bit,
        l816=l816,
        l48=count8,
        l24=count4,
        target_budget=target_budget,
        achieved_budget=achieved_budget,
        mode=mode,
    )


def stochastic_quantize(
    lookup_table: LookupTable,
    values: np.ndarray,
    rng: np.random.Generator,
    random_values: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=FLOAT_DTYPE)
    if random_values is None:
        random_values = rng.random(values.shape)
    else:
        random_values = np.asarray(random_values, dtype=np.float64)
        if random_values.shape != values.shape:
            random_values = np.broadcast_to(random_values, values.shape)

    search = np.searchsorted(lookup_table.values, values, side="right")
    left_indices = np.clip(search - 1, 0, lookup_table.values.size - 2)
    right_indices = left_indices + 1

    left_values = lookup_table.values[left_indices]
    right_values = lookup_table.values[right_indices]
    probs = np.clip(
        (values - left_values) / np.maximum(right_values - left_values, FLOAT_DTYPE(EPS)),
        FLOAT_DTYPE(0.0),
        FLOAT_DTYPE(1.0),
    )
    chosen = np.where(random_values < probs, right_indices, left_indices)
    return lookup_table.values[chosen], chosen.astype(np.int64, copy=False)


def decode_state(lookup_table: LookupTable, ps_bits: np.ndarray) -> np.ndarray:
    return lookup_table.values[ps_bits + lookup_table.zero_index]


def round_up_to_power_of_two(values: np.ndarray | np.longdouble | float) -> np.ndarray | np.longdouble:
    array = np.asarray(values, dtype=FLOAT_DTYPE)
    rounded = np.zeros_like(array, dtype=FLOAT_DTYPE)
    positive = array > FLOAT_DTYPE(0.0)
    if not np.any(positive):
        return rounded[()] if rounded.ndim == 0 else rounded

    mantissas, exponents = np.frexp(array[positive])
    rounded_positive = np.ldexp(np.ones_like(mantissas, dtype=FLOAT_DTYPE), exponents)
    rounded_positive = np.where(
        mantissas == FLOAT_DTYPE(0.5),
        rounded_positive / FLOAT_DTYPE(2.0),
        rounded_positive,
    )
    rounded[positive] = rounded_positive.astype(FLOAT_DTYPE, copy=False)
    return rounded[()] if rounded.ndim == 0 else rounded


def maybe_round_dynamic_scale(
    scale: np.ndarray | np.longdouble | float,
    scale_rounding: str,
) -> np.ndarray | np.longdouble:
    if scale_rounding == "exact":
        array = np.asarray(scale, dtype=FLOAT_DTYPE)
        return array[()] if array.ndim == 0 else array
    if scale_rounding == "pow2":
        return round_up_to_power_of_two(scale)
    raise ValueError(f"Unsupported scale rounding mode: {scale_rounding}")


def quantize_rows_with_rowwise_scale(
    rows: np.ndarray,
    lookup_table: LookupTable,
    rng: np.random.Generator,
    scale_rounding: str = "exact",
) -> np.ndarray:
    if rows.size == 0:
        return rows.copy()

    max_abs = np.max(np.abs(rows), axis=1, keepdims=True)
    row_scale = maybe_round_dynamic_scale(max_abs / lookup_table.hard_range_max, scale_rounding)
    safe_scale = np.where(
        max_abs < FLOAT_DTYPE(EPS),
        FLOAT_DTYPE(1.0),
        row_scale,
    )
    normalized = np.divide(rows, safe_scale, out=np.zeros_like(rows), where=safe_scale > 0)
    quantized, _ = stochastic_quantize(lookup_table, normalized, rng)
    quantized *= safe_scale
    quantized[max_abs[:, 0] < FLOAT_DTYPE(EPS)] = FLOAT_DTYPE(0.0)
    return quantized


def stochastic_round_to_symmetric_range(
    values: np.ndarray,
    max_value: int,
    rng: np.random.Generator,
) -> np.ndarray:
    clipped = np.clip(values, -max_value, max_value)
    lower = np.floor(clipped)
    upper = np.ceil(clipped)
    probs = clipped - lower
    rounded = np.where(rng.random(clipped.shape) < probs, upper, lower)
    return np.clip(rounded, -max_value, max_value).astype(np.int64, copy=False)


def quantize_qsgd_values(
    data: np.ndarray,
    config: SaturatingQuantizationConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    normalized = data / config.value_scale
    return stochastic_round_to_symmetric_range(normalized, config.value_max, rng)


def quantize_values_with_scale(
    data: np.ndarray,
    value_max: int,
    value_scale: float | np.longdouble,
    rng: np.random.Generator,
) -> np.ndarray:
    value_scale = FLOAT_DTYPE(value_scale)
    if value_scale <= FLOAT_DTYPE(EPS):
        return np.zeros(data.shape, dtype=np.int64)

    normalized = data / value_scale
    return stochastic_round_to_symmetric_range(normalized, value_max, rng)


def compute_thc_quantization_scale(
    allreduced_absmax: float | np.longdouble,
    gradient_length: int,
) -> FLOAT_DTYPE:
    if gradient_length <= 0:
        raise ValueError("gradient_length must be positive.")

    allreduced_absmax = FLOAT_DTYPE(allreduced_absmax)
    if allreduced_absmax <= FLOAT_DTYPE(EPS):
        return FLOAT_DTYPE(1.0)

    return (
        FLOAT_DTYPE(4.0)
        * allreduced_absmax
        / FLOAT_DTYPE(math.sqrt(float(gradient_length)))
    )


def pad_rows_to_power_of_two(rows: np.ndarray, padded_dim: int) -> np.ndarray:
    if rows.shape[1] == padded_dim:
        return rows.astype(FLOAT_DTYPE, copy=False)

    padded = np.zeros((rows.shape[0], padded_dim), dtype=FLOAT_DTYPE)
    padded[:, : rows.shape[1]] = rows
    return padded


def hadamard_transform_rows(rows: np.ndarray) -> np.ndarray:
    transformed = np.asarray(rows, dtype=FLOAT_DTYPE).copy()
    width = transformed.shape[1]
    if width == 1:
        return transformed

    h = 1
    while h < width:
        transformed = transformed.reshape(-1, width // (2 * h), 2 * h)
        left = transformed[:, :, :h].copy()
        right = transformed[:, :, h : 2 * h].copy()
        transformed[:, :, :h] = left + right
        transformed[:, :, h : 2 * h] = left - right
        transformed = transformed.reshape(-1, width)
        h *= 2

    transformed /= FLOAT_DTYPE(math.sqrt(width))
    return transformed


def random_sign_diagonal(padded_dim: int, rng: np.random.Generator) -> np.ndarray:
    signs = rng.integers(0, 2, size=padded_dim, endpoint=False)
    return np.where(signs == 0, FLOAT_DTYPE(-1.0), FLOAT_DTYPE(1.0))


def build_fp8_e4m3fn_positive_values() -> np.ndarray:
    bias = 7
    positive_values = [FLOAT_DTYPE(0.0)]

    for mantissa in range(1, 8):
        positive_values.append(FLOAT_DTYPE(mantissa) / FLOAT_DTYPE(8.0) * FLOAT_DTYPE(2.0 ** (1 - bias)))

    for exponent in range(1, 15):
        base = FLOAT_DTYPE(2.0 ** (exponent - bias))
        for mantissa in range(8):
            positive_values.append(base * (FLOAT_DTYPE(1.0) + FLOAT_DTYPE(mantissa) / FLOAT_DTYPE(8.0)))

    base = FLOAT_DTYPE(2.0 ** (15 - bias))
    for mantissa in range(7):
        positive_values.append(base * (FLOAT_DTYPE(1.0) + FLOAT_DTYPE(mantissa) / FLOAT_DTYPE(8.0)))

    return np.array(sorted(set(positive_values)), dtype=FLOAT_DTYPE)


FP8_E4M3FN_POSITIVE_VALUES = build_fp8_e4m3fn_positive_values()


def quantize_fp8_e4m3fn(
    values: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    values = np.asarray(values, dtype=FLOAT_DTYPE)
    magnitudes = np.abs(values)
    search = np.searchsorted(FP8_E4M3FN_POSITIVE_VALUES, magnitudes, side="left")
    right_indices = np.clip(search, 0, FP8_E4M3FN_POSITIVE_VALUES.size - 1)
    left_indices = np.clip(right_indices - 1, 0, FP8_E4M3FN_POSITIVE_VALUES.size - 1)

    left_values = FP8_E4M3FN_POSITIVE_VALUES[left_indices]
    right_values = FP8_E4M3FN_POSITIVE_VALUES[right_indices]

    left_prob = magnitudes - left_values
    right_prob = right_values - magnitudes

    random_values = np.random.random(magnitudes.shape) if rng is None else rng.random(magnitudes.shape)
    choose_right = random_values < (left_prob / np.maximum(left_prob + right_prob, FLOAT_DTYPE(EPS)))
    # choose_right = (magnitudes - left_values) > (right_values - magnitudes)
    quantized_magnitudes = np.where(choose_right, right_values, left_values)
    return np.copysign(quantized_magnitudes, values).astype(FLOAT_DTYPE, copy=False)


def correlated_uniforms(
    rng: np.random.Generator,
    bucket_size: int,
    n: int,
) -> np.ndarray:
    gamma = rng.random((bucket_size, n)) / max(n, 1)
    base = np.zeros((bucket_size, n), dtype=np.float64)
    for bucket_idx in range(bucket_size):
        if n == 1:
            ordering = np.array([0.5], dtype=np.float64)
        else:
            ordering = np.arange(n, dtype=np.float64) / (n)
        rng.shuffle(ordering)
        base[bucket_idx] = ordering

    return np.minimum(base + gamma, np.nextafter(1.0, 0.0))


def correlated_uniforms_chunks(
    rng: np.random.Generator,
    num_chunks: int,
    bucket_size: int,
    n: int,
) -> np.ndarray:
    gamma = rng.random((num_chunks, bucket_size, n)) / max(n, 1)
    base = np.zeros((num_chunks, bucket_size, n), dtype=np.float64)
    if n == 1:
        base.fill(0.5)
        return np.minimum(base + gamma, np.nextafter(1.0, 0.0))

    template = np.arange(n, dtype=np.float64) / (n)
    for chunk_idx in range(num_chunks):
        for bucket_idx in range(bucket_size):
            ordering = template.copy()
            rng.shuffle(ordering)
            base[chunk_idx, bucket_idx] = ordering

    return np.minimum(base + gamma, np.nextafter(1.0, 0.0))


def subtract_bucket_mean(data: np.ndarray) -> tuple[np.ndarray, FLOAT_DTYPE]:
    bucket_means = np.mean(data, axis=1, keepdims=True, dtype=FLOAT_DTYPE)
    centered_data = data - bucket_means
    summed_bucket_mean = FLOAT_DTYPE(np.sum(bucket_means, dtype=FLOAT_DTYPE))
    return centered_data, summed_bucket_mean


def simulate_fixed_range_downsampling(
    data: np.ndarray,
    lookup_table: LookupTable,
    rng: np.random.Generator,
) -> np.ndarray:
    n, bucket_size = data.shape
    input_scale = FLOAT_DTYPE(INPUT_ABS_MAX) / lookup_table.hard_range_max
    normalized_inputs = data / input_scale
    quantized_inputs, _ = stochastic_quantize(lookup_table, normalized_inputs, rng)

    ps_bits = np.zeros(bucket_size, dtype=np.int64)
    downsampling_pow = 0

    for step_idx in range(n):
        decoded_state = decode_state(lookup_table, ps_bits)
        prefix_sum = decoded_state + quantized_inputs[step_idx] / FLOAT_DTYPE(2.0**downsampling_pow)

        quantized_prefix, indices = stochastic_quantize(lookup_table, prefix_sum, rng)
        hit_edge = (indices == 0) | (indices == lookup_table.values.size - 1)
        hard_overflow = (prefix_sum >= lookup_table.rounding_max) | (
            prefix_sum <= -lookup_table.rounding_max
        )

        if np.any(hit_edge | hard_overflow):
            downsampling_pow += 1
            prefix_before_rescale = np.where(hit_edge, quantized_prefix, prefix_sum)
            prefix_sum = prefix_before_rescale / FLOAT_DTYPE(2.0)
            _, indices = stochastic_quantize(lookup_table, prefix_sum, rng)

        ps_bits = indices - lookup_table.zero_index

    return decode_state(lookup_table, ps_bits) * FLOAT_DTYPE(2.0**downsampling_pow) * input_scale


def simulate_dynamic_downsampling(
    data: np.ndarray,
    lookup_table: LookupTable,
    rng: np.random.Generator,
    correlated: bool = False,
    monotonic: bool = False,
    scale_rounding: str = "exact",
) -> np.ndarray:
    n, bucket_size = data.shape
    ps_bits = np.zeros(bucket_size, dtype=np.int64)
    scale = FLOAT_DTYPE(0.0)
    correlated_randoms = correlated_uniforms(rng, bucket_size, n) if correlated else None

    for step_idx in range(n - 1):
        decoded_sum = decode_state(lookup_table, ps_bits) * scale + data[step_idx]
        max_abs = np.max(np.abs(decoded_sum))
        if max_abs < FLOAT_DTYPE(EPS):
            continue

        next_scale = maybe_round_dynamic_scale(max_abs / lookup_table.hard_range_max, scale_rounding)
        if monotonic:
            next_scale = max(scale, next_scale)

        random_values = None if correlated_randoms is None else correlated_randoms[:, step_idx]
        _, indices = stochastic_quantize(
            lookup_table,
            decoded_sum / next_scale,
            rng,
            random_values=random_values,
        )
        ps_bits = indices - lookup_table.zero_index
        scale = next_scale

    return decode_state(lookup_table, ps_bits) * scale + data[n - 1]


def simulate_dynamic_downsampling_chunks(
    data: np.ndarray,
    lookup_table: LookupTable,
    rng: np.random.Generator,
    correlated: bool = False,
    monotonic: bool = False,
    scale_rounding: str = "exact",
) -> np.ndarray:
    num_chunks, n, bucket_size = data.shape
    ps_bits = np.zeros((num_chunks, bucket_size), dtype=np.int64)
    scale = np.zeros((num_chunks, 1), dtype=FLOAT_DTYPE)
    correlated_randoms = (
        correlated_uniforms_chunks(rng, num_chunks, bucket_size, n) if correlated else None
    )

    for step_idx in range(n - 1):
        decoded_sum = decode_state(lookup_table, ps_bits) * scale + data[:, step_idx, :]
        max_abs = np.max(np.abs(decoded_sum), axis=1, keepdims=True)
        active = max_abs[:, 0] >= FLOAT_DTYPE(EPS)
        if not np.any(active):
            continue

        next_scale = maybe_round_dynamic_scale(max_abs / lookup_table.hard_range_max, scale_rounding)
        if monotonic:
            next_scale = np.maximum(scale, next_scale)

        safe_scale = np.where(active[:, None], next_scale, FLOAT_DTYPE(1.0))
        random_values = None
        if correlated_randoms is not None:
            random_values = correlated_randoms[:, :, step_idx]

        _, indices = stochastic_quantize(
            lookup_table,
            np.divide(decoded_sum, safe_scale, out=np.zeros_like(decoded_sum), where=safe_scale > 0),
            rng,
            random_values=random_values,
        )
        ps_bits = np.where(active[:, None], indices - lookup_table.zero_index, ps_bits)
        scale = np.where(active[:, None], next_scale, scale)

    return decode_state(lookup_table, ps_bits) * scale + data[:, n - 1, :]


def simulate_butterfly_dynamic_range(
    data: np.ndarray,
    lookup_table: LookupTable,
    rng: np.random.Generator,
    scale_rounding: str = "exact",
) -> np.ndarray:
    current = data.copy()
    while current.shape[0] > 1:
        pair_count = current.shape[0] // 2
        left = current[0 : 2 * pair_count : 2]
        right = current[1 : 2 * pair_count : 2]
        reduced = quantize_rows_with_rowwise_scale(
            left,
            lookup_table,
            rng,
            scale_rounding=scale_rounding,
        ) + right

        if current.shape[0] % 2 == 1:
            current = np.concatenate((reduced, current[-1:]), axis=0)
        else:
            current = reduced

    return quantize_rows_with_rowwise_scale(
        current[:1],
        lookup_table,
        rng,
        scale_rounding=scale_rounding,
    )[0]


def simulate_butterfly_dynamic_range_chunks(
    data: np.ndarray,
    lookup_table: LookupTable,
    rng: np.random.Generator,
    scale_rounding: str = "exact",
) -> np.ndarray:
    current = data.copy()
    num_chunks = current.shape[0]
    bucket_size = current.shape[2]

    while current.shape[1] > 1:
        pair_count = current.shape[1] // 2
        left = current[:, 0 : 2 * pair_count : 2, :]
        right = current[:, 1 : 2 * pair_count : 2, :]
        quantized_left = quantize_rows_with_rowwise_scale(
            left.reshape(-1, bucket_size),
            lookup_table,
            rng,
            scale_rounding=scale_rounding,
        ).reshape(num_chunks, pair_count, bucket_size)
        reduced = quantized_left + right

        if current.shape[1] % 2 == 1:
            current = np.concatenate((reduced, current[:, -1:, :]), axis=1)
        else:
            current = reduced

    return quantize_rows_with_rowwise_scale(
        current[:, 0, :],
        lookup_table,
        rng,
        scale_rounding=scale_rounding,
    )


def simulate_mxfp8_e4m3_aggregation(
    data: np.ndarray,
    lookup_table: LookupTable,
    rng: np.random.Generator,
) -> np.ndarray:
    quantized_values = data # quantize_rows_with_rowwise_scale(data, lookup_table, rng)
    if quantized_values.size == 0:
        return np.zeros(data.shape[1], dtype=FLOAT_DTYPE)

    max_abs = FLOAT_DTYPE(np.max(np.abs(quantized_values), initial=FLOAT_DTYPE(0.0)))
    if max_abs < FLOAT_DTYPE(EPS):
        return np.zeros(data.shape[1], dtype=FLOAT_DTYPE)

    safe_scale = MXFP8_E4M3_MAX / (FLOAT_DTYPE(data.shape[0]) * max_abs)
    scaled_values = quantized_values * safe_scale
    partial_sum = np.zeros(data.shape[1], dtype=FLOAT_DTYPE)

    for step_idx in range(data.shape[0]):
        partial_sum = quantize_fp8_e4m3fn(partial_sum, rng)
        partial_sum = partial_sum + scaled_values[step_idx]

    partial_sum = quantize_fp8_e4m3fn(partial_sum, rng)
    return partial_sum / safe_scale


def mxfp8_e4m3_chunk_scale(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    max_abs = np.max(np.abs(data), axis=(1, 2), keepdims=True)
    active = max_abs[:, 0, 0] >= FLOAT_DTYPE(EPS)
    safe_scale = np.zeros_like(max_abs, dtype=FLOAT_DTYPE)
    safe_scale[active] = MXFP8_E4M3_MAX / (FLOAT_DTYPE(data.shape[1]) * max_abs[active]) #  * 5 #Wenchen: To check
    return safe_scale, active


def simulate_mxfp8_e4m3_sequential_aggregation_chunks(
    data: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    quantized_values = data
    if quantized_values.size == 0:
        return np.zeros((data.shape[0], data.shape[2]), dtype=FLOAT_DTYPE)

    safe_scale, active = mxfp8_e4m3_chunk_scale(quantized_values)
    scaled_values = quantized_values * safe_scale
    partial_sum = np.zeros((data.shape[0], data.shape[2]), dtype=FLOAT_DTYPE)

    for step_idx in range(data.shape[1]):
        partial_sum = quantize_fp8_e4m3fn(partial_sum, rng)
        partial_sum = np.clip(partial_sum + scaled_values[:, step_idx, :], -MXFP8_E4M3_MAX, MXFP8_E4M3_MAX)

    partial_sum = quantize_fp8_e4m3fn(partial_sum, rng)
    estimate = np.zeros_like(partial_sum)
    estimate[active] = partial_sum[active] / safe_scale[active, 0, :]
    return estimate


def simulate_mxfp8_e4m3_aggregation_chunks(
    data: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    if data.size == 0:
        return np.zeros((data.shape[0], data.shape[2]), dtype=FLOAT_DTYPE)

    safe_scale, active = mxfp8_e4m3_chunk_scale(data)
    current = data * safe_scale
    bucket_size = data.shape[2]

    while current.shape[1] > 1:
        pair_count = current.shape[1] // 2
        left = current[:, 0 : 2 * pair_count : 2, :]
        right = current[:, 1 : 2 * pair_count : 2, :]
        quantized_left = quantize_fp8_e4m3fn(
            left.reshape(-1, bucket_size),
            rng,
        ).reshape(data.shape[0], pair_count, bucket_size)
        reduced = np.clip(
            quantized_left + right,
            -MXFP8_E4M3_MAX,
            MXFP8_E4M3_MAX,
        )

        if current.shape[1] % 2 == 1:
            current = np.concatenate((reduced, current[:, -1:, :]), axis=1)
        else:
            current = reduced

    partial_sum = quantize_fp8_e4m3fn(current[:, 0, :], rng)
    estimate = np.zeros_like(partial_sum)
    estimate[active] = partial_sum[active] / safe_scale[active, 0, :]
    return estimate


def simulate_qsgd_saturated(
    data: np.ndarray,
    config: SaturatingQuantizationConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    quantized_values = quantize_qsgd_values(data, config, rng)
    partial_sum = np.zeros(data.shape[1], dtype=np.int64)

    for step_idx in range(data.shape[0]):
        partial_sum = np.clip(
            partial_sum + quantized_values[step_idx],
            -config.accumulator_max,
            config.accumulator_max,
        )

    return partial_sum.astype(FLOAT_DTYPE) * config.value_scale


def simulate_thc_saturated(
    data: np.ndarray,
    config: SaturatingQuantizationConfig,
    rng: np.random.Generator,
    quantization_scale: float | np.longdouble | None = None,
    gradient_length: int | None = None,
) -> np.ndarray:
    if gradient_length is None:
        gradient_length = data.shape[1]
    if quantization_scale is None:
        allreduced_absmax = np.max(np.abs(data), initial=FLOAT_DTYPE(0.0))
        quantization_scale = compute_thc_quantization_scale(
            allreduced_absmax,
            gradient_length,
        )

    padded_data = pad_rows_to_power_of_two(data, config.hadamard_dim)
    random_diagonal = random_sign_diagonal(config.hadamard_dim, rng)
    transformed = hadamard_transform_rows(padded_data * random_diagonal)
    quantized_values = quantize_values_with_scale(
        transformed,
        config.value_max,
        quantization_scale,
        rng,
    )

    partial_sum = np.zeros(config.hadamard_dim, dtype=FLOAT_DTYPE)
    for step_idx in range(quantized_values.shape[0]):
        partial_sum = np.clip(
            partial_sum + quantized_values[step_idx],
            -FLOAT_DTYPE(config.accumulator_max),
            FLOAT_DTYPE(config.accumulator_max),
        )

    recovered = hadamard_transform_rows(partial_sum.reshape(1, -1))[0] * random_diagonal
    return recovered[: data.shape[1]] * FLOAT_DTYPE(quantization_scale)


def pad_chunk_rows_to_power_of_two(chunks: np.ndarray, padded_dim: int) -> np.ndarray:
    if chunks.shape[2] == padded_dim:
        return chunks.astype(FLOAT_DTYPE, copy=False)

    padded = np.zeros((chunks.shape[0], chunks.shape[1], padded_dim), dtype=FLOAT_DTYPE)
    padded[:, :, : chunks.shape[2]] = chunks
    return padded


def transform_thc_chunks(
    data: np.ndarray,
    config: SaturatingQuantizationConfig,
    rng: np.random.Generator,
    quantization_scale: float | np.longdouble | None = None,
    gradient_length: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if gradient_length is None:
        gradient_length = data.shape[0] * data.shape[2]
    if quantization_scale is None:
        allreduced_absmax = np.max(np.abs(data), initial=FLOAT_DTYPE(0.0))
        quantization_scale = compute_thc_quantization_scale(
            allreduced_absmax,
            gradient_length,
        )

    padded_data = pad_chunk_rows_to_power_of_two(data, config.hadamard_dim)
    random_diagonal = random_sign_diagonal(config.hadamard_dim * data.shape[0], rng).reshape(
        data.shape[0],
        config.hadamard_dim,
    )
    transformed = hadamard_transform_rows(
        (padded_data * random_diagonal[:, None, :]).reshape(-1, config.hadamard_dim)
    ).reshape(data.shape[0], data.shape[1], config.hadamard_dim)
    quantized_values = quantize_values_with_scale(
        transformed,
        config.value_max,
        quantization_scale,
        rng,
    )
    return quantized_values, random_diagonal


def simulate_thc_saturated_sequential_chunks(
    data: np.ndarray,
    config: SaturatingQuantizationConfig,
    rng: np.random.Generator,
    quantization_scale: float | np.longdouble | None = None,
    gradient_length: int | None = None,
) -> np.ndarray:
    if gradient_length is None:
        gradient_length = data.shape[0] * data.shape[2]
    if quantization_scale is None:
        allreduced_absmax = np.max(np.abs(data), initial=FLOAT_DTYPE(0.0))
        quantization_scale = compute_thc_quantization_scale(
            allreduced_absmax,
            gradient_length,
        )

    quantized_values, random_diagonal = transform_thc_chunks(
        data,
        config,
        rng,
        quantization_scale=quantization_scale,
        gradient_length=gradient_length,
    )

    partial_sum = np.zeros((data.shape[0], config.hadamard_dim), dtype=FLOAT_DTYPE)
    for step_idx in range(quantized_values.shape[1]):
        partial_sum = np.clip(
            partial_sum + quantized_values[:, step_idx, :],
            -FLOAT_DTYPE(config.accumulator_max),
            FLOAT_DTYPE(config.accumulator_max),
        )

    recovered = hadamard_transform_rows(partial_sum) * random_diagonal
    return recovered[:, : data.shape[2]] * FLOAT_DTYPE(quantization_scale)


def simulate_thc_saturated_chunks(
    data: np.ndarray,
    config: SaturatingQuantizationConfig,
    rng: np.random.Generator,
    quantization_scale: float | np.longdouble | None = None,
    gradient_length: int | None = None,
) -> np.ndarray:
    if gradient_length is None:
        gradient_length = data.shape[0] * data.shape[2]
    if quantization_scale is None:
        allreduced_absmax = np.max(np.abs(data), initial=FLOAT_DTYPE(0.0))
        quantization_scale = compute_thc_quantization_scale(
            allreduced_absmax,
            gradient_length,
        )

    quantized_values, random_diagonal = transform_thc_chunks(
        data,
        config,
        rng,
        quantization_scale=quantization_scale,
        gradient_length=gradient_length,
    )
    current = quantized_values
    clip_min = -FLOAT_DTYPE(config.accumulator_max)
    clip_max = FLOAT_DTYPE(config.accumulator_max)

    while current.shape[1] > 1:
        pair_count = current.shape[1] // 2
        left = current[:, 0 : 2 * pair_count : 2, :]
        right = current[:, 1 : 2 * pair_count : 2, :]
        reduced = np.clip(left + right, clip_min, clip_max)

        if current.shape[1] % 2 == 1:
            current = np.concatenate((reduced, current[:, -1:, :]), axis=1)
        else:
            current = reduced

    partial_sum = current[:, 0, :]
    recovered = hadamard_transform_rows(partial_sum) * random_diagonal
    return recovered[:, : data.shape[2]] * FLOAT_DTYPE(quantization_scale)


def compute_nmse(
    reference_sum: np.ndarray,
    estimate: np.ndarray,
    input_energy: FLOAT_DTYPE,
) -> float:
    error = reference_sum - estimate
    return float(np.sum((error * error), dtype=FLOAT_DTYPE) / input_energy)


def compute_vnmse(
    reference_sum: np.ndarray,
    estimate: np.ndarray,
    reference_energy: FLOAT_DTYPE,
) -> float:
    error = reference_sum - estimate
    return float(np.sum((error * error), dtype=FLOAT_DTYPE) / reference_energy)


def compute_biased_error(reference_sum: np.ndarray, estimate: np.ndarray) -> float:
    error = reference_sum - estimate
    error_sum = np.sum(error, dtype=FLOAT_DTYPE)
    estimate_norm = np.sqrt(np.sum(estimate * estimate, dtype=FLOAT_DTYPE))
    return float(np.abs(error_sum) / (estimate_norm + FLOAT_DTYPE(EPS)))


def reduce_strategy_for_methods(quantizer: str, methods: list[str]) -> str | None:
    if quantizer == "MXFP8":
        selected = {
            "sequential"
            for method in methods
            if method == "mxfp8_e4m3"
        }
        selected.update(
            "butterfly"
            for method in methods
            if method == "mxfp8_e4m3_butterfly"
        )
    elif quantizer == "THC":
        selected = {
            "sequential"
            for method in methods
            if method == "thc_saturated"
        }
        selected.update(
            "butterfly"
            for method in methods
            if method == "thc_saturated_butterfly"
        )
    else:
        return None

    if len(selected) == 1:
        return next(iter(selected))
    if len(selected) > 1:
        return "mixed"
    return None


def dynamiq_input_distribution_description(args: argparse.Namespace) -> str:
    if args.input_distribution == "lognormal":
        return (
            f"input_distribution=lognormal; "
            f"lognormal center={args.lognormal_center}, sigma={args.lognormal_sigma}"
        )
    if args.input_distribution == "double_lognormal":
        return (
            "input_distribution=double_lognormal; "
            f"log_norm_weights={DOUBLE_LOGNORMAL_WEIGHTS}; "
            f"log_norm_means={DOUBLE_LOGNORMAL_LOG_NORM_MEANS}; "
            f"log_norm_variances={DOUBLE_LOGNORMAL_LOG_NORM_VARIANCES}; "
            f"scale_dimension={args.bucket_size}"
        )
    return f"input_distribution={args.input_distribution}"


def build_same_bitrate_records(
    args: argparse.Namespace,
    emit_records: bool = False,
    progress: WorkloadProgress | None = None,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    requested_methods = list(args.methods)
    requested_quantizers = list(args.quantizers)

    if not any(
        QUANTIZER_METHODS[quantizer].intersection(requested_methods)
        for quantizer in requested_quantizers
    ):
        raise ValueError("No valid quantizer/method combinations were requested.")

    for n, schedule, bit_equiv, levels, num_trials in build_simulation_points(args):
        specs: list[SimulationSpec] = []
        for quantizer in requested_quantizers:
            if not QUANTIZER_METHODS[quantizer].intersection(requested_methods):
                continue

            if quantizer in {"QSGD", "THC"}:
                quantizer_bit_equiv = bit_equiv if args.bit_sweep else bit_equiv + 0.5
                quantizer_levels = bits_to_levels(quantizer_bit_equiv)
                specs.append(
                    SimulationSpec(
                        schedule=schedule,
                        quantizer=quantizer,
                        bit_equiv=quantizer_bit_equiv,
                        levels=quantizer_levels,
                        saturating_config=build_saturating_quantization_config(
                            quantizer_bit_equiv,
                            n,
                            args.bucket_size,
                            value_bits_override=(
                                THC_INPUT_VALUE_BITS if quantizer == "THC" else None
                            ),
                        ),
                    )
                )
            elif quantizer == "MXFP8":
                specs.append(
                    SimulationSpec(
                        schedule=schedule,
                        quantizer=quantizer,
                        bit_equiv=8.0,
                        levels=0,
                    )
                )
            else:
                specs.append(
                    SimulationSpec(
                        schedule=schedule,
                        quantizer=quantizer,
                        bit_equiv=bit_equiv,
                        levels=levels,
                        lookup_table=build_lookup_table(
                            quantizer=quantizer,
                            levels=levels,
                            bit_equiv=bit_equiv,
                        ),
                    )
                )

        nmse_accumulators: dict[tuple[str, str, float], dict[str, float]] = {}
        vnmse_accumulators: dict[tuple[str, str, float], dict[str, float]] = {}
        biased_error_accumulators: dict[tuple[str, str, float], dict[str, float]] = {}
        for spec in specs:
            spec_key = (spec.schedule.name, spec.quantizer, spec.bit_equiv)
            nmse_accumulators[spec_key] = {
                method: 0.0
                for method in requested_methods
                if method in QUANTIZER_METHODS[spec.quantizer]
            }
            vnmse_accumulators[spec_key] = {
                method: 0.0
                for method in requested_methods
                if method in QUANTIZER_METHODS[spec.quantizer]
            }
            biased_error_accumulators[spec_key] = {
                method: 0.0
                for method in requested_methods
                if method in QUANTIZER_METHODS[spec.quantizer]
            }

        for trial_idx in range(num_trials):
            data_rng = np.random.default_rng(np.random.SeedSequence([args.seed, n, trial_idx, 0]))
            data = sample_input_data(data_rng, n, args.bucket_size)

            centered_data, summed_bucket_mean = subtract_bucket_mean(data)
            reference_sum = np.sum(data, axis=0, dtype=FLOAT_DTYPE)
            input_energy = np.sum(data * data, dtype=FLOAT_DTYPE) + FLOAT_DTYPE(EPS)
            reference_energy = np.sum(reference_sum * reference_sum, dtype=FLOAT_DTYPE) + FLOAT_DTYPE(EPS)
            if progress is not None:
                progress.advance(
                    label=f"same-bitrate n={n} trial={trial_idx + 1}/{num_trials} prepared"
                )

            for schedule_idx, spec in enumerate(specs):
                supported_methods = [
                    method for method in requested_methods if method in QUANTIZER_METHODS[spec.quantizer]
                ]
                if not supported_methods:
                    continue

                child_seeds = np.random.SeedSequence(
                    [args.seed, n, trial_idx, schedule_idx + 1, spec.levels]
                ).spawn(len(supported_methods))
                spec_key = (spec.schedule.name, spec.quantizer, spec.bit_equiv)
                nmse_metrics = nmse_accumulators[spec_key]
                vnmse_metrics = vnmse_accumulators[spec_key]
                biased_error_metrics = biased_error_accumulators[spec_key]

                for method_name, child_seed in zip(supported_methods, child_seeds):
                    method_rng = np.random.default_rng(child_seed)

                    if method_name == "qsgd_saturated":
                        estimate = simulate_qsgd_saturated(data, spec.saturating_config, method_rng)
                    elif method_name == "thc_saturated":
                        estimate = simulate_thc_saturated(data, spec.saturating_config, method_rng)
                    elif method_name == "thc_saturated_butterfly":
                        estimate = simulate_thc_saturated_chunks(
                            data.reshape(1, n, args.bucket_size),
                            spec.saturating_config,
                            method_rng,
                        )[0]
                    elif method_name == "mxfp8_e4m3":
                        estimate = simulate_mxfp8_e4m3_aggregation(
                            centered_data,
                            spec.lookup_table,
                            method_rng,
                        )
                        estimate = estimate + summed_bucket_mean
                    elif method_name == "mxfp8_e4m3_butterfly":
                        estimate = simulate_mxfp8_e4m3_aggregation_chunks(
                            centered_data.reshape(1, n, args.bucket_size),
                            method_rng,
                        )[0]
                        estimate = estimate + summed_bucket_mean
                    else:
                        lookup_table = spec.lookup_table
                        if method_name == "fixed_range":
                            estimate = simulate_fixed_range_downsampling(
                                centered_data,
                                lookup_table,
                                method_rng,
                            )
                        elif method_name == "dynamic_range":
                            estimate = simulate_dynamic_downsampling(
                                centered_data,
                                lookup_table,
                                method_rng,
                                scale_rounding=args.dynamic_range_scale_rounding,
                            )
                        elif method_name == "dynamic_correlated":

                            estimate = simulate_dynamic_downsampling(
                                centered_data,
                                lookup_table,
                                method_rng,
                                correlated=True,
                                scale_rounding=args.dynamic_correlated_scale_rounding,
                            )
                        else:
                            estimate = simulate_butterfly_dynamic_range(
                                centered_data,
                                lookup_table,
                                method_rng,
                                scale_rounding=args.butterfly_scale_rounding,
                            )

                        estimate = estimate + summed_bucket_mean

                    nmse_metrics[method_name] += compute_nmse(reference_sum, estimate, input_energy)
                    vnmse_metrics[method_name] += compute_vnmse(
                        reference_sum,
                        estimate,
                        reference_energy,
                    )
                    biased_error_metrics[method_name] += compute_biased_error(
                        reference_sum,
                        estimate,
                    )
                    if progress is not None:
                        progress.advance(
                            label=(
                                f"same-bitrate n={n} trial={trial_idx + 1}/{num_trials} "
                                f"{spec.quantizer}/{method_name}"
                            )
                        )

        for spec in specs:
            metric_values: dict[str, float | None] = {}
            spec_key = (spec.schedule.name, spec.quantizer, spec.bit_equiv)
            for method in requested_methods:
                if method in QUANTIZER_METHODS[spec.quantizer]:
                    metric_values[f"{method}_nmse"] = (
                        nmse_accumulators[spec_key][method] / num_trials
                    )
                    metric_values[f"{method}_vnmse"] = (
                        vnmse_accumulators[spec_key][method] / num_trials
                    )
                    metric_values[f"{method}_biased_error"] = (
                        biased_error_accumulators[spec_key][method] / num_trials
                    )
                else:
                    metric_values[f"{method}_nmse"] = None
                    metric_values[f"{method}_vnmse"] = None
                    metric_values[f"{method}_biased_error"] = None

            record = {
                "n": n,
                "schedule": spec.schedule.name,
                "schedule_desc": spec.schedule.description,
                "quantizer": spec.quantizer,
                "bit_equiv": round(spec.bit_equiv, 6),
                "levels": spec.levels,
                "mee_error_rate": (
                    None if spec.mee_error_rate is None else round(spec.mee_error_rate, 6)
                ),
                "prequant_bits": (
                    None if spec.saturating_config is None else spec.saturating_config.value_bits
                ),
                "prequant_levels": (
                    None if spec.saturating_config is None else spec.saturating_config.value_levels
                ),
                "accumulator_max": (
                    None if spec.saturating_config is None else spec.saturating_config.accumulator_max
                ),
                "hadamard_dim": (
                    None if spec.saturating_config is None else spec.saturating_config.hadamard_dim
                ),
                "dynamic_range_scale_rounding": args.dynamic_range_scale_rounding,
                "dynamic_correlated_scale_rounding": args.dynamic_correlated_scale_rounding,
                "butterfly_scale_rounding": args.butterfly_scale_rounding,
                "mxfp8_reduce_strategy": reduce_strategy_for_methods(
                    "MXFP8",
                    requested_methods,
                ) if spec.quantizer == "MXFP8" else None,
                "thc_reduce_strategy": reduce_strategy_for_methods(
                    "THC",
                    requested_methods,
                ) if spec.quantizer == "THC" else None,
                "trials": num_trials,
                **metric_values,
            }
            records.append(record)
            if emit_records:
                print_record(record, requested_methods)

    return records


def build_dynamiq_records_for_n(
    args: argparse.Namespace,
    n: int,
    emit_records: bool = False,
    progress: WorkloadProgress | None = None,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    requested_methods = list(args.methods)
    requested_quantizers = list(args.quantizers)
    target_bits_values = [float(bits) for bits in args.dynamiq_bits]
    dynamiq_payload_bits_by_target = {
        target_bits: target_bits - args.dynamiq_headroom_bits
        for target_bits in target_bits_values
    }
    if n <= 0:
        raise ValueError("N must be positive.")

    num_chunks = args.num_chunks
    batches = iter_chunk_batches(num_chunks, args.chunk_batch_size)
    num_trials = trial_count_for_n(n, args.trials, args.base_trials, args.trial_divisor)

    dynamiq_quantizers = [
        quantizer for quantizer in requested_quantizers if quantizer in {"AEE", "MEE"}
    ]
    dynamiq_methods = [
        method
        for method in requested_methods
        if method in {"dynamic_range", "dynamic_correlated", "butterfly"}
    ]
    mxfp8_methods = [
        method
        for method in requested_methods
        if method in QUANTIZER_METHODS["MXFP8"]
    ]
    thc_methods = [
        method
        for method in requested_methods
        if method in QUANTIZER_METHODS["THC"]
    ]
    run_mxfp8 = "MXFP8" in requested_quantizers and bool(mxfp8_methods)
    run_thc = "THC" in requested_quantizers and bool(thc_methods)

    if not dynamiq_quantizers and not run_mxfp8 and not run_thc:
        raise ValueError("No valid DynamiQ quantizer/method combinations were requested.")

    for target_bits in target_bits_values:
        dynamiq_payload_bits = dynamiq_payload_bits_by_target[target_bits]
        if dynamiq_payload_bits < min(DYNAMIQ_ALLOWED_BITS):
            raise ValueError(
                f"DynamiQ target bits {target_bits} minus headroom "
                f"{args.dynamiq_headroom_bits} leaves only {dynamiq_payload_bits} bits, "
                f"below the minimum allocatable {min(DYNAMIQ_ALLOWED_BITS)} bits."
            )
        raw_payload_budget = dynamiq_payload_bits * num_chunks
        if abs(raw_payload_budget - round(raw_payload_budget)) > 1e-8:
            raise ValueError(
                f"DynamiQ payload bits {dynamiq_payload_bits} "
                f"(target {target_bits} - headroom {args.dynamiq_headroom_bits}) "
                f"must produce an integer total budget with num_chunks={num_chunks}."
            )
        if int(round(raw_payload_budget)) % 2 != 0:
            raise ValueError(
                f"DynamiQ payload bits {dynamiq_payload_bits} produces an odd total "
                "budget with even bit-widths."
            )

    lookup_tables = {
        quantizer: {
            bits: build_lookup_table(
                quantizer=quantizer,
                levels=bits_to_levels(float(bits)),
                bit_equiv=float(bits),
            )
            for bits in DYNAMIQ_ALLOWED_BITS
        }
        for quantizer in dynamiq_quantizers
    }
    thc_configs = {
        target_bits: build_saturating_quantization_config(
            target_bits,
            n,
            args.bucket_size,
            value_bits_override=THC_INPUT_VALUE_BITS,
        )
        for target_bits in target_bits_values
    }

    metric_keys: list[tuple[float, str]] = []
    for target_bits in target_bits_values:
        metric_keys.extend((target_bits, quantizer) for quantizer in dynamiq_quantizers)
        if run_mxfp8:
            metric_keys.append((target_bits, "MXFP8"))
        if run_thc:
            metric_keys.append((target_bits, "THC"))

    nmse_accumulators: dict[tuple[float, str], dict[str, float]] = {}
    vnmse_accumulators: dict[tuple[float, str], dict[str, float]] = {}
    biased_error_accumulators: dict[tuple[float, str], dict[str, float]] = {}
    for target_bits, quantizer in metric_keys:
        supported = [
            method for method in requested_methods if method in QUANTIZER_METHODS[quantizer]
        ]
        nmse_accumulators[(target_bits, quantizer)] = {method: 0.0 for method in supported}
        vnmse_accumulators[(target_bits, quantizer)] = {method: 0.0 for method in supported}
        biased_error_accumulators[(target_bits, quantizer)] = {
            method: 0.0 for method in supported
        }

    allocation_count_sums = {
        target_bits: {bits: 0 for bits in DYNAMIQ_ALLOWED_BITS}
        for target_bits in target_bits_values
    }
    allocation_boundary_sums = {
        target_bits: {"l816": 0, "l48": 0, "l24": 0}
        for target_bits in target_bits_values
    }
    allocation_mode_counts = {
        target_bits: {"full": 0, "reduced_no_16": 0}
        for target_bits in target_bits_values
    }

    if progress is None:
        print(f"Starting experiments for n = {n}")

    for trial_idx in range(num_trials):
        if progress is None:
            print("trial_idx", trial_idx, "of", num_trials, "for n =", n)
        scale_rng = np.random.default_rng(np.random.SeedSequence([args.seed, n, trial_idx, 811]))
        scales = sample_dynamiq_scales(
            scale_rng,
            num_chunks,
            args.bucket_size,
            args.input_distribution,
            args.lognormal_center,
            args.lognormal_sigma,
        )
        chunk_energies = np.zeros(num_chunks, dtype=np.float64)
        reference_sums = np.zeros((num_chunks, args.bucket_size), dtype=FLOAT_DTYPE)
        thc_allreduced_absmax = FLOAT_DTYPE(0.0)

        for start, end in batches:
            data = sample_dynamiq_chunk_batch(
                args.seed,
                n,
                args.bucket_size,
                trial_idx,
                start,
                end,
                scales,
            )
            chunk_energies[start:end] = np.asarray(
                np.sum(data * data, axis=(1, 2), dtype=FLOAT_DTYPE),
                dtype=np.float64,
            )
            reference_sums[start:end] = np.sum(data, axis=1, dtype=FLOAT_DTYPE)
            if run_thc:
                bucket_means = np.mean(data, axis=2, keepdims=True, dtype=FLOAT_DTYPE)
                centered_data = data - bucket_means
                batch_absmax = np.max(np.abs(centered_data), initial=FLOAT_DTYPE(0.0))
                thc_allreduced_absmax = max(
                    thc_allreduced_absmax,
                    FLOAT_DTYPE(batch_absmax),
                )
            if progress is not None:
                progress.advance(
                    label=(
                        f"n={n} trial={trial_idx + 1}/{num_trials} "
                        f"scan chunks {end}/{num_chunks}"
                    )
                )

        input_energy = FLOAT_DTYPE(np.sum(chunk_energies, dtype=np.float64)) + FLOAT_DTYPE(EPS)
        reference_energy = np.sum(reference_sums * reference_sums, dtype=FLOAT_DTYPE) + FLOAT_DTYPE(EPS)
        thc_gradient_length = num_chunks * args.bucket_size
        thc_quantization_scale = (
            compute_thc_quantization_scale(thc_allreduced_absmax, thc_gradient_length)
            if run_thc
            else None
        )
        allocations = {
            target_bits: allocate_dynamiq_bits(
                chunk_energies,
                dynamiq_payload_bits_by_target[target_bits],
            )
            for target_bits in target_bits_values
        }

        for target_bits, allocation in allocations.items():
            for bits, count in allocation.counts_by_bit.items():
                allocation_count_sums[target_bits][bits] += count
            allocation_boundary_sums[target_bits]["l816"] += allocation.l816
            allocation_boundary_sums[target_bits]["l48"] += allocation.l48
            allocation_boundary_sums[target_bits]["l24"] += allocation.l24
            allocation_mode_counts[target_bits][allocation.mode] += 1

        trial_error_sums: dict[tuple[float, str, str], FLOAT_DTYPE] = {}
        trial_bias_sums: dict[tuple[float, str, str], FLOAT_DTYPE] = {}
        trial_estimate_energy_sums: dict[tuple[float, str, str], FLOAT_DTYPE] = {}
        for target_bits, quantizer in metric_keys:
            for method in nmse_accumulators[(target_bits, quantizer)]:
                key = (target_bits, quantizer, method)
                trial_error_sums[key] = FLOAT_DTYPE(0.0)
                trial_bias_sums[key] = FLOAT_DTYPE(0.0)
                trial_estimate_energy_sums[key] = FLOAT_DTYPE(0.0)

        for start, end in batches:
            data = sample_dynamiq_chunk_batch(
                args.seed,
                n,
                args.bucket_size,
                trial_idx,
                start,
                end,
                scales,
            )

            bucket_means = np.mean(data, axis=2, keepdims=True, dtype=FLOAT_DTYPE)
            centered_data = data - bucket_means
            summed_bucket_means = np.sum(bucket_means, axis=1, dtype=FLOAT_DTYPE)
            batch_reference = reference_sums[start:end]
            if progress is not None:
                progress.advance(
                    label=(
                        f"n={n} trial={trial_idx + 1}/{num_trials} "
                        f"prepare chunks {end}/{num_chunks}"
                    )
                )

            mxfp8_errors: dict[str, FLOAT_DTYPE] = {}
            mxfp8_bias_sums: dict[str, FLOAT_DTYPE] = {}
            mxfp8_estimate_energy_sums: dict[str, FLOAT_DTYPE] = {}
            if run_mxfp8:
                for method_idx, method_name in enumerate(mxfp8_methods):
                    mxfp8_rng = np.random.default_rng(
                        np.random.SeedSequence(
                            [args.seed, n, trial_idx, start, method_idx, 901]
                        )
                    )
                    if method_name == "mxfp8_e4m3":
                        mxfp8_estimate = (
                            simulate_mxfp8_e4m3_sequential_aggregation_chunks(
                                centered_data,
                                mxfp8_rng,
                            )
                            + summed_bucket_means
                        )
                    else:
                        mxfp8_estimate = (
                            simulate_mxfp8_e4m3_aggregation_chunks(centered_data, mxfp8_rng)
                            + summed_bucket_means
                        )
                    mxfp8_errors[method_name] = np.sum(
                        (batch_reference - mxfp8_estimate) ** 2,
                        dtype=FLOAT_DTYPE,
                    )
                    mxfp8_bias_sums[method_name] = np.sum(
                        batch_reference - mxfp8_estimate,
                        dtype=FLOAT_DTYPE,
                    )
                    mxfp8_estimate_energy_sums[method_name] = np.sum(
                        mxfp8_estimate * mxfp8_estimate,
                        dtype=FLOAT_DTYPE,
                    )
                    if progress is not None:
                        progress.advance(
                            label=(
                                f"n={n} trial={trial_idx + 1}/{num_trials} "
                                f"MXFP8/{method_name} chunks {end}/{num_chunks}"
                            )
                        )

            for target_idx, target_bits in enumerate(target_bits_values):
                allocation = allocations[target_bits]
                batch_bits = allocation.bits_by_chunk[start:end]

                if run_mxfp8:
                    for method_name, mxfp8_error in mxfp8_errors.items():
                        key = (target_bits, "MXFP8", method_name)
                        trial_error_sums[key] += mxfp8_error
                        trial_bias_sums[key] += mxfp8_bias_sums[method_name]
                        trial_estimate_energy_sums[key] += mxfp8_estimate_energy_sums[
                            method_name
                        ]

                if run_thc:
                    for method_idx, method_name in enumerate(thc_methods):
                        thc_rng = np.random.default_rng(
                            np.random.SeedSequence(
                                [args.seed, n, trial_idx, start, target_idx, method_idx, 991]
                            )
                        )
                        if method_name == "thc_saturated":
                            thc_estimate = (
                                simulate_thc_saturated_sequential_chunks(
                                    centered_data,
                                    thc_configs[target_bits],
                                    thc_rng,
                                    quantization_scale=thc_quantization_scale,
                                    gradient_length=thc_gradient_length,
                                )
                                + summed_bucket_means
                            )
                        else:
                            thc_estimate = (
                                simulate_thc_saturated_chunks(
                                    centered_data,
                                    thc_configs[target_bits],
                                    thc_rng,
                                    quantization_scale=thc_quantization_scale,
                                    gradient_length=thc_gradient_length,
                                )
                                + summed_bucket_means
                            )
                        trial_error_sums[(target_bits, "THC", method_name)] += np.sum(
                            (batch_reference - thc_estimate) ** 2,
                            dtype=FLOAT_DTYPE,
                        )
                        key = (target_bits, "THC", method_name)
                        trial_bias_sums[key] += np.sum(
                            batch_reference - thc_estimate,
                            dtype=FLOAT_DTYPE,
                        )
                        trial_estimate_energy_sums[key] += np.sum(
                            thc_estimate * thc_estimate,
                            dtype=FLOAT_DTYPE,
                        )
                        if progress is not None:
                            progress.advance(
                                label=(
                                    f"n={n} trial={trial_idx + 1}/{num_trials} "
                                    f"{target_bits:g}b THC/{method_name} chunks {end}/{num_chunks}"
                                )
                            )

                for quantizer_idx, quantizer in enumerate(dynamiq_quantizers):
                    for method_idx, method_name in enumerate(dynamiq_methods):
                        if method_name not in nmse_accumulators[(target_bits, quantizer)]:
                            continue

                        for bit_idx, chunk_bits in enumerate(DYNAMIQ_ALLOWED_BITS):
                            local_indices = np.flatnonzero(batch_bits == chunk_bits)
                            if local_indices.size == 0:
                                if progress is not None:
                                    progress.advance(
                                        label=(
                                            f"n={n} trial={trial_idx + 1}/{num_trials} "
                                            f"{target_bits:g}b {quantizer}/{method_name} "
                                            f"{chunk_bits}bit chunks {end}/{num_chunks}"
                                        )
                                    )
                                continue

                            method_rng = np.random.default_rng(
                                np.random.SeedSequence(
                                    [
                                        args.seed,
                                        n,
                                        trial_idx,
                                        start,
                                        target_idx,
                                        quantizer_idx,
                                        method_idx,
                                        bit_idx,
                                    ]
                                )
                            )
                            lookup_table = lookup_tables[quantizer][chunk_bits]
                            chunk_data = centered_data[local_indices]
                            if method_name == "dynamic_range":
                                estimate = simulate_dynamic_downsampling_chunks(
                                    chunk_data,
                                    lookup_table,
                                    method_rng,
                                    scale_rounding=args.dynamic_range_scale_rounding,
                                )
                            elif method_name == "dynamic_correlated":
                                estimate = simulate_dynamic_downsampling_chunks(
                                    chunk_data,
                                    lookup_table,
                                    method_rng,
                                    correlated=True,
                                    scale_rounding=args.dynamic_correlated_scale_rounding,
                                )
                            else:
                                estimate = simulate_butterfly_dynamic_range_chunks(
                                    chunk_data,
                                    lookup_table,
                                    method_rng,
                                    scale_rounding=args.butterfly_scale_rounding,
                                )

                            estimate = estimate + summed_bucket_means[local_indices]
                            key = (target_bits, quantizer, method_name)
                            trial_error_sums[key] += np.sum(
                                (batch_reference[local_indices] - estimate) ** 2,
                                dtype=FLOAT_DTYPE,
                            )
                            trial_bias_sums[key] += np.sum(
                                batch_reference[local_indices] - estimate,
                                dtype=FLOAT_DTYPE,
                            )
                            trial_estimate_energy_sums[key] += np.sum(
                                estimate * estimate,
                                dtype=FLOAT_DTYPE,
                            )
                            if progress is not None:
                                progress.advance(
                                    label=(
                                        f"n={n} trial={trial_idx + 1}/{num_trials} "
                                        f"{target_bits:g}b {quantizer}/{method_name} "
                                        f"{chunk_bits}bit chunks {end}/{num_chunks}"
                                    )
                                )

        for target_bits, quantizer in metric_keys:
            for method in nmse_accumulators[(target_bits, quantizer)]:
                error_sum = trial_error_sums[(target_bits, quantizer, method)]
                nmse_accumulators[(target_bits, quantizer)][method] += float(
                    error_sum / input_energy
                )
                vnmse_accumulators[(target_bits, quantizer)][method] += float(
                    error_sum / reference_energy
                )
                biased_error_accumulators[(target_bits, quantizer)][method] += float(
                    np.abs(trial_bias_sums[(target_bits, quantizer, method)])
                    / (
                        np.sqrt(trial_estimate_energy_sums[(target_bits, quantizer, method)])
                        + FLOAT_DTYPE(EPS)
                    )
                )

    for target_bits, quantizer in metric_keys:
        metric_values: dict[str, float | None] = {}
        for method in requested_methods:
            if method in nmse_accumulators[(target_bits, quantizer)]:
                metric_values[f"{method}_nmse"] = (
                    nmse_accumulators[(target_bits, quantizer)][method] / num_trials
                )
                metric_values[f"{method}_vnmse"] = (
                    vnmse_accumulators[(target_bits, quantizer)][method] / num_trials
                )
                metric_values[f"{method}_biased_error"] = (
                    biased_error_accumulators[(target_bits, quantizer)][method] / num_trials
                )
            else:
                metric_values[f"{method}_nmse"] = None
                metric_values[f"{method}_vnmse"] = None
                metric_values[f"{method}_biased_error"] = None

        thc_config = thc_configs[target_bits] if quantizer == "THC" else None
        avg_counts = {
            bits: allocation_count_sums[target_bits][bits] / num_trials
            for bits in DYNAMIQ_ALLOWED_BITS
        }
        record = {
            "n": n,
            "schedule": "dynamiq",
            "schedule_desc": (
                f"DynamiQ m={num_chunks}; "
                f"{dynamiq_input_distribution_description(args)}; "
                f"headroom={args.dynamiq_headroom_bits}"
            ),
            "input_distribution": args.input_distribution,
            "quantizer": quantizer,
            "bit_equiv": round(target_bits, 6),
            "dynamiq_headroom_bits": args.dynamiq_headroom_bits,
            "dynamiq_payload_bits": round(dynamiq_payload_bits_by_target[target_bits], 6),
            "levels": None if quantizer in {"AEE", "MEE"} else 0,
            "mee_error_rate": None,
            "prequant_bits": None if thc_config is None else thc_config.value_bits,
            "prequant_levels": None if thc_config is None else thc_config.value_levels,
            "accumulator_max": None if thc_config is None else thc_config.accumulator_max,
            "hadamard_dim": None if thc_config is None else thc_config.hadamard_dim,
            "dynamic_range_scale_rounding": args.dynamic_range_scale_rounding,
            "dynamic_correlated_scale_rounding": args.dynamic_correlated_scale_rounding,
            "butterfly_scale_rounding": args.butterfly_scale_rounding,
            "mxfp8_reduce_strategy": reduce_strategy_for_methods(
                "MXFP8",
                requested_methods,
            ) if quantizer == "MXFP8" else None,
            "thc_reduce_strategy": reduce_strategy_for_methods(
                "THC",
                requested_methods,
            ) if quantizer == "THC" else None,
            "trials": num_trials,
            "num_chunks": num_chunks,
            "chunk_batch_size": args.chunk_batch_size,
            "avg_2bit_chunks": avg_counts[2],
            "avg_4bit_chunks": avg_counts[4],
            "avg_8bit_chunks": avg_counts[8],
            "avg_16bit_chunks": avg_counts[16],
            "avg_l816": allocation_boundary_sums[target_bits]["l816"] / num_trials,
            "avg_l48": allocation_boundary_sums[target_bits]["l48"] / num_trials,
            "avg_l24": allocation_boundary_sums[target_bits]["l24"] / num_trials,
            "full_allocation_trials": allocation_mode_counts[target_bits]["full"],
            "reduced_no_16_trials": allocation_mode_counts[target_bits]["reduced_no_16"],
            **metric_values,
        }
        records.append(record)
        if emit_records:
            print_record(record, requested_methods)

    return records


def build_dynamiq_records(
    args: argparse.Namespace,
    emit_records: bool = False,
    progress: WorkloadProgress | None = None,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for n in iter_world_sizes(args.min_log_n, args.max_log_n):
        records.extend(
            build_dynamiq_records_for_n(
                args,
                n,
                emit_records=emit_records,
                progress=progress,
            )
        )
    return records


def build_records(
    args: argparse.Namespace,
    emit_records: bool = False,
    progress: WorkloadProgress | None = None,
) -> list[dict[str, object]]:
    if args.same_bitrate:
        return build_same_bitrate_records(
            args,
            emit_records=emit_records,
            progress=progress,
        )
    return build_dynamiq_records(
        args,
        emit_records=emit_records,
        progress=progress,
    )


def print_record(record: dict[str, object], methods: list[str]) -> None:
    supported_methods = [
        method for method in methods if record[f"{method}_nmse"] is not None
    ]
    metric_str = " ".join(
        f"{method}_nmse={record[f'{method}_nmse']:.6e} "
        f"{method}_vnmse={record[f'{method}_vnmse']:.6e} "
        f"{method}_biased_error={record[f'{method}_biased_error']:.6e}"
        for method in supported_methods
    )
    if record["quantizer"] in {"QSGD", "THC"}:
        aux_str = (
            f"preq_bits={int(record['prequant_bits']):<2d} "
            f"preq_levels={int(record['prequant_levels']):<6d} "
            f"acc_max={int(record['accumulator_max']):<6d}"
        )
        if record["quantizer"] == "THC":
            reduce_strategy = record.get("thc_reduce_strategy") or "butterfly"
            aux_str += f" had_dim={int(record['hadamard_dim']):<6d} reduce={reduce_strategy}"
        else:
            aux_str += "              "
    elif record["quantizer"] == "MXFP8":
        reduce_strategy = record.get("mxfp8_reduce_strategy") or "butterfly"
        aux_str = f"format=e4m3fn reduce={reduce_strategy}"
    else:
        mee_rate = record["mee_error_rate"]
        mee_str = "-" if mee_rate is None else f"{mee_rate:.3f}"
        aux_str = f"mee_eps={mee_str:<5s}"
    levels = record["levels"]
    levels_str = "mixed" if levels is None else str(int(levels))

    allocation_str = ""
    if record.get("schedule") == "dynamiq" and record["quantizer"] in {"AEE", "MEE"}:
        allocation_str = (
            " alloc=[2:{avg_2:.1f} 4:{avg_4:.1f} 8:{avg_8:.1f} 16:{avg_16:.1f}]"
            " reduced={reduced:d}/{trials:d}"
        ).format(
            avg_2=float(record["avg_2bit_chunks"]),
            avg_4=float(record["avg_4bit_chunks"]),
            avg_8=float(record["avg_8bit_chunks"]),
            avg_16=float(record["avg_16bit_chunks"]),
            reduced=int(record["reduced_no_16_trials"]),
            trials=int(record["trials"]),
        )
    print(
        "n={n:<7d} schedule={schedule:<6s} quantizer={quantizer:<3s} "
        "bits={bit_equiv:<7.3f} levels={levels:<7s} {aux_str} {metric_str}{allocation_str}".format(
            n=record["n"],
            schedule=record["schedule"],
            quantizer=record["quantizer"],
            bit_equiv=record["bit_equiv"],
            levels=levels_str,
            aux_str=aux_str,
            metric_str=metric_str,
            allocation_str=allocation_str,
        )
    )


def print_records(records: list[dict[str, object]], methods: list[str]) -> None:
    for record in records:
        print_record(record, methods)


def write_csv(records: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for record in records:
        for key in record:
            if key not in fieldnames:
                fieldnames.append(key)
    with output_path.open("w", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    args = build_parser().parse_args()
    progress = None
    if not args.no_progress:
        progress = WorkloadProgress(
            estimate_workload(args),
            min_interval=args.progress_interval,
        )

    try:
        records = build_records(
            args,
            emit_records=progress is None,
            progress=progress,
        )
    except Exception:
        if progress is not None:
            print(file=sys.stderr, flush=True)
        raise

    if progress is not None:
        progress.close()
        print_records(records, list(args.methods))

    if args.output is not None and records:
        write_csv(records, args.output)


if __name__ == "__main__":
    main()
