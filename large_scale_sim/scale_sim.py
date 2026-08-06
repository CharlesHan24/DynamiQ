from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


EPS = 1e-12
INPUT_ABS_MAX = 128.0
DEFAULT_DYNAMIQ_BUCKET_SIZE = 16
DEFAULT_DYNAMIQ_SUPER_BUCKET_SIZE = 256
DEFAULT_MXFP8_BUCKET_SIZE = 32
DEFAULT_MIN_LOG_N = 7
DEFAULT_MAX_LOG_N = 13
DEFAULT_BASE_TRIALS = 1000
DEFAULT_TRIAL_DIVISOR = 40
DEFAULT_BITSWEEP_N = 8192
DEFAULT_BITSWEEP_MIN_BITS = 5.0
DEFAULT_BITSWEEP_MAX_BITS = 8.5
DEFAULT_BITSWEEP_STEP = 1.0
DEFAULT_DYNAMIQ_BITS = (5.0, 6.0, 8.5)
DEFAULT_DYNAMIQ_HEADROOM_BITS = 0.6875 # NOTE
DEFAULT_NUM_CHUNKS = 512
DEFAULT_CHUNK_BATCH_SIZE = 64
DEFAULT_NTRIAL = 100
DEFAULT_PROGRESS_LOG = Path("biased_error_progress_log.csv")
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
METHOD_CHOICES = (
    "dynamic_range",
    "dynamic_correlated",
    "dynamic_correlated_hierarchical",
    "dynamic_correlated_hierarchical_butterfly",
    "butterfly",
    "mxfp8_e4m3",
    "mxfp8_e4m3_butterfly",
    "thc_saturated",
    "thc_saturated_butterfly",
)
DEFAULT_METHODS = (
    "dynamic_correlated",
    "dynamic_correlated_hierarchical",
    "butterfly",
    "mxfp8_e4m3_butterfly",
    "thc_saturated_butterfly",
)
QUANTIZER_METHODS = {
    "AEE": {
        "dynamic_range",
        "dynamic_correlated",
        "dynamic_correlated_hierarchical",
        "dynamic_correlated_hierarchical_butterfly",
        "butterfly",
    },
    "MEE": {
        "dynamic_range",
        "dynamic_correlated",
        "dynamic_correlated_hierarchical",
        "dynamic_correlated_hierarchical_butterfly",
        "butterfly",
    },
    "MXFP8": {"mxfp8_e4m3", "mxfp8_e4m3_butterfly"},
    "THC": {"thc_saturated", "thc_saturated_butterfly"},
}
HIERARCHICAL_DYNAMIQ_METHODS = {
    "dynamic_correlated_hierarchical",
    "dynamic_correlated_hierarchical_butterfly",
}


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
        description=(
            "Fixed-data chunked DynamiQ/MXFP8/THC biased-error simulation. "
            "The input tensor is generated once, then rerun with varied quantization seeds."
        )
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
    parser.add_argument(
        "--dynamiq-bucket-size",
        type=int,
        default=DEFAULT_DYNAMIQ_BUCKET_SIZE,
        help=(
            "Coordinates per DynamiQ quantization bucket for dynamic_range, "
            "dynamic_correlated, the hierarchical ring/Butterfly methods, and butterfly "
            "(default: 16)."
        ),
    )
    parser.add_argument(
        "--dynamiq-super-bucket-size",
        type=int,
        default=DEFAULT_DYNAMIQ_SUPER_BUCKET_SIZE,
        help=(
            "Coordinates per hierarchical DynamiQ super-bucket used for "
            "normalization, bitrate allocation, and scale grouping (default: 256)."
        ),
    )
    parser.add_argument(
        "--mxfp8-bucket-size",
        type=int,
        default=DEFAULT_MXFP8_BUCKET_SIZE,
        help="Coordinates sharing an MXFP8 scale (default: 32).",
    )
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument(
        "--ntrial",
        "--trials",
        dest="ntrial",
        type=int,
        default=DEFAULT_NTRIAL,
        help="Number of stochastic quantization reruns on the single fixed input dataset.",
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
        help="Scale rounding for dynamic_correlated and its hierarchical variants.",
    )
    parser.add_argument(
        "--butterfly-scale-rounding",
        choices=SCALE_ROUNDING_MODES,
        default="exact",
        help="Scale rounding for butterfly.",
    )
    parser.add_argument(
        "--progress-log",
        type=Path,
        default=DEFAULT_PROGRESS_LOG,
        help=(
            "CSV file updated as the simulation progresses with biased error "
            "computed after each completed trial-to-date."
        ),
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser




def iter_world_sizes(min_log_n: int, max_log_n: int) -> list[int]:
    if min_log_n < 0:
        raise ValueError("--min-log-n must be non-negative.")
    if max_log_n < min_log_n:
        raise ValueError("--max-log-n must be at least --min-log-n.")

    return [1 << log_n for log_n in range(min_log_n, max_log_n + 1)]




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
    raw_bits = int(communication_bits)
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
    value_bits_override = None # override it!!!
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


def sample_fixed_dynamiq_chunk_batch(
    seed: int,
    n: int,
    bucket_size: int,
    start: int,
    end: int,
    scales: np.ndarray,
) -> np.ndarray:
    # The data trial index is deliberately fixed at zero. Stochastic
    # quantization trials vary their own RNG seeds, but this input batch does not.
    return sample_dynamiq_chunk_batch(seed, n, bucket_size, 0, start, end, scales)


def regroup_gradient_chunks(data: np.ndarray, bucket_size: int) -> np.ndarray:
    """Regroup one gradient batch without changing its coordinate order."""
    if data.ndim != 3:
        raise ValueError("Chunked gradient data must have shape (chunks, workers, coordinates).")
    if bucket_size <= 0:
        raise ValueError("bucket_size must be positive.")

    source_chunks, n, source_bucket_size = data.shape
    gradient_length = source_chunks * source_bucket_size
    if gradient_length % bucket_size != 0:
        raise ValueError(
            f"Cannot regroup {gradient_length} coordinates into buckets of {bucket_size}."
        )

    flat_by_worker = data.transpose(1, 0, 2).reshape(n, gradient_length)
    target_chunks = gradient_length // bucket_size
    return flat_by_worker.reshape(n, target_chunks, bucket_size).transpose(1, 0, 2)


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


def round_to_bfloat16(
    values: np.ndarray | np.longdouble | float,
) -> np.ndarray | np.longdouble:
    """Round through IEEE BF16 using round-to-nearest, ties-to-even."""
    array = np.asarray(values, dtype=np.float32)
    bits = array.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    rounded_bits = (bits + rounding_bias) & np.uint32(0xFFFF0000)
    rounded = rounded_bits.view(np.float32)

    # Preserve infinities and NaNs instead of applying the integer rounding path.
    exponent_mask = np.uint32(0x7F800000)
    special = (bits & exponent_mask) == exponent_mask
    rounded = np.where(special, array, rounded).astype(FLOAT_DTYPE, copy=False)
    return rounded[()] if rounded.ndim == 0 else rounded


def quantize_hierarchical_bucket_scales(
    bucket_scales: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode 16 nonnegative bucket scales using UINT8 codes and one BF16 unit."""
    if bucket_scales.ndim == 0 or bucket_scales.shape[-1] != 16:
        raise ValueError("Hierarchical scale quantization requires groups of 16 scales.")

    scales_bf16 = np.asarray(
        round_to_bfloat16(np.maximum(bucket_scales, FLOAT_DTYPE(0.0))),
        dtype=FLOAT_DTYPE,
    )
    super_scale = np.max(scales_bf16, axis=-1, keepdims=True)
    super_scale_unit = np.asarray(
        round_to_bfloat16(super_scale / FLOAT_DTYPE(255.0)),
        dtype=FLOAT_DTYPE,
    )

    normalized_codes = np.divide(
        scales_bf16 * FLOAT_DTYPE(255.0),
        super_scale,
        out=np.zeros_like(scales_bf16),
        where=super_scale > FLOAT_DTYPE(0.0),
    )
    scale_codes = np.clip(np.ceil(normalized_codes), 1, 255).astype(np.uint8)
    reconstructed_scales = (
        scale_codes.astype(FLOAT_DTYPE, copy=False) * super_scale_unit
    )
    return reconstructed_scales, scale_codes, super_scale_unit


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


def simulate_dynamic_correlated_hierarchical_superbuckets(
    data: np.ndarray,
    lookup_table: LookupTable,
    rng: np.random.Generator,
    bucket_size: int,
    scale_rounding: str = "exact",
) -> np.ndarray:
    """Simulate correlated DynamiQ with hierarchical BF16/UINT8 scales."""
    num_superbuckets, n, super_bucket_size = data.shape
    if bucket_size <= 0 or super_bucket_size % bucket_size != 0:
        raise ValueError("The hierarchical super-bucket must contain whole buckets.")

    buckets_per_superbucket = super_bucket_size // bucket_size
    if buckets_per_superbucket != 16:
        raise ValueError("Hierarchical quantization requires 16 buckets per super-bucket.")
    bucket_data = data.reshape(
        num_superbuckets,
        n,
        buckets_per_superbucket,
        bucket_size,
    )
    ps_bits = np.zeros(
        (num_superbuckets, buckets_per_superbucket, bucket_size),
        dtype=np.int64,
    )
    reconstructed_scales = np.zeros(
        (num_superbuckets, buckets_per_superbucket),
        dtype=FLOAT_DTYPE,
    )
    correlated_randoms = correlated_uniforms_chunks(
        rng,
        num_superbuckets * buckets_per_superbucket,
        bucket_size,
        n,
    ).reshape(
        num_superbuckets,
        buckets_per_superbucket,
        bucket_size,
        n,
    )

    for step_idx in range(n - 1):
        decoded_sum = (
            decode_state(lookup_table, ps_bits) * reconstructed_scales[:, :, None]
            + bucket_data[:, step_idx, :, :]
        )
        max_abs = np.max(np.abs(decoded_sum), axis=-1)
        bucket_scales = maybe_round_dynamic_scale(
            max_abs / lookup_table.hard_range_max,
            scale_rounding,
        )
        reconstructed_scales, _, _ = quantize_hierarchical_bucket_scales(
            bucket_scales
        )
        safe_scales = np.where(
            reconstructed_scales > FLOAT_DTYPE(0.0),
            reconstructed_scales,
            FLOAT_DTYPE(1.0),
        )
        _, indices = stochastic_quantize(
            lookup_table,
            np.divide(
                decoded_sum,
                safe_scales[:, :, None],
                out=np.zeros_like(decoded_sum),
                where=safe_scales[:, :, None] > FLOAT_DTYPE(0.0),
            ),
            rng,
            random_values=correlated_randoms[:, :, :, step_idx],
        )
        ps_bits = indices - lookup_table.zero_index

    estimate = (
        decode_state(lookup_table, ps_bits) * reconstructed_scales[:, :, None]
        + bucket_data[:, n - 1, :, :]
    )
    return estimate.reshape(num_superbuckets, super_bucket_size)


def quantize_hierarchical_butterfly_rows(
    rows: np.ndarray,
    lookup_table: LookupTable,
    rng: np.random.Generator,
    random_values: np.ndarray,
    scale_rounding: str = "exact",
) -> np.ndarray:
    """Quantize rows whose final two dimensions are the 16 child buckets."""
    if rows.shape[-2] != 16:
        raise ValueError("Hierarchical quantization requires 16 buckets per super-bucket.")
    if random_values.shape != rows.shape:
        raise ValueError("Butterfly correlated random values must match the input rows.")

    max_abs = np.max(np.abs(rows), axis=-1)
    bucket_scales = maybe_round_dynamic_scale(
        max_abs / lookup_table.hard_range_max,
        scale_rounding,
    )
    reconstructed_scales, _, _ = quantize_hierarchical_bucket_scales(bucket_scales)
    safe_scales = np.where(
        reconstructed_scales > FLOAT_DTYPE(0.0),
        reconstructed_scales,
        FLOAT_DTYPE(1.0),
    )
    _, indices = stochastic_quantize(
        lookup_table,
        np.divide(
            rows,
            safe_scales[..., None],
            out=np.zeros_like(rows),
            where=safe_scales[..., None] > FLOAT_DTYPE(0.0),
        ),
        rng,
        random_values=random_values,
    )
    quantized = lookup_table.values[indices] * reconstructed_scales[..., None]
    return np.where(
        (max_abs >= FLOAT_DTYPE(EPS))[..., None],
        quantized,
        FLOAT_DTYPE(0.0),
    )


def simulate_dynamic_correlated_hierarchical_butterfly_superbuckets(
    data: np.ndarray,
    lookup_table: LookupTable,
    rng: np.random.Generator,
    bucket_size: int,
    scale_rounding: str = "exact",
) -> np.ndarray:
    """Simulate Butterfly DynamiQ with correlated values and hierarchical scales."""
    num_superbuckets, n, super_bucket_size = data.shape
    if bucket_size <= 0 or super_bucket_size % bucket_size != 0:
        raise ValueError("The hierarchical super-bucket must contain whole buckets.")

    buckets_per_superbucket = super_bucket_size // bucket_size
    if buckets_per_superbucket != 16:
        raise ValueError("Hierarchical quantization requires 16 buckets per super-bucket.")

    current = data.reshape(
        num_superbuckets,
        n,
        buckets_per_superbucket,
        bucket_size,
    ).copy()
    representative_workers = np.arange(n, dtype=np.int64)
    correlated_randoms = correlated_uniforms_chunks(
        rng,
        num_superbuckets * buckets_per_superbucket,
        bucket_size,
        n,
    ).reshape(
        num_superbuckets,
        buckets_per_superbucket,
        bucket_size,
        n,
    )

    while current.shape[1] > 1:
        pair_count = current.shape[1] // 2
        left = current[:, 0 : 2 * pair_count : 2, :, :]
        right = current[:, 1 : 2 * pair_count : 2, :, :]
        left_workers = representative_workers[0 : 2 * pair_count : 2]
        left_randoms = np.moveaxis(
            correlated_randoms[..., left_workers],
            -1,
            1,
        )
        reduced = quantize_hierarchical_butterfly_rows(
            left,
            lookup_table,
            rng,
            left_randoms,
            scale_rounding=scale_rounding,
        ) + right
        reduced_workers = representative_workers[1 : 2 * pair_count : 2]

        if current.shape[1] % 2 == 1:
            current = np.concatenate((reduced, current[:, -1:, :, :]), axis=1)
            representative_workers = np.concatenate(
                (reduced_workers, representative_workers[-1:])
            )
        else:
            current = reduced
            representative_workers = reduced_workers

    final_randoms = correlated_randoms[..., representative_workers[0]]
    estimate = quantize_hierarchical_butterfly_rows(
        current[:, 0, :, :],
        lookup_table,
        rng,
        final_randoms,
        scale_rounding=scale_rounding,
    )
    return estimate.reshape(num_superbuckets, super_bucket_size)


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
    safe_scale[active] = MXFP8_E4M3_MAX / (FLOAT_DTYPE(data.shape[1]) * max_abs[active]) * 5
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
            f"scale_dimension={args.dynamiq_bucket_size}"
        )
    return f"input_distribution={args.input_distribution}"


PROGRESS_LOG_FIELDNAMES = [
    "n",
    "input_distribution",
    "target_bits",
    "dynamiq_payload_bits",
    "trial_idx",
    "trials_to_date",
    "quantizer",
    "method",
    "prefix_diff_l2_norm",
    "method_biased_error",
]


def initialize_biased_error_progress_log(output_path: Path | None) -> None:
    if output_path is None:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=PROGRESS_LOG_FIELDNAMES)
        writer.writeheader()


def dump_biased_error_progress_log(
    output_path: Path | None,
    rows: list[dict[str, object]],
) -> None:
    if output_path is None or not rows:
        return

    with output_path.open("a", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=PROGRESS_LOG_FIELDNAMES)
        writer.writerows(rows)


def vector_l2_norm(values: np.ndarray) -> float:
    return float(np.sqrt(np.sum(values * values, dtype=FLOAT_DTYPE)))


def print_biased_error_progress(
    target_bits: float,
    trial_idx: int,
    ntrial: int,
    method_name: str,
    work_done: int,
    total_work: int,
) -> None:
    bar_width = 28
    fraction = 0.0 if total_work <= 0 else min(1.0, work_done / total_work)
    filled = int(fraction * bar_width)
    bar = "#" * filled + "-" * (bar_width - filled)
    print(
        "\r"
        f"bits={target_bits:<7.3f} "
        f"trial={trial_idx + 1:>4d}/{ntrial:<4d} "
        f"method={method_name:<28s} "
        f"[{bar}] {fraction:6.2%}",
        end="",
        flush=True,
    )


def build_fixed_data_biased_error_records_for_n(
    args: argparse.Namespace,
    n: int,
    emit_records: bool = False,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    requested_methods = list(args.methods)
    requested_quantizers = list(args.quantizers)
    target_bits_values = [float(bits) for bits in args.dynamiq_bits]
    dynamiq_payload_bits_by_target = {
        target_bits: target_bits - args.dynamiq_headroom_bits
        for target_bits in target_bits_values
    }
    ntrial = int(args.ntrial)
    if n <= 0:
        raise ValueError("N must be positive.")
    if ntrial <= 0:
        raise ValueError("--ntrial must be positive.")

    num_chunks = args.num_chunks
    dynamiq_bucket_size = int(args.dynamiq_bucket_size)
    dynamiq_super_bucket_size = int(args.dynamiq_super_bucket_size)
    mxfp8_bucket_size = int(args.mxfp8_bucket_size)
    if dynamiq_bucket_size <= 0:
        raise ValueError("--dynamiq-bucket-size must be positive.")
    if dynamiq_super_bucket_size <= 0:
        raise ValueError("--dynamiq-super-bucket-size must be positive.")
    if mxfp8_bucket_size <= 0:
        raise ValueError("--mxfp8-bucket-size must be positive.")

    gradient_length = num_chunks * dynamiq_bucket_size
    batches = iter_chunk_batches(num_chunks, args.chunk_batch_size)

    dynamiq_methods = [
        method
        for method in requested_methods
        if method
        in {
            "dynamic_range",
            "dynamic_correlated",
            "dynamic_correlated_hierarchical",
            "dynamic_correlated_hierarchical_butterfly",
            "butterfly",
        }
    ]
    dynamiq_quantizers = [
        quantizer
        for quantizer in requested_quantizers
        if quantizer in {"AEE", "MEE"} and dynamiq_methods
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
    run_hierarchical = bool(dynamiq_quantizers) and bool(
        HIERARCHICAL_DYNAMIQ_METHODS.intersection(dynamiq_methods)
    )

    if not dynamiq_quantizers and not run_mxfp8 and not run_thc:
        raise ValueError("No valid chunked quantizer/method combinations were requested.")

    buckets_per_superbucket = 0
    num_superbuckets = 0
    if run_hierarchical:
        if dynamiq_super_bucket_size % dynamiq_bucket_size != 0:
            raise ValueError(
                "--dynamiq-super-bucket-size must be divisible by "
                "--dynamiq-bucket-size."
            )
        buckets_per_superbucket = dynamiq_super_bucket_size // dynamiq_bucket_size
        if buckets_per_superbucket != 16:
            raise ValueError(
                "Hierarchical DynamiQ methods require exactly 16 buckets per "
                "super-bucket."
            )
        if gradient_length % dynamiq_super_bucket_size != 0:
            raise ValueError(
                f"The {gradient_length}-coordinate gradient cannot be divided into "
                f"hierarchical super-buckets of {dynamiq_super_bucket_size}."
            )
        num_superbuckets = gradient_length // dynamiq_super_bucket_size
        for start, end in batches:
            if start % buckets_per_superbucket != 0 or end % buckets_per_superbucket != 0:
                raise ValueError(
                    "--chunk-batch-size must align streamed batches to complete "
                    f"{dynamiq_super_bucket_size}-coordinate hierarchical super-buckets; "
                    f"batch [{start}, {end}) is not aligned to {buckets_per_superbucket} "
                    "DynamiQ buckets."
                )

    if run_mxfp8:
        if gradient_length % mxfp8_bucket_size != 0:
            raise ValueError(
                f"The {gradient_length}-coordinate gradient cannot be divided into "
                f"MXFP8 buckets of {mxfp8_bucket_size}."
            )
        for start, end in batches:
            batch_gradient_length = (end - start) * dynamiq_bucket_size
            if batch_gradient_length % mxfp8_bucket_size != 0:
                raise ValueError(
                    "--chunk-batch-size must make every streamed batch divisible by "
                    f"--mxfp8-bucket-size={mxfp8_bucket_size}; the batch [{start}, {end}) "
                    f"contains {batch_gradient_length} coordinates."
                )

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
        if run_hierarchical:
            raw_hierarchical_budget = dynamiq_payload_bits * num_superbuckets
            if abs(raw_hierarchical_budget - round(raw_hierarchical_budget)) > 1e-8:
                raise ValueError(
                    f"Hierarchical DynamiQ payload bits {dynamiq_payload_bits} "
                    f"must produce an integer total budget with "
                    f"num_superbuckets={num_superbuckets}."
                )
            if int(round(raw_hierarchical_budget)) % 2 != 0:
                raise ValueError(
                    f"Hierarchical DynamiQ payload bits {dynamiq_payload_bits} produces "
                    "an odd total budget with even bit-widths."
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
            dynamiq_bucket_size,
            value_bits_override=THC_INPUT_VALUE_BITS,
        )
        for target_bits in target_bits_values
    } if run_thc else {}

    metric_keys: list[tuple[float, str]] = []
    for target_bits in target_bits_values:
        metric_keys.extend((target_bits, quantizer) for quantizer in dynamiq_quantizers)
        if run_mxfp8:
            metric_keys.append((target_bits, "MXFP8"))
        if run_thc:
            metric_keys.append((target_bits, "THC"))

    supported_methods_by_key: dict[tuple[float, str], list[str]] = {}
    estimate_prefix_vectors: dict[tuple[float, str, str], np.ndarray] = {}
    work_items_by_target: dict[float, list[tuple[str, str]]] = {
        target_bits: [] for target_bits in target_bits_values
    }
    for target_bits, quantizer in metric_keys:
        supported = [
            method for method in requested_methods if method in QUANTIZER_METHODS[quantizer]
        ]
        supported_methods_by_key[(target_bits, quantizer)] = supported
        for method in supported:
            estimate_prefix_vectors[(target_bits, quantizer, method)] = np.zeros(
                (num_chunks, dynamiq_bucket_size),
                dtype=FLOAT_DTYPE,
            )
            work_items_by_target[target_bits].append((quantizer, method))

    print(f"Preparing one fixed input dataset for n = {n}")
    scale_rng = np.random.default_rng(np.random.SeedSequence([args.seed, n, 0, 811]))
    scales = sample_dynamiq_scales(
        scale_rng,
        num_chunks,
        dynamiq_bucket_size,
        args.input_distribution,
        args.lognormal_center,
        args.lognormal_sigma,
    )

    chunk_energies = np.zeros(num_chunks, dtype=np.float64)
    reference_vector = np.zeros((num_chunks, dynamiq_bucket_size), dtype=FLOAT_DTYPE)
    thc_allreduced_absmax = FLOAT_DTYPE(0.0)

    for start, end in batches:
        data = sample_fixed_dynamiq_chunk_batch(
            args.seed,
            n,
            dynamiq_bucket_size,
            start,
            end,
            scales,
        )
        chunk_energies[start:end] = np.asarray(
            np.sum(data * data, axis=(1, 2), dtype=FLOAT_DTYPE),
            dtype=np.float64,
        )
        reference_vector[start:end] = np.sum(data, axis=1, dtype=FLOAT_DTYPE)
        if run_thc:
            bucket_means = np.mean(data, axis=2, keepdims=True, dtype=FLOAT_DTYPE)
            centered_data = data - bucket_means
            batch_absmax = np.max(np.abs(centered_data), initial=FLOAT_DTYPE(0.0))
            thc_allreduced_absmax = max(
                thc_allreduced_absmax,
                FLOAT_DTYPE(batch_absmax),
            )

    # THC uses one quantization scale for the full flattened gradient. Its
    # size-16 blockwise transform implements the intended partial Hadamard
    # variant (the first layers of a full-gradient Hadamard transform).
    thc_gradient_length = gradient_length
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
    hierarchical_allocations = {}
    if run_hierarchical:
        superbucket_energies = np.sum(
            chunk_energies.reshape(num_superbuckets, buckets_per_superbucket),
            axis=1,
            dtype=np.float64,
        )
        hierarchical_allocations = {
            target_bits: allocate_dynamiq_bits(
                superbucket_energies,
                dynamiq_payload_bits_by_target[target_bits],
            )
            for target_bits in target_bits_values
        }

    print(
        "Running stochastic quantization reruns on the fixed data "
        f"(ntrial={ntrial}, num_chunks={num_chunks})"
    )
    for target_idx, target_bits in enumerate(target_bits_values):
        allocation = allocations[target_bits]
        work_items = work_items_by_target[target_bits]
        total_work = ntrial * len(batches) * len(work_items)
        work_done = 0
        for stochastic_trial_idx in range(ntrial):
            for start, end in batches:
                data = sample_fixed_dynamiq_chunk_batch(
                    args.seed,
                    n,
                    dynamiq_bucket_size,
                    start,
                    end,
                    scales,
                )
                dynamiq_bucket_means = np.mean(
                    data,
                    axis=2,
                    keepdims=True,
                    dtype=FLOAT_DTYPE,
                )
                dynamiq_centered_data = data - dynamiq_bucket_means
                dynamiq_summed_bucket_means = np.sum(
                    dynamiq_bucket_means,
                    axis=1,
                    dtype=FLOAT_DTYPE,
                )

                if run_mxfp8:
                    mxfp8_data = regroup_gradient_chunks(data, mxfp8_bucket_size)
                    mxfp8_bucket_means = np.mean(
                        mxfp8_data,
                        axis=2,
                        keepdims=True,
                        dtype=FLOAT_DTYPE,
                    )
                    mxfp8_centered_data = mxfp8_data - mxfp8_bucket_means
                    mxfp8_summed_bucket_means = np.sum(
                        mxfp8_bucket_means,
                        axis=1,
                        dtype=FLOAT_DTYPE,
                    )
                if run_hierarchical:
                    hierarchical_data = regroup_gradient_chunks(
                        data,
                        dynamiq_super_bucket_size,
                    )
                    hierarchical_superbucket_means = np.mean(
                        hierarchical_data,
                        axis=2,
                        keepdims=True,
                        dtype=FLOAT_DTYPE,
                    )
                    hierarchical_centered_data = (
                        hierarchical_data - hierarchical_superbucket_means
                    )
                    hierarchical_summed_superbucket_means = np.sum(
                        hierarchical_superbucket_means,
                        axis=1,
                        dtype=FLOAT_DTYPE,
                    )
                batch_bits = allocation.bits_by_chunk[start:end]
                hierarchical_start = start // buckets_per_superbucket if run_hierarchical else 0
                hierarchical_end = end // buckets_per_superbucket if run_hierarchical else 0
                hierarchical_batch_bits = (
                    hierarchical_allocations[target_bits].bits_by_chunk[
                        hierarchical_start:hierarchical_end
                    ]
                    if run_hierarchical
                    else None
                )
                nonhierarchical_method_count = sum(
                    method not in HIERARCHICAL_DYNAMIQ_METHODS
                    for _, method in work_items
                )
                nonhierarchical_method_idx = 0
                hierarchical_method_idx = nonhierarchical_method_count

                for quantizer, method_name in work_items:
                    if method_name in HIERARCHICAL_DYNAMIQ_METHODS:
                        seed_method_idx = hierarchical_method_idx
                        hierarchical_method_idx += 1
                    else:
                        seed_method_idx = nonhierarchical_method_idx
                        nonhierarchical_method_idx += 1
                    work_done += 1
                    print_biased_error_progress(
                        target_bits,
                        stochastic_trial_idx,
                        ntrial,
                        method_name,
                        work_done,
                        total_work,
                    )
                    key = (target_bits, quantizer, method_name)

                    if quantizer == "MXFP8":
                        method_rng = np.random.default_rng(
                            np.random.SeedSequence(
                                [
                                    args.seed,
                                    n,
                                    stochastic_trial_idx,
                                    start,
                                    target_idx,
                                    seed_method_idx,
                                    901,
                                ]
                            )
                        )
                        if method_name == "mxfp8_e4m3":
                            estimate = (
                                simulate_mxfp8_e4m3_sequential_aggregation_chunks(
                                    mxfp8_centered_data,
                                    method_rng,
                                )
                                + mxfp8_summed_bucket_means
                            )
                        else:
                            estimate = (
                                simulate_mxfp8_e4m3_aggregation_chunks(
                                    mxfp8_centered_data,
                                    method_rng,
                                )
                                + mxfp8_summed_bucket_means
                            )
                        estimate_prefix_vectors[key][start:end] += estimate.reshape(
                            end - start,
                            dynamiq_bucket_size,
                        )
                        continue

                    if quantizer == "THC":
                        method_rng = np.random.default_rng(
                            np.random.SeedSequence(
                                [
                                    args.seed,
                                    n,
                                    stochastic_trial_idx,
                                    start,
                                    target_idx,
                                    seed_method_idx,
                                    991,
                                ]
                            )
                        )
                        if method_name == "thc_saturated":
                            estimate = (
                                simulate_thc_saturated_sequential_chunks(
                                    dynamiq_centered_data,
                                    thc_configs[target_bits],
                                    method_rng,
                                    quantization_scale=thc_quantization_scale,
                                    gradient_length=thc_gradient_length,
                                )
                                + dynamiq_summed_bucket_means
                            )
                        else:
                            estimate = (
                                simulate_thc_saturated_chunks(
                                    dynamiq_centered_data,
                                    thc_configs[target_bits],
                                    method_rng,
                                    quantization_scale=thc_quantization_scale,
                                    gradient_length=thc_gradient_length,
                                )
                                + dynamiq_summed_bucket_means
                            )
                        estimate_prefix_vectors[key][start:end] += estimate
                        continue

                    quantizer_idx = 0 if quantizer == "AEE" else 1
                    if method_name in HIERARCHICAL_DYNAMIQ_METHODS:
                        for bit_idx, superbucket_bits in enumerate(DYNAMIQ_ALLOWED_BITS):
                            local_superbucket_indices = np.flatnonzero(
                                hierarchical_batch_bits == superbucket_bits
                            )
                            if local_superbucket_indices.size == 0:
                                continue

                            method_rng = np.random.default_rng(
                                np.random.SeedSequence(
                                    [
                                        args.seed,
                                        n,
                                        stochastic_trial_idx,
                                        start,
                                        target_idx,
                                        quantizer_idx,
                                        seed_method_idx,
                                        bit_idx,
                                        1301,
                                    ]
                                )
                            )
                            lookup_table = lookup_tables[quantizer][superbucket_bits]
                            hierarchical_data_for_bit = hierarchical_centered_data[
                                local_superbucket_indices
                            ]
                            if method_name == "dynamic_correlated_hierarchical":
                                estimate = simulate_dynamic_correlated_hierarchical_superbuckets(
                                    hierarchical_data_for_bit,
                                    lookup_table,
                                    method_rng,
                                    bucket_size=dynamiq_bucket_size,
                                    scale_rounding=args.dynamic_correlated_scale_rounding,
                                )
                            else:
                                estimate = (
                                    simulate_dynamic_correlated_hierarchical_butterfly_superbuckets(
                                        hierarchical_data_for_bit,
                                        lookup_table,
                                        method_rng,
                                        bucket_size=dynamiq_bucket_size,
                                        scale_rounding=args.dynamic_correlated_scale_rounding,
                                    )
                                )
                            estimate += hierarchical_summed_superbucket_means[
                                local_superbucket_indices
                            ]
                            global_superbucket_indices = (
                                hierarchical_start + local_superbucket_indices
                            )
                            estimate_prefix_vectors[key].reshape(
                                num_superbuckets,
                                dynamiq_super_bucket_size,
                            )[global_superbucket_indices] += estimate
                        continue

                    for bit_idx, chunk_bits in enumerate(DYNAMIQ_ALLOWED_BITS):
                        local_indices = np.flatnonzero(batch_bits == chunk_bits)
                        if local_indices.size == 0:
                            continue

                        method_rng = np.random.default_rng(
                            np.random.SeedSequence(
                                [
                                    args.seed,
                                    n,
                                    stochastic_trial_idx,
                                    start,
                                    target_idx,
                                    quantizer_idx,
                                    seed_method_idx,
                                    bit_idx,
                                    1201,
                                ]
                            )
                        )
                        lookup_table = lookup_tables[quantizer][chunk_bits]
                        chunk_data = dynamiq_centered_data[local_indices]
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

                        estimate = estimate + dynamiq_summed_bucket_means[local_indices]
                        estimate_prefix_vectors[key][start + local_indices] += estimate

            trials_to_date = stochastic_trial_idx + 1
            reference_prefix_vector = FLOAT_DTYPE(trials_to_date) * reference_vector
            log_rows: list[dict[str, object]] = []
            for quantizer, method_name in work_items:
                key = (target_bits, quantizer, method_name)
                prefix_diff = estimate_prefix_vectors[key] - reference_prefix_vector
                prefix_diff_l2_norm = vector_l2_norm(prefix_diff)
                log_rows.append(
                    {
                        "n": n,
                        "input_distribution": args.input_distribution,
                        "target_bits": round(target_bits, 6),
                        "dynamiq_payload_bits": round(
                            dynamiq_payload_bits_by_target[target_bits],
                            6,
                        ),
                        "trial_idx": stochastic_trial_idx,
                        "trials_to_date": trials_to_date,
                        "quantizer": quantizer,
                        "method": method_name,
                        "prefix_diff_l2_norm": prefix_diff_l2_norm,
                        "method_biased_error": prefix_diff_l2_norm,
                    }
                )
            dump_biased_error_progress_log(args.progress_log, log_rows)
        if work_items:
            print()

    repeated_reference_vector = FLOAT_DTYPE(ntrial) * reference_vector
    for target_bits, quantizer in metric_keys:
        metric_values: dict[str, float | None] = {}
        for method in requested_methods:
            if method in supported_methods_by_key[(target_bits, quantizer)]:
                key = (target_bits, quantizer, method)
                metric_values[f"{method}_biased_error"] = float(
                    vector_l2_norm(estimate_prefix_vectors[key] - repeated_reference_vector)
                )
            else:
                metric_values[f"{method}_biased_error"] = None

        thc_config = thc_configs.get(target_bits) if quantizer == "THC" else None
        allocation = allocations[target_bits]
        hierarchical_allocation = (
            hierarchical_allocations.get(target_bits)
            if quantizer in {"AEE", "MEE"}
            else None
        )
        record = {
            "n": n,
            "schedule": "fixed_data_biased_error",
            "schedule_desc": (
                f"Fixed data rerun biased error; DynamiQ m={num_chunks}; "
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
            "ntrial": ntrial,
            "trials": ntrial,
            "gradient_length": gradient_length,
            "num_chunks": num_chunks,
            "dynamiq_bucket_size": dynamiq_bucket_size,
            "dynamiq_super_bucket_size": (
                dynamiq_super_bucket_size if hierarchical_allocation is not None else None
            ),
            "dynamiq_buckets_per_super_bucket": (
                buckets_per_superbucket if hierarchical_allocation is not None else None
            ),
            "dynamiq_num_super_buckets": (
                num_superbuckets if hierarchical_allocation is not None else None
            ),
            "hierarchical_scale_code_dtype": (
                "uint8" if hierarchical_allocation is not None else None
            ),
            "hierarchical_super_scale_dtype": (
                "bfloat16" if hierarchical_allocation is not None else None
            ),
            "hierarchical_scale_rounding": (
                "ceil" if hierarchical_allocation is not None else None
            ),
            "mxfp8_bucket_size": mxfp8_bucket_size,
            "mxfp8_num_buckets": (
                gradient_length // mxfp8_bucket_size
                if gradient_length % mxfp8_bucket_size == 0
                else None
            ),
            "thc_quantization_scale_count": 1 if quantizer == "THC" else None,
            "chunk_batch_size": args.chunk_batch_size,
            "num_2bit_chunks": allocation.counts_by_bit[2],
            "num_4bit_chunks": allocation.counts_by_bit[4],
            "num_8bit_chunks": allocation.counts_by_bit[8],
            "num_16bit_chunks": allocation.counts_by_bit[16],
            "avg_2bit_chunks": allocation.counts_by_bit[2],
            "avg_4bit_chunks": allocation.counts_by_bit[4],
            "avg_8bit_chunks": allocation.counts_by_bit[8],
            "avg_16bit_chunks": allocation.counts_by_bit[16],
            "l816": allocation.l816,
            "l48": allocation.l48,
            "l24": allocation.l24,
            "avg_l816": allocation.l816,
            "avg_l48": allocation.l48,
            "avg_l24": allocation.l24,
            "allocation_mode": allocation.mode,
            "full_allocation_trials": int(allocation.mode == "full"),
            "reduced_no_16_trials": int(allocation.mode == "reduced_no_16"),
            "hierarchical_num_2bit_super_buckets": (
                hierarchical_allocation.counts_by_bit[2]
                if hierarchical_allocation is not None
                else None
            ),
            "hierarchical_num_4bit_super_buckets": (
                hierarchical_allocation.counts_by_bit[4]
                if hierarchical_allocation is not None
                else None
            ),
            "hierarchical_num_8bit_super_buckets": (
                hierarchical_allocation.counts_by_bit[8]
                if hierarchical_allocation is not None
                else None
            ),
            "hierarchical_num_16bit_super_buckets": (
                hierarchical_allocation.counts_by_bit[16]
                if hierarchical_allocation is not None
                else None
            ),
            "hierarchical_l816": (
                hierarchical_allocation.l816
                if hierarchical_allocation is not None
                else None
            ),
            "hierarchical_l48": (
                hierarchical_allocation.l48
                if hierarchical_allocation is not None
                else None
            ),
            "hierarchical_l24": (
                hierarchical_allocation.l24
                if hierarchical_allocation is not None
                else None
            ),
            "hierarchical_allocation_mode": (
                hierarchical_allocation.mode
                if hierarchical_allocation is not None
                else None
            ),
            "reference_vector_l2_norm": vector_l2_norm(reference_vector),
            "reference_vector_l2_norm_times_ntrial": vector_l2_norm(
                repeated_reference_vector
            ),
            **metric_values,
        }
        records.append(record)
        if emit_records:
            print_record(record, requested_methods)

    return records


def build_dynamiq_records(
    args: argparse.Namespace,
    emit_records: bool = False,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for n in iter_world_sizes(args.min_log_n, args.max_log_n):
        records.extend(
            build_fixed_data_biased_error_records_for_n(
                args,
                n,
                emit_records=emit_records,
            )
        )
    return records


def build_records(
    args: argparse.Namespace,
    emit_records: bool = False,
) -> list[dict[str, object]]:
    return build_dynamiq_records(args, emit_records=emit_records)


def print_record(record: dict[str, object], methods: list[str]) -> None:
    supported_methods = [
        method for method in methods if record.get(f"{method}_biased_error") is not None
    ]
    metric_str = " ".join(
        f"{method}_biased_error={record[f'{method}_biased_error']:.6e}"
        for method in supported_methods
    )
    if record["quantizer"] == "THC":
        aux_str = (
            f"preq_bits={int(record['prequant_bits']):<2d} "
            f"preq_levels={int(record['prequant_levels']):<6d} "
            f"acc_max={int(record['accumulator_max']):<6d}"
        )
        reduce_strategy = record.get("thc_reduce_strategy") or "butterfly"
        aux_str += f" had_dim={int(record['hadamard_dim']):<6d} reduce={reduce_strategy}"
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
    if record.get("schedule") in {"dynamiq", "fixed_data_biased_error"} and record["quantizer"] in {"AEE", "MEE"}:
        allocation_str = (
            " alloc=[2:{avg_2:.1f} 4:{avg_4:.1f} 8:{avg_8:.1f} 16:{avg_16:.1f}]"
            " mode={mode}"
        ).format(
            avg_2=float(record["avg_2bit_chunks"]),
            avg_4=float(record["avg_4bit_chunks"]),
            avg_8=float(record["avg_8bit_chunks"]),
            avg_16=float(record["avg_16bit_chunks"]),
            mode=str(record.get("allocation_mode", "-")),
        )
        if any(
            record.get(f"{method}_biased_error") is not None
            for method in HIERARCHICAL_DYNAMIQ_METHODS
        ):
            allocation_str += (
                " hier_alloc=[2:{num_2:d} 4:{num_4:d} 8:{num_8:d} 16:{num_16:d}]"
                " hier_mode={mode}"
            ).format(
                num_2=int(record["hierarchical_num_2bit_super_buckets"]),
                num_4=int(record["hierarchical_num_4bit_super_buckets"]),
                num_8=int(record["hierarchical_num_8bit_super_buckets"]),
                num_16=int(record["hierarchical_num_16bit_super_buckets"]),
                mode=str(record.get("hierarchical_allocation_mode", "-")),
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
    initialize_biased_error_progress_log(args.progress_log)
    if args.progress_log is not None:
        print(f"Writing trial-to-date biased-error progress log to {args.progress_log}")
    records = build_records(args, emit_records=True)
    if args.output is not None and records:
        write_csv(records, args.output)


if __name__ == "__main__":
    main()
