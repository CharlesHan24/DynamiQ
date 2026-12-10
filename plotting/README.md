# Evaluation postprocessing

## vNMSE: Figure 18

`calculate_vnmse.py` converts a simulation's `log.txt` into per-record vNMSE
and its arithmetic mean. It also accepts `comm_error_vnmse.tsv` from the current
simulation hooks. Numeric processing uses only the Python 3 standard library;
`--plot` additionally requires Matplotlib.

From the repository root, with the `llm` environment active:

```bash
python plotting/calculate_vnmse.py /path/to/log.txt \
  --labels DynamiQ --output-dir results/vnmse_dynamiq --plot
```

The legacy file contains three whitespace-separated numbers per row:

```text
l2_error  l2_norm  pred_l2_norm
```

The header above describes the columns; legacy files have no header. The
simulation hook records **squared** error and **squared** norms, summed across
gradient buckets for one backward pass, and resets the counters after writing
the row. These are not cumulative totals across training. The calculation is:

```text
vNMSE[row] = l2_error[row] / (l2_norm[row] + 1e-11)
mean vNMSE = arithmetic mean of the selected per-row vNMSE values
```

The denominator guard matches `simulations_llm/new_comm_hooks/comm_hooks.py`.
Do not square the logged values again, normalize by `pred_l2_norm`, or divide
the sum of all errors by the sum of all norms: that last operation weights
training rounds by gradient magnitude. TSV inputs are recalculated from their
raw fields, not taken from the precomputed `vnmse` column.

By default all measurements are used, including any initial zero-error warmup
rows. `--skip-rows N` and `--max-rows N` select an explicit range of measurements.
No warmup removal, smoothing, or subsampling is implicit. A legacy row has no
optimizer-step identifier: the exported `record_index` starts at zero, and the
original physical line number is also retained. It corresponds to an optimizer
step only when one logged backward pass occurs per step; gradient accumulation
or appended/resumed runs can change that relationship. TSV `batch_idx` and
`aggregation_method` fields are preserved when present.

Multiple logs can be compared in one command:

```bash
RESULTS_ROOT=/path/to/dynamiq_results
python plotting/calculate_vnmse.py \
  "$RESULTS_ROOT/results_bf16/log.txt" \
  "$RESULTS_ROOT/results_dynamiq/log.txt" \
  "$RESULTS_ROOT/results_mxfp8/log.txt" \
  "$RESULTS_ROOT/results_mxfp4/log.txt" \
  --labels BF16 DynamiQ MXFP8 MXFP4 \
  --max-rows 10000 --output-dir results/vnmse_mmlu_10000 \
  --plot --title "LLaMA 1B MMLU"
```

Outputs in the new or empty directory:

- `vnmse_series.csv`: raw squared norms/errors and vNMSE for every selected row.
- `vnmse_summary.csv`: per-input mean, sample standard deviation, min/max,
  selected index range, total/selected row counts, denominator guard, zero-norm
  count, input path, and SHA-256 checksum. Standard deviation is across logged
  rows, not across independent training runs.
- With `--plot`, `vnmse_curve.pdf` and `vnmse_curve.png`: unsmoothed curves on
  logarithmic axes. Zero values remain in the CSVs but are omitted from the plot.

Malformed, nonfinite, or negative measurements cause a line-numbered error;
empty logs are rejected rather than reported as zero vNMSE. The supplied
`throughput_*/log.txt` files are empty and cannot supply these measurements.
For new simulation runs, enable `--measure_comm_error` as described in the
[simulation guide](../simulations_llm/README.md).

### Reference checks and reproduction scope

The shared `dynamiq_results/results_*/log.txt` samples each contain 22,408 rows.
Processing them gives:

| Sample | Mean over all 22,408 rows | Mean over first 10,000 rows |
| --- | --- | --- |
| BF16 | 0 | 0 |
| DynamiQ | 0.0009650111179168227 | 0.0009611089966544335 |
| MXFP8 | 0.0028927764712543577 | 0.002986479213240082 |
| MXFP4 | 0.08654368533921229 | 0.09038360277664234 |

The 10,000-row selection corresponds to Figure 18's displayed horizontal
range; its averages are close to Table 3's MMLU entries. This is a diagnostic
comparison, not evidence that the paper averaged that exact range. The paper
describes Table 3 as an entire-training average, so the range must be recorded
when reporting a comparison. The reference summaries with input checksums are
in [`reference_outputs/vnmse/`](reference_outputs/vnmse/README.md).

### Reproduce Figure 18

Figure 18 is reproduced by generating training logs and then calculating their
vNMSE curves:

1. Follow the [simulation launch guide](../simulations_llm/README.md) to run the
   BERT-large MaskedLM, Gemma 1B Chat, LLaMA 1B Chat, and LLaMA 1B MMLU
   workloads with the methods shown in Figure 18. Use the paper's ring
   configuration and enable logging through
   `--extra-train-args "--measure_comm_error"`.
2. Collect each run's `output/log.txt` or `output/comm_error_vnmse.tsv`.
3. Run `calculate_vnmse.py` with the method logs for each workload, corresponding
   `--labels`, and `--plot`. Select `--max-rows 10000` for the displayed range
   when one logged backward pass corresponds to one training step. Use a
   separate output directory for each workload.

The resulting per-round vNMSE curves reproduce Figure 18; the authors have
confirmed agreement with the published results. The supplied MMLU logs are
examples to exercise the calculation without rerunning training. They are not
the required source for every panel: the simulation workflow generates those
logs. The sample-log checks above validate the postprocessor separately from
the full training workflow.

## Time-to-accuracy plotting

`plot_time_to_accuracy.py` combines two measurements for each communication
method:

1. A convergence curve from `simulations_llm`, expressed as metric versus
   optimization step.
2. A measured time per optimization step from `testbed_evaluation`.

For every point, the script computes:

```text
time-to-accuracy = simulation step × measured seconds per step
```

## Input manifest

Copy and edit the example manifest:

```bash
cp plotting/time_to_accuracy_manifest.example.json my_tta_manifest.json
```

Each method entry has this format:

```json
{
  "id": "bf16",
  "label": "BF16",
  "style_key": "bf16",
  "simulation_result": "path/to/simulation/method_0_bf16",
  "testbed_result": "path/to/testbed/method_0_bf16"
}
```

The result addresses may point directly to `results.txt` or to its containing
`method_<index>_<aggregation_method>/` directory. Relative paths are resolved
relative to the manifest, not the current working directory.

The simulation parser reads the explicit `step` field and supports
`perplexity`, `accuracy`, `eval_loss`, and `train_loss`. Set the top-level
`metric` to one of those values or to `auto`. Accuracy values are multiplied by
100 by default because the training logs record fractions; set `metric_scale`
to `1.0` if an input already stores percentages.

The testbed parser recognizes the current output:

```text
measured_steps 100 elapsed_seconds ... avg_seconds_per_step 0.778671
```

It also recognizes the legacy `Average time per step = ...` format and
steps-per-second measurements. If a file contains multiple measurements,
`timing_reduction` selects `last` (default), `mean`, or `median`.

## Run

Validate all paths and input formats first:

```bash
python plotting/plot_time_to_accuracy.py my_tta_manifest.json --validate-only
```

Then generate the figure and combined data:

```bash
python plotting/plot_time_to_accuracy.py my_tta_manifest.json
```

The output directory contains:

- `<output_stem>.pdf` and `<output_stem>.png`
- `<output_stem>_legend.pdf` and `<output_stem>_legend.png` when a separate
  legend is requested
- `<output_stem>.csv`, containing every combined step/time/metric point
- `<output_stem>_summary.json`, recording resolved inputs, timings, styles, and
  optional target crossings

Set `target` in the manifest to report the first measured point reaching an
accuracy or perplexity threshold. The target value uses the plotted metric
units.

## Stable method styles

Colors and markers are fixed by method family and do not depend on manifest
order. They match `plot_accuracy7.py`:

| `style_key` | Method family | Color | Marker |
| --- | --- | --- | --- |
| `bf16` | BF16 | blue (`#007FFF`) | circle (`o`) |
| `dynamiq` | DynamiQ | orange (`#ED7014`) | triangle (`^`) |
| `mxfp8` | MXFP8 | green (`#41de22`) | square (`s`) |
| `omnireduce` | OmniReduce | black | down triangle (`v`) |
| `fp4` | FP4 | yellow (`#f6e205`) | X (`X`) |
| `fp6` | FP6 | purple (`#8A2BE2`) | diamond (`D`) |
| `thc` | THC | brown (`#964b00`) | star (`*`) |
| `extra` | Additional series | red (`#eb3223`) | pentagon (`p`) |

Known method names are inferred automatically, but explicitly recording
`style_key` in camera-ready manifests is recommended.

## Supplemental figures 1, 3 and 12

Run these commands from the artifact root with Python 3.9+, NumPy and Matplotlib.
The commands read trusted NumPy pickle streams and write one multi-panel PDF per
figure. The PNGs in `plotting/reference_outputs/supplemental/` are excerpts
from the published paper. They provide a visual reference for Figures 1 and 12.

### Figure 3 — included measurements

```sh
python plotting/plot_figure_1_3_12.py 3 --output figure3.pdf
```

The two original histogram dumps are in `plotting/figure3_inputs/`.
The unsuffixed file matches the LLaMA 1B MMLU panel and the `_2.dat` file
matches Gemma 1B Chat. The hook counted the square root of the sum of worker
squared norms in base-1.05 log bins with offset 5000. The plot uses the first
of the two arrays in each dump, maps bin indices back to squared-norm units
and includes all histogram mass in the CDF. The dashed lines are the historical
2-to-4 and 4-to-8 thresholds. With a different run, pass its histograms via
`--llama` and `--gemma` and its cutoffs via `--thresholds T24 T48`.

### Figure 1 — requires two aggregate-gradient dumps

```sh
python plotting/plot_figure_1_3_12.py 1 --llama llama/whole_agg_gradient.dat \
  --gemma gemma/whole_agg_gradient_2.dat --seed 0 --output figure1.pdf
```

Replace the example paths with the corresponding workload files. Each pickle
contains one flat ground-truth gradient bucket averaged across workers, as
written to `whole_agg_gradient_fout` by `wrapper_hook`. For each panel the
script drops each bucket's incomplete tail, pools the retained coordinates and
compares contiguous groups with a shuffle of that same pool. The group sizes
are 16 and 256. The old script did not record a shuffle seed. Allow RAM for the
retained coordinates of one workload plus a bucket and norm-calculation workspace.

### Figure 12 — requires four hierarchical error logs

```sh
python plotting/plot_figure_1_3_12.py 12 \
  --llama-mee llama/mee.dat --llama-aee llama/aee.dat \
  --gemma-mee gemma/mee.dat --gemma-aee gemma/aee.dat
```

Supply a non-uniform (MEE) and uniform (AEE) log for each workload. These are
the hierarchical `static_error_log_*.dat` files. Each record stores six 1-D
arrays, alternating squared error and squared ground-truth norm in high, 4-bit
and 2-bit allocation order. The hierarchy determines the allocation per
super-group, but the writer takes each norm over an individual group.

For each super-group, the script sums the squared errors of its 16 consecutive
groups and divides by the sum of their reference energies. It uses this
calculation for both methods, reports excluded zero-energy super-groups and
writes `figure12.pdf` by default. The hook passes 7 to the high-slot quantizer,
while the paper labels that panel 8b. The plot labels this panel “high slot”.

The aggregate-gradient and hierarchical error streams are external inputs.
A rank/bucket PyTorch snapshot is a different format and contains no measured
uniform or non-uniform quantization errors. Use `--help` after each figure
number for the available options.
