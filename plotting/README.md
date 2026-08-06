# Time-to-accuracy plotting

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
