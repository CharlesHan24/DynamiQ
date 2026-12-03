# Large-scale simulation: Table 7 and Figure 19

## Table 7 simulation workflow (Section 6.2)

`scale_sim.py` contains the recovered `new_sim_error_real_dynamiq.py` vNMSE
simulator with trailing whitespace removed; its computational code is unchanged. It replaces the accidentally
uploaded fixed-data bias-analysis version. It runs on a CPU with Python 3 and
NumPy; the GPU/RDMA testbed is not required.

From the repository root:

```bash
conda activate llm
python large_scale_sim/run_table7.py --dry-run
python large_scale_sim/run_table7.py
```

The new launcher makes the recovered configuration explicit instead of relying
on the research script's changing defaults:

| Setting | Default |
| --- | --- |
| Workers | 8,192 (`--log-n 13`) |
| Groups per worker | 524288 (`--num-chunks 524288`) |
| Coordinates per group | 16 (`--bucket-size 16`) |
| Coordinates per worker | 8,388,608 |
| Input distribution | `double_lognormal` |
| Independent seeds | 6, 7, 8, 9 (`--seed-start 6 --repeats 4`) |
| Trials per seed | 1 (`--trials 1`) |
| Bit budgets | 5, 6, 8.5 |
| Metadata/headroom | 0.625 bits per coordinate |
| Groups processed per batch | 64 (`--chunk-batch-size 64`) |

For each seed, the launcher evaluates DynamiQ MEE ring (`dynamic_correlated`),
DynamiQ MEE butterfly (`butterfly`), MXFP8 E4M3 ring, and MXFP8 E4M3 butterfly.
All four methods use the same generated data within that run. AEE and THC are
excluded. The output metric is vNMSE: squared aggregation error divided by the
squared norm of the exact sum, averaged over trials and then over seeds.

To investigate the single-log-normal setup separately:

```bash
python large_scale_sim/run_table7.py --input-distribution lognormal
```

Use `--output-dir` to select a new or empty directory. Otherwise the launcher
creates a timestamped directory under `large_scale_sim/results/`. Existing
nonempty directories are rejected to avoid mixing runs. `--dry-run` prints the
exact commands without creating files or starting simulations.

### Outputs

| File | Contents |
| --- | --- |
| `<distribution>_repeat_<index>_seed_<seed>.csv` | Per-seed NMSE, vNMSE, and bias metrics |
| `<distribution>_repeat_<index>_seed_<seed>.log` | Exact command, simulator progress, and console results |
| `table7_summary.csv` | Mean vNMSE, sample standard deviation across seeds, and run settings |
| `table7_values.csv` | Four method rows and the three bit-budget columns, ready for comparison |
| `commands.txt` | Every simulation command |
| `run_metadata.json` | Settings, source checksum, seed list, exit codes, status, and elapsed times |

The simulator emits an MXFP8 row under each budget label, but MXFP8 has a fixed
8.5-bit cost. The table summary therefore includes MXFP8 only at 8.5 bits.
It does not average the duplicate budget labels as additional experiments.

## Figure 19 CDF

From the repository root, reproduce the Figure 19 CDF and lognormal-mixture fit
with:

```bash
python large_scale_sim/calculating_two_lognormal.py
```

The script deterministically fits one- and two-component lognormal models to
the embedded empirical gradient norms. It writes these files to
`large_scale_sim/results/figure19/`:

- `figure19_cdf.pdf` and `figure19_cdf.png`
- `figure19_legend.pdf` and `figure19_legend.png`
- `figure19_fit.json`, containing KS/BIC statistics and fitted parameters

An alternative data set can be supplied as a NumPy, CSV, or whitespace-delimited
file:

```bash
python large_scale_sim/calculating_two_lognormal.py \
  --norms-file /path/to/positive_norms.csv \
  --output-dir /path/to/results
```
