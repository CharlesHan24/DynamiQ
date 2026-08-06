# Large-scale simulation

Run every camera-ready experiment from the repository root with one command:

```bash
./large_scale_sim/run_camera_ready_experiments.sh
```

The launcher runs `N=8192` and `b={5, 6, 8.5}` on the log-normal and
double-log-normal inputs. It reports only these four configurations:

- DynamiQ MEE, correlated hierarchical quantization, ring
- MXFP8 E4M3, ring
- DynamiQ MEE, correlated hierarchical quantization, Butterfly
- MXFP8 E4M3, Butterfly

THC and AEE are not selected. Each distribution produces a final CSV, a
trial-to-date progress CSV, and a console log under a timestamped directory in
`large_scale_sim/results/`.

The defaults run 100 stochastic trials with seed 6. For a quick artifact smoke
test, the workload can be reduced without editing the script. For example:

```bash
LOG_N=7 NTRIALS=1 NUM_CHUNKS=512 \
  ./large_scale_sim/run_camera_ready_experiments.sh
```

Set `RESULTS_DIR` to choose the output directory or `PYTHON_BIN` to select a
specific Python 3 executable. On the original cluster, the script automatically
loads `python/3.8.5` when `python3` is not already available.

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
