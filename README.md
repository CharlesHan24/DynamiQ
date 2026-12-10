# DynamiQ SIGCOMM '26

This repository contains:

* the multi-node testbed evaluation used for the SIGCOMM artifact reproduction under `testbed_evaluation/`, and
* the LLM simulation workloads under `simulations_llm/`, and
* the reproducible time-to-accuracy post-processing under `plotting/`, and
* the Section 6.2, Table 7, and Figure 19 statistical simulations under `large_scale_sim/`.

## Testbed Assumptions

This artifact targets the testbed configuration used for the SIGCOMM evaluation:

* 4 GPU nodes.
* 2 NVIDIA RTX A6000 GPUs per node.
* The two GPUs on each node are connected by an intra-node NVLink link reported as `NV4`.
* The reproduced paper-artifact configuration uses one 100 Gbps RDMA NIC rail per node.
* Each node launches 2 ranks, so the full 4-node evaluation runs with `WORLD_SIZE=8`.

The code also supports a two-rail RDMA configuration via `--rails 2`, `--iface0`, and `--iface1`. However, the validated testbed reproduction uses `--rails 1`. Treat the two-rail path as an additional supported code path rather than the default paper-reproduction configuration.

Before running the full evaluation, select four idle nodes and export them as a comma-separated list:

```bash
export DYNAMIQ_NODES=node0,node1,node2,node3
```

Each selected node should have an available NV4-connected GPU pair. The launcher can try several candidate GPU pairs via `--gpu-pair-starts`.

## Environment

Set the repository root as:

```bash
export DYNAMIQ_HOME=/path/to/dynamiq_artifact
cd "$DYNAMIQ_HOME"
```

Create the Python environment and install the Python dependencies:

```bash
conda create -n llm python=3.9 pip
conda activate llm

# Install a CUDA 11.8 PyTorch build, then verify NCCL reports 2.19.3.
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

See `ENVIRONMENT_REQUIREMENTS.md` for the tested package versions and the
non-Python requirements, including CUDA, NCCL, compiler, RDMA, and build tools.
The full exported `llm` experiment environment is available in
[`environment-llm.yml`](environment-llm.yml); see `ENVIRONMENT_REQUIREMENTS.md`
for the snapshot's recreation limitations.

Both the qsub and SSH launchers need CUDA and a compatible GCC installation
on every worker. Set these paths for your cluster before building or launching
(the GCC root must contain `bin/gcc` and `bin/g++`):

```bash
export CUDA_HOME=/path/to/cuda-11.8
export GCC_HOME=/path/to/gcc
export TORCH_CUDA_ARCH_LIST='8.6'  # RTX A6000; adjust for your GPUs.
export CC="$GCC_HOME/bin/gcc"
export CXX="$GCC_HOME/bin/g++"
```

The launchers use the `llm` conda environment by default. These flags can
override the environment name and toolchain settings:

```bash
--conda-env <env-name>
--cuda-home <cuda-path>
--gcc-home <gcc-path>
--cuda-arch-list <arch-list>
```

For testbed jobs, `--gcc-home` takes precedence over the exported `GCC_HOME`.
The submitter passes the selected root as a command-line argument to each
worker, including over SSH. After activating conda, the worker sets
`CC=<gcc-root>/bin/gcc` and `CXX=<gcc-root>/bin/g++`. Setting only `CC` or `CXX`
on the submitting host does not override this choice. The RDMA extension's
PyTorch JIT build uses this worker-side `CC` for NVCC's `-ccbin`.

The same submit wrappers can be used in two ways:

* `--launch-mode qsub` (default): submit one SGE job per node.
* `--launch-mode direct`: `ssh` into each selected host and invoke the same `qsub_*_node.zsh` launcher directly.

For `--launch-mode direct`, ensure that:

* the repository is visible at the same `$DYNAMIQ_HOME` path on every selected node,
* the launching machine can `ssh` to each selected node without interactive prompts, and
* the conda/CUDA/GCC paths passed to the wrapper are valid on every selected node.

For an interactive sanity check:

```bash
source ~/.zshrc
conda activate llm
cd "$DYNAMIQ_HOME"

python - <<'PY'
import torch
print("python ok")
print("torch", torch.__version__)
print("cuda runtime", torch.version.cuda)
print("cuda available", torch.cuda.is_available())
print("nccl", torch.cuda.nccl.version() if torch.cuda.is_available() else "n/a")
PY
```

The training scripts download datasets and models through Hugging Face when they
are not already cached. By default they use Hugging Face's normal cache
locations, usually under `~/.cache/huggingface`.

To use explicit cache directories, either export:

```bash
export DYNAMIQ_DATA_CACHE="$DYNAMIQ_HOME/hf_data"
export DYNAMIQ_MODEL_CACHE="$DYNAMIQ_HOME/hf_models"
```

or pass cache paths to the launchers:

```bash
--data-cache-dir "$DYNAMIQ_HOME/hf_data"
--model-cache-dir "$DYNAMIQ_HOME/hf_models"
```

The Llama and Gemma runs use gated Hugging Face model repositories. Before
running those jobs on a new machine, accept the model licenses on Hugging Face
and authenticate once:

```bash
huggingface-cli login
```


# Testbed evaluation

We first provide instructions on how to run the throughput performance evaluation in the `testbed_evaluation/` folder. These are used to reproduce the main experiments in `figure 6`.

Before launching the testbed jobs, generate the fixed sampling-order files:

```bash
cd "$DYNAMIQ_HOME/testbed_evaluation"
python gen_rand.py
```

This writes deterministic sampling-order files under:

```bash
testbed_evaluation/models/
```

In particular, `gen_rand.py` creates the `indices_2_3.pkl`, `indices_4_3.pkl`, and `indices_8_3.pkl` files used by the testbed training runs.

## Build the Kernels

Build the CUDA compression extension and copy it into the testbed hook package:

```bash
cd "$DYNAMIQ_HOME/testbed_evaluation"
./build_eden_utils_llm.zsh
```

This runs `cuda_kernels/setup.py build_ext --inplace` and copies the resulting `eden_utils*.so` into:

```bash
testbed_evaluation/new_comm_hooks/
```

The RDMA all-reduce extension under `rdma_comm_compress/ring_allreduce_ext/` is JIT-built on first import by PyTorch. To prebuild it explicitly:

```bash
cd "$DYNAMIQ_HOME"
source ~/.zshrc
conda activate llm

export CC="$GCC_HOME/bin/gcc"
export CXX="$GCC_HOME/bin/g++"

python - <<'PY'
from rdma_comm_compress.ring_allreduce_ext import load_ring_allreduce_ext
load_ring_allreduce_ext(verbose=True)
PY
```

## Smoke Test

Run a small communication-hook smoke test before launching the full evaluation:

```bash
cd "$DYNAMIQ_HOME/testbed_evaluation"

./submit_qsub_smoke_new_comm_hooks.zsh \
  --nodes "$DYNAMIQ_NODES" \
  --aggregation-method dynamiQ_aee_5bit \
  --steps 1 \
  --numel 1048576 \
  --rails 1 \
  --sync
```

If you are not using SGE, launch the same smoke test directly over `ssh` with:

```bash
cd "$DYNAMIQ_HOME/testbed_evaluation"

./submit_qsub_smoke_new_comm_hooks.zsh \
  --launch-mode direct \
  --gcc-home "$GCC_HOME" \
  --cuda-home "$CUDA_HOME" \
  --nodes "$DYNAMIQ_NODES" \
  --aggregation-method dynamiQ_aee_5bit \
  --steps 1 \
  --numel 1048576 \
  --rails 1
```

In direct mode, the wrapper uses `ssh` to invoke `qsub_smoke_new_comm_hooks_node.zsh` on each selected host and waits for those node-level launchers to finish.

To exercise the butterfly all-reduce path in the smoke test, add `--topology butterfly`.
For example:

```bash
cd "$DYNAMIQ_HOME/testbed_evaluation"

./submit_qsub_smoke_new_comm_hooks.zsh \
  --topology butterfly \
  --nodes "$DYNAMIQ_NODES" \
  --aggregation-method dynamiQ_mee_5bit \
  --steps 1 \
  --numel 1048576 \
  --rails 1 \
  --expect-butterfly-rdma \
  --sync
```

With `--topology butterfly`, the launcher automatically rewrites methods such as
`bf16`, `omnireduce`, `thc`, or `dynamiQ_mee_5bit_dynamic_bitrate` to their
`*_butterfly` variants if needed.

The reproduced artifact configuration uses `--rails 1`.

On systems with two working RDMA interfaces, the two-rail path can be exercised with:

```bash
--rails 2 --iface0 <iface0> --iface1 <iface1>
```

Smoke-test outputs are written to:

```bash
testbed_evaluation/smoke_job_results/<run_id>/
```

A successful run should produce per-node stdout/stderr files and `node_<rank>.status` files without failures.

## End-to-End Evaluation

The full testbed launcher is:

```bash
cd "$DYNAMIQ_HOME/testbed_evaluation"

./submit_qsub_llm_hook_matrix.zsh \
  --nodes "$DYNAMIQ_NODES" \
  --rails 1 \
  --dynamic-pipeline-rdma 1 \
  --pipeline-chunk-mb 8 \
  --pipeline-inflight 2
```

If you are not using SGE, launch the same evaluation directly over `ssh` with:

```bash
cd "$DYNAMIQ_HOME/testbed_evaluation"

./submit_qsub_llm_hook_matrix.zsh \
  --launch-mode direct \
  --gcc-home "$GCC_HOME" \
  --cuda-home "$CUDA_HOME" \
  --nodes "$DYNAMIQ_NODES" \
  --rails 1 \
  --dynamic-pipeline-rdma 1 \
  --pipeline-chunk-mb 8 \
  --pipeline-inflight 2
```

In direct mode, the wrapper uses `ssh` to invoke `qsub_llm_hook_matrix_node.zsh` on each selected host. The per-node `ssh` launcher logs are written as `*.direct.out` and `*.direct.err`, while the per-method training logs remain under the usual run directory.

By default, this runs four task/model combinations:

* `causal:llama:meta-llama/Llama-3.2-1B`
* `causal:gemma:gemma`
* `mmlu:llama:meta-llama/Llama-3.2-1B`
* `wikitext:bert-large:bert-large-cased`

The task names map to the following training scripts:

* `causal` → `train_llm_causal.py`
* `mmlu` → `train_llm_mmlu.py`
* `wikitext`, `maskedlm`, or `mlm` → `train_llm_maskedlm_bert.py`

Results are written to:

```bash
testbed_evaluation/llm_hook_matrix_results/<run_id>/
```

Each run directory contains per-method logs, `command.log`, scheduler stdout/stderr, and `node_<rank>.status` files.

For a shorter command-generation check:

```bash
./submit_qsub_llm_hook_matrix.zsh \
  --nodes "$DYNAMIQ_NODES" \
  --combos wikitext:bert-large:bert-large-cased \
  --aggregation-methods bf16,dynamiQ_mee_5bit_dynamic_bitrate \
  --num-train-epochs 1 \
  --rails 1 \
  --dry-run
```

Remove `--dry-run` to submit the job.

The same `--dry-run` flag also works with `--launch-mode direct`; in that case the wrapper prints the exact `ssh` commands instead of running them.

## Butterfly All-Reduce

The testbed launchers also expose:

```bash
--topology butterfly
```

This keeps the usual method names at the command line and maps them to butterfly
variants internally, for example:

* `bf16` → `bf16_butterfly`
* `omnireduce` → `omnireduce_butterfly`
* `dynamiQ_mee_5bit_dynamic_bitrate` → `dynamiQ_mee_5bit_dynamic_bitrate_butterfly`

To reproduce the butterfly-allreduce testbed runs corresponding to Table 5, run:

```bash
cd "$DYNAMIQ_HOME/testbed_evaluation"

./submit_qsub_llm_hook_matrix.zsh \
  --topology butterfly \
  --nodes "$DYNAMIQ_NODES" \
  --aggregation-methods bf16,omnireduce,thc,dynamiQ_mee_5bit_dynamic_bitrate \
  --rails 1 \
  --dynamic-pipeline-rdma 0 \
  --pipeline-chunk-mb 8 \
  --pipeline-inflight 2
```

If you are not using SGE, add `--launch-mode direct` to the same command.

## Important Parameters

* `--nodes`: comma-separated host list. Use four nodes for the full paper-artifact reproduction. Each node launches two ranks.
* `--launch-mode`: `qsub` submits through SGE; `direct` launches the same node-level scripts over `ssh`.
* `--topology`: `ring` keeps the default topology; `butterfly` rewrites the selected methods to butterfly all-reduce variants.
* `--aggregation-methods`: comma-separated communication hooks. The default is `bf16,MXfp8,fp4,fp6,zero,dynamiQ_aee_5bit,dynamiQ_mee_5bit,dynamiQ_mee_5bit_dynamic_bitrate,omnireduce,thc`. To reproduce figure 7 and table 4 with varied bitrate for DynamiQ, simply change `5bit` to `3bit`, `4bit`, `5bit`, `6bit` and `7bit`.
* `--rails`: number of RDMA rails. Use `--rails 1` for the reproduced paper-artifact configuration. Use `--rails 2` only on systems with two working RDMA interfaces.
* `--iface0`, `--iface1`: network interface names for one-rail or two-rail RDMA runs.
* `--dynamic-pipeline-rdma`: enables the pipelined dynamic AEE/MEE RDMA path.
* `--pipeline-chunk-mb`: RDMA pipeline tile size.
* `--pipeline-inflight`: number of in-flight tiles per rail.
* `--gpu-pair-starts`: ordered GPU pair starts to try on each node. The selected pair should be connected by NVLink/NV4.
* `--max-used-mb`: treats a GPU as busy if its memory usage is above this threshold.
* `--data-cache-dir`, `--model-cache-dir`: optional Hugging Face cache directories for automatic dataset and model downloads.
* `--per-device-train-batch-size`, `--learning-rate`, `--num-train-epochs`: forwarded to the training scripts.
* `--extra-train-args`: raw extra arguments appended to each training command.

## Bandwidth Microbenchmarks

The communication module can be tested independently:

```bash
cd "$DYNAMIQ_HOME/rdma_comm_compress"

./submit_qsub_ring_allreduce.zsh \
  --nodes node0,node1 \
  --mode quantized \
  --nbits 4 \
  --rails 1 \
  --iface0 <iface0> \
  --numel 268435456 \
  --iters 20 \
  --warmup-iters 3 \
  --sync
```

For two-rail experiments on a system with two RDMA interfaces:

```bash
--rails 2 --iface0 <iface0> --iface1 <iface1>
```

See `rdma_comm_compress/README.md` for the ring all-reduce topology, bandwidth metrics, and debugging notes.

## Simulation Jobs

The repository also includes simulation-based LLM experiments under `simulations_llm/`. These jobs are used for the end-to-end simulated train without caring about the performance (speed), getting the round-to-accuracy results. These results, together with the testbed evaluation where we can measure the time-per-round data, will be used to reproduce the end-to-end time-to-accuracy (TTA) figures such as `figure 4` and `figure 5`: TTA = round-to-accuracy * time-per-round.

For the full simulation workflow, including:

* required pre-generated correlated-random data,
* `qsub` and direct `ssh` launch modes,
* ring and butterfly topology selection,
* worker-count and node-count conventions, and
* concrete command-line launch examples, including the butterfly-allreduce runs for Figure 9,

see [simulations_llm/README.md](simulations_llm/README.md).

Typical simulation entry points from the repository root are:

```bash
python simulations_llm/gen_correlated_rand.py
simulations_llm/submit_qsub_simulation_matrix.zsh --dry-run
simulations_llm/submit_qsub_simulation_matrix.zsh --launch-mode direct --dry-run
```

### TinyBERT GLUE Scalability (Figure 11)

The TinyBERT/QNLI experiment is
`simulations_llm/distributed_glue.py`. It uses the shared DDP communication hooks,
keeps a global batch of 1,024 across worker counts, and logs validation cross
entropy and vNMSE. The default learning rate is `2e-4` and the default seed is 63.

From the repository root on eight allocated GPUs, run the BF16 baseline.

```bash
torchrun --standalone --nproc_per_node=8 simulations_llm/distributed_glue.py \
  --aggregation_method bf16 --output_dir simulations_llm/results/qnli-8-bf16
```

The [Figure 11 instructions](simulations_llm/README.md#tinybert-glue-scalability-figure-11) cover the method matrix,
8–64 workers, random-input preparation, the training schedule and
the loss comparison against BF16. The script uses the current hooks;
agreement with the original Figure 11 requires validation, including THC's
historical 12-bit setting above eight workers.

### Time-to-Accuracy Figures

After running a simulation and its matching testbed experiment, copy the
example manifest and replace each method's two result addresses:

```bash
cp plotting/time_to_accuracy_manifest.example.json my_tta_manifest.json
python plotting/plot_time_to_accuracy.py my_tta_manifest.json --validate-only
python plotting/plot_time_to_accuracy.py my_tta_manifest.json
```

Each address may be either a method's `results.txt` or its
`method_<index>_<name>/` directory. The plotter reads the simulated metric at
each explicit optimization step, reads the measured seconds per step, and
plots `step * seconds_per_step`. It also writes the combined data to CSV and a
machine-readable JSON summary. Method colors and markers are stable regardless
of manifest order and match the original plotting scripts; in particular,
BF16 is always blue with circle markers.

See [plotting/README.md](plotting/README.md) for the complete manifest schema,
supported log formats, outputs, and fixed style table.


### Supplemental Figures 1, 3 and 12

The supplemental plotter is `plotting/plot_figure_1_3_12.py`, which regenerates Figure 1/3/12. For example, to regenerate Figure 3, simply run:

```bash
python plotting/plot_figure_1_3_12.py 3 --output figure3.pdf
```
For reproduction, we have included the corresponding gradient distribution data.

## Large-Scale Simulation (Section 6.2, Table 7, and Figure 19)

The recovered vNMSE simulator and Table 7 launcher are under
`large_scale_sim/`. They need Python 3 and NumPy and run on a CPU without the
GPU/RDMA testbed. From the repository root:

```bash
conda activate llm
python large_scale_sim/run_table7.py --dry-run
python large_scale_sim/run_table7.py
```

The launcher explicitly selects 8,192 workers, 524,288 groups of 16 coordinates,
bit budgets 5, 6, and 8.5, and double-log-normal inputs. It runs seeds 6–9 with
one trial each, evaluating DynamiQ MEE and MXFP8 E4M3 with ring and butterfly
aggregation. It saves per-seed CSVs/logs, averaged vNMSE tables, commands, and
settings with elapsed times under `large_scale_sim/results/`. Pass
`--input-distribution lognormal` to investigate the alternative distribution.
The existing `run_camera_ready_experiments.sh` delegates to this launcher.

For a short end-to-end check:

```bash
python large_scale_sim/run_table7.py --log-n 7 --num-chunks 512 --repeats 2
```

Four recovered historical DynamiQ averages match Table 7 at the published
precision. Other entries and the recovered sample dimensions differ from the
paper; a full-scale rerun with this recovered source has not yet been verified.
See [the Table 7 guide](large_scale_sim/README.md#table-7-simulation-workflow-section-62)
for exact settings, the archived CSVs, and remaining discrepancies.

Reproduce the empirical and fitted CDF curves in Figure 19 with:

```bash
python large_scale_sim/calculating_two_lognormal.py
```

This uses the embedded Figure 19 measurements and writes `figure19_cdf.pdf`,
`figure19_cdf.png`, separate legend files, and `figure19_fit.json` under
`large_scale_sim/results/figure19/`. The JSON file records the one- and
two-lognormal KS distances, BIC values, mixture weights, log-space means, and
variances. To fit another set of positive norms, pass `--norms-file` with a
`.npy`, CSV, or whitespace-delimited file.

See [large_scale_sim/README.md](large_scale_sim/README.md) for output details and
optional overrides.


## Scope of This Artifact

This repository contains the testbed and simulation artifact code for DynamiQ compression-aware distributed training.

* `cuda_kernels/`: CUDA compression and decompression kernels used by the DynamiQ communication hooks.
* `large_scale_sim/`: Section 6.2 and Table 7 aggregation-error simulations and the Figure 19 CDF fit.
* `plotting/`: time-to-accuracy plotting, vNMSE calculation/curves from simulation error logs, and supplemental Figures 1, 3 and 12.
* `rdma_comm_compress/`: RDMA/NVLink communication microbenchmarks and the staged GPU→CPU→RDMA→CPU→GPU transport used by the hooks.
* `simulations_llm/`: distributed LLM and TinyBERT GLUE training experiments, shared communication hooks, and launch scripts.
* `testbed_evaluation/`: end-to-end training evaluations for causal language modeling, MMLU, and Wikitext-103 masked language modeling.

Figures covered by this repository include Figures 1, 3, 4, 5, 6, 7, 9, 10, 11, 12, 18, 19, and Figures 14, 15, and 16 (zoomed-out versions). 

Tables covered by the artifact:

| Table | Reproduction workflow |
| --- | --- |
| Tables 3, 4, and 5 | The simulation and testbed evaluation workflows described above |
| **Table 7** | [`large_scale_sim/`](large_scale_sim/README.md#table-7-simulation-workflow-section-62), launched with `python large_scale_sim/run_table7.py`; recovered configuration and historical matches are documented, with remaining discrepancies identified |

For Figure 18, run the [simulation workflows](simulations_llm/README.md) for
each workload and aggregation method with `--measure_comm_error`, then use
[the vNMSE postprocessor](plotting/README.md#vnmse-figure-18) on the
generated `log.txt` or `comm_error_vnmse.tsv` files to calculate and plot the
per-round error curves. The shared logs are examples for checking this
postprocessing; the simulation code generates the logs for the full figure.
The authors have confirmed that this workflow reproduces the Figure 18 results.


