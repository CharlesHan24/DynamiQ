# LLM Simulation Jobs

This directory contains the simulation training scripts and Grid Engine launch scripts used for the dynamiQ LLM experiments.

For the TinyBERT/QNLI experiment, follow the
[Figure 11 instructions](#tinybert-glue-scalability-figure-11).
The matrix launcher described in the following sections runs the causal LM,
MMLU and masked LM workloads.

Most users should launch jobs with:

```zsh
simulations_llm/submit_qsub_simulation_matrix.zsh
```

The submitter creates one qsub job per node and uses `simulations_llm/qsub_simulation_matrix_node.zsh` internally to run the right distributed training script with `accelerate launch`.

The same submitter also supports:

- `--launch-mode qsub` (default): submit one SGE job per node.
- `--launch-mode direct`: `ssh` into each selected host and invoke `simulations_llm/qsub_simulation_matrix_node.zsh` directly.
- `--topology butterfly`: automatically run butterfly variants of the selected aggregation methods.

For `--launch-mode direct`, ensure that:

- the repository is visible at the same path on every selected node,
- the launching machine can `ssh` to each selected node without interactive prompts, and
- the requested conda environment exists on every selected node.

## Required Setup

Install the repository's `requirements.txt`, which pins the standard
`accelerate==1.6.0` release. No edits to Accelerate's installed source are needed.
The training scripts use `DistributedDataParallelKwargs` for DDP configuration
and register the repository's `wrapper_hook` directly on the DDP model after
`accelerator.prepare()`, sharing the communication state with the training loop.

Before launching simulation jobs, generate the fixed sampling orders and correlated random data:

```zsh
python simulations_llm/gen_correlated_rand.py
```

This writes deterministic data under:

```text
simulations_llm/models/
simulations_llm/models/correlated_rand/
```

The `indices_*.pkl`, `indices_gemma_*.pkl`, `indices_mmlu_new_*.pkl`, and `indices_mmlu_new_gemma_*.pkl` files fix the data order so training behavior is reproducible across runs. The `models/correlated_rand/obj_*.pt` files are used by correlated-random communication methods and THC.

The correlated-random tensors are large. If you only need to refresh the fixed data-order files, run:

```zsh
python simulations_llm/gen_correlated_rand.py --skip-correlated-rand --skip-hadamard
```

The LLM datasets and pretrained models are loaded with Hugging Face APIs. If
they are not already cached, the scripts download them automatically. By default
they use Hugging Face's default cache locations.

To use explicit cache directories, either export:

```zsh
export DYNAMIQ_DATA_CACHE="hf_data"
export DYNAMIQ_MODEL_CACHE="hf_models"
```

or pass cache paths to the simulation launcher:

```zsh
simulations_llm/submit_qsub_simulation_matrix.zsh \
  --data-cache-dir "hf_data" \
  --model-cache-dir "hf_models"
```

The matrix runner resolves relative cache paths from `simulations_llm/`.
The Figure 11 commands below resolve them from the repository root.

The Llama and Gemma runs use gated Hugging Face model repositories. Before
running those jobs on a new machine, accept the model licenses on Hugging Face
and authenticate once:

```zsh
huggingface-cli login
```

## Quick Start

From the repository root, first inspect the generated qsub commands:

```zsh
simulations_llm/submit_qsub_simulation_matrix.zsh --dry-run
```

Then submit the default simulation matrix:

```zsh
simulations_llm/submit_qsub_simulation_matrix.zsh
```

To inspect the corresponding direct-launch commands instead, run:

```zsh
simulations_llm/submit_qsub_simulation_matrix.zsh \
  --launch-mode direct \
  --dry-run
```

To launch the default simulation matrix directly over `ssh`, run:

```zsh
simulations_llm/submit_qsub_simulation_matrix.zsh \
  --launch-mode direct
```

By default this runs:

- worker counts: `2,4,8`
- one rank per node
- tasks: causal LM with Llama, causal LM with Gemma, MMLU with Llama, and Wikitext-103 masked LM with BERT-large-cased
- aggregation method: `dynamiQ_mee_5bit_dynamic_bitrate`
- output root: `simulations_llm/simulation_matrix_results`

## Common Launches

Run only the 2-worker causal Llama experiment:

```zsh
simulations_llm/submit_qsub_simulation_matrix.zsh \
  --workers 2 \
  --combos causal:llama:meta-llama/Llama-3.2-1B
```

The same experiment in direct mode:

```zsh
simulations_llm/submit_qsub_simulation_matrix.zsh \
  --launch-mode direct \
  --workers 2 \
  --combos causal:llama:meta-llama/Llama-3.2-1B
```

Run all default tasks on a custom host list:

```zsh
simulations_llm/submit_qsub_simulation_matrix.zsh \
  --nodes chip-207-3,chip-207-4,chip-207-5,chip-207-6,chip-207-7,chip-207-8,chip-207-9,chip-207-10
```

The same launch over direct `ssh`:

```zsh
simulations_llm/submit_qsub_simulation_matrix.zsh \
  --launch-mode direct \
  --nodes chip-207-3,chip-207-4,chip-207-5,chip-207-6,chip-207-7,chip-207-8,chip-207-9,chip-207-10
```

Run only BERT masked LM:

```zsh
simulations_llm/submit_qsub_simulation_matrix.zsh \
  --workers 2,4,8 \
  --combos wikitext:bert-large:bert-large-cased
```

Override the aggregation methods:

```zsh
simulations_llm/submit_qsub_simulation_matrix.zsh \
  --aggregation-methods dynamiQ_mee_5bit_dynamic_bitrate,bf16
```

Run an 8-worker direct launch with two local ranks per node:

```zsh
simulations_llm/submit_qsub_simulation_matrix.zsh \
  --launch-mode direct \
  --workers 8 \
  --procs-per-node 2 \
  --nodes chip-207-3,chip-207-4,chip-207-5,chip-207-6
```

Run the same experiment on the butterfly all-reduce topology:

```zsh
simulations_llm/submit_qsub_simulation_matrix.zsh \
  --topology butterfly \
  --workers 8 \
  --procs-per-node 2 \
  --nodes chip-207-3,chip-207-4,chip-207-5,chip-207-6
```

Pass extra arguments directly to the training script:

```zsh
simulations_llm/submit_qsub_simulation_matrix.zsh \
  --extra-train-args "--measure_comm_error"
```

Enable communication-error logging, including vNMSE, for a simulation run:

```zsh
simulations_llm/submit_qsub_simulation_matrix.zsh \
  --workers 2 \
  --combos causal:llama:meta-llama/Llama-3.2-1B \
  --aggregation-methods dynamiQ_mee_5bit_dynamic_bitrate \
  --extra-train-args "--measure_comm_error"
```

With `--measure_comm_error`, rank 0 computes the exact all-reduce result for
each gradient bucket and writes error data summed across buckets for each
backward pass under each method's `output/` directory. The counters reset after
each logged pass. The legacy raw squared L2 sums are appended to `log.txt`.
The easier-to-parse file is `comm_error_vnmse.tsv`, whose `vnmse` column is
`l2_error / (l2_norm + 1e-11)`.

This logging provides the inputs for Figure 18: run the four workloads and
their aggregation methods with communication-error measurement enabled, then
calculate and plot the generated logs using the
[Figure 18 workflow](../plotting/README.md#reproduce-figure-18). The shared
sample logs demonstrate the postprocessing; fresh simulation runs generate
the logs for the full figure. The authors have confirmed agreement with the
published Figure 18 results.

## Task Format

Use `--combos` to choose experiments. It is a comma-separated list of triples:

```text
task:label:model
```

Supported tasks are:

- `causal`: runs `distributed_llm_clm.py`
- `mmlu`: runs `distributed_llm_mmlu.py`
- `wikitext`, `maskedlm`, or `mlm`: runs `distributed_maskedlm_bert.py`

The `label` is only used in job names and result paths. The `model` is passed to `--model_name_or_path`. The causal LM script maps `gemma` to `google/gemma-3-1b-it`.

Default combos:

```text
causal:llama:meta-llama/Llama-3.2-1B,
causal:gemma:gemma,
mmlu:llama:meta-llama/Llama-3.2-1B,
wikitext:bert-large:bert-large-cased
```

## Worker And Node Counts

`--workers` accepts `2`, `4`, and `8`, either singly or as a comma-separated list.

The number of qsub node jobs is:

```text
workers / procs-per-node
```

The default is `--procs-per-node 1`, so an 8-worker job uses 8 nodes. If you set `--procs-per-node 2`, the launcher requests two GPUs per qsub job and runs two local ranks per node.

The submitter checks that:

- `workers` is divisible by `procs-per-node`
- enough hosts were provided through `--nodes`

## Learning Rate And Epoch Defaults

The per-node runner computes learning rate and decay epochs automatically unless `--learning-rate` is supplied.

For causal LM:

```text
lr = 1e-5 * sqrt(workers / 2) * (8 / workers)^0.4
```

Gemma causal LM multiplies that value by `0.7`.

For MMLU:

```text
lr = 3e-6 * sqrt(workers / 2) * (8 / workers)^0.4
```

For BERT masked LM:

```text
lr = 5e-5
```

For causal LM and MMLU, the launch script passes `--num_train_epochs 1` when `workers <= 4`, and `--num_train_epochs 2` when `workers == 8`. The training scripts then run one additional epoch at the fixed final learning rate.

For BERT masked LM, the launch script passes `--num_train_epochs 8` when `workers <= 4`, and `--num_train_epochs 15` when `workers == 8`, plus `--fixed_lr_epochs 6`.

## Butterfly All-Reduce

Set:

```text
--topology butterfly
```

to map the selected methods onto their butterfly variants automatically. For example:

- `bf16` becomes `bf16_butterfly`
- `omnireduce` becomes `omnireduce_butterfly`
- `dynamiQ_mee_5bit_dynamic_bitrate` becomes `dynamiQ_mee_5bit_dynamic_bitrate_butterfly`

To reproduce the butterfly-allreduce simulation runs corresponding to Figure 9, run:

```zsh
simulations_llm/submit_qsub_simulation_matrix.zsh \
  --topology butterfly \
  --workers 2,4,8 \
  --combos causal:llama:meta-llama/Llama-3.2-1B,causal:gemma:gemma,mmlu:llama:meta-llama/Llama-3.2-1B,wikitext:bert-large:bert-large-cased \
  --aggregation-methods bf16,omnireduce,thc,dynamiQ_mee_5bit_dynamic_bitrate
```

If you are not using SGE, add `--launch-mode direct` to the same command.

## Useful Options

```text
--nodes <csv>                 Hostnames available to qsub.
--workers <csv>               Worker counts to run. Default: 2,4,8.
--combos <csv>                task:label:model triples.
--aggregation-methods <csv>   Aggregation methods. Default: dynamiQ_mee_5bit_dynamic_bitrate.
--topology <ring|butterfly>   Select the communication topology.
--result-root <path>          Where run directories are created.
--launch-mode <qsub|direct>   Launch through SGE or directly over ssh.
--procs-per-node <n>          Local ranks per qsub job. Default: 1.
--learning-rate <x>           Override the automatic learning rate.
--per-device-train-batch-size <n>
                              Override task defaults.
--data-cache-dir <path>       Hugging Face dataset cache directory.
--model-cache-dir <path>      Hugging Face model cache directory.
--extra-train-args <string>   Extra arguments appended to each training command.
--dry-run                     Print launcher commands without submitting or running.
```

Resource and environment options:

```text
--project <name>              qsub project. Default: cmic_hpc.
--h-rt <seconds>              qsub runtime limit. Default: 60000.
--tmem <value>                qsub memory resource. Default: 1K.
--conda-env <name>            Conda environment activated on each node. Default: llm.
--gpu-max-used-mb <mb>        Maximum used GPU memory for automatic GPU selection. Default: 512.
--numa-node <id|none>         Optionally wrap training with numactl.
```

## Output Layout

Each submitter invocation creates a run directory:

```text
<result-root>/<timestamp>_<job-id-or-manual>_<pid>/
```

Important files:

```text
submit_metadata.log
qsub_commands.log
direct_commands.log           Present for --launch-mode direct.
experiment_<index>_<task>_<label>_<workers>w/
  experiment_metadata.log
  node_<rank>_<host>.qsub.out
  node_<rank>_<host>.qsub.err
  node_<rank>_<host>.direct.out
  node_<rank>_<host>.direct.err
  node_<rank>_metadata.log
  method_<index>_<aggregation_method>/
    command.log
    node_<rank>.out
    node_<rank>.err
    node_<rank>.status
    output/
      results.txt
      log.txt
      comm_error_vnmse.tsv     Present when --measure_comm_error is enabled.
```

`command.log` records the exact `accelerate launch` command used for each aggregation method.

`results.txt` contains the task metrics such as loss, perplexity, or accuracy.
When communication-error logging is enabled, `log.txt` keeps the legacy raw
`l2_error l2_norm pred_l2_norm` rows, and `comm_error_vnmse.tsv` records the same
values with headers plus `vnmse`. These vNMSE results can be used to reproduce Table 3.

Calculate the per-record values and their arithmetic mean without running
training again:

```bash
python plotting/calculate_vnmse.py simulations_llm/results/run/output/log.txt \
  --labels DynamiQ --output-dir results/vnmse_dynamiq --plot
```

Run this from the repository root. Omit `--plot` for CSV-only processing with
no plotting dependency. The [postprocessing guide](../plotting/README.md#vnmse-figure-18)
explains explicit row selection and the Figure 18 reproduction workflow.

## TinyBERT GLUE Scalability (Figure 11)

`simulations_llm/distributed_glue.py` runs TinyBERT on GLUE QNLI using
the communication hooks in `simulations_llm/new_comm_hooks/comm_hooks.py`.
It registers `wrapper_hook` on PyTorch DistributedDataParallel through
Accelerate. PyTorch's `bf16_compress_wrapper` converts gradient buckets to the
BF16 representation expected by the shared hooks. The forward pass and optimizer
use FP32. Communication vNMSE is measured against the all-reduce of those BF16
bucket values.

The defaults are `huawei-noah/TinyBERT_General_4L_312D`, learning rate `2e-4`,
seed 63, sequence length 128 and a global training batch of 1,024.
The training schedule uses six nominal epochs plus three extra epochs.
The linear scheduler has a six-epoch horizon, advances during the first five
epochs, then holds the final learning rate for the remaining four epochs.
Its horizon includes the final partial global batch, while training processes
complete global batches. `--max_train_steps` caps a run for testing.

Launch this workload with the `torchrun` commands below. All commands use
paths relative to the repository root.

### Setup and workers

Use the root [environment requirements](../ENVIRONMENT_REQUIREMENTS.md).
The shared hooks use CUDA and NCCL for compression. Launch one process per GPU.
Figure 11 uses 8, 16, 32 and 64 workers. `--nclients`, if supplied, checks the
launched world size. Multiple nodes must share the artifact, inputs and output
directory.

The global batch remains 1,024 as the worker count changes. Each rank receives
128, 64, 32 or 16 examples per optimizer update for those four world sizes.
Set `--gradient_accumulation_steps` to split each rank's batch into smaller
microbatches. The global batch must be divisible by the world size times the
accumulation count. Synchronization and communication-error measurement happen
once per optimizer update. Each epoch uses complete global batches from a
deterministically shuffled dataset.

For correlated DynamiQ and THC, generate the shared random inputs first.

```bash
python simulations_llm/gen_correlated_rand.py --workers 8,16,32,64 --skip-orders
```

The generator writes under `simulations_llm/models/correlated_rand/`. These
files are shared with the existing LLM workflows. Dataset and model downloads
use Hugging Face caches. Override them with `--data_cache_dir` and
`--model_cache_dir`, or `DYNAMIQ_DATA_CACHE` and `DYNAMIQ_MODEL_CACHE`.

### Single-node run

Run from the artifact root on a node with eight allocated GPUs.

```bash
torchrun --standalone --nproc_per_node=8 simulations_llm/distributed_glue.py \
  --nclients 8 \
  --aggregation_method dynamiQ_mee_5bit_dynamic_bitrate_hierarchical_correlated \
  --output_dir simulations_llm/results/qnli-8-dynamiq
```

Repeat with each method in a fresh output directory.

| Method | `--aggregation_method` |
| --- | --- |
| BF16 baseline | `bf16` |
| MXFP8 | `MXfp8` |
| MXFP6 | `fp6` |
| MXFP4 | `fp4` |
| OmniReduce | `omnireduce` |
| THC | `THC` |
| DynamiQ | `dynamiQ_mee_5bit_dynamic_bitrate_hierarchical_correlated` |

OmniReduce defaults to a retained fraction of 0.5, adjustable with `--sparsity`.
THC passes `--quantization_levels` (default 120) to the shared THC hook. The
current hook accumulates its quantized values in BF16 and does not implement a
selectable 8/12-bit integer accumulation width. The paper's THC 12-bit setting
above eight workers therefore requires separate validation against that
implementation. The experiment uses the current artifact algorithms,
and its results need comparison with the original Figure 11 measurements.

### Multiple nodes

For 16 workers on two eight-GPU nodes, execute this command on both allocated
nodes. Set `MASTER_ADDR` to the first node's reachable hostname and
`NODE_RANK` to 0 on that node and 1 on the other.

```bash
torchrun --nnodes=2 --nproc_per_node=8 --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" --master_port=29500 \
  simulations_llm/distributed_glue.py --nclients 16 \
  --aggregation_method dynamiQ_mee_5bit_dynamic_bitrate_hierarchical_correlated \
  --output_dir simulations_llm/results/qnli-16-dynamiq
```

Use four or eight nodes for 32 or 64 workers, respectively, and give each node
its own rank from zero through `--nnodes - 1`. Keep all training arguments
and the output directory identical across ranks.

### Measurements

The main process writes the following files in `--output_dir`.

| File | Contents |
| --- | --- |
| `config.json` | Resolved arguments, world size, microbatch size and updates per epoch |
| `results.txt` | JSON lines with validation loss, accuracy, step and learning rate, including evaluation before training |
| `comm_error_vnmse.tsv` | Per-update squared-error sums and vNMSE from the shared hook |
| `log.txt` | The hook's raw squared-error and reference-norm sums |
| `results.json` | Final validation result and the mean vNMSE over measured updates after initialization |

Communication-error logging is enabled by default. The first two updates
initialize the hooks' bucket layouts, so the summary excludes their vNMSE.
Run at least three optimizer updates for a compression measurement.
`--no-measure_comm_error` disables these measurements.

Validation cross entropy is summed over individual examples and divided by
the number of examples across all workers. Validation shards contain each
example once, including uneven final batches. For the STS-B regression task,
the script records mean squared error instead. Classification accuracy is also
recorded.

For Figure 11(a), use `mean_vnmse` from each final result. For Figure 11(b),
subtract the BF16 run's `eval_loss` from the method's `eval_loss` at the same
worker count, seed, workload and training settings. Preserve both raw logs and
resolved configurations with the results.

### Short verification run

Use two allocated GPUs and a separate output directory to exercise the shared
hook past its initialization steps.

```bash
torchrun --standalone --nproc_per_node=2 simulations_llm/distributed_glue.py \
  --aggregation_method dynamiQ_mee_5bit_dynamic_bitrate \
  --global_batch_size 16 --max_train_steps 4 --eval_steps 4 \
  --output_dir simulations_llm/results/qnli-smoke
```

This command uses the existing uncorrelated DynamiQ variant, whose random
inputs are generated in memory. Local labeled datasets are also supported
through paired `--train_file` and `--validation_file` CSV or JSON files.
Use `--help` for all options.

The integration was checked with a locally initialized small BERT model and
synthetic labeled data. Two GPU workers completed four updates for BF16,
MXFP8, MXFP6, MXFP4, OmniReduce and uncorrelated DynamiQ. A two-process CPU
BF16 run also checked gradient accumulation and an uneven validation split.
Full 8–64-worker QNLI training, THC and correlated hierarchical DynamiQ were
outside this short verification run.

## Troubleshooting

Use `--dry-run` first whenever you change nodes, workers, models, or extra arguments.

With `--launch-mode direct`, `--dry-run` prints the exact `ssh` commands that would be executed.

If a node cannot find enough idle GPUs, check:

```text
node_<rank>_gpu_selection_failed.log
```

If a training command fails, check:

```text
method_<index>_<aggregation_method>/node_<rank>.err
method_<index>_<aggregation_method>/command.log
```

To continue running later methods even when one method fails, pass:

```zsh
--continue-on-failure
```

To submit jobs without waiting for the last node of each experiment to finish, pass:

```zsh
--no-sync
```
