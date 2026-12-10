# TinyBERT GLUE experiment for Figure 11

`distributed_glue.py` adapts the original
`cloned_thc_simu/simulation/distributed_glue.py` experiment to the communication
hooks in `simulations_llm/new_comm_hooks/comm_hooks.py`. It registers
`wrapper_hook` on PyTorch DistributedDataParallel through the artifact's
standard Accelerate installation. PyTorch's `bf16_compress_wrapper` converts
gradient buckets to the BF16 representation expected by the shared hooks.
TinyBERT's forward pass and optimizer use FP32. Communication vNMSE is measured
against the all-reduce of those BF16 bucket values.

The original launcher `run_glue_emulation.py` used
`huawei-noah/TinyBERT_General_4L_312D` on GLUE QNLI, learning rate `2e-4`,
seed 63, sequence length 128 and a global training batch of 1,024. These are
the adapted script's defaults. The training schedule follows the original
loop's six nominal epochs plus three extra epochs. The linear scheduler has a
six-epoch horizon, advances during the first five epochs, then holds the final
learning rate for the remaining four epochs. Its horizon includes the final
partial global batch, as in the original scheduler, while training processes
complete global batches. `--max_train_steps` caps a run
for testing.

## Setup and workers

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

## Single-node run

Run from the artifact root on a node with eight allocated GPUs.

```bash
torchrun --standalone --nproc_per_node=8 simulation/distributed_glue.py \
  --nclients 8 \
  --aggregation_method dynamiQ_mee_5bit_dynamic_bitrate_hierarchical_correlated \
  --output_dir simulation/results/qnli-8-dynamiq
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
implementation. The adapted experiment uses the current artifact algorithms,
and its results need comparison with the original Figure 11 measurements.

## Multiple nodes

For 16 workers on two eight-GPU nodes, execute this command on both allocated
nodes. Set `MASTER_ADDR` to the first node's reachable hostname and
`NODE_RANK` to 0 on that node and 1 on the other.

```bash
torchrun --nnodes=2 --nproc_per_node=8 --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" --master_port=29500 \
  simulation/distributed_glue.py --nclients 16 \
  --aggregation_method dynamiQ_mee_5bit_dynamic_bitrate_hierarchical_correlated \
  --output_dir simulation/results/qnli-16-dynamiq
```

Use four or eight nodes for 32 or 64 workers, respectively, and give each node
its own rank from zero through `--nnodes - 1`. Keep all training arguments
and the output directory identical across ranks.

## Measurements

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

## Short verification run

Use two allocated GPUs and a separate output directory to exercise the shared
hook past its initialization steps.

```bash
torchrun --standalone --nproc_per_node=2 simulation/distributed_glue.py \
  --aggregation_method dynamiQ_mee_5bit_dynamic_bitrate \
  --global_batch_size 16 --max_train_steps 4 --eval_steps 4 \
  --output_dir simulation/results/qnli-smoke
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
