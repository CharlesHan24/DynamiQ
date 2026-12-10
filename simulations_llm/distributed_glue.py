# coding=utf-8
# Copyright 2021 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""TinyBERT/GLUE training for Figure 11 with the artifact's DDP communication hooks."""

import argparse
import csv
import json
import math
import os
import sys
from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_wrapper
import torch.nn.functional as F
from accelerate import Accelerator, DistributedDataParallelKwargs, InitProcessGroupKwargs
from accelerate.utils import set_seed
from datasets import load_dataset
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    default_data_collator,
    get_scheduler,
)

REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR))
from simulations_llm.new_comm_hooks.comm_hooks import CHUNK_SIZE_THRESHOLD, wrapper_hook

TASK_TO_KEYS = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "stsb": ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
}
METHODS = (
    "bf16", "MXfp8", "fp6", "fp4", "omnireduce", "THC",
    "dynamiQ_mee_5bit_dynamic_bitrate",
    "dynamiQ_mee_5bit_dynamic_bitrate_hierarchical_correlated",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task_name", choices=TASK_TO_KEYS, default="qnli")
    parser.add_argument("--train_file", help="Local CSV or JSON training data, overriding --task_name.")
    parser.add_argument("--validation_file", help="Matching labeled CSV or JSON validation data.")
    parser.add_argument("--model_name_or_path", default="huawei-noah/TinyBERT_General_4L_312D")
    parser.add_argument("--cache_dir", "--model_cache_dir", dest="model_cache_dir",
                        default=os.environ.get("DYNAMIQ_MODEL_CACHE"))
    parser.add_argument("--data_cache_dir", default=os.environ.get("DYNAMIQ_DATA_CACHE"))
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--pad_to_max_length", action="store_true")
    parser.add_argument("--use_slow_tokenizer", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--ignore_mismatched_sizes", action="store_true")
    parser.add_argument("--global_batch_size", type=int, default=1024)
    parser.add_argument("--per_device_train_batch_size", type=int,
                        help="Microbatch per rank. If set, must agree with the global batch.")
    parser.add_argument("--per_device_eval_batch_size", type=int, default=64)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--num_train_epochs", type=int, default=6,
                        help="Nominal epochs from the original launcher.")
    parser.add_argument("--fixed_lr_epochs", type=int, default=3,
                        help="Extra epochs at the final LR, matching the original training loop.")
    parser.add_argument("--max_train_steps", type=int, help="Cap the run at this many optimizer updates.")
    parser.add_argument("--lr_scheduler_type", default="linear",
                        choices=["linear", "cosine", "cosine_with_restarts", "polynomial",
                                 "constant", "constant_with_warmup"])
    parser.add_argument("--num_warmup_steps", type=int, default=0)
    parser.add_argument("--eval_steps", type=int, help="Evaluate every N updates. Default is about 40 times per epoch.")
    parser.add_argument("--seed", type=int, default=63)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--nclients", type=int, help="Optional assertion of the launched world size.")
    parser.add_argument("--aggregation_method", choices=METHODS, default="dynamiQ_mee_5bit_dynamic_bitrate")
    parser.add_argument("--measure_comm_error", action=argparse.BooleanOptionalAction, default=True,
                        help="Write per-update vNMSE using the shared hook (enabled by default).")
    parser.add_argument("--normalized_chunk_size", type=int, default=1024)
    parser.add_argument("--max_chunk_size", type=int, default=32)
    parser.add_argument("--agg_chunk_size", type=int, default=16)
    parser.add_argument("--sparsity", type=float, default=0.5,
                        help="Target retained fraction for OmniReduce.")
    parser.add_argument("--quantization_levels", type=int, default=120,
                        help="THC local quantization levels, passed to the current hook.")
    args = parser.parse_args()
    for name in ("global_batch_size", "gradient_accumulation_steps", "per_device_eval_batch_size",
                 "num_train_epochs", "max_length", "normalized_chunk_size", "max_chunk_size",
                 "agg_chunk_size"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name} must be positive")
    for name in ("max_train_steps", "eval_steps", "nclients", "per_device_train_batch_size"):
        if getattr(args, name) is not None and getattr(args, name) <= 0:
            parser.error(f"--{name} must be positive")
    if args.fixed_lr_epochs < 0 or args.num_warmup_steps < 0:
        parser.error("Epoch and warmup counts must be nonnegative")
    if not 0 < args.sparsity <= 1 or args.quantization_levels < 2:
        parser.error("Require 0 < --sparsity <= 1 and --quantization_levels >= 2")
    if bool(args.train_file) != bool(args.validation_file):
        parser.error("Supply both --train_file and --validation_file")
    if args.train_file:
        args.task_name = None
        suffixes = {Path(p).suffix for p in (args.train_file, args.validation_file)}
        if len(suffixes) != 1 or not suffixes <= {".csv", ".json"}:
            parser.error("Local training and validation files must use the same CSV or JSON format")
    return args


def init_comm_state(args, device):
    """Use the same state contract as simulations_llm/distributed_llm_mmlu.py."""
    params = {
        "args": args, "nclients": args.nclients, "seed": args.seed,
        "device": str(device), "table_dir": str(REPO_DIR / "simulations_llm/compression/new_tables"),
        "measure_comm_error": args.measure_comm_error,
        "agg_chunk_size": args.agg_chunk_size, "max_chunk_size": args.max_chunk_size,
        "smaller_max_chunk_size": 32, "chunk_size": args.normalized_chunk_size,
        "supergroup": 16, "overflow_prob": 8, "lr_adjust_param": 1,
        "MAX_BUCKET_SIZE": CHUNK_SIZE_THRESHOLD,
        "heuristic": "bitrate" if "bitrate" in args.aggregation_method else "chunk_size",
        "ef": False, "rotation": True, "quantization_levels": args.quantization_levels,
        "overflow_frequency": 1024, "normalized": 1,
        "is_correlated": "correlated" in args.aggregation_method, "target_topk": args.sparsity,
    }
    for key in ("d", "size", "measure_points", "max_norm", "smaller_max_norm", "norm"):
        params[key] = {}
    params["keys"] = []
    state = {"batch_idx": -1, "params": params, "args": args}
    for key in ("start_idx", "partition_len", "ret_tensor", "start_interm_idx", "interm_reduce_tensor"):
        state[key] = {}
    return state


def load_workload(args, accelerator):
    # Preserve the original GLUE/local-file and label-mapping paths.
    with accelerator.main_process_first():
        if args.task_name:
            raw = load_dataset("nyu-mll/glue", args.task_name, cache_dir=args.data_cache_dir)
        else:
            raw = load_dataset(Path(args.train_file).suffix[1:],
                               data_files={"train": args.train_file, "validation": args.validation_file},
                               cache_dir=args.data_cache_dir)
    regression = args.task_name == "stsb" or (
        args.task_name is None and raw["train"].features["label"].dtype in ("float32", "float64"))
    if regression:
        label_list = []
        num_labels = 1
    else:
        label_list = (raw["train"].features["label"].names if args.task_name
                      else sorted(raw["train"].unique("label")))
        num_labels = len(label_list)
    config = AutoConfig.from_pretrained(
        args.model_name_or_path, num_labels=num_labels, finetuning_task=args.task_name,
        cache_dir=args.model_cache_dir, trust_remote_code=args.trust_remote_code)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path, use_fast=not args.use_slow_tokenizer,
        cache_dir=args.model_cache_dir, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    config.pad_token_id = tokenizer.pad_token_id
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name_or_path, config=config, from_tf=".ckpt" in args.model_name_or_path,
        ignore_mismatched_sizes=args.ignore_mismatched_sizes,
        cache_dir=args.model_cache_dir, trust_remote_code=args.trust_remote_code)
    if args.task_name:
        first, second = TASK_TO_KEYS[args.task_name]
    else:
        columns = [c for c in raw["train"].column_names if c != "label"]
        if "sentence1" in columns and "sentence2" in columns:
            first, second = "sentence1", "sentence2"
        else:
            first, second = columns[0], columns[1] if len(columns) > 1 else None
    label_to_id = None
    if not regression:
        if args.task_name:
            label_to_id = dict(enumerate(range(num_labels)))
            pretrained_labels = {k.lower(): v for k, v in model.config.label2id.items()}
            if set(pretrained_labels) == set(label_list):
                label_to_id = {i: pretrained_labels[label] for i, label in enumerate(label_list)}
            model.config.label2id = {label: label_to_id[i] for i, label in enumerate(label_list)}
        else:
            label_to_id = {label: i for i, label in enumerate(label_list)}
            model.config.label2id = {str(label): i for label, i in label_to_id.items()}
        model.config.id2label = {i: label for label, i in model.config.label2id.items()}

    def preprocess(examples):
        texts = (examples[first],) if second is None else (examples[first], examples[second])
        result = tokenizer(*texts, padding="max_length" if args.pad_to_max_length else False,
                           max_length=args.max_length, truncation=True)
        result["labels"] = ([label_to_id[label] for label in examples["label"]]
                            if label_to_id is not None else examples["label"])
        return result

    with accelerator.main_process_first():
        data = raw.map(preprocess, batched=True, remove_columns=raw["train"].column_names)
    validation = "validation_matched" if args.task_name == "mnli" else "validation"
    collator = default_data_collator if args.pad_to_max_length else DataCollatorWithPadding(tokenizer)
    return model, data["train"], data[validation], collator, regression


def evaluate(model, loader, accelerator, regression):
    # Uneven validation shards use the unwrapped model to avoid DDP forward collectives.
    model.eval()
    unwrapped = accelerator.unwrap_model(model)
    totals = torch.zeros(3, dtype=torch.float64, device=accelerator.device)
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(accelerator.device) for key, value in batch.items()}
            labels = batch.pop("labels")
            logits = unwrapped(**batch).logits.float()
            if regression:
                losses = F.mse_loss(logits.squeeze(-1), labels.float(), reduction="none")
            else:
                losses = F.cross_entropy(logits, labels, reduction="none")
                totals[1] += (logits.argmax(-1) == labels).sum()
            totals[0] += losses.double().sum()
            totals[2] += labels.numel()
    dist.all_reduce(totals)
    if totals[2].item() == 0:
        raise ValueError("Validation data is empty")
    result = {"eval_loss": (totals[0] / totals[2]).item(), "eval_samples": int(totals[2].item())}
    if not regression:
        result["accuracy"] = (totals[1] / totals[2]).item()
    model.train()
    return result


def comm_error_summary(path):
    if not path.exists():
        return {"mean_vnmse": None, "measured_updates": 0}
    with path.open() as stream:
        # The shared hooks use batches 0 and 1 to initialize their bucket state.
        values = [float(row["vnmse"]) for row in csv.DictReader(stream, delimiter="\t")
                  if int(row["batch_idx"]) >= 2]
    return {"mean_vnmse": float(np.mean(values)) if values else None, "measured_updates": len(values)}


def main():
    args = parse_args()
    accelerator = Accelerator(
        mixed_precision="no",
        kwargs_handlers=[DistributedDataParallelKwargs(bucket_cap_mb=500),
                         InitProcessGroupKwargs(timeout=timedelta(minutes=30))])
    world = accelerator.num_processes
    if not dist.is_initialized() or world < 2:
        raise ValueError("Launch at least two workers with torchrun to exercise the communication hooks")
    if args.nclients is not None and args.nclients != world:
        raise ValueError(f"--nclients={args.nclients} disagrees with the launched world size {world}")
    args.nclients = world
    if accelerator.device.type != "cuda" and args.aggregation_method != "bf16":
        raise ValueError("The selected compression hook requires CUDA workers")
    divisor = world * args.gradient_accumulation_steps
    if args.global_batch_size % divisor:
        raise ValueError("--global_batch_size must be divisible by world size times accumulation steps")
    microbatch = args.global_batch_size // divisor
    if args.per_device_train_batch_size is not None and args.per_device_train_batch_size != microbatch:
        raise ValueError("--per_device_train_batch_size disagrees with --global_batch_size")
    args.per_device_train_batch_size = microbatch
    set_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if args.output_dir is None:
        output = [str(REPO_DIR / "simulations_llm/results" /
                      f"{datetime.now():%Y%m%d-%H%M%S-%f}-{args.aggregation_method}-{world}workers")]
        dist.broadcast_object_list(output, src=0)
        args.output_dir = Path(output[0])
    args.output_dir = args.output_dir.resolve()
    existing = [name for name in ("config.json", "results.txt", "results.json", "log.txt", "comm_error_vnmse.tsv")
                if (args.output_dir / name).exists()]
    if existing:
        raise FileExistsError(f"Choose a fresh --output_dir. Existing run files in {args.output_dir}: {existing}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model, training, validation, collator, regression = load_workload(args, accelerator)
    sampler = DistributedSampler(training, num_replicas=world, rank=accelerator.process_index,
                                 shuffle=True, seed=args.seed, drop_last=True)
    train_loader = DataLoader(training, sampler=sampler, collate_fn=collator,
                              batch_size=microbatch, drop_last=True)
    eval_data = Subset(validation, range(accelerator.process_index, len(validation), world))
    eval_loader = DataLoader(eval_data, collate_fn=collator, batch_size=args.per_device_eval_batch_size)
    updates_per_epoch = len(train_loader) // args.gradient_accumulation_steps
    if updates_per_epoch == 0:
        raise ValueError("Training data must contain at least one complete global batch")
    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=args.learning_rate)
    # The original scheduler counts a final partial global batch in its horizon.
    schedule_updates_per_epoch = math.ceil(len(training) / args.global_batch_size)
    scheduler = get_scheduler(args.lr_scheduler_type, optimizer=optimizer,
                              num_warmup_steps=args.num_warmup_steps,
                              num_training_steps=args.num_train_epochs * schedule_updates_per_epoch)
    model, optimizer = accelerator.prepare(model, optimizer)
    if not isinstance(model, DistributedDataParallel):
        raise RuntimeError("Expected PyTorch DistributedDataParallel after accelerator.prepare")
    state = init_comm_state(args, accelerator.device)
    # Shared compression kernels expect BF16 gradient buckets.
    model.register_comm_hook(state=state, hook=bf16_compress_wrapper(wrapper_hook))
    total_epochs = args.num_train_epochs + args.fixed_lr_epochs
    max_steps = args.max_train_steps or total_epochs * updates_per_epoch
    eval_steps = args.eval_steps or max(1, updates_per_epoch // 40)
    if accelerator.is_main_process:
        config = dict(vars(args), updates_per_epoch=updates_per_epoch,
                      schedule_updates_per_epoch=schedule_updates_per_epoch,
                      loss_metric="mse" if regression else "cross_entropy",
                      effective_epochs=total_epochs)
        (args.output_dir / "config.json").write_text(json.dumps(config, default=str, indent=2) + "\n")
        state["params"]["txt_log_file"] = (args.output_dir / "log.txt").open("w")
        result_file = (args.output_dir / "results.txt").open("w")

    def report(epoch, step):
        result = evaluate(model, eval_loader, accelerator, regression)
        result.update(epoch=epoch, completed_steps=step, learning_rate=optimizer.param_groups[0]["lr"])
        if accelerator.is_main_process:
            result_file.write(json.dumps(result) + "\n")
            result_file.flush()
            print(json.dumps(result), flush=True)
        return result

    completed = 0
    last_eval_step = 0
    try:
        final = report(0, 0)
        optimizer.zero_grad(set_to_none=True)
        for epoch in range(total_epochs):
            sampler.set_epoch(epoch)
            for batch_number, batch in enumerate(train_loader):
                if batch_number >= updates_per_epoch * args.gradient_accumulation_steps:
                    break
                synchronize = (batch_number + 1) % args.gradient_accumulation_steps == 0
                state["batch_idx"] = completed
                batch = {key: value.to(accelerator.device) for key, value in batch.items()}
                with nullcontext() if synchronize else model.no_sync():
                    loss = model(**batch).loss
                    accelerator.backward(loss / args.gradient_accumulation_steps)
                if not synchronize:
                    continue
                optimizer.step()
                # Original code freezes the scheduler from the sixth nominal epoch onward.
                if epoch < args.num_train_epochs - 1:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                completed += 1
                if completed % eval_steps == 0:
                    final = report(epoch + (batch_number + 1) / len(train_loader), completed)
                    last_eval_step = completed
                if completed >= max_steps:
                    break
            if last_eval_step != completed:
                final = report(epoch + 1, completed)
                last_eval_step = completed
            if completed >= max_steps:
                break
        if accelerator.is_main_process:
            final.update(comm_error_summary(args.output_dir / "comm_error_vnmse.tsv"))
            final.update(aggregation_method=args.aggregation_method, nclients=world,
                         task_name=args.task_name, seed=args.seed)
            (args.output_dir / "results.json").write_text(json.dumps(final, indent=2) + "\n")
    finally:
        if accelerator.is_main_process:
            result_file.close()
            for key in ("txt_log_file", "comm_error_vnmse_file"):
                if key in state["params"]:
                    state["params"][key].close()
    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
