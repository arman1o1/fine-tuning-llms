"""Unified CLI entrypoint (`ft-llm`) for training, inference, Hub upload, and data preview."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from fine_tuning_llms.config import InferenceConfig, TrainingConfig
from fine_tuning_llms.data import format_example
from fine_tuning_llms.pipeline import push_to_hub, run_inference, train

SAMPLE_PREVIEW_EXAMPLE: dict[str, Any] = {
    "title": "Maximum Subarray Sum",
    "description": "Given an array of n integers, find the maximum sum of any contiguous subarray.",
    "input_format": "First line contains n. Second line contains n space-separated integers.",
    "output_format": "Print a single integer: the maximum contiguous subarray sum.",
    "examples": [{"input": "9\n-2 1 -3 4 -1 2 1 -5 4", "output": "6"}],
    "generation": (
        "<think>Use Kadane's algorithm in O(n) time and O(1) extra space.</think>\n"
        "```python\n"
        "n = int(input())\n"
        "arr = list(map(int, input().split()))\n"
        "best = cur = arr[0]\n"
        "for x in arr[1:]:\n"
        "    cur = max(x, cur + x)\n"
        "    best = max(best, cur)\n"
        "print(best)\n"
        "```"
    ),
}


_TRAIN_FLAG_MAP: tuple[tuple[str, str], ...] = (
    ("model_name", "model_name"),
    ("output_dir", "output_dir"),
    ("precision", "precision"),
    ("trust_remote_code", "trust_remote_code"),
    ("dataset_name", "dataset_name"),
    ("dataset_subset", "dataset_subset"),
    ("max_seq_length", "max_seq_length"),
    ("max_steps", "max_steps"),
    ("max_samples", "max_samples"),
    ("epochs", "num_train_epochs"),
    ("batch_size", "per_device_train_batch_size"),
    ("grad_accum", "gradient_accumulation_steps"),
    ("lr", "learning_rate"),
    ("lora_rank", "lora_rank"),
    ("lora_alpha", "lora_alpha"),
    ("lora_dropout", "lora_dropout"),
    ("load_in_4bit", "load_in_4bit"),
    ("seed", "seed"),
)


def _add_common_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model-name",
        default=None,
        help="Base Hugging Face model ID (default: Qwen/Qwen3-0.6B).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for checkpoints and final adapter (default: outputs_qwen3_sft).",
    )
    parser.add_argument(
        "--precision",
        choices=("auto", "bf16", "fp16", "fp32"),
        default=None,
        help="Training/inference numerical precision (default: auto).",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=None,
        help="Opt in to executing custom remote model code from Hugging Face.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser for the `ft-llm` CLI."""
    parser = argparse.ArgumentParser(
        prog="ft-llm",
        description="Typed LoRA/QLoRA supervised fine-tuning CLI for Qwen3 on CodeForces-CoTS.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="Logging verbosity (default: INFO).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # train
    train_p = subparsers.add_parser("train", help="Run LoRA/QLoRA supervised fine-tuning.")
    _add_common_model_args(train_p)
    train_p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Load base TrainingConfig JSON (explicit CLI flags override it).",
    )
    train_p.add_argument("--dataset-name", default=None)
    train_p.add_argument("--dataset-subset", default=None)
    train_p.add_argument("--max-seq-length", type=int, default=None)
    train_p.add_argument("--max-steps", type=int, default=None)
    train_p.add_argument("--max-samples", type=int, default=None)
    train_p.add_argument("--epochs", type=float, default=None)
    train_p.add_argument("--batch-size", type=int, default=None)
    train_p.add_argument("--grad-accum", type=int, default=None)
    train_p.add_argument("--lr", type=float, default=None)
    train_p.add_argument("--lora-rank", type=int, default=None)
    train_p.add_argument("--lora-alpha", type=int, default=None)
    train_p.add_argument("--lora-dropout", type=float, default=None)
    train_p.add_argument("--load-in-4bit", action="store_true", default=None)
    train_p.add_argument("--seed", type=int, default=None)
    train_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Quick validation run (10 steps, 50 samples, logging_steps=1).",
    )

    # infer
    infer_p = subparsers.add_parser("infer", help="Run inference with a trained LoRA adapter.")
    _add_common_model_args(infer_p)
    infer_p.add_argument("--prompt", default=None, help="Custom competitive programming problem.")
    infer_p.add_argument("--max-new-tokens", type=int, default=4096)
    infer_p.add_argument("--temperature", type=float, default=0.7)
    infer_p.add_argument("--top-p", type=float, default=0.9)
    infer_p.add_argument(
        "--greedy", action="store_true", help="Disable sampling (greedy decoding)."
    )
    infer_p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    # push
    push_p = subparsers.add_parser("push", help="Push LoRA adapter or merged model to HF Hub.")
    _add_common_model_args(push_p)
    push_p.add_argument("--hub-model-id", required=True, help="Target Hub repo (owner/model).")
    push_p.add_argument("--merge", action="store_true", help="Merge LoRA into base weights first.")

    # preview-data
    preview_p = subparsers.add_parser(
        "preview-data",
        help="Preview chat-formatted training text on CPU without GPU dependencies.",
    )
    preview_p.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional JSON file with a single example dict (defaults to built-in sample).",
    )

    # validate-config
    val_p = subparsers.add_parser(
        "validate-config",
        help="Validate a TrainingConfig JSON file or write a default template.",
    )
    val_p.add_argument("--config", type=Path, default=None, help="Path to a JSON config file.")
    val_p.add_argument(
        "--write-template",
        type=Path,
        default=None,
        help="Write a default TrainingConfig JSON template to this path.",
    )

    return parser


def _build_training_config(args: argparse.Namespace) -> TrainingConfig:
    config = TrainingConfig.from_json(args.config) if args.config is not None else TrainingConfig()
    overrides: dict[str, Any] = {}
    for arg_name, field_name in _TRAIN_FLAG_MAP:
        value = getattr(args, arg_name)
        if value is not None:
            overrides[field_name] = value
    if overrides:
        config = replace(config, **overrides)
    if args.dry_run:
        config = config.with_dry_run()
    return config


def _build_common_config(args: argparse.Namespace) -> TrainingConfig:
    overrides: dict[str, Any] = {}
    for name in ("model_name", "output_dir", "precision", "trust_remote_code"):
        value = getattr(args, name)
        if value is not None:
            overrides[name] = value
    return TrainingConfig(**overrides)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a standard process exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        if args.command == "train":
            config = _build_training_config(args)
            train(config)
            return 0

        if args.command == "infer":
            config = _build_common_config(args)
            infer_cfg = InferenceConfig(
                max_new_tokens=args.max_new_tokens,
                temperature=0.0 if args.greedy else args.temperature,
                top_p=args.top_p,
                do_sample=not args.greedy,
            )
            parsed = run_inference(config, prompt=args.prompt, inference_config=infer_cfg)
            if args.as_json:
                print(
                    json.dumps(
                        {
                            "reasoning": parsed.reasoning,
                            "code": parsed.code,
                            "raw_text": parsed.raw_text,
                        },
                        indent=2,
                    )
                )
            else:
                print(parsed.raw_text)
            return 0

        if args.command == "push":
            config = _build_common_config(args)
            url = push_to_hub(config, args.hub_model_id, merge=args.merge)
            print(f"Pushed model to {url}")
            return 0

        if args.command == "preview-data":
            if args.input is not None:
                raw = json.loads(args.input.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    raise ValueError("Preview input JSON must be an object.")
                example = raw
            else:
                example = SAMPLE_PREVIEW_EXAMPLE
            formatted = format_example(example, tokenizer=None)
            print(formatted["text"])
            return 0

        if args.command == "validate-config":
            config = TrainingConfig.from_json(args.config) if args.config else TrainingConfig()
            if args.write_template is not None:
                out_path = config.save_json(args.write_template)
                print(f"Wrote config template to {out_path}")
            else:
                summary = config.to_dict(include_token=False)
                summary["effective_batch_size"] = config.effective_batch_size
                print(json.dumps(summary, indent=2))
            return 0

    except (ValueError, FileNotFoundError, ImportError, OSError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


def cli_entrypoint() -> None:
    """Console script wrapper that exits with main()'s return code."""
    raise SystemExit(main())


if __name__ == "__main__":
    cli_entrypoint()
