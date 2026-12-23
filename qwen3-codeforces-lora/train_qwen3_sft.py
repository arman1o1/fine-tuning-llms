#!/usr/bin/env python3
"""Backwards-compatible wrapper for legacy `train_qwen3_sft.py` invocations.

Prefer installing the package (`pip install -e ".[train]"`) and running `ft-llm`.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

# Allow running directly from a source checkout without an editable install.
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from fine_tuning_llms.config import TrainingConfig  # noqa: E402
from fine_tuning_llms.pipeline import push_to_hub, run_inference, train  # noqa: E402

Config = TrainingConfig


def build_legacy_parser() -> argparse.ArgumentParser:
    """Build argument parser preserving the original script flags."""
    parser = argparse.ArgumentParser(description="Fine-tune Qwen3-0.6B on CodeForces-CoTS")
    parser.add_argument(
        "--max_steps", type=int, default=-1, help="Max training steps (-1 for epochs)"
    )
    parser.add_argument("--max_samples", type=int, default=None, help="Limit dataset size")
    parser.add_argument("--inference_only", action="store_true", help="Run inference only")
    parser.add_argument("--prompt", type=str, default=None, help="Custom prompt for inference")
    parser.add_argument(
        "--output_dir", type=str, default="outputs_qwen3_sft", help="Output directory"
    )
    parser.add_argument("--dry_run", action="store_true", help="Quick validation run")
    parser.add_argument("--push_to_hub", action="store_true", help="Push LoRA adapter to HF Hub")
    parser.add_argument(
        "--merge_and_push",
        action="store_true",
        help="Merge LoRA with base model and push full model",
    )
    parser.add_argument(
        "--hub_model_id",
        type=str,
        default=None,
        help="Hugging Face repo ID (e.g., username/model-name)",
    )
    parser.add_argument(
        "--precision",
        choices=("auto", "bf16", "fp16", "fp32"),
        default="auto",
        help="Numerical precision (default: auto)",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Opt in to remote model code execution",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run legacy CLI flags via the `fine_tuning_llms` package."""
    args = build_legacy_parser().parse_args(list(argv) if argv is not None else None)

    try:
        config = TrainingConfig(
            output_dir=args.output_dir,
            max_steps=args.max_steps,
            max_samples=args.max_samples,
            precision=args.precision,
            trust_remote_code=args.trust_remote_code,
        )
        if args.dry_run:
            config = config.with_dry_run()

        if args.inference_only:
            result = run_inference(config, prompt=args.prompt)
            print(result.raw_text)
            return 0

        if args.push_to_hub or args.merge_and_push:
            if not args.hub_model_id:
                print(
                    "Error: --hub_model_id is required when pushing to Hub "
                    "(e.g., --hub_model_id username/qwen3-codeforces-lora).",
                    file=sys.stderr,
                )
                return 1
            url = push_to_hub(config, args.hub_model_id, merge=args.merge_and_push)
            print(f"Pushed model to {url}")
            return 0

        train(config)
        return 0
    except (ValueError, FileNotFoundError, ImportError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
