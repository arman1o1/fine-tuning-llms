# Fine-Tuning LLMs

[![CI](https://github.com/arman1o1/fine-tuning-llms/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/fine-tuning-llms/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A typed, modular LoRA/QLoRA supervised fine-tuning (SFT) toolkit and CLI for fine-tuning [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) on the [CodeForces-CoTS](https://huggingface.co/datasets/open-r1/codeforces-cots) competitive programming dataset.

## Features

- **Typed `src/` package + `ft-llm` CLI:** Clean separation across configuration validation, pure-Python dataset formatting, lazy ML loading, and training/inference/Hub pipelines.
- **Hardware-aware precision:** Automatically resolves `bf16` on capable GPUs, `fp16` on older CUDA GPUs, and `fp32` on CPU (with explicit `--precision` overrides).
- **Safe LoRA + gradient checkpointing:** Disables KV cache (`use_cache=False`), enables input gradients for PEFT compatibility, and wires `max_seq_length` directly into TRL `SFTConfig`.
- **CPU-testable core:** Config validation, CodeForces prompt formatting, `<think>`/code extraction, and CLI previews run without GPU wheels.
- **Backwards-compatible wrapper:** `qwen3-codeforces-lora/train_qwen3_sft.py` preserves the original script flags while delegating to `fine_tuning_llms`.

## Installation

Core package (CPU-only config validation, data formatting, and tests):

```bash
pip install -e ".[dev]"
```

Full GPU training stack (PyTorch, Transformers, PEFT, TRL, Datasets, Accelerate, Hugging Face Hub):

```bash
pip install -e ".[train]"
```

Optional 4-bit QLoRA support (`bitsandbytes`):

```bash
pip install -e ".[train,qlora]"
```

## Quick Start

### Preview formatted data & validate config (CPU, no GPU required)

```bash
# Preview how a CodeForces problem is formatted into chat turns
ft-llm preview-data

# Print validated default config + effective batch size
ft-llm validate-config

# Write a reusable JSON config template
ft-llm validate-config --write-template config.json
```

### Train with LoRA

```bash
# Quick validation run (10 steps, 50 samples)
ft-llm train --dry-run

# Full training (3 epochs on open-r1/codeforces-cots / solutions_py)
ft-llm train

# Custom run from CLI flags or JSON config (explicit CLI flags override --config)
ft-llm train --max-samples 1000 --max-steps 500 --lora-rank 16 --precision auto
ft-llm train --config config.json
ft-llm train --config config.json --max-steps 50 --precision fp16
```

Set `HF_TOKEN` in your environment when loading gated models or pushing to the Hugging Face Hub.

### Run Local Inference

```bash
# Run on the built-in Kadane's maximum subarray benchmark prompt
ft-llm infer --output-dir outputs_qwen3_sft

# Emit structured JSON with extracted <think> reasoning and Python code
ft-llm infer --output-dir outputs_qwen3_sft --greedy --json
```

### Push to Hugging Face Hub

```bash
# Push LoRA adapter only (~40 MB)
ft-llm push --output-dir outputs_qwen3_sft --hub-model-id YOUR_USERNAME/qwen3-codeforces-lora

# Merge LoRA into base weights and push full model (~1.2 GB)
ft-llm push --output-dir outputs_qwen3_sft --hub-model-id YOUR_USERNAME/qwen3-codeforces --merge
```

Legacy script invocations (`python qwen3-codeforces-lora/train_qwen3_sft.py --dry_run`, `--inference_only`, `--push_to_hub`, `--merge_and_push`) remain supported.

## Reference Training Results (Qwen3-0.6B)

Recorded on **AMD MI300X** (`bf16`, LoRA rank 16 across attention + MLP projections, 10M / 1.67% trainable parameters, 9,556 `open-r1/codeforces-cots` examples, ~26 minutes):

| Metric | Start | End | Change |
| :--- | :---: | :---: | :---: |
| Training Loss | 2.04 | 0.75 | -63% |
| Token Accuracy | 56% | 79% | +23% |

## Repository Layout

```text
fine-tuning-llms/
├── .github/workflows/ci.yml       # Python 3.10-3.12 ruff, mypy, pytest CI
├── docs/
│   └── qwen3-codeforces-lora.md   # Educational walkthrough & troubleshooting guide
├── qwen3-codeforces-lora/
│   └── train_qwen3_sft.py         # Backwards-compatible CLI wrapper
├── src/fine_tuning_llms/
│   ├── config.py                  # Validated TrainingConfig & InferenceConfig
│   ├── data.py                    # CodeForces formatter & <think>/code parser
│   ├── modeling.py                # Lazy ML imports, precision resolution, LoRA setup
│   ├── pipeline.py                # train(), run_inference(), push_to_hub()
│   └── cli.py                     # Unified `ft-llm` CLI
├── tests/                         # CPU-runnable pytest suite
└── pyproject.toml
```

See [docs/qwen3-codeforces-lora.md](docs/qwen3-codeforces-lora.md) for a step-by-step educational guide covering LoRA, chat templates, gradient checkpointing, and common troubleshooting tips.

## Development

```bash
ruff check src tests qwen3-codeforces-lora
ruff format --check src tests qwen3-codeforces-lora
mypy src tests
pytest
```

## License

MIT – see [LICENSE](LICENSE).
