# Fine-Tuning Qwen3-0.6B on CodeForces-CoTS: Educational Guide

A walkthrough of the LoRA supervised fine-tuning pipeline in `src/fine_tuning_llms/`.

## Overview

This repository fine-tunes **Qwen3-0.6B** (~606M parameters) on competitive programming problems with chain-of-thought solutions using:

- **SFT (Supervised Fine-Tuning):** Learning from structured problem-to-solution demonstrations.
- **LoRA (Low-Rank Adaptation):** Updating ~10M adapter parameters (1.67% of the model) instead of all base weights.
- **Hardware-aware precision:** Automatically selecting `bf16` on capable GPUs, `fp16` on older CUDA GPUs, or `fp32` on CPU.

## Key Concepts

### 1. LoRA Target Modules

By default (`DEFAULT_TARGET_MODULES` in `src/fine_tuning_llms/config.py`), LoRA adapters attach to all attention and MLP projections:

- Attention: `q_proj`, `k_proj`, `v_proj`, `o_proj`
- MLP: `gate_proj`, `up_proj`, `down_proj`

Default hyperparameters: `lora_rank=16`, `lora_alpha=32` (scaling factor `alpha / r = 2`), `lora_dropout=0.05`.

### 2. Chat Templates & Dataset Formatting

`src/fine_tuning_llms/data.py` handles both pre-formatted `messages` arrays and raw CodeForces fields (`title`, `description`, `input_format`, `output_format`, `examples`, `generation`).

- Structured `examples` (lists of `{"input": ..., "output": ...}` dicts) are rendered cleanly as numbered Input/Output blocks.
- If a tokenizer does not define a `chat_template`, `apply_chat_template_safe()` falls back to ChatML formatting (`<|im_start|>role ... <|im_end|>`).
- During inference, `parse_reasoning_and_code()` extracts `<think>...</think>` reasoning chains and fenced Python code blocks into a typed `ParsedSolution`.

### 3. Gradient Checkpointing with LoRA

When `gradient_checkpointing=True`, `load_model_and_tokenizer()` in `src/fine_tuning_llms/modeling.py`:

1. Sets `model.config.use_cache = False` (required for gradient checkpointing).
2. Calls `model.enable_input_require_grads()` so gradients propagate through frozen base layers into LoRA adapters.

## Common Issues & Solutions

- **`grad_norm = 0.0` (frozen gradients):** Ensure `load_in_4bit=False` if your GPU/bitsandbytes combination has quantization issues, and keep `enable_input_require_grads()` active when using gradient checkpointing.
- **Out of Memory (OOM):** Lower `--batch-size`, increase `--grad-accum` to keep effective batch size constant, reduce `--max-seq-length`, or enable `--load-in-4bit` with the `[qlora]` extra installed.
- **Missing `bitsandbytes` or ML packages:** Install training dependencies with `pip install -e ".[train]"` (and `pip install -e ".[train,qlora]"` for 4-bit QLoRA).

## Further Reading

- [LoRA Paper (Hu et al.)](https://arxiv.org/abs/2106.09685)
- [PEFT Documentation](https://huggingface.co/docs/peft)
- [TRL Documentation](https://huggingface.co/docs/trl)
- [Qwen3-0.6B Model Card](https://huggingface.co/Qwen/Qwen3-0.6B)
