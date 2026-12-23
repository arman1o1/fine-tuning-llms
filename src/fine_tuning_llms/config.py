"""Typed configuration dataclasses with validation and JSON serialization."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Literal

PrecisionMode = Literal["auto", "bf16", "fp16", "fp32"]
QuantType = Literal["nf4", "fp4"]
ComputeDtype = Literal["bfloat16", "float16", "float32"]

VALID_PRECISION_MODES: frozenset[str] = frozenset({"auto", "bf16", "fp16", "fp32"})
VALID_QUANT_TYPES: frozenset[str] = frozenset({"nf4", "fp4"})
VALID_COMPUTE_DTYPES: frozenset[str] = frozenset({"bfloat16", "float16", "float32"})

DEFAULT_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass
class TrainingConfig:
    """Configuration for LoRA/QLoRA supervised fine-tuning."""

    # Model
    model_name: str = "Qwen/Qwen3-0.6B"
    max_seq_length: int = 2048
    trust_remote_code: bool = False

    # LoRA
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = DEFAULT_TARGET_MODULES

    # Quantization & precision
    precision: PrecisionMode = "auto"
    load_in_4bit: bool = False
    bnb_4bit_compute_dtype: ComputeDtype = "bfloat16"
    bnb_4bit_quant_type: QuantType = "nf4"

    # Training
    learning_rate: float = 2e-4
    num_train_epochs: float = 3.0
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    warmup_ratio: float = 0.1
    max_steps: int = -1
    gradient_checkpointing: bool = True
    packing: bool = False

    # Dataset
    dataset_name: str = "open-r1/codeforces-cots"
    dataset_subset: str | None = "solutions_py"
    max_samples: int | None = None

    # Output
    output_dir: str = "outputs_qwen3_sft"
    save_steps: int = 100
    logging_steps: int = 10
    save_total_limit: int = 2

    # Misc
    seed: int = 42
    hf_token: str | None = field(
        default_factory=lambda: os.environ.get("HF_TOKEN") or None,
        repr=False,
    )

    def __post_init__(self) -> None:
        if isinstance(self.target_modules, list):
            self.target_modules = tuple(self.target_modules)
        self.validate()

    def validate(self) -> None:
        """Validate all configuration fields and raise ValueError on invalid values."""
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if not isinstance(self.dataset_name, str) or not self.dataset_name.strip():
            raise ValueError("dataset_name must be a non-empty string.")
        if not isinstance(self.output_dir, str) or not self.output_dir.strip():
            raise ValueError("output_dir must be a non-empty string.")
        if isinstance(self.max_seq_length, bool) or self.max_seq_length <= 0:
            raise ValueError(f"max_seq_length must be > 0, got {self.max_seq_length}.")
        if isinstance(self.lora_rank, bool) or self.lora_rank <= 0:
            raise ValueError(f"lora_rank must be > 0, got {self.lora_rank}.")
        if isinstance(self.lora_alpha, bool) or self.lora_alpha <= 0:
            raise ValueError(f"lora_alpha must be > 0, got {self.lora_alpha}.")
        if (
            isinstance(self.lora_dropout, bool)
            or not math.isfinite(self.lora_dropout)
            or not 0.0 <= self.lora_dropout < 1.0
        ):
            raise ValueError(f"lora_dropout must be in [0.0, 1.0), got {self.lora_dropout}.")
        if (
            isinstance(self.target_modules, (str, bytes, bytearray))
            or not self.target_modules
            or any(not isinstance(m, str) or not m.strip() for m in self.target_modules)
        ):
            raise ValueError("target_modules must contain at least one non-empty module name.")
        if self.precision not in VALID_PRECISION_MODES:
            raise ValueError(
                f"precision must be one of {sorted(VALID_PRECISION_MODES)}, got {self.precision!r}."
            )
        if self.bnb_4bit_quant_type not in VALID_QUANT_TYPES:
            raise ValueError(
                f"bnb_4bit_quant_type must be one of {sorted(VALID_QUANT_TYPES)}, "
                f"got {self.bnb_4bit_quant_type!r}."
            )
        if self.bnb_4bit_compute_dtype not in VALID_COMPUTE_DTYPES:
            raise ValueError(
                f"bnb_4bit_compute_dtype must be one of {sorted(VALID_COMPUTE_DTYPES)}, "
                f"got {self.bnb_4bit_compute_dtype!r}."
            )
        if (
            isinstance(self.learning_rate, bool)
            or not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}.")
        if (
            isinstance(self.num_train_epochs, bool)
            or not math.isfinite(self.num_train_epochs)
            or self.num_train_epochs <= 0
        ):
            raise ValueError(f"num_train_epochs must be > 0, got {self.num_train_epochs}.")
        if (
            isinstance(self.per_device_train_batch_size, bool)
            or self.per_device_train_batch_size <= 0
        ):
            raise ValueError(
                f"per_device_train_batch_size must be > 0, got {self.per_device_train_batch_size}."
            )
        if (
            isinstance(self.gradient_accumulation_steps, bool)
            or self.gradient_accumulation_steps <= 0
        ):
            raise ValueError(
                f"gradient_accumulation_steps must be > 0, got {self.gradient_accumulation_steps}."
            )
        if (
            isinstance(self.warmup_ratio, bool)
            or not math.isfinite(self.warmup_ratio)
            or not 0.0 <= self.warmup_ratio <= 1.0
        ):
            raise ValueError(f"warmup_ratio must be in [0.0, 1.0], got {self.warmup_ratio}.")
        if isinstance(self.max_steps, bool) or (self.max_steps != -1 and self.max_steps <= 0):
            raise ValueError(f"max_steps must be -1 or > 0, got {self.max_steps}.")
        if self.max_samples is not None and (
            isinstance(self.max_samples, bool) or self.max_samples <= 0
        ):
            raise ValueError(f"max_samples must be None or > 0, got {self.max_samples}.")
        if isinstance(self.save_steps, bool) or self.save_steps <= 0:
            raise ValueError(f"save_steps must be > 0, got {self.save_steps}.")
        if isinstance(self.logging_steps, bool) or self.logging_steps <= 0:
            raise ValueError(f"logging_steps must be > 0, got {self.logging_steps}.")
        if isinstance(self.save_total_limit, bool) or self.save_total_limit <= 0:
            raise ValueError(f"save_total_limit must be > 0, got {self.save_total_limit}.")

    @property
    def effective_batch_size(self) -> int:
        """Compute per-step effective batch size across gradient accumulation."""
        return self.per_device_train_batch_size * self.gradient_accumulation_steps

    @property
    def final_dir(self) -> Path:
        """Directory where the final trained LoRA adapter and tokenizer are saved."""
        return Path(self.output_dir) / "final"

    @property
    def merged_dir(self) -> Path:
        """Directory where the merged full-precision model is saved."""
        return Path(self.output_dir) / "merged"

    def with_dry_run(self) -> TrainingConfig:
        """Return a copy configured for a fast 10-step, 50-sample validation run."""
        return replace(self, max_steps=10, max_samples=50, logging_steps=1)

    def to_dict(self, *, include_token: bool = False) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        data = asdict(self)
        data["target_modules"] = list(self.target_modules)
        if not include_token:
            data.pop("hf_token", None)
        return data

    def save_json(self, path: str | Path) -> Path:
        """Write configuration to a JSON file without leaking hf_token."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(include_token=False), indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return target

    @classmethod
    def from_json(cls, path: str | Path) -> TrainingConfig:
        """Load and validate a TrainingConfig from a JSON file."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Config JSON root must be an object.")
        valid_keys = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - valid_keys)
        if unknown:
            raise ValueError(f"Unknown config key(s): {', '.join(unknown)}.")
        if "target_modules" in raw:
            tm = raw["target_modules"]
            if not isinstance(tm, (list, tuple)):
                raise ValueError("target_modules must be a JSON array of module names.")
            raw["target_modules"] = tuple(tm)
        return cls(**raw)


@dataclass
class InferenceConfig:
    """Generation parameters for local LoRA inference."""

    max_new_tokens: int = 4096
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.max_new_tokens, bool) or self.max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be > 0, got {self.max_new_tokens}.")
        if (
            isinstance(self.temperature, bool)
            or not math.isfinite(self.temperature)
            or self.temperature < 0.0
        ):
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature}.")
        if (
            isinstance(self.top_p, bool)
            or not math.isfinite(self.top_p)
            or not 0.0 < self.top_p <= 1.0
        ):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {self.top_p}.")
        if self.temperature == 0.0:
            self.do_sample = False
