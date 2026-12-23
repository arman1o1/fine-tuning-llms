"""Lazy ML loading, precision resolution, LoRA setup, and dataset preparation."""

from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass
from typing import Any, Literal

from fine_tuning_llms.config import PrecisionMode, TrainingConfig
from fine_tuning_llms.data import format_example

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ResolvedPrecision:
    """Concrete numerical precision settings resolved for the current hardware."""

    dtype_name: Literal["bfloat16", "float16", "float32"]
    bf16: bool
    fp16: bool
    device_summary: str


def _import_optional(module_name: str, extra: str = "train") -> Any:
    """Import an optional ML dependency lazily with an actionable error message."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            f"Optional dependency '{module_name}' is required for this operation. "
            f'Install it with: pip install -e ".[{extra}]"'
        ) from exc


def resolve_precision(
    precision: PrecisionMode,
    *,
    cuda_available: bool,
    bf16_supported: bool,
    device_name: str | None = None,
) -> ResolvedPrecision:
    """Resolve precision mode to concrete dtype and AMP flags for the current device."""
    device_label = (
        device_name if cuda_available and device_name else ("CUDA" if cuda_available else "CPU")
    )

    if precision == "auto":
        if cuda_available and bf16_supported:
            return ResolvedPrecision("bfloat16", bf16=True, fp16=False, device_summary=device_label)
        if cuda_available:
            return ResolvedPrecision("float16", bf16=False, fp16=True, device_summary=device_label)
        return ResolvedPrecision("float32", bf16=False, fp16=False, device_summary=device_label)

    if precision == "bf16":
        if cuda_available and not bf16_supported:
            raise ValueError(
                "bf16 precision is not supported on this CUDA GPU; use 'fp16', 'fp32', or 'auto'."
            )
        return ResolvedPrecision("bfloat16", bf16=True, fp16=False, device_summary=device_label)

    if precision == "fp16":
        if not cuda_available:
            raise ValueError("fp16 precision requires a CUDA GPU; use 'fp32' or 'auto' on CPU.")
        return ResolvedPrecision("float16", bf16=False, fp16=True, device_summary=device_label)

    return ResolvedPrecision("float32", bf16=False, fp16=False, device_summary=device_label)


def detect_hardware_precision(precision: PrecisionMode) -> ResolvedPrecision:
    """Inspect PyTorch CUDA capabilities and resolve precision settings."""
    torch = _import_optional("torch")
    cuda_available = bool(torch.cuda.is_available())
    bf16_supported = False
    device_name: str | None = None

    if cuda_available:
        device_name = str(torch.cuda.get_device_name(0))
        is_bf16 = getattr(torch.cuda, "is_bf16_supported", None)
        bf16_supported = bool(is_bf16()) if callable(is_bf16) else False

    return resolve_precision(
        precision,
        cuda_available=cuda_available,
        bf16_supported=bf16_supported,
        device_name=device_name,
    )


def build_sft_config_kwargs(
    config: TrainingConfig,
    resolved: ResolvedPrecision,
    *,
    sft_config_cls: Any = None,
) -> dict[str, Any]:
    """Build keyword arguments for TRL SFTConfig with max_length and precision wired up."""
    kwargs: dict[str, Any] = {
        "output_dir": config.output_dir,
        "num_train_epochs": config.num_train_epochs,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "max_steps": config.max_steps,
        "max_length": config.max_seq_length,
        "logging_steps": config.logging_steps,
        "save_steps": config.save_steps,
        "save_total_limit": config.save_total_limit,
        "fp16": resolved.fp16,
        "bf16": resolved.bf16,
        "packing": config.packing,
        "dataset_text_field": "text",
        "seed": config.seed,
        "report_to": "none",
        "optim": "adamw_torch",
        "remove_unused_columns": False,
        "gradient_checkpointing": config.gradient_checkpointing,
    }
    dc_fields = getattr(sft_config_cls, "__dataclass_fields__", None)
    if dc_fields is not None and "warmup_ratio" not in dc_fields:
        kwargs["warmup_steps"] = config.warmup_ratio
    else:
        kwargs["warmup_ratio"] = config.warmup_ratio
    if config.gradient_checkpointing:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    return kwargs


def load_model_and_tokenizer(
    config: TrainingConfig,
    resolved: ResolvedPrecision | None = None,
) -> tuple[Any, Any]:
    """Load the base CausalLM, tokenizer, optional 4-bit quantization, and LoRA adapters."""
    torch = _import_optional("torch")
    transformers = _import_optional("transformers")
    peft = _import_optional("peft")

    if resolved is None:
        resolved = detect_hardware_precision(config.precision)

    logger.info("Loading model %s (precision=%s)", config.model_name, resolved.dtype_name)

    bnb_config: Any = None
    cuda_available = bool(torch.cuda.is_available())
    if config.load_in_4bit:
        if not cuda_available:
            raise ValueError("4-bit QLoRA quantization requires a CUDA GPU.")
        _import_optional("bitsandbytes", extra="qlora")
        if config.bnb_4bit_compute_dtype == "bfloat16" and resolved.fp16:
            logger.warning(
                "bnb_4bit_compute_dtype='bfloat16' requested on a GPU resolved to fp16; "
                "consider setting bnb_4bit_compute_dtype='float16'."
            )
        compute_dtype = getattr(torch, config.bnb_4bit_compute_dtype)
        bnb_config = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_type=config.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=True,
        )
        logger.info("Using 4-bit %s quantization", config.bnb_4bit_quant_type)

    token = config.hf_token or None
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        config.model_name,
        trust_remote_code=config.trust_remote_code,
        token=token,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model_dtype = None if config.load_in_4bit else getattr(torch, resolved.dtype_name)
    device_map = "auto" if cuda_available else None

    model = transformers.AutoModelForCausalLM.from_pretrained(
        config.model_name,
        quantization_config=bnb_config,
        device_map=device_map,
        trust_remote_code=config.trust_remote_code,
        token=token,
        dtype=model_dtype,
    )

    if (
        config.gradient_checkpointing
        and hasattr(model, "config")
        and hasattr(model.config, "use_cache")
    ):
        model.config.use_cache = False

    if config.load_in_4bit:
        model = peft.prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=config.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    elif config.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lora_config = peft.LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = peft.get_peft_model(model, lora_config)
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()

    return model, tokenizer


def load_and_prepare_dataset(config: TrainingConfig, tokenizer: Any) -> Any:
    """Load the CodeForces-CoTS dataset and format examples as chat text."""
    datasets_mod = _import_optional("datasets")

    logger.info(
        "Loading dataset %s (subset=%s)",
        config.dataset_name,
        config.dataset_subset or "default",
    )

    token = config.hf_token or None
    if config.dataset_subset:
        try:
            dataset = datasets_mod.load_dataset(
                config.dataset_name,
                config.dataset_subset,
                split="train",
                token=token,
            )
        except ValueError as exc:
            logger.warning(
                "Could not load subset '%s' (%s); falling back to default configuration.",
                config.dataset_subset,
                exc,
            )
            dataset = datasets_mod.load_dataset(
                config.dataset_name,
                split="train",
                token=token,
            )
    else:
        dataset = datasets_mod.load_dataset(
            config.dataset_name,
            split="train",
            token=token,
        )

    if config.max_samples is not None:
        count = min(config.max_samples, len(dataset))
        dataset = dataset.select(range(count))

    logger.info("Formatting %d dataset examples", len(dataset))
    return dataset.map(
        lambda row: format_example(row, tokenizer),
        remove_columns=list(dataset.column_names),
        desc="Formatting",
    )
