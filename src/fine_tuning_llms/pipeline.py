"""Training, local inference, and Hugging Face Hub upload pipelines."""

from __future__ import annotations

import logging
import re
from typing import Any

from fine_tuning_llms.config import InferenceConfig, TrainingConfig
from fine_tuning_llms.data import (
    DEFAULT_TEST_PROMPT,
    SYSTEM_PROMPT,
    ParsedSolution,
    apply_chat_template_safe,
    parse_reasoning_and_code,
)
from fine_tuning_llms.modeling import (
    _import_optional,
    build_sft_config_kwargs,
    detect_hardware_precision,
    load_and_prepare_dataset,
    load_model_and_tokenizer,
)

logger = logging.getLogger(__name__)

_HUB_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def validate_hub_model_id(hub_model_id: str) -> str:
    """Validate that hub_model_id matches the Hugging Face 'owner/repo' format."""
    cleaned = hub_model_id.strip()
    if not _HUB_ID_PATTERN.fullmatch(cleaned):
        raise ValueError(
            f"Invalid hub_model_id {hub_model_id!r}. Expected format 'username/model-name'."
        )
    return cleaned


def train(config: TrainingConfig) -> tuple[Any, Any]:
    """Run LoRA/QLoRA supervised fine-tuning and save the final adapter checkpoint."""
    trl = _import_optional("trl")

    resolved = detect_hardware_precision(config.precision)
    logger.info(
        "Starting SFT for %s on %s (precision=%s, effective_batch_size=%d)",
        config.model_name,
        resolved.device_summary,
        resolved.dtype_name,
        config.effective_batch_size,
    )

    model, tokenizer = load_model_and_tokenizer(config, resolved=resolved)
    dataset = load_and_prepare_dataset(config, tokenizer)

    training_args = trl.SFTConfig(
        **build_sft_config_kwargs(config, resolved, sft_config_cls=trl.SFTConfig)
    )
    trainer = trl.SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    trainer.train()

    final_dir = config.final_dir
    final_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Saving final LoRA adapter and tokenizer to %s", final_dir)
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    return model, tokenizer


def run_inference(
    config: TrainingConfig,
    prompt: str | None = None,
    inference_config: InferenceConfig | None = None,
) -> ParsedSolution:
    """Load a trained LoRA adapter and generate a structured competitive programming solution."""
    adapter_path = config.final_dir
    if not adapter_path.is_dir():
        raise FileNotFoundError(
            f"No trained adapter found at '{adapter_path}'. "
            "Run training first (e.g., `ft-llm train --dry-run`)."
        )

    torch = _import_optional("torch")
    transformers = _import_optional("transformers")
    peft = _import_optional("peft")

    gen_cfg = inference_config or InferenceConfig()
    resolved = detect_hardware_precision(config.precision)
    model_dtype = getattr(torch, resolved.dtype_name)
    device_map = "auto" if torch.cuda.is_available() else None

    logger.info("Loading tokenizer and LoRA adapter from %s", adapter_path)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(adapter_path),
        trust_remote_code=config.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = transformers.AutoModelForCausalLM.from_pretrained(
        config.model_name,
        device_map=device_map,
        trust_remote_code=config.trust_remote_code,
        token=config.hf_token or None,
        dtype=model_dtype,
    )
    model = peft.PeftModel.from_pretrained(base_model, str(adapter_path))
    model.eval()

    active_prompt = prompt.strip() if prompt and prompt.strip() else DEFAULT_TEST_PROMPT
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Solve this competitive programming problem:\n\n{active_prompt}",
        },
    ]
    input_text = apply_chat_template_safe(
        messages,
        tokenizer=tokenizer,
        add_generation_prompt=True,
    )
    inputs = tokenizer(input_text, return_tensors="pt")
    if hasattr(inputs, "to") and hasattr(model, "device"):
        inputs = inputs.to(model.device)

    generate_kwargs: dict[str, Any] = {
        "max_new_tokens": gen_cfg.max_new_tokens,
        "do_sample": gen_cfg.do_sample,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if gen_cfg.do_sample:
        generate_kwargs["temperature"] = gen_cfg.temperature
        generate_kwargs["top_p"] = gen_cfg.top_p
    else:
        generate_kwargs["temperature"] = None
        generate_kwargs["top_p"] = None
        generate_kwargs["top_k"] = None

    with torch.no_grad():
        outputs = model.generate(**inputs, **generate_kwargs)

    prompt_len = int(inputs["input_ids"].shape[1])
    response = str(tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True))
    return parse_reasoning_and_code(response)


def push_to_hub(
    config: TrainingConfig,
    hub_model_id: str,
    *,
    merge: bool = False,
) -> str:
    """Push either the LoRA adapter or a merged full model to the Hugging Face Hub."""
    validated_id = validate_hub_model_id(hub_model_id)
    adapter_path = config.final_dir
    if not adapter_path.is_dir():
        raise FileNotFoundError(
            f"No trained adapter found at '{adapter_path}'. "
            "Run training first before pushing to Hugging Face Hub."
        )

    hf_hub = _import_optional("huggingface_hub")
    token = config.hf_token or None
    api = hf_hub.HfApi(token=token)
    api.create_repo(validated_id, repo_type="model", exist_ok=True)

    if merge:
        torch = _import_optional("torch")
        transformers = _import_optional("transformers")
        peft = _import_optional("peft")

        resolved = detect_hardware_precision(config.precision)
        model_dtype = getattr(torch, resolved.dtype_name)
        device_map = "auto" if torch.cuda.is_available() else None

        logger.info("Merging LoRA adapter from %s into %s", adapter_path, config.model_name)
        base_model = transformers.AutoModelForCausalLM.from_pretrained(
            config.model_name,
            dtype=model_dtype,
            device_map=device_map,
            trust_remote_code=config.trust_remote_code,
            token=token,
        )
        model = peft.PeftModel.from_pretrained(base_model, str(adapter_path))
        merged_model = model.merge_and_unload()
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            str(adapter_path),
            trust_remote_code=config.trust_remote_code,
        )

        merged_dir = config.merged_dir
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged_model.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))

        api.upload_folder(
            folder_path=str(merged_dir),
            repo_id=validated_id,
            repo_type="model",
            commit_message=(
                f"Upload {config.model_name} fine-tuned on {config.dataset_name} (merged)"
            ),
        )
    else:
        api.upload_folder(
            folder_path=str(adapter_path),
            repo_id=validated_id,
            repo_type="model",
            commit_message=f"Upload LoRA adapter for {config.model_name} on {config.dataset_name}",
        )

    return f"https://huggingface.co/{validated_id}"
