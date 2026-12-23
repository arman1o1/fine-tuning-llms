"""Tests for TrainingConfig and InferenceConfig validation and serialization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fine_tuning_llms.config import InferenceConfig, TrainingConfig


def test_training_config_defaults_and_properties() -> None:
    cfg = TrainingConfig()
    assert cfg.model_name == "Qwen/Qwen3-0.6B"
    assert cfg.max_seq_length == 2048
    assert cfg.trust_remote_code is False
    assert cfg.precision == "auto"
    assert cfg.effective_batch_size == 16
    assert cfg.final_dir == Path("outputs_qwen3_sft") / "final"
    assert cfg.merged_dir == Path("outputs_qwen3_sft") / "merged"


def test_training_config_dry_run_returns_new_instance() -> None:
    cfg = TrainingConfig(max_steps=-1, max_samples=None, logging_steps=10)
    dry = cfg.with_dry_run()
    assert dry.max_steps == 10
    assert dry.max_samples == 50
    assert dry.logging_steps == 1
    assert cfg.max_steps == -1
    assert cfg.max_samples is None


def test_training_config_json_roundtrip_redacts_hf_token(tmp_path: Path) -> None:
    cfg = TrainingConfig(
        model_name="Qwen/Qwen3-1.7B",
        lora_rank=32,
        lora_alpha=64,
        max_seq_length=4096,
        hf_token="hf_super_secret_token",
    )
    assert "hf_super_secret_token" not in repr(cfg)
    assert "hf_token" not in cfg.to_dict(include_token=False)

    out_file = cfg.save_json(tmp_path / "train.json")
    raw_text = out_file.read_text(encoding="utf-8")
    assert "hf_super_secret_token" not in raw_text
    assert json.loads(raw_text)["lora_rank"] == 32

    loaded = TrainingConfig.from_json(out_file)
    assert loaded.model_name == "Qwen/Qwen3-1.7B"
    assert loaded.lora_rank == 32
    assert loaded.lora_alpha == 64
    assert loaded.max_seq_length == 4096
    assert isinstance(loaded.target_modules, tuple)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_name": "   "},
        {"max_seq_length": 0},
        {"lora_rank": 0},
        {"lora_alpha": -1},
        {"lora_dropout": 1.0},
        {"learning_rate": 0.0},
        {"num_train_epochs": 0.0},
        {"per_device_train_batch_size": 0},
        {"gradient_accumulation_steps": 0},
        {"warmup_ratio": 1.5},
        {"max_steps": 0},
        {"max_samples": 0},
        {"precision": "int8"},
        {"bnb_4bit_quant_type": "int4"},
        {"bnb_4bit_compute_dtype": "int8"},
        {"target_modules": ()},
        {"target_modules": "q_proj"},
        {"learning_rate": float("nan")},
        {"num_train_epochs": float("inf")},
        {"lora_dropout": float("nan")},
        {"warmup_ratio": float("inf")},
        {"lora_rank": True},
        {"max_steps": False},
    ],
)
def test_training_config_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        TrainingConfig(**kwargs)  # type: ignore[arg-type]


def test_training_config_from_json_rejects_unknown_keys_and_writes_lf(tmp_path: Path) -> None:
    cfg = TrainingConfig()
    out_file = cfg.save_json(tmp_path / "lf.json")
    assert b"\r\n" not in out_file.read_bytes()

    bad_key = tmp_path / "bad_key.json"
    bad_key.write_text(json.dumps({"unknown_field": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config key"):
        TrainingConfig.from_json(bad_key)

    bad_modules = tmp_path / "bad_modules.json"
    bad_modules.write_text(json.dumps({"target_modules": "q_proj"}), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON array"):
        TrainingConfig.from_json(bad_modules)


def test_inference_config_validation_and_greedy_mode() -> None:
    greedy = InferenceConfig(temperature=0.0, do_sample=True)
    assert greedy.do_sample is False

    with pytest.raises(ValueError):
        InferenceConfig(max_new_tokens=0)
    with pytest.raises(ValueError):
        InferenceConfig(temperature=-0.1)
    with pytest.raises(ValueError):
        InferenceConfig(temperature=float("nan"))
    with pytest.raises(ValueError):
        InferenceConfig(top_p=1.5)
    with pytest.raises(ValueError):
        InferenceConfig(top_p=float("inf"))
