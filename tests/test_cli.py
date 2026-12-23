"""Tests for the `ft-llm` CLI and legacy `train_qwen3_sft.py` compatibility shim."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from fine_tuning_llms.cli import main as cli_main
from fine_tuning_llms.data import ParsedSolution


def _load_legacy_script() -> Any:
    script_path = (
        Path(__file__).resolve().parent.parent / "qwen3-codeforces-lora" / "train_qwen3_sft.py"
    )
    spec = importlib.util.spec_from_file_location("train_qwen3_sft", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_preview_data_runs_on_cpu(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["preview-data"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "<|im_start|>system" in out
    assert "Maximum Subarray Sum" in out


def test_cli_validate_config_and_write_template(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    template_path = tmp_path / "config.json"
    assert cli_main(["validate-config", "--write-template", str(template_path)]) == 0
    assert template_path.is_file()
    _ = capsys.readouterr()

    assert cli_main(["validate-config", "--config", str(template_path)]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["effective_batch_size"] == 16
    assert parsed["max_seq_length"] == 2048
    assert "hf_token" not in parsed


def test_cli_infer_and_push_return_nonzero_on_missing_checkpoint(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing_dir = str(tmp_path / "missing")
    assert cli_main(["infer", "--output-dir", missing_dir]) == 1
    assert "Error:" in capsys.readouterr().err

    assert (
        cli_main(["push", "--output-dir", missing_dir, "--hub-model-id", "arman1o1/test-lora"]) == 1
    )
    assert "Error:" in capsys.readouterr().err


def test_cli_infer_json_mode(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "fine_tuning_llms.cli.run_inference",
        lambda cfg, prompt=None, inference_config=None: ParsedSolution(
            reasoning="step by step",
            code="print(1)",
            raw_text="<think>step by step</think>\n```python\nprint(1)\n```",
        ),
    )
    rc = cli_main(["infer", "--greedy", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["reasoning"] == "step by step"
    assert data["code"] == "print(1)"


def test_cli_train_config_allows_explicit_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_path = tmp_path / "base.json"
    cfg_path.write_text(
        json.dumps({"max_steps": 100, "precision": "fp32", "lora_rank": 32}),
        encoding="utf-8",
    )
    captured: list[Any] = []
    monkeypatch.setattr("fine_tuning_llms.cli.train", lambda cfg: captured.append(cfg))

    rc = cli_main(
        [
            "train",
            "--config",
            str(cfg_path),
            "--max-steps",
            "5",
            "--trust-remote-code",
        ]
    )
    assert rc == 0
    assert len(captured) == 1
    assert captured[0].lora_rank == 32
    assert captured[0].precision == "fp32"
    assert captured[0].max_steps == 5
    assert captured[0].trust_remote_code is True


def test_cli_push_requires_hub_model_id() -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["push"])
    assert exc_info.value.code == 2


def test_legacy_script_preserves_flags_and_returns_nonzero_on_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    legacy = _load_legacy_script()

    assert legacy.main(["--push_to_hub"]) == 1
    assert "--hub_model_id is required" in capsys.readouterr().err

    assert legacy.main(["--max_steps", "0"]) == 1
    assert "max_steps must be -1 or > 0" in capsys.readouterr().err

    assert legacy.main(["--inference_only", "--output_dir", str(tmp_path / "missing")]) == 1
    assert "Error:" in capsys.readouterr().err

    captured: list[Any] = []
    monkeypatch.setattr(legacy, "train", lambda cfg: captured.append(cfg))
    assert legacy.main(["--dry_run", "--output_dir", str(tmp_path / "out")]) == 0
    assert len(captured) == 1
    assert captured[0].max_steps == 10
    assert captured[0].max_samples == 50
    assert captured[0].logging_steps == 1
