"""Tests for precision resolution, SFTConfig wiring, and mocked train/infer/push pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from fine_tuning_llms.config import InferenceConfig, TrainingConfig
from fine_tuning_llms.modeling import (
    build_sft_config_kwargs,
    load_and_prepare_dataset,
    resolve_precision,
)
from fine_tuning_llms.pipeline import push_to_hub, run_inference, train, validate_hub_model_id


def test_resolve_precision_auto_matrix() -> None:
    bf16_gpu = resolve_precision(
        "auto", cuda_available=True, bf16_supported=True, device_name="H100"
    )
    assert bf16_gpu.dtype_name == "bfloat16"
    assert bf16_gpu.bf16 is True
    assert bf16_gpu.fp16 is False
    assert bf16_gpu.device_summary == "H100"

    fp16_gpu = resolve_precision(
        "auto", cuda_available=True, bf16_supported=False, device_name="T4"
    )
    assert fp16_gpu.dtype_name == "float16"
    assert fp16_gpu.bf16 is False
    assert fp16_gpu.fp16 is True

    cpu = resolve_precision("auto", cuda_available=False, bf16_supported=False)
    assert cpu.dtype_name == "float32"
    assert cpu.bf16 is False
    assert cpu.fp16 is False
    assert cpu.device_summary == "CPU"


def test_resolve_precision_rejects_unsupported_modes() -> None:
    with pytest.raises(ValueError, match="fp16 precision requires a CUDA GPU"):
        resolve_precision("fp16", cuda_available=False, bf16_supported=False)
    with pytest.raises(ValueError, match="bf16 precision is not supported on this CUDA GPU"):
        resolve_precision("bf16", cuda_available=True, bf16_supported=False, device_name="T4")


def test_build_sft_config_kwargs_wires_max_seq_length_and_precision() -> None:
    cfg = TrainingConfig(max_seq_length=3072, output_dir="custom_out", seed=7, warmup_ratio=0.05)
    resolved = resolve_precision("auto", cuda_available=False, bf16_supported=False)
    kwargs = build_sft_config_kwargs(cfg, resolved)
    assert kwargs["max_length"] == 3072
    assert kwargs["bf16"] is False
    assert kwargs["fp16"] is False
    assert kwargs["output_dir"] == "custom_out"
    assert kwargs["seed"] == 7
    assert kwargs["gradient_checkpointing"] is True
    assert kwargs["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    assert kwargs["warmup_ratio"] == 0.05

    @dataclass
    class _V5SftConfig:
        max_length: int = 1024
        warmup_steps: float = 0.0

    v5_kwargs = build_sft_config_kwargs(cfg, resolved, sft_config_cls=_V5SftConfig)
    assert "warmup_ratio" not in v5_kwargs
    assert v5_kwargs["warmup_steps"] == 0.05


def test_validate_hub_model_id() -> None:
    assert (
        validate_hub_model_id("arman1o1/qwen3-codeforces-lora") == "arman1o1/qwen3-codeforces-lora"
    )
    with pytest.raises(ValueError):
        validate_hub_model_id("invalid-without-slash")
    with pytest.raises(ValueError):
        validate_hub_model_id("owner/repo/extra")


def test_run_inference_and_push_fail_when_checkpoint_missing(tmp_path: Path) -> None:
    cfg = TrainingConfig(output_dir=str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError):
        run_inference(cfg)
    with pytest.raises(FileNotFoundError):
        push_to_hub(cfg, "arman1o1/qwen3-codeforces-lora")


def test_mocked_train_pipeline_saves_final_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class _FakeTokenizer:
        def save_pretrained(self, path: str) -> None:
            events.append(f"save_tokenizer:{path}")

    class _FakeTrainer:
        def __init__(self, **kwargs: Any) -> None:
            events.append(f"trainer_init:{kwargs['args'].max_length}")

        def train(self) -> None:
            events.append("trainer_train")

        def save_model(self, path: str) -> None:
            events.append(f"save_model:{path}")

    fake_trl = SimpleNamespace(
        SFTConfig=lambda **kw: SimpleNamespace(**kw),
        SFTTrainer=_FakeTrainer,
    )

    monkeypatch.setattr(
        "fine_tuning_llms.pipeline._import_optional", lambda name, extra="train": fake_trl
    )
    monkeypatch.setattr(
        "fine_tuning_llms.pipeline.detect_hardware_precision",
        lambda precision: resolve_precision("auto", cuda_available=False, bf16_supported=False),
    )
    monkeypatch.setattr(
        "fine_tuning_llms.pipeline.load_model_and_tokenizer",
        lambda cfg, resolved=None: (object(), _FakeTokenizer()),
    )
    monkeypatch.setattr(
        "fine_tuning_llms.pipeline.load_and_prepare_dataset",
        lambda cfg, tok: [{"text": "sample"}],
    )

    cfg = TrainingConfig(output_dir=str(tmp_path / "run"), max_seq_length=1024)
    train(cfg)

    assert "trainer_init:1024" in events
    assert "trainer_train" in events
    assert f"save_model:{cfg.final_dir}" in events
    assert f"save_tokenizer:{cfg.final_dir}" in events
    assert cfg.final_dir.is_dir()


def test_mocked_inference_and_push_pipelines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = TrainingConfig(output_dir=str(tmp_path / "run"))
    cfg.final_dir.mkdir(parents=True)

    class _FakeTensor:
        def __init__(self, values: list[int]) -> None:
            self._values = values
            self.shape = (1, len(values))

        def __getitem__(self, item: Any) -> Any:
            return self._values[item]

    class _FakeInputs(dict[str, Any]):
        def to(self, _device: Any) -> _FakeInputs:
            return self

    class _FakeTokenizer:
        pad_token = "<pad>"
        pad_token_id = 0
        eos_token = "<eos>"
        eos_token_id = 1
        chat_template = None

        def __call__(self, _text: str, return_tensors: str = "pt") -> _FakeInputs:
            return _FakeInputs(input_ids=_FakeTensor([10, 11]))

        def decode(self, _tokens: Any, skip_special_tokens: bool = True) -> str:
            return "<think>Kadane</think>\n```python\nprint(6)\n```"

    class _FakeModel:
        device = "cpu"

        def eval(self) -> None:
            return None

        def generate(self, **_kwargs: Any) -> list[list[int]]:
            generate_calls.append(_kwargs)
            return [[10, 11, 12, 13]]

        def merge_and_unload(self) -> Any:
            return self

        def save_pretrained(self, path: str) -> None:
            events.append(f"save_merged:{path}")

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: Any) -> None:
            return None

    generate_calls: list[dict[str, Any]] = []
    events: list[str] = []
    model_load_kwargs: list[dict[str, Any]] = []
    created_repos: list[dict[str, Any]] = []
    api_tokens: list[str | None] = []
    login_called = False

    def _from_pretrained_model(*_args: Any, **kwargs: Any) -> _FakeModel:
        model_load_kwargs.append(kwargs)
        return _FakeModel()

    def _save_pretrained_tok(_self: Any, path: str) -> None:
        events.append(f"save_tok:{path}")

    _FakeTokenizer.save_pretrained = _save_pretrained_tok  # type: ignore[attr-defined]

    def _login(**_kw: Any) -> None:
        nonlocal login_called
        login_called = True

    fake_torch = SimpleNamespace(
        float32="float32",
        cuda=SimpleNamespace(is_available=lambda: False),
        no_grad=lambda: _NoGrad(),
    )
    fake_transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeTokenizer()),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=_from_pretrained_model),
    )
    fake_peft = SimpleNamespace(
        PeftModel=SimpleNamespace(from_pretrained=lambda base, _path: base),
    )

    uploaded: list[dict[str, Any]] = []

    class _FakeHfApi:
        def __init__(self, token: str | None = None) -> None:
            api_tokens.append(token)

        def create_repo(self, repo_id: str, **kwargs: Any) -> None:
            created_repos.append({"repo_id": repo_id, **kwargs})

        def upload_folder(self, **kwargs: Any) -> None:
            uploaded.append(kwargs)

    fake_hf_hub = SimpleNamespace(
        login=_login,
        HfApi=_FakeHfApi,
    )

    modules = {
        "torch": fake_torch,
        "transformers": fake_transformers,
        "peft": fake_peft,
        "huggingface_hub": fake_hf_hub,
    }
    monkeypatch.setattr(
        "fine_tuning_llms.pipeline._import_optional",
        lambda name, extra="train": modules[name],
    )
    monkeypatch.setattr(
        "fine_tuning_llms.pipeline.detect_hardware_precision",
        lambda precision: resolve_precision("auto", cuda_available=False, bf16_supported=False),
    )

    cfg.hf_token = "hf_test_token"
    result = run_inference(
        cfg, prompt="Find max sum.", inference_config=InferenceConfig(temperature=0.0)
    )
    assert result.reasoning == "Kadane"
    assert result.code == "print(6)"
    assert generate_calls[0]["temperature"] is None
    assert generate_calls[0]["top_p"] is None
    assert generate_calls[0]["top_k"] is None
    assert "dtype" in model_load_kwargs[0]
    assert "torch_dtype" not in model_load_kwargs[0]

    url = push_to_hub(cfg, "arman1o1/qwen3-codeforces-lora", merge=False)
    assert url == "https://huggingface.co/arman1o1/qwen3-codeforces-lora"
    assert login_called is False
    assert api_tokens == ["hf_test_token"]
    assert created_repos[0]["repo_id"] == "arman1o1/qwen3-codeforces-lora"
    assert uploaded[0]["folder_path"] == str(cfg.final_dir)

    merged_url = push_to_hub(cfg, "arman1o1/qwen3-codeforces-merged", merge=True)
    assert merged_url == "https://huggingface.co/arman1o1/qwen3-codeforces-merged"
    assert f"save_merged:{cfg.merged_dir}" in events
    assert uploaded[1]["folder_path"] == str(cfg.merged_dir)


def test_load_model_and_tokenizer_configures_grad_ckpt_and_trust_remote_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fine_tuning_llms.modeling import load_model_and_tokenizer

    calls: dict[str, Any] = {}

    class _FakeTokenizer:
        pad_token = None
        pad_token_id = None
        eos_token = "<eos>"
        eos_token_id = 2

    class _FakeModel:
        def __init__(self) -> None:
            self.config = SimpleNamespace(use_cache=True)
            self.input_grads_enabled = False

        def enable_input_require_grads(self) -> None:
            self.input_grads_enabled = True

        def print_trainable_parameters(self) -> None:
            calls["printed_params"] = True

    fake_model = _FakeModel()

    def _from_pretrained_model(*args: Any, **kwargs: Any) -> _FakeModel:
        calls["model_kwargs"] = kwargs
        return fake_model

    def _from_pretrained_tok(*args: Any, **kwargs: Any) -> _FakeTokenizer:
        calls["tok_kwargs"] = kwargs
        return _FakeTokenizer()

    fake_torch = SimpleNamespace(
        float32="float32",
        cuda=SimpleNamespace(is_available=lambda: False),
    )
    fake_transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=_from_pretrained_tok),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=_from_pretrained_model),
    )
    fake_peft = SimpleNamespace(
        LoraConfig=lambda **kw: SimpleNamespace(**kw),
        get_peft_model=lambda m, lc: calls.update({"lora_r": lc.r}) or m,
    )

    modules = {
        "torch": fake_torch,
        "transformers": fake_transformers,
        "peft": fake_peft,
    }
    monkeypatch.setattr(
        "fine_tuning_llms.modeling._import_optional",
        lambda name, extra="train": modules[name],
    )

    cfg = TrainingConfig(lora_rank=8, gradient_checkpointing=True)
    resolved = resolve_precision("auto", cuda_available=False, bf16_supported=False)
    model, tok = load_model_and_tokenizer(cfg, resolved=resolved)

    assert model is fake_model
    assert fake_model.config.use_cache is False
    assert fake_model.input_grads_enabled is True
    assert tok.pad_token == "<eos>"
    assert calls["tok_kwargs"]["trust_remote_code"] is False
    assert calls["model_kwargs"]["trust_remote_code"] is False
    assert "dtype" in calls["model_kwargs"]
    assert "torch_dtype" not in calls["model_kwargs"]
    assert calls["lora_r"] == 8
    assert calls["printed_params"] is True


def test_load_model_rejects_4bit_on_cpu_and_propagates_gc_flag_on_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fine_tuning_llms.modeling import load_model_and_tokenizer

    cpu_torch = SimpleNamespace(
        float32="float32",
        bfloat16="bfloat16",
        cuda=SimpleNamespace(is_available=lambda: False),
    )
    monkeypatch.setattr(
        "fine_tuning_llms.modeling._import_optional",
        lambda name, extra="train": cpu_torch if name == "torch" else SimpleNamespace(),
    )
    resolved_cpu = resolve_precision("auto", cuda_available=False, bf16_supported=False)
    with pytest.raises(ValueError, match="4-bit QLoRA quantization requires a CUDA GPU"):
        load_model_and_tokenizer(TrainingConfig(load_in_4bit=True), resolved=resolved_cpu)

    kbit_calls: list[dict[str, Any]] = []

    class _FakeTokenizer:
        pad_token = "<pad>"
        pad_token_id = 0

    class _FakeModel:
        def __init__(self) -> None:
            self.config = SimpleNamespace(use_cache=True)

    def _prepare_kbit(m: Any, **kw: Any) -> Any:
        kbit_calls.append(kw)
        return m

    cuda_modules = {
        "torch": SimpleNamespace(
            bfloat16="bfloat16",
            float16="float16",
            cuda=SimpleNamespace(is_available=lambda: True),
        ),
        "bitsandbytes": SimpleNamespace(),
        "transformers": SimpleNamespace(
            BitsAndBytesConfig=lambda **kw: SimpleNamespace(**kw),
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeTokenizer()),
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeModel()),
        ),
        "peft": SimpleNamespace(
            prepare_model_for_kbit_training=_prepare_kbit,
            LoraConfig=lambda **kw: SimpleNamespace(**kw),
            get_peft_model=lambda m, _lc: m,
        ),
    }
    monkeypatch.setattr(
        "fine_tuning_llms.modeling._import_optional",
        lambda name, extra="train": cuda_modules[name],
    )
    resolved_gpu = resolve_precision(
        "auto", cuda_available=True, bf16_supported=True, device_name="H100"
    )
    load_model_and_tokenizer(
        TrainingConfig(load_in_4bit=True, gradient_checkpointing=False),
        resolved=resolved_gpu,
    )
    assert kbit_calls == [
        {
            "use_gradient_checkpointing": False,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
        }
    ]


def test_load_and_prepare_dataset_falls_back_only_on_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[Any, ...]] = []

    class _FakeDataset:
        def __init__(self) -> None:
            self.column_names = ["title", "description", "generation"]

        def __len__(self) -> int:
            return 1

        def select(self, _indices: range) -> _FakeDataset:
            return self

        def map(self, fn: Any, remove_columns: list[str], desc: str) -> list[dict[str, str]]:
            assert remove_columns == self.column_names
            return [fn({"title": "T", "description": "D", "generation": "print(1)"})]

    def _load_dataset_missing_subset(*args: Any, **_kw: Any) -> _FakeDataset:
        calls.append(args)
        if len(args) == 2:
            raise ValueError("BuilderConfig 'solutions_py' not found")
        return _FakeDataset()

    monkeypatch.setattr(
        "fine_tuning_llms.modeling._import_optional",
        lambda name, extra="train": SimpleNamespace(load_dataset=_load_dataset_missing_subset),
    )
    rows = load_and_prepare_dataset(TrainingConfig(dataset_subset="solutions_py"), tokenizer=None)
    assert len(calls) == 2
    assert "<|im_start|>assistant\nprint(1)<|im_end|>" in rows[0]["text"]

    def _load_dataset_auth_err(*_args: Any, **_kw: Any) -> _FakeDataset:
        raise OSError("401 Unauthorized")

    monkeypatch.setattr(
        "fine_tuning_llms.modeling._import_optional",
        lambda name, extra="train": SimpleNamespace(load_dataset=_load_dataset_auth_err),
    )
    with pytest.raises(OSError, match="401 Unauthorized"):
        load_and_prepare_dataset(TrainingConfig(dataset_subset="solutions_py"), tokenizer=None)
