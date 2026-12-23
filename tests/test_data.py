"""Tests for CodeForces-CoTS formatting and chain-of-thought response parsing."""

from __future__ import annotations

from typing import Any

import pytest

from fine_tuning_llms.data import (
    SYSTEM_PROMPT,
    ChatMessage,
    build_chat_messages,
    format_example,
    format_examples_field,
    format_problem_prompt,
    parse_reasoning_and_code,
)


class _DummyTokenizer:
    chat_template = "dummy"

    def apply_chat_template(
        self,
        conversation: list[ChatMessage],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        assert tokenize is False
        parts = [f"[{m['role']}] {m['content']}" for m in conversation]
        if add_generation_prompt:
            parts.append("[assistant]")
        return "\n".join(parts)


class _NoTemplateTokenizer:
    chat_template = None

    def apply_chat_template(
        self,
        conversation: list[ChatMessage],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        raise AssertionError("Should not be called when chat_template is None")


def test_format_examples_field_handles_structured_list() -> None:
    examples = [
        {"input": "2\n1 2", "output": "3"},
        {"input": "3\n4 5 6", "output": "15"},
    ]
    rendered = format_examples_field(examples)
    assert "Example 1:" in rendered
    assert "Input:\n2\n1 2" in rendered
    assert "Output:\n3" in rendered
    assert "Example 2:" in rendered


def test_format_problem_prompt_and_build_messages_from_raw_fields() -> None:
    row: dict[str, Any] = {
        "title": "Two Sum",
        "description": "Find two indices that add up to target.",
        "input_format": "n and target",
        "output_format": "two indices",
        "examples": [{"input": "4 9\n2 7 11 15", "output": "0 1"}],
        "generation": "<think>Use a hash map.</think>\n```python\nprint(0, 1)\n```",
    }
    prompt = format_problem_prompt(row)
    assert "# Two Sum" in prompt
    assert "**Input:**" in prompt
    assert "**Examples:**" in prompt
    assert "Example 1:" in prompt

    messages = build_chat_messages(row)
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert "Two Sum" in messages[1]["content"]
    assert "<think>Use a hash map.</think>" in messages[2]["content"]


def test_build_chat_messages_prepends_system_without_mutating_input() -> None:
    original = [
        {"role": "user", "content": "Solve X"},
        {"role": "assistant", "content": "Answer Y"},
    ]
    messages = build_chat_messages({"messages": original})
    assert len(original) == 2
    assert len(messages) == 3
    assert messages[0]["role"] == "system"


def test_build_chat_messages_rejects_empty_or_malformed_examples() -> None:
    with pytest.raises(ValueError):
        build_chat_messages({})
    with pytest.raises(ValueError):
        build_chat_messages({"messages": [{"content": "missing role"}]})
    with pytest.raises(ValueError):
        build_chat_messages({"messages": [{"role": None, "content": "null role"}]})

    messages = build_chat_messages({"messages": [{"role": "user", "content": None}]})
    assert messages[1] == {"role": "user", "content": ""}


def test_format_examples_field_does_not_iterate_bytes() -> None:
    raw = b"12"
    assert format_examples_field(raw) == str(raw)


def test_format_example_uses_tokenizer_or_chatml_fallback() -> None:
    row = {"title": "A+B", "description": "Print a+b.", "generation": "print(a+b)"}

    with_tok = format_example(row, tokenizer=_DummyTokenizer())
    assert "[system]" in with_tok["text"]
    assert "[assistant] print(a+b)" in with_tok["text"]

    fallback = format_example(row, tokenizer=_NoTemplateTokenizer())
    assert "<|im_start|>system" in fallback["text"]
    assert "<|im_start|>assistant\nprint(a+b)<|im_end|>" in fallback["text"]

    class _EmptyTemplateTokenizer:
        chat_template = ""

        def apply_chat_template(
            self,
            conversation: list[ChatMessage],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
        ) -> str:
            raise AssertionError("Should not be called when chat_template is empty")

    empty_fallback = format_example(row, tokenizer=_EmptyTemplateTokenizer())
    assert "<|im_start|>system" in empty_fallback["text"]


def test_parse_reasoning_and_code_extracts_think_and_python_block() -> None:
    raw = (
        "<think>\nSort the array and scan greedily.\n</think>\n"
        "Here is the solution:\n"
        "```python\n"
        "def solve():\n"
        "    print(42)\n"
        "```\n"
    )
    parsed = parse_reasoning_and_code(raw)
    assert parsed.reasoning == "Sort the array and scan greedily."
    assert parsed.code == "def solve():\n    print(42)"
    assert parsed.raw_text == raw


def test_parse_reasoning_and_code_handles_missing_tags() -> None:
    parsed = parse_reasoning_and_code("```\nprint('hi')\n```")
    assert parsed.reasoning == ""
    assert parsed.code == "print('hi')"
