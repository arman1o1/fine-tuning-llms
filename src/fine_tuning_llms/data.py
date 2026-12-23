"""Pure-Python CodeForces-CoTS dataset formatting and response parsing."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

SYSTEM_PROMPT = """You are an expert competitive programmer. When given a problem, provide:
1. Your reasoning and approach
2. A complete Python solution

Always think step-by-step before writing code."""

DEFAULT_TEST_PROMPT = """You are given an array of n integers.
Find the maximum sum of any contiguous subarray.

Input: First line contains n. Second line contains n integers.
Output: Print the maximum subarray sum.

Example:
Input:
9
-2 1 -3 4 -1 2 1 -5 4
Output:
6

Constraints: 1 <= n <= 10^5, -10^4 <= a[i] <= 10^4"""

ChatMessage = dict[str, str]

_THINK_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_PYTHON_FENCE_PATTERN = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_GENERIC_FENCE_PATTERN = re.compile(r"```\s*\n(.*?)```", re.DOTALL)


@runtime_checkable
class TokenizerLike(Protocol):
    """Minimal tokenizer protocol for chat-template formatting."""

    def apply_chat_template(
        self,
        conversation: list[ChatMessage],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str: ...


@dataclass(frozen=True)
class ParsedSolution:
    """Structured output parsed from a model's chain-of-thought response."""

    reasoning: str
    code: str
    raw_text: str


def format_examples_field(examples: Any) -> str:
    """Render CodeForces examples cleanly whether stored as text, dict, or list of dicts."""
    if examples is None:
        return ""
    if isinstance(examples, str):
        return examples.strip()
    if isinstance(examples, Mapping):
        inp = str(examples.get("input", "")).strip()
        out = str(examples.get("output", "")).strip()
        parts: list[str] = []
        if inp:
            parts.append(f"Input:\n{inp}")
        if out:
            parts.append(f"Output:\n{out}")
        return "\n".join(parts) if parts else str(examples).strip()
    if isinstance(examples, Sequence) and not isinstance(examples, (str, bytes, bytearray)):
        rendered_items: list[str] = []
        for idx, item in enumerate(examples, start=1):
            if isinstance(item, Mapping):
                block = format_examples_field(item)
                if block:
                    rendered_items.append(f"Example {idx}:\n{block}")
            else:
                text = str(item).strip()
                if text:
                    rendered_items.append(text)
        return "\n\n".join(rendered_items)
    return str(examples).strip()


def format_problem_prompt(example: Mapping[str, Any]) -> str:
    """Combine raw CodeForces problem fields into a structured Markdown prompt."""
    problem_parts: list[str] = []

    title = example.get("title")
    if isinstance(title, str) and title.strip():
        problem_parts.append(f"# {title.strip()}")

    description = example.get("description")
    if isinstance(description, str) and description.strip():
        problem_parts.append(description.strip())

    input_format = example.get("input_format")
    if isinstance(input_format, str) and input_format.strip():
        problem_parts.append(f"**Input:**\n{input_format.strip()}")

    output_format = example.get("output_format")
    if isinstance(output_format, str) and output_format.strip():
        problem_parts.append(f"**Output:**\n{output_format.strip()}")

    rendered_examples = format_examples_field(example.get("examples"))
    if rendered_examples:
        problem_parts.append(f"**Examples:**\n{rendered_examples}")

    return "\n\n".join(problem_parts)


def build_chat_messages(
    example: Mapping[str, Any],
    system_prompt: str = SYSTEM_PROMPT,
) -> list[ChatMessage]:
    """Convert a dataset record into validated role/content chat messages."""
    raw_messages = example.get("messages")
    if (
        isinstance(raw_messages, Sequence)
        and not isinstance(raw_messages, (str, bytes, bytearray))
        and len(raw_messages) > 0
    ):
        normalized: list[ChatMessage] = []
        for msg in raw_messages:
            if not isinstance(msg, Mapping):
                raise ValueError(f"Expected dict message entry, got {type(msg).__name__}.")
            raw_role = msg.get("role")
            raw_content = msg.get("content")
            role = "" if raw_role is None else str(raw_role).strip()
            content = "" if raw_content is None else str(raw_content)
            if not role:
                raise ValueError("Message entry is missing a non-empty 'role'.")
            normalized.append({"role": role, "content": content})

        if normalized[0]["role"] != "system":
            normalized = [{"role": "system", "content": system_prompt}, *normalized]
        return normalized

    problem_text = format_problem_prompt(example)
    solution = example.get("generation") or example.get("solution") or ""
    if not isinstance(solution, str):
        solution = str(solution)

    if not problem_text and not solution.strip():
        raise ValueError(
            "Dataset example must contain non-empty 'messages' or problem/solution fields."
        )

    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"Solve this competitive programming problem:\n\n{problem_text}",
        },
        {"role": "assistant", "content": solution},
    ]


def render_chat_fallback(
    messages: Sequence[ChatMessage],
    *,
    add_generation_prompt: bool = False,
) -> str:
    """Render messages in ChatML format when a tokenizer has no chat_template."""
    chunks = [f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>" for msg in messages]
    if add_generation_prompt:
        chunks.append("<|im_start|>assistant\n")
    return "\n".join(chunks)


def format_example(
    example: Mapping[str, Any],
    tokenizer: TokenizerLike | None = None,
    *,
    system_prompt: str = SYSTEM_PROMPT,
) -> dict[str, str]:
    """Format a dataset example into a single chat-rendered training text field."""
    messages = build_chat_messages(example, system_prompt=system_prompt)
    text = apply_chat_template_safe(messages, tokenizer=tokenizer, add_generation_prompt=False)
    return {"text": text}


def apply_chat_template_safe(
    messages: list[ChatMessage],
    *,
    tokenizer: TokenizerLike | None = None,
    add_generation_prompt: bool = False,
) -> str:
    """Apply a tokenizer's chat template, falling back cleanly if unavailable."""
    if tokenizer is not None:
        has_template = getattr(tokenizer, "chat_template", None)
        if has_template or not hasattr(tokenizer, "chat_template"):
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
            if isinstance(rendered, str):
                return rendered
    return render_chat_fallback(messages, add_generation_prompt=add_generation_prompt)


def parse_reasoning_and_code(text: str) -> ParsedSolution:
    """Extract optional <think> reasoning and Python code block from model output."""
    think_match = _THINK_PATTERN.search(text)
    reasoning = think_match.group(1).strip() if think_match else ""

    code_matches = _PYTHON_FENCE_PATTERN.findall(text)
    if not code_matches:
        code_matches = _GENERIC_FENCE_PATTERN.findall(text)
    code = code_matches[-1].strip() if code_matches else ""

    return ParsedSolution(reasoning=reasoning, code=code, raw_text=text)
