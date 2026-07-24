"""Thin Bedrock chat wrapper shared by R2 (workout_agent), R5 (ingestion) and,
if ever needed, R3. Kept deliberately small so tests can substitute a fake
"model" object (anything with an `.invoke(list[BaseMessage]) -> AIMessage`
method) without touching real AWS credentials.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

from langchain_aws import ChatBedrock
from langchain_core.messages import HumanMessage, SystemMessage

from agentic_training_app.ai.settings import AISettings, get_settings


class ChatModel(Protocol):
    def invoke(self, messages: list[Any]) -> Any: ...


class LLMOutputParseError(ValueError):
    """Raised when the LLM's response could not be parsed as the expected JSON
    shape, after retries. Callers (R2/R5) should catch this and either repair
    or fail loudly - never silently fabricate a plausible-looking default."""


def get_chat_model(settings: AISettings | None = None) -> ChatBedrock:
    settings = settings or get_settings()
    return ChatBedrock(
        model_id=settings.bedrock_chat_model_id,
        region_name=settings.aws_region,
        model_kwargs={"temperature": settings.bedrock_chat_temperature},
        max_tokens=2048,
    )


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def _extract_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        # Some Bedrock/Anthropic responses return a list of content blocks.
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
            else:
                parts.append(str(block))
        return "".join(parts)
    return str(content)


def call_llm_json(
    model: ChatModel,
    system_prompt: str,
    user_prompt: str,
) -> dict | list:
    """Invokes `model` with a system+human message pair and parses the
    response as JSON. Strips markdown code fences defensively (Bedrock/Claude
    frequently wraps JSON in ```json ... ``` even when told not to).

    Raises `LLMOutputParseError` on any parse failure - callers decide whether
    to retry/repair or propagate."""

    response = model.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )
    text = _extract_text(response).strip()
    cleaned = _FENCE_RE.sub("", text).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMOutputParseError(
            f"LLM response was not valid JSON after fence-stripping: {cleaned[:500]!r}"
        ) from exc
