"""Small OpenAI SDK helpers shared by annotation runners."""

from __future__ import annotations

import os
from typing import Any


def resolve_api_key(env_name: str, *, allow_openai_fallback: bool = False) -> str | None:
    """Resolve a configured key without persisting it in run artefacts."""
    value = os.getenv(env_name)
    if value or not allow_openai_fallback:
        return value
    return os.getenv("OPENAI_API_KEY")


def create_openai_client(api_key: str, *, base_url: str | None = None) -> Any:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency. Run: python -m pip install -r requirements.txt"
        ) from exc
    kwargs: dict[str, Any] = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def usage_to_json(usage: Any) -> Any:
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        return usage.model_dump(mode="json")
    return usage
