"""Small lazy Gemini and JSON validation helpers shared by Member 2 agents."""

from __future__ import annotations

import json
import re
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from autosci.config import Settings, get_settings
from autosci.logger import get_logger

logger = get_logger(__name__)
T = TypeVar("T", bound=BaseModel)


class AgentError(RuntimeError):
    """A safe, user-facing Member 2 workflow error."""


def create_gemini(settings: Settings | None = None) -> Any:
    """Create Gemini on demand using the existing project settings."""
    config = settings or get_settings()
    if not config.google_api_key:
        raise AgentError("GOOGLE_API_KEY is not configured.")
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:
        raise AgentError("langchain-google-genai is not installed.") from exc
    return ChatGoogleGenerativeAI(
        model=config.gemini_model,
        google_api_key=config.google_api_key,
        temperature=config.gemini_temperature,
    )


def _response_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part if isinstance(part, str) else part.get("text", "")
            for part in content if isinstance(part, (str, dict))
        )
    if isinstance(content, dict):
        return json.dumps(content)
    return str(content)


def invoke_json(
    llm: Any,
    system_prompt: str,
    user_prompt: str,
    output_model: type[T],
    *,
    retries: int = 1,
) -> T:
    """Invoke an injected or real LangChain model; retry invalid JSON once."""
    prompt = user_prompt
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            response = llm.invoke([("system", system_prompt), ("human", prompt)])
            text = _response_text(response).strip()
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
            parsed = json.loads(text)
            return output_model.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
            last_error = exc
            if attempt < retries:
                prompt = (
                    user_prompt
                    + "\n\nYour previous response was invalid. Return corrected JSON only."
                )
                continue
            break
        except Exception as exc:
            # Do not echo provider exceptions; they may contain request metadata.
            logger.warning("Gemini request failed (%s).", type(exc).__name__)
            raise AgentError(
                f"Gemini request failed ({type(exc).__name__}); check credentials, quota, and connectivity."
            ) from exc
    raise AgentError(f"Model returned invalid structured output: {type(last_error).__name__}.") from last_error
