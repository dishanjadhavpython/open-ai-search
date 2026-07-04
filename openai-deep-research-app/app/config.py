"""
Application configuration.

Settings are loaded from environment variables (optionally supplied via a
`.env` file — see `.env.example`) and validated eagerly so that
misconfiguration fails fast with a clear message instead of surfacing as a
confusing SDK error later on.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from .exceptions import ConfigurationError

# python-dotenv is optional. If it isn't installed, environment variables
# must be exported directly in the shell / process environment instead.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - optional dependency
    pass


# The two deep-research-capable models exposed via the Responses API.
DEFAULT_DEEP_RESEARCH_MODEL = "o3-deep-research"
DEFAULT_FAST_DEEP_RESEARCH_MODEL = "o4-mini-deep-research"

# A lightweight, non-deep-research model used for the clarify/rewrite
# steps of the plan -> refine -> approve workflow (see research_service.py).
DEFAULT_CLARIFIER_MODEL = "gpt-4.1"


@dataclass(frozen=True)
class Settings:
    api_key: str
    default_agent: str = DEFAULT_DEEP_RESEARCH_MODEL
    fast_agent: str = DEFAULT_FAST_DEEP_RESEARCH_MODEL
    clarifier_model: str = DEFAULT_CLARIFIER_MODEL
    poll_interval_seconds: float = 5.0
    poll_timeout_seconds: float = 1800.0  # 30 minutes
    request_timeout_seconds: float = 3600.0  # generous, per OpenAI's own guidance
    output_dir: str = "outputs"

    @staticmethod
    def load() -> "Settings":
        """Build a Settings instance from the current environment.

        Raises:
            ConfigurationError: if required values are missing or malformed.
        """
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ConfigurationError(
                "OPENAI_API_KEY is not set. Export it, or copy .env.example "
                "to .env and fill it in."
            )

        default_agent = (
            os.getenv("OPENAI_DEEP_RESEARCH_MODEL", DEFAULT_DEEP_RESEARCH_MODEL).strip()
            or DEFAULT_DEEP_RESEARCH_MODEL
        )
        fast_agent = (
            os.getenv("OPENAI_FAST_DEEP_RESEARCH_MODEL", DEFAULT_FAST_DEEP_RESEARCH_MODEL).strip()
            or DEFAULT_FAST_DEEP_RESEARCH_MODEL
        )
        clarifier_model = (
            os.getenv("OPENAI_CLARIFIER_MODEL", DEFAULT_CLARIFIER_MODEL).strip()
            or DEFAULT_CLARIFIER_MODEL
        )

        poll_interval = _parse_float_env("POLL_INTERVAL_SECONDS", 5.0)
        poll_timeout = _parse_float_env("POLL_TIMEOUT_SECONDS", 1800.0)
        request_timeout = _parse_float_env("REQUEST_TIMEOUT_SECONDS", 3600.0)

        if poll_interval <= 0:
            raise ConfigurationError("POLL_INTERVAL_SECONDS must be greater than 0.")
        if poll_timeout <= 0:
            raise ConfigurationError("POLL_TIMEOUT_SECONDS must be greater than 0.")
        if request_timeout <= 0:
            raise ConfigurationError("REQUEST_TIMEOUT_SECONDS must be greater than 0.")

        output_dir = os.getenv("OUTPUT_DIR", "outputs").strip() or "outputs"

        return Settings(
            api_key=api_key,
            default_agent=default_agent,
            fast_agent=fast_agent,
            clarifier_model=clarifier_model,
            poll_interval_seconds=poll_interval,
            poll_timeout_seconds=poll_timeout,
            request_timeout_seconds=request_timeout,
            output_dir=output_dir,
        )


def _parse_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number, got {raw!r}.") from exc
