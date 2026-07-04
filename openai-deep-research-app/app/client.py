"""
Thin wrapper around `openai.OpenAI` scoped to the Responses API endpoints
used by Deep Research: `responses.create`, `responses.retrieve`, and
`responses.cancel`.

Isolating the raw SDK calls here means the rest of the application (see
`research_service.py`) never touches the `openai` package directly and
only ever sees the application's own exception types.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Optional

from .config import Settings
from .exceptions import ResearchAPIError, ResearchTimeoutError

logger = logging.getLogger(__name__)

try:
    from openai import OpenAI
except ImportError as exc:  # pragma: no cover - surfaced clearly at runtime
    raise ImportError(
        "The 'openai' package is required for this application. "
        "Install it with: pip install openai"
    ) from exc


_ACTIVE_STATUSES = {"queued", "in_progress"}
_FAILURE_STATUSES = {"failed", "cancelled"}


class OpenAIResponsesClient:
    """Wraps `client.responses.create/.retrieve/.cancel` with error
    translation and a blocking polling helper for background tasks."""

    def __init__(self, settings: Settings):
        self._settings = settings
        # Deep research tasks can run long; give the HTTP client a generous
        # timeout even though we default to background=True everywhere.
        self._client = OpenAI(api_key=settings.api_key, timeout=settings.request_timeout_seconds)

    # ------------------------------------------------------------------
    # Low level calls
    # ------------------------------------------------------------------
    def create_response(self, **kwargs: Any):
        try:
            return self._client.responses.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 - translate any SDK error
            raise ResearchAPIError(f"Failed to create response: {exc}") from exc

    def retrieve_response(
        self,
        response_id: str,
        *,
        stream: bool = False,
        starting_after: Optional[int] = None,
    ):
        kwargs: dict = {}
        if stream:
            kwargs["stream"] = True
        if starting_after is not None:
            kwargs["starting_after"] = starting_after
        try:
            return self._client.responses.retrieve(response_id, **kwargs)
        except Exception as exc:  # noqa: BLE001
            raise ResearchAPIError(
                f"Failed to fetch response '{response_id}': {exc}"
            ) from exc

    def cancel_response(self, response_id: str):
        try:
            return self._client.responses.cancel(response_id)
        except Exception as exc:  # noqa: BLE001
            raise ResearchAPIError(
                f"Failed to cancel response '{response_id}': {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Polling helper for background workflows
    # ------------------------------------------------------------------
    def wait_until_complete(self, response_id: str):
        """Poll a background response until it reaches a terminal state.

        Terminal states per the Responses API: completed, failed,
        cancelled, incomplete. "incomplete" is returned rather than raised,
        since it can still carry a usable partial report.

        Raises:
            ResearchAPIError: if the response ends with status "failed"/"cancelled".
            ResearchTimeoutError: if the configured poll_timeout is exceeded.
        """
        deadline = time.monotonic() + self._settings.poll_timeout_seconds

        while True:
            response = self.retrieve_response(response_id)
            status = getattr(response, "status", None)

            if status == "completed":
                return response
            if status in _FAILURE_STATUSES:
                error = getattr(response, "error", "Unknown error")
                raise ResearchAPIError(f"Response '{response_id}' ended with status={status}: {error}")
            if status == "incomplete":
                logger.warning(
                    "Response '%s' finished incomplete; returning partial output.", response_id
                )
                return response
            if status not in _ACTIVE_STATUSES:
                # Unrecognized status - return rather than loop forever.
                logger.warning(
                    "Response '%s' has unexpected status=%s; returning as-is.", response_id, status
                )
                return response

            if time.monotonic() >= deadline:
                raise ResearchTimeoutError(
                    f"Response '{response_id}' did not reach a terminal state within "
                    f"{self._settings.poll_timeout_seconds:.0f} seconds."
                )

            logger.debug(
                "Response %s status=%s; polling again in %.1fs",
                response_id,
                status,
                self._settings.poll_interval_seconds,
            )
            time.sleep(self._settings.poll_interval_seconds)
