"""Custom exceptions for the OpenAI Deep Research application.

Keeping these separate from raw SDK exceptions lets the CLI (and any other
front end built on top of `research_service`) catch a single, predictable
error hierarchy instead of guessing what the underlying SDK might raise.
"""


class DeepResearchAppError(Exception):
    """Base class for all application-specific errors."""


class ConfigurationError(DeepResearchAppError):
    """Raised when required configuration is missing or invalid."""


class ResearchAPIError(DeepResearchAppError):
    """Raised when the OpenAI Responses API returns an error or the
    underlying SDK call fails for any reason (network, auth, bad request),
    or a response ends in a "failed"/"cancelled" terminal state."""


class ResearchTimeoutError(DeepResearchAppError):
    """Raised when polling for a response exceeds the configured timeout
    without reaching a terminal state."""


class PlanningError(DeepResearchAppError):
    """Raised when the plan/refine/approve workflow is used incorrectly,
    e.g. attempting to refine/approve a plan without a valid response id."""
