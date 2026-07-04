"""
High level Deep Research workflows built on top of `OpenAIResponsesClient`.

OpenAI's Responses API does not have a `collaborative_planning` flag the
way some other providers' research APIs do. Instead, OpenAI's own guidance
recommends a manual three-step pattern: use a small model to clarify the
request, use a small model to rewrite it into a tight research brief, then
hand that brief to a deep-research model. `start_plan` / `refine_plan` /
`approve_plan` below implement exactly that pattern, chained together with
`previous_response_id` (the Responses API's equivalent of a conversation
thread), so the CLI can expose the same plan -> refine -> approve shape
as before without pretending OpenAI has a feature it doesn't.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

from .client import OpenAIResponsesClient
from .config import Settings
from .exceptions import PlanningError, ResearchAPIError
from .models import DATA_SOURCE_TOOL_TYPES, Citation, ResearchResult, ToolCallTrace, ToolSpec
from .utils import ensure_output_dir, save_text

logger = logging.getLogger(__name__)


DEFAULT_RESEARCH_SYSTEM_PROMPT = (
    "You are a professional researcher producing a thorough, well-structured, "
    "data-backed report. Prioritize reliable, up-to-date sources, include "
    "inline citations, and note where a chart or table would help the reader "
    "without fabricating numbers you cannot source."
)

CLARIFY_SYSTEM_PROMPT = (
    "You are helping a user scope a deep research task before it runs. Ask "
    "concise, specific clarifying questions about scope, time frame, "
    "geography, technical depth, and any sources that must be included. If "
    "the request is already well-scoped, say so briefly instead of inventing "
    "unnecessary questions."
)

REWRITE_INSTRUCTION = (
    "Based on this entire conversation, write a single self-contained "
    "research brief for a deep research agent. Include the scope, any "
    "constraints or preferences that were mentioned, and the desired output "
    "structure. Return only the brief, with no preamble or commentary."
)


def _default_tools() -> List[Dict[str, Any]]:
    """OpenAI's own examples pair web search with code interpreter by
    default; that combination is used here unless the caller overrides it."""
    return [
        {"type": "web_search_preview"},
        {"type": "code_interpreter", "container": {"type": "auto", "file_ids": []}},
    ]


def _validate_tools(tool_dicts: List[Dict[str, Any]]) -> None:
    if not any(t.get("type") in DATA_SOURCE_TOOL_TYPES for t in tool_dicts):
        raise ValueError(
            "Deep research requires at least one data-source tool: "
            "web_search_preview, mcp, or file_search."
        )


def _build_input(system_prompt: str, user_query: str) -> List[Dict[str, Any]]:
    return [
        {"role": "developer", "content": [{"type": "input_text", "text": system_prompt}]},
        {"role": "user", "content": [{"type": "input_text", "text": user_query}]},
    ]


def _summarize_tool_call(item: Any) -> str:
    item_type = getattr(item, "type", "") or ""
    if item_type == "web_search_call":
        action = getattr(item, "action", None)
        query = getattr(action, "query", None) if action is not None else None
        return f"web search: {query}" if query else "web search"
    if item_type == "code_interpreter_call":
        return "code interpreter execution"
    if item_type == "mcp_call":
        name = getattr(item, "name", None) or getattr(item, "server_label", None)
        return f"MCP call: {name}" if name else "MCP call"
    return item_type or "tool call"


class DeepResearchService:
    def __init__(self, client: OpenAIResponsesClient, settings: Settings):
        self._client = client
        self._settings = settings
        ensure_output_dir(self._settings.output_dir)

    # ------------------------------------------------------------------
    # One-shot research
    # ------------------------------------------------------------------
    def run_research(
        self,
        query: str,
        *,
        agent: Optional[str] = None,
        tools: Optional[List[ToolSpec]] = None,
        max_tool_calls: Optional[int] = None,
        background: bool = True,
        system_prompt: Optional[str] = None,
        save_to: Optional[str] = None,
    ) -> ResearchResult:
        """Run a research task from start to finish and block until done."""
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string.")

        agent = agent or self._settings.default_agent
        tool_dicts = [t.to_dict() for t in tools] if tools else _default_tools()
        _validate_tools(tool_dicts)

        kwargs: Dict[str, Any] = dict(
            model=agent,
            input=_build_input(system_prompt or DEFAULT_RESEARCH_SYSTEM_PROMPT, query),
            reasoning={"summary": "auto"},
            tools=tool_dicts,
            background=background,
        )
        if max_tool_calls is not None:
            kwargs["max_tool_calls"] = max_tool_calls

        response = self._client.create_response(**kwargs)
        if background:
            response = self._client.wait_until_complete(response.id)
        return self._parse_result(response, save_to=save_to)

    def cancel(self, response_id: str):
        """Cancel an in-flight background response."""
        return self._client.cancel_response(response_id)

    # ------------------------------------------------------------------
    # Plan -> refine -> approve (clarify / rewrite / research pattern)
    # ------------------------------------------------------------------
    def start_plan(self, query: str, *, agent: Optional[str] = None) -> ResearchResult:
        """Ask a lightweight model to clarify the research request."""
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string.")

        agent = agent or self._settings.clarifier_model
        response = self._client.create_response(
            model=agent,
            input=_build_input(CLARIFY_SYSTEM_PROMPT, query),
            background=False,
        )
        return self._parse_result(response)

    def refine_plan(
        self,
        previous_response_id: str,
        feedback: str,
        *,
        agent: Optional[str] = None,
    ) -> ResearchResult:
        """Continue the clarification conversation with more detail."""
        if not previous_response_id:
            raise PlanningError("previous_response_id is required to refine a plan.")
        if not feedback or not feedback.strip():
            raise ValueError("feedback must be a non-empty string.")

        agent = agent or self._settings.clarifier_model
        response = self._client.create_response(
            model=agent,
            previous_response_id=previous_response_id,
            input=[{"role": "user", "content": [{"type": "input_text", "text": feedback}]}],
            background=False,
        )
        return self._parse_result(response)

    def approve_plan(
        self,
        previous_response_id: str,
        *,
        clarifier_agent: Optional[str] = None,
        research_agent: Optional[str] = None,
        tools: Optional[List[ToolSpec]] = None,
        max_tool_calls: Optional[int] = None,
        save_to: Optional[str] = None,
    ) -> ResearchResult:
        """Rewrite the clarification thread into a research brief, then run it.

        This is the "approve" step: it turns the plan/refine conversation
        into a single self-contained brief (the rewrite step OpenAI's own
        docs recommend) and immediately runs that brief through the deep
        research model.
        """
        if not previous_response_id:
            raise PlanningError("previous_response_id is required to approve a plan.")

        clarifier_agent = clarifier_agent or self._settings.clarifier_model
        rewrite_response = self._client.create_response(
            model=clarifier_agent,
            previous_response_id=previous_response_id,
            input=[{"role": "user", "content": [{"type": "input_text", "text": REWRITE_INSTRUCTION}]}],
            background=False,
        )
        brief = (getattr(rewrite_response, "output_text", None) or "").strip()
        if not brief:
            raise PlanningError("Could not produce a research brief from the plan conversation.")

        result = self.run_research(
            brief,
            agent=research_agent,
            tools=tools,
            max_tool_calls=max_tool_calls,
            save_to=save_to,
        )
        result.notes = brief
        return result

    # ------------------------------------------------------------------
    # Real-time streaming (with automatic reconnect)
    # ------------------------------------------------------------------
    def stream_research(
        self,
        query: str,
        *,
        agent: Optional[str] = None,
        tools: Optional[List[ToolSpec]] = None,
        max_tool_calls: Optional[int] = None,
        on_text: Optional[Callable[[str], None]] = None,
        on_tool_event: Optional[Callable[[str], None]] = None,
        save_to: Optional[str] = None,
    ) -> ResearchResult:
        """Stream a research task, invoking callbacks as events arrive.

        Automatically reconnects (using the event `sequence_number` as a
        cursor passed via `starting_after`) if the stream drops before the
        response reaches a terminal state. Regardless of how streaming
        ends, the final result is built from one authoritative `retrieve`
        call rather than trusting the stream's own view of "done" — this
        also gives the streaming path the same citations/tool-call detail
        as the non-streaming path.
        """
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string.")

        agent = agent or self._settings.default_agent
        tool_dicts = [t.to_dict() for t in tools] if tools else _default_tools()
        _validate_tools(tool_dicts)

        kwargs: Dict[str, Any] = dict(
            model=agent,
            input=_build_input(DEFAULT_RESEARCH_SYSTEM_PROMPT, query),
            reasoning={"summary": "auto"},
            tools=tool_dicts,
            background=True,
            stream=True,
        )
        if max_tool_calls is not None:
            kwargs["max_tool_calls"] = max_tool_calls

        state: Dict[str, Any] = {
            "response_id": None,
            "cursor": None,
            "is_complete": False,
            "text_parts": [],
        }

        def handle_event(event: Any) -> None:
            event_type = getattr(event, "type", None)

            seq = getattr(event, "sequence_number", None)
            if seq is not None:
                state["cursor"] = seq

            if event_type in ("response.created", "response.queued", "response.in_progress"):
                resp_obj = getattr(event, "response", None)
                rid = getattr(resp_obj, "id", None) if resp_obj is not None else None
                if rid:
                    state["response_id"] = rid

            elif event_type == "response.output_text.delta":
                delta = getattr(event, "delta", "") or ""
                state["text_parts"].append(delta)
                if on_text:
                    on_text(delta)

            elif event_type in (
                "response.web_search_call.in_progress",
                "response.web_search_call.completed",
                "response.code_interpreter_call.in_progress",
                "response.code_interpreter_call.completed",
                "response.mcp_call.in_progress",
                "response.mcp_call.completed",
            ):
                if on_tool_event:
                    on_tool_event(event_type)

            elif event_type == "response.completed":
                state["is_complete"] = True

            elif event_type in ("response.failed", "response.incomplete"):
                state["is_complete"] = True

            elif event_type == "error":
                state["is_complete"] = True
                raise ResearchAPIError(f"Streaming error: {getattr(event, 'error', 'unknown error')}")

        stream = self._client.create_response(**kwargs)
        for event in stream:
            handle_event(event)

        # Reconnect loop: resume from the last sequence_number if the
        # connection dropped before the response reached a terminal state.
        while not state["is_complete"] and state["response_id"]:
            status_obj = self._client.retrieve_response(state["response_id"])
            if getattr(status_obj, "status", None) not in ("queued", "in_progress"):
                break
            reconnect_stream = self._client.retrieve_response(
                state["response_id"], stream=True, starting_after=state["cursor"]
            )
            for event in reconnect_stream:
                handle_event(event)

        # Always finish with one authoritative retrieve for the final
        # status, text, citations, and tool-call trace.
        if state["response_id"]:
            try:
                final_response = self._client.retrieve_response(state["response_id"])
                result = self._parse_result(final_response, save_to=save_to)
                if not result.text:
                    result.text = "".join(state["text_parts"])
                    if save_to:
                        save_text(result.text, save_to)
                return result
            except ResearchAPIError:
                logger.warning("Could not fetch final response state; returning streamed text only.")

        text = "".join(state["text_parts"])
        result = ResearchResult(response_id=state["response_id"] or "unknown", status="unknown", text=text)
        if save_to:
            save_text(text, save_to)
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _parse_result(self, response: Any, *, save_to: Optional[str] = None) -> ResearchResult:
        text = getattr(response, "output_text", None) or ""
        citations: List[Citation] = []
        tool_calls: List[ToolCallTrace] = []
        outputs = getattr(response, "output", None) or []

        for item in outputs:
            item_type = getattr(item, "type", None)
            if item_type in ("web_search_call", "code_interpreter_call", "mcp_call"):
                tool_calls.append(ToolCallTrace(call_type=item_type, detail=_summarize_tool_call(item)))
            elif item_type == "message":
                for part in getattr(item, "content", None) or []:
                    for annotation in getattr(part, "annotations", None) or []:
                        url = getattr(annotation, "url", None)
                        if url:
                            citations.append(Citation(title=getattr(annotation, "title", None), url=url))

        status = str(getattr(response, "status", "completed"))
        result = ResearchResult(
            response_id=getattr(response, "id", "unknown"),
            status=status,
            text=text,
            citations=citations,
            tool_calls=tool_calls,
            raw_output=list(outputs),
        )
        if save_to:
            save_text(text, save_to)
        return result
