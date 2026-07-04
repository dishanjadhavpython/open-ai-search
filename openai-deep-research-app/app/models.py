"""Typed data structures used across the application."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# Data-source tool types the Deep Research models require at least one of.
DATA_SOURCE_TOOL_TYPES = {"web_search_preview", "mcp", "file_search"}


@dataclass
class ToolSpec:
    """A single entry for the `tools` parameter of `responses.create`.

    Only the fields relevant to a given `type` need to be set; `to_dict()`
    omits anything left as None.

    Examples:
        ToolSpec(type="web_search_preview")
        ToolSpec(type="code_interpreter", container={"type": "auto", "file_ids": []})
        ToolSpec(
            type="mcp",
            server_label="internal_docs",
            server_url="https://mycompany.com/mcp",
            require_approval="never",   # only for servers you trust
        )
        ToolSpec(type="file_search", vector_store_ids=["vs_abc123"])
    """

    type: str
    container: Optional[Dict[str, Any]] = None          # code_interpreter
    server_label: Optional[str] = None                    # mcp
    server_url: Optional[str] = None                        # mcp
    require_approval: Optional[str] = None                   # mcp: "never" | "always"
    allowed_tools: Optional[List[str]] = None                 # mcp
    headers: Optional[Dict[str, str]] = None                   # mcp (auth)
    vector_store_ids: Optional[List[str]] = None                 # file_search

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {"type": self.type}
        if self.container is not None:
            data["container"] = self.container
        if self.server_label is not None:
            data["server_label"] = self.server_label
        if self.server_url is not None:
            data["server_url"] = self.server_url
        if self.require_approval is not None:
            data["require_approval"] = self.require_approval
        if self.allowed_tools is not None:
            data["allowed_tools"] = self.allowed_tools
        if self.headers is not None:
            data["headers"] = self.headers
        if self.vector_store_ids is not None:
            data["vector_store_ids"] = self.vector_store_ids
        return data


@dataclass
class Citation:
    title: Optional[str]
    url: Optional[str]


@dataclass
class ToolCallTrace:
    """A human-readable summary of one tool invocation the model made
    (web search, code execution, or an MCP call) while producing a report."""

    call_type: str
    detail: str


@dataclass
class ResearchResult:
    response_id: str
    status: str
    text: str = ""
    citations: List[Citation] = field(default_factory=list)
    tool_calls: List[ToolCallTrace] = field(default_factory=list)
    raw_output: List[Any] = field(default_factory=list)
    notes: Optional[str] = None  # e.g. the rewritten brief used by approve_plan
