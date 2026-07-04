"""Command line interface for the OpenAI Deep Research application.

Examples:
    python main.py research "Research the economic impact of semaglutide."
    python main.py research "AI chip market trends" --with-mcp --mcp-url https://mycompany.com/mcp --mcp-label internal_docs --mcp-require-approval never
    python main.py stream "AI chip market trends" --save outputs/report.md
    python main.py plan "Research Google TPUs vs competitor hardware."
    python main.py refine <response_id> "Add a section comparing power efficiency."
    python main.py approve <response_id> --save outputs/final_report.md
    python main.py cancel <response_id>
"""
from __future__ import annotations

import argparse
import logging
import sys
from typing import List, Optional

from .client import OpenAIResponsesClient
from .config import Settings
from .exceptions import DeepResearchAppError
from .models import ToolSpec
from .research_service import DeepResearchService
from .utils import configure_logging, ensure_output_dir

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deep-research",
        description="CLI for OpenAI's Deep Research Responses API.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_tool_flags(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--web-only",
            action="store_true",
            help="Use only web_search_preview (default: web search + code interpreter).",
        )
        sub.add_argument(
            "--with-mcp", action="store_true", help="Add a remote MCP server as a tool."
        )
        sub.add_argument("--mcp-url", default=None, help="MCP server URL (requires --with-mcp).")
        sub.add_argument("--mcp-label", default="mcp_server", help="Label for the MCP server.")
        sub.add_argument(
            "--mcp-require-approval",
            choices=["never", "always"],
            default=None,
            help=(
                "MCP approval mode. Leaving this unset means the API requires manual "
                "approval per call, which this CLI cannot satisfy automatically — only "
                "use 'never' with servers you trust."
            ),
        )
        sub.add_argument(
            "--vector-store",
            action="append",
            default=None,
            metavar="VECTOR_STORE_ID",
            help="Add a file_search tool over this vector store (repeatable).",
        )
        sub.add_argument(
            "--max-tool-calls", type=int, default=None, help="Cap the number of tool calls made."
        )

    research = subparsers.add_parser("research", help="Run a one-shot research task.")
    research.add_argument("query", help="Research question / prompt.")
    research.add_argument("--agent", default=None, help="Override the deep research model.")
    research.add_argument("--save", default=None, help="Path to save the report as markdown.")
    add_tool_flags(research)

    stream = subparsers.add_parser("stream", help="Run a research task with live streaming output.")
    stream.add_argument("query", help="Research question / prompt.")
    stream.add_argument("--agent", default=None, help="Override the deep research model.")
    stream.add_argument("--save", default=None, help="Path to save the final report as markdown.")
    add_tool_flags(stream)

    plan = subparsers.add_parser("plan", help="Ask a lightweight model to clarify the request.")
    plan.add_argument("query", help="Initial research goal.")
    plan.add_argument("--agent", default=None, help="Override the clarifier model.")

    refine = subparsers.add_parser("refine", help="Continue the clarification conversation.")
    refine.add_argument("response_id", help="Response ID returned by `plan` or a previous `refine`.")
    refine.add_argument("feedback", help="Additional detail / answers to the clarifying questions.")
    refine.add_argument("--agent", default=None, help="Override the clarifier model.")

    approve = subparsers.add_parser(
        "approve", help="Rewrite the conversation into a brief and run the research."
    )
    approve.add_argument("response_id", help="Response ID returned by `plan` or `refine`.")
    approve.add_argument("--clarifier-agent", default=None, help="Override the clarifier/rewriter model.")
    approve.add_argument("--agent", default=None, help="Override the deep research model.")
    approve.add_argument("--save", default=None, help="Path to save the report as markdown.")
    add_tool_flags(approve)

    cancel = subparsers.add_parser("cancel", help="Cancel an in-flight background response.")
    cancel.add_argument("response_id", help="Response ID to cancel.")

    return parser


def _tools_from_args(args: argparse.Namespace) -> Optional[List[ToolSpec]]:
    if getattr(args, "web_only", False):
        return [ToolSpec(type="web_search_preview")]

    tools: List[ToolSpec] = []
    if getattr(args, "with_mcp", False):
        if not args.mcp_url:
            raise DeepResearchAppError("--with-mcp requires --mcp-url.")
        tools.append(
            ToolSpec(
                type="mcp",
                server_label=args.mcp_label,
                server_url=args.mcp_url,
                require_approval=args.mcp_require_approval,
            )
        )
    if getattr(args, "vector_store", None):
        tools.append(ToolSpec(type="file_search", vector_store_ids=args.vector_store))

    if not tools:
        return None  # let the service apply its defaults (web search + code interpreter)

    # Preserve the useful defaults alongside any explicitly added tools.
    tools = [ToolSpec(type="web_search_preview"), ToolSpec(type="code_interpreter",
              container={"type": "auto", "file_ids": []})] + tools
    return tools


def _print_citations(result) -> None:
    if result.citations:
        print(f"\nSources ({len(result.citations)}):")
        for c in result.citations:
            label = c.title or c.url
            print(f"  - {label} ({c.url})" if c.title else f"  - {c.url}")


def _print_tool_calls(result) -> None:
    if result.tool_calls:
        print(f"\nTool calls made ({len(result.tool_calls)}):")
        for t in result.tool_calls:
            print(f"  - {t.detail}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    configure_logging(logging.DEBUG if args.verbose else logging.INFO)

    try:
        settings = Settings.load()
    except DeepResearchAppError as exc:
        logger.error(str(exc))
        return 1

    ensure_output_dir(settings.output_dir)
    client = OpenAIResponsesClient(settings)
    service = DeepResearchService(client, settings)

    try:
        if args.command == "research":
            result = service.run_research(
                args.query,
                agent=args.agent,
                tools=_tools_from_args(args),
                max_tool_calls=args.max_tool_calls,
                save_to=args.save,
            )
            print(result.text)
            _print_citations(result)
            _print_tool_calls(result)

        elif args.command == "stream":
            result = service.stream_research(
                args.query,
                agent=args.agent,
                tools=_tools_from_args(args),
                max_tool_calls=args.max_tool_calls,
                on_text=lambda t: print(t, end="", flush=True),
                on_tool_event=lambda e: print(f"\n[{e}]", flush=True),
                save_to=args.save,
            )
            print("\n\n--- done ---")
            print(f"Response ID: {result.response_id} (status: {result.status})")
            _print_citations(result)
            _print_tool_calls(result)

        elif args.command == "plan":
            result = service.start_plan(args.query, agent=args.agent)
            print(result.text)
            print(f"\nResponse ID (pass to `refine` or `approve`): {result.response_id}")

        elif args.command == "refine":
            result = service.refine_plan(args.response_id, args.feedback, agent=args.agent)
            print(result.text)
            print(f"\nResponse ID (pass to `refine` or `approve`): {result.response_id}")

        elif args.command == "approve":
            result = service.approve_plan(
                args.response_id,
                clarifier_agent=args.clarifier_agent,
                research_agent=args.agent,
                tools=_tools_from_args(args),
                max_tool_calls=args.max_tool_calls,
                save_to=args.save,
            )
            if result.notes:
                print(f"[research brief used]\n{result.notes}\n")
            print(result.text)
            _print_citations(result)
            _print_tool_calls(result)

        elif args.command == "cancel":
            response = service.cancel(args.response_id)
            print(f"Status: {getattr(response, 'status', 'unknown')}")

        else:  # pragma: no cover - argparse enforces a valid subcommand
            parser.print_help()
            return 1

    except DeepResearchAppError as exc:
        logger.error(str(exc))
        return 1
    except ValueError as exc:
        logger.error("Invalid input: %s", exc)
        return 2
    except KeyboardInterrupt:
        logger.warning("Interrupted by user.")
        return 130

    return 0


if __name__ == "__main__":
    sys.exit(main())
