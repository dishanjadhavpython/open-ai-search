"""
OpenAI Deep Research application package.

Modules:
    config           -- environment-driven settings
    exceptions       -- application-specific error types
    models           -- typed data structures (ToolSpec, ResearchResult, ...)
    client           -- thin wrapper around openai.OpenAI (Responses API)
    research_service -- high level Deep Research workflows
    utils            -- filesystem / logging helpers
    cli              -- command line interface

This is a port of an earlier Gemini Interactions API version of this app.
It targets OpenAI's actual Responses API (client.responses.*) with the
o3-deep-research / o4-mini-deep-research models. See README.md for a list
of places where the two providers' APIs genuinely differ and how each was
adapted (rather than faked).
"""

__version__ = "1.0.0"
