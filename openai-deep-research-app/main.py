#!/usr/bin/env python3
"""
Entry point for the OpenAI Deep Research application.

Usage:
    python main.py research "Research the economic impact of semaglutide."
    python main.py stream "AI chip market trends" --save outputs/report.md
    python main.py plan "Research Google TPUs vs competitor hardware."
    python main.py refine <response_id> "Add a section on power efficiency."
    python main.py approve <response_id> --save outputs/report.md
    python main.py cancel <response_id>

Run `python main.py --help` or `python main.py <command> --help` for details.
"""
from app.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
