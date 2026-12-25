"""Command-line interface for aid-toolkit (multi-model router & prompt/tool guard)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from aid_toolkit import __version__
from aid_toolkit.guard import evaluate_agent_request
from aid_toolkit.router import route_request


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="aid-cli",
        description="AI Developer Toolkit: Multi-Model Router & Prompt/Tool Policy Guard",
    )
    parser.add_argument("--version", action="version", version=f"aid-cli {__version__}")

    sub = parser.add_subparsers(dest="command")

    rt_p = sub.add_parser("route", help="Route an LLM request by tokens, tier, and SLA")
    rt_p.add_argument("--input-tokens", type=int, default=8000)
    rt_p.add_argument("--output-tokens", type=int, default=600)
    rt_p.add_argument("--min-tier", default="fast")

    gd_p = sub.add_parser("guard", help="Evaluate prompt & tool call against security policy")
    gd_p.add_argument("--prompt", default="Summarize architecture notes for alice@example.com")
    gd_p.add_argument("--tool", action="append", default=[])

    args = parser.parse_args(argv)
    if args.command == "route":
        result = route_request(args.input_tokens, args.output_tokens, min_tier=args.min_tier)
    elif args.command == "guard":
        result = evaluate_agent_request(args.prompt, requested_tools=args.tool)
    else:
        parser.print_help()
        return 0

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
