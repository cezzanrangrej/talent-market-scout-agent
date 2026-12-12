"""CLI runner for the Talent Market Scout Agent."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from src.analytics import normalize_currency_code
from src.graph import build_graph
from src.nodes import get_user_preferences, save_user_preferences

_DEFAULT_CLI_STORE = InMemoryStore()


def run_scout(
    query: str,
    mock_mode: bool = False,
    thread_id: str | None = None,
    user_id: str = "default",
    preferred_currency: str | None = None,
    store: BaseStore | None = None,
    clarification_provider: Any = None,
    console: Console | None = None,
) -> dict[str, Any]:
    """Execute the Talent Market Scout LangGraph pipeline, handling clarify interrupts."""
    load_dotenv()
    console = console or Console()
    active_store = store if store is not None else _DEFAULT_CLI_STORE
    if preferred_currency:
        norm_cur = normalize_currency_code(preferred_currency)
        if norm_cur:
            prefs = get_user_preferences(active_store, user_id)
            prefs.preferred_currency = norm_cur
            save_user_preferences(active_store, user_id, prefs)

    graph = build_graph(store=active_store)
    tid = thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": tid, "user_id": user_id or "default"}}

    initial_state: dict[str, Any] = {
        "raw_query": query,
        "clarification_attempts": 0,
        "mock_mode": mock_mode,
        "trace": [],
    }

    result = graph.invoke(initial_state, config=config)

    # Handle LangGraph human-in-the-loop clarification interrupts if triggered
    while result.get("__interrupt__"):
        interrupt_items = result["__interrupt__"]
        payload = interrupt_items[0].value if interrupt_items else {}
        question = (
            payload.get("question")
            if isinstance(payload, dict)
            else str(payload or "Please clarify your target job title:")
        )
        if clarification_provider is not None:
            answer = clarification_provider(question)
        else:
            console.print(Panel(question, title="Clarification Needed", border_style="yellow"))
            answer = console.input("[bold cyan]Your clarification:[/bold cyan] ").strip()

        result = graph.invoke(Command(resume=answer), config=config)

    return result


def save_outputs(result: dict[str, Any], save_prefix: str | Path) -> tuple[Path, Path]:
    """Write brief JSON and Markdown artifacts to `<save_prefix>.json` and `<save_prefix>.md`."""
    prefix = Path(save_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = prefix.with_suffix(".json")
    md_path = prefix.with_suffix(".md")

    json_payload = result.get("brief_json") or {}
    md_payload = result.get("brief_markdown") or ""

    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    md_path.write_text(md_payload, encoding="utf-8")
    return json_path, md_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Talent Market Scout — LangGraph + Adzuna Market Intelligence CLI",
    )
    parser.add_argument(
        "-q",
        "--query",
        type=str,
        default=None,
        help="Natural-language talent market query (e.g., 'Senior ML Engineer in Austin, TX').",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run in offline mock mode without calling live OpenAI or Adzuna APIs.",
    )
    parser.add_argument(
        "--thread-id",
        type=str,
        default=None,
        help="Optional LangGraph thread ID for InMemorySaver checkpointing.",
    )
    parser.add_argument(
        "--user-id",
        type=str,
        default="default",
        help="User namespace ID for LangGraph Store preference memory.",
    )
    parser.add_argument(
        "--currency",
        type=str,
        default=None,
        help="Optional preferred display currency (e.g., USD, INR, GBP, EUR) saved in Store.",
    )
    parser.add_argument(
        "--save-prefix",
        type=str,
        default=None,
        help="Optional output path prefix to save .json and .md brief files.",
    )
    parser.add_argument(
        "--show-trace",
        action="store_true",
        help="Print execution trace steps after the report.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    console = Console()

    query = args.query
    if not query:
        console.print(
            Panel(
                "Enter a role + optional location/country/work-mode to benchmark.\n"
                "Example: [italic]Senior Machine Learning Engineer in Austin, TX[/italic]",
                title="Talent Market Scout",
                border_style="blue",
            )
        )
        query = console.input("[bold green]Research query:[/bold green] ").strip()
        if not query:
            console.print("[red]No query provided. Exiting.[/red]")
            return 1

    mode_label = "MOCK (offline)" if args.mock else "LIVE (Adzuna + OpenAI/fallback)"
    console.print(f"[dim]Running Talent Market Scout [{mode_label}]...[/dim]")

    result = run_scout(
        query=query,
        mock_mode=args.mock,
        thread_id=args.thread_id,
        user_id=args.user_id,
        preferred_currency=args.currency,
        console=console,
    )

    md_text = result.get("brief_markdown") or "No report generated."
    console.print()
    console.print(Markdown(md_text))

    if args.show_trace:
        trace_lines = result.get("trace") or []
        console.print(
            Panel(
                "\n".join(f"- {step}" for step in trace_lines),
                title="Execution Trace",
                border_style="dim",
            )
        )

    if args.save_prefix:
        json_path, md_path = save_outputs(result, args.save_prefix)
        console.print(
            f"[green]Saved outputs:[/green] {json_path} and {md_path}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
