"""CLI entry point for MonarchAgents."""

from __future__ import annotations

import argparse
import sys
import threading
import webbrowser

import uvicorn
from dotenv import load_dotenv

from .desktop import launch_desktop
from .storage import DEFAULT_DB_PATH
from .web import create_app


def main(argv: list[str] | None = None) -> int:
    """Run the MonarchAgents CLI."""
    load_dotenv()
    parser = argparse.ArgumentParser(
        prog="monarchagents",
        description="MonarchAgents — you are the monarch, they are the agents.",
    )
    sub = parser.add_subparsers(dest="command")
    serve_p = sub.add_parser("serve", help="Start the local Web UI and FastAPI server")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)
    serve_p.add_argument("--db", default=str(DEFAULT_DB_PATH))
    serve_p.add_argument(
        "--no-open", action="store_true", help="Do not open browser automatically"
    )

    desk_p = sub.add_parser("desktop", help="Launch the MonarchAgents desktop app window")
    desk_p.add_argument("--host", default="127.0.0.1")
    desk_p.add_argument("--port", type=int, default=None)
    desk_p.add_argument("--db", default=None)
    desk_p.add_argument("--headless", action="store_true", help="Verify startup and exit")

    args = parser.parse_args(argv)
    if args.command == "desktop":
        return launch_desktop(
            host=args.host, port=args.port, db_path=args.db, headless=args.headless
        )
    if args.command != "serve":
        if getattr(sys, "frozen", False):
            return launch_desktop()
        parser.print_help()
        return 0

    app = create_app(db_path=args.db)
    if not args.no_open:
        url = f"http://{args.host}:{args.port}"
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port)
    return 0
