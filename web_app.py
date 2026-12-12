"""Thin root entrypoint for the Talent Market Scout FastAPI web server (`src/api.py`)."""

from __future__ import annotations

from src.api import app, create_app, main

__all__ = ["app", "create_app", "main"]

if __name__ == "__main__":
    main()
