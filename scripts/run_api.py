"""Run Smart WH AI/ML FastAPI service via Uvicorn."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Start Smart WH AI/ML FastAPI server.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args()
    uvicorn.run("app.api.main:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
