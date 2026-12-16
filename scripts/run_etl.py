"""CLI entrypoint to run ETL and verify Supabase wms_ml contents."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from app.db import create_db_engine
from app.etl.pipeline import DEFAULT_SOURCES, run_etl_pipeline
from app.etl.status import get_etl_status


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Smart WMS ML ETL pipeline.")
    parser.add_argument("--dry-run", action="store_true", help="Extract and validate without writing to DB.")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=list(DEFAULT_SOURCES),
        help="Subset of sources to process (demand_forecasting, m5, favorita).",
    )
    parser.add_argument("--verify-only", action="store_true", help="Only print current wms_ml DB status.")
    args = parser.parse_args()

    cfg = get_settings()
    if args.verify_only:
        engine = create_db_engine(cfg)
        try:
            print(json.dumps(get_etl_status(engine, schema=cfg.ml_schema), indent=2))
        finally:
            engine.dispose()
        return

    summary = run_etl_pipeline(sources=args.sources, settings=cfg, dry_run=args.dry_run)
    print(json.dumps(summary, indent=2, default=str))

    if not args.dry_run:
        engine = create_db_engine(cfg)
        try:
            print("\n=== Supabase wms_ml Verification ===")
            print(json.dumps(get_etl_status(engine, schema=cfg.ml_schema), indent=2))
        finally:
            engine.dispose()


if __name__ == "__main__":
    main()
