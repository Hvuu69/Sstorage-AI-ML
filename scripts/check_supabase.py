"""Phase 1: Verify Supabase PostgreSQL connection, create wms_ml schema, and inspect existing tables."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
from sqlalchemy import create_engine, text


def mask_url(url: str) -> str:
    parsed = urlparse(url)
    host = parsed.hostname or "unknown"
    port = parsed.port or 5432
    db = (parsed.path or "").lstrip("/")
    user = parsed.username or "unknown"
    return f"{parsed.scheme}://{user}:***@{host}:{port}/{db}"


def main() -> None:
    env_path = Path(__file__).resolve().parents[1] / ".env"
    load_dotenv(env_path)

    database_url = os.getenv("DATABASE_URL")
    ml_schema = os.getenv("ML_DB_SCHEMA", "wms_ml")
    if not database_url:
        raise RuntimeError("DATABASE_URL is missing in ml_service/.env")

    print(f"Connecting to: {mask_url(database_url)}")
    engine = create_engine(database_url, pool_pre_ping=True)

    with engine.begin() as conn:
        version = conn.execute(text("SELECT version()")).scalar()
        db_name, current_user = conn.execute(
            text("SELECT current_database(), current_user")
        ).one()
        db_size_mb = conn.execute(
            text("SELECT round(pg_database_size(current_database()) / 1024.0 / 1024.0, 2)")
        ).scalar()

        print(f"Connected OK | DB: {db_name} | User: {current_user} | Size: {db_size_mb} MB")
        print(f"PostgreSQL: {version}")

        # Create isolated ML schema without touching existing business tables
        conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{ml_schema}"'))
        schema_exists = conn.execute(
            text(
                "SELECT schema_name FROM information_schema.schemata WHERE schema_name = :schema"
            ),
            {"schema": ml_schema},
        ).scalar()
        print(f"Schema '{ml_schema}' ready: {bool(schema_exists)}")

        # List user schemas
        schemas = conn.execute(
            text(
                """
                SELECT schema_name
                FROM information_schema.schemata
                WHERE schema_name NOT LIKE 'pg_%'
                  AND schema_name NOT IN ('information_schema', 'auth', 'storage', 'realtime', 'extensions', 'graphql', 'graphql_public', 'vault', 'supabase_migrations')
                ORDER BY schema_name
                """
            )
        ).scalars().all()
        print(f"Application schemas: {schemas}")

        # List tables and exact/estimated row counts in public and wms_ml
        tables = conn.execute(
            text(
                """
                SELECT t.table_schema, t.table_name,
                       pg_size_pretty(pg_total_relation_size(format('%I.%I', t.table_schema, t.table_name))) AS total_size
                FROM information_schema.tables t
                WHERE t.table_schema IN ('public', :ml_schema)
                  AND t.table_type = 'BASE TABLE'
                ORDER BY t.table_schema, t.table_name
                """
            ),
            {"ml_schema": ml_schema},
        ).fetchall()

        print(f"\nFound {len(tables)} tables in public / {ml_schema}:")
        for schema_name, table_name, total_size in tables:
            row_count = conn.execute(
                text(f'SELECT count(*) FROM "{schema_name}"."{table_name}"')
            ).scalar()
            cols = conn.execute(
                text(
                    """
                    SELECT column_name, data_type, is_nullable
                    FROM information_schema.columns
                    WHERE table_schema = :s AND table_name = :t
                    ORDER BY ordinal_position
                    """
                ),
                {"s": schema_name, "t": table_name},
            ).fetchall()
            col_summary = ", ".join(f"{c[0]}:{c[1]}" for c in cols)
            print(f"  - {schema_name}.{table_name} ({row_count} rows, {total_size})")
            print(f"      cols: {col_summary}")


if __name__ == "__main__":
    main()
