"""Persistent PostgreSQL/Supabase store for SMARTWH AI chat sessions, messages & user memories.

Creates tables strictly inside the dedicated `wms_ml` schema without touching `public` tables:
  - wms_ml.ai_chat_sessions
  - wms_ml.ai_chat_messages
  - wms_ml.ai_user_memories
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Engine


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_json_str(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _ensure_obj(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return default
    return default


def init_chat_persistence_schema(engine: Engine, schema: str = "wms_ml") -> None:
    """Idempotently create AI chat session, message, and user memory tables in `wms_ml`."""
    with engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))
        conn.execute(
            text(
                f"""
                CREATE TABLE IF NOT EXISTS "{schema}".ai_chat_sessions (
                    session_id VARCHAR(64) PRIMARY KEY,
                    user_id VARCHAR(128) NOT NULL,
                    title VARCHAR(255) NOT NULL DEFAULT 'Cuộc trò chuyện mới',
                    pinned BOOLEAN NOT NULL DEFAULT FALSE,
                    memory_enabled BOOLEAN NOT NULL DEFAULT TRUE,
                    memory_json JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
        )
        conn.execute(
            text(
                f"""
                CREATE INDEX IF NOT EXISTS idx_ai_chat_sessions_user
                ON "{schema}".ai_chat_sessions (user_id, pinned DESC, updated_at DESC)
                """
            )
        )
        conn.execute(
            text(
                f"""
                CREATE TABLE IF NOT EXISTS "{schema}".ai_chat_messages (
                    id BIGSERIAL PRIMARY KEY,
                    session_id VARCHAR(64) NOT NULL
                        REFERENCES "{schema}".ai_chat_sessions(session_id) ON DELETE CASCADE,
                    sequence_no INTEGER NOT NULL,
                    role VARCHAR(16) NOT NULL,
                    content TEXT NOT NULL DEFAULT '',
                    intent VARCHAR(64),
                    in_scope BOOLEAN NOT NULL DEFAULT TRUE,
                    data_sources JSONB NOT NULL DEFAULT '[]'::jsonb,
                    suggested_questions JSONB NOT NULL DEFAULT '[]'::jsonb,
                    listed_items JSONB NOT NULL DEFAULT '[]'::jsonb,
                    attachments JSONB NOT NULL DEFAULT '[]'::jsonb,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    UNIQUE (session_id, sequence_no)
                )
                """
            )
        )
        conn.execute(
            text(
                f"""
                CREATE INDEX IF NOT EXISTS idx_ai_chat_messages_session_seq
                ON "{schema}".ai_chat_messages (session_id, sequence_no ASC)
                """
            )
        )
        conn.execute(
            text(
                f"""
                CREATE TABLE IF NOT EXISTS "{schema}".ai_user_memories (
                    id BIGSERIAL PRIMARY KEY,
                    user_id VARCHAR(128) NOT NULL,
                    memory_key VARCHAR(128) NOT NULL,
                    memory_value TEXT NOT NULL,
                    is_active BOOLEAN NOT NULL DEFAULT TRUE,
                    source_session_id VARCHAR(64),
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    UNIQUE (user_id, memory_key)
                )
                """
            )
        )
        conn.execute(
            text(
                f"""
                CREATE INDEX IF NOT EXISTS idx_ai_user_memories_user
                ON "{schema}".ai_user_memories (user_id, is_active, updated_at DESC)
                """
            )
        )


def _strip_heavy_attachments(attachments: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Keep thumbnail preview if modest (<350KB) and always preserve filename/detected_code/mode."""
    out: list[dict[str, Any]] = []
    for img in attachments or []:
        rec: dict[str, Any] = {
            "name": str(img.get("name") or ""),
            "mime_type": str(img.get("mime_type") or "image/jpeg"),
            "size_bytes": int(img.get("size_bytes") or 0),
            "detected_code": img.get("detected_code"),
            "mode": img.get("mode"),
        }
        du = img.get("data_url")
        if isinstance(du, str) and len(du) <= 350_000:
            rec["data_url"] = du
        out.append(rec)
    return out


class PostgresChatStore:
    """PostgreSQL/Supabase-backed persistent store for SMARTWH AI chat history & memory."""

    def __init__(self, engine: Engine, schema: str = "wms_ml"):
        self.engine = engine
        self.schema = schema
        init_chat_persistence_schema(engine, schema=schema)

    def create_session(
        self,
        *,
        user_id: str,
        title: str = "Cuộc trò chuyện mới",
        session_id: str | None = None,
    ) -> dict[str, Any]:
        sid = (session_id or f"s-{uuid.uuid4().hex[:16]}").strip()
        clean_title = (title or "Cuộc trò chuyện mới").strip()[:255]
        default_mem = {
            "last_sku": None,
            "last_warehouse": None,
            "last_horizon_days": 14,
            "last_intent": None,
            "last_alert_branch": None,
            "checked_skus": [],
            "last_listed_items": [],
            "turn_count": 0,
        }
        with self.engine.begin() as conn:
            row = conn.execute(
                text(
                    f"""
                    INSERT INTO "{self.schema}".ai_chat_sessions
                        (session_id, user_id, title, pinned, memory_enabled, memory_json)
                    VALUES
                        (:sid, :uid, :title, FALSE, TRUE, CAST(:mem AS jsonb))
                    ON CONFLICT (session_id) DO UPDATE
                        SET updated_at = NOW()
                    RETURNING session_id, user_id, title, pinned, memory_enabled, memory_json, created_at, updated_at
                    """
                ),
                {"sid": sid, "uid": user_id, "title": clean_title, "mem": _to_json_str(default_mem)},
            ).mappings().one()
        return self._format_session_row(row, message_count=0)

    def list_sessions(self, *, user_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                text(
                    f"""
                    SELECT
                        s.session_id,
                        s.user_id,
                        s.title,
                        s.pinned,
                        s.memory_enabled,
                        s.memory_json,
                        s.created_at,
                        s.updated_at,
                        COALESCE(m.msg_cnt, 0) AS message_count
                    FROM "{self.schema}".ai_chat_sessions s
                    LEFT JOIN (
                        SELECT session_id, COUNT(*) AS msg_cnt
                        FROM "{self.schema}".ai_chat_messages
                        GROUP BY session_id
                    ) m ON m.session_id = s.session_id
                    WHERE s.user_id = :uid
                    ORDER BY s.pinned DESC, s.updated_at DESC
                    LIMIT :lim
                    """
                ),
                {"uid": user_id, "lim": int(limit)},
            ).mappings().all()
        return [self._format_session_row(r, message_count=int(r["message_count"] or 0)) for r in rows]

    def get_session_with_messages(self, *, session_id: str, user_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as conn:
            s_row = conn.execute(
                text(
                    f"""
                    SELECT session_id, user_id, title, pinned, memory_enabled, memory_json, created_at, updated_at
                    FROM "{self.schema}".ai_chat_sessions
                    WHERE session_id = :sid AND user_id = :uid
                    LIMIT 1
                    """
                ),
                {"sid": session_id, "uid": user_id},
            ).mappings().first()
            if not s_row:
                return None

            m_rows = conn.execute(
                text(
                    f"""
                    SELECT id, session_id, sequence_no, role, content, intent, in_scope,
                           data_sources, suggested_questions, listed_items, attachments, metadata, created_at
                    FROM "{self.schema}".ai_chat_messages
                    WHERE session_id = :sid
                    ORDER BY sequence_no ASC, id ASC
                    """
                ),
                {"sid": session_id},
            ).mappings().all()

        messages = [self._format_message_row(r) for r in m_rows]
        session_dict = self._format_session_row(s_row, message_count=len(messages))
        session_dict["messages"] = messages
        return session_dict

    def update_session(
        self,
        *,
        session_id: str,
        user_id: str,
        title: str | None = None,
        pinned: bool | None = None,
        memory_enabled: bool | None = None,
        clear_memory: bool = False,
    ) -> dict[str, Any] | None:
        sets: list[str] = ["updated_at = NOW()"]
        params: dict[str, Any] = {"sid": session_id, "uid": user_id}
        if title is not None and title.strip():
            sets.append("title = :title")
            params["title"] = title.strip()[:255]
        if pinned is not None:
            sets.append("pinned = :pinned")
            params["pinned"] = bool(pinned)
        if memory_enabled is not None:
            sets.append("memory_enabled = :mem_en")
            params["mem_en"] = bool(memory_enabled)
        if clear_memory:
            empty_mem = {
                "last_sku": None,
                "last_warehouse": None,
                "last_horizon_days": 14,
                "last_intent": None,
                "last_alert_branch": None,
                "checked_skus": [],
                "last_listed_items": [],
                "turn_count": 0,
            }
            sets.append("memory_json = CAST(:empty_mem AS jsonb)")
            params["empty_mem"] = _to_json_str(empty_mem)

        with self.engine.begin() as conn:
            row = conn.execute(
                text(
                    f"""
                    UPDATE "{self.schema}".ai_chat_sessions
                    SET {", ".join(sets)}
                    WHERE session_id = :sid AND user_id = :uid
                    RETURNING session_id, user_id, title, pinned, memory_enabled, memory_json, created_at, updated_at
                    """
                ),
                params,
            ).mappings().first()
            if not row:
                return None
            cnt = conn.execute(
                text(f'SELECT COUNT(*) FROM "{self.schema}".ai_chat_messages WHERE session_id = :sid'),
                {"sid": session_id},
            ).scalar()
        return self._format_session_row(row, message_count=int(cnt or 0))

    def delete_session(self, *, session_id: str, user_id: str) -> bool:
        with self.engine.begin() as conn:
            res = conn.execute(
                text(
                    f"""
                    DELETE FROM "{self.schema}".ai_chat_sessions
                    WHERE session_id = :sid AND user_id = :uid
                    """
                ),
                {"sid": session_id, "uid": user_id},
            )
            return int(res.rowcount or 0) > 0

    def get_recent_context(
        self,
        *,
        session_id: str,
        user_id: str,
        window_messages: int = 16,
    ) -> dict[str, Any]:
        """Load session metadata, recent turns, latest 1-based listed_items, and active user memories."""
        session = self.get_session_with_messages(session_id=session_id, user_id=user_id)
        if session is None:
            session = self.create_session(user_id=user_id, session_id=session_id)
            session["messages"] = []

        msgs = session.get("messages", [])
        recent_history = [
            {"role": m["role"], "text": m["content"][:500], "intent": m.get("intent")}
            for m in msgs[-window_messages:]
        ]
        mem = dict(session.get("memory") or {})
        last_listed_items: list[dict[str, Any]] = list(mem.get("last_listed_items") or [])

        # Fallback: scan backwards through persisted assistant messages for the latest non-empty listed_items
        if not last_listed_items:
            for m in reversed(msgs):
                if m["role"] == "assistant" and m.get("listed_items"):
                    last_listed_items = list(m["listed_items"])
                    break

        user_memories = self.list_user_memories(user_id=user_id, active_only=True) if session.get("memory_enabled", True) else []

        return {
            "session": session,
            "history": recent_history,
            "last_listed_items": last_listed_items,
            "memory": mem,
            "user_memories": user_memories,
        }

    def append_turn(
        self,
        *,
        session_id: str,
        user_id: str,
        user_content: str,
        user_attachments: list[dict[str, Any]] | None,
        assistant_reply: str,
        intent: str,
        in_scope: bool,
        data_sources: list[str],
        suggested_questions: list[str],
        listed_items: list[dict[str, Any]],
        updated_memory: dict[str, Any],
        metadata: dict[str, Any] | None = None,
        auto_title: str | None = None,
    ) -> dict[str, Any]:
        """Persist user + assistant messages in strict sequence order and update session memory."""
        safe_attachments = _strip_heavy_attachments(user_attachments)
        mem_to_save = dict(updated_memory or {})
        if listed_items:
            mem_to_save["last_listed_items"] = listed_items

        with self.engine.begin() as conn:
            existing = conn.execute(
                text(
                    f"""
                    SELECT session_id, title
                    FROM "{self.schema}".ai_chat_sessions
                    WHERE session_id = :sid AND user_id = :uid
                    """
                ),
                {"sid": session_id, "uid": user_id},
            ).mappings().first()

            if not existing:
                conn.execute(
                    text(
                        f"""
                        INSERT INTO "{self.schema}".ai_chat_sessions
                            (session_id, user_id, title, pinned, memory_enabled, memory_json)
                        VALUES (:sid, :uid, :title, FALSE, TRUE, CAST(:mem AS jsonb))
                        """
                    ),
                    {
                        "sid": session_id,
                        "uid": user_id,
                        "title": (auto_title or "Cuộc trò chuyện mới")[:255],
                        "mem": _to_json_str(mem_to_save),
                    },
                )
                current_title = (auto_title or "Cuộc trò chuyện mới")[:255]
            else:
                current_title = str(existing["title"])

            max_seq = conn.execute(
                text(
                    f"""
                    SELECT COALESCE(MAX(sequence_no), 0)
                    FROM "{self.schema}".ai_chat_messages
                    WHERE session_id = :sid
                    """
                ),
                {"sid": session_id},
            ).scalar()
            user_seq = int(max_seq or 0) + 1
            asst_seq = user_seq + 1

            conn.execute(
                text(
                    f"""
                    INSERT INTO "{self.schema}".ai_chat_messages
                        (session_id, sequence_no, role, content, attachments)
                    VALUES (:sid, :seq, 'user', :content, CAST(:att AS jsonb))
                    """
                ),
                {
                    "sid": session_id,
                    "seq": user_seq,
                    "content": user_content,
                    "att": _to_json_str(safe_attachments),
                },
            )

            conn.execute(
                text(
                    f"""
                    INSERT INTO "{self.schema}".ai_chat_messages
                        (session_id, sequence_no, role, content, intent, in_scope,
                         data_sources, suggested_questions, listed_items, metadata)
                    VALUES (:sid, :seq, 'assistant', :content, :intent, :in_scope,
                            CAST(:sources AS jsonb), CAST(:sugg AS jsonb),
                            CAST(:listed AS jsonb), CAST(:meta AS jsonb))
                    """
                ),
                {
                    "sid": session_id,
                    "seq": asst_seq,
                    "content": assistant_reply,
                    "intent": intent,
                    "in_scope": bool(in_scope),
                    "sources": _to_json_str(data_sources),
                    "sugg": _to_json_str(suggested_questions),
                    "listed": _to_json_str(listed_items),
                    "meta": _to_json_str(metadata or {}),
                },
            )

            next_title = (
                auto_title[:255]
                if auto_title and current_title == "Cuộc trò chuyện mới"
                else current_title
            )
            conn.execute(
                text(
                    f"""
                    UPDATE "{self.schema}".ai_chat_sessions
                    SET title = :title,
                        memory_json = CAST(:mem AS jsonb),
                        updated_at = NOW()
                    WHERE session_id = :sid AND user_id = :uid
                    """
                ),
                {
                    "title": next_title,
                    "mem": _to_json_str(mem_to_save),
                    "sid": session_id,
                    "uid": user_id,
                },
            )

            # Sync lightweight user-level memory (last checked SKU & preferred horizon)
            if mem_to_save.get("last_sku"):
                conn.execute(
                    text(
                        f"""
                        INSERT INTO "{self.schema}".ai_user_memories
                            (user_id, memory_key, memory_value, is_active, source_session_id, updated_at)
                        VALUES (:uid, 'last_checked_sku', :val, TRUE, :sid, NOW())
                        ON CONFLICT (user_id, memory_key) DO UPDATE
                            SET memory_value = EXCLUDED.memory_value,
                                source_session_id = EXCLUDED.source_session_id,
                                is_active = TRUE,
                                updated_at = NOW()
                        """
                    ),
                    {"uid": user_id, "val": str(mem_to_save["last_sku"]), "sid": session_id},
                )
            if mem_to_save.get("last_horizon_days"):
                conn.execute(
                    text(
                        f"""
                        INSERT INTO "{self.schema}".ai_user_memories
                            (user_id, memory_key, memory_value, is_active, source_session_id, updated_at)
                        VALUES (:uid, 'preferred_horizon_days', :val, TRUE, :sid, NOW())
                        ON CONFLICT (user_id, memory_key) DO UPDATE
                            SET memory_value = EXCLUDED.memory_value,
                                source_session_id = EXCLUDED.source_session_id,
                                is_active = TRUE,
                                updated_at = NOW()
                        """
                    ),
                    {"uid": user_id, "val": str(mem_to_save["last_horizon_days"]), "sid": session_id},
                )

        return {
            "session_id": session_id,
            "session_title": next_title,
            "user_sequence_no": user_seq,
            "assistant_sequence_no": asst_seq,
        }

    def list_user_memories(self, *, user_id: str, active_only: bool = True) -> list[dict[str, Any]]:
        clause = "AND is_active = TRUE" if active_only else ""
        with self.engine.connect() as conn:
            rows = conn.execute(
                text(
                    f"""
                    SELECT id, user_id, memory_key, memory_value, is_active, source_session_id, created_at, updated_at
                    FROM "{self.schema}".ai_user_memories
                    WHERE user_id = :uid {clause}
                    ORDER BY updated_at DESC
                    LIMIT 50
                    """
                ),
                {"uid": user_id},
            ).mappings().all()
        return [
            {
                "id": int(r["id"]),
                "user_id": str(r["user_id"]),
                "memory_key": str(r["memory_key"]),
                "memory_value": str(r["memory_value"]),
                "is_active": bool(r["is_active"]),
                "source_session_id": str(r["source_session_id"]) if r["source_session_id"] else None,
                "created_at": r["created_at"].isoformat() if r["created_at"] else _now_iso(),
                "updated_at": r["updated_at"].isoformat() if r["updated_at"] else _now_iso(),
            }
            for r in rows
        ]

    def upsert_user_memory(
        self,
        *,
        user_id: str,
        memory_key: str,
        memory_value: str,
        source_session_id: str | None = None,
        is_active: bool = True,
    ) -> dict[str, Any]:
        with self.engine.begin() as conn:
            r = conn.execute(
                text(
                    f"""
                    INSERT INTO "{self.schema}".ai_user_memories
                        (user_id, memory_key, memory_value, is_active, source_session_id, updated_at)
                    VALUES (:uid, :k, :v, :act, :sid, NOW())
                    ON CONFLICT (user_id, memory_key) DO UPDATE
                        SET memory_value = EXCLUDED.memory_value,
                            is_active = EXCLUDED.is_active,
                            source_session_id = COALESCE(EXCLUDED.source_session_id, "{self.schema}".ai_user_memories.source_session_id),
                            updated_at = NOW()
                    RETURNING id, user_id, memory_key, memory_value, is_active, source_session_id, created_at, updated_at
                    """
                ),
                {
                    "uid": user_id,
                    "k": memory_key.strip()[:128],
                    "v": memory_value.strip(),
                    "act": bool(is_active),
                    "sid": source_session_id,
                },
            ).mappings().one()
        return {
            "id": int(r["id"]),
            "user_id": str(r["user_id"]),
            "memory_key": str(r["memory_key"]),
            "memory_value": str(r["memory_value"]),
            "is_active": bool(r["is_active"]),
            "source_session_id": str(r["source_session_id"]) if r["source_session_id"] else None,
            "created_at": r["created_at"].isoformat() if r["created_at"] else _now_iso(),
            "updated_at": r["updated_at"].isoformat() if r["updated_at"] else _now_iso(),
        }

    def delete_user_memory(self, *, user_id: str, memory_id: int) -> bool:
        with self.engine.begin() as conn:
            res = conn.execute(
                text(
                    f"""
                    DELETE FROM "{self.schema}".ai_user_memories
                    WHERE id = :mid AND user_id = :uid
                    """
                ),
                {"mid": int(memory_id), "uid": user_id},
            )
            return int(res.rowcount or 0) > 0

    def _format_session_row(self, row: Any, *, message_count: int) -> dict[str, Any]:
        mem = _ensure_obj(row["memory_json"], {})
        listed = mem.get("last_listed_items") or []
        return {
            "session_id": str(row["session_id"]),
            "user_id": str(row["user_id"]),
            "title": str(row["title"]),
            "pinned": bool(row["pinned"]),
            "memory_enabled": bool(row["memory_enabled"]),
            "memory": mem,
            "last_listed_items": listed,
            "last_listed_skus": [
                {"sku_id": it["sku_id"], "warehouse_id": it.get("warehouse_id", "MAIN_WMS")}
                for it in listed
                if isinstance(it, dict) and it.get("sku_id")
            ],
            "message_count": message_count,
            "created_at": row["created_at"].isoformat() if row["created_at"] else _now_iso(),
            "updated_at": row["updated_at"].isoformat() if row["updated_at"] else _now_iso(),
        }

    def _format_message_row(self, row: Any) -> dict[str, Any]:
        return {
            "id": int(row["id"]),
            "session_id": str(row["session_id"]),
            "sequence_no": int(row["sequence_no"]),
            "role": str(row["role"]),
            "content": str(row["content"]),
            "intent": str(row["intent"]) if row["intent"] else None,
            "in_scope": bool(row["in_scope"]),
            "data_sources": _ensure_obj(row["data_sources"], []),
            "suggested_questions": _ensure_obj(row["suggested_questions"], []),
            "listed_items": _ensure_obj(row["listed_items"], []),
            "attachments": _ensure_obj(row["attachments"], []),
            "metadata": _ensure_obj(row["metadata"], {}),
            "created_at": row["created_at"].isoformat() if row["created_at"] else _now_iso(),
        }


class InMemoryChatStore:
    """Deterministic in-memory implementation mirroring PostgresChatStore for pytest."""

    def __init__(self) -> None:
        self._sessions: dict[str, dict[str, Any]] = {}
        self._messages: dict[str, list[dict[str, Any]]] = {}
        self._memories: dict[str, list[dict[str, Any]]] = {}
        self._next_msg_id = 1
        self._next_mem_id = 1

    def create_session(
        self,
        *,
        user_id: str,
        title: str = "Cuộc trò chuyện mới",
        session_id: str | None = None,
    ) -> dict[str, Any]:
        sid = (session_id or f"s-{uuid.uuid4().hex[:16]}").strip()
        if sid not in self._sessions:
            now = _now_iso()
            self._sessions[sid] = {
                "session_id": sid,
                "user_id": user_id,
                "title": (title or "Cuộc trò chuyện mới")[:255],
                "pinned": False,
                "memory_enabled": True,
                "memory": {
                    "last_sku": None,
                    "last_warehouse": None,
                    "last_horizon_days": 14,
                    "last_intent": None,
                    "last_alert_branch": None,
                    "checked_skus": [],
                    "last_listed_items": [],
                    "turn_count": 0,
                },
                "created_at": now,
                "updated_at": now,
            }
            self._messages[sid] = []
        return self._format(self._sessions[sid])

    def list_sessions(self, *, user_id: str, limit: int = 50) -> list[dict[str, Any]]:
        mine = [s for s in self._sessions.values() if s["user_id"] == user_id]
        mine.sort(key=lambda s: (not s["pinned"], s["updated_at"]), reverse=False)
        mine.sort(key=lambda s: (1 if s["pinned"] else 0, s["updated_at"]), reverse=True)
        return [self._format(s) for s in mine[:limit]]

    def get_session_with_messages(self, *, session_id: str, user_id: str) -> dict[str, Any] | None:
        s = self._sessions.get(session_id)
        if not s or s["user_id"] != user_id:
            return None
        out = self._format(s)
        out["messages"] = list(self._messages.get(session_id, []))
        return out

    def update_session(
        self,
        *,
        session_id: str,
        user_id: str,
        title: str | None = None,
        pinned: bool | None = None,
        memory_enabled: bool | None = None,
        clear_memory: bool = False,
    ) -> dict[str, Any] | None:
        s = self._sessions.get(session_id)
        if not s or s["user_id"] != user_id:
            return None
        if title is not None and title.strip():
            s["title"] = title.strip()[:255]
        if pinned is not None:
            s["pinned"] = bool(pinned)
        if memory_enabled is not None:
            s["memory_enabled"] = bool(memory_enabled)
        if clear_memory:
            s["memory"] = {
                "last_sku": None,
                "last_warehouse": None,
                "last_horizon_days": 14,
                "last_intent": None,
                "last_alert_branch": None,
                "checked_skus": [],
                "last_listed_items": [],
                "turn_count": 0,
            }
        s["updated_at"] = _now_iso()
        return self._format(s)

    def delete_session(self, *, session_id: str, user_id: str) -> bool:
        s = self._sessions.get(session_id)
        if not s or s["user_id"] != user_id:
            return False
        del self._sessions[session_id]
        self._messages.pop(session_id, None)
        return True

    def get_recent_context(
        self,
        *,
        session_id: str,
        user_id: str,
        window_messages: int = 16,
    ) -> dict[str, Any]:
        session = self.get_session_with_messages(session_id=session_id, user_id=user_id)
        if session is None:
            session = self.create_session(user_id=user_id, session_id=session_id)
            session["messages"] = []
        msgs = session.get("messages", [])
        mem = dict(session.get("memory") or {})
        listed = list(mem.get("last_listed_items") or [])
        if not listed:
            for m in reversed(msgs):
                if m["role"] == "assistant" and m.get("listed_items"):
                    listed = list(m["listed_items"])
                    break
        return {
            "session": session,
            "history": [
                {"role": m["role"], "text": m["content"][:500], "intent": m.get("intent")}
                for m in msgs[-window_messages:]
            ],
            "last_listed_items": listed,
            "memory": mem,
            "user_memories": self.list_user_memories(user_id=user_id, active_only=True)
            if session.get("memory_enabled", True)
            else [],
        }

    def append_turn(
        self,
        *,
        session_id: str,
        user_id: str,
        user_content: str,
        user_attachments: list[dict[str, Any]] | None,
        assistant_reply: str,
        intent: str,
        in_scope: bool,
        data_sources: list[str],
        suggested_questions: list[str],
        listed_items: list[dict[str, Any]],
        updated_memory: dict[str, Any],
        metadata: dict[str, Any] | None = None,
        auto_title: str | None = None,
    ) -> dict[str, Any]:
        if session_id not in self._sessions:
            self.create_session(user_id=user_id, title=auto_title or "Cuộc trò chuyện mới", session_id=session_id)
        s = self._sessions[session_id]
        msgs = self._messages.setdefault(session_id, [])
        user_seq = len(msgs) + 1
        asst_seq = user_seq + 1
        now = _now_iso()
        msgs.append(
            {
                "id": self._next_msg_id,
                "session_id": session_id,
                "sequence_no": user_seq,
                "role": "user",
                "content": user_content,
                "intent": None,
                "in_scope": True,
                "data_sources": [],
                "suggested_questions": [],
                "listed_items": [],
                "attachments": _strip_heavy_attachments(user_attachments),
                "metadata": {},
                "created_at": now,
            }
        )
        self._next_msg_id += 1
        msgs.append(
            {
                "id": self._next_msg_id,
                "session_id": session_id,
                "sequence_no": asst_seq,
                "role": "assistant",
                "content": assistant_reply,
                "intent": intent,
                "in_scope": in_scope,
                "data_sources": list(data_sources),
                "suggested_questions": list(suggested_questions),
                "listed_items": list(listed_items),
                "attachments": [],
                "metadata": dict(metadata or {}),
                "created_at": now,
            }
        )
        self._next_msg_id += 1
        mem = dict(updated_memory or {})
        if listed_items:
            mem["last_listed_items"] = list(listed_items)
        s["memory"] = mem
        if auto_title and s["title"] == "Cuộc trò chuyện mới":
            s["title"] = auto_title[:255]
        s["updated_at"] = now
        if mem.get("last_sku"):
            self.upsert_user_memory(
                user_id=user_id,
                memory_key="last_checked_sku",
                memory_value=str(mem["last_sku"]),
                source_session_id=session_id,
            )
        return {
            "session_id": session_id,
            "session_title": s["title"],
            "user_sequence_no": user_seq,
            "assistant_sequence_no": asst_seq,
        }

    def list_user_memories(self, *, user_id: str, active_only: bool = True) -> list[dict[str, Any]]:
        mems = self._memories.get(user_id, [])
        return [m for m in mems if (not active_only or m["is_active"])]

    def upsert_user_memory(
        self,
        *,
        user_id: str,
        memory_key: str,
        memory_value: str,
        source_session_id: str | None = None,
        is_active: bool = True,
    ) -> dict[str, Any]:
        mems = self._memories.setdefault(user_id, [])
        now = _now_iso()
        for m in mems:
            if m["memory_key"] == memory_key:
                m["memory_value"] = memory_value
                m["is_active"] = bool(is_active)
                m["source_session_id"] = source_session_id or m["source_session_id"]
                m["updated_at"] = now
                return m
        rec = {
            "id": self._next_mem_id,
            "user_id": user_id,
            "memory_key": memory_key,
            "memory_value": memory_value,
            "is_active": bool(is_active),
            "source_session_id": source_session_id,
            "created_at": now,
            "updated_at": now,
        }
        self._next_mem_id += 1
        mems.append(rec)
        return rec

    def delete_user_memory(self, *, user_id: str, memory_id: int) -> bool:
        mems = self._memories.get(user_id, [])
        before = len(mems)
        self._memories[user_id] = [m for m in mems if m["id"] != int(memory_id)]
        return len(self._memories[user_id]) < before

    def _format(self, s: dict[str, Any]) -> dict[str, Any]:
        listed = s["memory"].get("last_listed_items") or []
        return {
            "session_id": s["session_id"],
            "user_id": s["user_id"],
            "title": s["title"],
            "pinned": s["pinned"],
            "memory_enabled": s["memory_enabled"],
            "memory": dict(s["memory"]),
            "last_listed_items": listed,
            "last_listed_skus": [
                {"sku_id": it["sku_id"], "warehouse_id": it.get("warehouse_id", "MAIN_WMS")}
                for it in listed
                if isinstance(it, dict) and it.get("sku_id")
            ],
            "message_count": len(self._messages.get(s["session_id"], [])),
            "created_at": s["created_at"],
            "updated_at": s["updated_at"],
        }
