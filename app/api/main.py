"""FastAPI service for Smart WMS Demand Forecasting, Risk Alerts, and Scoped AI Assistant."""

from __future__ import annotations

import os
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.engine import Engine

from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    ChatSessionCreateRequest,
    ChatSessionUpdateRequest,
    EtlRunRequest,
    ForecastRequest,
    RiskEvaluateRequest,
    TrainRequest,
    UserMemoryUpsertRequest,
)
from app.chatbot.assistant import SmartWmsAssistant
from app.config import Settings, get_settings
from app.db import create_db_engine
from app.etl.pipeline import run_etl_pipeline
from app.etl.status import get_etl_status
from app.ml.forecaster import (
    evaluate_all_series_and_persist,
    forecast_series,
    load_model_bundle,
)
from app.ml.trainer import load_training_data_from_db, train_and_compare_models
from app.services.chat_store import InMemoryChatStore, PostgresChatStore
from app.services.wms_repository import WmsRepository


class JobTracker:
    """Thread-safe tracker for background ETL and model training jobs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def create(self, job_type: str) -> str:
        job_id = f"{job_type}-{uuid.uuid4().hex[:10]}"
        with self._lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "job_type": job_type,
                "status": "RUNNING",
                "started_at": datetime.now(timezone.utc).isoformat(),
                "finished_at": None,
                "result": None,
                "error": None,
            }
        return job_id

    def complete(self, job_id: str, result: Any) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["status"] = "SUCCESS"
                self._jobs[job_id]["result"] = result
                self._jobs[job_id]["finished_at"] = datetime.now(timezone.utc).isoformat()

    def fail(self, job_id: str, error: str) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["status"] = "FAILED"
                self._jobs[job_id]["error"] = error
                self._jobs[job_id]["finished_at"] = datetime.now(timezone.utc).isoformat()

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._jobs[job_id]) if job_id in self._jobs else None

    def list_recent(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._jobs.values())
        items.sort(key=lambda j: j["started_at"], reverse=True)
        return items[:limit]


def create_app(
    settings: Settings | None = None,
    repo_override: WmsRepository | None = None,
    engine_override: Engine | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    jobs = JobTracker()
    state: dict[str, Any] = {
        "engine": engine_override,
        "repo": repo_override,
        "chat_store": None,
        "owns_engine": False,
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["repo"] is None:
            if state["engine"] is None:
                state["engine"] = create_db_engine(cfg)
                state["owns_engine"] = True
            state["repo"] = WmsRepository(
                engine=state["engine"],
                schema=cfg.ml_schema,
                artifacts_dir=cfg.artifacts_dir,
            )
            # Pre-warm champion model + default 14d MAIN_WMS report cache in background so first load is instant
            def _warm_cache() -> None:
                try:
                    state["repo"].get_operational_inventory_report(
                        horizon_days=14, warehouse_id="MAIN_WMS"
                    )
                except Exception:
                    pass

            threading.Thread(target=_warm_cache, daemon=True).start()
        yield
        if state["owns_engine"] and state["engine"] is not None:
            state["engine"].dispose()

    app = FastAPI(
        title="Smart WH AI/ML Service",
        description="Demand forecasting, inventory risk alerting, and Smart WH internal AI assistant.",
        version="1.0.0",
        lifespan=lifespan,
    )

    raw_origins = os.getenv(
        "ML_CORS_ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000,http://localhost:8081",
    )
    allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Accept"],
    )

    def _repo() -> WmsRepository:
        if state["repo"] is None:
            if state["engine"] is None:
                state["engine"] = create_db_engine(cfg)
                state["owns_engine"] = True
            state["repo"] = WmsRepository(
                engine=state["engine"],
                schema=cfg.ml_schema,
                artifacts_dir=cfg.artifacts_dir,
            )
        return state["repo"]

    def _artifacts_dir() -> Path:
        return cfg.artifacts_dir

    def _chat_store() -> PostgresChatStore | InMemoryChatStore:
        if state["chat_store"] is None:
            repo = _repo()
            if getattr(repo, "engine", None) is not None:
                state["chat_store"] = PostgresChatStore(engine=repo.engine, schema=cfg.ml_schema)
            else:
                state["chat_store"] = InMemoryChatStore()
        return state["chat_store"]

    # =====================================================
    # 1. HEALTH & METADATA
    # =====================================================

    @app.get("/api/ml/health")
    def health() -> dict[str, Any]:
        repo = _repo()
        db_ok = False
        try:
            db_ok = repo.check_connection()
        except Exception:
            db_ok = False

        champion_ready = (_artifacts_dir() / "champion_bundle.joblib").is_file()
        return {
            "status": "ok" if db_ok else "degraded",
            "database_connected": db_ok,
            "ml_schema": cfg.ml_schema,
            "champion_model_ready": champion_ready,
        }

    @app.get("/api/ml/catalog")
    def catalog(source_dataset: str | None = Query(None)) -> dict[str, Any]:
        return _repo().get_catalog(source_dataset=source_dataset)

    @app.get("/api/ml/models")
    def models(limit: int = Query(10, ge=1, le=50)) -> dict[str, Any]:
        return _repo().get_model_runs(limit=limit)

    @app.get("/api/ml/live-wms/summary")
    def live_wms_summary() -> dict[str, Any]:
        return _repo().get_live_wms_summary()

    # =====================================================
    # 2. ETL & MODEL TRAINING TRIGGERS / STATUS
    # =====================================================

    @app.get("/api/ml/etl/status")
    def etl_status() -> dict[str, Any]:
        repo = _repo()
        return {
            "db_status": get_etl_status(repo.engine, schema=cfg.ml_schema),
            "background_jobs": [j for j in jobs.list_recent() if j["job_type"] == "etl"],
        }

    @app.post("/api/ml/etl/run")
    def trigger_etl(req: EtlRunRequest) -> dict[str, Any]:
        def _execute() -> dict[str, Any]:
            return run_etl_pipeline(
                sources=req.sources,
                settings=cfg,
                engine=_repo().engine,
                m5_max_series=req.m5_max_series,
                m5_window_days=req.m5_window_days,
                favorita_max_series=req.favorita_max_series,
                favorita_window_days=req.favorita_window_days,
            )

        if not req.run_async:
            return _execute()

        job_id = jobs.create("etl")

        def _worker() -> None:
            try:
                jobs.complete(job_id, _execute())
            except Exception as exc:
                jobs.fail(job_id, str(exc))

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job_id, "status": "RUNNING", "message": "Đã kích hoạt chạy ETL ở chế độ nền."}

    @app.post("/api/ml/train")
    def trigger_train(req: TrainRequest) -> dict[str, Any]:
        def _execute() -> dict[str, Any]:
            engine = _repo().engine
            df = load_training_data_from_db(engine, schema=cfg.ml_schema)
            train_res = train_and_compare_models(
                df=df,
                artifacts_dir=_artifacts_dir(),
                val_days=req.val_days,
                n_estimators=req.n_estimators,
                engine=engine,
                schema=cfg.ml_schema,
            )
            bundle = load_model_bundle(_artifacts_dir(), model_name="champion")
            risk_res = evaluate_all_series_and_persist(
                engine=engine,
                bundle=bundle,
                horizon_days=req.horizon_days,
                lead_time_days=req.lead_time_days,
                schema=cfg.ml_schema,
            )
            return {"training": train_res, "risk_evaluation": risk_res}

        if not req.run_async:
            return _execute()

        job_id = jobs.create("train")

        def _worker() -> None:
            try:
                jobs.complete(job_id, _execute())
            except Exception as exc:
                jobs.fail(job_id, str(exc))

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job_id, "status": "RUNNING", "message": "Đã kích hoạt huấn luyện mô hình ML ở chế độ nền."}

    @app.get("/api/ml/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy job '{job_id}'.")
        return job

    # =====================================================
    # 3. FLEXIBLE HORIZON DEMAND FORECASTING
    # =====================================================

    def _run_forecast(req: ForecastRequest) -> dict[str, Any]:
        try:
            bundle = load_model_bundle(_artifacts_dir(), model_name=req.model_name)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        history_df = _repo().get_series_history(
            sku_id=req.sku_id,
            warehouse_id=req.warehouse_id,
            source_dataset=req.source_dataset,
            limit_days=120,
        )
        if history_df.empty:
            raise HTTPException(
                status_code=404,
                detail=f"Không tìm thấy dữ liệu lịch sử cho sku_id='{req.sku_id}', warehouse_id='{req.warehouse_id}'.",
            )

        resolved_source = str(history_df["source_dataset"].iloc[-1])
        live_pol = (
            _repo().get_live_policy_for_sku(req.sku_id)
            if resolved_source == "wms_live" and hasattr(_repo(), "get_live_policy_for_sku")
            else None
        )
        effective_stock = (
            req.current_stock_override
            if req.current_stock_override is not None
            else (live_pol["quantity_on_hand"] if live_pol else None)
        )
        effective_lead = (
            live_pol["lead_time_days"]
            if live_pol and live_pol.get("lead_time_days") is not None
            else req.lead_time_days
        )

        try:
            result = forecast_series(
                bundle=bundle,
                series_df=history_df,
                sku_id=req.sku_id,
                warehouse_id=req.warehouse_id,
                horizon_days=req.horizon_days,
                source_dataset=req.source_dataset,
                lead_time_days=effective_lead,
                current_stock_override=effective_stock,
                policy_max_stock=live_pol.get("maximum_quantity") if live_pol else None,
                policy_min_stock=live_pol.get("minimum_quantity") if live_pol else None,
                policy_safety_stock=live_pol.get("safety_stock") if live_pol else None,
            )
            if live_pol and live_pol.get("name"):
                result["product_name"] = live_pol["name"]
            return result
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/ml/forecast")
    def forecast_post(req: ForecastRequest) -> dict[str, Any]:
        return _run_forecast(req)

    @app.get("/api/ml/forecast")
    def forecast_get(
        sku_id: str = Query(..., min_length=1),
        warehouse_id: str = Query(..., min_length=1),
        horizon_days: int = Query(14, ge=1, le=365),
        source_dataset: str | None = Query(None),
        model_name: str = Query("champion", pattern="^(champion|xgboost|lightgbm)$"),
        lead_time_days: int = Query(7, ge=0, le=90),
    ) -> dict[str, Any]:
        req = ForecastRequest(
            sku_id=sku_id,
            warehouse_id=warehouse_id,
            horizon_days=horizon_days,
            source_dataset=source_dataset,
            model_name=model_name,  # type: ignore[arg-type]
            lead_time_days=lead_time_days,
        )
        return _run_forecast(req)

    # =====================================================
    # 4. INVENTORY RISK ALERTS & REPLENISHMENT
    # =====================================================

    @app.get("/api/ml/risk-alerts")
    def list_risk_alerts(
        risk_level: str | None = Query(None, pattern="^(CRITICAL_STOCKOUT|UNDERSTOCK|HEALTHY|OVERSTOCK)$"),
        warehouse_id: str | None = Query(None),
        sku_id: str | None = Query(None),
        source_dataset: str | None = Query(None),
        horizon_days: int | None = Query(None, ge=1, le=365),
        limit: int = Query(50, ge=1, le=300),
        offset: int = Query(0, ge=0),
    ) -> dict[str, Any]:
        return _repo().list_risk_alerts(
            risk_level=risk_level,
            warehouse_id=warehouse_id,
            sku_id=sku_id,
            source_dataset=source_dataset,
            horizon_days=horizon_days,
            limit=limit,
            offset=offset,
        )

    @app.post("/api/ml/risk-alerts/evaluate")
    def evaluate_risk_alerts(req: RiskEvaluateRequest) -> dict[str, Any]:
        try:
            bundle = load_model_bundle(_artifacts_dir(), model_name=req.model_name)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        return evaluate_all_series_and_persist(
            engine=_repo().engine,
            bundle=bundle,
            horizon_days=req.horizon_days,
            lead_time_days=req.lead_time_days,
            schema=cfg.ml_schema,
        )

    # =====================================================
    # 5. OPERATIONAL WAREHOUSE & AI RECOMMENDATION REPORT
    # =====================================================

    @app.get("/api/ml/reports/inventory")
    def operational_inventory_report(
        horizon_days: int = Query(14, ge=1, le=365),
        warehouse_id: str | None = Query(None),
        risk_level: str | None = Query(None, pattern="^(CRITICAL_STOCKOUT|UNDERSTOCK|HEALTHY|OVERSTOCK)$"),
        stock_status: str | None = Query(None, pattern="^(OUT_OF_STOCK|LOW_STOCK|OVERSTOCK|HEALTHY)$"),
        search: str | None = Query(None),
        refresh: bool = Query(False),
    ) -> dict[str, Any]:
        try:
            return _repo().get_operational_inventory_report(
                horizon_days=horizon_days,
                warehouse_id=warehouse_id,
                risk_level=risk_level,
                stock_status=stock_status,
                search=search,
                refresh=refresh,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # =====================================================
    # 6. SCOPED SMART WH AI ASSISTANT & PERSISTENT SESSIONS
    # =====================================================

    @app.get("/api/ml/chat/sessions")
    def list_chat_sessions(
        user_id: str = Query(..., min_length=1, max_length=128),
        limit: int = Query(50, ge=1, le=100),
    ) -> dict[str, Any]:
        items = _chat_store().list_sessions(user_id=user_id, limit=limit)
        return {"user_id": user_id, "total": len(items), "sessions": items}

    @app.post("/api/ml/chat/sessions")
    def create_chat_session(req: ChatSessionCreateRequest) -> dict[str, Any]:
        return _chat_store().create_session(
            user_id=req.user_id,
            title=req.title,
            session_id=req.session_id,
        )

    @app.get("/api/ml/chat/sessions/{session_id}")
    def get_chat_session(
        session_id: str,
        user_id: str = Query(..., min_length=1, max_length=128),
    ) -> dict[str, Any]:
        session = _chat_store().get_session_with_messages(session_id=session_id, user_id=user_id)
        if not session:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy luồng trò chuyện '{session_id}'.")
        return session

    @app.patch("/api/ml/chat/sessions/{session_id}")
    def update_chat_session(session_id: str, req: ChatSessionUpdateRequest) -> dict[str, Any]:
        updated = _chat_store().update_session(
            session_id=session_id,
            user_id=req.user_id,
            title=req.title,
            pinned=req.pinned,
            memory_enabled=req.memory_enabled,
            clear_memory=req.clear_memory,
        )
        if not updated:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy luồng trò chuyện '{session_id}'.")
        return updated

    @app.delete("/api/ml/chat/sessions/{session_id}")
    def delete_chat_session(
        session_id: str,
        user_id: str = Query(..., min_length=1, max_length=128),
    ) -> dict[str, Any]:
        deleted = _chat_store().delete_session(session_id=session_id, user_id=user_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy luồng trò chuyện '{session_id}'.")
        return {"deleted": True, "session_id": session_id}

    @app.get("/api/ml/chat/memories")
    def list_user_memories(
        user_id: str = Query(..., min_length=1, max_length=128),
        active_only: bool = Query(True),
    ) -> dict[str, Any]:
        items = _chat_store().list_user_memories(user_id=user_id, active_only=active_only)
        return {"user_id": user_id, "total": len(items), "memories": items}

    @app.post("/api/ml/chat/memories")
    def upsert_user_memory(req: UserMemoryUpsertRequest) -> dict[str, Any]:
        return _chat_store().upsert_user_memory(
            user_id=req.user_id,
            memory_key=req.memory_key,
            memory_value=req.memory_value,
            source_session_id=req.source_session_id,
            is_active=req.is_active,
        )

    @app.delete("/api/ml/chat/memories/{memory_id}")
    def delete_user_memory(
        memory_id: int,
        user_id: str = Query(..., min_length=1, max_length=128),
    ) -> dict[str, Any]:
        deleted = _chat_store().delete_user_memory(user_id=user_id, memory_id=memory_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy bản ghi bộ nhớ '{memory_id}'.")
        return {"deleted": True, "memory_id": memory_id}

    @app.post("/api/ml/chat", response_model=ChatResponse)
    def chat(req: ChatRequest) -> ChatResponse:
        if not req.message.strip() and not req.images and not (req.scanned_code or "").strip():
            raise HTTPException(
                status_code=422,
                detail="Vui lòng nhập câu hỏi, quét mã sản phẩm hoặc đính kèm ít nhất một ảnh.",
            )
        assistant = SmartWmsAssistant(repo=_repo(), artifacts_dir=_artifacts_dir())

        context_skus = [
            {"sku_id": item.sku_id, "warehouse_id": item.warehouse_id or ""}
            for item in req.context_skus
        ]
        history = [
            {"role": turn.role, "text": turn.text, "intent": turn.intent}
            for turn in req.history[-16:]
        ]
        memory_in = req.memory.model_dump() if req.memory is not None else {}
        listed_items_in: list[dict[str, Any]] = []
        user_memories_in: list[dict[str, Any]] = []
        persist_enabled = bool(req.session_id and req.user_id)
        session_memory_enabled = True

        # Load persisted DB conversation window, 1-based listed_items & active user memories automatically
        if persist_enabled:
            db_ctx = _chat_store().get_recent_context(
                session_id=req.session_id,  # type: ignore[arg-type]
                user_id=req.user_id,  # type: ignore[arg-type]
                window_messages=16,
            )
            session_memory_enabled = bool(db_ctx["session"].get("memory_enabled", True))
            if session_memory_enabled:
                if db_ctx["history"]:
                    history = db_ctx["history"]
                if db_ctx["last_listed_items"]:
                    listed_items_in = db_ctx["last_listed_items"]
                    context_skus = [
                        {"sku_id": it["sku_id"], "warehouse_id": it.get("warehouse_id", "MAIN_WMS")}
                        for it in listed_items_in
                        if it.get("sku_id")
                    ]
                if db_ctx["memory"]:
                    memory_in = db_ctx["memory"]
                user_memories_in = db_ctx["user_memories"]

        images = [img.model_dump() for img in req.images[:4]]
        result = assistant.answer(
            message=req.message,
            default_horizon_days=req.default_horizon_days,
            context_skus=context_skus,
            history=history,
            memory=memory_in,
            images=images,
            scanned_code=(req.scanned_code or "").strip() or None,
            listed_items=listed_items_in,
            user_memories=user_memories_in,
        )

        if persist_enabled:
            auto_title = None
            raw_title_src = (req.message or "").strip()
            if raw_title_src:
                auto_title = raw_title_src[:46] + ("…" if len(raw_title_src) > 46 else "")
            elif req.scanned_code:
                auto_title = f"Quét mã: {req.scanned_code.strip()}"
            elif images:
                auto_title = f"Biên lai: {images[0].get('name') or 'ảnh kho'}"

            msg_meta: dict[str, Any] = {}
            if req.scanned_code:
                msg_meta["scanned_code"] = req.scanned_code
            sd = result.get("structured_data")
            if isinstance(sd, dict) and sd.get("report_link"):
                msg_meta["report_link"] = sd["report_link"]
                if sd.get("horizon_days") is not None:
                    msg_meta["horizon_days"] = sd["horizon_days"]

            saved = _chat_store().append_turn(
                session_id=req.session_id,  # type: ignore[arg-type]
                user_id=req.user_id,  # type: ignore[arg-type]
                user_content=req.message or (f"Quét sản phẩm: {req.scanned_code}" if req.scanned_code else "[Ảnh đính kèm]"),
                user_attachments=images,
                assistant_reply=result["reply"],
                intent=result["intent"],
                in_scope=result["in_scope"],
                data_sources=result.get("data_sources", []),
                suggested_questions=result.get("suggested_questions", []),
                listed_items=result.get("listed_items", []),
                updated_memory=result.get("memory", {}) if session_memory_enabled else memory_in,
                metadata=msg_meta,
                auto_title=auto_title,
            )
            result["session_id"] = saved["session_id"]
            result["session_title"] = saved["session_title"]
            result["user_sequence_no"] = saved["user_sequence_no"]
            result["assistant_sequence_no"] = saved["assistant_sequence_no"]

        return ChatResponse(**result)

    return app


app = create_app()
