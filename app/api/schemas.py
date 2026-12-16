"""Pydantic request and response models for Smart WMS ML FastAPI service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ForecastRequest(BaseModel):
    sku_id: str = Field(..., min_length=1, max_length=100, description="SKU identifier (e.g. P0001, FOODS_3_090, FAV_103665)")
    warehouse_id: str = Field(..., min_length=1, max_length=100, description="Warehouse identifier (e.g. S001, CA_1, FAV_STORE_1)")
    horizon_days: int = Field(14, ge=1, le=365, description="Flexible forecast horizon in days (1..365)")
    source_dataset: str | None = Field(None, description="Optional dataset filter: demand_forecasting, m5, favorita")
    model_name: Literal["champion", "xgboost", "lightgbm"] = Field("champion", description="Model to run forecast with")
    lead_time_days: int = Field(7, ge=0, le=90, description="Supplier replenishment lead time in days")
    current_stock_override: float | None = Field(None, ge=0, description="Optional override for current stock level")


class EtlRunRequest(BaseModel):
    sources: list[Literal["demand_forecasting", "m5", "favorita", "wms_live"]] = Field(
        default_factory=lambda: ["demand_forecasting", "m5", "favorita", "wms_live"]
    )
    m5_max_series: int = Field(100, ge=1, le=500)
    m5_window_days: int = Field(365, ge=30, le=730)
    favorita_max_series: int = Field(100, ge=1, le=500)
    favorita_window_days: int = Field(365, ge=30, le=730)
    run_async: bool = Field(True, description="Run ETL in background job if true")


class TrainRequest(BaseModel):
    val_days: int = Field(28, ge=7, le=90)
    n_estimators: int = Field(300, ge=20, le=1000)
    horizon_days: int = Field(14, ge=1, le=365, description="Default horizon for post-training risk alert evaluation")
    lead_time_days: int = Field(7, ge=0, le=90)
    run_async: bool = Field(True, description="Run training in background job if true")


class RiskEvaluateRequest(BaseModel):
    horizon_days: int = Field(14, ge=1, le=365, description="Flexible horizon in days for batch risk evaluation")
    lead_time_days: int = Field(7, ge=0, le=90)
    model_name: Literal["champion", "xgboost", "lightgbm"] = Field("champion")


class ChatContextSku(BaseModel):
    sku_id: str = Field(..., min_length=1, max_length=100)
    warehouse_id: str | None = Field(None, max_length=100)


class ChatImageAttachment(BaseModel):
    name: str = Field("", max_length=255)
    mime_type: str = Field("image/png", max_length=80)
    size_bytes: int = Field(0, ge=0)
    detected_code: str | None = Field(None, max_length=120)
    mode: str | None = Field(None, max_length=40)
    data_url: str | None = Field(None, max_length=4_000_000)


class ChatHistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field("", max_length=2000)
    intent: str | None = None


class ChatSessionMemory(BaseModel):
    last_sku: str | None = None
    last_warehouse: str | None = None
    last_horizon_days: int | None = None
    last_intent: str | None = None
    last_alert_branch: str | None = None
    checked_skus: list[str] = Field(default_factory=list)
    turn_count: int = 0


class ChatSessionCreateRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)
    title: str = Field("Cuộc trò chuyện mới", max_length=255)
    session_id: str | None = Field(None, max_length=64)


class ChatSessionUpdateRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)
    title: str | None = Field(None, max_length=255)
    pinned: bool | None = None
    memory_enabled: bool | None = None
    clear_memory: bool = False


class UserMemoryUpsertRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)
    memory_key: str = Field(..., min_length=1, max_length=128)
    memory_value: str = Field(..., min_length=1, max_length=1000)
    source_session_id: str | None = Field(None, max_length=64)
    is_active: bool = True


class ChatRequest(BaseModel):
    message: str = Field("", max_length=2000, description="User question for Trợ lý AI Kho (Smart WH)")
    session_id: str | None = Field(None, max_length=64, description="Persistent DB chat session ID")
    user_id: str | None = Field(None, max_length=128, description="Authenticated user ID owning the session")
    default_horizon_days: int = Field(14, ge=1, le=365, description="Default forecast horizon if not stated in question")
    context_skus: list[ChatContextSku] = Field(
        default_factory=list,
        description="Optional SKUs listed in the previous turn for contextual follow-up questions",
    )
    history: list[ChatHistoryTurn] = Field(
        default_factory=list,
        description="Recent conversation turns in the active thread for richer memory",
    )
    memory: ChatSessionMemory | None = Field(
        None,
        description="Structured session memory persisted across turns in the active conversation thread",
    )
    images: list[ChatImageAttachment] = Field(
        default_factory=list,
        description="Optional image attachments (receipts, invoices, orders, labels) sent with the message",
    )
    scanned_code: str | None = Field(
        None,
        max_length=255,
        description="Optional barcode/QR/SKU directly scanned from camera scanner",
    )


class ChatResponse(BaseModel):
    reply: str
    in_scope: bool
    intent: str
    data_sources: list[str]
    suggested_questions: list[str]
    session_id: str | None = None
    session_title: str | None = None
    user_sequence_no: int | None = None
    assistant_sequence_no: int | None = None
    listed_items: list[dict[str, Any]] = Field(default_factory=list)
    last_listed_skus: list[dict[str, str]] = Field(default_factory=list)
    memory: dict[str, Any] = Field(default_factory=dict)
    structured_data: dict[str, Any] | None = None
