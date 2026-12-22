"""Part F: the Swiggy Care Copilot API.

Start it from the repository root:
    uvicorn app:app --host 127.0.0.1 --port 8000

Endpoints
    GET  /health        status and model version
    POST /predict-risk  refund-risk probability for one cleaned order
    POST /triage        ticket category from classify_ticket
    POST /ask           the Part E agent, with one Memory per session_id
Invalid input returns an error response (HTTP 422 or 400), never a crash.
"""
from datetime import date
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, predict_one
from src.serve import MODEL_VERSION
from src.text import classify_ticket

app = FastAPI(title="Swiggy Care Copilot", version="1.0.0")
SESSIONS = {}  # session_id -> Memory (kept in this process only)


class OrderIn(BaseModel):
    """One cleaned order (the columns of data/processed/orders_clean.csv except refund_requested)."""
    order_id: str = Field(pattern=r"^ORD\d{6}$")
    customer_id: str = Field(pattern=r"^C\d{4}$")
    order_date: date
    order_hour: int = Field(ge=0, le=23)
    city: Literal["Bengaluru", "Chennai", "Coimbatore", "Delhi", "Hyderabad", "Indore", "Jaipur", "Lucknow",
                  "Mumbai", "Pune"]
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["Card", "Cash on Delivery", "UPI", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(ge=0)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(ge=0)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(ge=13, le=100)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(ge=0)
    is_high_value_order: bool


class TicketIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class AskIn(BaseModel):
    message: str = Field(max_length=2000)
    session_id: str = Field(min_length=1, max_length=100)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict-risk")
def predict_risk(order: OrderIn):
    data = order.model_dump()
    data["order_date"] = data["order_date"].isoformat()
    try:
        p = predict_one(data, version=MODEL_VERSION)
    except Exception as exc:  # unknown value: report it, do not crash
        raise HTTPException(status_code=400, detail=f"Could not score this order: {exc}")
    return {"order_id": order.order_id, "risk_probability": round(p, 6), "threshold": RISK_THRESHOLD,
            "flag": bool(p >= RISK_THRESHOLD), "model_version": MODEL_VERSION}


@app.post("/triage")
def triage(ticket: TicketIn):
    if not ticket.text.strip():
        raise HTTPException(status_code=400, detail="Ticket text is blank.")
    label, confidence = classify_ticket(ticket.text)
    return {"category": label, "confidence": round(float(confidence), 4)}


@app.post("/ask")
def ask(body: AskIn):
    session = SESSIONS.setdefault(body.session_id, Memory())
    try:
        out = run_agent(body.message, session)
    except Exception as exc:  # e.g. the embedding model could not be loaded
        raise HTTPException(status_code=503, detail=f"The agent could not run: {type(exc).__name__}")
    return {"session_id": body.session_id, "answer": out["answer"], "rule": out["rule"], "tools": out["tools"],
            "memory": out["memory"], "trace": out["trace"]}