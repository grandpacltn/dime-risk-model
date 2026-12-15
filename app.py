"""Dime Logistics late-delivery risk API.

Send a shipment's details at pickup, get back its risk score (0-100), risk band,
top risk drivers and the recommended supervisor action.

Run:   uvicorn app:app --reload
Docs:  http://127.0.0.1:8000/docs
"""
import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import dime_features as F

ROOT = Path(__file__).resolve().parent

# ---- Load everything once, when the API starts ----
MODEL = joblib.load(ROOT / "models" / "dime_risk_model.joblib")
META = json.load(open(ROOT / "models" / "features.json"))
TYPICAL = {c: (float(v) if c in F.NUM else v) for c, v in META["typical_values"].items()}
CUTS = META["risk_band_cutoffs"]
REF = F.load_reference(ROOT / "data" / "raw")
LANES = set(REF["lanes"]["Lane_ID"])
CARRIERS = set(REF["carriers"]["Carrier_ID"])
LANE_ORIGIN = REF["lanes"].set_index("Lane_ID")["Origin_Hub_ID"].to_dict()

# Each hub's local time zone (Joan's rule: APIs use UTC; SLA logic uses hub local time)
HUB_TZ = {"HB01": "America/Toronto", "HB02": "America/Toronto", "HB03": "America/Vancouver",
          "HB04": "America/Edmonton", "HB05": "America/Edmonton", "HB06": "America/Winnipeg",
          "HB07": "America/Toronto", "HB08": "America/Halifax", "HB09": "America/Regina",
          "HB10": "America/Toronto"}


# ---- Request / response shapes ----
class Shipment(BaseModel):
    shipment_id: Optional[str] = Field(None, examples=["SH-NEW-0001"])
    lane_id: str = Field(..., examples=["LN011"], description="Lane from Lane_Master, e.g. LN011 = Toronto -> Calgary")
    service_level: str = Field(..., examples=["Standard"], description="Express, Standard or Economy")
    carrier_id: str = Field(..., examples=["CR04"])
    promised_transit_days: int = Field(..., ge=1, examples=[4])
    weight_kg: float = Field(..., gt=0, examples=[12.5])
    parcel_count: int = Field(1, ge=1, examples=[1])
    pickup_datetime: datetime = Field(..., examples=["2026-09-01T14:30:00Z"],
                                      description="ISO 8601. With a time zone (e.g. Z for UTC) it is converted to the "
                                                  "origin hub's local time; without one it is taken as hub-local.")


class RiskResult(BaseModel):
    shipment_id: Optional[str]
    risk_score: float
    risk_band: str
    driver_1: str
    driver_2: str
    recommended_action: str


# ---- Core scoring logic ----
def to_hub_local(ts: datetime, lane_id: str) -> pd.Timestamp:
    """Convert a time-zone-aware timestamp to the origin hub's local time (naive)."""
    if ts.tzinfo is None:
        return pd.Timestamp(ts)
    hub = LANE_ORIGIN[lane_id]
    return pd.Timestamp(ts.astimezone(ZoneInfo(HUB_TZ[hub])).replace(tzinfo=None))


def score_shipments(shipments: List[Shipment]) -> List[RiskResult]:
    for s in shipments:
        if s.lane_id.strip().upper() not in LANES:
            raise HTTPException(422, f"Unknown lane_id '{s.lane_id}'")
        if s.carrier_id.strip().upper() not in CARRIERS:
            raise HTTPException(422, f"Unknown carrier_id '{s.carrier_id}'")
        if s.service_level.strip().title() not in ("Express", "Standard", "Economy"):
            raise HTTPException(422, "service_level must be Express, Standard or Economy")

    raw = pd.DataFrame([{
        "Shipment_ID": s.shipment_id,
        "Lane_ID": s.lane_id.strip().upper(),
        "Service_Level": s.service_level,
        "Carrier_ID": s.carrier_id,
        "Promised_Transit_Days": s.promised_transit_days,
        "Weight_kg": s.weight_kg,
        "Parcel_Count": s.parcel_count,
        "pickup_dt": to_hub_local(s.pickup_datetime, s.lane_id.strip().upper()),
    } for s in shipments])

    X = F.build_features(raw, REF)
    scores, contrib = F.explain(MODEL, X, TYPICAL)
    bands = F.risk_band(scores, CUTS)
    drivers = F.top_drivers(contrib)

    results = []
    for i in range(len(X)):
        d = drivers.iloc[i]
        d1 = d[0] if len(d) > 0 else "None notable"
        results.append(RiskResult(
            shipment_id=shipments[i].shipment_id,
            risk_score=round(float(scores[i]) * 100, 1),
            risk_band=str(bands[i]),
            driver_1=d1,
            driver_2=d[1] if len(d) > 1 else "",
            recommended_action="Business as usual" if bands[i] == "Low" else F.ACTIONS[d1]))
    return results


# ---- API ----
app = FastAPI(title="Dime Logistics: Late-Delivery Risk API",
              description="Scores a shipment at pickup for late-delivery risk (proof of concept on supplied extracts).",
              version="1.0")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api")
def api_info():
    return {"message": "Dime Logistics late-delivery risk API", "docs": "/docs", "health": "/health"}


@app.get("/api/options")
def options():
    """Lanes, carriers and risk-band cut-offs for the web form."""
    hubs = pd.read_csv(ROOT / "data" / "raw" / "Hub_Master.csv").set_index("Hub_ID")["City"]
    lanes = [{"id": r.Lane_ID, "origin": hubs[r.Origin_Hub_ID], "destination": hubs[r.Destination_Hub_ID],
              "distance_km": int(r.Distance_km), "corridor": r.Corridor, "standard_days": int(r.Standard_Promised_Days),
              "mode": r.Typical_Linehaul_Mode}
             for r in REF["lanes"].itertuples()]
    carriers = [{"id": r.Carrier_ID, "name": r.Carrier_Name, "type": r.Carrier_Type}
                for r in REF["carriers"].itertuples()]
    return {"lanes": lanes, "carriers": carriers,
            "cutoffs": {"high": round(CUTS["high"] * 100, 1), "medium": round(CUTS["medium"] * 100, 1)}}


@app.get("/health")
def health():
    return {"status": "ok", "model": META["model"], "trained_on": META["trained_on"]}


@app.post("/predict", response_model=RiskResult)
def predict(shipment: Shipment):
    return score_shipments([shipment])[0]


@app.post("/predict_batch", response_model=List[RiskResult])
def predict_batch(shipments: List[Shipment]):
    if not shipments:
        raise HTTPException(422, "Send at least one shipment")
    return score_shipments(shipments)