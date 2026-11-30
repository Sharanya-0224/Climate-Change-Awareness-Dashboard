"""
api/m3_chart_router.py

POST /m3/split: Model 3's answer with real CO2 and with CO2 held at an early level,
for many rows at once (city chart, future path, heat map).
Read-only and NOT logged to the prediction log (see api/m3_chart.py for why).
Switched on in main.py with app.include_router(..., prefix="/m3").
"""
from typing import List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from api import limits as L
from api import model_store
from api.m3_chart import MAX_ROWS, split
from api.schemas import IndiaTemperatureRequest

router = APIRouter()


class M3SplitRequest(BaseModel):
    # every row has the same inputs and limits as POST /predict/india_temperature
    rows: List[IndiaTemperatureRequest] = Field(..., min_length=1, max_length=MAX_ROWS)
    natural_co2_ppm: float = Field(..., ge=L.CO2_PPM_MIN, le=L.CO2_PPM_MAX,
                                   description="CO2 level for the natural-only line (the page sends 1951's)")


class M3SplitResponse(BaseModel):
    with_co2: List[float]
    natural: List[float]
    co2_part: List[float]
    natural_co2_ppm: float
    trained_co2_ppm_max: float
    served_model: str
    served_version: str


@router.post("/split", response_model=M3SplitResponse)
def m3_split(req: M3SplitRequest):
    try:
        model, info = model_store.get("m3")
    except KeyError:
        raise HTTPException(status_code=503, detail="model 'm3' is not loaded")
    try:
        out = split(model, [r.model_dump() for r in req.rows], req.natural_co2_ppm)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {**out, "served_model": info["name"], "served_version": info["version"]}
