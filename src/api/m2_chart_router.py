"""
api/m2_chart_router.py

POST /m2/split: El Nino's part and the emissions part of Model 2's answer.
Read-only and NOT logged to the prediction log (see api/m2_chart.py for why).
Switched on in main.py with app.include_router(..., prefix="/m2").
"""
from typing import List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from api import model_store
from api.m2_chart import MAX_ROWS, split
from api.schemas import CO2GrowthRequest

router = APIRouter()


class M2SplitRequest(BaseModel):
    # every row has the same inputs and limits as POST /predict/co2_growth
    rows: List[CO2GrowthRequest] = Field(..., min_length=1, max_length=MAX_ROWS)


class M2SplitResponse(BaseModel):
    with_el_nino: List[float]
    neutral_el_nino: List[float]
    el_nino_part: List[float]
    served_model: str
    served_version: str


@router.post("/split", response_model=M2SplitResponse)
def m2_split(req: M2SplitRequest):
    try:
        model, info = model_store.get("m2")
    except KeyError:
        raise HTTPException(status_code=503, detail="model 'm2' is not loaded")
    return {**split(model, [r.model_dump() for r in req.rows]),
            "served_model": info["name"], "served_version": info["version"]}
