"""
api/m1_chart_router.py

POST /m1/path: the yearly points for the Country Emissions line chart.
Read-only and NOT logged to the prediction log (see api/m1_chart.py for why).
Switched on in main.py with app.include_router(..., prefix="/m1").
"""
from typing import List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from api import model_store
from api.m1_chart import emission_path
from api.schemas import CountryEmissionsRequest

router = APIRouter()


class M1PathResponse(BaseModel):
    years_ahead: List[int]
    your_scenario: List[float]
    income_flat: List[float]
    no_change: List[float]
    tested_years_ahead: int
    assumption: str
    served_model: str
    served_version: str


@router.post("/path", response_model=M1PathResponse)
def m1_path(req: CountryEmissionsRequest):
    """Same inputs and limits as POST /predict/country_emissions."""
    try:
        model, info = model_store.get("m1")
    except KeyError:
        raise HTTPException(status_code=503, detail="model 'm1' is not loaded")
    return {**emission_path(model, **req.model_dump()),
            "served_model": info["name"], "served_version": info["version"]}
