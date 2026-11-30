"""
tests/test_m3_chart.py

The India Temperature page's natural vs CO2 split (api/m3_chart.py) and its grid
export (data/export_m3_frontend.py). Uses a model fitted on tests/sample_data.
"""
import json

import pytest

from api import service
from api.m3_chart import inputs_table, split
from climate_models.m3_model import INPUT_COLS, MODELS, TARGET, M3Model

ROW = {"lat": 26.9, "lon": 75.8, "year": 2030, "month": 5, "co2_ppm": 440.0,
       "nino_lag1": 1.2, "nino_lag3": 0.8, "nino_lag6": 0.1, "nino_prev12_mean": 0.5}


@pytest.fixture(scope="module")
def model(m3):
    return M3Model(**MODELS["linear_co2"]).fit(m3[INPUT_COLS], m3[TARGET])


def test_inputs_match_the_api_exactly():
    one = service.india_temperature_inputs(**ROW)
    many = inputs_table([ROW, {**ROW, "lat": 8.6, "month": 12}])
    assert list(many.columns) == list(one.columns)
    assert many.iloc[0]["cell_id"] == one.iloc[0]["cell_id"] == "26.5_75.5"
    for c in INPUT_COLS:
        if c not in ("cell_id", "cum_emissions_gtco2"):
            assert float(many.iloc[0][c]) == pytest.approx(float(one.iloc[0][c]))


def test_with_co2_is_the_ordinary_prediction(model):
    out = split(model, [ROW], natural_co2_ppm=311.0)
    single = service.predict_india_temperature(model, **ROW)["anomaly_degc"]
    assert out["with_co2"][0] == pytest.approx(single, abs=1e-3)


def test_natural_holds_co2_and_keeps_everything_else(model):
    out = split(model, [ROW], natural_co2_ppm=311.0)
    same_at_311 = service.predict_india_temperature(model, **{**ROW, "co2_ppm": 311.0})["anomaly_degc"]
    assert out["natural"][0] == pytest.approx(same_at_311, abs=1e-3)
    assert out["co2_part"][0] == pytest.approx(out["with_co2"][0] - out["natural"][0], abs=2e-3)


def test_more_co2_means_a_bigger_co2_part(model):
    out = split(model, [ROW, {**ROW, "co2_ppm": 500.0}], natural_co2_ppm=311.0)
    assert out["co2_part"][1] > out["co2_part"][0] > 0


def test_missing_el_nino_means_neutral(model):
    bare = {k: ROW[k] for k in ("lat", "lon", "year", "month", "co2_ppm")}
    out = split(model, [bare], natural_co2_ppm=311.0)
    neutral = service.predict_india_temperature(model, **bare)["anomaly_degc"]
    assert out["with_co2"][0] == pytest.approx(neutral, abs=1e-3)


def test_a_model_on_cumulative_emissions_is_refused(m3):
    cum = M3Model(**MODELS["linear_cum_emissions"]).fit(m3[INPUT_COLS], m3[TARGET])
    with pytest.raises(ValueError):
        split(cum, [ROW], natural_co2_ppm=311.0)


def test_grid_export(m3, tmp_path):
    from data import export_m3_frontend as X
    data = tmp_path / "m3.csv"
    m3.to_csv(data, index=False)
    out = tmp_path / "grid.json"
    assert X.main(["--data", str(data), "--out", str(out)]) == 0
    g = json.loads(out.read_text())
    assert len(g["squares"]) == m3.cell_id.nunique()
    assert g["years"][0] == int(m3.year.min())
    assert len(g["months"]) == m3.groupby(["year", "month"]).ngroups
    # a yearly value is the mean of the 12 measured months
    cell = g["squares"][0]["cell"]
    y0 = g["years"][0]
    rows = m3[(m3.cell_id == cell) & (m3.year == y0)]
    if len(rows) == 12:
        assert g["measured"][cell][0] == pytest.approx(rows.tmean_anom.mean(), abs=1e-3)
    assert g["natural_co2_ppm"] == pytest.approx(float(m3[m3.year == y0].co2_ppm.iloc[0]), abs=0.01)


def test_places_use_their_own_square_or_the_nearest(m3):
    from data import export_m3_frontend as X
    squares = [{"cell": "26.5_75.5", "lat": 26.5, "lon": 75.5}, {"cell": "10.5_76.5", "lat": 10.5, "lon": 76.5}]
    kept, left_out = X.match_places(squares, [("Jaipur", "Rajasthan", 26.91, 75.79),
                                              ("Near", "x", 27.2, 76.1),
                                              ("Far", "x", 20.0, 90.0)])
    assert kept[0]["cell"] == "26.5_75.5" and kept[0]["own_square"]
    assert kept[1]["cell"] == "26.5_75.5" and not kept[1]["own_square"] and kept[1]["lat"] == 26.5
    assert left_out == ["Far"]


def test_missing_data_says_so(tmp_path, capsys):
    from data import export_m3_frontend as X
    assert X.main(["--data", str(tmp_path / "nope.csv"), "--out", str(tmp_path / "o.json")]) == 2
    assert "dvc pull" in capsys.readouterr().out
