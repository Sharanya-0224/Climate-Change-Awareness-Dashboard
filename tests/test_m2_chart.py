"""
tests/test_m2_chart.py

The CO2 Growth page's natural vs human split (api/m2_chart.py) and its year list
(data/export_m2_years.py). Uses a model fitted on tests/sample_data.
"""
import json

import pytest
from sklearn.linear_model import LinearRegression

from api import service
from api.m2_chart import split

ROW = {"total_emissions_gtc": 11.0, "nino34": 1.5, "nino34_lag1": 0.5}


@pytest.fixture(scope="module")
def model(m2):
    return LinearRegression().fit(m2[service.M2_FEATURES], m2["growth_ppm"])


def test_with_el_nino_is_the_ordinary_prediction(model):
    out = split(model, [ROW])
    assert out["with_el_nino"][0] == service.predict_co2_growth(model, 11.0, 1.5, 0.5)["co2_growth_ppm"]


def test_neutral_is_the_same_emissions_with_el_nino_zero(model):
    out = split(model, [ROW])
    assert out["neutral_el_nino"][0] == service.predict_co2_growth(model, 11.0, 0.0, 0.0)["co2_growth_ppm"]
    assert out["el_nino_part"][0] == pytest.approx(out["with_el_nino"][0] - out["neutral_el_nino"][0], abs=1e-3)


def test_a_neutral_year_has_no_el_nino_part(model):
    out = split(model, [{"total_emissions_gtc": 9.0, "nino34": 0.0, "nino34_lag1": 0.0}])
    assert out["el_nino_part"] == [0.0]


def test_one_answer_per_row(model):
    rows = [ROW, {"total_emissions_gtc": 5.0}]            # missing El Nino = neutral, as in the API
    out = split(model, rows)
    assert len(out["with_el_nino"]) == len(out["neutral_el_nino"]) == 2
    assert out["el_nino_part"][1] == 0.0


def test_year_list_copies_the_table(m2, tmp_path):
    from data import export_m2_years as X
    data = tmp_path / "m2.csv"
    m2.to_csv(data, index=False)
    out = tmp_path / "years.json"
    assert X.main(["--data", str(data), "--out", str(out)]) == 0
    years = json.loads(out.read_text())["years"]
    assert len(years) == len(m2)
    first = m2.sort_values("year").iloc[0]
    assert years[0]["year"] == int(first.year)
    assert years[0]["growth_ppm"] == pytest.approx(float(first.growth_ppm), abs=1e-3)
    assert years[0]["total_emissions_gtc"] == pytest.approx(float(first.total_emissions), abs=1e-4)


def test_missing_data_says_so(tmp_path, capsys):
    from data import export_m2_years as X
    assert X.main(["--data", str(tmp_path / "nope.csv"), "--out", str(tmp_path / "o.json")]) == 2
    assert "dvc pull" in capsys.readouterr().out
