"""
tests/test_m1_chart.py

The Country Emissions line chart (api/m1_chart.py) and its country list
(data/export_m1_countries.py). Uses a model fitted on tests/sample_data.
"""
import json

import pytest

from api import service
from api.m1_chart import emission_path, part_of_change
from climate_models.m1_model import M1GrowthModel

ARGS = dict(co2_last_mt=2800.0, population_change_pct=8.0, income_change_pct=60.0, years_ahead=10)


@pytest.fixture(scope="module")
def model(m1):
    return M1GrowthModel(step=5).fit(m1)


def test_spreading_the_change_evenly():
    assert part_of_change(8.0, 10, 10) == pytest.approx(8.0)       # all years = the whole change
    assert part_of_change(8.0, 0, 10) == pytest.approx(0.0)
    half = part_of_change(21.0, 1, 2)                               # 21% over 2 years = 10% a year
    assert half == pytest.approx(10.0)


def test_last_point_is_the_ordinary_prediction(model):
    path = emission_path(model, **ARGS)
    single = service.predict_country_emissions(model, **ARGS)
    assert path["your_scenario"][-1] == pytest.approx(single["co2_mt"])


def test_three_lines_one_point_per_year(model):
    path = emission_path(model, **ARGS)
    assert path["years_ahead"] == list(range(1, 11))
    for key in ("your_scenario", "income_flat", "no_change"):
        assert len(path[key]) == 10
    assert set(path["no_change"]) == {2800.0}
    assert path["tested_years_ahead"] == 12


def test_income_flat_is_the_same_as_asking_with_zero_income_change(model):
    path = emission_path(model, **ARGS)
    flat = service.predict_country_emissions(model, 2800.0, 8.0, 0.0, 10)
    assert path["income_flat"][-1] == pytest.approx(flat["co2_mt"])


def test_country_list_copies_the_table(m1, tmp_path):
    from data import export_m1_countries as X
    data = tmp_path / "m1.csv"
    m1.to_csv(data, index=False)
    out = tmp_path / "countries.json"
    assert X.main(["--data", str(data), "--out", str(out)]) == 0
    content = json.loads(out.read_text())
    assert len(content["countries"]) == m1.country.nunique()
    india = next(c for c in content["countries"] if c["country"] == "India")
    last = m1[m1.country == "India"].sort_values("year").iloc[-1]
    assert india["last_year"] == int(last.year)
    assert india["co2_last_mt"] == pytest.approx(float(last.co2), abs=1e-3)
    assert india["history"][0][0] >= X.HISTORY_FROM
    assert india["history"][-1][1] == pytest.approx(india["co2_last_mt"])


def test_missing_data_says_so(tmp_path, capsys):
    from data import export_m1_countries as X
    assert X.main(["--data", str(tmp_path / "nope.csv"), "--out", str(tmp_path / "o.json")]) == 2
    assert "dvc pull" in capsys.readouterr().out
