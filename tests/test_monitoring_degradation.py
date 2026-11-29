"""
tests/test_monitoring_degradation.py

Phase 3 step B4: the degradation experiment (a model that is not retrained).
Uses the small sample data, so it checks the method, not the real result.
"""
import numpy as np
import pytest

from climate_models.m3_model import INPUT_COLS, MODELS, TARGET, M3Model
from monitoring import degradation


def test_one_row_per_cutoff_and_same_test_years(m3):
    main, _ = degradation.run(m3, MODELS["linear_co2"])
    assert list(main["trained_up_to"]) == degradation.CUTOFFS
    assert set(main["test_years"]) == {"2011-2024"}          # every model judged on the same years
    assert main["rows"].nunique() == 1
    assert main["train_rows"].is_monotonic_increasing        # a later cutoff = more training data


def test_skill_matches_a_direct_calculation(m3):
    """The 2010 row must be the ordinary final exam: train <= 2010, test 2011-2024."""
    main, _ = degradation.run(m3, MODELS["linear_co2"], cutoffs=[2010])
    train, test = m3[m3.year <= 2010], m3[m3.year >= 2011]
    pred = M3Model(**MODELS["linear_co2"]).fit(train[INPUT_COLS], train[TARGET]).predict(test[INPUT_COLS])
    rmse = np.sqrt(np.mean((test[TARGET] - pred) ** 2))
    rmse_zero = np.sqrt(np.mean(test[TARGET] ** 2))
    assert main.loc[0, "skill_vs_zero_pct"] == pytest.approx((1 - rmse / rmse_zero) * 100)


def test_registered_only_if_both_gates_pass(m3):
    main, _ = degradation.run(m3, MODELS["linear_co2"])
    expected = main["gate_beats_baseline"] & main["gate_hit_rate"]
    assert list(main["would_be_registered"]) == list(expected)
    assert list(main["gate_beats_baseline"]) == list(main["skill_vs_zero_pct"] > 0)
    assert list(main["gate_hit_rate"]) == list(main["hit_share_within_0.2degC"] >= 0.5)


def test_periods_are_only_unseen_years(m3):
    _, periods = degradation.run(m3, MODELS["linear_co2"])
    for _, row in periods.iterrows():
        assert int(row["period"].split("-")[0]) > row["trained_up_to"]
    assert len(periods[periods.trained_up_to == 2010]) == 1   # only 2011-2024 is left
    assert len(periods[periods.trained_up_to == 1970]) == 5


def test_cutoff_inside_the_test_years_is_refused(m3):
    with pytest.raises(ValueError):
        degradation.run(m3, MODELS["linear_co2"], cutoffs=[2015])


def test_writes_the_files(m3, tmp_path):
    data = tmp_path / "m3.csv"
    m3.to_csv(data, index=False)
    assert degradation.main(["--data", str(data), "--out-dir", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "m3_degradation.csv").exists()
    assert (tmp_path / "out" / "m3_degradation_by_period.csv").exists()


def test_missing_data_says_so(tmp_path, capsys):
    assert degradation.main(["--data", str(tmp_path / "nope.csv")]) == 2
    assert "dvc pull" in capsys.readouterr().out
