import numpy as np
import pandas as pd
import pytest

from aqi_calc import BREAKS, NAMES, UNIT_FACTORS, category, daily_aqi, sub_indices, to_cpcb_units


def make_row(**overrides):
    base = {p: np.nan for p in BREAKS}
    base.update(overrides)
    return pd.DataFrame([base], index=pd.to_datetime(["2026-11-01"]))


def test_to_cpcb_units_applies_conversion_factors():
    df = make_row(pm25=100.0, pm10=120.0, no2=10.0, so2=5.0, o3=50.0, co=1000.0)
    conv = to_cpcb_units(df)
    assert conv.loc[df.index[0], "pm25"] == pytest.approx(100.0)
    assert conv.loc[df.index[0], "pm10"] == pytest.approx(120.0)
    assert conv.loc[df.index[0], "no2"] == pytest.approx(10.0 * UNIT_FACTORS["no2"])
    assert conv.loc[df.index[0], "so2"] == pytest.approx(5.0 * UNIT_FACTORS["so2"])
    assert conv.loc[df.index[0], "co"] == pytest.approx(1000.0 * UNIT_FACTORS["co"])


def test_sub_indices_at_exact_cpcb_breakpoints():
    df = make_row(pm25=60.0, pm10=250.0, no2=280.0, so2=1600.0, o3=1000.0, co=0.0)
    sub = sub_indices(df)
    row = sub.iloc[0]
    assert row["pm25"] == pytest.approx(100.0)
    assert row["pm10"] == pytest.approx(200.0)
    assert row["no2"] == pytest.approx(300.0)
    assert row["so2"] == pytest.approx(400.0)
    assert row["o3"] == pytest.approx(500.0)
    assert row["co"] == pytest.approx(0.0)


def test_sub_indices_midpoint_interpolation():
    df = make_row(pm25=45.0)  # halfway between 30 (AQI 50) and 60 (AQI 100)
    sub = sub_indices(df)
    assert sub.iloc[0]["pm25"] == pytest.approx(75.0)


def test_daily_aqi_selects_max_pollutant_and_main_driver():
    df = make_row(pm25=120.0, pm10=100.0)  # pm25->300, pm10->100
    res = daily_aqi(df)
    assert res.iloc[0]["aqi"] == 300
    assert res.iloc[0]["main_pollutant"] == "pm25"


def test_daily_aqi_requires_pm25_by_default():
    df = make_row(pm10=250.0)  # pm25 is NaN
    res_strict = daily_aqi(df, need_pm25=True)
    res_relaxed = daily_aqi(df, need_pm25=False)
    assert pd.isna(res_strict.iloc[0]["aqi"])
    assert pd.isna(res_strict.iloc[0]["main_pollutant"])
    assert res_relaxed.iloc[0]["aqi"] == 200
    assert res_relaxed.iloc[0]["main_pollutant"] == "pm10"


@pytest.mark.parametrize(
    "value,expected",
    [
        (0, "Good"),
        (50, "Good"),
        (51, "Satisfactory"),
        (100, "Satisfactory"),
        (101, "Moderate"),
        (200, "Moderate"),
        (201, "Poor"),
        (300, "Poor"),
        (301, "Very Poor"),
        (400, "Very Poor"),
        (401, "Severe"),
        (500, "Severe"),
    ],
)
def test_category_cpcb_boundaries(value, expected):
    cats = category(pd.Series([value]))
    assert str(cats.iloc[0]) == expected
    assert list(NAMES) == ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]


def test_category_out_of_range_is_nan():
    cats = category(pd.Series([-5, 501, np.nan]))
    assert cats.isna().all()
