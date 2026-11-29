"""Fast unit tests on synthetic data - no raw CSV or trained models needed.

    python -m pytest -q
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src import features as fx  # noqa: E402
from src import forecast as fc  # noqa: E402
from src import weather as wx  # noqa: E402
from src.models import metrics  # noqa: E402


@pytest.fixture(scope="module")
def synth():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2021-01-01", "2023-03-31", freq="D")
    beats = [111, 222, 333]
    rows = []
    for i, b in enumerate(beats):
        lam = 2 + i + np.sin(np.arange(len(dates)) * 2 * np.pi / 7)
        rows.append(pd.DataFrame({"Beat": b, "Date": dates, "total": rng.poisson(np.clip(lam, 0.1, None))}))
    panel = pd.concat(rows, ignore_index=True)
    weather = pd.DataFrame({"Date": dates, "TMAX": 10.0, "TMIN": 0.0, "PRCP": 0.0})
    clim = wx.climatology(weather)
    codes = {b: i for i, b in enumerate(beats)}
    cmap = {111: 0, 222: 0, 333: 1}
    bm = panel.groupby("Beat")["total"].mean().to_dict()
    return panel, weather, clim, codes, cmap, bm


def test_lag_features_are_strictly_past(synth):
    panel = synth[0]
    df = panel[panel["Beat"] == 111].sort_values("Date").reset_index(drop=True)
    df = fx.add_lag_features(df, "total")
    i = 400
    assert df.loc[i, "lag_1"] == df.loc[i - 1, "total"]
    assert df.loc[i, "lag_364"] == df.loc[i - 364, "total"]
    assert np.isclose(df.loc[i, "roll_mean_7"], df.loc[i - 7:i - 1, "total"].mean())
    assert np.isclose(df.loc[i, "same_wday_mean_4"],
                      df.loc[[i - 7, i - 14, i - 21, i - 28], "total"].mean())


def test_lags_do_not_cross_beats(synth):
    panel = synth[0].sort_values(["Beat", "Date"]).reset_index(drop=True)
    df = fx.add_lag_features(panel.copy(), "total")
    first_of_second_beat = df.index[df["Beat"] == 222][0]
    assert np.isnan(df.loc[first_of_second_beat, "lag_1"])


def test_recursive_forecast_ignores_future_observations(synth):
    panel, weather, clim, codes, cmap, bm = synth
    ff = fx.build_feature_frame(panel, "total", bm, codes, weather, clim, cmap)
    ff = ff[ff["Date"] < "2023-01-01"]
    model = lgb.LGBMRegressor(objective="poisson", n_estimators=30, verbose=-1)
    model.fit(ff[fx.FEATURES], ff["total"], categorical_feature=fx.CATEGORICAL)
    start = pd.Timestamp("2023-02-01")
    args = ("total", [111, 222, 333], start, 7, lambda c: model, codes, bm, cmap, weather, clim)

    a = fc.recursive_forecast(panel, *args)
    poisoned = panel.copy()
    poisoned.loc[poisoned["Date"] >= start, "total"] = 999
    b = fc.recursive_forecast(poisoned, *args)
    assert len(a) == 3 * 7
    assert np.allclose(a["pred"], b["pred"]), "forecast must not read data on/after the origin"
    assert (a["pred"] >= 0).all()


def test_recursive_forecast_bridges_gap_after_data_end(synth):
    panel, weather, clim, codes, cmap, bm = synth
    ff = fx.build_feature_frame(panel, "total", bm, codes, weather, clim, cmap)
    model = lgb.LGBMRegressor(objective="poisson", n_estimators=20, verbose=-1)
    model.fit(ff[fx.FEATURES], ff["total"], categorical_feature=fx.CATEGORICAL)
    start = panel["Date"].max() + pd.Timedelta(days=10)
    out = fc.recursive_forecast(panel, "total", [111], start, 5, lambda c: model, codes, bm,
                                cmap, weather, clim)
    assert list(out["Date"]) == list(pd.date_range(start, periods=5))
    assert out["weather_is_climatology"].all()


def test_metrics_handle_zero_counts():
    m = metrics(np.array([0, 0, 2]), np.array([0, 1, 2]))
    assert np.isclose(m["MAE"], 1 / 3)
    assert np.isclose(m["SMAPE_%"], 100 * (0 + 2 + 0) / 3)


def test_feature_list_has_no_duplicates():
    assert len(fx.FEATURES) == len(set(fx.FEATURES))
    assert set(fx.CATEGORICAL) <= set(fx.FEATURES)
    assert all(f in fx.FEATURE_LABELS for f in fx.FEATURES)
