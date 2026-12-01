"""
Unit tests for the Desert Hope pipeline.

These use small synthetic arrays, so they run without the Sentinel data cubes.
Run with:  pytest
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pipeline.ndvi import compute_ndvi, extract_pivot_ndvi, score_pivot
from pipeline.detection import detect_pivots


def make_s2_dataset(nir, red, times, n_obs=None):
    """Build a minimal Sentinel-2-like Dataset with dims (time, y, x)."""
    nir = np.asarray(nir, dtype=np.float32)
    red = np.asarray(red, dtype=np.float32)
    nt, ny, nx = nir.shape
    if n_obs is None:
        n_obs = np.ones_like(nir)
    coords = {
        "time": pd.to_datetime(times),
        "y": np.arange(ny) * -10.0,
        "x": np.arange(nx) * 10.0,
    }
    return xr.Dataset(
        {
            "B08": (("time", "y", "x"), nir),
            "B04": (("time", "y", "x"), red),
            "n_obs": (("time", "y", "x"), n_obs),
        },
        coords=coords,
    )


# ── compute_ndvi ──────────────────────────────────────────────────────────────

def test_ndvi_formula():
    ds = make_s2_dataset([[[3000.0]]], [[[1000.0]]], ["2020-06-01"])
    ndvi = compute_ndvi(ds)
    assert float(ndvi.squeeze()) == pytest.approx((3000 - 1000) / (3000 + 1000))


def test_ndvi_offset_applied_only_after_2022():
    # Same raw values before and after the offset date
    nir = np.full((2, 1, 1), 4000.0)
    red = np.full((2, 1, 1), 2000.0)
    ds = make_s2_dataset(nir, red, ["2021-06-01", "2023-06-01"])
    ndvi = compute_ndvi(ds).values.ravel()

    assert ndvi[0] == pytest.approx((4000 - 2000) / (4000 + 2000))
    assert ndvi[1] == pytest.approx((3000 - 1000) / (3000 + 1000))


def test_ndvi_masks_pixels_with_no_observations():
    ds = make_s2_dataset(
        [[[3000.0, 3000.0]]], [[[1000.0, 1000.0]]], ["2020-06-01"],
        n_obs=np.array([[[1, 0]]], dtype=np.float32),
    )
    values = compute_ndvi(ds).values.ravel()
    assert not np.isnan(values[0])
    assert np.isnan(values[1])


def test_ndvi_zero_denominator_is_nan():
    ds = make_s2_dataset([[[0.0]]], [[[0.0]]], ["2020-06-01"])
    assert np.isnan(float(compute_ndvi(ds).squeeze()))


# ── extract_pivot_ndvi ───────────────────────────────────────────────────────

def test_extract_pivot_ndvi_averages_only_inside_circle():
    # 5x5 grid: centre pixel 0.8, everything else 0.0
    data = np.zeros((1, 5, 5), dtype=np.float32)
    data[0, 2, 2] = 0.8
    ndvi = xr.DataArray(
        data, dims=("time", "y", "x"),
        coords={"time": pd.to_datetime(["2020-01-01"]),
                "y": np.arange(5) * 10.0, "x": np.arange(5) * 10.0},
    )
    # Radius 5 m around the centre pixel captures only that pixel
    series = extract_pivot_ndvi(ndvi, cx=20.0, cy=20.0, radius_m=5.0)
    assert float(series[0]) == pytest.approx(0.8)


# ── score_pivot ──────────────────────────────────────────────────────────────

def make_series(values, start="2017-06-01"):
    times = pd.date_range(start, periods=len(values), freq="YS-JUN")
    return xr.DataArray(np.asarray(values, dtype=float), dims="time",
                        coords={"time": times})


def test_score_pivot_healthy_stable_field():
    result = score_pivot(make_series([0.8] * 6))
    assert result["health_label"] == "Healthy"
    assert result["volatility"] == pytest.approx(0.0)
    assert result["critical_year"] is None


def test_score_pivot_declining_field_has_critical_year():
    result = score_pivot(make_series([0.6, 0.5, 0.4, 0.3, 0.2]))
    assert result["trend_slope"] < 0
    assert result["critical_year"] is not None
    assert result["critical_year"] > 2017


def test_score_pivot_score_is_clipped_to_0_100():
    result = score_pivot(make_series([0.0, 0.9, 0.0, 0.9, 0.0]))
    assert 0 <= result["sustainability_score"] <= 100


def test_score_pivot_too_few_points_returns_empty():
    result = score_pivot(make_series([0.5, np.nan, np.nan, 0.5]))
    assert result["health_label"] == "Unknown"
    assert result["sustainability_score"] == 0.0


# ── detect_pivots ────────────────────────────────────────────────────────────

def test_detect_pivots_finds_synthetic_circle():
    size = 200
    yy, xx = np.mgrid[:size, :size]
    composite = np.zeros((size, size), dtype=np.float32)
    composite[(xx - 100) ** 2 + (yy - 100) ** 2 <= 30 ** 2] = 0.7

    # detect_pivots only needs ndvi for its x/y coordinates when a composite is given
    ndvi = xr.DataArray(
        composite[np.newaxis], dims=("time", "y", "x"),
        coords={"time": pd.to_datetime(["2020-01-01"]),
                "y": 2_800_000 - np.arange(size) * 10.0,
                "x": 600_000 + np.arange(size) * 10.0},
    )
    pivots = detect_pivots(ndvi, composite=composite)

    assert len(pivots) >= 1
    best = pivots[0]
    assert abs(best.cx_px - 100) <= 3
    assert abs(best.cy_px - 100) <= 3
