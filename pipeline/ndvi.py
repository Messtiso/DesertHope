"""
ndvi.py
Computes NDVI from Sentinel-2 bands and derives sustainability scores per pivot.
"""

import numpy as np
import xarray as xr
import pandas as pd
from pyproj import Transformer


# Sentinel-2 Collection 1 offset correction (applied after Jan 2022)
# Bands are stored as uint16 with a +1000 offset in newer processing baselines
S2_OFFSET = 1000
S2_OFFSET_DATE = np.datetime64("2022-01-01")


def compute_ndvi(ds: xr.Dataset, apply_offset: bool = True) -> xr.DataArray:
    """
    Compute NDVI = (NIR - Red) / (NIR + Red) from a Sentinel-2 dataset.
    - Uses B08 (NIR) and B04 (Red)
    - Applies +1000 reflectance offset correction for post-Jan 2022 data
    - Masks pixels where n_obs == 0 (no clear observations)
    - Clips result to [-1, 1]
    Returns an xr.DataArray with dims (time, y, x).
    """
    nir = ds["B08"].astype(np.float32)
    red = ds["B04"].astype(np.float32)

    if apply_offset:
        # Apply offset only to timesteps after Jan 2022
        mask_post = ds.time >= S2_OFFSET_DATE
        nir = xr.where(mask_post, nir - S2_OFFSET, nir)
        red = xr.where(mask_post, red - S2_OFFSET, red)

    # Avoid division by zero
    denom = nir + red
    ndvi = xr.where(denom != 0, (nir - red) / denom, np.nan)

    # Mask no-data pixels
    ndvi = xr.where(ds["n_obs"] > 0, ndvi, np.nan)

    # Clip to valid NDVI range
    ndvi = ndvi.clip(-1.0, 1.0)
    ndvi.name = "ndvi"
    return ndvi


def extract_pivot_ndvi(
    ndvi: xr.DataArray,
    cx: float,
    cy: float,
    radius_m: float,
) -> xr.DataArray:
    """
    Extract mean NDVI time series for a circular pivot field.
    cx, cy: pivot centre in UTM metres (same CRS as the zarr)
    radius_m: pivot radius in metres
    Returns a 1D DataArray with dim (time,).
    """
    x = ndvi.x.values
    y = ndvi.y.values
    xx, yy = np.meshgrid(x, y)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    mask = xr.DataArray(dist <= radius_m, dims=["y", "x"],
                        coords={"y": ndvi.y, "x": ndvi.x})

    # Mean over the pivot disk, ignoring nan
    series = ndvi.where(mask).mean(dim=["y", "x"], skipna=True)
    series.name = "mean_ndvi"
    return series


def score_pivot(ndvi_series: xr.DataArray) -> dict:
    """
    Compute sustainability metrics from a pivot NDVI time series.
    Returns a dict with:
      - sustainability_score (0–100)
      - mean_ndvi
      - volatility
      - trend_slope  (NDVI units per year)
      - critical_year (projected year mean NDVI reaches 0 on the current trend, or None)
      - health_label  (Healthy / Moderate / Stressed / Critical)
    """
    values = ndvi_series.values
    times  = ndvi_series.time.values

    # Drop NaN
    valid  = ~np.isnan(values)
    if valid.sum() < 3:
        return _empty_score()

    v = values[valid]
    t = times[valid]

    mean_ndvi  = float(np.mean(v))
    volatility = float(np.std(v))

    # Sustainability score: reward high mean, penalise instability
    score = float(np.clip(mean_ndvi * 100 - volatility * 50, 0, 100))

    # Linear trend in NDVI per year
    years = np.array([(np.datetime64(ti, "Y") - np.datetime64("2017", "Y"))
                      for ti in t], dtype=float)
    if len(years) >= 2 and years.max() - years.min() > 0:
        slope = float(np.polyfit(years, v, 1)[0])
    else:
        slope = 0.0

    # Project critical year (when score would reach 0)
    critical_year = None
    if slope < 0 and mean_ndvi > 0:
        years_to_zero = mean_ndvi / abs(slope)
        critical_year = int(2017 + years_to_zero)

    # Health label
    if score >= 65:
        label = "Healthy"
    elif score >= 45:
        label = "Moderate"
    elif score >= 25:
        label = "Stressed"
    else:
        label = "Critical"

    return {
        "sustainability_score": round(score, 1),
        "mean_ndvi": round(mean_ndvi, 4),
        "volatility": round(volatility, 4),
        "trend_slope": round(slope, 6),
        "critical_year": critical_year,
        "health_label": label,
    }


def _empty_score() -> dict:
    return {
        "sustainability_score": 0.0,
        "mean_ndvi": np.nan,
        "volatility": np.nan,
        "trend_slope": np.nan,
        "critical_year": None,
        "health_label": "Unknown",
    }


def utm_to_latlon(x: float, y: float, epsg: int = 32637) -> tuple[float, float]:
    """
    Convert UTM coordinates to lat/lon (WGS84).
    Default EPSG 32637 = UTM Zone 37N, covers central Saudi Arabia.
    Returns (lat, lon).
    """
    transformer = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(x, y)
    return lat, lon


def build_pivot_timeseries_df(ndvi_series: xr.DataArray) -> pd.DataFrame:
    """
    Convert an NDVI time series DataArray to a clean DataFrame for plotting.
    Returns DataFrame with columns: date, ndvi
    """
    df = ndvi_series.to_dataframe(name="ndvi").reset_index()
    df = df.rename(columns={"time": "date"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["ndvi"])
    return df