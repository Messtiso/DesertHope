"""
loader.py
Loads Sentinel-2, Sentinel-1, and GeoTIFF annual data from local disk.
Paths are resolved from the DESERT_HOPE_DATA environment variable (default: ./data).
"""

import os
from pathlib import Path
import xarray as xr
import rasterio
import numpy as np

# ── Root path ──────────────────────────────────────────────────────────────────
# Set the DESERT_HOPE_DATA environment variable to point at your data folder.
# Defaults to ./data in the project root.
DATA_ROOT = Path(
    os.environ.get("DESERT_HOPE_DATA", Path(__file__).resolve().parent.parent / "data")
)

S2_ZARR   = DATA_ROOT / "sentinel2"   / "E_saudi_arabia_aquifer" / "2017-01-01_2025-12-31" / "cube.zarr"
S1_ZARR   = DATA_ROOT / "sentinel1_mpc" / "E_saudi_arabia_aquifer" / "2017-01-01_2025-12-31" / "cube.zarr"
GEOTIFF_DIR = DATA_ROOT / "E_saudi_arabia_aquifer" / "annual"

GEOTIFF_YEARS = list(range(2017, 2026))  # 2017 – 2025


def load_sentinel2() -> xr.Dataset:
    """
    Load the Sentinel-2 zarr cube.
    Returns an xarray Dataset with dimensions (time, y, x) and variables
    B02, B03, B04, B08, n_obs (plus other bands).
    Coordinates y/x are in UTM metres (EPSG:32637 for this region).
    """
    ds = xr.open_zarr(str(S2_ZARR), chunks={"time": 1})
    return ds


def load_sentinel1() -> xr.Dataset:
    """
    Load the Sentinel-1 zarr cube.
    Returns an xarray Dataset with dimensions (time, y, x) and variables
    vv, vh, n_obs covering 2017-01 to 2018-12.
    """
    ds = xr.open_zarr(str(S1_ZARR), chunks={"time": 1})
    return ds


def load_geotiff_year(year: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Load a single annual GeoTIFF.
    Returns (band1, band2, profile) where:
      - band1: primary data array (float64, shape HxW)
      - band2: secondary array (uncertainty / second variable)
      - profile: rasterio metadata dict (includes transform, crs)
    nodata (-inf) is replaced with np.nan.
    """
    path = GEOTIFF_DIR / str(year) / f"sentinel1_E_saudi_arabia_aquifer_{year}.tif"
    if not path.exists():
        raise FileNotFoundError(f"GeoTIFF not found: {path}")

    with rasterio.open(path) as src:
        profile = src.profile
        band1 = src.read(1).astype(np.float64)
        band2 = src.read(2).astype(np.float64)

    # Replace nodata (-inf) with nan
    band1[~np.isfinite(band1)] = np.nan
    band2[~np.isfinite(band2)] = np.nan

    return band1, band2, profile


def load_all_geotiffs() -> dict:
    """
    Load all annual GeoTIFFs into a dict keyed by year.
    Returns: { 2017: (band1, band2, profile), 2018: ..., ... }
    Missing years are skipped with a warning.
    """
    result = {}
    for year in GEOTIFF_YEARS:
        try:
            result[year] = load_geotiff_year(year)
        except FileNotFoundError as e:
            print(f"Warning: {e}")
    return result


def get_spatial_bounds(ds: xr.Dataset) -> dict:
    """
    Extract spatial bounding box from a zarr dataset.
    Returns dict with x_min, x_max, y_min, y_max in UTM metres.
    """
    return {
        "x_min": float(ds.x.min()),
        "x_max": float(ds.x.max()),
        "y_min": float(ds.y.min()),
        "y_max": float(ds.y.max()),
    }