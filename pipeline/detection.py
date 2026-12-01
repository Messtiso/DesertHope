"""
detection.py
Auto-detects centre-pivot irrigation circles from Sentinel-2 NDVI data.
Uses a composite NDVI image + Hough circle transform to find circular
high-vegetation regions characteristic of pivot irrigation.
"""

import numpy as np
import xarray as xr
from skimage.transform import hough_circle, hough_circle_peaks
from skimage.feature import canny
from skimage.filters import gaussian
from skimage import exposure
from scipy.ndimage import binary_fill_holes
from dataclasses import dataclass


# ── Detection parameters (tune if needed) ─────────────────────────────────────
MIN_RADIUS_PX  = 10    # minimum pivot radius in pixels (~100 m at 10 m res)
MAX_RADIUS_PX  = 80    # maximum pivot radius in pixels (~800 m)
HOUGH_THRESHOLD = 0.4  # fraction of circle circumference that must be detected
MIN_NDVI_MEAN  = 0.05  # minimum mean NDVI inside circle to count as vegetation
MAX_PIVOTS     = 200   # cap to avoid runaway detection on noisy data


@dataclass
class Pivot:
    """Represents a single detected centre-pivot irrigation field."""
    id: int
    cx_px: int         # centre column (pixel)
    cy_px: int         # centre row (pixel)
    radius_px: int     # radius in pixels
    cx_utm: float      # centre x in UTM metres
    cy_utm: float      # centre y in UTM metres
    radius_m: float    # radius in metres
    lat: float         # centre latitude (WGS84)
    lon: float         # centre longitude (WGS84)
    mean_ndvi: float   # mean NDVI inside the circle at detection time


def build_composite_ndvi(ndvi: xr.DataArray, percentile: float = 90,
                         tile_size: int = 256) -> np.ndarray:
    """
    Build a single composite NDVI image from the time series.
    Processes in spatial tiles to avoid OOM on large zarr arrays.
    Returns a 2D float32 array (y, x).
    """
    print("Building composite NDVI image for detection (tiled)...")
    ny = len(ndvi.y)
    nx = len(ndvi.x)
    composite = np.zeros((ny, nx), dtype=np.float32)

    total = ((ny + tile_size - 1) // tile_size) * ((nx + tile_size - 1) // tile_size)
    done = 0

    for yi in range(0, ny, tile_size):
        y_end = min(yi + tile_size, ny)
        for xi in range(0, nx, tile_size):
            x_end = min(xi + tile_size, nx)
            tile = ndvi.isel(y=slice(yi, y_end), x=slice(xi, x_end))
            arr = tile.values.astype(np.float32)
            arr = np.nan_to_num(arr, nan=0.0)
            composite[yi:y_end, xi:x_end] = np.percentile(arr, percentile, axis=0)
            done += 1
            if done % 20 == 0:
                print(f"  Composite: {done}/{total} tiles done")

    print("Composite complete.")
    return composite


def detect_pivots(
    ndvi: xr.DataArray,
    composite: np.ndarray | None = None,
    min_radius_px: int = MIN_RADIUS_PX,
    max_radius_px: int = MAX_RADIUS_PX,
) -> list[Pivot]:
    """
    Main detection function. Given a Sentinel-2 NDVI DataArray, finds all
    centre-pivot circles in the scene.

    Args:
        ndvi: NDVI DataArray with dims (time, y, x)
        composite: optional pre-computed composite image (skips recompute)
        min_radius_px: smallest pivot radius to search for (pixels)
        max_radius_px: largest pivot radius to search for (pixels)

    Returns:
        List of Pivot dataclasses, sorted by mean composite NDVI (highest first).
    """
    if composite is None:
        composite = build_composite_ndvi(ndvi)

    print(f"Composite shape: {composite.shape}, value range: "
          f"[{composite.min():.3f}, {composite.max():.3f}]")

    # ── Step 1: Enhance contrast for edge detection ────────────────────────────
    img = exposure.rescale_intensity(composite, in_range=(0, composite.max()))
    img = gaussian(img, sigma=2)  # smooth noise

    # ── Step 2: Edge detection ─────────────────────────────────────────────────
    edges = canny(img, sigma=3, low_threshold=0.05, high_threshold=0.15)
    print(f"Edge pixels: {edges.sum()}")

    # ── Step 3: Hough circle transform ────────────────────────────────────────
    radii  = np.arange(min_radius_px, max_radius_px + 1, 2)
    hough_res = hough_circle(edges, radii)

    accums, cx_arr, cy_arr, radius_arr = hough_circle_peaks(
        hough_res, radii,
        min_xdistance=min_radius_px * 2,
        min_ydistance=min_radius_px * 2,
        threshold=HOUGH_THRESHOLD * np.max(hough_res),
        num_peaks=MAX_PIVOTS,
    )
    print(f"Hough candidates: {len(cx_arr)}")

    # ── Step 4: Filter by vegetation content ──────────────────────────────────
    x_coords = ndvi.x.values
    y_coords = ndvi.y.values
    px_size  = abs(float(x_coords[1] - x_coords[0]))  # metres per pixel

    pivots = []
    for i, (cy_px, cx_px, r_px) in enumerate(zip(cy_arr, cx_arr, radius_arr)):
        # Check bounds
        if (cy_px - r_px < 0 or cy_px + r_px >= composite.shape[0] or
                cx_px - r_px < 0 or cx_px + r_px >= composite.shape[1]):
            continue

        # Mask pixels inside this circle
        yy, xx = np.ogrid[:composite.shape[0], :composite.shape[1]]
        mask = (xx - cx_px) ** 2 + (yy - cy_px) ** 2 <= r_px ** 2
        mean_ndvi = float(composite[mask].mean())

        if mean_ndvi < MIN_NDVI_MEAN:
            continue  # background / desert, not a crop circle

        # Convert pixel → UTM
        cx_utm = float(x_coords[cx_px]) if cx_px < len(x_coords) else 0.0
        cy_utm = float(y_coords[cy_px]) if cy_px < len(y_coords) else 0.0
        radius_m = r_px * px_size

        # Convert UTM → lat/lon
        from pipeline.ndvi import utm_to_latlon
        lat, lon = utm_to_latlon(cx_utm, cy_utm)

        pivots.append(Pivot(
            id=len(pivots),
            cx_px=int(cx_px),
            cy_px=int(cy_px),
            radius_px=int(r_px),
            cx_utm=cx_utm,
            cy_utm=cy_utm,
            radius_m=radius_m,
            lat=lat,
            lon=lon,
            mean_ndvi=round(mean_ndvi, 4),
        ))

    print(f"Valid pivots after vegetation filter: {len(pivots)}")
    pivots.sort(key=lambda p: p.mean_ndvi, reverse=True)
    return pivots


def pivots_to_records(pivots: list[Pivot]) -> list[dict]:
    """Convert a list of Pivot objects to a list of plain dicts for JSON/DataFrame use."""
    return [
        {
            "id": p.id,
            "lat": p.lat,
            "lon": p.lon,
            "cx_utm": p.cx_utm,
            "cy_utm": p.cy_utm,
            "radius_m": p.radius_m,
            "mean_ndvi": p.mean_ndvi,
        }
        for p in pivots
    ]