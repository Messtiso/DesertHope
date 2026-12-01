# 🌿 Desert Hope – Satellite Monitoring of Desert Irrigation

[![Tests](https://github.com/Messtiso/DesertHope/actions/workflows/tests.yml/badge.svg)](https://github.com/Messtiso/DesertHope/actions/workflows/tests.yml)

An interactive dashboard that **automatically finds centre-pivot irrigation fields in satellite imagery** and scores how healthy and sustainable each one is over time.

Built for the Al-Ahsa region of eastern Saudi Arabia, where circular crop fields are watered from a shrinking underground aquifer. Desert Hope turns roughly nine years of Sentinel-1 and Sentinel-2 satellite data (2017–2025) into a map you can click: every detected field is coloured by health, and selecting one shows its vegetation history, trend and a projected "critical year" if it keeps declining.

> Started at my first hackathon, then rebuilt as a standalone application.

<!-- Add a screenshot of the running dashboard here:
![Desert Hope dashboard](images/dashboard.png)
-->

---

## What it does

- **Auto-detects pivot fields** – no manual labelling; circles are found with computer vision on a composite vegetation image
- **Scores every field (0–100)** – rewards strong, stable vegetation and penalises volatility
- **Projects decline** – fits a linear NDVI trend per field and estimates the year vegetation would reach zero
- **Interactive map** – fields drawn as circles coloured from green (healthy) to red (critical); click one to inspect it
- **Per-field time series** – NDVI history (Sentinel-2 optical) and radar backscatter (Sentinel-1 SAR)
- **Handles a large data cube** – lazy, chunked loading and tiled processing so the full dataset never has to fit in memory
- Dark / light theme

---

## How it works

```
Sentinel-2 zarr cube ──► NDVI per pixel per date ──► 90th-percentile composite image
                                                              │
                                                              ▼
                                  Gaussian smoothing ──► Canny edges ──► Hough circle transform
                                                                                │
                                                                                ▼
                                                 Filter circles by vegetation ──► Detected pivots
                                                                                │
                                         Per-pivot NDVI time series ◄───────────┘
                                                     │
                                                     ▼
                              Score · trend · critical year ──► Streamlit + Folium dashboard
```

1. **NDVI** – `(NIR − Red) / (NIR + Red)` from bands B08 and B04. Corrects the +1000 reflectance offset that ESA introduced in 2022 and masks pixels with no clear observation.
2. **Composite** – each pixel's 90th-percentile NDVI over time. Irrigated circles stand out sharply against desert. Computed in 256×256 tiles to avoid running out of memory.
3. **Detection** – Canny edge detection, then a Hough circle transform over radii of roughly 100 m to 800 m. Candidates whose interior isn't vegetated are discarded.
4. **Scoring** – for each field, a mean-NDVI time series is extracted from only its bounding box (lazy loading), then scored:
   `score = clip(mean_NDVI × 100 − volatility × 50, 0, 100)`
   Labels: **Healthy** ≥ 65 · **Moderate** ≥ 45 · **Stressed** ≥ 25 · **Critical** < 25.
5. **Dashboard** – Streamlit, with caching so detection runs once per session; Folium for the map; Plotly for charts.

---

## Tech stack

| Area | Tools |
|---|---|
| Geospatial data | xarray, zarr, rasterio, pyproj (UTM ↔ WGS84) |
| Computer vision | scikit-image (Canny, Hough transform), SciPy |
| Analysis | NumPy, pandas |
| Frontend | Streamlit, Folium, Plotly |
| Testing | pytest, GitHub Actions |

---

## Project structure

```
DesertHope/
├── app.py                 # Streamlit dashboard
├── pipeline/
│   ├── loader.py          # Loads Sentinel-1/2 zarr cubes and annual GeoTIFFs
│   ├── ndvi.py            # NDVI computation, per-pivot extraction, scoring
│   └── detection.py       # Composite image + Hough circle pivot detection
├── tests/
│   └── test_pipeline.py   # Unit tests on synthetic data (no satellite data needed)
└── requirements.txt
```

---

## Running it locally

### 1. Clone and install

```bash
git clone https://github.com/Messtiso/DesertHope.git
cd DesertHope
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Add the data

The satellite data cubes are too large for GitHub, so they aren't included. Place them in a `data/` folder in the project root (or anywhere else, and set `DESERT_HOPE_DATA` to that path):

```
data/
├── sentinel2/E_saudi_arabia_aquifer/2017-01-01_2025-12-31/cube.zarr
└── sentinel1_mpc/E_saudi_arabia_aquifer/2017-01-01_2025-12-31/cube.zarr
```

```bash
# Optional – only if your data lives somewhere else
export DESERT_HOPE_DATA="/path/to/data"      # Windows PowerShell: $env:DESERT_HOPE_DATA="D:\path\to\data"
```

### 3. Run

```bash
streamlit run app.py
```

The first load runs detection across the whole region and can take a minute; after that, results are cached.

### Running the tests

The tests use small synthetic arrays, so they run without the satellite data:

```bash
pytest
```

---

## Limitations and next steps

- The health score is a simple heuristic, not a calibrated agronomic model. Validating it against ground-truth crop or water-use data would be the next step.
- The "critical year" is a straight-line projection and doesn't account for seasonality or changes in farming practice.
- Detection parameters (radius range, thresholds) are tuned for this region and 10 m imagery.
- Planned: per-month map colouring, CSV export of scored fields, and a hosted demo.

---

## Licence

[MIT](LICENSE)
