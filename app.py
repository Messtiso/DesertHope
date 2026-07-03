"""
app.py  —  Desert Hope
Interactive centre-pivot irrigation health monitor.
Run with:  streamlit run app.py
"""

import numpy as np
import xarray as xr
import streamlit as st
import folium
from streamlit_folium import st_folium
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import pandas as pd
import json
from datetime import datetime

from pipeline.loader import load_sentinel2, load_sentinel1
from pipeline.ndvi import (
    compute_ndvi,
    extract_pivot_ndvi,
    score_pivot,
    build_pivot_timeseries_df,
)
from pipeline.detection import detect_pivots, build_composite_ndvi, pivots_to_records

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Desert Hope",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Theme & CSS ────────────────────────────────────────────────────────────────
DARK_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=Space+Mono:wght@400;700&display=swap');

:root {
    --bg:          #0d1117;
    --bg-card:     #161b22;
    --bg-card2:    #1c2333;
    --border:      #30363d;
    --text:        #e6edf3;
    --text-muted:  #8b949e;
    --accent:      #3fb950;
    --accent-dim:  #1a4a24;
    --red:         #da3633;
    --yellow:      #d29922;
    --green:       #3fb950;
    --font-mono:   'Space Mono', monospace;
    --font-body:   'Inter', sans-serif;
}

html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: var(--font-body);
}

[data-testid="stSidebar"] { background-color: var(--bg-card) !important; }

/* Header */
.dh-header {
    display: flex;
    align-items: baseline;
    gap: 12px;
    padding: 24px 0 8px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 20px;
}
.dh-title {
    font-family: var(--font-mono);
    font-size: 28px;
    font-weight: 700;
    color: var(--accent);
    letter-spacing: -0.5px;
    margin: 0;
}
.dh-subtitle {
    font-size: 13px;
    color: var(--text-muted);
    font-weight: 300;
}

/* Metric cards */
.metric-row { display: flex; gap: 12px; margin: 16px 0; flex-wrap: wrap; }
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 18px;
    min-width: 130px;
    flex: 1;
}
.metric-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: var(--text-muted);
    font-family: var(--font-mono);
    margin-bottom: 6px;
}
.metric-value {
    font-size: 26px;
    font-weight: 600;
    font-family: var(--font-mono);
    line-height: 1;
}
.metric-sub {
    font-size: 11px;
    color: var(--text-muted);
    margin-top: 4px;
}

/* Health badge */
.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
    font-family: var(--font-mono);
}
.badge-healthy  { background: #1a4a24; color: #3fb950; }
.badge-moderate { background: #3a2e00; color: #d29922; }
.badge-stressed { background: #3a1f00; color: #f0883e; }
.badge-critical { background: #3a0f0f; color: #da3633; }
.badge-unknown  { background: #2a2a2a; color: #8b949e; }

/* Section heading */
.section-label {
    font-family: var(--font-mono);
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: var(--text-muted);
    margin: 20px 0 8px;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--border);
}

/* Radar note */
.radar-note {
    background: var(--bg-card2);
    border: 1px solid var(--border);
    border-left: 3px solid #58a6ff;
    border-radius: 6px;
    padding: 10px 14px;
    font-size: 12px;
    color: var(--text-muted);
    margin: 8px 0;
}

/* Streamlit element overrides */
div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label { color: var(--text-muted) !important; font-size: 12px; }

div[data-testid="stSlider"] .stSlider { accent-color: var(--accent); }

.stButton > button {
    background: var(--accent-dim);
    color: var(--accent);
    border: 1px solid var(--accent);
    border-radius: 6px;
    font-family: var(--font-mono);
    font-size: 12px;
    padding: 6px 16px;
    transition: all 0.15s;
}
.stButton > button:hover {
    background: var(--accent);
    color: #000;
}

.stSpinner > div { border-top-color: var(--accent) !important; }

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
</style>
"""

LIGHT_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=Space+Mono:wght@400;700&display=swap');

:root {
    --bg:          #ffffff;
    --bg-card:     #f6f8fa;
    --bg-card2:    #eef1f5;
    --border:      #d0d7de;
    --text:        #1f2328;
    --text-muted:  #57606a;
    --accent:      #1a7f37;
    --accent-dim:  #d1f0d8;
    --red:         #cf222e;
    --yellow:      #9a6700;
    --green:       #1a7f37;
    --font-mono:   'Space Mono', monospace;
    --font-body:   'Inter', sans-serif;
}

html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: var(--font-body);
}

[data-testid="stSidebar"] { background-color: var(--bg-card) !important; }

.dh-header {
    display: flex; align-items: baseline; gap: 12px;
    padding: 24px 0 8px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 20px;
}
.dh-title {
    font-family: var(--font-mono); font-size: 28px; font-weight: 700;
    color: var(--accent); letter-spacing: -0.5px; margin: 0;
}
.dh-subtitle { font-size: 13px; color: var(--text-muted); font-weight: 300; }

.metric-row { display: flex; gap: 12px; margin: 16px 0; flex-wrap: wrap; }
.metric-card {
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 8px; padding: 14px 18px; min-width: 130px; flex: 1;
}
.metric-label {
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.8px;
    color: var(--text-muted); font-family: var(--font-mono); margin-bottom: 6px;
}
.metric-value { font-size: 26px; font-weight: 600; font-family: var(--font-mono); line-height: 1; }
.metric-sub { font-size: 11px; color: var(--text-muted); margin-top: 4px; }

.badge { display: inline-block; padding: 3px 10px; border-radius: 20px; font-size: 12px; font-weight: 600; font-family: var(--font-mono); }
.badge-healthy  { background: #d1f0d8; color: #1a7f37; }
.badge-moderate { background: #fff3cd; color: #9a6700; }
.badge-stressed { background: #ffe8cc; color: #953800; }
.badge-critical { background: #ffd7d5; color: #cf222e; }
.badge-unknown  { background: #f0f0f0; color: #57606a; }

.section-label {
    font-family: var(--font-mono); font-size: 11px; text-transform: uppercase;
    letter-spacing: 1px; color: var(--text-muted); margin: 20px 0 8px;
    padding-bottom: 6px; border-bottom: 1px solid var(--border);
}

.radar-note {
    background: var(--bg-card2); border: 1px solid var(--border);
    border-left: 3px solid #0969da; border-radius: 6px;
    padding: 10px 14px; font-size: 12px; color: var(--text-muted); margin: 8px 0;
}

div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label { color: var(--text-muted) !important; font-size: 12px; }

.stButton > button {
    background: var(--accent-dim); color: var(--accent);
    border: 1px solid var(--accent); border-radius: 6px;
    font-family: var(--font-mono); font-size: 12px; padding: 6px 16px;
}
.stButton > button:hover { background: var(--accent); color: #fff; }

#MainMenu, footer, header { visibility: hidden; }
</style>
"""


# ── Health colour gradient ─────────────────────────────────────────────────────
def score_to_colour(score: float) -> str:
    """Map 0–100 sustainability score to a hex colour (dark green → dark red)."""
    stops = [
        (0,   "#7f0000"),  # dark red
        (20,  "#cc2200"),  # red
        (35,  "#e05c00"),  # orange-red
        (50,  "#c8960a"),  # yellow
        (65,  "#7ab317"),  # yellow-green
        (80,  "#2d8a2d"),  # green
        (100, "#1a5c1a"),  # dark green
    ]
    for i in range(len(stops) - 1):
        lo_val, lo_col = stops[i]
        hi_val, hi_col = stops[i + 1]
        if lo_val <= score <= hi_val:
            t = (score - lo_val) / (hi_val - lo_val)
            lo_rgb = tuple(int(lo_col[j:j+2], 16) for j in (1, 3, 5))
            hi_rgb = tuple(int(hi_col[j:j+2], 16) for j in (1, 3, 5))
            rgb = tuple(int(lo_rgb[k] + t * (hi_rgb[k] - lo_rgb[k])) for k in range(3))
            return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    return "#1a5c1a"


def badge_html(label: str) -> str:
    cls = f"badge-{label.lower()}"
    return f'<span class="badge {cls}">{label}</span>'


# ── Caching ────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_datasets():
    s2 = load_sentinel2()
    s1 = load_sentinel1()
    return s2, s1


@st.cache_resource(show_spinner=False)
def get_ndvi(_s2):
    return compute_ndvi(_s2)


@st.cache_data(show_spinner=False)
def get_composite(_ndvi):
    return build_composite_ndvi(_ndvi)


@st.cache_data(show_spinner=False)
def get_pivots(_ndvi, _composite):
    return detect_pivots(_ndvi, composite=_composite)


@st.cache_data(show_spinner=False)
def get_pivot_score(_ndvi, cx_utm, cy_utm, radius_m):
    series = extract_pivot_ndvi(_ndvi, cx_utm, cy_utm, radius_m)
    score  = score_pivot(series)
    df     = build_pivot_timeseries_df(series)
    return score, df


@st.cache_data(show_spinner=False)
def get_s1_series(_s1, cx_utm, cy_utm, radius_m):
    """Extract mean VV and VH time series for a pivot from Sentinel-1."""
    x = _s1.x.values
    y = _s1.y.values
    xx, yy = np.meshgrid(x, y)
    dist = np.sqrt((xx - cx_utm) ** 2 + (yy - cy_utm) ** 2)

    vv_series, vh_series, times = [], [], []
    for t in _s1.time.values:
        mask = dist <= radius_m
        vv_val = float(np.nanmean(_s1["vv"].sel(time=t).values[mask]))
        vh_val = float(np.nanmean(_s1["vh"].sel(time=t).values[mask]))
        vv_series.append(vv_val)
        vh_series.append(vh_val)
        times.append(t)

    df = pd.DataFrame({"date": pd.to_datetime(times), "VV": vv_series, "VH": vh_series})
    return df


# ── Map builder ────────────────────────────────────────────────────────────────
def build_map(pivots_data: list[dict], dark: bool, selected_id: int | None = None) -> folium.Map:
    """Build a Folium map with pivot circles coloured by health score."""
    if not pivots_data:
        return folium.Map(location=[26.5, 43.0], zoom_start=9,
                          tiles="CartoDB dark_matter" if dark else "CartoDB positron")

    lats = [p["lat"] for p in pivots_data]
    lons = [p["lon"] for p in pivots_data]
    centre = [np.mean(lats), np.mean(lons)]

    tile = "CartoDB dark_matter" if dark else "CartoDB positron"
    m = folium.Map(location=centre, zoom_start=10, tiles=tile)

    # Add satellite layer (visible on zoom out via opacity trick)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
        name="Satellite",
        opacity=0.0,
        overlay=True,
    ).add_to(m)

    # Hybrid: show satellite at low zoom, styled at high zoom
    zoom_satellite_js = """
    <script>
    document.addEventListener('DOMContentLoaded', function() {
        var map = Object.values(window).find(v => v && v._leaflet_id);
        if (!map) return;
        var layers = [];
        map.eachLayer(function(l) { if (l.options && l.options.opacity !== undefined) layers.push(l); });
        var satLayer = layers[layers.length - 1];
        map.on('zoomend', function() {
            var z = map.getZoom();
            satLayer.setOpacity(z <= 9 ? 0.85 : 0.0);
        });
    });
    </script>
    """
    m.get_root().html.add_child(folium.Element(zoom_satellite_js))

    for p in pivots_data:
        score  = p.get("sustainability_score", 0)
        colour = score_to_colour(score)
        label  = p.get("health_label", "Unknown")
        pid    = p["id"]
        is_sel = selected_id is not None and pid == selected_id

        popup_html = f"""
        <div style="font-family:monospace;font-size:12px;min-width:160px">
            <b>Pivot #{pid}</b><br>
            Score: <b>{score}</b> / 100<br>
            Status: <b>{label}</b><br>
            NDVI: {p.get('mean_ndvi', 'N/A')}<br>
            <i style="font-size:10px;color:#888">Click panel for full data</i>
        </div>
        """

        folium.Circle(
            location=[p["lat"], p["lon"]],
            radius=p["radius_m"],
            color=colour,
            weight=3 if is_sel else 1.5,
            fill=True,
            fill_color=colour,
            fill_opacity=0.35 if is_sel else 0.2,
            popup=folium.Popup(popup_html, max_width=200),
            tooltip=f"Pivot #{pid} — {label} ({score}/100)",
        ).add_to(m)

        # Centre dot
        folium.CircleMarker(
            location=[p["lat"], p["lon"]],
            radius=4 if is_sel else 2,
            color=colour,
            fill=True,
            fill_color=colour,
            fill_opacity=1.0,
        ).add_to(m)

    return m


# ── Charts ─────────────────────────────────────────────────────────────────────
def ndvi_chart(df: pd.DataFrame, dark: bool) -> go.Figure:
    bg    = "#161b22" if dark else "#f6f8fa"
    grid  = "#30363d" if dark else "#d0d7de"
    text  = "#e6edf3" if dark else "#1f2328"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["ndvi"],
        mode="lines+markers",
        line=dict(color="#3fb950" if dark else "#1a7f37", width=2),
        marker=dict(size=4),
        fill="tozeroy",
        fillcolor="rgba(63,185,80,0.1)" if dark else "rgba(26,127,55,0.1)",
        name="NDVI",
    ))

    # Trend line
    if len(df) >= 3:
        x_num = (df["date"] - df["date"].min()).dt.days.values
        coeffs = np.polyfit(x_num, df["ndvi"].values, 1)
        trend  = np.polyval(coeffs, x_num)
        fig.add_trace(go.Scatter(
            x=df["date"], y=trend,
            mode="lines",
            line=dict(color="#f0883e", width=1.5, dash="dot"),
            name="Trend",
        ))

    fig.update_layout(
        paper_bgcolor=bg, plot_bgcolor=bg,
        font=dict(color=text, family="Inter, sans-serif", size=11),
        margin=dict(l=40, r=10, t=10, b=40),
        xaxis=dict(gridcolor=grid, showgrid=True, title=""),
        yaxis=dict(gridcolor=grid, showgrid=True, title="NDVI", range=[-0.1, 1.0]),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        height=220,
    )
    return fig


def sar_chart(df: pd.DataFrame, dark: bool) -> go.Figure:
    bg   = "#161b22" if dark else "#f6f8fa"
    grid = "#30363d" if dark else "#d0d7de"
    text = "#e6edf3" if dark else "#1f2328"

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["date"], y=df["VV"], name="VV",
                             line=dict(color="#58a6ff", width=2)))
    fig.add_trace(go.Scatter(x=df["date"], y=df["VH"], name="VH",
                             line=dict(color="#bc8cff", width=2)))
    fig.update_layout(
        paper_bgcolor=bg, plot_bgcolor=bg,
        font=dict(color=text, family="Inter, sans-serif", size=11),
        margin=dict(l=40, r=10, t=10, b=40),
        xaxis=dict(gridcolor=grid, showgrid=True, title=""),
        yaxis=dict(gridcolor=grid, showgrid=True, title="Backscatter"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        height=180,
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════════════════════════
def main():
    # ── Theme toggle ──────────────────────────────────────────────────────────
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = True
    if "selected_pivot" not in st.session_state:
        st.session_state.selected_pivot = None
    if "pivots_loaded" not in st.session_state:
        st.session_state.pivots_loaded = False

    dark = st.session_state.dark_mode
    st.markdown(DARK_CSS if dark else LIGHT_CSS, unsafe_allow_html=True)

    # ── Header ────────────────────────────────────────────────────────────────
    col_title, col_toggle = st.columns([5, 1])
    with col_title:
        st.markdown("""
        <div class="dh-header">
            <p class="dh-title">🌿 DESERT HOPE</p>
            <p class="dh-subtitle">Centre-pivot irrigation health monitor · Al-Ahsa, Saudi Arabia</p>
        </div>
        """, unsafe_allow_html=True)
    with col_toggle:
        st.write("")
        st.write("")
        if st.button("☀️ Light" if dark else "🌙 Dark"):
            st.session_state.dark_mode = not dark
            st.rerun()

    # ── Load data ─────────────────────────────────────────────────────────────
    with st.spinner("Loading satellite data..."):
        s2, s1 = get_datasets()

    with st.spinner("Computing NDVI..."):
        ndvi = get_ndvi(s2)

    # ── Time slider ───────────────────────────────────────────────────────────
    times      = pd.to_datetime(ndvi.time.values)
    time_labels = [t.strftime("%b %Y") for t in times]
    time_idx   = st.select_slider(
        "Time period",
        options=list(range(len(times))),
        value=len(times) - 1,
        format_func=lambda i: time_labels[i],
    )
    selected_time = times[time_idx]

    # ── Detect pivots (cached) ────────────────────────────────────────────────
    if not st.session_state.pivots_loaded:
        with st.spinner("Running auto-detection on composite NDVI... (first run only, this may take a minute)"):
            composite = get_composite(ndvi)
            raw_pivots = get_pivots(ndvi, composite)
            # Score every detected pivot
            scored = []
            print("Scoring pivots from zarr (lazy per-pivot extraction)...")
            x_coords = ndvi.x.values
            y_coords = ndvi.y.values

            for i, p in enumerate(raw_pivots):
                # Find pixel indices within radius (y is descending in UTM)
                xi_centre = int(np.argmin(np.abs(x_coords - p.cx_utm)))
                yi_centre = int(np.argmin(np.abs(y_coords - p.cy_utm)))
                r_px = p.radius_px

                # Clamp to array bounds
                xi_min = max(0, xi_centre - r_px)
                xi_max = min(len(x_coords), xi_centre + r_px)
                yi_min = max(0, yi_centre - r_px)
                yi_max = min(len(y_coords), yi_centre + r_px)

                # Load only the small bounding box for this pivot
                tile = ndvi.isel(y=slice(yi_min, yi_max), x=slice(xi_min, xi_max))
                tile_vals = tile.compute().values.astype(np.float32)  # (time, ty, tx)

                # Mask to circle
                tx = x_coords[xi_min:xi_max]
                ty = y_coords[yi_min:yi_max]
                txx, tyy = np.meshgrid(tx, ty)
                mask = np.sqrt((txx - p.cx_utm)**2 + (tyy - p.cy_utm)**2) <= p.radius_m
                series_vals = np.nanmean(tile_vals[:, mask], axis=1)

                series = xr.DataArray(series_vals, coords={"time": ndvi.time.values}, dims=["time"])
                sc = score_pivot(series)
                rec = {
                    "id": p.id, "lat": p.lat, "lon": p.lon,
                    "cx_utm": p.cx_utm, "cy_utm": p.cy_utm,
                    "radius_m": p.radius_m, "mean_ndvi": p.mean_ndvi, **sc,
                }
                scored.append(rec)
                if (i + 1) % 20 == 0:
                    print(f"  Scored {i+1}/{len(raw_pivots)} pivots")

            print(f"Scoring complete: {len(scored)} pivots.")
            st.session_state.pivots = scored
            st.session_state.pivots_loaded = True

    pivots = st.session_state.pivots

    # ── Layout: map left, panel right ─────────────────────────────────────────
    map_col, panel_col = st.columns([3, 2], gap="medium")

    with map_col:
        sel_id = st.session_state.selected_pivot
        # Filter scores to selected month
        month_pivots = []
        for p in pivots:
            p_copy = dict(p)
            # Use precomputed score but we'll add per-month colouring in next update
            month_pivots.append(p_copy)
        m = build_map(month_pivots, dark, selected_id=sel_id)
        map_data = st_folium(m, height=540, use_container_width=True,
                             returned_objects=["last_object_clicked_popup"])

        # Detect click → extract pivot id from popup
        clicked = map_data.get("last_object_clicked_popup")
        if clicked and "Pivot #" in str(clicked):
            try:
                pid = int(str(clicked).split("Pivot #")[1].split("<")[0].strip())
                if st.session_state.selected_pivot != pid:
                    st.session_state.selected_pivot = pid
                    st.rerun()
            except Exception:
                pass

        n = len(pivots)
        healthy  = sum(1 for p in pivots if p.get("health_label") == "Healthy")
        stressed = sum(1 for p in pivots if p.get("health_label") in ("Stressed", "Critical"))
        st.markdown(f"""
        <div class="metric-row">
            <div class="metric-card">
                <div class="metric-label">Pivots detected</div>
                <div class="metric-value">{n}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Healthy</div>
                <div class="metric-value" style="color:#3fb950">{healthy}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Stressed / Critical</div>
                <div class="metric-value" style="color:#da3633">{stressed}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Data period</div>
                <div class="metric-value" style="font-size:16px">2017–2025</div>
                <div class="metric-sub">Monthly Sentinel-2</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with panel_col:
        sel_id = st.session_state.selected_pivot

        if sel_id is None:
            st.markdown("""
            <div style="height:300px;display:flex;flex-direction:column;align-items:center;
                        justify-content:center;opacity:0.4;text-align:center">
                <div style="font-size:40px">🌾</div>
                <div style="font-family:monospace;font-size:13px;margin-top:12px">
                    Click a circle on the map<br>to view pivot data
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            pivot = next((p for p in pivots if p["id"] == sel_id), None)
            if pivot is None:
                st.warning("Pivot not found.")
            else:
                score  = pivot["sustainability_score"]
                label  = pivot["health_label"]
                colour = score_to_colour(score)

                st.markdown(f"""
                <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:4px">
                    <span style="font-family:monospace;font-size:18px;font-weight:700">
                        Pivot #{sel_id}
                    </span>
                    {badge_html(label)}
                </div>
                <div style="font-size:11px;color:var(--text-muted);font-family:monospace">
                    {pivot['lat']:.5f}°N, {pivot['lon']:.5f}°E ·
                    r = {pivot['radius_m']:.0f} m
                </div>
                """, unsafe_allow_html=True)

                # Score gauge
                st.markdown(f"""
                <div class="metric-row">
                    <div class="metric-card">
                        <div class="metric-label">Sustainability score</div>
                        <div class="metric-value" style="color:{colour}">{score}</div>
                        <div class="metric-sub">out of 100</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-label">Mean NDVI</div>
                        <div class="metric-value" style="font-size:20px">{pivot['mean_ndvi']:.3f}</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-label">Critical year</div>
                        <div class="metric-value" style="font-size:20px;color:#f0883e">
                            {pivot.get('critical_year') or '—'}
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # NDVI time series
                st.markdown('<div class="section-label">NDVI time series</div>', unsafe_allow_html=True)
                with st.spinner("Loading NDVI series..."):
                    _, ndvi_df = get_pivot_score(ndvi, pivot["cx_utm"], pivot["cy_utm"], pivot["radius_m"])
                st.plotly_chart(ndvi_chart(ndvi_df, dark), use_container_width=True)

                # Recommendation
                st.markdown('<div class="section-label">Recommendation</div>', unsafe_allow_html=True)
                recs = {
                    "Healthy":  ("Maintain current irrigation schedule. Monitor monthly.", "#3fb950"),
                    "Moderate": ("Consider reducing irrigation frequency. Check soil moisture levels.", "#d29922"),
                    "Stressed": ("Urgent review of water allocation needed. Rotate to drought-resistant crops.", "#f0883e"),
                    "Critical": ("Immediate intervention required. Field may be approaching non-viability.", "#da3633"),
                    "Unknown":  ("Insufficient data to make a recommendation.", "#8b949e"),
                }
                rec_text, rec_colour = recs.get(label, recs["Unknown"])
                st.markdown(f"""
                <div style="border-left:3px solid {rec_colour};padding:10px 14px;
                            background:var(--bg-card);border-radius:0 6px 6px 0;
                            font-size:13px;margin:4px 0">
                    {rec_text}
                </div>
                """, unsafe_allow_html=True)

                # SAR section (only if pivot is in 2017–2018 range)
                st.markdown('<div class="section-label">Sentinel-1 radar · 2017–2018</div>',
                            unsafe_allow_html=True)
                st.markdown("""
                <div class="radar-note">
                    SAR backscatter data is available for 2017–2018 only.
                    VV polarisation reflects surface roughness; VH reflects vegetation structure.
                </div>
                """, unsafe_allow_html=True)

                with st.spinner("Loading SAR data..."):
                    sar_df = get_s1_series(s1, pivot["cx_utm"], pivot["cy_utm"], pivot["radius_m"])

                if not sar_df.empty:
                    st.plotly_chart(sar_chart(sar_df, dark), use_container_width=True)
                else:
                    st.caption("No SAR data available for this pivot.")

                if st.button("✕ Deselect pivot"):
                    st.session_state.selected_pivot = None
                    st.rerun()


if __name__ == "__main__":
    main()