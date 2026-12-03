"""Heat-Aware Pedestrian Route Optimization Using GIS and Open Geospatial Data.

Streamlit Interactive GIS Web Application.
Study Area: HSR Layout, Bengaluru, Karnataka, India.
"""

from pathlib import Path
import json
import time
import streamlit as st
from streamlit_folium import st_folium
import pandas as pd
import numpy as np

# Core project modules
from modules.data_loader import (
    BASE_DIR,
    SAMPLE_DATA_DIR,
    PROCESSED_DATA_DIR,
    DEFAULT_BBOX,
    MAP_CENTER,
    DEFAULT_ZOOM,
    LANDMARK_PRESETS,
    DEMO_LST_PATH,
    DEMO_NDVI_PATH,
    REAL_LST_PATH,
    REAL_NDVI_PATH,
    REAL_SATELLITE_META_PATH,
    REAL_GRAPH_PATH,
    REAL_PARKS_PATH,
    REAL_WATER_PATH,
    BENCHMARK_CSV_PATH,
    BENCHMARK_SUMMARY_PATH,
    WORKING_CRS,
    get_bounding_box,
    list_sample_landmarks,
    get_landmark_coords
)
from modules.satellite_processing import (
    read_raster,
    calculate_ndvi,
    normalize_raster,
    generate_demo_rasters
)
from modules.road_network import (
    get_pedestrian_network,
    find_nearest_node,
    get_parks_and_water,
    generate_fallback_hsr_network
)
from modules.heat_scoring import (
    calculate_heat_scores,
    update_edge_costs
)
from modules.routing import (
    dijkstra_routing,
    astar_routing,
    run_comparative_routing
)
from modules.evaluation import (
    evaluate_experiment_a,
    evaluate_experiment_b,
    generate_benchmark_table,
    generate_interpretation
)
from modules.visualization import (
    build_folium_map,
    create_tradeoff_chart,
    create_algorithm_comparison_chart,
    create_benchmark_boxplots,
)

# Set Streamlit page configuration
st.set_page_config(
    page_title="Heat-Aware Pedestrian Routing | HSR Layout",
    page_icon="🚶",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional, clean academic dashboard
st.markdown("""
<style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1d3557;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #457b9d;
        margin-bottom: 1.2rem;
    }
    .status-badge-demo {
        background-color: #fff3cd;
        color: #856404;
        padding: 5px 12px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
        border: 1px solid #ffeeba;
        margin-bottom: 12px;
    }
    .status-badge-live {
        background-color: #d4edda;
        color: #155724;
        padding: 5px 12px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
        border: 1px solid #c3e6cb;
        margin-bottom: 12px;
    }
    .disclaimer-box {
        background-color: #f8f9fa;
        border-left: 4px solid #e63946;
        padding: 12px 16px;
        border-radius: 4px;
        font-size: 0.88rem;
        color: #495057;
        margin-top: 15px;
        margin-bottom: 15px;
    }
    .metric-card {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 14px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)


# Caching data loaders for maximum performance
@st.cache_resource(show_spinner=False)
def load_base_rasters(mode: str = "real", custom_lst_path=None, custom_ndvi_path=None):
    """Load real processed rasters (default if available), synthetic DEMO rasters, or uploaded GeoTIFFs."""
    if not DEMO_LST_PATH.exists() or not DEMO_NDVI_PATH.exists():
        generate_demo_rasters(SAMPLE_DATA_DIR, DEFAULT_BBOX)

    if mode == "upload":
        lst_target = custom_lst_path if (custom_lst_path and Path(custom_lst_path).exists()) else (
            REAL_LST_PATH if REAL_LST_PATH.exists() else DEMO_LST_PATH
        )
        ndvi_target = custom_ndvi_path if (custom_ndvi_path and Path(custom_ndvi_path).exists()) else (
            REAL_NDVI_PATH if REAL_NDVI_PATH.exists() else DEMO_NDVI_PATH
        )
        # Apply ST_B10 DN scaling if needed and reproject uploads to WORKING_CRS (EPSG:32643)
        lst_info = read_raster(lst_target, target_crs=WORKING_CRS, auto_scale_lst=True)
        ndvi_info = read_raster(ndvi_target, target_crs=WORKING_CRS, auto_scale_lst=False) if ndvi_target.exists() else None
        return lst_info, ndvi_info

    if mode == "real" and REAL_LST_PATH.exists():
        lst_info = read_raster(REAL_LST_PATH, target_crs=WORKING_CRS, auto_scale_lst=True)
        ndvi_info = read_raster(REAL_NDVI_PATH, target_crs=WORKING_CRS, auto_scale_lst=False) if REAL_NDVI_PATH.exists() else None
        return lst_info, ndvi_info

    # Explicit DEMO synthetic fallback
    lst_info = read_raster(DEMO_LST_PATH)
    ndvi_info = read_raster(DEMO_NDVI_PATH) if DEMO_NDVI_PATH.exists() else None
    return lst_info, ndvi_info


def load_real_satellite_metadata():
    """Load saved metadata for real Landsat/Sentinel-2 scenes if present."""
    if REAL_SATELLITE_META_PATH.exists():
        try:
            with open(REAL_SATELLITE_META_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


@st.cache_resource(show_spinner=False)
def load_network_and_amenities(bbox_dict):
    """Load real OSM pedestrian graph (projected EPSG:32643) and OSM parks/water amenities."""
    G = get_pedestrian_network(bbox=bbox_dict, use_cache=True, cache_path=REAL_GRAPH_PATH)
    parks_gdf, water_gdf = get_parks_and_water(bbox=bbox_dict, fetch_online=True)
    return G, parks_gdf, water_gdf


# --- SIDEBAR CONFIGURATION ---
st.sidebar.image("https://img.icons8.com/fluency/96/map-marker.png", width=64)
st.sidebar.title("Configuration")

# Study Area Info
st.sidebar.markdown("**Study Area:** HSR Layout, Bengaluru")
st.sidebar.caption("EPSG: 4326 (WGS84) / EPSG: 32643 (UTM 43N)")

with st.sidebar.expander("⚙️ Bounding Box Settings", expanded=False):
    bb_north = st.number_input("North (Lat)", value=DEFAULT_BBOX["north"], format="%.4f")
    bb_south = st.number_input("South (Lat)", value=DEFAULT_BBOX["south"], format="%.4f")
    bb_east = st.number_input("East (Lon)", value=DEFAULT_BBOX["east"], format="%.4f")
    bb_west = st.number_input("West (Lon)", value=DEFAULT_BBOX["west"], format="%.4f")
    active_bbox = {"north": bb_north, "south": bb_south, "east": bb_east, "west": bb_west}

# Satellite Data Mode (Default to Real Satellite Data when data/processed/lst_c.tif exists)
st.sidebar.subheader("📡 Satellite Data Mode")
real_available = REAL_LST_PATH.exists()
mode_options = (
    [
        "Real Satellite Data (Landsat 9 + Sentinel-2)",
        "Demo Mode (Illustrative Sample)",
        "Upload Custom GeoTIFF",
    ]
    if real_available
    else [
        "Demo Mode (Illustrative Sample)",
        "Upload Custom GeoTIFF",
    ]
)
data_mode = st.sidebar.radio(
    "Select Data Source:",
    mode_options,
    index=0
)

custom_lst_path = None
custom_ndvi_path = None

if data_mode == "Upload Custom GeoTIFF":
    st.sidebar.info("Upload Landsat 8/9 LST (ST_B10 DN or Celsius) or Sentinel-2 NDVI GeoTIFF files.")
    uploaded_lst = st.sidebar.file_uploader("Upload LST GeoTIFF (.tif)", type=["tif", "tiff"])
    uploaded_ndvi = st.sidebar.file_uploader("Upload NDVI GeoTIFF (.tif)", type=["tif", "tiff"])

    if uploaded_lst:
        custom_lst_path = PROCESSED_DATA_DIR / f"uploaded_{uploaded_lst.name}"
        with open(custom_lst_path, "wb") as f:
            f.write(uploaded_lst.getbuffer())
        st.sidebar.success(f"Loaded: {uploaded_lst.name}")

    if uploaded_ndvi:
        custom_ndvi_path = PROCESSED_DATA_DIR / f"uploaded_{uploaded_ndvi.name}"
        with open(custom_ndvi_path, "wb") as f:
            f.write(uploaded_ndvi.getbuffer())
        st.sidebar.success(f"Loaded: {uploaded_ndvi.name}")

# Heat Sensitivity Slider (lambda) and Thermal Score Weights
st.sidebar.subheader("🔥 Heat Sensitivity & Weights")
lambda_param = st.sidebar.slider(
    "Heat Sensitivity (λ):",
    min_value=0.0,
    max_value=5.0,
    value=2.5,
    step=0.25,
    help="Higher λ penalizes high-temperature road segments more strongly. At λ=0, cost is pure physical distance."
)
w_lst = st.sidebar.slider(
    "LST Weight (w1, NDVI weight w2 = 1 - w1):",
    min_value=0.0,
    max_value=1.0,
    value=0.70,
    step=0.05,
    help="HeatScore = w1*LST_norm + w2*(1 - NDVI_norm). Default w1=0.7, w2=0.3."
)
w_ndvi = round(1.0 - w_lst, 2)
st.sidebar.latex(r"\text{Cost} = \text{Distance} \times (1 + \lambda \times \text{HeatScore})")

# Routing Algorithm Selection
st.sidebar.subheader("🧠 Routing Algorithm")
selected_algorithm = st.sidebar.selectbox(
    "Choose Algorithm:",
    [
        "Both (Compare Dijkstra & A*)",
        "Dijkstra's Algorithm",
        "A* Search (Straight-Line UTM Heuristic)"
    ]
)

# Load data
raster_mode_key = (
    "real" if data_mode.startswith("Real Satellite")
    else ("upload" if data_mode.startswith("Upload") else "demo")
)
with st.spinner("Loading GIS raster layers and pedestrian network..."):
    lst_raster, ndvi_raster = load_base_rasters(
        mode=raster_mode_key,
        custom_lst_path=custom_lst_path,
        custom_ndvi_path=custom_ndvi_path
    )
    sat_meta = load_real_satellite_metadata() if raster_mode_key == "real" else None
    G, parks_gdf, water_gdf = load_network_and_amenities(active_bbox)
    # Calculate heat scores and costs using configurable linear weights
    G = calculate_heat_scores(
        G, lst_raster, ndvi_raster,
        lambda_weight=lambda_param,
        w_lst=w_lst,
        w_ndvi=w_ndvi,
        formula="linear",
    )

# --- NAVIGATION TABS ---
tabs = st.tabs([
    "🏠 1. Home / Overview",
    "🗺️ 2. Interactive GIS Map",
    "🧭 3. Route Optimization",
    "⚡ 4. Algorithm Comparison",
    "📊 5. Results & Analysis"
])

# ==============================================================================
# TAB 1: HOME / PROJECT OVERVIEW
# ==============================================================================
with tabs[0]:
    st.markdown('<div class="main-header">Heat-Aware Pedestrian Route Optimization Using GIS and Open Geospatial Data</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">An Open-Source Spatial Graph Analytics System for Thermal-Resilient Active Mobility</div>', unsafe_allow_html=True)

    if lst_raster.get("is_demo", False) or raster_mode_key == "demo":
        st.markdown(
            '<div class="status-badge-demo">⚠️ DEMO MODE ACTIVE: Using synthetic illustrative raster data. Not actual satellite observations.</div>',
            unsafe_allow_html=True
        )
    elif raster_mode_key == "real" and sat_meta:
        ls_m = sat_meta.get("landsat", {})
        s2_m = sat_meta.get("sentinel2", {})
        st.markdown(
            f'<div class="status-badge-live">🛰️ REAL SATELLITE DATA ACTIVE ({sat_meta.get("crs", "EPSG:32643")}, {sat_meta.get("resolution_m", 10)} m): '
            f'Landsat {ls_m.get("scene_id", "")} ({ls_m.get("date", "")}, {ls_m.get("cloud_cover_pct", "")}% cloud) & '
            f'Sentinel-2 ({s2_m.get("date", "")}, {s2_m.get("cloud_cover_pct", "")}% cloud) | '
            f'LST-NDVI r = {sat_meta.get("lst_ndvi_pearson_r", "")}</div>',
            unsafe_allow_html=True
        )
    else:
        scale_note = " (auto-converted from raw ST_B10 DN)" if lst_raster.get("was_scaled_from_dn") else ""
        st.markdown(
            f'<div class="status-badge-live">🛰️ USER SATELLITE MODE ACTIVE: Using uploaded GeoTIFF observations{scale_note}.</div>',
            unsafe_allow_html=True
        )

    is_fallback_net = str(G.graph.get("is_synthetic_fallback", False)).lower() == "true"
    net_label = G.graph.get("network_source", "OpenStreetMap")
    if is_fallback_net:
        st.markdown(
            f'<div class="status-badge-demo">⚠️ OFFLINE NETWORK FALLBACK: {net_label} ({len(G.nodes)} nodes, {len(G.edges)} edges)</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="status-badge-live">🛣️ REAL OSM NETWORK ACTIVE: {net_label} | {len(G.nodes):,} nodes, {len(G.edges):,} edges | Parks: {len(parks_gdf)}, Water bodies: {len(water_gdf)}</div>',
            unsafe_allow_html=True
        )

    col1, col2 = st.columns([3, 2])

    with col1:
        st.markdown(r"""
        ### 🎯 Project Overview
        Rapid urbanization has intensified the **Urban Heat Island (UHI)** effect, turning asphalt road networks and paved sidewalks into severe heat traps. Pedestrians navigating urban corridors are disproportionately exposed to elevated land surface temperatures, increasing thermal stress and fatigue.

        This project introduces a **Heat-Aware Pedestrian Routing Framework** that re-evaluates urban walkability:
        - **Conventional Shortest-Distance Routing:** Minimizes only physical Euclidean walking distance, often directing pedestrians through unshaded, high-heat commercial arterials.
        - **Heat-Aware Route Optimization:** Minimizes cumulative estimated surface heat exposure by balancing distance against localized thermal penalties ($\lambda$).
        - **Computational Comparison:** Benchmarks **Dijkstra's Algorithm** and **A* Search** using an admissible straight-line distance heuristic in projected metre coordinates.
        """)

        st.markdown("""
        ### 📍 Study Area: HSR Layout, Bengaluru
        - **Location:** Hosur-Sarjapur Road Layout (HSR Layout), South-East Bengaluru, Karnataka, India.
        - **Geographic Bounds:** Latitude 12.9020°N to 12.9280°N, Longitude 77.6300°E to 77.6620°E.
        - **Characteristics:** Mixed urban topography comprising 7 residential sectors, commercial corridors (27th Main, Outer Ring Road), green public parks (Central Park, Sector 2/3/7 parks), and the Agara Lake water ecosystem.
        """)

    with col2:
        st.markdown("""
        ### 🛠️ Free & Open-Source Tech Stack
        | Component | Technology | Role |
        | :--- | :--- | :--- |
        | **Language** | Python 3.12 / 3.13 | Core computational pipeline |
        | **Web App** | Streamlit | Reactive interactive dashboard |
        | **GIS Vectors** | GeoPandas, Shapely | Spatial geometry & topology |
        | **GIS Rasters** | Rasterio | GeoTIFF I/O & affine sampling |
        | **Road Network** | OSMnx | Pedestrian network from OSM |
        | **Graph Search** | NetworkX | Dijkstra & A* implementations |
        | **Interactive Maps** | Folium, Leaflet | Multi-layer slippy web maps |
        | **Analytics** | Plotly, Pandas, NumPy | Performance benchmarking |
        """)

        st.markdown(r"""
        ### 🔄 Engineering Workflow
        1. **Data Acquisition:** Download walkable road network from OpenStreetMap via OSMnx; load LST & NDVI rasters.
        2. **Thermal Assignment:** Sample raster cells along road segment geometries; normalize heat scores $[0, 1]$.
        3. **Edge Costing:** $\text{Cost} = \text{Distance} \times (1 + \lambda \times \text{HeatScore})$.
        4. **Dual Graph Search:** Execute Dijkstra and A* to find optimal paths.
        5. **Empirical Evaluation:** Measure execution time, explored nodes, and detour percentage.
        """)

    st.markdown("""
    <div class="disclaimer-box">
        <b>⚠️ Scientific Limitation & Disclaimer:</b><br>
        Land Surface Temperature (LST) derived from thermal infrared satellite sensors (e.g. Landsat TIRS) measures radiometric skin surface temperature.
        It is <b>not identical</b> to 2m ambient air temperature, mean radiant temperature (MRT), or physiological thermal comfort indices (PET/UTCI).
        All computed routes represent <i>estimated surface-heat exposure minimization</i> and must not be interpreted as certified medical comfort or shaded walkways.
    </div>
    """, unsafe_allow_html=True)


# ==============================================================================
# TAB 2: INTERACTIVE GIS MAP
# ==============================================================================
with tabs[1]:
    st.subheader("🗺️ Interactive GIS Map: Study Area, Thermal Rasters & Routes")
    st.caption("Toggle layers from the top-right layer control: Base Map, LST Heatmap, NDVI Vegetation, Parks, and Agara Lake.")

    # Show raster summary cards
    rc1, rc2, rc3, rc4 = st.columns(4)
    with rc1:
        st.metric("LST Min Temp", f"{lst_raster['min']:.1f} °C")
    with rc2:
        st.metric("LST Max Temp", f"{lst_raster['max']:.1f} °C")
    with rc3:
        st.metric("LST Mean Temp", f"{lst_raster['mean']:.1f} °C")
    with rc4:
        ndvi_mean = ndvi_raster["mean"] if ndvi_raster else 0.3
        st.metric("Mean NDVI", f"{ndvi_mean:.2f}")

    # Build Folium map with current route results if available
    latest_shortest = st.session_state.get("latest_shortest")
    latest_heat = st.session_state.get("latest_heat")
    active_origin_coords = st.session_state.get("active_origin_coords", LANDMARK_PRESETS["Sector 1 - BDA Complex (Commercial/Warm)"])
    active_dest_coords = st.session_state.get("active_dest_coords", LANDMARK_PRESETS["Sector 4 - Agara Lake Walkway (Cool/Water)"])

    map_obj = build_folium_map(
        center=MAP_CENTER,
        zoom=DEFAULT_ZOOM,
        lst_raster=lst_raster,
        ndvi_raster=ndvi_raster,
        parks_gdf=parks_gdf,
        water_gdf=water_gdf,
        shortest_route=latest_shortest,
        heat_route=latest_heat,
        start_coords=active_origin_coords,
        end_coords=active_dest_coords,
        show_lst_default=True,
        show_ndvi_default=False
    )

    st_folium(map_obj, width="100%", height=620, key="interactive_gis_map")


# ==============================================================================
# TAB 3: ROUTE OPTIMIZATION
# ==============================================================================
with tabs[2]:
    st.subheader("🧭 Pedestrian Route Optimization Engine")
    st.write("Select an origin and destination within HSR Layout to compute and compare routes.")

    col_orig, col_dest = st.columns(2)

    landmarks = list_sample_landmarks()

    with col_orig:
        origin_choice = st.selectbox(
            "Select Origin Landmark:",
            landmarks,
            index=1  # Sector 1 BDA Complex
        )
        origin_coords = get_landmark_coords(origin_choice)
        st.caption(f"Lat: {origin_coords[0]:.4f}, Lon: {origin_coords[1]:.4f}")

    with col_dest:
        dest_choice = st.selectbox(
            "Select Destination Landmark:",
            landmarks,
            index=0  # Sector 4 Agara Lake Walkway
        )
        dest_coords = get_landmark_coords(dest_choice)
        st.caption(f"Lat: {dest_coords[0]:.4f}, Lon: {dest_coords[1]:.4f}")

    btn_compute = st.button("🚀 Calculate Optimal Routes", type="primary", use_container_width=True)

    # Execute Routing when button is clicked or if not in state yet
    if btn_compute or "latest_shortest" not in st.session_state:
        # Find nearest graph nodes
        source_node = find_nearest_node(G, origin_coords[0], origin_coords[1])
        target_node = find_nearest_node(G, dest_coords[0], dest_coords[1])

        st.session_state["active_origin_coords"] = origin_coords
        st.session_state["active_dest_coords"] = dest_coords
        st.session_state["source_node"] = source_node
        st.session_state["target_node"] = target_node

        # Update edge costs for current lambda
        update_edge_costs(G, lambda_param)

        with st.spinner("Computing graph routes and benchmarking algorithms..."):
            shortest_res = dijkstra_routing(G, source_node, target_node, weight="length")
            heat_dijkstra_res = dijkstra_routing(G, source_node, target_node, weight="heat_cost")
            heat_astar_res = astar_routing(G, source_node, target_node, weight="heat_cost")

            st.session_state["latest_shortest"] = shortest_res
            st.session_state["latest_heat_dijkstra"] = heat_dijkstra_res
            st.session_state["latest_heat_astar"] = heat_astar_res
            st.session_state["latest_heat"] = heat_astar_res  # Default heat route

            # Run evaluation
            st.session_state["exp_a"] = evaluate_experiment_a(shortest_res, heat_astar_res)
            st.session_state["exp_b"] = evaluate_experiment_b(heat_dijkstra_res, heat_astar_res)

        st.success("Routing computation complete! Results updated across all tabs.")

    # Display Route Metrics Comparison
    if "latest_shortest" in st.session_state and "latest_heat" in st.session_state:
        s_res = st.session_state["latest_shortest"]
        h_res = st.session_state["latest_heat"]
        exp_a = st.session_state["exp_a"]

        st.markdown("---")
        st.markdown("### 📊 Route Metrics Summary")

        m1, m2, m3, m4 = st.columns(4)

        with m1:
            st.metric(
                label="Shortest Distance",
                value=f"{s_res['total_distance']:.1f} m",
                delta=None
            )

        with m2:
            detour_val = exp_a.get("detour_distance_m", 0)
            detour_pct = exp_a.get("detour_pct", 0)
            st.metric(
                label="Heat-Aware Distance",
                value=f"{h_res['total_distance']:.1f} m",
                delta=f"+{detour_val:.1f} m ({detour_pct:+.1f}% detour)",
                delta_color="inverse"
            )

        with m3:
            s_heat = s_res["avg_heat_score"]
            st.metric(
                label="Shortest Route Heat Index",
                value=f"{s_heat:.3f}",
                delta=f"ΣL·h {s_res.get('route_heat_exposure', 0):.0f} | Est. {s_res.get('avg_lst', 33.0):.1f} °C"
            )

        with m4:
            h_heat = h_res["avg_heat_score"]
            heat_red = exp_a.get("heat_reduction_pct", 0)
            exp_red = exp_a.get("exposure_reduction_pct", 0)
            st.metric(
                label="Heat-Aware Heat Index",
                value=f"{h_heat:.3f}",
                delta=f"-{heat_red:.1f}% avg | ΣL·h {h_res.get('route_heat_exposure', 0):.0f} (-{exp_red:.1f}%)",
                delta_color="normal"
            )

        # Plotly Trade-off Chart
        chart_tradeoff = create_tradeoff_chart(s_res, h_res)
        st.plotly_chart(chart_tradeoff, use_container_width=True)


# ==============================================================================
# TAB 4: ALGORITHM COMPARISON
# ==============================================================================
with tabs[3]:
    st.subheader("⚡ Computational Performance: Dijkstra vs A* Search")
    st.markdown("""
    Both algorithms were executed on the **identical pedestrian graph and identical edge cost function**:
    $$\\text{Cost} = \\text{Distance} \\times (1 + \\lambda \\times \\text{HeatScore})$$
    A* Search leverages an **admissible straight-line Euclidean distance heuristic** computed in projected UTM Zone 43N coordinates (metres).
    """)

    if "latest_heat_dijkstra" in st.session_state and "latest_heat_astar" in st.session_state:
        d_res = st.session_state["latest_heat_dijkstra"]
        a_res = st.session_state["latest_heat_astar"]
        exp_b = st.session_state["exp_b"]

        ac1, ac2, ac3, ac4 = st.columns(4)
        with ac1:
            st.metric(
                label="Dijkstra Explored Nodes",
                value=f"{d_res['expanded_nodes']} nodes",
                help="Total nodes expanded in undirected search wavefront."
            )
        with ac2:
            st.metric(
                label="A* Explored Nodes",
                value=f"{a_res['expanded_nodes']} nodes",
                delta=f"-{exp_b.get('node_reduction_pct', 0):.1f}% search space pruned",
                delta_color="normal",
                help="Guided search using straight-line UTM heuristic."
            )
        with ac3:
            st.metric(
                label="Dijkstra Runtime",
                value=f"{d_res['runtime_ms']:.2f} ms"
            )
        with ac4:
            st.metric(
                label="A* Runtime",
                value=f"{a_res['runtime_ms']:.2f} ms",
                delta=f"{exp_b.get('speedup_factor', 1.0):.1f}x speedup" if exp_b.get('speedup_factor', 1.0) > 1 else None
            )

        # Optimality check
        if exp_b.get("optimality_verified", False):
            st.success("✅ **Mathematical Optimality Verified:** Dijkstra and A* found paths with identical total cost. The Euclidean UTM heuristic is strictly admissible.")
        else:
            st.info(f"Cost Difference: {exp_b.get('cost_difference', 0):.4f}")

        # Plotly comparison chart
        chart_algo = create_algorithm_comparison_chart(d_res, a_res)
        st.plotly_chart(chart_algo, use_container_width=True)

        # Explanation box
        with st.expander("📖 Why does A* Search outperform Dijkstra here?", expanded=True):
            st.markdown(r"""
            - **Dijkstra's Algorithm** is an uninformed search that expands equally in all directions like ripples in a pond until it accidentally reaches the target.
            - **A* Search** uses a heuristic function $f(n) = g(n) + h(n)$, where $g(n)$ is the exact cost from origin and $h(n)$ is the straight-line Euclidean distance in metres to destination.
            - Because minimum possible edge cost is $\text{Distance} \times 1 = \text{Distance}$, the straight-line distance is mathematically guaranteed to never exceed the actual path cost ($h(n) \le c^*(n)$).
            - This directs the search cone tightly toward the destination, pruning irrelevant subgraphs and reducing expanded nodes significantly.
            """)

    # Multi-pair statistical benchmark section
    st.markdown("---")
    st.markdown("### 📚 Multi-Pair Statistical Benchmark (100+ OD Pairs × 5 λ Values)")
    if BENCHMARK_CSV_PATH.exists() and BENCHMARK_SUMMARY_PATH.exists():
        df_bench = pd.read_csv(BENCHMARK_CSV_PATH)
        with open(BENCHMARK_SUMMARY_PATH, "r", encoding="utf-8") as f:
            bench_summary = json.load(f)

        bc1, bc2, bc3, bc4 = st.columns(4)
        with bc1:
            st.metric("OD Pairs Tested", f"{bench_summary['num_pairs']} pairs")
        with bc2:
            st.metric("Timing Repeats", f"{bench_summary['repeats_per_pair']}x / pair")
        with bc3:
            st.metric("Mean Runtime Speedup (A*)", f"{bench_summary['overall_mean_speedup']:.2f}x")
        with bc4:
            st.metric("Mean Node Pruning (A*)", f"{bench_summary['overall_mean_node_pruning_pct']:.1f}%")

        st.dataframe(pd.DataFrame(bench_summary["per_lambda"]), use_container_width=True, hide_index=True)

        fig_rt, fig_nd, fig_trade = create_benchmark_boxplots(df_bench)
        btab1, btab2, btab3 = st.tabs([
            "⏱️ Runtime Boxplot",
            "🕸️ Expanded Nodes Boxplot",
            "📈 Detour vs Heat Trade-off",
        ])
        with btab1:
            st.plotly_chart(fig_rt, use_container_width=True)
        with btab2:
            st.plotly_chart(fig_nd, use_container_width=True)
        with btab3:
            st.plotly_chart(fig_trade, use_container_width=True)

        st.info(f"**Benchmark Conclusion:** {bench_summary['conclusion']}")
    else:
        st.warning("Multi-pair benchmark not generated yet. Run `py scripts/benchmark.py` to generate `outputs/benchmark.csv`.")


# ==============================================================================
# TAB 5: RESULTS AND ANALYSIS
# ==============================================================================
with tabs[4]:
    st.subheader("📊 Results, Academic Analysis & Automated Interpretation")

    if "latest_shortest" in st.session_state and "latest_heat_dijkstra" in st.session_state and "latest_heat_astar" in st.session_state:
        comparisons_dict = {
            "shortest_dijkstra": st.session_state["latest_shortest"],
            "heat_dijkstra": st.session_state["latest_heat_dijkstra"],
            "heat_astar": st.session_state["latest_heat_astar"]
        }

        # 1. Full Benchmark Data Table
        st.markdown("### 📋 Multi-Criteria Benchmark Table")
        df_benchmark = generate_benchmark_table(comparisons_dict)
        st.dataframe(df_benchmark, use_container_width=True, hide_index=True)

        # 2. Automated Natural Language Report
        exp_a = st.session_state["exp_a"]
        exp_b = st.session_state["exp_b"]
        interpretation_md = generate_interpretation(exp_a, exp_b, lambda_param)

        st.markdown(interpretation_md)

        # 3. Viva Presentation / Project Defense Talking Points
        with st.expander("🎓 Project Defense & Viva Talking Points (For Faculty Presentation)", expanded=False):
            st.markdown("""
            **Key Questions & Answers for Viva Examination:**
            1. **Q: Why use Land Surface Temperature (LST) instead of air temperature?**
               - *A:* High-resolution continuous spatial coverage is available for LST via thermal satellite sensors (Landsat 8/9 TIRS at 30m resolution, Sentinel-2 at 10-20m). Air temperature requires dense microclimate weather station networks or CFD simulations, which are rarely available across entire city neighborhoods.
            2. **Q: How is the straight-line distance heuristic proven to be admissible?**
               - *A:* The edge cost formula is $Cost = Distance \\times (1 + \\lambda \\times HeatScore)$. Since $HeatScore \\in [0, 1]$ and $\\lambda \\ge 0$, the edge cost is always $\\ge Distance$. By the triangle inequality, the straight-line Euclidean distance between two projected coordinates in metres is always $\\le$ the actual walking distance $\\le$ the heat-weighted cost. Hence, $h(n) \\le c^*(n)$ strictly holds.
            3. **Q: What is the practical utility of the $\\lambda$ parameter?**
               - *A:* $\\lambda$ represents user thermal preference or vulnerability. An elderly pedestrian, child, or cardiac patient might set $\\lambda = 4.0$ to strongly prioritize shaded, cool routes even with a longer detour. A hurried commuter might set $\\lambda = 0.5$ to accept warmer asphalt in exchange for a minimal detour.
            """)
    else:
        st.info("Please calculate a route in Tab 3 (Route Optimization) to view full analytical results.")


# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #888; font-size: 0.85rem;'>"
    "Heat-Aware Pedestrian Route Optimization Using GIS and Open Geospatial Data | HSR Layout, Bengaluru<br>"
    "Developed with Streamlit, OSMnx, NetworkX, GeoPandas, Rasterio & Folium."
    "</div>",
    unsafe_allow_html=True
)
