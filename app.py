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
)
from modules.visualization import (
    build_folium_map,
    create_tradeoff_chart,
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
st.sidebar.latex(r"\text{Cost}=L\,(1+\lambda H)")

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
    "Interactive GIS Map",
    "Route Optimization",
    "Results"
])

# ==============================================================================
# ==============================================================================
# TAB 1: INTERACTIVE GIS MAP
# ==============================================================================
with tabs[0]:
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

    click_target = st.radio(
        "Map Click Sets:",
        ["None (Pan/Zoom only)", "Origin", "Destination"],
        horizontal=True,
        key="map_click_target"
    )
    map_data = st_folium(map_obj, width="100%", height=620, key="interactive_gis_map")
    if map_data and map_data.get("last_clicked") and click_target != "None (Pan/Zoom only)":
        c_lat = map_data["last_clicked"]["lat"]
        c_lon = map_data["last_clicked"]["lng"]
        snap_node = find_nearest_node(G, c_lat, c_lon)
        snap_coords = (G.nodes[snap_node]["y"], G.nodes[snap_node]["x"])
        if click_target == "Origin" and st.session_state.get("custom_origin") != snap_coords:
            st.session_state["custom_origin"] = snap_coords
            st.session_state["active_origin_coords"] = snap_coords
            st.rerun()
        elif click_target == "Destination" and st.session_state.get("custom_dest") != snap_coords:
            st.session_state["custom_dest"] = snap_coords
            st.session_state["active_dest_coords"] = snap_coords
            st.rerun()


# ==============================================================================
# TAB 3: ROUTE OPTIMIZATION
# ==============================================================================
with tabs[1]:
    st.subheader("🧭 Pedestrian Route Optimization Engine")
    st.write("Select an origin and destination within HSR Layout to compute and compare routes.")

    col_orig, col_dest = st.columns(2)

    landmarks = list_sample_landmarks()

    with col_orig:
        default_orig_idx = landmarks.index("Sector 5 - BMTC Depot / 5th Main (Paved/Warm)") if "Sector 5 - BMTC Depot / 5th Main (Paved/Warm)" in landmarks else 0
        origin_choice = st.selectbox(
            "Select Origin Landmark:",
            landmarks,
            index=default_orig_idx
        )
        if "custom_origin" in st.session_state:
            origin_coords = st.session_state["custom_origin"]
            st.caption(f"Map-clicked Origin: Lat {origin_coords[0]:.4f}, Lon {origin_coords[1]:.4f}")
            if st.button("Reset Origin to Preset", key="reset_orig"):
                del st.session_state["custom_origin"]
                st.rerun()
        else:
            origin_coords = get_landmark_coords(origin_choice)
            st.caption(f"Lat: {origin_coords[0]:.4f}, Lon: {origin_coords[1]:.4f}")

    with col_dest:
        default_dest_idx = landmarks.index("Sector 1 - Hemavati Park (Dense Green Space)") if "Sector 1 - Hemavati Park (Dense Green Space)" in landmarks else 0
        dest_choice = st.selectbox(
            "Select Destination Landmark:",
            landmarks,
            index=default_dest_idx
        )
        if "custom_dest" in st.session_state:
            dest_coords = st.session_state["custom_dest"]
            st.caption(f"Map-clicked Destination: Lat {dest_coords[0]:.4f}, Lon {dest_coords[1]:.4f}")
            if st.button("Reset Destination to Preset", key="reset_dest"):
                del st.session_state["custom_dest"]
                st.rerun()
        else:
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
            if selected_algorithm.startswith("Dijkstra"):
                heat_dijkstra_res = dijkstra_routing(G, source_node, target_node, weight="heat_cost")
                heat_astar_res = heat_dijkstra_res
            elif selected_algorithm.startswith("A*"):
                heat_astar_res = astar_routing(G, source_node, target_node, weight="heat_cost")
                heat_dijkstra_res = heat_astar_res
            else:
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
# TAB 3: RESULTS
# ==============================================================================
with tabs[2]:
    st.subheader("📋 Multi-Criteria Benchmark Table")

    if "latest_shortest" in st.session_state and "latest_heat_dijkstra" in st.session_state and "latest_heat_astar" in st.session_state:
        comparisons_dict = {
            "shortest_dijkstra": st.session_state["latest_shortest"],
            "heat_dijkstra": st.session_state["latest_heat_dijkstra"],
            "heat_astar": st.session_state["latest_heat_astar"],
        }
        df_benchmark = generate_benchmark_table(comparisons_dict)
        st.dataframe(df_benchmark, use_container_width=True, hide_index=True)
        st.caption(f"λ = {lambda_param:.2f} | Weights: LST={w_lst:.2f}, NDVI={w_ndvi:.2f} | Offline 120-pair benchmark: outputs/benchmark.csv & outputs/sensitivity.png")
    else:
        st.info("Please calculate a route in Route Optimization to view the benchmark table.")


# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #888; font-size: 0.85rem;'>"
    "Heat-Aware Pedestrian Route Optimization Using GIS and Open Geospatial Data | HSR Layout, Bengaluru<br>"
    "Developed with Streamlit, OSMnx, NetworkX, GeoPandas, Rasterio & Folium."
    "</div>",
    unsafe_allow_html=True
)
