"""Visualization Module for Interactive Maps and Analytical Plotly Charts.

Builds Folium interactive maps with layered raster overlays (LST, NDVI),
pedestrian network geometries, origin/destination markers, and routed polylines.
Also creates Plotly figures comparing algorithm efficiency and route metrics.
"""

from typing import Dict, Any, List, Optional, Tuple
import folium
from folium import plugins
import geopandas as gpd
import plotly.graph_objects as go
import plotly.express as px

from modules.data_loader import MAP_CENTER, DEFAULT_ZOOM
from modules.satellite_processing import raster_to_png_data_url, get_wgs84_overlay


def build_folium_map(center: Tuple[float, float] = MAP_CENTER,
                     zoom: int = DEFAULT_ZOOM,
                     lst_raster: Optional[Dict[str, Any]] = None,
                     ndvi_raster: Optional[Dict[str, Any]] = None,
                     parks_gdf: Optional[gpd.GeoDataFrame] = None,
                     water_gdf: Optional[gpd.GeoDataFrame] = None,
                     shortest_route: Optional[Dict[str, Any]] = None,
                     heat_route: Optional[Dict[str, Any]] = None,
                     start_coords: Optional[Tuple[float, float]] = None,
                     end_coords: Optional[Tuple[float, float]] = None,
                     show_lst_default: bool = True,
                     show_ndvi_default: bool = False) -> folium.Map:
    """Construct a multi-layer interactive Folium map."""
    m = folium.Map(
        location=center,
        zoom_start=zoom,
        tiles=None,
        control_scale=True
    )

    # Base layers (100% Free & Open - No API keys required)
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="OpenStreetMap (Standard Streets)",
        control=True
    ).add_to(m)

    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ",
        name="Clean Light Canvas (Minimal)",
        control=True
    ).add_to(m)

    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics",
        name="Satellite Imagery (Aerial View)",
        control=True
    ).add_to(m)

    folium.TileLayer(
        tiles="https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
        attr='Map data &copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> | Style &copy; <a href="https://opentopomap.org">OpenTopoMap</a>',
        name="Topographic Terrain",
        control=True
    ).add_to(m)

    aoi_bounds = None

    # 1. Overlay LST Raster (reproject to EPSG:4326 if needed for Leaflet ImageOverlay)
    if lst_raster is not None and "data" in lst_raster:
        try:
            lst_disp, (west, south, east, north) = get_wgs84_overlay(lst_raster)
            aoi_bounds = [[south, west], [north, east]]
            lst_url = raster_to_png_data_url(
                lst_disp,
                colormap_name="turbo",
                alpha=0.62
            )
            if lst_url:
                folium.raster_layers.ImageOverlay(
                    image=lst_url,
                    bounds=[[south, west], [north, east]],
                    name="🔥 Land Surface Temperature (LST)",
                    opacity=0.65,
                    interactive=True,
                    show=show_lst_default
                ).add_to(m)
        except Exception as e:
            print(f"[Warning] Could not render LST raster overlay: {e}")

    # 2. Overlay NDVI Raster
    if ndvi_raster is not None and "data" in ndvi_raster:
        try:
            ndvi_disp, (west, south, east, north) = get_wgs84_overlay(ndvi_raster)
            ndvi_url = raster_to_png_data_url(
                ndvi_disp,
                colormap_name="YlGn",
                vmin=-0.1,
                vmax=0.75,
                alpha=0.62
            )
            if ndvi_url:
                folium.raster_layers.ImageOverlay(
                    image=ndvi_url,
                    bounds=[[south, west], [north, east]],
                    name="🌿 Vegetation Index (NDVI)",
                    opacity=0.65,
                    interactive=True,
                    show=show_ndvi_default
                ).add_to(m)
        except Exception as e:
            print(f"[Warning] Could not render NDVI raster overlay: {e}")

    # 3. Water bodies
    if water_gdf is not None and not water_gdf.empty:
        water_group = folium.FeatureGroup(name="💧 Water Bodies (Agara Lake)", show=True)
        folium.GeoJson(
            water_gdf,
            style_function=lambda x: {
                "fillColor": "#0077b6",
                "color": "#03045e",
                "weight": 2,
                "fillOpacity": 0.45
            },
            tooltip=folium.GeoJsonTooltip(fields=["name"] if "name" in water_gdf.columns else [])
        ).add_to(water_group)
        water_group.add_to(m)

    # 4. Parks and green spaces
    if parks_gdf is not None and not parks_gdf.empty:
        parks_group = folium.FeatureGroup(name="🌳 Parks & Green Spaces", show=True)
        folium.GeoJson(
            parks_gdf,
            style_function=lambda x: {
                "fillColor": "#2d6a4f",
                "color": "#1b4332",
                "weight": 2,
                "fillOpacity": 0.45
            },
            tooltip=folium.GeoJsonTooltip(fields=["name"] if "name" in parks_gdf.columns else [])
        ).add_to(parks_group)
        parks_group.add_to(m)

    # 5. Shortest Route Polyline (Red/Coral)
    if shortest_route and shortest_route.get("success") and shortest_route.get("coordinates"):
        coords = shortest_route["coordinates"]
        dist = shortest_route["total_distance"]
        heat = shortest_route["avg_heat_score"]
        temp = shortest_route.get("avg_lst", 33.0)

        folium.PolyLine(
            locations=coords,
            color="#e63946",
            weight=5.5,
            opacity=0.9,
            dash_array="6, 8",
            tooltip=f"<b>Shortest Route (Conventional)</b><br>Distance: {dist:.1f} m<br>Avg Heat Score: {heat:.3f}<br>Est. Temp: {temp:.1f} °C",
            name="📏 Shortest Route (Dijkstra)"
        ).add_to(m)

    # 6. Heat-Aware Route Polyline (Green/Emerald)
    if heat_route and heat_route.get("success") and heat_route.get("coordinates"):
        coords = heat_route["coordinates"]
        dist = heat_route["total_distance"]
        heat = heat_route["avg_heat_score"]
        temp = heat_route.get("avg_lst", 29.5)
        algo = heat_route.get("algorithm", "Heat-Aware")

        folium.PolyLine(
            locations=coords,
            color="#06d6a0",
            weight=6.5,
            opacity=0.95,
            tooltip=f"<b>Heat-Aware Route ({algo})</b><br>Distance: {dist:.1f} m<br>Avg Heat Score: {heat:.3f}<br>Est. Temp: {temp:.1f} °C",
            name="🛡️ Heat-Aware Route (Optimized)"
        ).add_to(m)

    # 7. Start & End Markers
    if start_coords:
        folium.Marker(
            location=start_coords,
            popup="<b>Origin (Start)</b>",
            tooltip="Origin",
            icon=folium.Icon(color="green", icon="play", prefix="fa")
        ).add_to(m)

    if end_coords:
        folium.Marker(
            location=end_coords,
            popup="<b>Destination (End)</b>",
            tooltip="Destination",
            icon=folium.Icon(color="red", icon="flag-checkered", prefix="fa")
        ).add_to(m)

    # Custom Floating Legend (bottom-right, above attribution, theme-safe high contrast)
    legend_html = """
    <div style="
        position: fixed;
        bottom: 28px;
        right: 16px;
        width: 240px;
        background: #ffffff;
        color: #111111;
        opacity: 1;
        border: 1px solid #999;
        border-radius: 6px;
        padding: 8px 10px;
        font: 13px/1.4 Arial, sans-serif;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.28);
        z-index: 9999;
    ">
        <div style="font-weight: 700; color: #111111; margin-bottom: 6px;">Route Map Legend</div>
        <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 4px;">
            <span style="display:inline-block; width:14px; height:14px; background:#e63946; border:1px solid #333; flex-shrink:0;"></span>
            <span style="color:#111111;">Shortest Route (Direct)</span>
        </div>
        <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 4px;">
            <span style="display:inline-block; width:14px; height:14px; background:#06d6a0; border:1px solid #333; flex-shrink:0;"></span>
            <span style="color:#111111;">Heat-Aware Route (Shaded)</span>
        </div>
        <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 4px;">
            <span style="display:inline-block; width:14px; height:14px; background:#2d6a4f; border:1px solid #333; flex-shrink:0;"></span>
            <span style="color:#111111;">Parks / Green Spaces</span>
        </div>
        <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 6px;">
            <span style="display:inline-block; width:14px; height:14px; background:#0077b6; border:1px solid #333; flex-shrink:0;"></span>
            <span style="color:#111111;">Agara Lake / Water</span>
        </div>
        <div style="border-top: 1px solid #ccc; padding-top: 5px;">
            <div style="height: 10px; width: 100%; border: 1px solid #333; border-radius: 2px; background: linear-gradient(to right, #1d4ed8, #10b981, #facc15, #ef4444); margin-bottom: 3px;"></div>
            <div style="display: flex; justify-content: space-between; font-size: 11px;">
                <span style="color:#111111;">Green/Blue: Low Heat</span>
                <span style="color:#111111;">Red/Yellow: High Heat</span>
            </div>
        </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    if aoi_bounds is not None:
        m.fit_bounds(aoi_bounds)

    # Add Layer Control
    folium.LayerControl(collapsed=False).add_to(m)
    plugins.Fullscreen(position="topright").add_to(m)

    return m


def create_tradeoff_chart(shortest_res: Dict[str, Any],
                          heat_res: Dict[str, Any]) -> go.Figure:
    """Plotly bar chart comparing Distance vs Heat Score between routes."""
    categories = ["Shortest Route (Dijkstra)", "Heat-Aware Route (Optimized)"]
    distances = [shortest_res.get("total_distance", 0), heat_res.get("total_distance", 0)]
    heat_scores = [shortest_res.get("avg_heat_score", 0) * 100, heat_res.get("avg_heat_score", 0) * 100]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=categories,
        y=distances,
        name="Distance (metres)",
        marker_color=["#e63946", "#06d6a0"],
        yaxis="y1",
        text=[f"{d:.1f} m" for d in distances],
        textposition="auto"
    ))

    fig.add_trace(go.Scatter(
        x=categories,
        y=heat_scores,
        name="Avg Heat Exposure (%)",
        mode="lines+markers+text",
        marker=dict(size=14, color="#f77f00"),
        line=dict(width=3, color="#f77f00"),
        yaxis="y2",
        text=[f"{h:.1f}%" for h in heat_scores],
        textposition="top center"
    ))

    fig.update_layout(
        title="Route Trade-off: Walking Distance vs Heat Exposure",
        xaxis=dict(title="Routing Strategy"),
        yaxis=dict(title="Distance (metres)", side="left", showgrid=True),
        yaxis2=dict(
            title="Heat Exposure Index (0-100%)",
            side="right",
            overlaying="y",
            range=[0, 110],
            showgrid=False
        ),
        legend=dict(x=0.02, y=1.15, orientation="h"),
        template="plotly_white",
        margin=dict(l=40, r=40, t=60, b=40),
        height=380
    )
    return fig
