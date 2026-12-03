"""Road Network Module for Pedestrian Graph Acquisition and Management.

Uses OSMnx to build the walkable road network, parks, and water bodies for
HSR Layout, Bengaluru, projects the graph to EPSG:32643 (UTM Zone 43N),
and caches it to data/processed/hsr_walk.graphml.
Keeps a synthetic 12x10 grid strictly as an explicit offline fallback.
"""

from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import math
import numpy as np
import networkx as nx
import osmnx as ox
import geopandas as gpd
from shapely.geometry import LineString, Polygon
from pyproj import Transformer

from modules.data_loader import (
    BASE_DIR,
    DEFAULT_BBOX,
    REAL_GRAPH_PATH,
    REAL_PARKS_PATH,
    REAL_WATER_PATH,
    WORKING_CRS,
)

# Coordinate Reference Systems
WGS84_CRS = "EPSG:4326"
UTM_CRS = WORKING_CRS  # EPSG:32643 (UTM Zone 43N)

TRANSFORMER_TO_UTM = Transformer.from_crs(WGS84_CRS, UTM_CRS, always_xy=True)
TRANSFORMER_TO_WGS84 = Transformer.from_crs(UTM_CRS, WGS84_CRS, always_xy=True)

OVERPASS_FALLBACK_URL = "https://maps.mail.ru/osm/tools/overpass/api"


def project_latlon_to_utm(lat: float, lon: float) -> Tuple[float, float]:
    """Convert (latitude, longitude) to (utm_x, utm_y) in metres (EPSG:32643)."""
    utm_x, utm_y = TRANSFORMER_TO_UTM.transform(lon, lat)
    return float(utm_x), float(utm_y)


def project_utm_to_latlon(utm_x: float, utm_y: float) -> Tuple[float, float]:
    """Convert (utm_x, utm_y) in EPSG:32643 to (latitude, longitude) in WGS84."""
    lon, lat = TRANSFORMER_TO_WGS84.transform(utm_x, utm_y)
    return float(lat), float(lon)


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance between two points in metres."""
    r = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return r * c


def _is_default_bbox(bbox: Dict[str, float]) -> bool:
    """Return True if bbox matches DEFAULT_BBOX within 1e-5 degrees."""
    return all(abs(float(bbox[k]) - float(DEFAULT_BBOX[k])) < 1e-5 for k in ("north", "south", "east", "west"))


def _ensure_projected_walk_graph(G: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """Ensure G is projected to EPSG:32643 with consistent UTM lengths and WGS84 lat/lon tags."""
    crs_str = str(G.graph.get("crs", WGS84_CRS)).upper()
    if "32643" not in crs_str:
        G = ox.project_graph(G, to_crs=UTM_CRS)

    G.graph["crs"] = UTM_CRS

    for _, data in G.nodes(data=True):
        ux = float(data.get("utm_x", data.get("x")))
        uy = float(data.get("utm_y", data.get("y")))
        data["x"] = ux
        data["y"] = uy
        data["utm_x"] = ux
        data["utm_y"] = uy
        if "lat" not in data or "lon" not in data or data["lat"] is None or data["lon"] is None:
            lat, lon = project_utm_to_latlon(ux, uy)
            data["lat"] = lat
            data["lon"] = lon
        else:
            data["lat"] = float(data["lat"])
            data["lon"] = float(data["lon"])

    # Compute edge lengths directly from projected EPSG:32643 geometry so lengths
    # and the straight-line UTM heuristic share the exact same Euclidean metric.
    for u, v, _, data in G.edges(keys=True, data=True):
        ux, uy = G.nodes[u]["utm_x"], G.nodes[u]["utm_y"]
        vx, vy = G.nodes[v]["utm_x"], G.nodes[v]["utm_y"]
        straight_utm = math.hypot(vx - ux, vy - uy)

        geom = data.get("geometry")
        if geom is None:
            geom = LineString([(ux, uy), (vx, vy)])
            data["geometry"] = geom
            data["length"] = straight_utm
        else:
            # Ensure projected length is never slightly less than endpoint Euclidean distance
            data["length"] = max(float(geom.length), straight_utm)

    return G


def get_pedestrian_network(
    bbox: Optional[Dict[str, float]] = None,
    use_cache: bool = True,
    cache_path: Optional[Path] = None,
) -> nx.MultiDiGraph:
    """Fetch or load the real walkable OSM road network projected to EPSG:32643.

    Priority:
    1. Load cached projected GraphML from data/processed/hsr_walk.graphml (for default bbox).
    2. Build from OSMnx (using Overpass cache in cache/ or Overpass API) and project to EPSG:32643.
    3. Explicit offline fallback: synthetic 12x10 grid projected to EPSG:32643.
    """
    if bbox is None:
        bbox = DEFAULT_BBOX

    is_default = _is_default_bbox(bbox)
    if cache_path is None:
        cache_path = REAL_GRAPH_PATH

    # 1. Load pre-built projected real OSM graph
    if use_cache and is_default and cache_path.exists():
        try:
            G = ox.load_graphml(cache_path)
            G = _ensure_projected_walk_graph(G)
            if not str(G.graph.get("is_synthetic_fallback", "False")).lower() == "true":
                G.graph["is_synthetic_fallback"] = False
                G.graph["network_source"] = "OpenStreetMap (OSMnx walk, EPSG:32643)"
                return G
        except Exception:
            pass

    # 2. Build real walk graph via OSMnx (uses cache/ JSON if present, else Overpass API)
    north, south, east, west = bbox["north"], bbox["south"], bbox["east"], bbox["west"]
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(BASE_DIR / "cache")
    ox.settings.cache_only_mode = False
    ox.settings.log_console = False
    # Keep default requests_timeout=180 so Overpass cache key matches existing cache files
    ox.settings.overpass_rate_limit = False

    for overpass_url in [None, OVERPASS_FALLBACK_URL]:
        try:
            if overpass_url is not None:
                ox.settings.overpass_url = overpass_url
                ox.settings.requests_timeout = 25
            G_raw = ox.graph_from_bbox(
                bbox=(west, south, east, north),
                network_type="walk",
                simplify=True,
            )
            G = _ensure_projected_walk_graph(G_raw)
            G.graph["is_synthetic_fallback"] = False
            G.graph["network_source"] = "OpenStreetMap (OSMnx walk, EPSG:32643)"

            if use_cache and is_default:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                ox.save_graphml(G, cache_path)
            return G
        except Exception as exc:
            print(f"[Notice] OSMnx walk fetch attempt failed ({exc}).")

    # 3. Explicit offline fallback (never silently treated as real OSM)
    print("[Warning] OSM network unavailable. Using explicit offline synthetic grid fallback.")
    G = generate_fallback_hsr_network(bbox)
    G.graph["is_synthetic_fallback"] = True
    G.graph["network_source"] = "OFFLINE FALLBACK (Synthetic 12x10 Grid)"
    return G


def find_nearest_node(G: nx.Graph, lat: float, lon: float) -> int:
    """Find nearest graph node to (lat, lon) using osmnx.distance.nearest_nodes on projected graph."""
    crs_str = str(G.graph.get("crs", WGS84_CRS)).upper()
    if "32643" in crs_str:
        ux, uy = project_latlon_to_utm(lat, lon)
        return int(ox.distance.nearest_nodes(G, X=ux, Y=uy))
    return int(ox.distance.nearest_nodes(G, X=lon, Y=lat))


def _clean_osm_polygons(gdf: gpd.GeoDataFrame, default_name: str) -> gpd.GeoDataFrame:
    """Keep polygonal geometries and standardize columns for GeoJSON export and Folium."""
    if gdf is None or gdf.empty:
        return gpd.GeoDataFrame(columns=["name", "geometry"], crs=WGS84_CRS)
    gdf = gdf.reset_index()
    gdf = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    if "name" not in gdf.columns:
        gdf["name"] = default_name
    else:
        gdf["name"] = gdf["name"].fillna(default_name).astype(str)
    return gdf[["name", "geometry"]].set_crs(WGS84_CRS, allow_override=True)


def _fetch_parks_water_overpass_geom(
    bbox: Dict[str, float],
    endpoint_url: str = "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Fast Overpass 'out geom' query for parks/gardens and water bodies."""
    import requests
    south, west, north, east = bbox["south"], bbox["west"], bbox["north"], bbox["east"]
    query = (
        f"[out:json][timeout:15];("
        f"way[leisure=park]({south},{west},{north},{east});"
        f"way[leisure=garden]({south},{west},{north},{east});"
        f"way[natural=water]({south},{west},{north},{east});"
        f"relation[natural=water]({south},{west},{north},{east});"
        f");out geom;"
    )
    resp = requests.post(
        endpoint_url,
        data={"data": query},
        headers={"User-Agent": "HeatAwarePedestrianRouting/1.0"},
        timeout=20,
    )
    resp.raise_for_status()
    data = resp.json()

    park_rows = []
    water_rows = []

    def _ring_from_geom(geom_pts):
        coords = [(pt["lon"], pt["lat"]) for pt in geom_pts]
        if len(coords) >= 3:
            if coords[0] != coords[-1]:
                coords.append(coords[0])
            if len(coords) >= 4:
                return Polygon(coords)
        return None

    for el in data.get("elements", []):
        tags = el.get("tags", {})
        name = tags.get("name")
        poly = None
        if el.get("type") == "way" and "geometry" in el:
            poly = _ring_from_geom(el["geometry"])
        elif el.get("type") == "relation" and "members" in el:
            for m in el["members"]:
                if m.get("role") == "outer" and "geometry" in m:
                    poly = _ring_from_geom(m["geometry"])
                    if poly is not None:
                        break
        if poly is None:
            continue
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue
        if tags.get("natural") == "water":
            water_rows.append({"name": name or "OSM Water Body", "geometry": poly})
        elif tags.get("leisure") in ("park", "garden"):
            park_rows.append({"name": name or "OSM Park/Garden", "geometry": poly})

    parks_gdf = gpd.GeoDataFrame(park_rows, crs=WGS84_CRS) if park_rows else gpd.GeoDataFrame(columns=["name", "geometry"], crs=WGS84_CRS)
    water_gdf = gpd.GeoDataFrame(water_rows, crs=WGS84_CRS) if water_rows else gpd.GeoDataFrame(columns=["name", "geometry"], crs=WGS84_CRS)
    return parks_gdf, water_gdf


def get_parks_and_water(
    bbox: Optional[Dict[str, float]] = None,
    fetch_online: bool = True,
) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Retrieve parks (leisure=park/garden) and water bodies (natural=water) from OSM.

    Uses cached GeoJSONs in data/processed/ when available for DEFAULT_BBOX,
    or fetches from OSM Overpass API, falling back to schematic polygons only if offline.
    """
    if bbox is None:
        bbox = DEFAULT_BBOX

    is_default = _is_default_bbox(bbox)

    # 1. Load cached real OSM features if present
    if is_default and REAL_PARKS_PATH.exists() and REAL_WATER_PATH.exists():
        try:
            parks_gdf = gpd.read_file(REAL_PARKS_PATH)
            water_gdf = gpd.read_file(REAL_WATER_PATH)
            parks_gdf.attrs["is_fallback"] = False
            water_gdf.attrs["is_fallback"] = False
            return parks_gdf, water_gdf
        except Exception:
            pass

    # 2. Fetch live from OSM (fast Overpass 'out geom' + OSMnx fallback)
    if fetch_online:
        for endpoint in [
            "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
            "https://overpass-api.de/api/interpreter",
        ]:
            try:
                parks_gdf, water_gdf = _fetch_parks_water_overpass_geom(bbox, endpoint_url=endpoint)
                if not parks_gdf.empty or not water_gdf.empty:
                    if is_default:
                        REAL_PARKS_PATH.parent.mkdir(parents=True, exist_ok=True)
                        parks_gdf.to_file(REAL_PARKS_PATH, driver="GeoJSON")
                        water_gdf.to_file(REAL_WATER_PATH, driver="GeoJSON")
                    parks_gdf.attrs["is_fallback"] = False
                    water_gdf.attrs["is_fallback"] = False
                    return parks_gdf, water_gdf
            except Exception as exc:
                print(f"[Notice] OSM parks/water fetch failed via {endpoint} ({exc}).")

    # 3. Offline fallback schematic features
    agara_poly = Polygon([
        (77.6330, 12.9260), (77.6385, 12.9255),
        (77.6390, 12.9200), (77.6340, 12.9210), (77.6330, 12.9260),
    ])
    water_gdf = gpd.GeoDataFrame(
        [{"name": "Agara Lake (Fallback)", "geometry": agara_poly}],
        crs=WGS84_CRS,
    )
    parks_data = [
        {"name": "HSR Central Park (Fallback)", "geometry": Polygon([(77.6465, 12.9140), (77.6490, 12.9140), (77.6490, 12.9118), (77.6465, 12.9118)])},
        {"name": "Sector 2 Park (Fallback)", "geometry": Polygon([(77.6510, 12.9115), (77.6530, 12.9115), (77.6530, 12.9090), (77.6510, 12.9090)])},
        {"name": "Sector 7 Park (Fallback)", "geometry": Polygon([(77.6420, 12.9270), (77.6445, 12.9270), (77.6445, 12.9250), (77.6420, 12.9250)])},
        {"name": "Sector 3 Park (Fallback)", "geometry": Polygon([(77.6415, 12.9098), (77.6440, 12.9098), (77.6440, 12.9080), (77.6415, 12.9080)])},
    ]
    parks_gdf = gpd.GeoDataFrame(parks_data, crs=WGS84_CRS)
    parks_gdf.attrs["is_fallback"] = True
    water_gdf.attrs["is_fallback"] = True
    return parks_gdf, water_gdf


def generate_fallback_hsr_network(bbox: Dict[str, float]) -> nx.MultiDiGraph:
    """Generate an explicit offline fallback 12x10 synthetic street grid projected to EPSG:32643."""
    G = nx.MultiDiGraph()
    G.graph["crs"] = UTM_CRS
    G.graph["is_synthetic_fallback"] = True
    G.graph["network_source"] = "OFFLINE FALLBACK (Synthetic 12x10 Grid)"

    west, south, east, north = bbox["west"], bbox["south"], bbox["east"], bbox["north"]
    lons = list(np.linspace(west + 0.002, east - 0.002, 12))
    lats = list(np.linspace(south + 0.002, north - 0.002, 10))

    node_id = 1
    grid = {}

    for i, lat in enumerate(lats):
        for j, lon in enumerate(lons):
            jitter_lat = ((i * 3 + j * 7) % 5 - 2) * 0.00012
            jitter_lon = ((i * 5 + j * 2) % 5 - 2) * 0.00012
            actual_lat = float(lat + jitter_lat)
            actual_lon = float(lon + jitter_lon)
            ux, uy = project_latlon_to_utm(actual_lat, actual_lon)

            G.add_node(
                node_id,
                x=ux,
                y=uy,
                utm_x=ux,
                utm_y=uy,
                lat=actual_lat,
                lon=actual_lon,
            )
            grid[(i, j)] = node_id
            node_id += 1

    def _add_bidir(u_id: int, v_id: int, highway: str) -> None:
        ux, uy = G.nodes[u_id]["utm_x"], G.nodes[u_id]["utm_y"]
        vx, vy = G.nodes[v_id]["utm_x"], G.nodes[v_id]["utm_y"]
        dist = math.hypot(vx - ux, vy - uy)
        G.add_edge(u_id, v_id, 0, length=dist, highway=highway, geometry=LineString([(ux, uy), (vx, vy)]))
        G.add_edge(v_id, u_id, 0, length=dist, highway=highway, geometry=LineString([(vx, vy), (ux, uy)]))

    for i in range(len(lats)):
        for j in range(len(lons)):
            curr_id = grid[(i, j)]
            if j < len(lons) - 1:
                _add_bidir(curr_id, grid[(i, j + 1)], "footway")
            if i < len(lats) - 1:
                _add_bidir(curr_id, grid[(i + 1, j)], "residential")
            if i % 3 == 0 and j % 3 == 0 and i < len(lats) - 1 and j < len(lons) - 1:
                _add_bidir(curr_id, grid[(i + 1, j + 1)], "path")

    return G
