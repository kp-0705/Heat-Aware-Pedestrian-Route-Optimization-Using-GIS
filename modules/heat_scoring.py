"""Heat Score Generation Module for Pedestrian Road Networks.

Samples raster cells (LST and NDVI) along road segments, normalizes heat scores
between 0.0 and 1.0, and computes heat-weighted edge costs:
    Cost = Distance * (1 + lambda * HeatScore)
"""

from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import networkx as nx
from shapely.geometry import LineString, Point
import rasterio
from pyproj import Transformer

from modules.satellite_processing import normalize_raster


def sample_raster_at_point(raster_data: np.ndarray,
                           transform: Any,
                           lon: float,
                           lat: float,
                           default_val: float = 0.5) -> float:
    """Sample a single raster cell value at geographic coordinate (lon, lat).

    Parameters
    ----------
    raster_data : 2D np.ndarray
        Raster grid.
    transform : affine.Affine
        Affine transformation matrix from rasterio.
    lon : float
        Longitude (x).
    lat : float
        Latitude (y).
    default_val : float
        Fallback value if point falls outside raster bounds or is NaN.

    Returns
    -------
    float
        Sampled value.
    """
    rows, cols = raster_data.shape
    try:
        r, c = rasterio.transform.rowcol(transform, lon, lat)
        if 0 <= r < rows and 0 <= c < cols:
            val = raster_data[r, c]
            if np.isnan(val):
                return default_val
            return float(val)
        return default_val
    except Exception:
        return default_val


def sample_raster_along_geometry(geom: LineString,
                                 raster_data: np.ndarray,
                                 transform: Any,
                                 num_samples: int = 5,
                                 default_val: float = 0.5,
                                 coord_transformer: Optional[Transformer] = None) -> float:
    """Sample raster cells at regular intervals along a LineString geometry and return average."""
    if geom is None or geom.is_empty:
        return default_val

    sample_fractions = np.linspace(0.0, 1.0, num_samples)
    values = []

    for frac in sample_fractions:
        pt = geom.interpolate(frac, normalized=True)
        x, y = pt.x, pt.y
        if coord_transformer is not None:
            x, y = coord_transformer.transform(x, y)
        val = sample_raster_at_point(raster_data, transform, x, y, default_val)
        values.append(val)

    return float(np.mean(values)) if values else default_val


def _make_crs_transformer(graph_crs: Any, raster_crs: Any) -> Optional[Transformer]:
    """Build pyproj Transformer if graph CRS and raster CRS differ."""
    if not graph_crs or not raster_crs:
        return None
    if str(graph_crs).upper() == str(raster_crs).upper():
        return None
    return Transformer.from_crs(graph_crs, raster_crs, always_xy=True)


def calculate_heat_scores(G: nx.Graph,
                          lst_raster: Dict[str, Any],
                          ndvi_raster: Optional[Dict[str, Any]] = None,
                          lambda_weight: float = 2.0,
                          w_lst: float = 0.7,
                          w_ndvi: float = 0.3,
                          formula: str = "linear") -> nx.Graph:
    """Attach heat scores and heat-weighted costs to all edges in network G.

    Formulas:
        Linear (default):
            HeatScore = w_lst * LST_norm + w_ndvi * (1 - NDVI_norm)
            (defaults: w_lst = 0.7, w_ndvi = 0.3, 2nd-98th percentile normalization)
        Multiplicative (legacy):
            HeatScore = LST_norm * (1 - 0.35 * NDVI_norm)

        Edge Cost:
            Cost = Distance * (1 + lambda * HeatScore)

    Parameters
    ----------
    G : nx.Graph or nx.MultiDiGraph
        Road network graph.
    lst_raster : dict
        LST raster dict from satellite_processing.read_raster.
    ndvi_raster : dict, optional
        NDVI raster dict from satellite_processing.read_raster.
    lambda_weight : float
        Heat penalty coefficient (>= 0.0).
    w_lst : float
        Weight on normalized LST (default 0.7).
    w_ndvi : float
        Weight on normalized vegetation deficit (1 - NDVI_norm, default 0.3).
    formula : str
        'linear' (default) or 'multiplicative'.

    Returns
    -------
    nx.Graph
        Graph with updated edge attributes: 'heat_score', 'heat_cost', 'raw_lst', 'ndvi_score'.
    """
    # Normalize weights cleanly for linear combination
    w_sum = float(w_lst) + float(w_ndvi)
    w1 = float(w_lst) / w_sum if w_sum > 0 else 0.7
    w2 = float(w_ndvi) / w_sum if w_sum > 0 else 0.3
    # Determine CRS transformers between graph CRS and raster CRS
    graph_crs = G.graph.get("crs", "EPSG:4326")
    lst_transformer = _make_crs_transformer(graph_crs, lst_raster.get("crs"))

    # 1. Normalize LST raster to [0, 1]
    lst_data = lst_raster["data"]
    lst_transform = lst_raster["transform"]
    norm_lst = normalize_raster(lst_data, clip_percentiles=(2.0, 98.0))
    mean_norm_lst = float(np.nanmean(norm_lst)) if not np.isnan(np.nanmean(norm_lst)) else 0.5

    # 2. Normalize NDVI if available
    has_ndvi = ndvi_raster is not None and "data" in ndvi_raster
    if has_ndvi:
        ndvi_data = ndvi_raster["data"]
        ndvi_transform = ndvi_raster["transform"]
        ndvi_transformer = _make_crs_transformer(graph_crs, ndvi_raster.get("crs"))
        norm_ndvi = normalize_raster(ndvi_data, clip_percentiles=(2.0, 98.0))
        mean_norm_ndvi = float(np.nanmean(norm_ndvi)) if not np.isnan(np.nanmean(norm_ndvi)) else 0.5
    else:
        norm_ndvi = None
        ndvi_transform = None
        ndvi_transformer = None
        mean_norm_ndvi = 0.0

    # 3. Iterate edges and assign heat scores
    for u, v, data in G.edges(data=True):
        length = float(data.get("length", 50.0))

        # Retrieve or construct geometry
        geom = data.get("geometry")
        if geom is None:
            u_node = G.nodes[u]
            v_node = G.nodes[v]
            geom = LineString([(u_node["x"], u_node["y"]), (v_node["x"], v_node["y"])])
            data["geometry"] = geom

        # Sample normalized LST
        sampled_norm_lst = sample_raster_along_geometry(
            geom, norm_lst, lst_transform, num_samples=5, default_val=mean_norm_lst,
            coord_transformer=lst_transformer
        )

        # Sample NDVI if available
        if has_ndvi:
            sampled_norm_ndvi = sample_raster_along_geometry(
                geom, norm_ndvi, ndvi_transform, num_samples=5, default_val=mean_norm_ndvi,
                coord_transformer=ndvi_transformer
            )
            if formula == "multiplicative":
                effective_heat = sampled_norm_lst * (1.0 - 0.35 * sampled_norm_ndvi)
            else:
                effective_heat = w1 * sampled_norm_lst + w2 * (1.0 - sampled_norm_ndvi)
            effective_heat = float(np.clip(effective_heat, 0.0, 1.0))
            data["ndvi_score"] = round(sampled_norm_ndvi, 4)
        else:
            effective_heat = float(np.clip(sampled_norm_lst, 0.0, 1.0))
            data["ndvi_score"] = 0.0

        # Sample raw temperature for physical context
        raw_lst = sample_raster_along_geometry(
            geom, lst_data, lst_transform, num_samples=3, default_val=lst_raster.get("mean", 32.0),
            coord_transformer=lst_transformer
        )

        data["heat_score"] = round(effective_heat, 4)
        data["raw_lst"] = round(raw_lst, 2)

        # Apply cost formula: Cost = Distance * (1 + lambda * HeatScore)
        cost = length * (1.0 + float(lambda_weight) * effective_heat)
        data["heat_cost"] = cost

    return G


def update_edge_costs(G: nx.Graph, lambda_weight: float) -> nx.Graph:
    """Dynamically update edge 'heat_cost' using pre-sampled 'heat_score' without re-reading rasters."""
    lambda_val = float(lambda_weight)
    for u, v, data in G.edges(data=True):
        length = float(data.get("length", 1.0))
        heat_score = float(data.get("heat_score", 0.5))
        data["heat_cost"] = length * (1.0 + lambda_val * heat_score)
    return G


def export_edges_geopackage(G: nx.Graph, out_path: Any) -> Any:
    """Export scored pedestrian network edges to GeoPackage (.gpkg) for QGIS inspection.

    Includes columns: u, v, length, heat_score, ndvi_score, raw_lst, highway, geometry.
    """
    from pathlib import Path
    import geopandas as gpd

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    crs = G.graph.get("crs", "EPSG:32643")

    rows = []
    for u, v, data in G.edges(data=True):
        geom = data.get("geometry")
        if geom is None:
            geom = LineString([(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])])
        hw = data.get("highway", "unclassified")
        if isinstance(hw, list):
            hw = ",".join(str(x) for x in hw)
        rows.append(
            {
                "u": str(u),
                "v": str(v),
                "length": round(float(data.get("length", 0.0)), 3),
                "heat_score": float(data.get("heat_score", 0.5)),
                "ndvi_score": float(data.get("ndvi_score", 0.0)),
                "raw_lst": float(data.get("raw_lst", 32.0)),
                "highway": str(hw),
                "geometry": geom,
            }
        )

    gdf = gpd.GeoDataFrame(rows, crs=crs)
    gdf.to_file(out_path, layer="edges_heat", driver="GPKG")
    return out_path
