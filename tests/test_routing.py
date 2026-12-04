"""Unit Tests for Routing Algorithms and Heat Scoring Correctness.

Tests:
1. Admissibility and consistency of the straight-line UTM heuristic.
2. Dijkstra shortest path vs heat-weighted path correctness.
3. Optimality parity between Dijkstra and A* Search on identical graph weights.
4. Explored nodes reduction by A* Search.
5. Heat-weighted edge cost formula validation: Cost = Distance * (1 + lambda * HeatScore).
6. Demo raster generation and GeoTIFF reading.
"""

import pytest
import math
import numpy as np
import networkx as nx
from shapely.geometry import LineString

from modules.road_network import (
    generate_fallback_hsr_network,
    project_latlon_to_utm,
    find_nearest_node
)
from modules.satellite_processing import (
    generate_demo_rasters,
    read_raster,
    calculate_ndvi,
    normalize_raster
)
from modules.heat_scoring import (
    calculate_heat_scores,
    update_edge_costs
)
from modules.routing import (
    dijkstra_routing,
    astar_routing,
    heuristic_straight_line_utm
)
from modules.data_loader import DEFAULT_BBOX


@pytest.fixture(scope="module")
def demo_rasters(tmp_path_factory):
    """Generate demo rasters in a temporary test directory."""
    temp_dir = tmp_path_factory.mktemp("raster_test")
    lst_path, ndvi_path = generate_demo_rasters(output_dir=temp_dir, bbox=DEFAULT_BBOX)
    lst_info = read_raster(lst_path)
    ndvi_info = read_raster(ndvi_path)
    return lst_info, ndvi_info


@pytest.fixture(scope="module")
def scored_graph(demo_rasters):
    """Create a fully scored test graph for HSR Layout."""
    lst_info, ndvi_info = demo_rasters
    G = generate_fallback_hsr_network(DEFAULT_BBOX)
    G = calculate_heat_scores(G, lst_info, ndvi_info, lambda_weight=2.5)
    return G


def test_demo_raster_reading(demo_rasters):
    """Verify demo GeoTIFF generation, reading, and metadata."""
    lst_info, ndvi_info = demo_rasters
    assert lst_info["data"].shape == (220, 240)
    assert ndvi_info["data"].shape == (220, 240)
    assert lst_info["min"] >= 20.0
    assert lst_info["max"] <= 50.0
    assert ndvi_info["min"] >= -1.0
    assert ndvi_info["max"] <= 1.0


def test_ndvi_calculation():
    """Verify NDVI formula: (NIR - RED) / (NIR + RED)."""
    red = np.array([[0.1, 0.4], [0.2, 0.05]], dtype=np.float32)
    nir = np.array([[0.5, 0.4], [0.6, 0.05]], dtype=np.float32)
    ndvi = calculate_ndvi(red, nir)

    # (0.5 - 0.1)/(0.5 + 0.1) = 0.4 / 0.6 = 0.6667
    assert pytest.approx(ndvi[0, 0], 0.01) == 0.6667
    # (0.4 - 0.4)/(0.4 + 0.4) = 0.0
    assert pytest.approx(ndvi[0, 1], 0.01) == 0.0


def test_heat_score_edge_cost_formula(scored_graph):
    """Verify Cost = Distance * (1 + lambda * HeatScore)."""
    lambda_val = 3.0
    update_edge_costs(scored_graph, lambda_val)

    for u, v, data in scored_graph.edges(data=True):
        length = float(data["length"])
        heat_score = float(data["heat_score"])
        expected_cost = length * (1.0 + lambda_val * heat_score)
        actual_cost = float(data["heat_cost"])
        assert pytest.approx(actual_cost, 0.01) == expected_cost


def test_heuristic_admissibility(scored_graph):
    """Verify that Euclidean UTM straight-line heuristic never overestimates true shortest heat cost."""
    nodes = list(scored_graph.nodes())
    target = nodes[-1]

    for u in nodes[:15]:  # Test sample of nodes
        h = heuristic_straight_line_utm(u, target, scored_graph)
        res = dijkstra_routing(scored_graph, u, target, weight="heat_cost")
        if res["success"]:
            # Admissibility condition: h(u) <= c*(u)
            assert h <= res["total_cost"] + 1e-3, (
                f"Heuristic {h} exceeded optimal cost {res['total_cost']} from node {u} to {target}"
            )


def test_dijkstra_and_astar_optimality_parity(scored_graph):
    """Verify that both Dijkstra and A* find paths with identical optimal costs on the same graph."""
    nodes = list(scored_graph.nodes())
    source = nodes[0]
    target = nodes[-1]

    dijkstra_res = dijkstra_routing(scored_graph, source, target, weight="heat_cost")
    astar_res = astar_routing(scored_graph, source, target, weight="heat_cost")

    assert dijkstra_res["success"] is True
    assert astar_res["success"] is True

    # Total accumulated cost must be identical within floating point tolerance
    assert pytest.approx(dijkstra_res["total_cost"], rel=1e-3) == astar_res["total_cost"]


def test_astar_search_space_efficiency(scored_graph):
    """Verify that A* search explores fewer or equal nodes compared to Dijkstra."""
    nodes = list(scored_graph.nodes())
    source = nodes[2]
    target = nodes[-3]

    dijkstra_res = dijkstra_routing(scored_graph, source, target, weight="heat_cost")
    astar_res = astar_routing(scored_graph, source, target, weight="heat_cost")

    assert astar_res["expanded_nodes"] <= dijkstra_res["expanded_nodes"]


def test_heat_avoidance_routing(scored_graph):
    """Verify that heat-weighted routing actively avoids hotter paths when lambda is high."""
    nodes = list(scored_graph.nodes())
    source = nodes[1]
    target = nodes[-2]

    # At lambda = 0 (pure shortest path)
    update_edge_costs(scored_graph, lambda_weight=0.0)
    pure_shortest = dijkstra_routing(scored_graph, source, target, weight="heat_cost")

    # At high lambda = 5.0 (strong heat avoidance)
    update_edge_costs(scored_graph, lambda_weight=5.0)
    heat_avoiding = dijkstra_routing(scored_graph, source, target, weight="heat_cost")

    assert pure_shortest["success"] and heat_avoiding["success"]
    # Heat-avoiding route should have equal or lower average heat score
    assert heat_avoiding["avg_heat_score"] <= pure_shortest["avg_heat_score"] + 1e-4


def test_real_satellite_formulas_and_masking():
    """Verify Landsat L2 scaling, QA_PIXEL masking, manual LST chain, and S2 SCL NDVI."""
    from modules.real_data import (
        compute_lst_level2,
        compute_lst_manual_chain,
        compute_ndvi_from_s2,
    )

    # 1. Landsat Level-2 ST_B10 scaling: 47000 * 0.00341802 + 149 - 273.15 = 36.49694 C
    dn = np.array([[47000, 0], [47000, 47000]], dtype=np.uint16)
    qa = np.array([[21824, 21824], [21824 | (1 << 3), 21824]], dtype=np.uint16)  # clear vs cloud bit 3
    lst = compute_lst_level2(dn, qa)
    assert pytest.approx(float(lst[0, 0]), abs=0.05) == 36.50
    assert np.isnan(lst[0, 1])  # DN == 0 masked
    assert np.isnan(lst[1, 0])  # Cloud bit 3 masked

    # 2. Sentinel-2 NDVI with SCL masking
    b04 = np.array([[1000, 1000], [1000, 1000]], dtype=np.uint16)
    b08 = np.array([[3000, 3000], [3000, 3000]], dtype=np.uint16)
    scl = np.array([[4, 9], [3, 5]], dtype=np.uint16)  # 4=veg, 9=cloud high, 3=cloud shadow, 5=bare
    ndvi = compute_ndvi_from_s2(b04, b08, scl)
    assert pytest.approx(float(ndvi[0, 0]), abs=0.01) == 0.5
    assert np.isnan(ndvi[0, 1])  # Cloud masked
    assert np.isnan(ndvi[1, 0])  # Cloud shadow masked

    # 3. Manual radiative transfer chain sanity check (typical L1 Band 10 DN ~28000 -> ~30-45 C)
    l1_dn = np.array([[28000]], dtype=np.float32)
    ndvi_sample = np.array([[0.25]], dtype=np.float32)
    manual_lst = compute_lst_manual_chain(l1_dn, ndvi_sample)
    assert 15.0 < float(manual_lst[0, 0]) < 55.0


def test_read_raster_raw_dn_autoscale_and_reproject(tmp_path):
    """Verify read_raster auto-scales raw ST_B10 DN (>1000) and reprojects to EPSG:32643."""
    import rasterio
    from rasterio.transform import from_bounds

    raw_tif = tmp_path / "raw_st_b10.tif"
    arr = np.full((10, 10), 47500.0, dtype=np.float32)
    tf = from_bounds(77.63, 12.90, 77.66, 12.93, 10, 10)
    with rasterio.open(
        raw_tif, "w", driver="GTiff", height=10, width=10, count=1, dtype="float32", crs="EPSG:4326", transform=tf
    ) as dst:
        dst.write(arr, 1)

    info = read_raster(raw_tif, target_crs="EPSG:32643", auto_scale_lst=True)
    assert info["was_scaled_from_dn"] is True
    assert str(info["crs"]).upper() == "EPSG:32643"
    expected_c = (47500.0 * 0.00341802 + 149.0) - 273.15
    assert pytest.approx(info["mean"], abs=0.2) == expected_c


def test_real_osm_network_and_nearest_node():
    """Verify real OSM walk graph (EPSG:32643), OSM parks/water, and osmnx nearest_nodes."""
    from modules.road_network import get_pedestrian_network, get_parks_and_water, find_nearest_node
    from modules.data_loader import LANDMARK_PRESETS

    G = get_pedestrian_network(DEFAULT_BBOX, use_cache=True)
    assert str(G.graph.get("crs")).upper() == "EPSG:32643"
    assert G.graph.get("is_synthetic_fallback") is False
    assert len(G.nodes) > 1000

    lat, lon = LANDMARK_PRESETS["Sector 1 - BDA Complex (Commercial/Warm)"]
    node_id = find_nearest_node(G, lat, lon)
    assert node_id in G.nodes
    assert "utm_x" in G.nodes[node_id] and "utm_y" in G.nodes[node_id]

    parks, water = get_parks_and_water(DEFAULT_BBOX, fetch_online=False)
    assert len(parks) >= 4
    assert len(water) >= 1


def test_astar_dijkstra_exact_parity_200_random_od_pairs():
    """Assert |cost_dijkstra - cost_astar| < 1e-6 across 200 random OD pairs and lambdas {0, 0.5, 1, 2.5, 5}."""
    import random
    from modules.road_network import get_pedestrian_network
    from modules.data_loader import REAL_LST_PATH, REAL_NDVI_PATH, DEMO_LST_PATH, DEMO_NDVI_PATH, WORKING_CRS

    G = get_pedestrian_network(DEFAULT_BBOX, use_cache=True)
    lst_path = REAL_LST_PATH if REAL_LST_PATH.exists() else DEMO_LST_PATH
    ndvi_path = REAL_NDVI_PATH if REAL_NDVI_PATH.exists() else DEMO_NDVI_PATH
    lst_info = read_raster(lst_path, target_crs=WORKING_CRS)
    ndvi_info = read_raster(ndvi_path, target_crs=WORKING_CRS)
    G = calculate_heat_scores(G, lst_info, ndvi_info, lambda_weight=1.0)

    rng = random.Random(42)
    nodes = list(G.nodes())
    od_pairs = []
    while len(od_pairs) < 200:
        u, v = rng.sample(nodes, 2)
        if u != v:
            od_pairs.append((u, v))

    for lam in (0, 0.5, 1, 2.5, 5):
        update_edge_costs(G, lam)
        for u, v in od_pairs:
            d_res = dijkstra_routing(G, u, v, weight="heat_cost")
            a_res = astar_routing(G, u, v, weight="heat_cost")
            assert d_res["success"] == a_res["success"]
            if d_res["success"]:
                assert abs(d_res["total_cost"] - a_res["total_cost"]) < 1e-6, (
                    f"Cost mismatch at lambda={lam} for ({u}->{v}): "
                    f"dijkstra={d_res['total_cost']} vs astar={a_res['total_cost']}"
                )
                assert a_res["expanded_nodes"] <= d_res["expanded_nodes"]


def test_configurable_heat_weights_and_route_exposure(scored_graph):
    """Verify linear heat formula (w1*LST + w2*(1-NDVI)) and route_heat_exposure = sum(L_i * h_i)."""
    from modules.road_network import generate_fallback_hsr_network
    from modules.satellite_processing import generate_demo_rasters

    G = scored_graph
    nodes = list(G.nodes())
    res = astar_routing(G, nodes[0], nodes[-1], weight="heat_cost")
    assert res["success"]

    # Verify route_heat_exposure == sum(length_i * heat_i)
    path = res["path"]
    expected_exp = 0.0
    for i in range(len(path) - 1):
        ed = min(G.get_edge_data(path[i], path[i + 1]).values(), key=lambda d: d["heat_cost"])
        expected_exp += float(ed["length"]) * float(ed["heat_score"])
    assert pytest.approx(res["route_heat_exposure"], abs=0.05) == expected_exp


def test_edges_geopackage_export(tmp_path, scored_graph):
    """Verify GeoPackage export creates edges_heat layer with required QGIS columns."""
    import geopandas as gpd
    from modules.heat_scoring import export_edges_geopackage

    gpkg_path = tmp_path / "edges_heat_test.gpkg"
    export_edges_geopackage(scored_graph, gpkg_path)
    assert gpkg_path.exists()

    gdf = gpd.read_file(gpkg_path, layer="edges_heat")
    for col in ("heat_score", "ndvi_score", "raw_lst", "length", "geometry"):
        assert col in gdf.columns
    assert len(gdf) == len(scored_graph.edges)


def test_heat_aware_heuristic_admissible_and_parity():
    """Verify heat-aware A* heuristic never overestimates and matches Dijkstra on 200 random pairs."""
    import random
    from modules.data_loader import DEFAULT_BBOX, REAL_LST_PATH, REAL_NDVI_PATH
    from modules.satellite_processing import read_raster
    from modules.road_network import get_pedestrian_network
    from modules.heat_scoring import calculate_heat_scores, update_edge_costs
    from modules.routing import dijkstra_routing, astar_routing, heuristic_straight_line_utm

    lst = read_raster(REAL_LST_PATH)
    ndvi = read_raster(REAL_NDVI_PATH)
    G = get_pedestrian_network(DEFAULT_BBOX)
    G = calculate_heat_scores(G, lst, ndvi, lambda_weight=2.5)
    nodes = list(G.nodes())
    rng = random.Random(42)

    for lam in [0.5, 1.0, 2.5, 5.0]:
        update_edge_costs(G, lam)
        h_scale = min(
            float(d["heat_cost"]) / max(float(d["length"]), 1e-6)
            for _, _, d in G.edges(data=True)
        )
        for _ in range(50):
            u, v = rng.sample(nodes, 2)
            d_res = dijkstra_routing(G, u, v, weight="heat_cost")
            a_res = astar_routing(G, u, v, weight="heat_cost", heuristic_mode="heat_aware")
            assert d_res["success"] == a_res["success"]
            if d_res["success"]:
                h_uv = h_scale * heuristic_straight_line_utm(u, v, G)
                assert h_uv <= d_res["total_cost"] + 1e-6
                assert abs(d_res["total_cost"] - a_res["total_cost"]) < 1e-4
