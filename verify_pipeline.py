"""End-to-End Pipeline Verification Script for Heat-Aware Pedestrian Routing.

Runs all pipeline stages on real (or demo fallback) data and prints a PASS/FAIL summary:
1. Satellite rasters (real Landsat-9 LST + Sentinel-2 NDVI or demo)
2. OSM pedestrian network (EPSG:32643) & parks/water amenities
3. Linear heat scoring (w1=0.7, w2=0.3) & GeoPackage export
4. Dijkstra vs A* exact cost parity (< 1e-6) across lambda in {0, 0.5, 1, 2.5, 5}
5. Evaluation metrics, Folium map, and Plotly charts
6. Research benchmark & sensitivity artifacts presence
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.data_loader import (
    BENCHMARK_CSV_PATH,
    DEFAULT_BBOX,
    DEMO_LST_PATH,
    DEMO_NDVI_PATH,
    EDGES_GPKG_PATH,
    MAP_CENTER,
    OUTPUTS_DIR,
    REAL_LST_PATH,
    REAL_NDVI_PATH,
    SENSITIVITY_PNG_PATH,
    WORKING_CRS,
    get_landmark_coords,
)
from modules.evaluation import (
    evaluate_experiment_a,
    evaluate_experiment_b,
    generate_benchmark_table,
    generate_interpretation,
)
from modules.heat_scoring import calculate_heat_scores, export_edges_geopackage, update_edge_costs
from modules.road_network import find_nearest_node, get_parks_and_water, get_pedestrian_network
from modules.routing import astar_routing, dijkstra_routing
from modules.satellite_processing import read_raster
from modules.visualization import build_folium_map, create_algorithm_comparison_chart, create_tradeoff_chart


def run_verification() -> int:
    results = []

    def record(name: str, passed: bool, detail: str) -> None:
        results.append((name, passed, detail))
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}: {detail}")

    # 1. Rasters
    lst_path = REAL_LST_PATH if REAL_LST_PATH.exists() else DEMO_LST_PATH
    ndvi_path = REAL_NDVI_PATH if REAL_NDVI_PATH.exists() else DEMO_NDVI_PATH
    lst_raster = read_raster(lst_path, target_crs=WORKING_CRS)
    ndvi_raster = read_raster(ndvi_path, target_crs=WORKING_CRS)
    record(
        "Satellite Rasters",
        lst_raster["data"].size > 0 and ndvi_raster["data"].size > 0,
        f"LST={lst_path.name} ({lst_raster['min']:.1f}..{lst_raster['max']:.1f} C), NDVI={ndvi_path.name} ({ndvi_raster['mean']:.3f})",
    )

    # 2. OSM Network & Amenities
    G = get_pedestrian_network(DEFAULT_BBOX, use_cache=True)
    parks_gdf, water_gdf = get_parks_and_water(DEFAULT_BBOX, fetch_online=False)
    record(
        "OSM Walk Network",
        len(G.nodes) > 100 and str(G.graph.get("crs")).upper() == WORKING_CRS,
        f"{len(G.nodes)} nodes, {len(G.edges)} edges, CRS={G.graph.get('crs')}, fallback={G.graph.get('is_synthetic_fallback')}",
    )
    record(
        "Parks & Water Features",
        len(parks_gdf) >= 1 and len(water_gdf) >= 1,
        f"Parks={len(parks_gdf)}, Water={len(water_gdf)}",
    )

    # 3. Heat Scoring & GeoPackage Export
    G = calculate_heat_scores(G, lst_raster, ndvi_raster, lambda_weight=2.5, w_lst=0.7, w_ndvi=0.3)
    gpkg_out = export_edges_geopackage(G, EDGES_GPKG_PATH)
    record(
        "Heat Scoring & GPKG Export",
        gpkg_out.exists(),
        f"Exported {len(G.edges)} edges to {gpkg_out.name}",
    )

    # 4. Routing & Exact Cost Parity across lambdas
    orig_coords = get_landmark_coords("Sector 1 - BDA Complex (Commercial/Warm)")
    dest_coords = get_landmark_coords("Sector 4 - Agara Lake Walkway (Cool/Water)")
    src = find_nearest_node(G, orig_coords[0], orig_coords[1])
    dst = find_nearest_node(G, dest_coords[0], dest_coords[1])

    max_diff = 0.0
    for lam in (0.0, 0.5, 1.0, 2.5, 5.0):
        update_edge_costs(G, lam)
        d_res = dijkstra_routing(G, src, dst, weight="heat_cost")
        a_res = astar_routing(G, src, dst, weight="heat_cost")
        max_diff = max(max_diff, abs(d_res["total_cost"] - a_res["total_cost"]))

    record(
        "Dijkstra vs A* Cost Parity",
        max_diff < 1e-6,
        f"Max |cost_dijkstra - cost_astar| across lambda in {{0,0.5,1,2.5,5}} = {max_diff:.2e}",
    )

    # 5. Evaluation & Visualization
    update_edge_costs(G, 2.5)
    shortest_res = dijkstra_routing(G, src, dst, weight="length")
    heat_dijk = dijkstra_routing(G, src, dst, weight="heat_cost")
    heat_astar = astar_routing(G, src, dst, weight="heat_cost")

    exp_a = evaluate_experiment_a(shortest_res, heat_astar)
    exp_b = evaluate_experiment_b(heat_dijk, heat_astar)
    df_bench = generate_benchmark_table(
        {"shortest_dijkstra": shortest_res, "heat_dijkstra": heat_dijk, "heat_astar": heat_astar}
    )
    interp = generate_interpretation(exp_a, exp_b, 2.5)
    m = build_folium_map(
        center=MAP_CENTER,
        lst_raster=lst_raster,
        ndvi_raster=ndvi_raster,
        parks_gdf=parks_gdf,
        water_gdf=water_gdf,
        shortest_route=shortest_res,
        heat_route=heat_astar,
        start_coords=orig_coords,
        end_coords=dest_coords,
    )
    fig1 = create_tradeoff_chart(shortest_res, heat_astar)
    fig2 = create_algorithm_comparison_chart(heat_dijk, heat_astar)
    record(
        "Evaluation & Visualization",
        len(df_bench) >= 7 and len(interp) > 50 and fig1 is not None and fig2 is not None and m is not None,
        f"Detour={exp_a['detour_pct']}%, Exposure red={exp_a['exposure_reduction_pct']}%, Node pruning={exp_b['node_reduction_pct']}%",
    )

    # 6. Research Artifacts
    artifacts_ok = (
        BENCHMARK_CSV_PATH.exists()
        and SENSITIVITY_PNG_PATH.exists()
        and (OUTPUTS_DIR / "maps_lst_ndvi_heat.png").exists()
    )
    record(
        "Benchmark & Sensitivity Outputs",
        artifacts_ok,
        f"benchmark.csv={BENCHMARK_CSV_PATH.exists()}, sensitivity.png={SENSITIVITY_PNG_PATH.exists()}",
    )

    passed_count = sum(1 for _, ok, _ in results if ok)
    print(f"\n=== PIPELINE VERIFICATION SUMMARY: {passed_count}/{len(results)} CHECKS PASSED ===")
    return 0 if passed_count == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(run_verification())
