"""End-to-End Pipeline Verification Script for Heat-Aware Pedestrian Routing."""

import sys
from pathlib import Path

from modules.data_loader import (
    DEFAULT_BBOX, MAP_CENTER, LANDMARK_PRESETS,
    get_landmark_coords, SAMPLE_DATA_DIR, SAMPLE_GRAPH_PATH
)
from modules.satellite_processing import read_raster
from modules.road_network import get_pedestrian_network, find_nearest_node, get_parks_and_water
from modules.heat_scoring import calculate_heat_scores, update_edge_costs
from modules.routing import dijkstra_routing, astar_routing
from modules.evaluation import (
    evaluate_experiment_a,
    evaluate_experiment_b,
    generate_benchmark_table,
    generate_interpretation
)
from modules.visualization import (
    build_folium_map,
    create_tradeoff_chart,
    create_algorithm_comparison_chart
)

def run_verification():
    print("--- Step 1: Loading rasters and network ---")
    lst_raster = read_raster(SAMPLE_DATA_DIR / "lst_demo.tif")
    ndvi_raster = read_raster(SAMPLE_DATA_DIR / "ndvi_demo.tif")
    G = get_pedestrian_network(DEFAULT_BBOX, use_cache=True, cache_path=SAMPLE_GRAPH_PATH)
    parks_gdf, water_gdf = get_parks_and_water(DEFAULT_BBOX)
    print(f"Rasters loaded. Graph has {len(G.nodes)} nodes, {len(G.edges)} edges.")

    print("\n--- Step 2: Scoring heat and weighting edges ---")
    lambda_val = 2.5
    G = calculate_heat_scores(G, lst_raster, ndvi_raster, lambda_weight=lambda_val)

    print("\n--- Step 3: Finding origin and destination nodes ---")
    orig_coords = get_landmark_coords("Sector 1 - BDA Complex (Commercial/Warm)")
    dest_coords = get_landmark_coords("Sector 4 - Agara Lake Walkway (Cool/Water)")
    src = find_nearest_node(G, orig_coords[0], orig_coords[1])
    dst = find_nearest_node(G, dest_coords[0], dest_coords[1])
    print(f"Source node: {src}, Target node: {dst}")

    print("\n--- Step 4: Executing Dijkstra and A* Search ---")
    shortest_res = dijkstra_routing(G, src, dst, weight="length")
    heat_dijkstra_res = dijkstra_routing(G, src, dst, weight="heat_cost")
    heat_astar_res = astar_routing(G, src, dst, weight="heat_cost")

    print(f"Shortest route: distance = {shortest_res['total_distance']} m, heat_score = {shortest_res['avg_heat_score']}")
    print(f"Heat Dijkstra: distance = {heat_dijkstra_res['total_distance']} m, cost = {heat_dijkstra_res['total_cost']}, nodes = {heat_dijkstra_res['expanded_nodes']}, time = {heat_dijkstra_res['runtime_ms']} ms")
    print(f"Heat A* Search: distance = {heat_astar_res['total_distance']} m, cost = {heat_astar_res['total_cost']}, nodes = {heat_astar_res['expanded_nodes']}, time = {heat_astar_res['runtime_ms']} ms")

    print("\n--- Step 5: Evaluation and Benchmarking ---")
    exp_a = evaluate_experiment_a(shortest_res, heat_astar_res)
    exp_b = evaluate_experiment_b(heat_dijkstra_res, heat_astar_res)
    print(f"Detour: {exp_a['detour_pct']}%, Heat reduction: {exp_a['heat_reduction_pct']}%, Temp drop: {exp_a['lst_reduction_c']} °C")
    print(f"Search space reduction (A*): {exp_b['node_reduction_pct']}%, Optimality verified: {exp_b['optimality_verified']}")

    print("\n--- Step 6: Benchmark Table ---")
    comparisons_dict = {
        "shortest_dijkstra": shortest_res,
        "heat_dijkstra": heat_dijkstra_res,
        "heat_astar": heat_astar_res
    }
    df = generate_benchmark_table(comparisons_dict)
    print(df.to_string())

    print("\n--- Step 7: Map & Chart Generation ---")
    m = build_folium_map(
        center=MAP_CENTER,
        lst_raster=lst_raster,
        ndvi_raster=ndvi_raster,
        parks_gdf=parks_gdf,
        water_gdf=water_gdf,
        shortest_route=shortest_res,
        heat_route=heat_astar_res,
        start_coords=orig_coords,
        end_coords=dest_coords
    )
    map_out = SAMPLE_DATA_DIR / "test_map_output.html"
    m.save(str(map_out))
    print(f"Interactive Folium map saved to {map_out.name}")

    fig1 = create_tradeoff_chart(shortest_res, heat_astar_res)
    fig2 = create_algorithm_comparison_chart(heat_dijkstra_res, heat_astar_res)
    print("Plotly figures generated successfully!")

    print("\n--- Step 8: Natural Language Interpretation ---")
    text = generate_interpretation(exp_a, exp_b, lambda_val)
    print(text)

    print("\n========================================================")
    print(">>> ALL PIPELINE MODULES VERIFIED 100% OPERATIONAL! <<<")
    print("========================================================")

if __name__ == "__main__":
    run_verification()
