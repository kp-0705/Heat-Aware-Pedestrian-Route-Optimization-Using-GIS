"""Evaluation and Benchmarking Module for Pedestrian Routing.

Computes trade-offs, detour percentages, heat exposure reductions, algorithm
efficiency metrics, and automated natural language interpretations.
"""

from typing import Dict, Any, List, Optional
import pandas as pd


def evaluate_experiment_a(shortest_res: Dict[str, Any],
                          heat_res: Dict[str, Any]) -> Dict[str, Any]:
    """Experiment A: Compare Shortest-Distance Dijkstra vs Heat-Weighted Dijkstra.

    Evaluates:
    - Distance detour (metres and percentage)
    - Heat score reduction (absolute and percentage)
    - Detour trade-off efficiency
    """
    if not shortest_res.get("success") or not heat_res.get("success"):
        return {"error": "One or both routes failed."}

    d_short = shortest_res["total_distance"]
    d_heat = heat_res["total_distance"]

    h_short = shortest_res["avg_heat_score"]
    h_heat = heat_res["avg_heat_score"]

    exp_short = shortest_res.get("route_heat_exposure", d_short * h_short)
    exp_heat = heat_res.get("route_heat_exposure", d_heat * h_heat)

    lst_short = shortest_res.get("avg_lst", 32.0)
    lst_heat = heat_res.get("avg_lst", 32.0)

    # Detour calculation
    dist_diff = d_heat - d_short
    detour_pct = (dist_diff / d_short * 100.0) if d_short > 0 else 0.0

    # Heat reduction calculation (both average heat score and cumulative exposure sum(L_i * h_i))
    heat_diff = h_short - h_heat
    heat_reduction_pct = (heat_diff / h_short * 100.0) if h_short > 0 else 0.0

    exp_diff = exp_short - exp_heat
    exp_reduction_pct = (exp_diff / exp_short * 100.0) if exp_short > 0 else 0.0

    lst_diff = lst_short - lst_heat

    return {
        "shortest_distance_m": d_short,
        "heat_distance_m": d_heat,
        "detour_distance_m": round(dist_diff, 2),
        "detour_pct": round(detour_pct, 2),
        "shortest_avg_heat_score": round(h_short, 4),
        "heat_avg_heat_score": round(h_heat, 4),
        "heat_reduction_abs": round(heat_diff, 4),
        "heat_reduction_pct": round(heat_reduction_pct, 2),
        "shortest_heat_exposure": round(exp_short, 2),
        "heat_aware_exposure": round(exp_heat, 2),
        "exposure_reduction_abs": round(exp_diff, 2),
        "exposure_reduction_pct": round(exp_reduction_pct, 2),
        "shortest_avg_lst_c": round(lst_short, 2),
        "heat_avg_lst_c": round(lst_heat, 2),
        "lst_reduction_c": round(lst_diff, 2)
    }


def evaluate_experiment_b(dijkstra_res: Dict[str, Any],
                          astar_res: Dict[str, Any]) -> Dict[str, Any]:
    """Experiment B: Compare Heat-Weighted Dijkstra vs Heat-Weighted A*.

    Evaluates:
    - Expanded nodes reduction (search space pruning)
    - Execution time comparison
    - Optimality verification (costs must be equal within tolerance)
    """
    if not dijkstra_res.get("success") or not astar_res.get("success"):
        return {"error": "One or both routes failed."}

    dijk_nodes = dijkstra_res["expanded_nodes"]
    astar_nodes = astar_res["expanded_nodes"]

    dijk_time = dijkstra_res["runtime_ms"]
    astar_time = astar_res["runtime_ms"]

    dijk_cost = dijkstra_res["total_cost"]
    astar_cost = astar_res["total_cost"]

    # Search space pruning
    node_reduction = dijk_nodes - astar_nodes
    node_reduction_pct = (node_reduction / dijk_nodes * 100.0) if dijk_nodes > 0 else 0.0

    # Time speedup
    speedup = (dijk_time / astar_time) if astar_time > 0 else 1.0

    # Optimality check
    cost_diff = abs(dijk_cost - astar_cost)
    is_optimal_identical = cost_diff < 0.05

    return {
        "dijkstra_nodes": dijk_nodes,
        "astar_nodes": astar_nodes,
        "node_reduction": node_reduction,
        "node_reduction_pct": round(node_reduction_pct, 2),
        "dijkstra_time_ms": dijk_time,
        "astar_time_ms": astar_time,
        "speedup_factor": round(speedup, 2),
        "dijkstra_cost": dijk_cost,
        "astar_cost": astar_cost,
        "cost_difference": round(cost_diff, 4),
        "optimality_verified": is_optimal_identical
    }


def generate_benchmark_table(comparisons: Dict[str, Any]) -> pd.DataFrame:
    """Create a structured Pandas DataFrame comparing all three routing methods."""
    sd = comparisons["shortest_dijkstra"]
    hd = comparisons["heat_dijkstra"]
    ha = comparisons["heat_astar"]

    data = [
        {
            "Metric": "Objective",
            "Shortest-Distance Dijkstra": "Min Length",
            "Heat-Aware Dijkstra": "Min Heat Cost",
            "Heat-Aware A* Search": "Min Heat Cost"
        },
        {
            "Metric": "Total Distance (m)",
            "Shortest-Distance Dijkstra": f"{sd.get('total_distance', 0):.1f} m",
            "Heat-Aware Dijkstra": f"{hd.get('total_distance', 0):.1f} m",
            "Heat-Aware A* Search": f"{ha.get('total_distance', 0):.1f} m"
        },
        {
            "Metric": "Total Accumulated Cost",
            "Shortest-Distance Dijkstra": f"{sd.get('total_cost', 0):.1f}",
            "Heat-Aware Dijkstra": f"{hd.get('total_cost', 0):.1f}",
            "Heat-Aware A* Search": f"{ha.get('total_cost', 0):.1f}"
        },
        {
            "Metric": "Avg Heat Exposure (0-1)",
            "Shortest-Distance Dijkstra": f"{sd.get('avg_heat_score', 0):.3f}",
            "Heat-Aware Dijkstra": f"{hd.get('avg_heat_score', 0):.3f}",
            "Heat-Aware A* Search": f"{ha.get('avg_heat_score', 0):.3f}"
        },
        {
            "Metric": "Route Heat Exposure (Σ L·h)",
            "Shortest-Distance Dijkstra": f"{sd.get('route_heat_exposure', 0):.1f}",
            "Heat-Aware Dijkstra": f"{hd.get('route_heat_exposure', 0):.1f}",
            "Heat-Aware A* Search": f"{ha.get('route_heat_exposure', 0):.1f}"
        },
        {
            "Metric": "Est. Surface Temp (°C)",
            "Shortest-Distance Dijkstra": f"{sd.get('avg_lst', 0):.1f} °C",
            "Heat-Aware Dijkstra": f"{hd.get('avg_lst', 0):.1f} °C",
            "Heat-Aware A* Search": f"{ha.get('avg_lst', 0):.1f} °C"
        },
        {
            "Metric": "Expanded Graph Nodes",
            "Shortest-Distance Dijkstra": f"{sd.get('expanded_nodes', 0)} nodes",
            "Heat-Aware Dijkstra": f"{hd.get('expanded_nodes', 0)} nodes",
            "Heat-Aware A* Search": f"{ha.get('expanded_nodes', 0)} nodes"
        },
        {
            "Metric": "Execution Time (ms)",
            "Shortest-Distance Dijkstra": f"{sd.get('runtime_ms', 0):.2f} ms",
            "Heat-Aware Dijkstra": f"{hd.get('runtime_ms', 0):.2f} ms",
            "Heat-Aware A* Search": f"{ha.get('runtime_ms', 0):.2f} ms"
        }
    ]
    return pd.DataFrame(data)
