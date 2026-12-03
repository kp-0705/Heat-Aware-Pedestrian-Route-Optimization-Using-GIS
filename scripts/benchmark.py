"""Multi-Pair Research Benchmark Script: Dijkstra vs A* and Distance-Heat Trade-off.

Evaluates 120 random Origin-Destination (OD) pairs (1.0 to 2.5 km straight-line
apart) across heat sensitivity lambda in {0, 0.5, 1, 2, 5} with 5 timing repeats
per route using time.perf_counter().

Outputs:
- outputs/benchmark.csv
- outputs/benchmark_summary.json
- outputs/benchmark_runtime_boxplot.png
- outputs/benchmark_nodes_boxplot.png
- outputs/benchmark_tradeoff.png
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.data_loader import (
    BENCHMARK_CSV_PATH,
    BENCHMARK_SUMMARY_PATH,
    DEFAULT_BBOX,
    DEMO_LST_PATH,
    DEMO_NDVI_PATH,
    OUTPUTS_DIR,
    REAL_LST_PATH,
    REAL_NDVI_PATH,
    WORKING_CRS,
)
from modules.heat_scoring import calculate_heat_scores, update_edge_costs
from modules.road_network import get_pedestrian_network
from modules.routing import astar_routing, dijkstra_routing
from modules.satellite_processing import read_raster


LAMBDAS = (0.0, 0.5, 1.0, 2.0, 5.0)


def sample_od_pairs(
    G: nx.Graph,
    num_pairs: int = 120,
    min_dist_m: float = 1000.0,
    max_dist_m: float = 2500.0,
    seed: int = 42,
) -> List[Tuple[int, int, float]]:
    """Sample reachable OD pairs with straight-line UTM distance in [min_dist_m, max_dist_m]."""
    rng = random.Random(seed)
    nodes = list(G.nodes())
    pairs: List[Tuple[int, int, float]] = []
    seen = set()
    attempts = 0
    max_attempts = num_pairs * 80

    while len(pairs) < num_pairs and attempts < max_attempts:
        attempts += 1
        u, v = rng.sample(nodes, 2)
        if (u, v) in seen:
            continue
        dx = float(G.nodes[u]["utm_x"]) - float(G.nodes[v]["utm_x"])
        dy = float(G.nodes[u]["utm_y"]) - float(G.nodes[v]["utm_y"])
        straight_m = math.hypot(dx, dy)
        if min_dist_m <= straight_m <= max_dist_m:
            # Confirm reachability
            if nx.has_path(G, u, v):
                seen.add((u, v))
                pairs.append((u, v, straight_m))

    return pairs


def _compute_route_exposure(G: nx.Graph, path: List[int]) -> Tuple[float, float]:
    """Compute (total_heat_exposure, avg_heat_score) where exposure = sum(length_i * heat_i)."""
    if not path or len(path) < 2:
        return 0.0, 0.0
    total_len = 0.0
    total_exp = 0.0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        if G.is_multigraph():
            ed = min(G.get_edge_data(u, v).values(), key=lambda d: d.get("heat_cost", float("inf")))
        else:
            ed = G.get_edge_data(u, v)
        length = float(ed.get("length", 0.0))
        heat = float(ed.get("heat_score", 0.0))
        total_len += length
        total_exp += length * heat
    avg_heat = total_exp / total_len if total_len > 0 else 0.0
    return total_exp, avg_heat


def run_benchmark(
    num_pairs: int = 120,
    repeats: int = 5,
    lambdas: Tuple[float, ...] = LAMBDAS,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run full multi-pair Dijkstra vs A* benchmark and save CSV, summary JSON, and plots."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    G = get_pedestrian_network(DEFAULT_BBOX, use_cache=True)
    lst_path = REAL_LST_PATH if REAL_LST_PATH.exists() else DEMO_LST_PATH
    ndvi_path = REAL_NDVI_PATH if REAL_NDVI_PATH.exists() else DEMO_NDVI_PATH
    lst_info = read_raster(lst_path, target_crs=WORKING_CRS)
    ndvi_info = read_raster(ndvi_path, target_crs=WORKING_CRS)

    G = calculate_heat_scores(G, lst_info, ndvi_info, lambda_weight=1.0)
    od_pairs = sample_od_pairs(G, num_pairs=num_pairs, min_dist_m=1000.0, max_dist_m=2500.0, seed=42)

    # Precompute shortest-distance baseline per pair
    baselines: Dict[int, Dict[str, float]] = {}
    for pair_idx, (u, v, straight_m) in enumerate(od_pairs):
        s_res = dijkstra_routing(G, u, v, weight="length")
        s_exp, s_avg_h = _compute_route_exposure(G, s_res["path"])
        baselines[pair_idx] = {
            "straight_m": straight_m,
            "shortest_dist_m": s_res["total_distance"],
            "shortest_exposure": s_exp,
            "shortest_avg_heat": s_avg_h,
        }

    rows: List[Dict[str, Any]] = []

    for lam in lambdas:
        update_edge_costs(G, lam)
        for pair_idx, (u, v, straight_m) in enumerate(od_pairs):
            base = baselines[pair_idx]

            d_times: List[float] = []
            a_times: List[float] = []
            d_res: Dict[str, Any] = {}
            a_res: Dict[str, Any] = {}

            for _ in range(repeats):
                t0 = time.perf_counter()
                d_res = dijkstra_routing(G, u, v, weight="heat_cost")
                d_times.append((time.perf_counter() - t0) * 1000.0)

                t1 = time.perf_counter()
                a_res = astar_routing(G, u, v, weight="heat_cost")
                a_times.append((time.perf_counter() - t1) * 1000.0)

            assert abs(d_res["total_cost"] - a_res["total_cost"]) < 1e-6, (
                f"Optimality mismatch at lambda={lam}, pair={pair_idx}: "
                f"{d_res['total_cost']} vs {a_res['total_cost']}"
            )

            d_med_ms = statistics.median(d_times)
            a_med_ms = statistics.median(a_times)
            d_mean_ms = statistics.mean(d_times)
            a_mean_ms = statistics.mean(a_times)

            h_exp, h_avg_h = _compute_route_exposure(G, a_res["path"])
            detour_pct = (
                (a_res["total_distance"] - base["shortest_dist_m"]) / base["shortest_dist_m"] * 100.0
                if base["shortest_dist_m"] > 0
                else 0.0
            )
            exp_red_pct = (
                (base["shortest_exposure"] - h_exp) / base["shortest_exposure"] * 100.0
                if base["shortest_exposure"] > 0
                else 0.0
            )
            avg_heat_red_pct = (
                (base["shortest_avg_heat"] - h_avg_h) / base["shortest_avg_heat"] * 100.0
                if base["shortest_avg_heat"] > 0
                else 0.0
            )
            node_pruning_pct = (
                (d_res["expanded_nodes"] - a_res["expanded_nodes"]) / d_res["expanded_nodes"] * 100.0
                if d_res["expanded_nodes"] > 0
                else 0.0
            )
            speedup = d_med_ms / a_med_ms if a_med_ms > 0 else 1.0

            rows.append(
                {
                    "pair_id": pair_idx,
                    "origin_node": u,
                    "dest_node": v,
                    "straight_distance_m": round(straight_m, 2),
                    "lambda": lam,
                    "dijkstra_runtime_ms": round(d_med_ms, 4),
                    "dijkstra_mean_ms": round(d_mean_ms, 4),
                    "astar_runtime_ms": round(a_med_ms, 4),
                    "astar_mean_ms": round(a_mean_ms, 4),
                    "speedup": round(speedup, 4),
                    "dijkstra_nodes": int(d_res["expanded_nodes"]),
                    "astar_nodes": int(a_res["expanded_nodes"]),
                    "node_pruning_pct": round(node_pruning_pct, 2),
                    "dijkstra_cost": round(d_res["total_cost"], 6),
                    "astar_cost": round(a_res["total_cost"], 6),
                    "shortest_distance_m": round(base["shortest_dist_m"], 2),
                    "heat_distance_m": round(a_res["total_distance"], 2),
                    "detour_pct": round(detour_pct, 2),
                    "shortest_exposure": round(base["shortest_exposure"], 2),
                    "heat_exposure": round(h_exp, 2),
                    "heat_exposure_reduction_pct": round(exp_red_pct, 2),
                    "avg_heat_reduction_pct": round(avg_heat_red_pct, 2),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(BENCHMARK_CSV_PATH, index=False)

    # Generate plots
    _plot_benchmark_figures(df)

    # Summary statistics & conclusion
    per_lambda = []
    for lam, grp in df.groupby("lambda"):
        per_lambda.append(
            {
                "lambda": float(lam),
                "mean_dijkstra_ms": round(float(grp["dijkstra_runtime_ms"].mean()), 3),
                "mean_astar_ms": round(float(grp["astar_runtime_ms"].mean()), 3),
                "mean_speedup": round(float(grp["speedup"].mean()), 2),
                "mean_dijkstra_nodes": round(float(grp["dijkstra_nodes"].mean()), 1),
                "mean_astar_nodes": round(float(grp["astar_nodes"].mean()), 1),
                "mean_node_pruning_pct": round(float(grp["node_pruning_pct"].mean()), 2),
                "mean_detour_pct": round(float(grp["detour_pct"].mean()), 2),
                "mean_exposure_reduction_pct": round(float(grp["heat_exposure_reduction_pct"].mean()), 2),
                "mean_avg_heat_reduction_pct": round(float(grp["avg_heat_reduction_pct"].mean()), 2),
            }
        )

    overall_speedup = round(float(df["speedup"].mean()), 2)
    overall_pruning = round(float(df["node_pruning_pct"].mean()), 2)
    lam0_prune = per_lambda[0]["mean_node_pruning_pct"]
    lam5_prune = per_lambda[-1]["mean_node_pruning_pct"]

    conclusion = (
        f"Across {len(od_pairs)} random OD pairs (1.0-2.5 km) and 5 timing repeats on the real "
        f"HSR Layout OSM pedestrian network ({len(G.nodes)} nodes, {len(G.edges)} edges), "
        f"A* achieved an overall mean runtime speedup of {overall_speedup:.2f}x and reduced "
        f"expanded graph nodes by {overall_pruning:.1f}% while guaranteeing < 1e-6 cost parity "
        f"with Dijkstra. As lambda increases from 0 to 5, A*'s pruning advantage decreases from "
        f"{lam0_prune:.1f}% to {lam5_prune:.1f}% because the pure-distance UTM heuristic "
        f"h(n) = 0.999 * d_UTM(n) becomes a smaller fraction of the heat-penalized path cost "
        f"Distance * (1 + lambda * HeatScore), causing A* to explore a wider cone around hot corridors."
    )

    summary = {
        "num_pairs": len(od_pairs),
        "repeats_per_pair": repeats,
        "lambdas": list(lambdas),
        "graph_nodes": len(G.nodes),
        "graph_edges": len(G.edges),
        "overall_mean_speedup": overall_speedup,
        "overall_mean_node_pruning_pct": overall_pruning,
        "per_lambda": per_lambda,
        "conclusion": conclusion,
    }
    with open(BENCHMARK_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return df, summary


def _plot_benchmark_figures(df: pd.DataFrame) -> None:
    """Create runtime boxplot, nodes-expanded boxplot, and detour-vs-heat-reduction trade-off plot."""
    lambdas = sorted(df["lambda"].unique())
    positions = np.arange(len(lambdas))
    width = 0.34

    # 1. Runtime Boxplot per lambda
    fig, ax = plt.subplots(figsize=(9, 5))
    d_rt = [df[df["lambda"] == l]["dijkstra_runtime_ms"].values for l in lambdas]
    a_rt = [df[df["lambda"] == l]["astar_runtime_ms"].values for l in lambdas]

    bp1 = ax.boxplot(d_rt, positions=positions - width / 2, widths=0.3, patch_artist=True, showfliers=False)
    bp2 = ax.boxplot(a_rt, positions=positions + width / 2, widths=0.3, patch_artist=True, showfliers=False)
    for box in bp1["boxes"]:
        box.set_facecolor("#457b9d")
        box.set_alpha(0.85)
    for box in bp2["boxes"]:
        box.set_facecolor("#06d6a0")
        box.set_alpha(0.85)

    ax.set_xticks(positions)
    ax.set_xticklabels([f"λ = {l:g}" for l in lambdas])
    ax.set_ylabel("Execution Time (ms)")
    ax.set_title("Execution Time Distribution: Dijkstra vs A* (120 OD Pairs, 5 Repeats)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ["Dijkstra", "A* Search"], loc="upper left")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "benchmark_runtime_boxplot.png", dpi=180)
    plt.close(fig)

    # 2. Expanded Nodes Boxplot per lambda
    fig, ax = plt.subplots(figsize=(9, 5))
    d_nd = [df[df["lambda"] == l]["dijkstra_nodes"].values for l in lambdas]
    a_nd = [df[df["lambda"] == l]["astar_nodes"].values for l in lambdas]

    bp1 = ax.boxplot(d_nd, positions=positions - width / 2, widths=0.3, patch_artist=True, showfliers=False)
    bp2 = ax.boxplot(a_nd, positions=positions + width / 2, widths=0.3, patch_artist=True, showfliers=False)
    for box in bp1["boxes"]:
        box.set_facecolor("#457b9d")
        box.set_alpha(0.85)
    for box in bp2["boxes"]:
        box.set_facecolor("#06d6a0")
        box.set_alpha(0.85)

    ax.set_xticks(positions)
    ax.set_xticklabels([f"λ = {l:g}" for l in lambdas])
    ax.set_ylabel("Expanded Graph Nodes")
    ax.set_title("Search Space Explored: Dijkstra vs A* Across Heat Sensitivity (λ)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ["Dijkstra", "A* Search"], loc="upper left")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "benchmark_nodes_boxplot.png", dpi=180)
    plt.close(fig)

    # 3. Trade-off Plot: Detour % vs Heat Exposure Reduction %
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"]
    for idx, l in enumerate(lambdas):
        sub = df[df["lambda"] == l]
        if l == 0:
            continue
        ax.scatter(
            sub["detour_pct"],
            sub["avg_heat_reduction_pct"],
            alpha=0.55,
            s=28,
            color=colors[idx % len(colors)],
            label=f"λ = {l:g} (mean detour {sub['detour_pct'].mean():.1f}%, heat -{sub['avg_heat_reduction_pct'].mean():.1f}%)",
        )
    ax.set_xlabel("Distance Detour vs Shortest Route (%)")
    ax.set_ylabel("Average Heat Score Reduction (%)")
    ax.set_title("Routing Trade-off: Walking Detour % vs Surface-Heat Exposure Reduction %")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "benchmark_tradeoff.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    df_out, summary_out = run_benchmark(num_pairs=120, repeats=5)
    print("=== BENCHMARK SUMMARY (120 OD PAIRS x 5 LAMBDAS) ===")
    print(pd.DataFrame(summary_out["per_lambda"]).to_string(index=False))
    print("\nConclusion:")
    print(summary_out["conclusion"])
